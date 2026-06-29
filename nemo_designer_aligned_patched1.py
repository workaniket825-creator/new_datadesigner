
"""
NeMo Data Designer — Curator-aligned dataset pipeline

This version is designed to consume a Curator output path directly.

Contract:
- Curator writes curated data to a folder or file path
- Data Designer reads that exact path via dd.LocalFileSeedSource(path=...)
- The seed can be:
    - a .jsonl file
    - a .parquet file
    - a folder containing jsonl/parquet parts

Examples:
    python nemo_designer_aligned.py --mode default --seed-path testing_1
    python nemo_designer_aligned.py --mode default --seed-path jsonl_output/<run_id>
    python nemo_designer_aligned.py --mode rlhf --seed-path testing_1 --text-field text

Dependencies:
    pip install data-designer pandas python-dotenv
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any, Optional

import pandas as pd

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except Exception:
    pass

import data_designer as data_designer_pkg
import data_designer.config as dd
from data_designer.interface import DataDesigner

# -----------------------------------------------------------------------------
# Environment / constants
# -----------------------------------------------------------------------------

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SEP = "=" * 78

MAX_PARALLEL = 1

# ── Rate-limit pacing (mirrors nemo_designer3) ─────────────────────────────
SLEEP_BETWEEN_RECORDS = 8    # seconds to wait between each record
MAX_RETRIES           = 3    # retry a failed record up to this many times
RETRY_WAIT            = 20   # seconds to wait before each retry attempt

DEFAULT_PREVIEW_RECORDS = 5

DEFAULT_MODE = "default"

DEFAULT_TEXT_FIELD = "text"

DEFAULT_MODEL_ALIAS = "groq-text"

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"

RLHF_TASK_PRESETS: dict[str, str] = {
    "qa": "Generate ONE clear, specific question and a precise, accurate answer grounded in the passage.",
    "summary": "Write a concise, accurate summary of the key points in the passage in 2-4 sentences.",
    "instruction": "Write one realistic user instruction and a complete, helpful assistant response grounded in the passage.",
    "extraction": "Extract the three most important facts from the passage and present them as a numbered list.",
}

DEFAULT_PROMPTS = {
    "qa_question": textwrap.dedent(
        """
        You are a question-generation assistant.

        Source text:
        {{ source_text }}

        Write ONE clear, specific question that tests understanding of the
        most important information in this passage.
        Return ONLY the question.
        """
    ).strip(),
    "qa_answer": textwrap.dedent(
        """
        You are a precise question-answering assistant.

        Use ONLY the information in the passage below to answer the question.

        Passage:
        {{ source_text }}

        Question:
        {{ question }}

        Provide a concise, accurate answer.
        Return ONLY the answer.
        """
    ).strip(),
    "cot_question": textwrap.dedent(
        """
        You are a question-generation assistant.

        Source text:
        {{ source_text }}

        Write ONE clear, specific question that tests understanding of the
        most important concept in this passage.
        Return ONLY the question.
        """
    ).strip(),
    "cot_reasoning": textwrap.dedent(
        """
        You are a precise reasoning assistant.

        Passage:
        {{ source_text }}

        Question:
        {{ question }}

        Write a short reasoning in exactly 3 to 5 numbered steps.
        Each step must be grounded only in the passage.
        Do NOT provide the final answer.
        Return ONLY the numbered steps.
        """
    ).strip(),
    "cot_answer": textwrap.dedent(
        """
        You are a precise answering assistant.

        Passage:
        {{ source_text }}

        Question:
        {{ question }}

        Reasoning:
        {{ reasoning }}

        Provide the final concise answer grounded only in the passage.
        Return ONLY the answer.
        """
    ).strip(),
    "custom_base": textwrap.dedent(
        """
        You are a data generation assistant.

        Source passage:
        {{ source_text }}
        __PRIOR__
        Your task: __DESC__

        Follow the task description exactly.
        Use ONLY information from the passage above.
        Return ONLY the result.
        """
    ).strip(),
    "rlhf_gen_a": textwrap.dedent(
        """
        You are a meticulous domain expert.

        Source passage:
        {{ source_text }}

        Task:
        __TASK__

        Use ONLY information present in the passage. Do not hallucinate.
        Return ONLY your response.
        """
    ).strip(),
    "rlhf_gen_b": textwrap.dedent(
        """
        You are a highly efficient communicator.

        Source passage:
        {{ source_text }}

        Task:
        __TASK__

        Stay strictly within the facts of the passage.
        Return ONLY your response.
        """
    ).strip(),
    "rlhf_gen_c": textwrap.dedent(
        """
        You are a creative analyst who surfaces non-obvious insights.

        Source passage:
        {{ source_text }}

        Task:
        __TASK__

        Remain accurate and grounded in the passage.
        Return ONLY your response.
        """
    ).strip(),
    "rlhf_judge": textwrap.dedent(
        """
        You are a strict, impartial quality judge.

        Source passage:
        {{ source_text }}

        Task:
        __TASK__

        --- Response A ---
        {{ response_a }}

        --- Response B ---
        {{ response_b }}

        --- Response C ---
        {{ response_c }}

        Score each response on accuracy, completeness, clarity, and relevance.
        Return ONLY this JSON object:
        {
          "score_a": 1,
          "score_b": 1,
          "score_c": 1,
          "best": "A",
          "worst": "C",
          "reason": "one short sentence"
        }
        """
    ).strip(),
}

RLHF_GEN_A_MODEL = "llama-3.3-70b-versatile"
RLHF_GEN_B_MODEL = "llama-3.1-8b-instant"
RLHF_GEN_C_MODEL = "qwen/qwen3-32b"
RLHF_JUDGE_MODEL = "llama-3.3-70b-versatile"

# -----------------------------------------------------------------------------
# Provider / model config
# -----------------------------------------------------------------------------

def build_groq_provider() -> dd.ModelProvider:
    return dd.ModelProvider(
        name="groq",
        endpoint="https://api.groq.com/openai/v1",
        provider_type="openai",
        api_key="GROQ_API_KEY",
    )


def build_default_model_config() -> dd.ModelConfig:
    return dd.ModelConfig(
        alias=DEFAULT_MODEL_ALIAS,
        model=DEFAULT_GROQ_MODEL,
        provider="groq",
        inference_parameters=dd.ChatCompletionInferenceParams(
            temperature=0.7,
            top_p=0.9,
            max_parallel_requests=MAX_PARALLEL,
            timeout=60,
        ),
    )


def build_rlhf_model_configs() -> list[dd.ModelConfig]:
    gen_params = dd.ChatCompletionInferenceParams(
        temperature=0.7,
        top_p=0.9,
        max_parallel_requests=3,
        timeout=120,
    )
    judge_params = dd.ChatCompletionInferenceParams(
        temperature=0.1,
        top_p=0.9,
        max_parallel_requests=1,
        timeout=120,
    )
    return [
        dd.ModelConfig(alias="rlhf-gen-a", model=RLHF_GEN_A_MODEL, provider="groq", inference_parameters=gen_params),
        dd.ModelConfig(alias="rlhf-gen-b", model=RLHF_GEN_B_MODEL, provider="groq", inference_parameters=gen_params),
        dd.ModelConfig(alias="rlhf-gen-c", model=RLHF_GEN_C_MODEL, provider="groq", inference_parameters=gen_params),
        dd.ModelConfig(alias="rlhf-judge", model=RLHF_JUDGE_MODEL, provider="groq", inference_parameters=judge_params),
    ]

# -----------------------------------------------------------------------------
# Utility helpers
# -----------------------------------------------------------------------------

def banner(title: str) -> None:
    print(f"\n{SEP}")
    print(f"  {title}")
    print(SEP)


def prompt(msg: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    value = input(f"  {msg}{suffix}: ").strip()
    return value if value else default


def confirm(msg: str, default: bool = True) -> bool:
    suffix = " [Y/n]" if default else " [y/N]"
    value = input(f"  {msg}{suffix}: ").strip().lower()
    if not value:
        return default
    return value in ("y", "yes")


def ensure_text_field(expr_field: str) -> str:
    field = expr_field.strip()
    if not field:
        raise ValueError("text field cannot be empty")
    return field


def resolve_seed_path(seed_path_or_run_id: str | None) -> str:
    """
    Resolve a seed input path.

    Priority:
      1. explicit path if it exists
      2. a Curator-style folder under jsonl_output/<name>
      3. the raw provided value (for backward compatibility)
    """
    if not seed_path_or_run_id:
        raise ValueError("seed path is required")

    p = Path(seed_path_or_run_id)

    if p.exists():
        return str(p)

    legacy = Path("jsonl_output") / seed_path_or_run_id
    if legacy.exists():
        return str(legacy)

    legacy_file = Path("jsonl_output") / seed_path_or_run_id / f"{seed_path_or_run_id}.jsonl"
    if legacy_file.exists():
        return str(legacy_file)

    return seed_path_or_run_id


def list_seed_files(path: str) -> list[Path]:
    p = Path(path)
    if p.is_file():
        return [p]
    if p.is_dir():
        files: list[Path] = []
        for pattern in ("*.jsonl", "*.parquet"):
            files.extend(sorted(p.rglob(pattern)))
        return files
    return []


def build_seed_source(seed_path: str):
    """
    Build an official Data Designer seed source from a file or folder.

    - File paths use dd.LocalFileSeedSource.
    - Folder paths prefer dd.DirectorySeedSource when available.
    - If DirectorySeedSource is unavailable, fall back to a file-based source
      for the file types detected in the folder.
    """
    p = Path(seed_path)
    if p.is_file():
        return dd.LocalFileSeedSource(path=str(p))

    if p.is_dir():
        directory_source_cls = getattr(dd, "DirectorySeedSource", None)
        if directory_source_cls is not None:
            return directory_source_cls(path=str(p))

        jsonl_files = list(p.rglob("*.jsonl"))
        parquet_files = list(p.rglob("*.parquet"))

        if jsonl_files and not parquet_files:
            return dd.LocalFileSeedSource(path=str(p / "*.jsonl"))
        if parquet_files and not jsonl_files:
            return dd.LocalFileSeedSource(path=str(p / "*.parquet"))
        if jsonl_files or parquet_files:
            # Mixed folders are best handled by DirectorySeedSource; if it is not
            # available, use the first supported family as a conservative fallback.
            if parquet_files:
                return dd.LocalFileSeedSource(path=str(p / "*.parquet"))
            return dd.LocalFileSeedSource(path=str(p / "*.jsonl"))

        raise ValueError(f"No jsonl/parquet files found in folder: {seed_path}")

    raise ValueError(f"Seed path not found: {seed_path}")


def read_seed_for_inspection(path: str) -> pd.DataFrame:
    """
    Read the seed for validation/preview only.

    Generation is still handled by the official Data Designer seed source.
    """
    p = Path(path)
    try:
        if p.is_file():
            if p.suffix.lower() == ".jsonl":
                return pd.read_json(p, lines=True, dtype=False)
            if p.suffix.lower() == ".parquet":
                return pd.read_parquet(p)
            raise ValueError(f"Unsupported file type: {p.suffix}")

        if p.is_dir():
            frames: list[pd.DataFrame] = []
            for f in sorted(p.rglob("*.jsonl")):
                frames.append(pd.read_json(f, lines=True, dtype=False))
            for f in sorted(p.rglob("*.parquet")):
                frames.append(pd.read_parquet(f))
            if not frames:
                return pd.DataFrame()
            return pd.concat(frames, ignore_index=True, sort=False)

        return pd.DataFrame()
    except Exception as exc:
        print(f"  [WARN] Could not inspect seed '{path}': {exc}")
        return pd.DataFrame()


def count_seed_records(path: str) -> int:
    return len(read_seed_for_inspection(path))


def extract_preview_dataframe(results):

    if hasattr(results, "dataset"):
        if isinstance(results.dataset, pd.DataFrame):
            return results.dataset

    if hasattr(results, "display_sample_record"):
        try:
            sample = results.display_sample_record()
            if isinstance(sample, pd.DataFrame):
                return sample
        except Exception:
            pass

    raise RuntimeError(
        "Unable to extract preview dataframe from Data Designer results."
    )

def save_output_dataframe(df: pd.DataFrame, output_path: str) -> None:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".parquet":
        df.to_parquet(out, index=False)
    else:
        df.to_json(out, orient="records", lines=True, force_ascii=False)
    print(f"  [Saved] {out}  ({len(df)} row(s))")


def parse_judge_output(raw: str) -> dict[str, Any]:
    try:
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if 0 <= start < end:
            obj = json.loads(raw[start:end])
            return {
                "judge_score_a": obj.get("score_a"),
                "judge_score_b": obj.get("score_b"),
                "judge_score_c": obj.get("score_c"),
                "judge_best": obj.get("best"),
                "judge_worst": obj.get("worst"),
                "judge_reason": obj.get("reason"),
            }
    except Exception:
        pass

    return {
        "judge_score_a": None,
        "judge_score_b": None,
        "judge_score_c": None,
        "judge_best": None,
        "judge_worst": None,
        "judge_reason": raw[:200] if raw else "[parse error]",
    }
    
def run_preview(
    designer: DataDesigner,
    config_builder: dd.DataDesignerConfigBuilder,
    num_records: int,
) -> pd.DataFrame:
    """
    Execute a Data Designer preview and return the generated dataframe.
    """

    results = designer.preview(
        config_builder,
        num_records=num_records,
    )

    df = extract_preview_dataframe(results)

    if df is None or df.empty:
        raise RuntimeError(
            "Data Designer returned an empty preview dataset."
        )

    return df

# -----------------------------------------------------------------------------
# Config builders
# -----------------------------------------------------------------------------

def make_base_config(seed_path: str, text_field: str) -> dd.DataDesignerConfigBuilder:
    config_builder = dd.DataDesignerConfigBuilder(
        model_configs=[build_default_model_config()]
    )

    config_builder.with_seed_dataset(build_seed_source(seed_path))

    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="source_text",
            expr=f"{{{{ {text_field} }}}}"
        )
    )

    return config_builder


def add_qa_columns(config_builder: dd.DataDesignerConfigBuilder) -> None:
    config_builder.add_column(
        dd.LLMTextColumnConfig(
            name="question",
            model_alias=DEFAULT_MODEL_ALIAS,
            prompt=DEFAULT_PROMPTS["qa_question"],
        )
    )
    config_builder.add_column(
        dd.LLMTextColumnConfig(
            name="answer",
            model_alias=DEFAULT_MODEL_ALIAS,
            prompt=DEFAULT_PROMPTS["qa_answer"],
        )
    )


def add_cot_columns(config_builder: dd.DataDesignerConfigBuilder) -> None:
    config_builder.add_column(
        dd.LLMTextColumnConfig(
            name="question",
            model_alias=DEFAULT_MODEL_ALIAS,
            prompt=DEFAULT_PROMPTS["cot_question"],
        )
    )
    config_builder.add_column(
        dd.LLMTextColumnConfig(
            name="reasoning",
            model_alias=DEFAULT_MODEL_ALIAS,
            prompt=DEFAULT_PROMPTS["cot_reasoning"],
        )
    )
    config_builder.add_column(
        dd.LLMTextColumnConfig(
            name="answer",
            model_alias=DEFAULT_MODEL_ALIAS,
            prompt=DEFAULT_PROMPTS["cot_answer"],
        )
    )


def build_custom_config(
    seed_path: str,
    text_field: str,
    custom_columns: list[dict],
    include_qa: bool,
) -> dd.DataDesignerConfigBuilder:
    config_builder = make_base_config(seed_path, text_field)
    added_names = ["source_text"]

    for col in custom_columns:
        name = col["name"]
        desc = col["description"]

        prior_lines = []
        for n in added_names:
            if n == "source_text":
                continue
            prior_lines.append(f"{n}:\n{{{{ {n} }}}}")

        prior_section = ""
        if prior_lines:
            prior_section = "\nUse the following already-generated fields:\n" + "\n\n".join(prior_lines) + "\n"

        prompt_text = (
            DEFAULT_PROMPTS["custom_base"]
            .replace("__PRIOR__", prior_section)
            .replace("__DESC__", desc)
        )

        config_builder.add_column(
            dd.LLMTextColumnConfig(
                name=name,
                model_alias=DEFAULT_MODEL_ALIAS,
                prompt=prompt_text,
            )
        )
        added_names.append(name)

    if include_qa:
        add_qa_columns(config_builder)

    return config_builder


def build_rlhf_config(seed_path: str, text_field: str, task_description: str) -> dd.DataDesignerConfigBuilder:
    config_builder = dd.DataDesignerConfigBuilder(model_configs=build_rlhf_model_configs())
    config_builder.with_seed_dataset(build_seed_source(seed_path))
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="source_text",
            expr=f"{{{{ {text_field} }}}}",
        )
    )

    config_builder.add_column(
        dd.LLMTextColumnConfig(
            name="response_a",
            model_alias="rlhf-gen-a",
            prompt=DEFAULT_PROMPTS["rlhf_gen_a"].replace("__TASK__", task_description),
        )
    )
    config_builder.add_column(
        dd.LLMTextColumnConfig(
            name="response_b",
            model_alias="rlhf-gen-b",
            prompt=DEFAULT_PROMPTS["rlhf_gen_b"].replace("__TASK__", task_description),
        )
    )
    config_builder.add_column(
        dd.LLMTextColumnConfig(
            name="response_c",
            model_alias="rlhf-gen-c",
            prompt=DEFAULT_PROMPTS["rlhf_gen_c"].replace("__TASK__", task_description),
        )
    )
    config_builder.add_column(
        dd.LLMTextColumnConfig(
            name="judge_raw",
            model_alias="rlhf-judge",
            prompt=DEFAULT_PROMPTS["rlhf_judge"].replace("__TASK__", task_description),
        )
    )
    return config_builder

# -----------------------------------------------------------------------------
# Modes
# -----------------------------------------------------------------------------

def run_default_mode(seed_path: str, text_field: str, num_records: int, output_path: str) -> None:
    banner("MODE: DEFAULT — Q&A")
    print(f"  Seed path  : {seed_path}")
    print(f"  Text field : {text_field}")
    print(f"  Records    : {num_records}")

    config_builder = make_base_config(seed_path, text_field)
    add_qa_columns(config_builder)

    designer = DataDesigner(model_providers=[build_groq_provider()])
    df = run_preview(designer, config_builder, num_records)

    keep_cols = [c for c in ["source_text", "question", "answer","meta_data"] if c in df.columns]
    final_df = df[keep_cols].copy() if keep_cols else df.copy()

    banner(f"RESULTS — {len(final_df)} row(s)")
    save_output_dataframe(final_df, output_path)


def run_cot_mode(seed_path: str, text_field: str, num_records: int, output_path: str) -> None:
    banner("MODE: COT")
    print(f"  Seed path  : {seed_path}")
    print(f"  Text field : {text_field}")
    print(f"  Records    : {num_records}")

    config_builder = make_base_config(seed_path, text_field)
    add_cot_columns(config_builder)

    designer = DataDesigner(model_providers=[build_groq_provider()])
    df = run_preview(designer, config_builder, num_records)

    keep_cols = [c for c in ["source_text", "question", "reasoning", "answer","meta_data"] if c in df.columns]
    final_df = df[keep_cols].copy() if keep_cols else df.copy()

    banner(f"RESULTS — {len(final_df)} row(s)")
    save_output_dataframe(final_df, output_path)


def collect_custom_columns() -> list[dict]:
    banner("MODE: CUSTOM")
    print("  Define custom columns one by one.\n")
    columns: list[dict] = []

    while True:
        name = prompt("Column name (e.g. summary, title, instruction)")
        if not name:
            print("  [WARN] column name cannot be empty")
            continue
        desc = prompt(f"Describe what '{name}' should contain")
        if not desc:
            desc = f"Generate a {name} based on the source text."
        columns.append({"name": name, "description": desc})
        print(f"  ✓ Added '{name}'")
        if not confirm("Add another column?", default=False):
            break

    return columns


def run_custom_mode(
    seed_path: str,
    text_field: str,
    num_records: int,
    output_path: str,
) -> None:
    custom_columns = collect_custom_columns()
    if not custom_columns:
        print("  No columns defined — exiting.")
        return

    include_qa = confirm("Also generate Q&A pairs?", default=True)

    banner("MODE: CUSTOM SUMMARY")
    print(f"  Seed path     : {seed_path}")
    print(f"  Text field    : {text_field}")
    print(f"  Custom cols   : {[c['name'] for c in custom_columns]}")
    print(f"  Q&A included  : {include_qa}")
    print(f"  Records       : {num_records}")

    config_builder = build_custom_config(seed_path, text_field, custom_columns, include_qa)
    designer = DataDesigner(model_providers=[build_groq_provider()])
    df = run_preview(designer, config_builder, num_records)

    keep_cols = ["source_text"] + [c["name"] for c in custom_columns]
    if include_qa:
        keep_cols += ["question", "answer","meta_data"]
    keep_cols = [c for c in keep_cols if c in df.columns]
    final_df = df[keep_cols].copy() if keep_cols else df.copy()

    banner(f"RESULTS — {len(final_df)} row(s)")
    save_output_dataframe(final_df, output_path)


def collect_rlhf_task() -> str:
    banner("MODE: RLHF")
    print("  Task presets:")
    for key, desc in RLHF_TASK_PRESETS.items():
        print(f"    {key:12s} -> {desc}")
    print()

    task_key = prompt("Choose preset (qa / summary / instruction / extraction) or type custom", default="qa").strip().lower()
    if task_key in RLHF_TASK_PRESETS:
        print(f"\n  ✓ Preset selected: {RLHF_TASK_PRESETS[task_key]}\n")
        return RLHF_TASK_PRESETS[task_key]

    task = prompt("Describe the task for all generator models")
    if not task:
        print("  [WARN] Empty task — falling back to QA preset.")
        return RLHF_TASK_PRESETS["qa"]

    print(f"\n  ✓ Custom task: {task}\n")
    return task


def run_rlhf_mode(
    seed_path: str,
    text_field: str,
    num_records: int,
    output_path: str,
) -> None:
    task_description = collect_rlhf_task()

    banner("RLHF SUMMARY")
    print(f"  Seed path  : {seed_path}")
    print(f"  Text field : {text_field}")
    print(f"  Task       : {task_description}")
    print(f"  Records    : {num_records}")

    config_builder = build_rlhf_config(seed_path, text_field, task_description)
    designer = DataDesigner(model_providers=[build_groq_provider()])
    df = run_preview(designer, config_builder, num_records)

    if "judge_raw" in df.columns:
        parsed = pd.DataFrame([parse_judge_output(str(x)) for x in df["judge_raw"].fillna("")])
        for col in parsed.columns:
            df[col] = parsed[col]

    preferred = [
        "source_text",
        "response_a", "response_b", "response_c",
        "judge_raw",
        "judge_score_a", "judge_score_b", "judge_score_c",
        "judge_best", "judge_worst", "judge_reason",
    ]
    keep = [c for c in preferred if c in df.columns]
    extras = [c for c in df.columns if c not in keep]
    final_df = df[keep + extras].copy()

    banner(f"RESULTS — {len(final_df)} row(s)")
    save_output_dataframe(final_df, output_path)

# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Curator-aligned NeMo Data Designer pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["default", "cot", "custom", "rlhf"],
        default=DEFAULT_MODE,
        help="Generation mode",
    )
    parser.add_argument(
        "--seed-path",
        type=str,
        required=True,
        help="Curator output path or direct file path (.jsonl/.parquet/folder)",
    )
    parser.add_argument(
        "--text-field",
        type=str,
        default=DEFAULT_TEXT_FIELD,
        help="Field used to build source_text",
    )
    parser.add_argument(
        "--num-records",
        type=int,
        default=DEFAULT_PREVIEW_RECORDS,
        help="Number of records to generate",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="designer_output.jsonl",
        help="Output file path (.jsonl or .parquet)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not os.environ.get("GROQ_API_KEY"):
        print("[WARN] GROQ_API_KEY is not set.")

    text_field = ensure_text_field(args.text_field)
    seed_path = resolve_seed_path(args.seed_path)

    print(f"\n  NeMo Data Designer Pipeline | lib v{data_designer_pkg.get_library_version()}")
    print(f"  Mode        : {args.mode}")
    print(f"  Seed path   : {seed_path}")
    print(f"  Text field  : {text_field}")
    print(f"  Records     : {args.num_records}")
    print(f"  Output      : {args.output}")

    seed_df = read_seed_for_inspection(seed_path)
    if seed_df.empty:
        print(f"[ERROR] No readable records found at: {seed_path}")
        sys.exit(1)

    if text_field not in seed_df.columns:
        likely = [c for c in seed_df.columns if c.lower() in {"text", "content", "body", "document", "source_text"}]
        print(f"[ERROR] text field '{text_field}' not found in seed columns: {list(seed_df.columns)}")
        if likely:
            print(f"[HINT] Possible text fields: {likely}")
        sys.exit(1)

    print(f"  Seed rows   : {len(seed_df)}")
    print(f"  Seed cols   : {list(seed_df.columns)}")
    print(f"  Using text field: {text_field}\n")

    if args.mode == "default":
        run_default_mode(seed_path, text_field, args.num_records, args.output)
    elif args.mode == "cot":
        run_cot_mode(seed_path, text_field, args.num_records, args.output)
    elif args.mode == "custom":
        run_custom_mode(seed_path, text_field, args.num_records, args.output)
    else:
        run_rlhf_mode(seed_path, text_field, args.num_records, args.output)


if __name__ == "__main__":
    main()
