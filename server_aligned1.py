
"""
NeMo Data Designer — FastAPI Server

Aligned with the patched Curator-to-Data-Designer pipeline.

Flow:
  Curator / upload / manual path
      -> seed_path
      -> Data Designer preview
      -> outputs/<mode>_<job_id>.jsonl

This server expects the patched designer module:
  nemo_designer_aligned_patched.py

It keeps the Groq/model-provider section aligned via the designer module and only adjusts:
  - seed path handling
  - JSONL / Parquet inspection
  - folder/file seed support
  - request payloads
  - background job wiring
"""

from __future__ import annotations

import asyncio
import os
import shutil
import sys
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except Exception:
    pass

# Ensure UTF-8 on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# Shared NeMo Data Designer logic — imported from the aligned pipeline module.
# ---------------------------------------------------------------------------
from nemo_designer_aligned_patched1 import (
    DEFAULT_MODEL_ALIAS,
    DEFAULT_PROMPTS,
    DEFAULT_TEXT_FIELD,
    SLEEP_BETWEEN_RECORDS,
    MAX_RETRIES,
    RETRY_WAIT,
    resolve_seed_path,
    read_seed_for_inspection,
    count_seed_records,
    extract_preview_dataframe,
    save_output_dataframe,
    make_base_config,
    add_qa_columns,
    add_cot_columns,
    build_custom_config,
    build_rlhf_config,
    parse_judge_output,
    build_groq_provider,
)

import data_designer.config as dd_config
from data_designer.interface import DataDesigner

# -----------------------------------------------------------------------------
# Paths / storage
# -----------------------------------------------------------------------------
UPLOAD_DIR = Path("./uploads")
OUTPUT_DIR = Path("./outputs")
JSONL_DIR = Path("./jsonl_output")

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
JSONL_DIR.mkdir(exist_ok=True)

# -----------------------------------------------------------------------------
# App / state
# -----------------------------------------------------------------------------
JOBS: dict[str, dict] = {}

app = FastAPI(
    title="NeMo DataDesigner API",
    description="JSONL/Parquet/folder-driven dataset generation pipeline — Q&A, CoT, Custom, and RLHF modes",
    version="4.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------------------------------------------------------
# Request models
# -----------------------------------------------------------------------------
class QARequest(BaseModel):
    seed_path: str = Field(..., description="Curator output path or direct file path")
    text_field: str = Field(DEFAULT_TEXT_FIELD, description="Column used as the source text field")
    groq_api_key: Optional[str] = Field(None, description="Groq API key (overrides env)")
    custom_prompts: Optional[dict] = Field(
        None,
        description="Override default prompts, e.g. {qa_question, qa_answer} or {cot_question, cot_reasoning, cot_answer}",
    )
    num_records: Optional[int] = Field(
        None,
        description="Optional number of records to generate; defaults to all available",
    )


class CustomColumn(BaseModel):
    name: str = Field(..., description="Column name")
    description: str = Field(..., description="What to generate in this column")


class CustomRequest(BaseModel):
    seed_path: str = Field(..., description="Curator output path or direct file path")
    text_field: str = Field(DEFAULT_TEXT_FIELD, description="Column used as the source text field")
    columns: list[CustomColumn] = Field(..., min_length=1)
    include_qa: bool = Field(True, description="Also generate Q&A pairs")
    groq_api_key: Optional[str] = None
    custom_prompts: Optional[dict] = Field(
        None,
        description="Override qa_question/qa_answer prompts",
    )
    num_records: Optional[int] = Field(
        None,
        description="Optional number of records to generate; defaults to all available",
    )


class RLHFRequest(BaseModel):
    seed_path: str = Field(..., description="Curator output path or direct file path")
    text_field: str = Field(DEFAULT_TEXT_FIELD, description="Column used as the source text field")
    task_description: str = Field(..., description="Description of the task to generate responses for")
    groq_api_key: Optional[str] = None
    num_records: Optional[int] = Field(
        None,
        description="Optional number of records to generate; defaults to all available",
    )


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def _update_job(job_id: str, **kwargs) -> None:
    if job_id not in JOBS:
        JOBS[job_id] = {"job_id": job_id}
    JOBS[job_id].update(kwargs)


def _seed_exists(seed_path: str) -> bool:
    return Path(seed_path).exists()


def _normalize_seed_path(seed_path: str) -> str:
    """
    Resolve user-provided seed_path into a real file path.

    If the user passes a folder like `testing1/`, this will look inside that
    folder and return the first supported .jsonl or .parquet file found.
    That makes the Curator folder path work directly in the API.
    """
    p = Path(seed_path)

    if p.exists() and p.is_dir():
        candidates = sorted([*p.rglob("*.jsonl"), *p.rglob("*.parquet")])

        if not candidates:
            raise ValueError(f"No .jsonl or .parquet files found in folder: {seed_path}")

        # Prefer a single supported file if only one exists.
        if len(candidates) == 1:
            return str(candidates[0])

        # Prefer JSONL first, then Parquet.
        jsonl_files = [f for f in candidates if f.suffix.lower() == ".jsonl"]
        parquet_files = [f for f in candidates if f.suffix.lower() == ".parquet"]

        if jsonl_files:
            return str(jsonl_files[0])

        return str(parquet_files[0])

    return resolve_seed_path(seed_path)


def _load_seed_df_for_inspect(path: str) -> pd.DataFrame:
    """
    Read a seed file/folder for validation, preview, and record counts.

    This is inspection only; actual generation is handled by the designer
    module using the official Data Designer seed source.
    """
    return read_seed_for_inspection(path)


def _count_seed_records(input_path: str) -> int:
    return count_seed_records(input_path)


def _save_output(job_id: str, rows: list[dict], prefix: str, output_suffix: str = ".jsonl") -> None:
    out_path = OUTPUT_DIR / f"{prefix}_{job_id}{output_suffix}"
    out_df = pd.DataFrame(rows)
    save_output_dataframe(out_df, str(out_path))
    JOBS[job_id]["output_file"] = str(out_path)


#we can remove these if we have better config model with higher api limit

import time as _time   # avoid shadowing asyncio

def _make_per_record_config(row_df: pd.DataFrame, config_builder_factory, seed_path: str, text_field: str):
    """
    Re-build the config for a single row using DataFrameSeedSource.
    config_builder_factory is a callable(seed_path, text_field) -> config_builder
    that we use only for column definitions, then swap the seed source.
    """
    single_config = config_builder_factory(seed_path, text_field)
    # Override the seed source to be just this one row
    single_config.with_seed_dataset(dd_config.DataFrameSeedSource(df=row_df))
    return single_config


async def _preview_and_save(
    job_id: str,
    seed_path: str,
    config_builder_factory,          # callable(seed_path, text_field) -> config_builder
    text_field: str,
    prefix: str,
    expected_cols: list[str] | None = None,
    parse_judge: bool = False,
    num_records: Optional[int] = None,
) -> None:
    """
    Per-record preview loop with sleep + retry — mirrors nemo_designer3.

    For each seed row:
      1. Build a config with DataFrameSeedSource(df=<single row>)
      2. Call designer.preview(num_records=1) in a thread executor
      3. On rate-limit error: wait RETRY_WAIT seconds and retry (up to MAX_RETRIES)
      4. Sleep SLEEP_BETWEEN_RECORDS seconds before the next row
    """
    _update_job(
        job_id,
        status="running",
        started_at=datetime.utcnow().isoformat(),
        processed_records=0,
    )
    try:
        if api_key := JOBS[job_id].get("groq_api_key"):
            os.environ["GROQ_API_KEY"] = api_key

        seed_df = read_seed_for_inspection(seed_path)
        total = len(seed_df)
        if total == 0:
            _update_job(job_id, status="error", error="No valid records found in seed path")
            return

        limit = int(num_records) if num_records is not None else total
        limit = max(1, min(limit, total))

        designer = DataDesigner(model_providers=[build_groq_provider()])
        loop = asyncio.get_running_loop()
        all_rows: list[dict] = []

        for idx in range(limit):
            row_df = seed_df.iloc[[idx]].reset_index(drop=True)
            print(f"  [Record {idx+1}/{limit}] Building config for this row...")

            success = False
            for attempt in range(1, MAX_RETRIES + 1):
                try:
                    if attempt > 1:
                        print(f"  [RETRY] Attempt {attempt}/{MAX_RETRIES} — waiting {RETRY_WAIT}s...")
                        await asyncio.sleep(RETRY_WAIT)

                    single_config = config_builder_factory(seed_path, text_field)
                    single_config.with_seed_dataset(dd_config.DataFrameSeedSource(df=row_df))

                    results = await loop.run_in_executor(
                        None,
                        lambda cfg=single_config: designer.preview(cfg, num_records=1),
                    )

                    df = extract_preview_dataframe(results)
                    if df is None or df.empty:
                        print(f"  [WARN] No data returned for record {idx+1}.")
                        break

                    if parse_judge and "judge_raw" in df.columns:
                        parsed_rows = [parse_judge_output(str(x)) for x in df["judge_raw"].fillna("")]
                        parsed_df = pd.DataFrame(parsed_rows)
                        for col in parsed_df.columns:
                            df[col] = parsed_df[col]

                    if expected_cols:
                        available = [c for c in expected_cols if c in df.columns]
                        extra = [c for c in df.columns if c not in available]
                        df = df[available + extra]

                    all_rows.extend(df.to_dict(orient="records"))
                    success = True
                    print(f"  [Record {idx+1}/{limit}] ✅ Done.")
                    break

                except Exception as exc:
                    print(f"  [ERROR] Record {idx+1} attempt {attempt} failed: {exc}")

            if not success:
                print(f"  [SKIP] Record {idx+1} skipped after {MAX_RETRIES} attempts.")

            # Sleep between records (not after the last one)
            if idx < limit - 1:
                print(f"  [WAIT] Sleeping {SLEEP_BETWEEN_RECORDS}s before next record...")
                await asyncio.sleep(SLEEP_BETWEEN_RECORDS)

            _update_job(job_id, processed_records=len(all_rows))

        if not all_rows:
            _update_job(job_id, status="error", error="No records were generated")
            return

        _save_output(job_id, all_rows, prefix)
        _update_job(
            job_id,
            status="completed",
            records=all_rows,
            processed_records=len(all_rows),
            seed_records=total,
            completed_at=datetime.utcnow().isoformat(),
        )

    except Exception as exc:
        _update_job(
            job_id,
            status="error",
            error=str(exc),
            traceback=traceback.format_exc(),
            completed_at=datetime.utcnow().isoformat(),
        )



def _build_qa_config(seed_path: str, text_field: str, custom_prompts: Optional[dict]) -> Any:
    cp = custom_prompts or {}
    config_builder = make_base_config(seed_path, text_field)
    config_builder.add_column(
        dd_config.LLMTextColumnConfig(
            name="question",
            model_alias=DEFAULT_MODEL_ALIAS,
            prompt=cp.get("qa_question") or DEFAULT_PROMPTS["qa_question"],
        )
    )
    config_builder.add_column(
        dd_config.LLMTextColumnConfig(
            name="answer",
            model_alias=DEFAULT_MODEL_ALIAS,
            prompt=cp.get("qa_answer") or DEFAULT_PROMPTS["qa_answer"],
        )
    )
    return config_builder


def _build_cot_config(seed_path: str, text_field: str, custom_prompts: Optional[dict]) -> Any:
    cp = custom_prompts or {}
    config_builder = make_base_config(seed_path, text_field)
    config_builder.add_column(
        dd_config.LLMTextColumnConfig(
            name="question",
            model_alias=DEFAULT_MODEL_ALIAS,
            prompt=cp.get("cot_question") or DEFAULT_PROMPTS["cot_question"],
        )
    )
    config_builder.add_column(
        dd_config.LLMTextColumnConfig(
            name="reasoning",
            model_alias=DEFAULT_MODEL_ALIAS,
            prompt=cp.get("cot_reasoning") or DEFAULT_PROMPTS["cot_reasoning"],
        )
    )
    config_builder.add_column(
        dd_config.LLMTextColumnConfig(
            name="answer",
            model_alias=DEFAULT_MODEL_ALIAS,
            prompt=cp.get("cot_answer") or DEFAULT_PROMPTS["cot_answer"],
        )
    )
    return config_builder


def _build_custom_config(seed_path: str, text_field: str, columns: list[CustomColumn], include_qa: bool, custom_prompts: Optional[dict]) -> Any:
    # When custom prompts are not supplied, use the shared builder.
    if not custom_prompts:
        return build_custom_config(
            seed_path=seed_path,
            text_field=text_field,
            custom_columns=[c.model_dump() for c in columns],
            include_qa=include_qa,
        )

    config_builder = make_base_config(seed_path, text_field)
    added_names = ["source_text"]

    for col in columns:
        name = col.name
        desc = col.description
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
            dd_config.LLMTextColumnConfig(
                name=name,
                model_alias=DEFAULT_MODEL_ALIAS,
                prompt=prompt_text,
            )
        )
        added_names.append(name)

    if include_qa:
        cp = custom_prompts or {}
        config_builder.add_column(
            dd_config.LLMTextColumnConfig(
                name="question",
                model_alias=DEFAULT_MODEL_ALIAS,
                prompt=cp.get("qa_question") or DEFAULT_PROMPTS["qa_question"],
            )
        )
        config_builder.add_column(
            dd_config.LLMTextColumnConfig(
                name="answer",
                model_alias=DEFAULT_MODEL_ALIAS,
                prompt=cp.get("qa_answer") or DEFAULT_PROMPTS["qa_answer"],
            )
        )

    return config_builder


def _build_rlhf_config(seed_path: str, text_field: str, task_description: str) -> Any:
    return build_rlhf_config(seed_path=seed_path, text_field=text_field, task_description=task_description)


# -----------------------------------------------------------------------------
# Job runners
# -----------------------------------------------------------------------------
async def run_qa_job(
    job_id: str,
    seed_path: str,
    text_field: str,
    api_key: Optional[str],
    custom_prompts: Optional[dict] = None,
    num_records: Optional[int] = None,
) -> None:
    input_path = _normalize_seed_path(seed_path)
    if api_key:
        JOBS[job_id]["groq_api_key"] = api_key

    await _preview_and_save(
        job_id=job_id,
        seed_path=input_path,
        config_builder_factory=lambda sp, tf: _build_qa_config(sp, tf, custom_prompts),
        text_field=text_field,
        prefix="qa",
        expected_cols=["source_text", "question", "answer", "meta_data"],
        num_records=num_records,
    )


async def run_cot_job(
    job_id: str,
    seed_path: str,
    text_field: str,
    api_key: Optional[str],
    custom_prompts: Optional[dict] = None,
    num_records: Optional[int] = None,
) -> None:
    input_path = _normalize_seed_path(seed_path)
    if api_key:
        JOBS[job_id]["groq_api_key"] = api_key

    await _preview_and_save(
        job_id=job_id,
        seed_path=input_path,
        config_builder_factory=lambda sp, tf: _build_cot_config(sp, tf, custom_prompts),
        text_field=text_field,
        prefix="cot",
        expected_cols=["source_text", "question", "reasoning", "answer", "meta_data"],
        num_records=num_records,
    )


async def run_custom_job(
    job_id: str,
    seed_path: str,
    text_field: str,
    columns: list[CustomColumn],
    include_qa: bool,
    api_key: Optional[str],
    custom_prompts: Optional[dict] = None,
    num_records: Optional[int] = None,
) -> None:
    input_path = _normalize_seed_path(seed_path)
    if api_key:
        JOBS[job_id]["groq_api_key"] = api_key

    expected = ["source_text"] + [c.name for c in columns] + (["question", "answer", "meta_data"] if include_qa else [])
    await _preview_and_save(
        job_id=job_id,
        seed_path=input_path,
        config_builder_factory=lambda sp, tf: _build_custom_config(sp, tf, columns, include_qa, custom_prompts),
        text_field=text_field,
        prefix="custom",
        expected_cols=expected,
        num_records=num_records,
    )


async def run_rlhf_job(
    job_id: str,
    seed_path: str,
    text_field: str,
    task_description: str,
    api_key: Optional[str],
    num_records: Optional[int] = None,
) -> None:
    input_path = _normalize_seed_path(seed_path)
    if api_key:
        JOBS[job_id]["groq_api_key"] = api_key

    await _preview_and_save(
        job_id=job_id,
        seed_path=input_path,
        config_builder_factory=lambda sp, tf: _build_rlhf_config(sp, tf, task_description),
        text_field=text_field,
        prefix="rlhf",
        expected_cols=[
            "source_text",
            "response_a", "response_b", "response_c",
            "judge_raw",
            "judge_score_a", "judge_score_b", "judge_score_c",
            "judge_best", "judge_worst", "judge_reason", "meta_data",
        ],
        parse_judge=True,
        num_records=num_records,
    )


# -----------------------------------------------------------------------------
# Routes
# -----------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    ui_path = Path("./index.html")
    if ui_path.exists():
        return HTMLResponse(ui_path.read_text(encoding="utf-8"))
    return HTMLResponse(
        "<h1>UI not found — place index.html next to server.py</h1>",
        status_code=404,
    )


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "groq_key_set": bool(os.environ.get("GROQ_API_KEY")),
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.get("/api/prompts")
async def get_default_prompts():
    return DEFAULT_PROMPTS


def _store_uploaded_file(uploaded: UploadFile, folder_name: Optional[str] = None) -> Path:
    if folder_name is None:
        folder_name = str(uuid.uuid4())
    safe_folder = folder_name.strip().replace("\\", "_").replace("/", "_")
    target_dir = JSONL_DIR / safe_folder
    target_dir.mkdir(parents=True, exist_ok=True)

    dest = target_dir / uploaded.filename
    return dest


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    """
    Accept a local JSONL / Parquet file and store it in a seed-path friendly
    layout. The returned `seed_path` can be passed directly to the generate
    endpoints and to the patched designer.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")

    ext = Path(file.filename).suffix.lower()
    if ext not in {".jsonl", ".parquet"}:
        raise HTTPException(status_code=400, detail="Only .jsonl or .parquet files are accepted")

    run_id = str(uuid.uuid4())
    run_dir = JSONL_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    dest = run_dir / file.filename

    content = await file.read()
    dest.write_bytes(content)

    df = _load_seed_df_for_inspect(str(dest))
    if df.empty:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise HTTPException(status_code=422, detail="No valid records found in uploaded file")

    return {
        "run_id": run_id,
        "seed_path": str(dest),
        "original_name": file.filename,
        "record_count": len(df),
        "columns": list(df.columns),
        "preview": df.head(10).to_dict(orient="records"),
    }


@app.get("/api/detect")
async def auto_detect_seed():
    """
    Detect a local input.jsonl / input.parquet file from the server directory
    and copy it into Curator-compatible storage.
    """
    candidates = []
    candidates.extend(sorted(Path(".").glob("input*.jsonl")))
    candidates.extend(sorted(Path(".").glob("input*.parquet")))

    for path in candidates:
        if not path.is_file():
            continue

        df = _load_seed_df_for_inspect(str(path))
        if df.empty:
            continue

        run_id = path.stem
        run_dir = JSONL_DIR / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        dest = run_dir / path.name
        shutil.copy(path, dest)

        return {
            "run_id": run_id,
            "seed_path": str(dest),
            "original_name": path.name,
            "record_count": len(df),
            "columns": list(df.columns),
            "preview": df.head(10).to_dict(orient="records"),
        }

    raise HTTPException(
        status_code=404,
        detail="No input*.jsonl or input*.parquet file found in server directory",
    )


@app.post("/api/generate/qa")
async def generate_qa(req: QARequest, background_tasks: BackgroundTasks):
    seed_path = _normalize_seed_path(req.seed_path)
    total = _count_seed_records(seed_path)

    job_id = str(uuid.uuid4())
    JOBS[job_id] = {
        "job_id": job_id,
        "mode": "qa",
        "status": "queued",
        "seed_path": seed_path,
        "text_field": req.text_field,
        "seed_records": total,
        "created_at": datetime.utcnow().isoformat(),
        "groq_api_key": req.groq_api_key,
    }

    background_tasks.add_task(
        run_qa_job,
        job_id, req.seed_path, req.text_field, req.groq_api_key, req.custom_prompts, req.num_records,
    )
    return {
        "job_id": job_id,
        "status": "queued",
        "seed_records": total,
        "seed_path": seed_path,
        "poll": f"/api/jobs/{job_id}",
    }


@app.post("/api/generate/cot")
async def generate_cot(req: QARequest, background_tasks: BackgroundTasks):
    seed_path = _normalize_seed_path(req.seed_path)
    total = _count_seed_records(seed_path)

    job_id = str(uuid.uuid4())
    JOBS[job_id] = {
        "job_id": job_id,
        "mode": "cot",
        "status": "queued",
        "seed_path": seed_path,
        "text_field": req.text_field,
        "seed_records": total,
        "created_at": datetime.utcnow().isoformat(),
        "groq_api_key": req.groq_api_key,
    }

    background_tasks.add_task(
        run_cot_job,
        job_id, req.seed_path, req.text_field, req.groq_api_key, req.custom_prompts, req.num_records,
    )
    return {
        "job_id": job_id,
        "status": "queued",
        "seed_records": total,
        "seed_path": seed_path,
        "poll": f"/api/jobs/{job_id}",
    }


@app.post("/api/generate/custom")
async def generate_custom(req: CustomRequest, background_tasks: BackgroundTasks):
    seed_path = _normalize_seed_path(req.seed_path)
    total = _count_seed_records(seed_path)

    job_id = str(uuid.uuid4())
    JOBS[job_id] = {
        "job_id": job_id,
        "mode": "custom",
        "status": "queued",
        "seed_path": seed_path,
        "text_field": req.text_field,
        "columns": [c.model_dump() for c in req.columns],
        "include_qa": req.include_qa,
        "seed_records": total,
        "created_at": datetime.utcnow().isoformat(),
        "groq_api_key": req.groq_api_key,
    }

    background_tasks.add_task(
        run_custom_job,
        job_id, req.seed_path, req.text_field, req.columns, req.include_qa,
        req.groq_api_key, req.custom_prompts, req.num_records,
    )
    return {
        "job_id": job_id,
        "status": "queued",
        "seed_records": total,
        "seed_path": seed_path,
        "poll": f"/api/jobs/{job_id}",
    }


@app.post("/api/generate/rlhf")
async def generate_rlhf(req: RLHFRequest, background_tasks: BackgroundTasks):
    seed_path = _normalize_seed_path(req.seed_path)
    total = _count_seed_records(seed_path)

    job_id = str(uuid.uuid4())
    JOBS[job_id] = {
        "job_id": job_id,
        "mode": "rlhf",
        "status": "queued",
        "seed_path": seed_path,
        "text_field": req.text_field,
        "task": req.task_description,
        "seed_records": total,
        "created_at": datetime.utcnow().isoformat(),
        "groq_api_key": req.groq_api_key,
    }

    background_tasks.add_task(
        run_rlhf_job,
        job_id, req.seed_path, req.text_field, req.task_description, req.groq_api_key, req.num_records,
    )
    return {
        "job_id": job_id,
        "status": "queued",
        "seed_records": total,
        "seed_path": seed_path,
        "poll": f"/api/jobs/{job_id}",
    }


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return job


@app.get("/api/jobs")
async def list_jobs():
    return [{k: v for k, v in job.items() if k != "records"} for job in JOBS.values()]


# -----------------------------------------------------------------------------
# Dev entry-point
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    print("\n  NeMo DataDesigner Server")
    print(f"  GROQ_API_KEY set : {bool(os.environ.get('GROQ_API_KEY'))}")
    print("  UI               : http://localhost:8000")
    print("  API docs          : http://localhost:8000/docs\n")
    uvicorn.run("server_aligned1:app", host="0.0.0.0", port=8000, reload=True)
