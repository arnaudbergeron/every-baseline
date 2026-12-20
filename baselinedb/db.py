"""The SQLite database that every step reads and writes.

  papers        one row per paper, with its progress (fetch_status, extraction_status)
  raw_content   the text of each paper
  results       one row per score of a released checkpoint
  paper_meta    what the extraction said about the paper as a whole
  paper_hardware  accelerators the paper names

Only one process may write a database at a time, and none should read it meanwhile from another machine: SQLite locks do
not work across the nodes of a network file system.
"""
import json
import sqlite3
import sys
from contextlib import contextmanager
from pathlib import Path

from baselinedb.postprocess import finalize

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    arxiv_id          TEXT PRIMARY KEY,
    title             TEXT,
    authors           TEXT,
    abstract          TEXT,
    published_date    TEXT,
    discovery_source  TEXT,
    html_version      INTEGER,
    fetch_status      TEXT DEFAULT 'pending',   -- pending | fetched | fetch_failed | skipped_image
    extraction_status TEXT DEFAULT 'pending',   -- pending | extracted | extraction_failed
    extraction_error  TEXT
);
CREATE TABLE IF NOT EXISTS raw_content (
    arxiv_id    TEXT PRIMARY KEY REFERENCES papers(arxiv_id),
    html_url    TEXT,
    html_text   TEXT
);
CREATE TABLE IF NOT EXISTS results (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    arxiv_id              TEXT REFERENCES papers(arxiv_id),
    paper_title           TEXT,
    -- what was measured
    base_model            TEXT,      -- checkpoint name
    model_id              TEXT,      -- canonical checkpoint id (model_ids.py)
    benchmark             TEXT,
    score                 REAL,      -- as printed
    score_pct             REAL,      -- on a 0-100 scale; NULL when the score is not a percentage
    score_scale           TEXT,      -- percent | fraction | raw | zero
    metric                TEXT,
    metric_printed        TEXT,      -- before normalisation
    aggregation           TEXT,      -- mean@1 | maj@k | pass@k
    k                     INTEGER,
    turns                 TEXT,      -- single | multi
    sample                TEXT,      -- full | random_sample | other_modif
    subset_size           INTEGER,
    excluded_reason       TEXT,      -- why the score cannot be compared across papers
    score_source          TEXT,      -- measured_here | cited
    -- how it was measured; NULL = the paper does not say
    eval_setting          TEXT NOT NULL DEFAULT 'default',
    eval_detail           TEXT,
    is_primary            INTEGER,
    sampling_temperature  REAL,
    sampling_top_p        REAL,
    sampling_top_k        INTEGER,
    sampling_n            INTEGER,
    max_response_length   INTEGER,
    num_few_shot          INTEGER,
    thinking_mode         TEXT,
    precision             TEXT,
    inference_engine      TEXT,
    answer_extraction     TEXT,
    prompt_format         TEXT,
    -- where it was read
    table_caption         TEXT,
    notes                 TEXT,
    extraction_model      TEXT,
    -- written by 08_apply_verdicts.py; NULL = not checked
    verify_action         TEXT,      -- keep | fix | no_row
    verify_verdict        TEXT,
    verify_error_type     TEXT,
    verify_table          TEXT,
    verify_changed        TEXT,      -- corrected fields
    pre_verify            TEXT       -- their values before the correction (JSON)
);
-- One row per measurement: postprocess.KEY_FIELDS, with NULLs made comparable.
CREATE UNIQUE INDEX IF NOT EXISTS results_measurement ON results(
    arxiv_id, COALESCE(base_model, ''), COALESCE(benchmark, ''), COALESCE(metric, ''), eval_setting,
    COALESCE(aggregation, ''), COALESCE(k, -1), COALESCE(turns, ''), COALESCE(score, -1e308));
CREATE INDEX IF NOT EXISTS results_benchmark ON results(benchmark);
CREATE INDEX IF NOT EXISTS results_model ON results(model_id);
CREATE TABLE IF NOT EXISTS paper_meta (
    arxiv_id              TEXT PRIMARY KEY REFERENCES papers(arxiv_id),
    extraction_notes      TEXT,
    has_image_only_tables INTEGER,
    models                TEXT,      -- names decided before the tables (JSON)
    benchmarks            TEXT,
    finish_reason         TEXT,
    output_tokens         INTEGER,
    extraction_model      TEXT
);
CREATE TABLE IF NOT EXISTS paper_hardware (
    arxiv_id   TEXT REFERENCES papers(arxiv_id),
    gpu_type   TEXT,
    gpu_count  INTEGER,
    used_for   TEXT,                 -- evaluation | training | both | unstated
    evidence   TEXT
);
"""

# Columns of `results` copied from a record as they are.
RECORD_FIELDS = [
    "base_model", "benchmark", "score", "metric", "metric_printed", "aggregation", "k", "turns", "sample",
    "subset_size", "excluded_reason", "score_source", "eval_detail", "sampling_temperature", "sampling_top_p",
    "sampling_top_k", "sampling_n", "max_response_length", "num_few_shot", "thinking_mode", "precision",
    "inference_engine", "answer_extraction", "prompt_format", "table_caption", "notes"]


def create(path: str | Path) -> None:
    """Create the database, or add what is missing to an existing one."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with connect(path) as db:
        db.executescript(SCHEMA)


@contextmanager
def connect(path: str | Path):
    """A connection that commits on success and rolls back on any error, interruptions included."""
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    try:
        yield db
        db.commit()
    except BaseException:
        db.rollback()
        raise
    finally:
        db.close()


@contextmanager
def connect_readonly(path: str | Path):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        yield db
    finally:
        db.close()


def refuse_if_open(path: str | Path) -> None:
    """Stop when another process may be writing the database."""
    wal = Path(f"{path}-wal")
    if wal.exists() and wal.stat().st_size:
        sys.exit(f"{wal} is not empty: another process may be writing this database")


def backup(path: str | Path, suffix: str) -> Path:
    """Copy the database to <path>.<suffix>; an existing copy is kept."""
    copy = Path(f"{path}.{suffix}")
    if not copy.exists():
        with connect_readonly(path) as src:
            dst = sqlite3.connect(copy)
            src.backup(dst)
            dst.close()
        print(f"backup: {copy}")
    return copy


def insert(db: sqlite3.Connection, table: str, row: dict, verb: str = "INSERT") -> int:
    cursor = db.execute(f"{verb} INTO {table} ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
                        list(row.values()))
    return cursor.rowcount


def save_results(db: sqlite3.Connection, arxiv_id: str, title: str, records: list[dict], model: str) -> int:
    """Replace the rows of a paper with those of a new extraction; returns how many were kept."""
    db.execute("DELETE FROM results WHERE arxiv_id = ?", [arxiv_id])
    return sum(insert(db, "results", {
        "arxiv_id": arxiv_id, "paper_title": title, **{f: r.get(f) for f in RECORD_FIELDS},
        "eval_setting": r.get("eval_setting") or "default", "is_primary": int(bool(r.get("is_primary"))),
        "extraction_model": model}, "INSERT OR IGNORE") for r in finalize(records))


def save_meta(db: sqlite3.Connection, arxiv_id: str, meta: dict, model: str) -> None:
    def as_json(value):
        return None if value is None else json.dumps(value)
    insert(db, "paper_meta", {
        "arxiv_id": arxiv_id, "extraction_notes": meta.get("extraction_notes"),
        "has_image_only_tables": meta.get("has_image_only_tables"),
        "models": as_json(meta.get("models")), "benchmarks": as_json(meta.get("benchmarks")),
        "finish_reason": meta.get("finish_reason"), "output_tokens": meta.get("output_tokens"),
        "extraction_model": model}, "INSERT OR REPLACE")
    db.execute("DELETE FROM paper_hardware WHERE arxiv_id = ?", [arxiv_id])
    for h in meta.get("hardware") or []:
        insert(db, "paper_hardware", {"arxiv_id": arxiv_id, **{f: h.get(f) for f in (
            "gpu_type", "gpu_count", "used_for", "evidence")}})


def set_extraction_status(db: sqlite3.Connection, arxiv_id: str, status: str, error: str | None = None) -> None:
    db.execute("UPDATE papers SET extraction_status = ?, extraction_error = ? WHERE arxiv_id = ?",
               [status, error, arxiv_id])
