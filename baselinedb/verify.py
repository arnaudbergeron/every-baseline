"""Check extracted rows against their paper, one table per request.

Only rows that can affect a comparison are checked: rows that are comparable, or excluded as `verifier` or `pipeline`
(the two exclusions most often applied by mistake), in a cell with at least two papers. The cell is taken loosely here,
so that a misnamed row still meets its neighbours. The verifier sees the paper text, all such rows of one table and an
offline name lookup; it reasons first and then writes, for each row, a verdict and the corrected row.
"""
import asyncio
import collections
import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path

from baselinedb.config import HTML_CACHE, PROMPTS
from baselinedb.db import connect_readonly
from baselinedb.llm import count_tokens, json_format, make_client, served_context
from baselinedb.lookup import lookup
from baselinedb.names import benchmark_key, model_key
from baselinedb.postprocess import NOT_BENCHMARK, NOT_MODEL
from baselinedb.text import paper_body

SYSTEM_PROMPT = (PROMPTS / "verification.txt").read_text()
PROMPT_SHA = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:12]

# The fields of a row shown to the verifier.
SHOWN = ["arxiv_id", "base_model", "benchmark", "score", "metric", "score_pct", "score_scale", "aggregation", "k",
         "turns", "eval_setting", "table_caption", "notes", "score_source", "sample", "excluded_reason", "precision"]
CHECKED_EXCLUSIONS = ("", "verifier", "pipeline")
VARIANT_WORDS = {"instruct", "base", "chat", "it", "pt", "sft", "hf"}
MIN_OUTPUT_TOKENS = 4096

_REASON = {"type": ["string", "null"], "enum": [None, "intervention", "prompt_variant", "verifier", "pipeline",
                                                "multi_checkpoint", "other"]}
_CELL = {
    "base_model": {"type": "string"},
    "benchmark": {"type": "string"},
    "sample": {"enum": ["full", "random_sample", "other_modif"]},
    "score": {"type": "number"},
    "metric": {"type": ["string", "null"]},
    "score_scale": {"enum": ["percent", "fraction", "raw"]},
    "aggregation": {"enum": ["mean@1", "maj@k", "pass@k"]},
    "k": {"type": ["integer", "null"]},
    "turns": {"enum": ["single", "multi"]},
    "excluded_reason": _REASON,
    "precision": {"type": ["string", "null"]},
}


def _object(properties: dict) -> dict:
    return {"type": "object", "additionalProperties": False, "required": list(properties), "properties": properties}


def response_schema(row_ids: list[str]) -> dict:
    """One entry per row: the evidence first, then the verdict, then the row as it should be."""
    return _object({"rows": {"type": "array", "items": _object({
        "row_id": {"enum": row_ids},
        "evidence": {"type": "string"},
        "verdict": {"enum": ["correct", "wrong", "unsure"]},
        "error_type": {"type": ["string", "null"], "enum": [
            None, "number_not_found", "wrong_model", "wrong_benchmark", "not_a_score", "trained",
            "wrong_aggregation", "wrong_scale", "other"]},
        "excluded_reason": _REASON,
        "action": {"enum": ["keep", "fix", "no_row"]},
        "cell": {"anyOf": [{"type": "null"}, _object(_CELL)]},
    })}})


# ---------------------------------------------------------------- choose the rows
def _loose_cell(r: sqlite3.Row) -> tuple:
    """The cell of a row without base / instruct words in the model and without qualifiers in the benchmark."""
    words, size, active = model_key(r["base_model"]).split("#")
    words = "|".join(w for w in words.split("|") if w not in VARIANT_WORDS)
    plain = re.sub(r"\([^)]*\)", "", r["benchmark"] or "").strip()
    return (words, size, active, benchmark_key(plain or r["benchmark"]), r["aggregation"],
            r["k"] if r["aggregation"] in ("maj@k", "pass@k") else None, r["turns"])


def _in_scope(r: sqlite3.Row) -> bool:
    return ((r["excluded_reason"] or "") in CHECKED_EXCLUSIONS
            and (r["excluded_reason"] or not (benchmark_key(r["benchmark"]) in NOT_BENCHMARK
                                              or model_key(r["base_model"]) in NOT_MODEL)))


def select(db_path: str, out: Path) -> dict:
    """Write the tables to check, their rows and the paper texts to <out>/inputs.db."""
    out.mkdir(parents=True, exist_ok=True)
    inputs = out / "inputs.db"
    if inputs.exists():
        raise FileExistsError(f"{inputs} exists; the verdicts refer to its table ids, so move both away to start over")
    with connect_readonly(db_path) as db:
        papers = collections.defaultdict(set)
        cells = {}
        for r in db.execute("SELECT id, arxiv_id, base_model, benchmark, aggregation, k, turns, excluded_reason "
                            "FROM results"):
            if _in_scope(r):
                cells[r["id"]] = _loose_cell(r)
                papers[cells[r["id"]]].add(r["arxiv_id"])
        keep = {i for i, cell in cells.items() if len(papers[cell]) >= 2}

        tables: dict[tuple, list] = {}
        for r in db.execute("SELECT id, " + ", ".join(SHOWN) + " FROM results "
                            "ORDER BY arxiv_id, coalesce(table_caption, ''), id"):
            if r["id"] in keep:
                tables.setdefault((r["arxiv_id"], r["table_caption"] or ""), []).append(r)

        o = sqlite3.connect(inputs)
        o.executescript("""
            CREATE TABLE meta (prompt_sha TEXT, n_tables INTEGER, n_rows INTEGER);
            CREATE TABLE tables (table_id TEXT PRIMARY KEY, arxiv_id TEXT, caption TEXT, n_rows INTEGER);
            CREATE TABLE rows (row_id TEXT PRIMARY KEY, table_id TEXT, results_id INTEGER, shown TEXT);
            CREATE TABLE papers (arxiv_id TEXT PRIMARY KEY, text TEXT);""")
        for i, ((arxiv_id, caption), rows) in enumerate(tables.items()):
            table_id = f"T{i:06d}"
            o.execute("INSERT INTO tables VALUES (?, ?, ?, ?)", (table_id, arxiv_id, caption, len(rows)))
            o.executemany("INSERT INTO rows VALUES (?, ?, ?, ?)", [
                (f"{table_id}.{j:03d}", table_id, r["id"],
                 json.dumps({f: r[f] for f in SHOWN}, ensure_ascii=False)) for j, r in enumerate(rows)])
        for arxiv_id in dict.fromkeys(a for a, _ in tables):
            (text,) = db.execute("SELECT html_text FROM raw_content WHERE arxiv_id = ?", [arxiv_id]).fetchone()
            o.execute("INSERT INTO papers VALUES (?, ?)", (arxiv_id, paper_body(text)))
        o.execute("INSERT INTO meta VALUES (?, ?, ?)", (PROMPT_SHA, len(tables), len(keep)))
        o.commit()
        o.close()
    return {"rows": len(keep), "tables": len(tables), "papers": len({a for a, _ in tables})}


# ---------------------------------------------------------------- ask
def user_message(table_id: str, arxiv_id: str, caption: str, rows: list[dict], text: str, html_cache: str) -> str:
    listed = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
    return (f"Paper text (arXiv {arxiv_id}):\n\n{text}\n\n---\nTable to audit ({table_id}, {len(rows)} rows; "
            f"caption as stored: {caption!r}):\n{listed}\n\nNAME LOOKUP (offline):\n"
            + lookup(rows, arxiv_id, html_cache))


async def verify_table(client, model: str, context: int, user: str, row_ids: list[str]) -> dict:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    budget = context - await count_tokens(client, model, messages, thinking=True) - 1024
    if budget < MIN_OUTPUT_TOKENS:
        return {"error": "prompt too long"}
    start = time.time()
    response = await client.chat.completions.create(
        model=model, messages=messages, max_tokens=budget,
        temperature=1.0, top_p=0.95,        # the model's own defaults
        response_format=json_format("table_audit", response_schema(row_ids)),
        extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": True}})
    choice = response.choices[0]
    try:
        out = json.loads(choice.message.content or "")
    except json.JSONDecodeError:
        return {"error": f"incomplete answer ({choice.finish_reason})"}
    return {**out, "reasoning": getattr(choice.message, "reasoning", None), "finish_reason": choice.finish_reason,
            "output_tokens": response.usage.completion_tokens, "seconds": round(time.time() - start, 1)}


def load_verdicts(out: Path) -> dict[str, dict]:
    """The last finished answer for each table. A line cut by a killed job is skipped."""
    done = {}
    path = out / "verdicts.jsonl"
    if path.exists():
        with path.open(errors="ignore") as fh:
            for line in fh:
                try:
                    answer = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "error" not in answer:
                    done[answer["table_id"]] = answer
    return done


async def run(out: Path, base_url: str, model: str, concurrency: int, stop_after: float, drain: float, timeout: float,
              html_cache: str = HTML_CACHE) -> None:
    """Check every table without a finished answer, appending one line per table to <out>/verdicts.jsonl.

    No table starts after `stop_after` seconds. Those in flight get `drain` more seconds and are then dropped; the next
    run redoes them."""
    with connect_readonly(out / "inputs.db") as db:
        if db.execute("SELECT prompt_sha FROM meta").fetchone()[0] != PROMPT_SHA:
            raise RuntimeError("prompts/verification.txt changed since `select`")
        done = load_verdicts(out)
        # In paper order: the tables of a paper share the start of their prompt, which the server caches.
        queue = collections.deque(r for r in db.execute("SELECT * FROM tables ORDER BY table_id").fetchall()
                                  if r["table_id"] not in done)
        print(f"{len(done)} tables done, {len(queue)} to go", flush=True)
        client, context = make_client(base_url, timeout), served_context(base_url)
        start, finished = time.time(), collections.Counter()

        async def check(t: sqlite3.Row) -> dict:
            rows = [{"row_id": r["row_id"], **json.loads(r["shown"])} for r in
                    db.execute("SELECT row_id, shown FROM rows WHERE table_id = ? ORDER BY row_id", [t["table_id"]])]
            (text,) = db.execute("SELECT text FROM papers WHERE arxiv_id = ?", [t["arxiv_id"]]).fetchone()
            user = user_message(t["table_id"], t["arxiv_id"], t["caption"], rows, text, html_cache)
            return await verify_table(client, model, context, user, [r["row_id"] for r in rows])

        async def worker():
            while queue and time.time() - start < stop_after:
                t = queue.popleft()
                try:
                    answer = await check(t)
                except Exception as exc:  # noqa: BLE001 (one table must not stop the run)
                    answer = {"error": f"{type(exc).__name__}: {exc}"[:500]}
                log.write(json.dumps({"table_id": t["table_id"], "arxiv_id": t["arxiv_id"], **answer},
                                     ensure_ascii=False) + "\n")
                log.flush()
                finished["error" if "error" in answer else "ok"] += 1
                if finished.total() % 50 == 0:
                    print(f"{dict(finished)} after {(time.time() - start) / 60:.0f} min", flush=True)

        with (out / "verdicts.jsonl").open("a") as log:
            workers = [asyncio.create_task(worker()) for _ in range(concurrency)]
            _, late = await asyncio.wait(workers, timeout=stop_after + drain)
            for w in late:
                w.cancel()
            await asyncio.gather(*late, return_exceptions=True)
    print(f"stopped: {dict(finished)}, {len(late)} dropped in flight, {len(queue)} not started", flush=True)
