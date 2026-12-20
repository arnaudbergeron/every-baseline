"""Write the verifier's verdicts into the results table. Rows are labelled, never deleted.

  keep    nothing changes
  fix     the corrected fields replace the row's; `pre_verify` keeps the old values
  no_row  excluded_reason = 'verify_no_row'

A corrected row that becomes identical to another row of the paper gets excluded_reason = 'verify_duplicate' instead.
"""
import collections
import json
import sqlite3
from pathlib import Path

from baselinedb.agentic import REASON as AGENTIC, is_agentic
from baselinedb.db import connect_readonly
from baselinedb.model_ids import canonical_id
from baselinedb.postprocess import row_key
from baselinedb.scores import to_percent
from baselinedb.verify import load_verdicts

FIELDS = ["base_model", "benchmark", "score", "metric", "score_scale", "aggregation", "k", "turns", "excluded_reason",
          "sample", "precision"]


def _same(a, b) -> bool:
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return (None if a == "" else a) == (None if b == "" else b)


def _key(r: dict) -> tuple:
    return r["arxiv_id"], *row_key(r)


def _exclude(row: dict, reason: str, changed: str) -> dict:
    return {"excluded_reason": reason, "verify_changed": changed,
            "pre_verify": json.dumps({"excluded_reason": row["excluded_reason"]})}


def _fix(row: dict, cell: dict, keys: collections.Counter) -> dict:
    """The columns to update for a corrected row. `keys` counts the rows holding each key, and is kept up to date."""
    changed = [f for f in FIELDS if f in cell and not _same(row[f], cell[f])]
    if not changed:
        return {}
    new = row | {f: cell[f] for f in changed}
    if _key(new) != _key(row) and keys[_key(new)] > 0:
        return _exclude(row, "verify_duplicate", "duplicate")
    keys[_key(row)] -= 1
    keys[_key(new)] += 1
    if new["sample"] == "other_modif" and not new["excluded_reason"]:
        new["excluded_reason"] = "other_modif"
        if "excluded_reason" not in changed:
            changed.append("excluded_reason")
    update = {f: new[f] for f in changed}
    if "base_model" in changed:
        update["model_id"] = canonical_id(new["base_model"])
    if "score" in changed or "score_scale" in changed:
        update["score_pct"] = to_percent(new["score"], new["score_scale"])
    before = {f: row[f] for f in update}
    return update | {"verify_changed": ",".join(changed), "pre_verify": json.dumps(before, ensure_ascii=False)}


def plan(db: sqlite3.Connection, verify_dir: Path) -> dict[int, dict]:
    """{results.id: columns to update}"""
    with connect_readonly(verify_dir / "inputs.db") as inputs:
        results_id = dict(tuple(r) for r in inputs.execute("SELECT row_id, results_id FROM rows"))
    verdicts = {results_id[v["row_id"]]: (table_id, v)
                for table_id, answer in load_verdicts(verify_dir).items() for v in answer["rows"]}
    rows = [dict(r) for r in db.execute(
        "SELECT id, arxiv_id, eval_setting, model_id, score_pct, " + ", ".join(FIELDS) + " FROM results")]
    keys = collections.Counter(_key(r) for r in rows)
    updates = {}
    for row in rows:
        if row["id"] not in verdicts:
            continue
        table_id, v = verdicts[row["id"]]
        update = {"verify_action": v["action"], "verify_verdict": v["verdict"], "verify_error_type": v["error_type"],
                  "verify_table": table_id}
        if v["action"] == "no_row":
            update |= _exclude(row, "verify_no_row", "excluded_reason")
        elif v["action"] == "fix":
            update |= _fix(row, v["cell"] or {}, keys)
        updates[row["id"]] = update
    return updates


def apply(db: sqlite3.Connection, updates: dict[int, dict]) -> None:
    if db.execute("SELECT 1 FROM results WHERE verify_action IS NOT NULL LIMIT 1").fetchone():
        raise RuntimeError("verdicts were already applied to this database; restore the backup to apply them again")
    for row_id, update in updates.items():
        db.execute("UPDATE results SET " + ", ".join(f"{c} = ?" for c in update) + " WHERE id = ?",
                   [*update.values(), row_id])


def label_agentic(db: sqlite3.Connection) -> int:
    """Exclude the agentic benchmarks again, since a correction can change a benchmark's name."""
    ids = [r["id"] for r in db.execute("SELECT id, benchmark, excluded_reason FROM results")
           if r["excluded_reason"] in (None, "", "prompt_variant") and is_agentic(r["benchmark"])]
    db.executemany("UPDATE results SET excluded_reason = ? WHERE id = ?", [(AGENTIC, i) for i in ids])
    return len(ids)
