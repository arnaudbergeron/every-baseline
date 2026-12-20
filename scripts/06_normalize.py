#!/usr/bin/env python3
"""Fill score_pct, score_scale and model_id for every row. Run it after each extraction, before 07_verify.py.

    python scripts/06_normalize.py --db data/baselines.db
"""
import argparse
import sys
from pathlib import Path

from baselinedb import db as database
from baselinedb.model_ids import canonical_id
from baselinedb.scores import normalize_scores


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, required=True)
    a = ap.parse_args()
    with database.connect(a.db) as db:
        if db.execute("SELECT 1 FROM results WHERE verify_action IS NOT NULL LIMIT 1").fetchone():
            sys.exit("verdicts were applied to this database; normalising again would undo their scale corrections")
        print("score scales:", dict(normalize_scores(db)))
        names = [r["base_model"] for r in db.execute("SELECT DISTINCT base_model FROM results")]
        db.executemany("UPDATE results SET model_id = ? WHERE base_model IS ?", [(canonical_id(n), n) for n in names])
        rows, with_id, models = db.execute(
            "SELECT count(*), count(model_id), count(DISTINCT model_id) FROM results").fetchone()
    print(f"model ids: {with_id} of {rows} rows, {len(names)} printed names, {models} models")


if __name__ == "__main__":
    main()
