#!/usr/bin/env python3
"""Write the verdicts of 07_verify.py into the database, after a backup. Without --write, only count the changes.

    python scripts/08_apply_verdicts.py --db data/baselines.db --verify data/verify --write
"""
import argparse
import collections
from pathlib import Path

from baselinedb import db as database
from baselinedb import verdicts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--verify", type=Path, default=Path("data/verify"), help="output directory of 07_verify.py")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    database.refuse_if_open(a.db)
    with database.connect_readonly(a.db) as db:
        updates = verdicts.plan(db, a.verify)
    print("actions:", dict(collections.Counter(u["verify_action"] for u in updates.values())))
    print("changed fields:", dict(collections.Counter(
        f for u in updates.values() for f in (u.get("verify_changed") or "").split(",") if f).most_common()))
    if a.write:
        database.backup(a.db, "before-verdicts")
        with database.connect(a.db) as db:
            verdicts.apply(db, updates)
            print(f"{len(updates)} rows updated; {verdicts.label_agentic(db)} rows labelled agentic")


if __name__ == "__main__":
    main()
