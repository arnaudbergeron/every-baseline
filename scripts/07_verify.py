#!/usr/bin/env python3
"""Check the extracted rows against their paper, one table per request. Nothing is written to the database.

    python scripts/07_verify.py select --db data/baselines.db --out data/verify     # choose the rows, freeze the inputs
    python scripts/07_verify.py run --out data/verify                               # needs the server; resumes
    python scripts/07_verify.py status --out data/verify
"""
import argparse
import asyncio
from pathlib import Path

from baselinedb import db as database
from baselinedb import verify
from baselinedb.config import BASE_URL, HTML_CACHE, MODEL


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["select", "run", "status"])
    ap.add_argument("--out", type=Path, default=Path("data/verify"))
    ap.add_argument("--db", type=Path, help="select: the database to check")
    ap.add_argument("--base-url", default=BASE_URL)
    ap.add_argument("--model", default=MODEL, help="the name the server gives the model")
    ap.add_argument("--cache", default=HTML_CACHE, help="arXiv HTML cache, read for the links of each paper")
    ap.add_argument("--concurrency", type=int, default=48, help="tables in flight")
    ap.add_argument("--timeout", type=float, default=3000, help="seconds per table")
    ap.add_argument("--stop-after", type=float, default=float("inf"), help="seconds after which no table starts")
    ap.add_argument("--drain", type=float, default=600, help="seconds the tables in flight then get")
    a = ap.parse_args()
    if a.step == "select":
        if not a.db:
            ap.error("select needs --db")
        database.refuse_if_open(a.db)
        print(verify.select(a.db, a.out))
    elif a.step == "run":
        asyncio.run(verify.run(a.out, a.base_url, a.model, a.concurrency, a.stop_after, a.drain, a.timeout, a.cache))
    else:
        with database.connect_readonly(a.out / "inputs.db") as db:
            (total,) = db.execute("SELECT n_tables FROM meta").fetchone()
        print(f"{len(verify.load_verdicts(a.out))} of {total} tables done")


if __name__ == "__main__":
    main()
