#!/usr/bin/env python3
"""Harvest arXiv metadata over OAI-PMH, one file per month. Run the same command again to resume.

    python scripts/01_harvest_metadata.py --start 2025-01 --end 2026-09-30
"""
import argparse
import datetime as dt
from pathlib import Path

from baselinedb.metadata import harvest, month_windows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="cs", help="OAI set")
    ap.add_argument("--start", default="2025-01", help="first month, YYYY-MM")
    ap.add_argument("--end", type=dt.date.fromisoformat, default=dt.date.today(), help="last day (default: today)")
    ap.add_argument("--out", type=Path, default=Path("data/oai"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for label, start, end in month_windows(a.start, a.end):
        out = a.out / f"{a.set}_{label}.jsonl"
        token = out.with_suffix(".jsonl.token")
        # The current month is never complete: start it again.
        if end == dt.date.today().isoformat() and token.exists() and token.read_text() == "DONE":
            token.unlink()
            out.unlink()
        print(f"[{label}] {harvest(out, a.set, start, end)} records", flush=True)


if __name__ == "__main__":
    main()
