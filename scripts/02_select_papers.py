#!/usr/bin/env python3
"""Create the database with the papers to read, and <db>.fetch.tsv, the list of pages to download.

The papers of our corpus, at the versions we read:

    python scripts/02_select_papers.py --db data/baselines.db --corpus reference/corpus.tsv

A new selection from the harvested metadata, filling every month up to a quota (--existing counts papers of another
database towards the quota and leaves them out):

    python scripts/02_select_papers.py --db data/baselines.db --per-month 700
"""
import argparse
import collections
import csv
import datetime as dt
import sys
from pathlib import Path

from baselinedb import db as database
from baselinedb.selection import load_pool, round_robin, select


def from_corpus(path: Path) -> list[dict]:
    with path.open(newline="") as fh:
        return [{"arxiv_id": r["arxiv_id"], "title": r["title"] or None, "authors": None, "abstract": None,
                 "published_date": r["date"] or None, "discovery_source": r["source"], "version": int(r["version"])}
                for r in csv.DictReader(fh, delimiter="\t")]


def from_metadata(a) -> list[dict]:
    pool = load_pool(sorted(a.metadata.glob("*.jsonl")), a.start, a.end)
    print(f"{len(pool)} harvested papers in the date range and categories")
    existing = {}
    if a.existing:
        with database.connect_readonly(a.existing) as db:
            existing = dict(tuple(r) for r in db.execute("SELECT arxiv_id, published_date FROM papers"))
    chosen, summary = select(pool, existing, a.start, a.end, a.per_month, a.tiers, a.seed)
    for month in summary:
        print("  ".join(f"{k} {v}" for k, v in month.items()))
    return [{"arxiv_id": i, "title": pool[i]["title"], "authors": pool[i]["authors"],
             "abstract": pool[i]["abstract"], "published_date": pool[i]["v1_date"], "discovery_source": f"tier{t}",
             "version": pool[i]["version"] or 0} for i, t in chosen]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, required=True, help="database to create")
    ap.add_argument("--corpus", type=Path, help="read the papers from this list instead of selecting them")
    ap.add_argument("--metadata", type=Path, default=Path("data/oai"), help="output of 01_harvest_metadata.py")
    ap.add_argument("--existing", type=Path, help="database whose papers are already covered")
    ap.add_argument("--start", default="2025-01-01", help="first submission date")
    ap.add_argument("--end", default=dt.date.today().replace(day=1).isoformat(),
                    help="exclusive (default: first day of this month)")
    ap.add_argument("--per-month", type=int, default=700)
    ap.add_argument("--tiers", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--seed", type=int, default=20261001)
    a = ap.parse_args()
    if a.db.exists():
        sys.exit(f"{a.db} exists")

    papers = from_corpus(a.corpus) if a.corpus else from_metadata(a)
    version = {p["arxiv_id"]: p.pop("version") for p in papers}
    database.create(a.db)
    with database.connect(a.db) as db:
        for p in papers:
            database.insert(db, "papers", p)
    months = collections.defaultdict(list)
    for p in sorted(papers, key=lambda p: (p["discovery_source"], p["arxiv_id"])):
        months[(p["published_date"] or "")[:7]].append(p["arxiv_id"])
    listing = a.db.with_suffix(".fetch.tsv")
    listing.write_text("".join(f"{i}\t{version[i]}\n" for i in round_robin(months)))
    print(f"{len(papers)} papers -> {a.db}, {listing}")


if __name__ == "__main__":
    main()
