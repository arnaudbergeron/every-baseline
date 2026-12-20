#!/usr/bin/env python3
"""Build reference/benchmark_names.tsv: every benchmark spelling in a database, with its key, its counts and whether it
names a benchmark at all. The verifier's lookup reads it. The file in reference/ covers our corpus.

    python scripts/build_benchmark_names.py --db data/baselines.db
"""
import argparse
import csv
from pathlib import Path

from baselinedb import db as database
from baselinedb.lookup import BENCHMARK_NAMES, benchmark_kind
from baselinedb.names import benchmark_key


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=BENCHMARK_NAMES)
    a = ap.parse_args()
    with database.connect_readonly(a.db) as db:
        names = db.execute("SELECT benchmark, count(DISTINCT arxiv_id), count(*) FROM results "
                           "WHERE benchmark IS NOT NULL GROUP BY benchmark").fetchall()
    with a.out.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["benchmark", "key", "papers", "rows", "kind"])
        for name, papers, rows in sorted(names, key=lambda r: -r[1]):
            w.writerow([name, benchmark_key(name), papers, rows, benchmark_kind(name)])
    print(f"{len(names)} spellings -> {a.out}")


if __name__ == "__main__":
    main()
