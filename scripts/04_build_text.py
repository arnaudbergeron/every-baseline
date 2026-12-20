#!/usr/bin/env python3
"""Turn the cached pages into the text the model reads, for every paper still waiting for it.

    python scripts/04_build_text.py --db data/baselines.db
"""
import argparse
import collections
import gzip
import re
from pathlib import Path

from baselinedb import db as database
from baselinedb.config import HTML_CACHE
from baselinedb.text import clean_html


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path(HTML_CACHE))
    a = ap.parse_args()

    newest: dict[str, int] = {}
    for page in a.cache.glob("*.html.gz"):
        if m := re.match(r"(.+)v(\d+)\.html\.gz$", page.name):
            newest[m[1]] = max(newest.get(m[1], 0), int(m[2]))
    no_page = a.cache / "_missing.tsv"
    missing = {line.split("\t")[0] for line in no_page.read_text().splitlines()} if no_page.exists() else set()

    counts = collections.Counter()
    with database.connect(a.db) as db:
        pending = [r["arxiv_id"] for r in db.execute("SELECT arxiv_id FROM papers WHERE fetch_status = 'pending'")]
        for arxiv_id in pending:
            version, status = newest.get(arxiv_id), "pending"
            if version:
                page = a.cache / f"{arxiv_id}v{version}.html.gz"
                text = clean_html(gzip.decompress(page.read_bytes()).decode("utf-8", "replace"))
                status = "fetched" if text else "skipped_image"
                if text:
                    database.insert(db, "raw_content", {
                        "arxiv_id": arxiv_id, "html_url": f"https://arxiv.org/html/{arxiv_id}v{version}",
                        "html_text": text}, "INSERT OR REPLACE")
            elif arxiv_id in missing:
                status = "fetch_failed"
            db.execute("UPDATE papers SET fetch_status = ?, html_version = ? WHERE arxiv_id = ?",
                       [status, version, arxiv_id])
            counts[status] += 1
    print(dict(counts))


if __name__ == "__main__":
    main()
