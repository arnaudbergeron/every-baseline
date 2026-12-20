#!/usr/bin/env python3
"""Download the arXiv HTML page of every listed paper into a cache, at 15 s per request (arXiv's crawl delay).

Run the same command again to resume. Papers without an HTML page are listed in <cache>/_missing.tsv, and papers that
failed for another reason in <cache>/_errors.tsv; delete that file to try them again. Exit code 3 means that arXiv
refused three requests in a row: wait before resuming.

    python scripts/03_fetch_html.py --list data/baselines.fetch.tsv
"""
import argparse
import gzip
import sys
from pathlib import Path

from baselinedb.config import HTML_CACHE
from baselinedb.fetch import CRAWL_DELAY, Fetcher, Throttled


def first_column(path: Path) -> set[str]:
    return {line.split("\t")[0] for line in path.read_text().splitlines()} if path.exists() else set()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", type=Path, required=True, help="lines of <arxiv_id> TAB <version, 0 if unknown>")
    ap.add_argument("--cache", type=Path, default=Path(HTML_CACHE))
    ap.add_argument("--delay", type=float, default=CRAWL_DELAY, help=f"seconds between requests, at least {CRAWL_DELAY}")
    ap.add_argument("--limit", type=int, help="stop after this many papers")
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    missing, errors = a.cache / "_missing.tsv", a.cache / "_errors.tsv"
    done = {p.name.split("v")[0] for p in a.cache.glob("*.html.gz")} | first_column(missing) | first_column(errors)
    todo = [line.split("\t")[:2] for line in a.list.read_text().splitlines()]
    todo = [(i, int(v or 0)) for i, v in todo if i not in done][:a.limit]
    print(f"{len(todo)} papers to fetch, at least {len(todo) * max(a.delay, CRAWL_DELAY) / 3600:.1f} h", flush=True)

    fetcher, saved = Fetcher(a.delay), 0
    for n, (arxiv_id, version) in enumerate(todo, 1):
        try:
            page = fetcher.paper(arxiv_id, version)
        except Throttled as exc:
            print(f"stopped: {exc}")
            sys.exit(3)
        except RuntimeError as exc:
            with errors.open("a") as fh:
                fh.write(f"{arxiv_id}\t{exc}\n")
            continue
        if page is None:
            with missing.open("a") as fh:
                fh.write(f"{arxiv_id}\tno HTML page\n")
        else:
            (a.cache / f"{arxiv_id}v{page[0]}.html.gz").write_bytes(gzip.compress(page[1], 9))
            saved += 1
        if n % 25 == 0:
            print(f"  {n}/{len(todo)}, {saved} saved", flush=True)
    print(f"{saved} of {len(todo)} pages saved to {a.cache}")


if __name__ == "__main__":
    main()
