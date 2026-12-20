"""Benchmarks that need tools, an agent loop or an interactive environment.

Their scores depend on a system around the model, so they are labelled and kept out of the comparison cells. The list
is reference/agentic_benchmarks.tsv: patterns over the benchmark name as written, first match wins. Its `keep` rows come
first, so that look-alikes that need no tools stay comparable.
"""
import csv
import functools
import re

from baselinedb.config import REFERENCE

REASON = "agentic_benchmark"


@functools.lru_cache(maxsize=1)
def _patterns():
    with (REFERENCE / "agentic_benchmarks.tsv").open() as fh:
        return [(r["action"], re.compile(r["pattern"], re.I)) for r in csv.DictReader(fh, delimiter="\t")]


@functools.lru_cache(maxsize=200_000)
def is_agentic(benchmark: str | None) -> bool:
    name = (benchmark or "").strip()
    return next((action for action, pattern in _patterns() if pattern.search(name)), None) == "exclude"
