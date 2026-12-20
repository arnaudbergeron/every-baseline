"""Put every score on a 0-100 scale.

A paper prints 71.3 or 0.713, and a few benchmarks are not percentages at all. A table is written in one scale, so the
scale is decided from the largest score of the table. Rules, in order:

  1. a score above 100                                       -> raw
  2. a (benchmark, metric) with 2+ scores above 100, making
     up at least 10% of its scores                           -> raw
  3. largest score of the table (per metric, when it prints
     several) at most 1 / above 1                            -> fraction / percent
  4. a table of zeros: use the paper's largest score         -> fraction / percent, or zero if that is 0 too
"""
import collections
import sqlite3

RAW_MIN_ROWS = 2
RAW_MIN_SHARE = 0.10
# Columns are told apart by the metric as printed ("pass@1" next to "pass@8").
METRIC = "lower(trim(coalesce(metric_printed, metric, '')))"


def to_percent(score: float | None, scale: str | None) -> float | None:
    if score is None or scale in (None, "raw"):
        return None
    return score * 100.0 if scale == "fraction" else float(score)


def _raw_pairs(db: sqlite3.Connection) -> set[tuple[str, str]]:
    rows = db.execute(f"SELECT benchmark, {METRIC}, SUM(score > 100), COUNT(*) FROM results GROUP BY 1, 2")
    return {(benchmark, metric) for benchmark, metric, above, n in rows
            if (above or 0) >= RAW_MIN_ROWS and above / n >= RAW_MIN_SHARE}


def scales(db: sqlite3.Connection) -> dict[int, str]:
    """{results.id: score_scale}"""
    raw_pairs = _raw_pairs(db)
    rows = [tuple(r) for r in
            db.execute(f"SELECT id, arxiv_id, table_caption, benchmark, {METRIC}, score FROM results")]

    def is_raw(benchmark, metric, score):
        return score > 100 or (benchmark, metric) in raw_pairs

    largest: dict[tuple, float] = collections.defaultdict(float)
    metrics: dict[tuple, set] = collections.defaultdict(set)
    for _, paper, caption, benchmark, metric, score in rows:
        if not is_raw(benchmark, metric, score):
            metrics[paper, caption].add(metric)
            for group in ((paper,), (paper, caption), (paper, caption, metric)):
                largest[group] = max(largest[group], score)

    out = {}
    for row_id, paper, caption, benchmark, metric, score in rows:
        if is_raw(benchmark, metric, score):
            out[row_id] = "raw"
            continue
        several = len(metrics[paper, caption]) > 1
        top = largest[(paper, caption, metric) if several else (paper, caption)] or largest[(paper,)]
        out[row_id] = "zero" if top == 0 else "fraction" if top <= 1 else "percent"
    return out


def normalize_scores(db: sqlite3.Connection) -> collections.Counter:
    """Fill score_scale and score_pct for every row."""
    decided = scales(db)
    score = dict(tuple(r) for r in db.execute("SELECT id, score FROM results"))
    db.executemany("UPDATE results SET score_pct = ?, score_scale = ? WHERE id = ?",
                   [(to_percent(score[i], s) if s != "zero" else 0.0, s, i) for i, s in decided.items()])
    return collections.Counter(decided.values())
