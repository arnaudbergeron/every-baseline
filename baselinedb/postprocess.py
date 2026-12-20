"""From the records the model wrote to the rows of the `results` table.

`finalize` keeps the scores of released checkpoints, normalises their labels, marks the rows that cannot be compared
across papers (`excluded_reason`), drops per-category breakdowns and removes repeated measurements.
"""
import re

from baselinedb.agentic import REASON as AGENTIC, is_agentic
from baselinedb.names import benchmark_key, model_key
from baselinedb.precision import from_text, split_name

# Two rows are the same measurement when they agree on all of these. The score is included: two records that differ
# only in their score are two numbers. The caption is not: a number repeated in a second table is one row.
KEY_FIELDS = ("base_model", "benchmark", "metric", "eval_setting", "aggregation", "k", "turns", "score")

# `benchmark` values (as benchmark_key) that name a metric, a hardware figure, an average or an attack method.
NOT_BENCHMARK = frozenset({
    "accuracy", "f1", "recall", "precision", "bleu", "bleu4", "rouge", "rougel", "rouge1", "rouge2", "meteor",
    "bertscore", "perplexity", "cohenskappa", "humanevaluation", "fid", "clipscore", "hpsv2", "imagereward",
    "pickscore", "throughput", "latency", "memory", "average", "avg", "overall", "averagezeroshotaccuracy",
    "zeroshotaverage", "commonsensereasoningavg", "gcg", "autodan", "na",
})

# `base_model` values (as model_key) that name people, a chance baseline, a reference answer or nothing.
NOT_MODEL = frozenset({
    "human##", "expert|human##", "experts|human##", "annotator|human##", "annotators|human##", "baseline|human##",
    "human|reference##", "human|raters##", "human|mturk##", "benchmark|human##", "human|performance##", "expert##",
    "expert|majority|vote##", "random##", "baseline|random##", "guess|random##", "guessing|random##",
    "chance|random##", "choice|random##", "random|uniform##", "random|sampling##", "random|selection##",
    "majority##", "baseline|majority##", "ground|truth##", "reference##", "a##", "none##", "baseline##",
})


# ---------------------------------------------------------------- one record at a time
def unstated_to_null(r: dict) -> dict:
    """The schema offers "not_stated" so that the model does not guess; it is stored as NULL."""
    fields = ("answer_extraction", "precision", "thinking_mode", "inference_engine")
    return {**r, **{f: None for f in fields if r.get(f) == "not_stated"}}


# A `metric` that only repeats the aggregation ("pass@1", "avg@16"). "acc@10" is a retrieval cut-off, not one of these.
_AGGREGATION_METRIC = re.compile(
    r"(?i)^\s*(avg|mean|average|maj|majority|cons|pass|best)\s*@\s*(\d+)\s*(?:\(%\)|%)?\s*$")
_MEAN_PASS1 = re.compile(r"(?i)^\s*(?:avg\.?|mean|average)\s+pass\s*@\s*1\s*$")
_K_IN_SETTING = (re.compile(r"(?i)\b(?:maj|cons|pass|best|majority)\s*@\s*(\d+)"),
                 re.compile(r"(?i)\bbest[- ]of[- ](\d+)"),
                 re.compile(r"(?i)\b[knm]\s*=\s*(\d+)\b"),
                 re.compile(r"(?i)\b(\d+)\s*(?:samples|answers|responses|runs|generations|votes|paths|"
                            r"trials|attempts|rollouts|candidates|completions|agents)\b"))


def _aggregation_in_metric(metric) -> tuple[str, int | None] | None:
    if not isinstance(metric, str):
        return None
    if _MEAN_PASS1.match(metric):
        return "mean@1", None
    m = _AGGREGATION_METRIC.match(metric)
    if not m:
        return None
    word, n = m.group(1).lower(), int(m.group(2))
    if word in ("avg", "mean", "average"):
        return "mean@1", n if n > 1 else None
    if n == 1:
        return "mean@1", None
    return ("maj@k" if word in ("maj", "majority", "cons") else "pass@k"), n


def _k_in_setting(text) -> int | None:
    if not isinstance(text, str):
        return None
    found = {int(x) for pattern in _K_IN_SETTING for x in pattern.findall(text)} - {0, 1}
    return found.pop() if len(found) == 1 else None


def normalize_metric(r: dict) -> dict:
    """`metric` says how one answer is scored; sampling and voting belong to `aggregation` and `k`.

    A metric that only repeats the row's aggregation becomes "accuracy" (one that contradicts it is left as printed).
    maj@k and pass@k with k = 1 are mean@1, and a missing k is read from `eval_setting`. `metric_printed` keeps the
    extracted label."""
    r = {**r, "metric_printed": r.get("metric")}
    if r.get("aggregation") in ("maj@k", "pass@k") and r.get("k") == 1:
        r["aggregation"] = "mean@1"
    stated = _aggregation_in_metric(r.get("metric"))
    if stated and stated[0] == r.get("aggregation") and (stated[1] is None or r.get("k") in (None, stated[1])):
        r["metric"] = "accuracy"
        if r.get("k") is None:
            r["k"] = stated[1]
    if r.get("aggregation") in ("maj@k", "pass@k") and r.get("k") is None:
        r["k"] = _k_in_setting(r.get("eval_setting"))
    return r


def fill_precision(r: dict) -> dict:
    """Read an unstated precision from the model name, then the evaluation setting, then the notes."""
    if r.get("precision"):
        return r
    found = split_name(r.get("base_model"))[1] or from_text(r.get("eval_setting")) or from_text(r.get("notes"))
    return {**r, "precision": found} if found else r


def exclude_modified_benchmark(r: dict) -> dict:
    """A random sample of a benchmark still estimates its score; a filtered, translated or modified one does not."""
    if r.get("sample") == "other_modif" and not r.get("excluded_reason"):
        return {**r, "excluded_reason": "other_modif"}
    return r


_CHAIR = {"chair": None, "chairs": "CHAIR_s", "chairi": "CHAIR_i"}
_CHAIR_METRIC = re.compile(r"(?i)^chair[\s_-]*([si])?$")


def normalize_chair(r: dict) -> dict:
    """CHAIR is printed as one benchmark or as two (CHAIR_s, CHAIR_i): keep one, with the variant as its metric."""
    key = benchmark_key(r.get("benchmark"))
    if key not in _CHAIR:
        return r
    metric = (r.get("metric") or "").strip()
    m = _CHAIR_METRIC.match(metric)
    variant = _CHAIR[key] or (f"CHAIR_{m.group(1).lower()}" if m and m.group(1) else "CHAIR")
    other_metric = not _CHAIR[key] and not m and metric.lower() not in ("", "accuracy", "score", "rate")
    return {**r, "benchmark": "CHAIR", "metric": r.get("metric") if other_metric else variant,
            "metric_printed": r.get("metric_printed") or r.get("metric")}


def exclude_non_benchmark(r: dict) -> dict:
    if not r.get("excluded_reason") and benchmark_key(r.get("benchmark")) in NOT_BENCHMARK:
        return {**r, "excluded_reason": "not_benchmark"}
    return r


def exclude_non_model(r: dict) -> dict:
    if not r.get("excluded_reason") and model_key(r.get("base_model")) in NOT_MODEL:
        return {**r, "excluded_reason": "not_model"}
    return r


def exclude_agentic(r: dict) -> dict:
    if r.get("excluded_reason") in (None, "", "prompt_variant") and is_agentic(r.get("benchmark")):
        return {**r, "excluded_reason": AGENTIC}
    return r


# ---------------------------------------------------------------- all the records of a paper
_QUALIFIED = re.compile(r"^(.*?)\s*\(([^()]*)\)\s*$")
_HEADLINE = re.compile(r"(?i)^(all|overall|total|avg\.?|average|mean)$")
# Qualifiers that name an evaluation condition or a split: "HotpotQA (RAG)" is not a category of HotpotQA.
_CONDITION = re.compile(
    r"(?i)\b(rag|retriev|cot|chain|shot|tool|agent|turn|think|reason|greedy|sampl|pass|maj|"
    r"cons|avg|mean|val|valid|test|dev|train|mini|full|subset|split|hard|easy|lite|verified|v\d|"
    r"seen|unseen|in-domain|out-of-domain|ood|held-out|heldout)")


def _qualified(r: dict) -> tuple[tuple[str, str], str, str] | None:
    """For a benchmark written "X (Y)": ((model, x), X, Y)."""
    m = _QUALIFIED.match(r.get("benchmark") or "")
    if not m:
        return None
    name, qualifier = m.group(1).strip(), m.group(2).strip()
    return ((r.get("base_model") or "").strip().lower(), name.lower()), name, qualifier


def _plain(r: dict) -> tuple[str, str]:
    return (r.get("base_model") or "").strip().lower(), (r.get("benchmark") or "").strip().lower()


def drop_breakdowns(records: list[dict]) -> list[dict]:
    """Keep each benchmark's overall score and drop its categories.

    "X (Overall)" becomes "X" when the model also has another "X (Y)" and no plain "X". Then "X (Y)" is dropped when
    the model has a plain "X", at least two qualifiers Y, and Y does not name an evaluation condition."""
    plain = {_plain(r) for r in records}
    has_category = {q[0] for r in records if (q := _qualified(r)) and not _HEADLINE.match(q[2])}
    renamed = []
    for r in records:
        q = _qualified(r)
        if q and _HEADLINE.match(q[2]) and q[0] not in plain and q[0] in has_category:
            r = {**r, "benchmark": q[1]}
        renamed.append(r)

    plain = {_plain(r) for r in renamed}
    qualifiers: dict[tuple, set] = {}
    for r in renamed:
        if q := _qualified(r):
            qualifiers.setdefault(q[0], set()).add(q[2].lower())
    return [r for r in renamed
            if not ((q := _qualified(r)) and q[0] in plain and len(qualifiers[q[0]]) >= 2
                    and not _CONDITION.search(q[2]))]


def row_key(r: dict) -> tuple:
    """The identity of a measurement; the same as the unique index in db.py."""
    def value(field):
        x = r.get(field)
        if field == "eval_setting":
            return x or "default"
        if field == "score" and x is not None:
            return float(x)
        return None if x == "" else x
    return tuple(value(f) for f in KEY_FIELDS)


def dedupe(records: list[dict]) -> list[dict]:
    """One row per measurement: the first primary copy, else the first. It is `cited` only if every copy is."""
    kept: dict[tuple, dict] = {}
    sources: dict[tuple, set] = {}
    for r in records:
        key = row_key(r)
        sources.setdefault(key, set()).add(r.get("score_source"))
        if key not in kept or (r.get("is_primary") and not kept[key].get("is_primary")):
            kept[key] = r
    return [{**r, "score_source": "measured_here"} if r.get("score_source") == "cited" and sources[k] != {"cited"}
            else r for k, r in kept.items()]


def finalize(records: list[dict]) -> list[dict]:
    """The rows of `results` for the records of one paper."""
    rows = [r for r in records if isinstance(r, dict) and r.get("number_is") == "starting_checkpoint"]
    for step in (unstated_to_null, normalize_metric, fill_precision, exclude_modified_benchmark):
        rows = [step(r) for r in rows]
    rows = drop_breakdowns(rows)
    for step in (normalize_chair, exclude_non_benchmark, exclude_non_model, exclude_agentic):
        rows = [step(r) for r in rows]
    return dedupe(rows)
