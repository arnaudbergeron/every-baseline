"""Facts about a row's names, shown to the verifier next to the row. Nothing here uses the network.

  models      the canonical id, its base and instruct siblings on the Hugging Face Hub (reference/hub_models.tsv.gz), and
              the Hub repositories the paper links
  benchmarks  how the corpus prints the benchmark, and its variants (reference/benchmark_names.tsv)
"""
import csv
import functools
import gzip
import re
from pathlib import Path

from baselinedb.config import HTML_CACHE, REFERENCE
from baselinedb.model_ids import table as model_table
from baselinedb.names import benchmark_key, model_key

HUB_MODELS = REFERENCE / "hub_models.tsv.gz"
BENCHMARK_NAMES = REFERENCE / "benchmark_names.tsv"
MIN_PAPERS = 3      # a spelling seen in fewer papers is not shown as a known name

# ---------------------------------------------------------------- models
_HUB_LINK = re.compile(r"huggingface\.co/(?!datasets/|spaces/|docs/|papers/|blog/|collections/)"
                       r"([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)")
_REFORMATTED = re.compile(r"gguf|awq|gptq|fp8|int[48]|bnb|[48]bit|mlx|exl2|onnx|litert|quant", re.I)


def _family(name: str) -> tuple | None:
    """A model key without base / instruct: the same for all variants of a release. None when the name has no size."""
    words, size, active = model_key(name).split("#")
    return (frozenset(words.split("|")) - {"base", "instruct", ""}, size, active) if size else None


@functools.lru_cache(maxsize=1)
def _hub() -> dict[tuple, dict[str, int]]:
    """{family: {repository: downloads}}, without quantised or converted copies."""
    index: dict[tuple, dict[str, int]] = {}
    with gzip.open(HUB_MODELS, "rt") as fh:
        for repo, downloads in csv.reader(fh, delimiter="\t"):
            if not _REFORMATTED.search(repo) and (family := _family(repo.split("/")[-1])):
                index.setdefault(family, {})[repo] = int(downloads)
    return index


def model_lines(name: str | None) -> list[str]:
    if not name:
        return ["model: none given"]
    out = []
    row = model_table().get(model_key(name)) or {}
    model_id = row.get("canonical_id") or ""
    if model_id:
        out.append(f"model \"{name}\": canonical id {model_id} ({row['status']}, {row['method']})")
    family = _family(name)
    siblings = _hub().get(family, {}) if family else {}
    if siblings:
        # One publisher only: the canonical id's, else the one with the most downloaded repository.
        owner = (model_id if "/" in model_id else max(siblings, key=siblings.get)).split("/")[0]
        top = sorted((r for r in siblings if r.split("/")[0] == owner), key=lambda r: -siblings[r])[:6]
        out.append(f"  Hub releases of this model, base and instruct variants included: {', '.join(top)}")
    return out or [f"model \"{name}\": not in the offline cache (unknown, NOT evidence that it does not exist)"]


@functools.lru_cache(maxsize=512)
def _paper_links(arxiv_id: str, cache: str) -> list[str] | None:
    """Hub model repositories linked in the paper's newest cached HTML page; None when no page is cached."""
    pages = sorted(Path(cache).glob(f"{arxiv_id}v*.html.gz"),
                   key=lambda p: int(p.name[len(arxiv_id) + 1:].split(".")[0]))
    if not pages:
        return None
    with gzip.open(pages[-1], "rt", errors="ignore") as fh:
        return sorted({link.rstrip(".") for link in _HUB_LINK.findall(fh.read())})


def link_lines(name: str | None, arxiv_id: str, cache: str = HTML_CACHE) -> list[str]:
    links = _paper_links(arxiv_id, cache)
    if links is None:
        return ["  the paper's links: no cached HTML"]
    if not links:
        return ["  the paper links no Hugging Face model repo"]
    family = _family(name) if name else None
    same = [r for r in links if family and _family(r.split("/")[-1]) == family]
    if same:
        return [f"  the paper itself links, for this model: {', '.join(same)}"]
    return [f"  the paper links {len(links)} Hugging Face model repo(s), none for this model"]


# ---------------------------------------------------------------- benchmarks
# The corpus spellings include column headers that were mistaken for benchmarks; a label made only of these words is
# described as what it is and never offered as a benchmark name.
_METRICS = (r"rouge(?:-?(?:l|1|2|lsum|w))?|bleu(?:-?\d)?|sacrebleu|meteor|bertscore|cider(?:-d)?|spice|chrf\+*|"
            r"f1|f-?score|em|exact[- ]match|accuracy|acc|precision|recall|auc|auroc|auprc|map|mrr|ndcg|hit(?:s|rate)?|"
            r"wer|cer|win[- ]?rate|pass|success[- ]?rate|sr|asr|psnr|ssim|lpips|fid|fvd|clip[- ]?score|"
            r"top-?\d|r@\d+|kappa|correlation|pearson|spearman|kendall|mae|mse|rmse|p|r|"
            r"win|success|exact|match|rate|ratio|error|clip|self-bleu|false|true|positive|negative")
_COSTS = (r"latency|throughput|tokens?|length|cost|time|memory|flops|energy|perplexity|ppl|speed|speedup|"
          r"runtime|tps|qps|vram|params?")
_AGGREGATES = r"avg\.?|average|mean|overall|all|total|score|aggregate|macro|micro|weighted|composite"
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9.+\-]*|\d+(?:\.\d+)?|@\d+")
_KIND_NOTE = {
    "metric": "this is a METRIC name, not an evaluation set: the row should name the dataset it was measured on",
    "aggregate": "this is an AGGREGATE column (an average or overall), not an evaluation set: an average over "
                 "several benchmarks is not a benchmark; one benchmark's own overall score goes under that "
                 "benchmark's name",
    "not_a_score": "this names a COST or non-performance quantity (latency, throughput, length, perplexity), not an "
                   "evaluation set",
}


def benchmark_kind(label: str | None) -> str:
    """benchmark | metric | aggregate | not_a_score"""
    core = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", label or "").strip().lower()
    words = [w for w in _WORD.findall(core) if not re.fullmatch(r"\d+(?:\.\d+)?|@\d+", w)]
    if not words:
        return "aggregate" if re.search(rf"(?i)^\s*({_AGGREGATES})\b", label or "") else "benchmark"

    def only(vocabulary):
        return all(re.fullmatch(rf"(?:{vocabulary})(?:@\d+)?\.?", w) for w in words)
    if only(_AGGREGATES) or (re.fullmatch(_AGGREGATES, words[0]) and only(f"{_AGGREGATES}|{_METRICS}")):
        return "aggregate"
    if only(f"{_COSTS}|{_AGGREGATES}") and any(re.fullmatch(_COSTS, w) for w in words):
        return "not_a_score"
    if only(f"{_METRICS}|{_AGGREGATES}"):
        return "metric"
    return "benchmark"


@functools.lru_cache(maxsize=1)
def _benchmarks() -> dict[str, tuple[int, list[tuple[int, str]]]]:
    """{benchmark key: (papers, [(papers, spelling)])}"""
    spellings: dict[str, list] = {}
    with BENCHMARK_NAMES.open() as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["kind"] == "benchmark":
                spellings.setdefault(r["key"], []).append((int(r["papers"]), r["benchmark"]))
    return {key: (sum(n for n, _ in s), s) for key, s in spellings.items()}


_QUALIFIER = re.compile(r"\s*([\(\[].*|[-:,]\s+.*)$")


def benchmark_lines(name: str | None, top: int = 8) -> list[str]:
    if not name:
        return ["benchmark: none given"]
    kind = benchmark_kind(name)
    if kind != "benchmark":
        return [f"benchmark \"{name}\": {_KIND_NOTE[kind]}"]
    key, known = benchmark_key(name), _benchmarks()
    papers, spellings = known.get(key, (0, []))
    if papers >= MIN_PAPERS:
        out = [f"benchmark \"{name}\": printed this way (same key) in {papers} corpus papers as "
               + ", ".join(s for _, s in sorted(spellings, reverse=True)[:3])]
    else:
        out = [f"benchmark \"{name}\": a rare spelling ({papers} corpus paper(s)); not evidence either way"]
    if len(key) >= 3:
        # Its variants, and the benchmark without its qualifier ("GPQA (Thai)" -> GPQA).
        parent = benchmark_key(_QUALIFIER.sub("", name))
        related = sorted(((n, k) for k, (n, _) in known.items()
                          if n >= MIN_PAPERS and k != key and (k.startswith(key) or k == parent)), reverse=True)[:top]
        if related:
            out.append("  related benchmark names in the corpus (papers): "
                       + "; ".join(f"{max(known[k][1])[1]} ({n})" for n, k in related))
    return out


def lookup(rows: list[dict], arxiv_id: str, cache: str = HTML_CACHE) -> str:
    """The lookup block for the rows of one table."""
    out = []
    for model in dict.fromkeys(r["base_model"] for r in rows):
        out += model_lines(model) + link_lines(model, arxiv_id, cache)
    for benchmark in dict.fromkeys(r["benchmark"] for r in rows):
        out += benchmark_lines(benchmark)
    return "\n".join(out)
