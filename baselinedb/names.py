"""Matching keys for model and benchmark names.

`model_key` and `benchmark_key` map every spelling of one model or one benchmark to the same string. They only merge
re-spellings: names that could mean two different checkpoints or two different question sets keep different keys.
"""
import re

# ---------------------------------------------------------------- models
# A model name is parsed into parts, so word order and punctuation do not matter: the parameter count ("7b"), the
# active parameter count of a mixture of experts ("a3b"), and the set of all other words (family, version, "vl",
# "math", "instruct", ...). Qwen2.5-VL-7B-Instruct and "Qwen2.5 7B VL IT" share a key; Qwen3-4B and Qwen3-4B-Base do not.
_ORG = re.compile(r"^[a-z0-9_.\-]+/")
_VENDOR = re.compile(r"^(openai|anthropic|google|meta)[\s\-_]+", re.I)
_SPLIT = re.compile(r"[^a-z0-9.]+")
_SIZE = re.compile(r"^(\d+(?:\.\d+)?)([bm])$")                       # 7b, 1.5b, 253b
_ACTIVE = re.compile(r"^a(\d+(?:\.\d+)?)b$")                         # a3b
_SIZE_ACTIVE = re.compile(r"^(\d+(?:\.\d+)?)b?(a\d+(?:\.\d+)?b)$")   # 30a3b, 30ba3b
_GLUED_SIZE = re.compile(r"^([a-z][a-z.]*?)(\d+(?:\.\d+)?[bm])$")    # llama8b
_GLUED_WORD = re.compile(r"^(.+?)(vl|it|instruct|base|chat|thinking|distill)$")   # qwen2.5vl
_GLUED_VERSION = re.compile(r"^([a-z]{3,})(\d+(?:\.\d+)*)$")         # llama3.1, but not o3 or r1
# An underscore between digits is a decimal point: InternVL2_5-8B, "-1_8b". "llama2_7b" and "patch16_224" are not.
_VERSION_UNDERSCORE = re.compile(r"(?<=\d)_(?=\d{1,2}(?![\d.]*[bm](?![a-z]))(?!\d))")
_SIZE_UNDERSCORE = re.compile(r"(?<![a-z0-9.])(\d)_(\d[bm])(?![a-z])")
_SYNONYMS = {"distil": "distill", "inst": "instruct", "it": "instruct", "chat": "instruct", "pt": "base",
             "v1.0": "", "hf": ""}


def model_tokens(name: str | None) -> list[str]:
    s = _VENDOR.sub("", _ORG.sub("", (name or "").strip().lower()))
    s = _SIZE_UNDERSCORE.sub(r"\1.\2", _VERSION_UNDERSCORE.sub(".", s))
    tokens = []
    for chunk in filter(None, _SPLIT.split(s)):
        if m := _SIZE_ACTIVE.match(chunk):
            tokens += [m.group(1) + "b", m.group(2)]
            continue
        parts = [chunk]
        while not (_ACTIVE.match(parts[0]) or _SIZE.match(parts[0])):
            m = _GLUED_SIZE.match(parts[0]) or _GLUED_WORD.match(parts[0]) or _GLUED_VERSION.match(parts[0])
            if not m:
                break
            parts[:1] = [m.group(1), m.group(2)]
        tokens += parts
    return [t for t in (_SYNONYMS.get(t, t) for t in tokens) if t]


def model_key(name: str | None) -> str:
    """"words#size#active", e.g. "2.5|instruct|qwen|vl#7b#"."""
    tokens = [re.sub(r"distil(?!l)", "distill", t) for t in model_tokens(name)]
    size = sorted(t for t in tokens if _SIZE.match(t))
    active = sorted(t for t in tokens if _ACTIVE.match(t))
    words = {t for t in tokens if not _SIZE.match(t) and not _ACTIVE.match(t)}
    # Identities that no parse can derive:
    if {"r1", "distill"} <= words:                              # R1-Distill-* is DeepSeek's, named or not
        words.add("deepseek")
    if {"deepseek", "r1"} <= words and size == ["671b"]:        # the release name omits the size
        size = []
    if "nemotron" in words:                                     # Llama-3.1-Nemotron-* = Llama-Nemotron-*
        words -= {"3.1", "3.3"}
    if "metamath" in words and not words & {"llama", "mistral"}:   # MetaMath-7B-V1.0 = MetaMath-LLaMA-7B
        words.add("llama")
    return "|".join(sorted(words)) + "#" + ",".join(size) + "#" + ",".join(active)


# ---------------------------------------------------------------- benchmarks
_OVERALL = re.compile(r"(?i)\s*[(\[]\s*(?:all|overall)\s*[)\]]\s*$")
# V* Bench ("V*", "VStarBench", "V-Star"), kept apart from VBench and from V-STaR.
_VSTAR = re.compile(r"^\s*(?:[Vv]\s*\^?\s*\{?\s*[*∗⋆]\s*\}?|[Vv][- ]?[Ss]tar(?=\s*[- ]?[Bb]ench|\s*$))"
                    r"\s*[- ]?(?:[Bb]ench(?:mark)?\b)?")
_SUBJECTS = [(re.compile(r"(?i)\bchem\b\.?"), "Chemistry"), (re.compile(r"(?i)\bphys\b\.?"), "Physics"),
             (re.compile(r"(?i)\bbio\b\.?"), "Biology")]
# "GSM8K (100-sample subset)": a sample drawn by a paper is not the full benchmark.
_SUBSET = re.compile(r"(?i)[\s(_-]*(\d+)\s*[- ]?(?:random(?:ly)?\s*)?"
                     r"(?:sampled?|samples?|problems?|questions?|examples?|instances?)(?:\s*subset)?\s*\)?\s*$"
                     r"|[\s(_-]*\(?\s*(?:random\s*)?subset\s*\)?\s*$")
_YEAR = re.compile(r"(aime|amc|hmmt|brumo|cmimc|smt)(2[0-9])(?![0-9])")
_MONTH = re.compile(r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)(20[0-9]{2})")
# Metric variants of IFEval; IFEvalCode and translated IFEval are other question sets.
_IFEVAL = re.compile(r"ifeval(prompt|instruction|inst|instr|level|loose|strict|avg|average|en|english|pl|ps|il|is)*")
_REPLACE = [("minervamath", "minerva"), ("olympiadbench", "olympiad"), ("counting", "count"),
            ("2wikimultihopqa", "2wiki"), ("arceasy", "arce"), ("geometry3k", "geo3k"), ("arcchallenge", "arcc")]
# Re-spellings that no rule derives. For each, no paper prints both names, and the same models score within two points.
_ALIASES = {"amc": "amc2023", "mathvistamini": "mathvistatestmini", "sqaimg": "scienceqaimg", "obqa": "openbookqa",
            "bigbenchhard": "bbh", "socialiqa": "siqa", "viswiz": "vizwiz", "mfen": "multifieldqaen",
            "oneigen": "oneigbenchen", "hmmt2025feb": "hmmt2025"}


def benchmark_key(name: str | None) -> str:
    s = _VSTAR.sub("VStarBench ", _OVERALL.sub("", name or ""), count=1)
    for pattern, subject in _SUBJECTS:
        s = pattern.sub(subject, s)
    if m := _SUBSET.search(s):
        return benchmark_key(s[:m.start()]) + "subset" + (m.group(1) or "")
    # "+" and "#" name different data (HumanEval+, RefCOCO+, C#), so they are spelled out instead of dropped.
    key = re.sub(r"[^a-z0-9]", "", s.lower().replace("+", "plus").replace("#", "sharp"))
    key = _YEAR.sub(lambda m: m.group(1) + "20" + m.group(2), key)
    key = _MONTH.sub(lambda m: m.group(2) + m.group(1), key)
    for old, new in _REPLACE:
        key = key.replace(old, new)
    if _IFEVAL.fullmatch(key):
        key = "ifeval"
    return _ALIASES.get(key, key)
