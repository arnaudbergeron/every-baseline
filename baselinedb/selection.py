"""Choose which harvested papers to read, from their title and abstract.

Abstracts usually say "LLMs" without naming a checkpoint, so papers are ranked in tiers instead of being required to
name a model:

  1  names a model family and a benchmark
  2  names a model family or a benchmark
  3  talks about language models and reports an evaluation
  0  none of these: not a candidate

Each month is filled up to a quota from tier 1, then 2, then 3.
"""
import collections
import json
import random
import re
from pathlib import Path

MODEL = re.compile(
    r"\b(?:qwen|llama|mistral|mixtral|gemma|phi-?[2-4]|deepseek|gpt-?(?:3\.5|4|4o|4\.1|5|oss)"
    r"|o[134](?:-mini)?\b|claude|gemini|internvl|llava|kimi|glm-?4|chatglm|olmo|minicpm"
    r"|falcon|yi-\d|baichuan|internlm|starcoder|codellama|granite|smollm|nemotron|seed-?\d|ernie"
    r"|pixtral|molmo|idefics|cogvlm|r1-distill|deepscaler|skywork)",
    re.I,
)
BENCH = re.compile(
    r"\b(?:mmlu|gsm8k|math-?500|aime|amc\s?2?3|gpqa|humaneval|mbpp|livecodebench|swe-?bench"
    r"|olympiadbench|minerva|mmmu|mathvista|mathverse|bbh|big-?bench|arc-?(?:c|e|challenge|easy)"
    r"|hellaswag|winogrande|truthfulqa|ifeval|alpacaeval|mt-?bench|arena-?hard|hotpotqa|triviaqa"
    r"|natural questions|drop\b|longbench|ruler\b|mmbench|mme\b|docvqa|chartqa|textvqa|ocrbench"
    r"|webarena|osworld|alfworld|gaia\b|tau-?bench|bfcl|codeforces|bird\b|spider\b|scienceqa"
    r"|commonsenseqa|piqa|boolq|squad|realworldqa|videomme|mvbench|egoschema)",
    re.I,
)
LM = re.compile(
    r"\b(?:llms?|large language models?|language models?|lms?|mllms?|vlms?|lvlms?|lmms?"
    r"|vision[- ]language models?|multimodal (?:large )?(?:language )?models?|lrms?"
    r"|reasoning models?|foundation models?|chatbots?|rlvr|rlhf|grpo|chain[- ]of[- ]thought|cot"
    r"|policy optimization|verifiable rewards?|post-training|instruction[- ]tun\w+|agents?|reasoning)\b",
    re.I,
)
EVAL = re.compile(
    r"\b(?:benchmarks?|outperform\w*|accuracy|pass@\d|state[- ]of[- ]the[- ]art|sota"
    r"|evaluat\w+|baselines?|improv\w+|surpass\w*|experiments?|empirical\w*|performance|results)\b",
    re.I,
)

CATEGORIES = {"cs.CL", "cs.LG", "cs.AI", "cs.CV"}



def tier(title: str, abstract: str) -> int:
    text = f"{title} {abstract}"
    model, benchmark = bool(MODEL.search(text)), bool(BENCH.search(text))
    if model and benchmark:
        return 1
    if model or benchmark:
        return 2
    if LM.search(text) and EVAL.search(text):
        return 3
    return 0


def load_pool(paths: list[Path], start: str, end: str) -> dict[str, dict]:
    """Harvested records first submitted in [start, end) in one of CATEGORIES, by arXiv id (later records win)."""
    pool = {}
    for path in paths:
        with path.open() as fh:
            for line in fh:
                r = json.loads(line)
                if start <= r["v1_date"] < end and CATEGORIES.intersection(r["categories"]):
                    pool[r["arxiv_id"]] = r
    return pool


def select(pool: dict[str, dict], existing: dict[str, str], start: str, end: str, per_month: int,
           tiers=(1, 2, 3), seed: int = 20261001) -> tuple[list[tuple[str, int]], list[dict]]:
    """Fill every month up to `per_month` papers. `existing` maps the ids already in the database to their date; they
    count towards their month's quota and are never selected again.

    Returns the selection as (arxiv_id, tier) and one summary row per month."""
    have = collections.Counter()
    for arxiv_id, date in existing.items():
        date = pool[arxiv_id]["v1_date"] if arxiv_id in pool else (date or "")
        if start <= date < end:
            have[date[:7]] += 1

    by_month = collections.defaultdict(lambda: collections.defaultdict(list))
    for arxiv_id, r in pool.items():
        if arxiv_id not in existing and (t := tier(r["title"], r["abstract"])):
            by_month[r["v1_date"][:7]][t].append(arxiv_id)

    rng = random.Random(seed)
    chosen, summary = [], []
    for month in sorted(set(by_month) | set(have)):
        need, picked = max(0, per_month - have[month]), 0
        for t in sorted(tiers):
            ids = sorted(by_month[month][t])
            rng.shuffle(ids)
            take = ids[:need - picked]
            chosen += [(a, t) for a in take]
            picked += len(take)
        summary.append({"month": month, **{f"tier{t}": len(by_month[month][t]) for t in (1, 2, 3)},
                        "existing": have[month], "picked": picked})
    return chosen, summary


def round_robin(months: dict[str, list[str]]) -> list[str]:
    """One paper per month in turn, so that a partial download stays balanced over the months."""
    longest = max((len(ids) for ids in months.values()), default=0)
    return [ids[i] for i in range(longest) for _, ids in sorted(months.items()) if i < len(ids)]
