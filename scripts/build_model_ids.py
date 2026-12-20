#!/usr/bin/env python3
"""Build or extend reference/model_canon.tsv: one canonical id for every model name printed in the database.

Names that parse to the same key (names.model_key) form a group. A closed model gets an id from its parsed name. Any
other group seen in enough papers is searched on the Hugging Face Hub, and takes the repository whose name parses to
the same key; a known publisher wins over more downloads. Anything less certain is left with status `review` and its
candidates. Rows decided in review are kept, so the table can be edited by hand and extended later.

Only needed for new names: the table in reference/ covers our corpus. Hub answers are cached.

    python scripts/build_model_ids.py --db data/baselines.db            # summary only
    python scripts/build_model_ids.py --db data/baselines.db --write
"""
import argparse
import collections
import csv
import functools
import gzip
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from baselinedb import db as database
from baselinedb.config import USER_AGENT
from baselinedb.lookup import HUB_MODELS
from baselinedb.model_ids import COLUMNS, DECIDED, TABLE, table
from baselinedb.names import model_key, model_tokens

# Copies that are not the released checkpoint itself.
DERIVED = re.compile(r"gguf|awq|gptq|fp8|fp4|nvfp4|int4|int8|w4a16|w8a8|bnb|4bit|8bit|exl2|mlx|litert|tflite|openvino"
                     r"|coreml|mlc|llamafile|ov-int|onnx|abliterated|quant|imatrix|lora|uncensored|-i1\b|q4_|q8_|mxfp"
                     r"|tiny-random|-testing/|-test\b", re.I)
# Organisations that only publish other people's checkpoints.
REUPLOADERS = {"unsloth", "bartowski", "mradermacher", "thebloke", "lmstudio-community", "ggml-org", "quantfactory",
               "redhatai", "neuralmagic", "nm-testing", "maziyarpanahi", "second-state", "mlx-community", "modelscope",
               "nousresearch-mirror", "tensorblock", "gaianet", "featherless-ai-quants", "litert-community",
               "onnx-community", "openvino", "intel", "amd"}
PUBLISHERS = {"qwen", "meta-llama", "deepseek-ai", "mistralai", "google", "microsoft", "allenai", "nvidia", "openai",
              "ibm-granite", "tiiuae", "01-ai", "thudm", "zai-org", "internlm", "opengvlab", "lmms-lab", "llava-hf",
              "moonshotai", "baichuan-inc", "openbmb", "stepfun-ai", "huggingfacetb", "agentica-org", "sail",
              "princeton-nlp", "bytedance-seed", "xiaomimimo", "apple", "facebook", "salesforce", "cohereforai",
              "aidc-ai"}
MIN_DOWNLOADS = 1000        # enough to trust an unknown publisher
# Words that make a different model, never another spelling of the same one.
OTHER_MODEL = {"vl", "math", "coder", "code", "audio", "omni", "vision", "video", "reward", "prm", "rm", "guard",
               "embedding", "embed", "thinking", "distill", "moe"}
EFFORT = {"high", "medium", "low", "minimal"}       # a setting of the run, not another model


# ---------------------------------------------------------------- closed models
def closed_id(name: str) -> str | None:
    tokens = [t for t in model_tokens(name) if t not in EFFORT]
    words = set(tokens)

    def without(*drop):
        return [t for t in tokens if t not in drop]

    if "oss" in words:      # gpt-oss has open weights
        return None
    if o_series := [t for t in tokens if re.fullmatch(r"o\d", t)]:
        return "api:openai/" + "-".join(o_series[:1] + without("gpt", "openai", *o_series))
    if "gpt" in words:
        rest = without("gpt", "openai")
        return "api:openai/gpt-" + "-".join(rest) if rest else None
    version = [t for t in tokens if re.fullmatch(r"\d+(\.\d+)?", t)]
    if words & {"claude", "sonnet", "opus", "haiku"} and not words & {"llama", "qwen"}:
        size = [t for t in tokens if t in ("sonnet", "opus", "haiku")]
        return "api:anthropic/claude-" + "-".join(size + version + without("claude", "anthropic", *size, *version))
    if "gemini" in words:
        return "api:google/gemini-" + "-".join(version + without("gemini", "google", *version))
    if "grok" in words:
        rest = without("grok", "xai")
        return "api:xai/grok" + "".join("-" + t for t in rest)
    return None


# ---------------------------------------------------------------- Hugging Face Hub
class Hub:
    """Hub searches, cached on disk so that a second run is offline."""

    def __init__(self, cache: Path, delay: float):
        self.path, self.delay = cache, delay
        self.answers = json.loads(cache.read_text()) if cache.exists() else {}

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.answers))

    def search(self, query: str) -> list[dict]:
        if query in self.answers:
            return self.answers[query]
        url = "https://huggingface.co/api/models?" + urllib.parse.urlencode(
            {"search": query, "limit": 50, "sort": "downloads"})
        for attempt in range(6):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}),
                                            timeout=30) as r:
                    self.answers[query] = [{"id": m["id"], "downloads": m.get("downloads") or 0,
                                            "createdAt": m.get("createdAt") or ""} for m in json.load(r)]
                time.sleep(self.delay)
                return self.answers[query]
            except urllib.error.HTTPError as exc:
                limited = exc.code == 429
                time.sleep(int(exc.headers.get("Retry-After") or 60 * (attempt + 1)) if limited
                           else 2 * (attempt + 1))
            except (urllib.error.URLError, TimeoutError, ValueError):
                time.sleep(2 * (attempt + 1))
        return []       # not cached, so the next run tries again

    @functools.cached_property
    def families_with_base_suffix(self) -> set[frozenset]:
        """Families for which a known publisher releases a "-Base" model: there, a bare name is not the base model."""
        return {frozenset(repo_key(m["id"]).split("#")[0].split("|")) - {"base"}
                for answer in self.answers.values() for m in answer or []
                if owner(m) in PUBLISHERS and re.search(r"(?i)[-_]base\b", m["id"])}


def owner(repo: dict) -> str:
    return repo["id"].split("/")[0].lower()


def repo_key(repo_id: str) -> str:
    return model_key(re.sub(r"(\d)_(\d)", r"\1.\2", repo_id.split("/")[-1]))


def credible(repo: dict) -> bool:
    return owner(repo) in PUBLISHERS or repo["downloads"] >= MIN_DOWNLOADS


def best(repos: list[dict]) -> dict:
    """The original among several copies of a checkpoint."""
    return min(repos, key=lambda m: (owner(m) not in PUBLISHERS, -m["downloads"], m["createdAt"] or "9999"))


def describe(repos: list[dict]) -> str:
    return "; ".join(f"{m['id']} ({m['downloads']:,} dl, {m['createdAt'][:10]})"
                     for m in sorted(repos, key=lambda m: -m["downloads"])[:4])


def _queries(spellings: collections.Counter) -> list[str]:
    queries = []
    for spelling, _ in spellings.most_common(3):
        q = re.sub(r"^[^/]+/", "", spelling.strip()).replace(" ", "-")
        queries += [q, re.sub(r"(?i)(internvl\d)\.(\d)", r"\1_\2", q),      # InternVL2_5 on the Hub
                    re.sub(r"(?i)[-_ ]?base\b", "", q)]                     # many base models have no suffix
    return [q for q in dict.fromkeys(queries) if q]


def resolve(key: str, spellings: collections.Counter, hub: Hub) -> dict:
    """The table fields for a group of names that is not a closed model."""
    def result(model_id, status, method, repos=(), note=""):
        return {"canonical_id": model_id, "status": status, "method": method, "candidates": describe(list(repos)),
                "note": note}

    queries = _queries(spellings)
    hits = {m["id"]: m for q in queries for m in hub.search(q)}
    # A re-uploader counts only when the paper names it ("unsloth/Qwen2.5-7B-Instruct").
    named = {s.split("/")[0].strip().lower() for s in spellings if "/" in s}
    repos = [m for m in hits.values() if not DERIVED.search(m["id"])
             and (owner(m) not in REUPLOADERS or owner(m) in named)]
    words, *size = key.split("#")
    words = set(words.split("|")) if words else set()

    exact, longer = [], []      # longer = same size, with additional words
    for m in repos:
        repo_words, *repo_size = repo_key(m["id"]).split("#")
        repo_words = set(repo_words.split("|")) if repo_words else set()
        if repo_key(m["id"]) == key:
            exact.append(m)
        elif repo_size == size and words < repo_words:
            longer.append((m, repo_words - words))

    if exact and credible(best(exact)):
        names = {m["id"].split("/")[-1].lower() for m in exact}
        return result(best(exact)["id"], "auto", "hf_exact", exact,
                      "" if len(names) == 1 else f"{len(names)} repo names parse the same")
    # "Qwen2.5-7B-Base", from a family that publishes its base models without a suffix.
    if "base" in words:
        bare = [m for m in repos if repo_key(m["id"]) == "#".join(["|".join(sorted(words - {"base"})), *size])]
        published = [m for m in bare if owner(m) in PUBLISHERS]
        if published and frozenset(words - {"base"}) not in hub.families_with_base_suffix:
            return result(best(published)["id"], "auto", "hf_base_is_bare", bare,
                          "publisher releases the base model without a Base suffix")
    if exact:
        return result(best(exact)["id"], "review", "hf_exact_obscure", exact,
                      f"exact name, but unknown publisher and < {MIN_DOWNLOADS} downloads")
    preview = [m for m, extra in longer if extra == {"preview"}]
    others = [(m, extra) for m, extra in longer if extra != {"preview"}]
    if preview and not others and len({m["id"].split("/")[-1].lower() for m in preview}) == 1 \
            and credible(best(preview)):
        return result(best(preview)["id"], "auto", "hf_plus_preview", preview)
    others = [(m, extra) for m, extra in others if not extra & OTHER_MODEL]
    # A bare name is resolved only when the publisher released one variant; otherwise the paper has to say which.
    if not words & {"base", "instruct", "pt"}:
        instruct = [m for m, extra in others if extra == {"instruct"} and owner(m) in PUBLISHERS]
        if instruct:
            base_keys = {"#".join(["|".join(sorted(words | {w})), *size]) for w in ("base", "pt")}
            base = [m for m in repos if repo_key(m["id"]) in base_keys]
            if base:
                return result("", "unresolved", "base_or_instruct", instruct + base,
                              "bare name; both a base and an instruct release exist - the paper must say which")
            return result(best(instruct)["id"], "auto", "only_instruct_release", instruct,
                          "the publisher released only an instruct checkpoint at this size")
    candidates = [(m, {"preview"}) for m in preview] + others
    if candidates:
        # Suggest the repository that adds the fewest words, then the most downloaded.
        m, extra = min(candidates, key=lambda c: (owner(c[0]) not in PUBLISHERS, not credible(c[0]), len(c[1]),
                                                  -c[0]["downloads"]))
        m = best([c for c, _ in candidates if repo_key(c["id"]) == repo_key(m["id"])])
        return result(m["id"], "review", "hf_near", [c for c, _ in candidates],
                      "suggested; adds " + "+".join(sorted(extra)))
    return result("", "unresolved", "hf_none" if queries else "")


# ---------------------------------------------------------------- the table
def groups(db_path: Path) -> dict[str, dict]:
    out = collections.defaultdict(lambda: {"spellings": collections.Counter(), "papers": set()})
    with database.connect_readonly(db_path) as db:
        for arxiv_id, name in db.execute("SELECT arxiv_id, base_model FROM results WHERE base_model IS NOT NULL"):
            group = out[model_key(name)]
            group["spellings"][name] += 1
            group["papers"].add(arxiv_id)
    return out


def build(db_path: Path, hub: Hub, min_papers: int) -> list[dict]:
    old, rows, searched = table(), [], 0
    found = groups(db_path)
    for key in sorted(found, key=lambda k: (-len(found[k]["papers"]), k)):
        spellings, papers = found[key]["spellings"], found[key]["papers"]
        counts = {"key": key, "papers": len(papers), "rows": spellings.total(),
                  "spellings": " | ".join(s for s, _ in spellings.most_common(8))}
        if old.get(key, {}).get("status") == "reviewed":
            decided = old[key]
        elif model_id := closed_id(spellings.most_common(1)[0][0]):
            decided = {"canonical_id": model_id, "status": "closed", "method": "closed_name"}
        elif len(papers) >= min_papers:
            decided = resolve(key, spellings, hub)
            searched += 1
            if searched % 50 == 0:
                hub.save()
                print(f"  {searched} groups searched", flush=True)
        else:
            decided = {"canonical_id": "", "status": "unresolved", "method": "not_searched"}
        rows.append({**decided, **counts})
    hub.save()
    return rows


def write(rows: list[dict], hub: Hub) -> None:
    """Write the table, keeping the old rows of names this database does not have, and add the repositories seen to
    the list that the verifier's lookup reads."""
    keys = {r["key"] for r in rows}
    rows = rows + [r for k, r in table().items() if k not in keys]
    with TABLE.open("w", newline="") as fh:
        w = csv.DictWriter(fh, COLUMNS, delimiter="\t", lineterminator="\n", restval="")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (-int(r["papers"]), r["key"])))
    with gzip.open(HUB_MODELS, "rt") as fh:
        repos = dict(csv.reader(fh, delimiter="\t"))
    repos.update({m["id"]: m["downloads"] for answer in hub.answers.values() for m in answer or []})
    with gzip.open(HUB_MODELS, "wt", newline="") as fh:
        csv.writer(fh, delimiter="\t", lineterminator="\n").writerows(repos.items())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--min-papers", type=int, default=2, help="search only names printed in this many papers")
    ap.add_argument("--hub-cache", type=Path, default=Path("data/hub_searches.json"))
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between Hub requests")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    hub = Hub(a.hub_cache, a.delay)
    rows = build(a.db, hub, a.min_papers)
    total = sum(r["rows"] for r in rows) or 1
    for status in (*sorted(DECIDED), "review", "unresolved"):
        group = [r for r in rows if r["status"] == status]
        print(f"{status:10} {len(group):6} names  {100 * sum(r['rows'] for r in group) / total:5.1f}% of rows")
    if a.write:
        write(rows, hub)
        print(f"wrote {TABLE}")


if __name__ == "__main__":
    main()
