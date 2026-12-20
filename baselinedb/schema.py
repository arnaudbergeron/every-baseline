"""The JSON schema of an extraction response, enforced by the server while it decodes.

The model first decides the name of every model and benchmark label the paper prints, then lists the accelerators, then
writes one group of records per table. A score of a released checkpoint gets the full set of fields; any other score
only gets its label. What each field means is written in prompts/extraction.txt.
"""
NAME = "extract_results_by_table"


def _object(properties: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "required": list(properties) if required is None else required,
            "properties": properties, "additionalProperties": False}


def _nullable(kind: str, *values: str) -> dict:
    return {"type": [kind, "null"], **({"enum": [*values, None]} if values else {})}


def _choice(*values: str) -> dict:
    return {"type": "string", "enum": list(values)}


STRING, NUMBER = {"type": "string"}, {"type": "number"}

# The decoder writes the fields in this order.
_BASELINE = {
    "number_is": _choice("starting_checkpoint"),
    "score_source": _choice("measured_here", "cited"),
    "base_model": STRING,
    "benchmark": STRING,
    "score": NUMBER,
    "metric": STRING,
    "aggregation": _choice("mean@1", "maj@k", "pass@k"),
    "subset_size": _nullable("integer"),
    "sample": _choice("full", "random_sample", "other_modif"),
    "k": _nullable("integer"),
    "turns": _choice("single", "multi"),
    "excluded_reason": _nullable("string", "intervention", "prompt_variant", "verifier", "pipeline",
                                 "multi_checkpoint", "other"),
    "eval_setting": STRING,
    "is_primary": {"type": "boolean"},
    "eval_detail": _nullable("string"),
    "sampling_temperature": _nullable("number"),
    "sampling_top_p": _nullable("number"),
    "sampling_top_k": _nullable("integer"),
    "sampling_n": _nullable("integer"),
    "max_response_length": _nullable("integer"),
    "answer_extraction": _nullable("string", "boxed", "math-verify", "string-match", "choice-letter", "model-judge",
                                   "execution", "environment", "other", "not_stated"),
    "num_few_shot": _nullable("integer"),
    "precision": _nullable("string"),
    "thinking_mode": _nullable("string", "on", "off", "not_stated"),
    "inference_engine": _nullable("string", "vllm", "sglang", "hf-transformers", "tensorrt-llm", "lmdeploy",
                                  "llama.cpp", "ollama", "api", "other", "not_stated"),
    "prompt_format": _nullable("string"),
    "notes": _nullable("string"),
}
_OTHER = {
    "number_is": _choice("trained_by_this_paper", "trained_by_others"),
    "base_model": STRING,
    "benchmark": STRING,
    "score": NUMBER,
}
_TABLE = {
    "type": "object",
    "required": ["source", "records"],
    "properties": {
        "source": STRING,
        "caption": _nullable("string"),
        "records": {"type": "array", "items": {"anyOf": [_object(_BASELINE), _object(_OTHER)]}},
    },
}
_MODEL = {"printed": STRING, "checkpoint": STRING,
          "weights": _choice("released", "trained_by_this_paper", "trained_by_others"),
          "evidence": _nullable("string")}
_BENCHMARK = {"printed": STRING, "name": STRING, "evidence": _nullable("string")}
_HARDWARE = {"gpu_type": STRING, "gpu_count": _nullable("integer"),
             "used_for": _choice("evaluation", "training", "both", "unstated"), "evidence": _nullable("string")}

_RESPONSE = {
    "has_image_only_tables": {"type": "boolean"},
    "models": {"type": "array", "items": _object(_MODEL)},
    "benchmarks": {"type": "array", "items": _object(_BENCHMARK)},
    "hardware": {"type": "array", "items": _object(_HARDWARE)},
    "tables": {"type": "array", "items": _TABLE},
    "extraction_notes": _nullable("string"),
}
EXTRACTION_SCHEMA = {"type": "object", "required": list(_RESPONSE), "properties": _RESPONSE}


def _decided_names(entries, field: str) -> dict[str, str]:
    """{printed label: decided name}, without the labels that were decided in two ways."""
    names: dict[str, set] = {}
    for e in entries or []:
        if isinstance(e, dict) and e.get("printed") and e.get(field):
            names.setdefault(_fold(e["printed"]), set()).add(e[field])
    return {label: next(iter(v)) for label, v in names.items() if len(v) == 1}


def _fold(label: str) -> str:
    return " ".join(label.split()).casefold()


def flatten(response: dict) -> list[dict]:
    """The records of all tables. Each takes its table's caption, and a record that still carries a printed label takes
    the name decided for it."""
    decided = {"base_model": _decided_names(response.get("models"), "checkpoint"),
               "benchmark": _decided_names(response.get("benchmarks"), "name")}
    out = []
    for table in response.get("tables") or []:
        for r in table.get("records") or []:
            r = {**r, "table_caption": table.get("caption") or table.get("source")}
            for field, names in decided.items():
                r[field] = names.get(_fold(r[field]), r[field])
            out.append(r)
    return out
