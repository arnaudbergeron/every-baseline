"""The comparison cell of a row.

Rows in the same cell report the same quantity for the same checkpoint, so the spread of their scores comes from how
the evaluation was run. All other settings (temperature, token budget, prompt, ...) vary inside a cell.
"""
from baselinedb.agentic import is_agentic
from baselinedb.model_ids import canonical_id

# Reasons that label a row without keeping it out of its cell.
COVARIATE_REASONS = {"prompt_variant"}


def is_comparable(row) -> bool:
    if row["excluded_reason"] and row["excluded_reason"] not in COVARIATE_REASONS:
        return False
    return row["sample"] != "other_modif" and not is_agentic(row["benchmark"])


def cell_key(row) -> tuple | None:
    """(model, benchmark, aggregation, k, turns), or None for a row that cannot be compared across papers.

    k counts only for maj@k and pass@k: an average over k samples estimates the same accuracy for every k."""
    if not is_comparable(row):
        return None
    model = row["model_id"] or canonical_id(row["base_model"]) or row["base_model"]
    k = row["k"] if row["aggregation"] in ("maj@k", "pass@k") else None
    return model, row["benchmark"], row["aggregation"], k, row["turns"]
