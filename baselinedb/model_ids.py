"""One canonical id per released checkpoint.

reference/model_canon.tsv maps the key of a printed model name (names.model_key) to a Hugging Face repository
("Qwen/Qwen2.5-7B-Instruct"), or to "api:<vendor>/<name>" for a closed model. It is built by
scripts/build_model_ids.py. Its `status` column says how the id was decided:

  auto        one Hugging Face repository matched
  closed      closed model, id built from the parsed name
  reviewed    decided in review (with or without an id)
  review      candidates listed, undecided
  unresolved  no match, or not searched
"""
import csv
import functools

from baselinedb.config import REFERENCE
from baselinedb.names import model_key
from baselinedb.precision import split_name

TABLE = REFERENCE / "model_canon.tsv"
COLUMNS = ["key", "canonical_id", "status", "method", "papers", "rows", "spellings", "candidates", "note"]
DECIDED = {"auto", "closed", "reviewed"}


@functools.lru_cache(maxsize=1)
def table() -> dict[str, dict]:
    with TABLE.open(newline="") as fh:
        return {r["key"]: r for r in csv.DictReader(fh, delimiter="\t")}


def canonical_id(name: str | None) -> str | None:
    """The checkpoint id of a printed model name, or None when it is undecided. A quantised name with no entry of its
    own takes the id of the full-precision model: precision is a setting of the run, not another model."""
    if not name:
        return None
    row = table().get(model_key(name))
    if row and row["status"] in DECIDED and row["canonical_id"]:
        return row["canonical_id"]
    plain, quantisation = split_name(name)
    if quantisation and plain and plain != name:
        return canonical_id(plain)
    return None
