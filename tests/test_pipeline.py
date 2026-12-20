"""From a model response to the corrected rows, without a server."""
import hashlib
import json

import pytest

from baselinedb import db as database
from baselinedb import extract, verdicts, verify
from baselinedb.cells import cell_key
from baselinedb.postprocess import finalize
from baselinedb.schema import EXTRACTION_SCHEMA
from baselinedb.scores import normalize_scores


def record(**fields) -> dict:
    required = EXTRACTION_SCHEMA["properties"]["tables"]["items"]["properties"]["records"]["items"]["anyOf"][0]
    return {**dict.fromkeys(required["properties"]), "number_is": "starting_checkpoint", "score_source": "measured_here",
            "base_model": "Qwen2.5-7B-Instruct", "benchmark": "GSM8K", "score": 91.2, "metric": "accuracy",
            "aggregation": "mean@1", "turns": "single", "sample": "full", "eval_setting": "greedy",
            "is_primary": True, **fields}


def response(*records, models=()) -> str:
    return json.dumps({"has_image_only_tables": False, "models": list(models), "benchmarks": [], "hardware": [],
                       "tables": [{"source": "Table 1", "caption": "Main", "records": list(records)}],
                       "extraction_notes": None})


def test_prompts_are_the_ones_of_the_paper():
    assert hashlib.sha256(extract.SYSTEM_PROMPT.encode()).hexdigest()[:12] == "befaba2e5f26"
    assert verify.PROMPT_SHA == "66217191dc9f"


def test_printed_labels_take_the_decided_name():
    models = [{"printed": "7B-D", "checkpoint": "DeepSeek-R1-Distill-Qwen-7B"}]
    result = extract.parse_response(response(record(base_model="7b-d"), models=models), "stop")
    assert result.records[0]["base_model"] == "DeepSeek-R1-Distill-Qwen-7B"
    assert result.records[0]["table_caption"] == "Main"


def test_cut_response_keeps_complete_tables():
    raw = response(record())
    two = raw.replace('], "extraction_notes"', ', {"source": "Table 2", "caption": null, "records": [{"number')
    result = extract.parse_response(two[:two.index('{"number', two.index("Table 2")) + 8], "length")
    assert result.truncated and len(result.records) == 1


def test_finalize_keeps_released_checkpoints_once():
    trained = {"number_is": "trained_by_this_paper", "base_model": "X", "benchmark": "GSM8K", "score": 95.0}
    rows = finalize([record(score_source="cited"), record(), trained, record(score=88.0)])
    assert [(r["score"], r["score_source"]) for r in rows] == [(91.2, "measured_here"), (88.0, "measured_here")]


def test_finalize_normalises_the_aggregation():
    a, b, c = finalize([record(metric="avg@16", score=1.0), record(metric="pass@1", aggregation="pass@k", k=1, score=2.0),
                        record(aggregation="maj@k", eval_setting="maj@32", score=3.0)])
    assert (a["aggregation"], a["k"], a["metric"], a["metric_printed"]) == ("mean@1", 16, "accuracy", "avg@16")
    assert (b["aggregation"], b["metric"]) == ("mean@1", "accuracy")
    assert (c["aggregation"], c["k"]) == ("maj@k", 32)


def test_finalize_drops_categories_but_not_conditions():
    names = ["ALFWorld", "ALFWorld (Pick)", "ALFWorld (Look)", "HotpotQA", "HotpotQA (RAG)", "HotpotQA (CoT)"]
    rows = finalize([record(benchmark=b) for b in names])
    assert [r["benchmark"] for r in rows] == ["ALFWorld", "HotpotQA", "HotpotQA (RAG)", "HotpotQA (CoT)"]


@pytest.mark.parametrize("fields, reason", [
    ({"benchmark": "Average"}, "not_benchmark"), ({"base_model": "Human"}, "not_model"),
    ({"sample": "other_modif"}, "other_modif"), ({"benchmark": "SWE-bench"}, "agentic_benchmark"),
    ({"excluded_reason": "pipeline", "benchmark": "Average"}, "pipeline"), ({}, None)])
def test_exclusions(fields, reason):
    assert finalize([record(**fields)])[0]["excluded_reason"] == reason


@pytest.fixture
def db_path(tmp_path):
    """Two papers that share a cell; the first prints fractions."""
    path = tmp_path / "test.db"
    database.create(path)
    with database.connect(path) as db:
        for arxiv_id, records in (("2501.00001", [record(score=0.9), record(score=0.8, benchmark="MATH"),
                                                  record(score=0.7, benchmark="Average")]),
                                  ("2501.00002", [record(), record(score=40.0, base_model="Qwen2.5-7B-Base")])):
            database.insert(db, "papers", {"arxiv_id": arxiv_id, "fetch_status": "fetched"})
            database.insert(db, "raw_content", {"arxiv_id": arxiv_id, "html_text": "text " + arxiv_id})
            database.save_results(db, arxiv_id, "Title", [{**r, "table_caption": "Main"} for r in records], "model")
        normalize_scores(db)
    return path


def test_scale_is_decided_per_table(db_path):
    with database.connect_readonly(db_path) as db:
        rows = [tuple(r) for r in db.execute("SELECT score, score_scale, score_pct FROM results ORDER BY id")]
    assert rows[0] == (0.9, "fraction", 90.0) and rows[3] == (91.2, "percent", 91.2)


def test_select_then_apply(db_path, tmp_path):
    out = tmp_path / "verify"
    # GSM8K in two papers. MATH has one paper and "Average" is not a benchmark. The base model shares the loose cell.
    assert verify.select(db_path, out) == {"rows": 3, "tables": 2, "papers": 2}
    cell = {"base_model": "Qwen2.5-7B", "benchmark": "GSM8K", "sample": "full", "score": 40.0, "metric": "accuracy",
            "score_scale": "percent", "aggregation": "mean@1", "k": None, "turns": "single", "excluded_reason": None,
            "precision": None}

    def verdict(row_id, action, cell=None):
        return {"row_id": row_id, "evidence": "", "verdict": "wrong", "error_type": None, "excluded_reason": None,
                "action": action, "cell": cell}
    answers = [{"table_id": "T000000", "rows": [verdict("T000000.000", "no_row")]},
               {"table_id": "T000001", "error": "timeout"},
               {"table_id": "T000001", "rows": [verdict("T000001.000", "fix", {**cell, "score": 40.0,
                                                                              "base_model": "Qwen2.5-7B-Base"}),
                                                verdict("T000001.001", "fix", cell)]}]
    (out / "verdicts.jsonl").write_text("".join(json.dumps(a) + "\n" for a in answers) + '{"table_id": "T0')
    with database.connect(db_path) as db:
        verdicts.apply(db, verdicts.plan(db, out))
        rows = db.execute("SELECT * FROM results ORDER BY id").fetchall()
        with pytest.raises(RuntimeError):
            verdicts.apply(db, {})
    assert rows[0]["excluded_reason"] == "verify_no_row" and cell_key(rows[0]) is None
    assert rows[3]["excluded_reason"] == "verify_duplicate"         # became the row below it
    assert rows[4]["base_model"] == "Qwen2.5-7B" and rows[4]["verify_changed"] == "base_model"
    assert json.loads(rows[4]["pre_verify"]) == {"base_model": "Qwen2.5-7B-Base", "model_id": None}
