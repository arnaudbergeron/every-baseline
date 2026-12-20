import pytest

from baselinedb.agentic import is_agentic
from baselinedb.lookup import benchmark_kind
from baselinedb.model_ids import canonical_id
from baselinedb.names import benchmark_key, model_key
from baselinedb.precision import from_text, split_name


@pytest.mark.parametrize("a, b", [
    ("Qwen2.5-VL-7B-Instruct", "Qwen2.5 7B VL IT"),
    ("meta-llama/Llama-3.1-8B-Instruct", "Llama3.1-8B-Inst"),
    ("InternVL2_5-8B", "InternVL2.5-8B"),
    ("Qwen3-30B-A3B", "Qwen3-30A3B"),
    ("R1-Distil-Llama8B", "DeepSeek-R1-Distill-Llama-8B"),
])
def test_same_model(a, b):
    assert model_key(a) == model_key(b)


@pytest.mark.parametrize("a, b", [
    ("Qwen3-4B", "Qwen3-4B-Base"), ("Qwen2.5-Math-7B", "Qwen2.5-7B"), ("Qwen3-30B-A3B", "Qwen3-30B")])
def test_different_models(a, b):
    assert model_key(a) != model_key(b)


@pytest.mark.parametrize("a, b", [
    ("AIME24", "AIME 2024"), ("ARC-E", "ARC-Easy"), ("HMMT Feb 2025", "HMMT 2025 Feb"), ("V*", "VStarBench"),
    ("ALFWorld (All)", "ALFWorld"), ("GSM8K-100 samples", "GSM8K (100-sample subset)")])
def test_same_benchmark(a, b):
    assert benchmark_key(a) == benchmark_key(b)


@pytest.mark.parametrize("a, b", [
    ("MATH", "MATH-500"), ("GPQA", "GPQA Diamond"), ("HumanEval", "HumanEval+"), ("V* Bench", "VBench"),
    ("IFEval", "IFEvalCode"), ("GSM8K", "GSM8K (100-sample subset)")])
def test_different_benchmarks(a, b):
    assert benchmark_key(a) != benchmark_key(b)


def test_canonical_ids():
    assert canonical_id("LLaMA3.1-8B-Instruct") == "meta-llama/Llama-3.1-8B-Instruct"
    assert canonical_id("Qwen3-32B-AWQ") == "Qwen/Qwen3-32B"
    assert canonical_id("OpenAI-GPT-4o") == "api:openai/gpt-4o"
    assert canonical_id("no such model") is None


def test_precision():
    assert split_name("Qwen2.5-7B-Instruct (Q4_K_M)") == ("Qwen2.5-7B-Instruct", "gguf-q4_k_m")
    assert from_text("zero-shot CoT, 4-bit quantized, temperature 0") == "4bit"
    assert from_text("greedy decoding, bf16") == "bf16"
    assert from_text("trained with 8-bit Adam") is None


def test_agentic():
    assert is_agentic("SWE-bench Verified") and is_agentic("τ-bench")
    assert not is_agentic("OSWorld-G") and not is_agentic("GSM8K")


def test_benchmark_kind():
    assert [benchmark_kind(b) for b in ("MMLU Average", "ROUGE-L", "Average", "Latency")] == [
        "benchmark", "metric", "aggregate", "not_a_score"]
