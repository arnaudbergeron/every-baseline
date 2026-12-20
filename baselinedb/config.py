"""Paths and model settings shared by every step."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "prompts"
REFERENCE = ROOT / "reference"

USER_AGENT = "baselinedb/1.0 (research; single-stream)"

# arXiv HTML cache: one file per paper version, named <arxiv_id>v<version>.html.gz
HTML_CACHE = "data/arxiv_html"

# The vLLM server started by scripts/serve_model.sh
BASE_URL = "http://localhost:8000/v1"
MODEL = "qwen38-flash-next"

MAX_CONTEXT = 262144
