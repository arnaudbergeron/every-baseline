"""The vLLM server, through its OpenAI-compatible API."""
import json
import urllib.request

import httpx
from openai import AsyncOpenAI

from baselinedb.config import MAX_CONTEXT

# Characters per token, used only when the server cannot count. The papers average 3.2; a low value errs towards
# reserving too much.
CHARS_PER_TOKEN = 2.5


def make_client(base_url: str, timeout: float) -> AsyncOpenAI:
    # No retries: a long generation that timed out would restart from nothing.
    return AsyncOpenAI(base_url=base_url, api_key="EMPTY", timeout=timeout, max_retries=0)


def served_context(base_url: str) -> int:
    """The context length the server was started with (--max-model-len), at most MAX_CONTEXT."""
    with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=10) as fh:
        return min(MAX_CONTEXT, max(int(m["max_model_len"]) for m in json.load(fh)["data"] if m.get("max_model_len")))


async def count_tokens(client: AsyncOpenAI, model: str, messages: list[dict], thinking: bool) -> int:
    """The prompt length as the server sees it, chat template included."""
    url = str(client.base_url).rstrip("/").removesuffix("/v1") + "/tokenize"
    try:
        async with httpx.AsyncClient(timeout=120) as http:
            r = await http.post(url, json={
                "model": model, "messages": messages, "add_generation_prompt": True,
                "chat_template_kwargs": {"enable_thinking": thinking}})
        r.raise_for_status()
        return int(r.json()["count"])
    except (httpx.HTTPError, KeyError, ValueError):     # endpoint unavailable
        return int(sum(len(m["content"]) for m in messages) / CHARS_PER_TOKEN)


def json_format(name: str, schema: dict) -> dict:
    return {"type": "json_schema", "json_schema": {"name": name, "schema": schema}}
