"""Read one paper and return its records.

One request per paper: the whole text, greedy decoding, thinking off, and a JSON schema enforced while decoding.
"""
import json
import logging
import re
from dataclasses import dataclass, field

from openai import AsyncOpenAI

from baselinedb.config import PROMPTS
from baselinedb.llm import count_tokens, json_format
from baselinedb.schema import EXTRACTION_SCHEMA, NAME, flatten
from baselinedb.text import paper_body

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (PROMPTS / "extraction.txt").read_text()
INSTRUCTION = ("Extract all experimental results from this paper. "
               "Respond with a JSON object matching the schema exactly.")
TRUNCATED = "\n\n[Paper truncated here to fit the context window]"
# Tokens kept for the prompt; the rest of the context is the output budget. The longest record lists, not the longest
# papers, are what needs room.
PROMPT_TOKENS = 90112

# Reasoning tags are removed from the whole answer, also where it quotes a paper's prompt ("answer in <think> tags").
_REASONING = re.compile(r"<think>.*?</think>|(?i:</?think>)", re.S)

LIST_FIELDS = ("models", "benchmarks", "hardware")


@dataclass
class Extraction:
    records: list[dict]
    truncated: bool                             # the output budget ran out: some records were never written
    meta: dict = field(default_factory=dict)    # everything in the response that is not a record


def user_message(arxiv_id: str, title: str, text: str, max_chars: int | None = None) -> str:
    body = paper_body(text)
    if max_chars is not None and len(body) > max_chars:
        body = body[:max_chars] + TRUNCATED
    return f"Paper arXiv ID: {arxiv_id}\nPaper Title: {title}\n\nPaper Content:\n{body}\n\n{INSTRUCTION}"


async def fit_messages(client: AsyncOpenAI, model: str, arxiv_id: str, title: str, text: str) -> list[dict]:
    """The messages for a paper, cut from its end if they exceed PROMPT_TOKENS."""
    limit = None
    for _ in range(4):
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message(arxiv_id, title, text, limit)}]
        n = await count_tokens(client, model, messages, thinking=False)
        if n <= PROMPT_TOKENS:
            if limit is not None:
                log.warning("%s: paper cut to %d characters", arxiv_id, limit)
            return messages
        limit = int((len(paper_body(text)) if limit is None else limit) * PROMPT_TOKENS / n * 0.97)
    raise RuntimeError(f"{arxiv_id}: the prompt does not fit in {PROMPT_TOKENS} tokens")


def complete_items(raw: str, key: str) -> list[dict]:
    """The objects of the array `key` that were closed before the response was cut. Constrained decoding makes a cut
    response a valid prefix, so everything before the cut is usable."""
    start = raw.find(f'"{key}"')
    start = raw.find("[", start) if start >= 0 else -1
    if start < 0:
        return []
    decoder, items, i = json.JSONDecoder(), [], start + 1
    while True:
        while i < len(raw) and raw[i] in ", \t\r\n":
            i += 1
        if i >= len(raw) or raw[i] != "{":
            return items
        try:
            item, i = decoder.raw_decode(raw, i)
        except ValueError:      # the half-written last object
            return items
        items.append(item)


def parse_response(raw: str, finish_reason: str) -> Extraction:
    if finish_reason == "length":
        response = {key: complete_items(raw, key) for key in ("tables", *LIST_FIELDS)}
        response["extraction_notes"] = "truncated"
    else:
        response = json.loads(_REASONING.sub("", raw))
    meta = {k: v for k, v in response.items() if k != "tables"} | {"finish_reason": finish_reason}
    return Extraction(flatten(response), finish_reason == "length", meta)


async def extract_paper(client: AsyncOpenAI, model: str, context: int, arxiv_id: str, title: str, text: str,
                        on_response=None) -> Extraction:
    """`context` is the server's context length. `on_response(arxiv_id, finish_reason, raw)` is called before parsing."""
    response = await client.chat.completions.create(
        model=model,
        messages=await fit_messages(client, model, arxiv_id, title, text),
        max_tokens=context - PROMPT_TOKENS,
        temperature=0.0,
        response_format=json_format(NAME, EXTRACTION_SCHEMA),
        extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    choice = response.choices[0]
    raw = choice.message.content or ""
    if on_response:
        on_response(arxiv_id, choice.finish_reason, raw)
    if choice.finish_reason == "abort":
        raise RuntimeError("EngineCore aborted the request")     # the server is stopping; see TRANSIENT in 05_extract
    result = parse_response(raw, choice.finish_reason)
    result.meta["output_tokens"] = response.usage.completion_tokens if response.usage else None
    return result
