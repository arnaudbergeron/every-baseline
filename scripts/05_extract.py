#!/usr/bin/env python3
"""Extract the scores of every paper that has text and is still pending. Needs the server of scripts/serve_model.sh.

Every raw response is appended to <db>.responses.jsonl before it is parsed. The run can be stopped (SIGTERM, Ctrl-C) and
started again: papers in flight stay pending. A paper whose answer ran out of tokens keeps its complete records but is
marked extraction_failed.

    python scripts/05_extract.py --db data/baselines.db
"""
import argparse
import asyncio
import json
import logging
import re
import signal
from pathlib import Path

from tqdm import tqdm

from baselinedb import db as database
from baselinedb.config import BASE_URL, MODEL
from baselinedb.extract import extract_paper
from baselinedb.llm import make_client, served_context

# The server went away: nothing is wrong with the paper, so it stays pending.
TRANSIENT = re.compile(r"Connection error|Error code: 50[023]|EngineCore|EngineDead")


async def process(paper, a, client, context: int, semaphore: asyncio.Semaphore, log) -> str:
    arxiv_id, title = paper["arxiv_id"], paper["title"] or paper["arxiv_id"]

    def keep_response(arxiv_id, finish_reason, raw):
        log.write(json.dumps({"arxiv_id": arxiv_id, "finish_reason": finish_reason, "raw": raw}) + "\n")
        log.flush()

    async with semaphore:
        with database.connect(a.db) as db:
            (text,) = db.execute("SELECT html_text FROM raw_content WHERE arxiv_id = ?", [arxiv_id]).fetchone()
        try:
            result = await extract_paper(client, a.model, context, arxiv_id, title, text, keep_response)
        except Exception as exc:  # noqa: BLE001 (recorded per paper)
            error = str(exc)[:500]
            if TRANSIENT.search(error):
                return "left pending"
            with database.connect(a.db) as db:
                database.set_extraction_status(db, arxiv_id, "extraction_failed", error)
            return "failed"
    with database.connect(a.db) as db:
        n = database.save_results(db, arxiv_id, title, result.records, a.model)
        database.save_meta(db, arxiv_id, result.meta, a.model)
        if result.truncated:
            database.set_extraction_status(db, arxiv_id, "extraction_failed", f"output truncated, {n} rows kept")
            return "truncated"
        database.set_extraction_status(db, arxiv_id, "extracted")
    return "extracted"


async def run(a) -> None:
    database.create(a.db)
    only = {i for i in re.split(r"[,\s]+", a.ids.read_text()) if i} if a.ids else None
    with database.connect(a.db) as db:
        papers = [p for p in db.execute("SELECT * FROM papers WHERE fetch_status = 'fetched'").fetchall()
                  if (p["arxiv_id"] in only if only is not None else p["extraction_status"] == "pending")]
    print(f"{len(papers)} papers to extract")
    client, context = make_client(a.base_url, a.timeout), served_context(a.base_url)
    semaphore = asyncio.Semaphore(a.concurrency)
    stop = asyncio.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(sig, stop.set)

    counts: dict[str, int] = {}
    with open(f"{a.db}.responses.jsonl", "a") as log, tqdm(total=len(papers)) as progress:
        stopped = asyncio.create_task(stop.wait())
        tasks = {asyncio.create_task(process(p, a, client, context, semaphore, log)) for p in papers}
        while tasks and not stop.is_set():
            done, _ = await asyncio.wait(tasks | {stopped}, return_when=asyncio.FIRST_COMPLETED)
            for task in done - {stopped}:
                tasks.discard(task)
                counts[task.result()] = counts.get(task.result(), 0) + 1
                progress.update()
        for task in tasks | {stopped}:
            task.cancel()
        await asyncio.gather(*tasks, stopped, return_exceptions=True)
    print(counts, f"{len(tasks)} not finished" if tasks else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--base-url", default=BASE_URL)
    ap.add_argument("--model", default=MODEL, help="the name the server gives the model")
    ap.add_argument("--concurrency", type=int, default=64, help="papers in flight")
    ap.add_argument("--timeout", type=float, default=10800, help="seconds per paper")
    ap.add_argument("--ids", type=Path, help="file of arXiv ids to extract, or extract again, whatever their status")
    logging.basicConfig(level=logging.WARNING)
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
