"""Harvest arXiv metadata over OAI-PMH (arXivRaw format).

One request returns about 1,300 records, with the version history of each paper. Records are appended to a JSONL file
next to a resumption-token file, so an interrupted harvest resumes where it stopped. OAI dates are record datestamps
(last metadata change), not submission dates: filter on `v1_date` afterwards.
"""
import calendar
import datetime as dt
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from pathlib import Path

from baselinedb.config import USER_AGENT

OAI_URL = "https://oaipmh.arxiv.org/oai"
OAI = "{http://www.openarchives.org/OAI/2.0/}"
RAW = "{http://arxiv.org/OAI/arXivRaw/}"
RETRYABLE = (429, 500, 502, 503, 504)


def _text(element, tag: str) -> str:
    child = element.find(RAW + tag)
    return " ".join((child.text or "").split()) if child is not None else ""


def _versions(raw) -> list[tuple[int, str]]:
    out = []
    for v in raw.findall(RAW + "version"):
        try:
            date = parsedate_to_datetime(_text(v, "date")).date().isoformat()
        except (TypeError, ValueError):
            date = ""
        out.append((int(v.get("version", "v0")[1:] or 0), date))
    return sorted(out)


def parse_page(xml: bytes) -> tuple[list[dict], str | None]:
    """The records of one ListRecords page, and the resumption token (None on the last page)."""
    root = ET.fromstring(xml)
    error = root.find(OAI + "error")
    if error is not None:
        if error.get("code") == "noRecordsMatch":
            return [], None
        raise RuntimeError(f"OAI error {error.get('code')}: {error.text}")
    listing = root.find(OAI + "ListRecords")
    records = []
    for rec in listing.findall(OAI + "record"):
        header = rec.find(OAI + "header")
        if header is not None and header.get("status") == "deleted":
            continue
        raw = rec.find(f"{OAI}metadata/{RAW}arXivRaw")
        if raw is None:
            continue
        versions = _versions(raw)
        records.append({
            "arxiv_id": _text(raw, "id"),
            "title": _text(raw, "title"),
            "authors": _text(raw, "authors"),
            "abstract": _text(raw, "abstract"),
            "categories": _text(raw, "categories").split(),
            "v1_date": versions[0][1] if versions else "",
            "version": versions[-1][0] if versions else None,
            "version_date": versions[-1][1] if versions else "",
        })
    token = listing.find(OAI + "resumptionToken")
    return records, ((token.text or "").strip() or None) if token is not None else None


def _get(params: dict, retries: int = 8) -> bytes:
    url = OAI_URL + "?" + urllib.parse.urlencode(params)
    for attempt in range(retries):
        wait = 10 * 2 ** attempt
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=300) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRYABLE:
                raise
            if exc.code == 503:     # OAI-PMH flow control, not a failure
                wait = max(wait, int(exc.headers.get("Retry-After") or 0))
        except (urllib.error.URLError, TimeoutError) as exc:
            print(f"  network error ({exc}); retry in {wait}s", flush=True)
        time.sleep(min(wait, 600))
    raise RuntimeError(f"OAI request failed after {retries} attempts: {url}")


def harvest(out: Path, set_spec: str, start: str, end: str, delay: float = 3.1) -> int:
    """Append every record with a datestamp in [start, end] to `out`; resume from `<out>.token` if present."""
    token_path = out.with_suffix(out.suffix + ".token")
    if token_path.exists():
        token = token_path.read_text().strip()
        if token == "DONE":
            print(f"{out} already complete")
            return 0
        params = {"verb": "ListRecords", "resumptionToken": token}
    else:
        params = {"verb": "ListRecords", "metadataPrefix": "arXivRaw", "set": set_spec, "from": start, "until": end}
    n = 0
    with out.open("a") as fh:
        while True:
            records, token = parse_page(_get(params))
            for r in records:
                fh.write(json.dumps(r) + "\n")
            fh.flush()
            n += len(records)
            # Saved only after the page is on disk: a crash re-reads at most one page.
            token_path.write_text(token or "DONE")
            if token is None:
                return n
            params = {"verb": "ListRecords", "resumptionToken": token}
            time.sleep(delay)


def month_windows(first: str, last: dt.date):
    """(label, first day, last day) for every month from `first` (YYYY-MM) to `last`. An open-ended window is too
    slow for the server; one month answers in under a minute."""
    year, month = map(int, first.split("-")[:2])
    while dt.date(year, month, 1) <= last:
        end = dt.date(year, month, calendar.monthrange(year, month)[1])
        yield f"{year:04d}-{month:02d}", dt.date(year, month, 1).isoformat(), min(end, last).isoformat()
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
