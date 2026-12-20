"""Download arXiv HTML pages politely, one request at a time.

arxiv.org/robots.txt asks for 15 s between requests. A 403, 429 or 503 answer pauses the run (Retry-After, else 10 min
doubling up to 1 h) and three in a row stop it. Other failures are retried twice and then logged.
"""
import time
import urllib.error
import urllib.request

from baselinedb.config import USER_AGENT

CRAWL_DELAY = 15.0
MAX_PROBES = 3          # versions tried per paper: the listed one, then downward
DEFAULT_VERSION = 5     # first version tried when the list does not name one


class Throttled(Exception):
    """arXiv refused three requests in a row."""


class Fetcher:
    def __init__(self, delay: float = CRAWL_DELAY):
        self.delay = max(delay, CRAWL_DELAY)
        self.last_start = float("-inf")
        self.refusals = 0

    def get(self, url: str) -> bytes | None:
        """The page body, or None if there is no such page."""
        failures = 0
        while True:
            time.sleep(max(0.0, self.last_start + self.delay - time.monotonic()))
            self.last_start = time.monotonic()
            try:
                request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "text/html,*/*"})
                with urllib.request.urlopen(request, timeout=90) as response:
                    body = response.read()
                self.refusals = 0
                return body
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    self.refusals = 0
                    return None
                if exc.code in (403, 429, 503):
                    self._pause(exc, url)
                    continue
                error = f"HTTP {exc.code}"
            except Exception as exc:  # noqa: BLE001 (network errors)
                error = repr(exc)
            failures += 1
            if failures > 2:
                raise RuntimeError(error)
            print(f"  {error} on {url}; retry in {60 * failures}s", flush=True)
            time.sleep(60 * failures)

    def _pause(self, exc: urllib.error.HTTPError, url: str) -> None:
        self.refusals += 1
        if self.refusals >= 3:
            raise Throttled(f"HTTP {exc.code} three times in a row (last: {url})")
        after = exc.headers.get("Retry-After")
        wait = int(after) if after and after.isdigit() else 600 * 2 ** (self.refusals - 1)
        wait = min(max(wait, 600), 3600)
        print(f"  HTTP {exc.code} on {url}; pausing {wait // 60} min", flush=True)
        time.sleep(wait)

    def paper(self, arxiv_id: str, version: int = 0) -> tuple[int, bytes] | None:
        """(version, HTML) of the newest version with an HTML page, starting from `version`."""
        for v in list(range(version or DEFAULT_VERSION, 0, -1))[:MAX_PROBES]:
            body = self.get(f"https://arxiv.org/html/{arxiv_id}v{v}")
            if body is not None:
                return v, body
        return None
