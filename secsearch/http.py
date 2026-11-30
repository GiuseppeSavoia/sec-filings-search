"""Rate-limited HTTP client with retries, plus a small on-disk cache.

SEC fair-access policy: a descriptive User-Agent ("First Last email") and at most 10 requests per second.
We stay at 8 per second, retry transient errors (429, 5xx, network) with exponential backoff and honour
Retry-After. The User-Agent is read from the SEC_USER_AGENT environment variable and is never logged.
"""
from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

UA_ENV = "SEC_USER_AGENT"
RETRY_STATUS = {429, 500, 502, 503, 504}
# Generic identifier for non-SEC sites (Wikipedia): never the SEC User-Agent, which contains an email.
PROJECT_USER_AGENT = "sec-filings-search/0.1 (research project; python-requests)"


class HttpError(RuntimeError):
    pass


class MissingUserAgent(RuntimeError):
    pass


def user_agent_from_env() -> str:
    """The SEC User-Agent from the environment, or a clear error if it is missing or has no email."""
    ua = os.environ.get(UA_ENV, "").strip()
    if not ua or "@" not in ua:
        raise MissingUserAgent(
            f"Set the {UA_ENV} environment variable to 'First Last email@domain' before downloading from the SEC "
            "(required by the SEC fair-access policy)."
        )
    return ua


class RateLimitedClient:
    """GET with a global request-rate limit (thread safe), retries and timeouts."""

    def __init__(self, user_agent: str | None = None, max_per_second: float = 8.0, retries: int = 4,
                 timeout: float = 30.0, backoff: float = 2.0, session=None):
        ua = user_agent if user_agent is not None else user_agent_from_env()
        self.session = session if session is not None else requests.Session()
        self.session.headers.update({"User-Agent": ua, "Accept-Encoding": "gzip, deflate"})
        self.min_interval = 1.0 / max_per_second if max_per_second > 0 else 0.0
        self.retries = retries
        self.timeout = timeout
        self.backoff = backoff
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def _throttle(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = self._next_slot - now
            self._next_slot = max(now, self._next_slot) + self.min_interval
        if wait > 0:
            time.sleep(wait)

    def get(self, url: str):
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            self._throttle()
            retry_after = None
            try:
                resp = self.session.get(url, timeout=self.timeout)
            except requests.RequestException as exc:  # network errors, timeouts
                last_error, resp = exc, None
            if resp is not None:
                if resp.status_code == 200:
                    return resp
                if resp.status_code == 404:
                    raise HttpError(f"404 not found: {url}")
                if resp.status_code == 403:
                    raise HttpError(f"403 forbidden: {url} (missing or generic User-Agent, or the file does "
                                    "not exist: EDGAR archives answer 403 for missing files)")
                if resp.status_code not in RETRY_STATUS:
                    raise HttpError(f"HTTP {resp.status_code}: {url}")
                last_error = HttpError(f"HTTP {resp.status_code}")
                retry_after = resp.headers.get("Retry-After")
            if attempt < self.retries:
                delay = float(retry_after) if retry_after and retry_after.isdigit() else self.backoff ** attempt
                logger.debug("Attempt %d failed for %s (%s): retrying in %.1fs", attempt + 1, url, last_error, delay)
                time.sleep(delay)
        raise HttpError(f"Request failed after {self.retries + 1} attempts: {url} ({last_error})")


def write_atomic(path: Path, data: bytes) -> None:
    """Write via a temporary file + rename, so an interrupted run never leaves a truncated file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def is_fresh(path: Path, max_age_days: float | None) -> bool:
    """True if the file exists and is younger than max_age_days (None: never expires)."""
    if not path.exists():
        return False
    return max_age_days is None or (time.time() - path.stat().st_mtime) < max_age_days * 86400


def fetch_cached(client: RateLimitedClient, url: str, path: Path, max_age_days: float | None = None) -> bytes:
    """Raw bytes of `url`, served from `path` when cached (and fresh), otherwise downloaded and saved."""
    if is_fresh(path, max_age_days):
        return path.read_bytes()
    data = client.get(url).content
    write_atomic(path, data)
    return data
