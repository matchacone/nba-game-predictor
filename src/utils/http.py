"""Polite rate limiting, exponential backoff retries, and file download helpers."""

from __future__ import annotations

import logging
import random
import time
from pathlib import Path
from typing import Callable, TypeVar

import requests

from config import (
    HTTP_BACKOFF_BASE_SEC,
    HTTP_MAX_RETRIES,
    HTTP_TIMEOUT_SEC,
    NBA_API_DELAY_MAX_SEC,
    NBA_API_DELAY_MIN_SEC,
)

logger = logging.getLogger(__name__)
T = TypeVar("T")


class PoliteRateLimiter:
    """Enforces a jittered delay (default 0.8s–1.2s) between consecutive calls."""

    def __init__(
        self,
        min_delay: float = NBA_API_DELAY_MIN_SEC,
        max_delay: float = NBA_API_DELAY_MAX_SEC,
    ) -> None:
        self.min_delay = min_delay
        self.max_delay = max_delay
        self._last_call: float = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        if self._last_call > 0:
            target_delay = random.uniform(self.min_delay, self.max_delay)
            elapsed = now - self._last_call
            remaining = target_delay - elapsed
            if remaining > 0:
                time.sleep(remaining)
        self._last_call = time.monotonic()


def retry_with_backoff(
    fn: Callable[[], T],
    *,
    max_retries: int = HTTP_MAX_RETRIES,
    base_delay: float = HTTP_BACKOFF_BASE_SEC,
    retryable_exceptions: tuple[type[Exception], ...] = (Exception,),
    description: str = "request",
) -> T:
    """Execute `fn` with exponential backoff and jitter on transient failures."""
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except retryable_exceptions as exc:
            last_exc = exc
            if attempt == max_retries:
                break
            sleep_sec = base_delay * (2 ** (attempt - 1)) + random.uniform(0.1, 0.5)
            logger.warning(
                "%s failed (attempt %d/%d): %s — retrying in %.2fs",
                description,
                attempt,
                max_retries,
                exc,
                sleep_sec,
            )
            time.sleep(sleep_sec)
    assert last_exc is not None
    raise last_exc


def download_file(
    url: str,
    dest: Path,
    *,
    force: bool = False,
    timeout: int = HTTP_TIMEOUT_SEC,
) -> Path:
    """Download a file to `dest` with atomic write and exponential backoff retries."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        logger.debug("Cache hit: %s", dest)
        return dest

    def _fetch() -> bytes:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        return resp.content

    content = retry_with_backoff(
        _fetch,
        retryable_exceptions=(requests.RequestException,),
        description=f"GET {url}",
    )
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    tmp_path.write_bytes(content)
    tmp_path.replace(dest)
    logger.info("Downloaded %s (%.1f KB)", dest.name, len(content) / 1024.0)
    return dest
