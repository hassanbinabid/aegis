"""
Phase 4 (hardening pass) — retry/backoff for transient Pinecone errors.

Split into its own module rather than folded into memory/pinecone_store.py
so the retry POLICY (what counts as transient, how many attempts, backoff
schedule) is in one reviewable place and unit-testable without a real
Pinecone connection (see tests/test_memory_resilience.py).

What's retried vs. not, deliberately:
  - RETRIED: connection errors, timeouts, rate limits, 5xx service errors
    — the class of failure that's plausibly gone on the next attempt.
  - NOT retried: auth errors (401/403), not-found (404), validation errors
    (400 — e.g. a dimension mismatch) — retrying these just delays an
    outcome that will never change without a human fixing something
    (wrong API key, wrong index name, wrong embedding dimension). Failing
    fast on these is more "production grade" than burning through retries
    and multiplying latency for an error that retrying can't fix.
"""

from __future__ import annotations

import asyncio
import logging
import random

logger = logging.getLogger("aegis.memory")

DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BASE_DELAY_SECONDS = 0.5
DEFAULT_MAX_DELAY_SECONDS = 4.0


def _is_retryable(exc: Exception) -> bool:
    """Retryable = transient (connection/timeout/rate-limit/5xx).
    Not retryable = anything that indicates a config problem (auth,
    not-found, validation/dimension-mismatch) that won't fix itself."""
    try:
        from pinecone.errors.exceptions import (
            NotFoundError,
            NotFoundException,
            PineconeApiValueError,
            PineconeConnectionError,
            PineconeTimeoutError,
            RateLimitError,
            RateLimitException,
            ServiceError,
            ServiceException,
            UnauthorizedError,
            UnauthorizedException,
            ValidationError,
        )
    except ImportError:
        # pinecone not installed (e.g. running against the fake store only)
        # — nothing to classify, so nothing is "a Pinecone error" at all.
        return False

    non_retryable = (
        NotFoundError,
        NotFoundException,
        UnauthorizedError,
        UnauthorizedException,
        ValidationError,
        PineconeApiValueError,
    )
    if isinstance(exc, non_retryable):
        return False

    retryable = (
        PineconeConnectionError,
        PineconeTimeoutError,
        RateLimitError,
        RateLimitException,
        ServiceError,
        ServiceException,
        ConnectionError,
        TimeoutError,
    )
    return isinstance(exc, retryable)


async def call_with_retries(
    fn,
    *args,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    base_delay: float = DEFAULT_BASE_DELAY_SECONDS,
    max_delay: float = DEFAULT_MAX_DELAY_SECONDS,
    **kwargs,
):
    """Await `fn(*args, **kwargs)` (an async callable), retrying with
    exponential backoff + jitter on transient errors only (see
    _is_retryable). Re-raises the last exception if all attempts are
    exhausted, or immediately on any non-retryable error — callers
    (memory/pinecone_store.py) don't need their own try/except for the
    retry decision, just for what to do once retries are exhausted."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return await fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 — deliberately broad, see _is_retryable for the actual filter
            if not _is_retryable(exc) or attempt == max_attempts:
                raise
            last_exc = exc
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            delay += random.uniform(0, delay * 0.1)  # jitter
            logger.warning(
                "Transient Pinecone error on attempt %d/%d (%s) — retrying in %.2fs",
                attempt,
                max_attempts,
                exc,
                delay,
            )
            await asyncio.sleep(delay)
    # Unreachable in practice (loop always returns or raises), kept for mypy.
    raise last_exc  # type: ignore[misc]
