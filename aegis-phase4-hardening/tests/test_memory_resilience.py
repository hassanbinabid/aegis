"""
Phase 4 (hardening pass) — tests for memory/resilience.py's retry policy.
No network/Pinecone needed: exercises call_with_retries() directly
against fake async functions that raise real pinecone exception classes,
so the retryable/non-retryable classification is proven against the
actual exception types memory/pinecone_store.py will see, not stand-ins.

Run: python3 tests/test_memory_resilience.py
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memory.resilience import call_with_retries

PASS = "PASS"
FAIL = "FAIL"
_results = []


def _check(name: str, condition: bool, detail: str = "") -> None:
    status = PASS if condition else FAIL
    _results.append((name, status, detail))
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not condition else ""))


async def test_retries_transient_then_succeeds():
    from pinecone.errors.exceptions import PineconeConnectionError

    attempts = {"n": 0}

    async def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise PineconeConnectionError("simulated transient network blip")
        return "ok"

    result = await call_with_retries(flaky, max_attempts=5, base_delay=0.01)
    _check("resilience: succeeds after transient errors", result == "ok")
    _check("resilience: retried the expected number of times", attempts["n"] == 3, str(attempts["n"]))


async def test_gives_up_after_max_attempts():
    from pinecone.errors.exceptions import PineconeTimeoutError

    attempts = {"n": 0}

    async def always_times_out():
        attempts["n"] += 1
        raise PineconeTimeoutError("simulated persistent timeout")

    raised = False
    try:
        await call_with_retries(always_times_out, max_attempts=3, base_delay=0.01)
    except Exception:
        raised = True

    _check("resilience: raises after exhausting max_attempts", raised)
    _check("resilience: made exactly max_attempts tries, no more", attempts["n"] == 3, str(attempts["n"]))


async def test_does_not_retry_config_errors():
    from pinecone.errors.exceptions import NotFoundError, UnauthorizedError, ValidationError

    for exc_cls in (NotFoundError, UnauthorizedError, ValidationError):
        attempts = {"n": 0}

        async def fails_config(exc_cls=exc_cls):
            attempts["n"] += 1
            raise exc_cls("simulated config error")

        raised = False
        try:
            await call_with_retries(fails_config, max_attempts=5, base_delay=0.01)
        except Exception:
            raised = True

        _check(f"resilience: {exc_cls.__name__} propagates immediately (not retried)", raised)
        _check(
            f"resilience: {exc_cls.__name__} made exactly 1 attempt (no retries wasted)",
            attempts["n"] == 1,
            str(attempts["n"]),
        )


async def test_non_pinecone_exception_not_retried():
    """A plain bug (e.g. a TypeError from a coding mistake) should never
    be silently retried — only known-transient Pinecone errors are."""
    attempts = {"n": 0}

    async def buggy():
        attempts["n"] += 1
        raise ValueError("not a pinecone error at all")

    raised = False
    try:
        await call_with_retries(buggy, max_attempts=5, base_delay=0.01)
    except ValueError:
        raised = True

    _check("resilience: arbitrary ValueError propagates immediately", raised)
    _check("resilience: arbitrary ValueError made exactly 1 attempt", attempts["n"] == 1, str(attempts["n"]))


async def run_all():
    await test_retries_transient_then_succeeds()
    await test_gives_up_after_max_attempts()
    await test_does_not_retry_config_errors()
    await test_non_pinecone_exception_not_retried()

    print("\n=== Summary ===")
    n_pass = sum(1 for _, s, _ in _results if s == PASS)
    print(f"{n_pass}/{len(_results)} checks passed")
    if n_pass != len(_results):
        print("\nFailures:")
        for name, status, detail in _results:
            if status == FAIL:
                print(f"  - {name}: {detail}")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(run_all())
