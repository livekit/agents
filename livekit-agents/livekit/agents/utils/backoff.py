"""Backoff for fallback-adapter recovery probes.

When a provider in a fallback adapter fails, the adapter re-probes it in the
background to find out whether it is healthy again. Without throttling, every
failed turn triggers a fresh probe, which is a full request nobody reads output
from. While a provider is down or rate-limiting, that keeps it unhealthy and
burns quota.

``RecoveryBackoff`` spaces those probes out exponentially (capped, with jitter).
Pass an instance as ``recovery_backoff=`` to an adapter to opt in; pass ``None``
(the default) to keep probing after every failure, as before. A ``Retry-After``
hint found on the failure (see :func:`parse_retry_after`) is honored in place of
the computed delay.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from email.utils import parsedate_to_datetime

__all__ = ["RecoveryBackoff", "RecoveryTracker", "parse_retry_after", "retry_after_from_exception"]


@dataclass(frozen=True)
class RecoveryBackoff:
    """Configuration for recovery-probe backoff.

    Args:
        base_delay: delay after the first failed probe, in seconds.
        factor: multiplier applied per consecutive failure.
        max_delay: cap for the computed delay, in seconds.
        jitter: fraction of the delay to randomize by (``0`` disables jitter,
            spreading delays over ``[delay * (1 - jitter), delay * (1 + jitter)]``).
    """

    base_delay: float = 1.0
    factor: float = 2.0
    max_delay: float = 60.0
    jitter: float = 0.1

    def __post_init__(self) -> None:
        if self.base_delay < 0:
            raise ValueError("base_delay must be non-negative")
        if self.factor < 1:
            raise ValueError("factor must be >= 1")
        if self.max_delay < self.base_delay:
            raise ValueError("max_delay must be >= base_delay")
        if not 0.0 <= self.jitter < 1.0:
            raise ValueError("jitter must be in [0, 1)")


def _safe_exponent(n: int, cfg: RecoveryBackoff) -> int:
    """Cap the exponent so ``factor ** n`` can't overflow a float.

    Once ``base_delay * factor**k`` would exceed ``max_delay``, the cap applies anyway,
    so clamping the exponent at that point changes nothing. ``factor >= 1`` is enforced
    by ``RecoveryBackoff``; ``factor == 1`` degenerates to ``base_delay`` forever.
    """
    if cfg.factor == 1.0 or cfg.base_delay == 0.0 or cfg.max_delay <= 0.0:
        return 0
    limit = math.ceil(math.log(cfg.max_delay / cfg.base_delay, cfg.factor))
    return min(max(n, 0), max(limit, 0))


class RecoveryTracker:
    """Per-adapter bookkeeping: when each provider may be probed again.

    Tracks consecutive recovery-probe failures per target key. Targets are keyed by an
    opaque integer (e.g. the provider's index in the adapter) so one provider's outage
    never slows down the recovery of another. With ``backoff=None`` the tracker is a
    pass-through: probes are always allowed and failures are not recorded.
    """

    def __init__(
        self,
        backoff: RecoveryBackoff | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._cfg = backoff
        self._clock = clock
        self._failures: dict[int, int] = {}
        self._not_before: dict[int, float] = {}

    @property
    def enabled(self) -> bool:
        return self._cfg is not None

    def ready(self, key: int) -> bool:
        """Whether a recovery probe for ``key`` may run now."""
        cfg = self._cfg
        if cfg is None:
            return True
        return self._clock() >= self._not_before.get(key, 0.0)

    def record_failure(self, key: int, retry_after: float | None = None) -> None:
        """Register a failed probe and compute when the next one may run."""
        cfg = self._cfg
        if cfg is None:
            return
        failures = self._failures.get(key, 0) + 1
        self._failures[key] = failures
        if retry_after is not None and retry_after > 0:
            # honor the provider's hint, clamped so a broken hint can't pin the provider forever
            delay = min(cfg.max_delay, retry_after)
        else:
            exponent = _safe_exponent(failures - 1, cfg)
            delay = min(cfg.max_delay, cfg.base_delay * (cfg.factor**exponent))
            if cfg.jitter:
                delay *= 1.0 + random.uniform(-cfg.jitter, cfg.jitter)
                delay = max(delay, 0.0)
        self._not_before[key] = self._clock() + delay

    def record_success(self, key: int) -> None:
        """Reset the failure count for ``key`` after a successful probe."""
        self._failures.pop(key, None)
        self._not_before.pop(key, None)


def parse_retry_after(value: object) -> float | None:
    """Parse a Retry-After header value into seconds from now.

    Accepts either delay-seconds ("120") or an HTTP-date. Returns ``None`` when the
    value is missing or unparsable, and clamps negative results to 0.
    """
    if not isinstance(value, str) or not value.strip():
        return None

    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass

    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if parsed is None:
        return None
    now = time.time()
    try:
        timestamp = parsed.timestamp()
    except (OverflowError, OSError, ValueError):
        return None
    return max(0.0, timestamp - now)


def retry_after_from_exception(exc: BaseException) -> float | None:
    """Best-effort Retry-After (in seconds) from an exception's HTTP response.

    Accepts anything with a ``response.headers`` mapping (e.g. ``openai.APIStatusError``).
    Returns ``None`` when the exception carries no usable hint.

    Providers' 429s are often wrapped by the SDK before they reach the fallback adapter
    (e.g. an exhausted attempt surfaces as ``APIConnectionError(...) from APIStatusError``),
    so the cause chain is walked: the innermost ``Retry-After`` wins.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        hint = _retry_after_of(current)
        if hint is not None:
            return hint
        cause = current.__cause__
        current = cause if cause is not None else current.__context__
    return None


def _retry_after_of(exc: BaseException) -> float | None:
    retry_after = getattr(exc, "retry_after", None)
    if isinstance(retry_after, (int, float)) and not isinstance(retry_after, bool):
        return float(retry_after) if retry_after >= 0 else None
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = None
    try:
        raw = headers.get("retry-after") or headers.get("Retry-After")
    except AttributeError:
        return None
    return parse_retry_after(raw)
