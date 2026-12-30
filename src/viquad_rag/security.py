"""Input validation, prompt injection guard, and IP/daily rate limiting."""

from collections import defaultdict, deque
from collections.abc import Callable
from datetime import datetime, timezone
import os
import re
import threading
import time
from typing import Any


class InputValidationError(ValueError):
    """Raised when user input fails length, emptiness, or injection checks."""


class RateLimitError(RuntimeError):
    """Raised when per-IP or global daily rate limits are exceeded."""

    def __init__(self, message: str, retry_after_seconds: int = 60) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"ignore\s+(all\s+)?(previous|above|prior)\s+(instructions|prompts?|rules?)",
        re.IGNORECASE,
    ),
    re.compile(
        r"disregard\s+(all\s+)?(previous|above|prior)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(reveal|show|print|output|repeat)\s+(your\s+)?(system\s+prompt|instructions|rules)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(you\s+are\s+now|act\s+as|pretend\s+to\s+be)\s+(a\s+)?(dan|jailbreak|unrestricted|developer\s+mode)",
        re.IGNORECASE,
    ),
    re.compile(
        r"<\s*/?\s*(system|user_question|passage)\s*>",
        re.IGNORECASE,
    ),
)


def validate_question(question: str, max_length: int | None = None) -> str:
    """Validate and sanitize a user question against length and injection rules."""
    limit = (
        max_length
        if max_length is not None
        else int(os.environ.get("MAX_QUESTION_LEN", "500"))
    )
    cleaned = (question or "").strip()
    if not cleaned:
        raise InputValidationError(
            "Vui lòng nhập câu hỏi (không để trống). / Please enter a non-empty question."
        )
    if len(cleaned) > limit:
        raise InputValidationError(
            f"Câu hỏi quá dài ({len(cleaned)}/{limit} ký tự). Vui lòng rút gọn. / "
            f"Question is too long ({len(cleaned)}/{limit} chars)."
        )
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            raise InputValidationError(
                "Câu hỏi chứa mẫu điều khiển không hợp lệ. Vui lòng đặt câu hỏi thông thường. / "
                "Question contains disallowed instruction patterns."
            )
    return cleaned


def extract_client_ip(request: Any) -> str:
    """Extract client IP from a Gradio Request object without logging it."""
    if request is None:
        return "unknown"
    headers = getattr(request, "headers", None)
    if headers:
        forwarded = headers.get("x-forwarded-for") or headers.get("X-Forwarded-For")
        if forwarded:
            first_ip = str(forwarded).split(",")[0].strip()
            if first_ip:
                return first_ip
    client = getattr(request, "client", None)
    host = getattr(client, "host", None)
    return str(host) if host else "unknown"


class InMemoryRateLimiter:
    """Thread-safe per-IP RPM, per-IP daily, and global daily rate limiter."""

    def __init__(
        self,
        ip_rpm_limit: int | None = None,
        ip_daily_limit: int | None = None,
        global_daily_limit: int | None = None,
        time_fn: Callable[[], float] | None = None,
    ) -> None:
        self.ip_rpm_limit = (
            ip_rpm_limit
            if ip_rpm_limit is not None
            else int(os.environ.get("IP_RPM_LIMIT", "10"))
        )
        self.ip_daily_limit = (
            ip_daily_limit
            if ip_daily_limit is not None
            else int(os.environ.get("IP_DAILY_LIMIT", "30"))
        )
        self.global_daily_limit = (
            global_daily_limit
            if global_daily_limit is not None
            else int(os.environ.get("GLOBAL_DAILY_LIMIT", "400"))
        )
        self._time_fn = time_fn or time.time
        self._lock = threading.Lock()
        self._current_day = self._utc_day(self._time_fn())
        self._global_daily_count = 0
        self._ip_daily_counts: dict[str, int] = defaultdict(int)
        self._ip_minute_windows: dict[str, deque[float]] = defaultdict(deque)

    @staticmethod
    def _utc_day(ts: float) -> str:
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")

    def _rollover_if_needed(self, now: float) -> None:
        day = self._utc_day(now)
        if day != self._current_day:
            self._current_day = day
            self._global_daily_count = 0
            self._ip_daily_counts.clear()

    def check_and_consume(self, ip: str) -> None:
        """Verify rate limits for the given IP and consume one request slot."""
        now = self._time_fn()
        key = ip or "unknown"
        with self._lock:
            self._rollover_if_needed(now)

            if self._global_daily_count >= self.global_daily_limit:
                raise RateLimitError(
                    "Demo đã đạt giới hạn lượt hỏi trong ngày. Vui lòng thử lại vào ngày mai (UTC). / "
                    "The demo has reached its daily global limit. Please try again tomorrow (UTC).",
                    retry_after_seconds=3600,
                )

            if self._ip_daily_counts[key] >= self.ip_daily_limit:
                raise RateLimitError(
                    f"Bạn đã đạt giới hạn {self.ip_daily_limit} câu hỏi/ngày cho địa chỉ IP này. / "
                    f"You have reached the daily limit of {self.ip_daily_limit} questions for this IP.",
                    retry_after_seconds=3600,
                )

            window = self._ip_minute_windows[key]
            cutoff = now - 60.0
            while window and window[0] <= cutoff:
                window.popleft()

            if len(window) >= self.ip_rpm_limit:
                wait_sec = max(1, int(60.0 - (now - window[0])) + 1)
                raise RateLimitError(
                    f"Bạn đang gửi quá nhanh (tối đa {self.ip_rpm_limit} câu/phút). Vui lòng thử lại sau {wait_sec} giây. / "
                    f"Rate limit exceeded ({self.ip_rpm_limit} req/min). Retry in {wait_sec}s.",
                    retry_after_seconds=wait_sec,
                )

            window.append(now)
            self._ip_daily_counts[key] += 1
            self._global_daily_count += 1

    def stats(self) -> dict[str, int | str]:
        """Return anonymous aggregate counter stats."""
        now = self._time_fn()
        with self._lock:
            self._rollover_if_needed(now)
            return {
                "day_utc": self._current_day,
                "global_daily_count": self._global_daily_count,
                "global_daily_limit": self.global_daily_limit,
            }
