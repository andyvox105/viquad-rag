"""Burr lifecycle hooks for anonymous action and sub-step latency measurement."""

import math
import time
from collections import defaultdict
from typing import Any

from burr.core import Action, State
from burr.lifecycle import (
    PostEndSpanHook,
    PostRunStepHook,
    PreRunStepHook,
    PreStartSpanHook,
)
from burr.visibility import ActionSpan


def _percentile(values: list[float], pct: float) -> float:
    """Compute a linear-interpolated percentile without external dependencies."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _aggregate_timings(
    entries: list[dict[str, Any]], key_field: str
) -> dict[str, dict[str, float | int]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for item in entries:
        grouped[str(item[key_field])].append(float(item["duration_ms"]))

    summary: dict[str, dict[str, float | int]] = {}
    for name, durations in grouped.items():
        total = sum(durations)
        summary[name] = {
            "count": len(durations),
            "total_ms": round(total, 3),
            "mean_ms": round(total / len(durations), 3),
            "p95_ms": round(_percentile(durations, 95.0), 3),
        }
    return summary


class LatencyMetricsHook(
    PreRunStepHook,
    PostRunStepHook,
    PreStartSpanHook,
    PostEndSpanHook,
):
    """Collects anonymous execution latencies per Burr Action and sub-step span.

    Stores only action/span names, sequence IDs, and durations (ADR 0001 compliant).
    """

    def __init__(self) -> None:
        self._step_starts: dict[tuple[str, int, str], float] = {}
        self._span_starts: dict[tuple[str, int, int], float] = {}
        self.action_timings: list[dict[str, Any]] = []
        self.span_timings: list[dict[str, Any]] = []

    def reset(self) -> None:
        """Clear all recorded timings."""
        self._step_starts.clear()
        self._span_starts.clear()
        self.action_timings.clear()
        self.span_timings.clear()

    def pre_run_step(
        self,
        *,
        app_id: str,
        partition_key: str,
        sequence_id: int,
        state: State,
        action: Action,
        inputs: dict[str, Any],
        **future_kwargs: Any,
    ) -> None:
        self._step_starts[(app_id, sequence_id, action.name)] = time.perf_counter()

    def post_run_step(
        self,
        *,
        app_id: str,
        partition_key: str,
        sequence_id: int,
        state: State,
        action: Action,
        result: dict[str, Any] | None,
        exception: Exception,
        **future_kwargs: Any,
    ) -> None:
        started = self._step_starts.pop((app_id, sequence_id, action.name), None)
        if started is None:
            return
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.action_timings.append(
            {
                "action": action.name,
                "sequence_id": sequence_id,
                "duration_ms": round(elapsed_ms, 3),
                "failed": exception is not None,
            }
        )

    def pre_start_span(
        self,
        *,
        action: str,
        action_sequence_id: int,
        span: ActionSpan,
        span_dependencies: list[str],
        app_id: str,
        partition_key: str | None,
        **future_kwargs: Any,
    ) -> None:
        self._span_starts[(app_id, action_sequence_id, id(span))] = time.perf_counter()

    def post_end_span(
        self,
        *,
        action: str,
        action_sequence_id: int,
        span: ActionSpan,
        span_dependencies: list[str],
        app_id: str,
        partition_key: str | None,
        **future_kwargs: Any,
    ) -> None:
        started = self._span_starts.pop((app_id, action_sequence_id, id(span)), None)
        if started is None:
            return
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        action_name = getattr(action, "name", str(action))
        self.span_timings.append(
            {
                "action": action_name,
                "span": span.name,
                "action_sequence_id": action_sequence_id,
                "duration_ms": round(elapsed_ms, 3),
            }
        )

    def summarize(self) -> dict[str, dict[str, dict[str, float | int]]]:
        """Return aggregated count, total, mean, and p95 latency per action and span."""
        return {
            "actions": _aggregate_timings(self.action_timings, "action"),
            "spans": _aggregate_timings(self.span_timings, "span"),
        }
