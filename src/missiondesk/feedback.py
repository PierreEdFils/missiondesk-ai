"""Small UI-facing helper that makes feedback submission rerun-safe."""

from __future__ import annotations

from typing import Protocol


class FeedbackService(Protocol):
    def submit_feedback(self, trace_id: str, rating: str) -> bool: ...


def submit_feedback_once(
    service: FeedbackService,
    trace_id: str,
    rating: str,
    submitted_trace_ids: set[str],
) -> bool:
    """Save at most once per trace in a UI session and mark only successful writes."""
    if trace_id in submitted_trace_ids:
        return False
    saved = service.submit_feedback(trace_id, rating)
    if saved:
        submitted_trace_ids.add(trace_id)
    return saved
