"""Report payload builder composing ingestion, records, and assembly mixins."""

from __future__ import annotations

from typing import Any

from agent_eval_workbench.bundle.assembly import _AssemblyMixin
from agent_eval_workbench.bundle.ingest import _IngestMixin
from agent_eval_workbench.bundle.normalize import DEFAULT_TITLE
from agent_eval_workbench.bundle.records import _RecordsMixin


class ReportPayloadBuilder(_IngestMixin, _RecordsMixin, _AssemblyMixin):
    """Collect bundles, trajectories and derived results into one report payload."""

    def __init__(self, title: str = DEFAULT_TITLE) -> None:
        self.title = title
        self._trajectories: dict[str, dict[str, Any]] = {}
        self._trajectory_order: list[str] = []
        self._evaluations: list[dict[str, Any]] = []
        self._costs: list[dict[str, Any]] = []
        self._attributions: list[dict[str, Any]] = []
        self._metrics: list[dict[str, Any]] = []
        self._replays: list[dict[str, Any]] = []
        self._calibrations: list[dict[str, Any]] = []
        self._who_and_when_raw: Any = None
        self._explicit_checks: list[dict[str, Any]] = []


__all__ = ["ReportPayloadBuilder"]
