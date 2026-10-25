"""Concrete ownership-checked attempt and evidence storage adapter."""

from __future__ import annotations

import hashlib
from dataclasses import replace

from ..application.agent_execution import (
    EXECUTION_EVIDENCE_FILE,
    WORKSPACE_GUARD_FILE,
    AgentExecution,
    AgentExecutionRequest,
    AttemptArtifactLayout,
)
from ..application.ports.evidence import (
    GuardedEvidenceStore,
    WritableAttemptLoad,
    WritableAttemptState,
)
from ..application.ports.workspace import WorkspaceGuardInspection
from ..attempts import AttemptRecord, load_attempt_records, update_attempt
from ..domain.task_results import TaskResult
from ..execution_evidence import evidence_from_execution, write_execution_evidence
from ..models import AttemptPhase, AttemptStatus
from ..workspace_guard import write_workspace_guard_inspection


class FileSystemGuardedEvidenceStore(GuardedEvidenceStore):
    """Keep ownership revalidation adjacent to each authoritative write."""

    def revalidate(self, layout: AttemptArtifactLayout) -> None:
        layout.revalidate()

    def load_writable_attempt(
        self,
        layout: AttemptArtifactLayout,
        *,
        phase: AttemptPhase,
    ) -> WritableAttemptLoad:
        layout.revalidate()
        try:
            records = load_attempt_records(
                layout.run_root, run_ownership=layout.run_ownership
            )
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            return WritableAttemptLoad(
                None, f"attempt-association: {type(error).__name__}: {error}"
            )
        matches = tuple(
            item
            for item in records
            if item.phase is phase
            and item.status is AttemptStatus.STARTED
            and item.artifact_directory.resolve() == layout.attempt_root
        )
        if len(matches) != 1:
            return WritableAttemptLoad(
                None,
                "attempt-association: expected one in-progress attempt for "
                f"{layout.attempt_root}, found {len(matches)}",
            )
        layout.revalidate()
        return WritableAttemptLoad(_state(matches[0]))

    def record_before(
        self,
        attempt: WritableAttemptState,
        *,
        fingerprint: str | None,
        error: str | None,
    ) -> WritableAttemptState:
        record = self._current(attempt)
        metadata = record.metadata
        if error is not None:
            metadata = replace(metadata, before_workspace_error=error)
        return _state(
            update_attempt(
                record,
                before_workspace_fingerprint=fingerprint,
                metadata=metadata,
                run_ownership=record.artifact_layout.run_ownership,
            )
        )

    def record_started(self, attempt: WritableAttemptState) -> WritableAttemptState:
        record = self._current(attempt)
        return _state(
            update_attempt(
                record,
                process_started=True,
                run_ownership=record.artifact_layout.run_ownership,
            )
        )

    def record_after(
        self,
        attempt: WritableAttemptState,
        *,
        fingerprint: str | None,
        error: str | None,
    ) -> WritableAttemptState:
        record = self._current(attempt)
        changes: dict[str, object] = {}
        if fingerprint is not None:
            changes["after_workspace_fingerprint"] = fingerprint
        elif error is not None:
            changes["metadata"] = replace(record.metadata, after_workspace_error=error)
        return _state(
            update_attempt(
                record,
                run_ownership=record.artifact_layout.run_ownership,
                **changes,
            )
        )

    def write_execution(
        self,
        request: AgentExecutionRequest[TaskResult],
        execution: AgentExecution[TaskResult],
    ) -> None:
        layout = request.artifact_layout
        if layout is None:
            raise ValueError("guarded execution requires an artifact layout")
        layout.revalidate()
        write_execution_evidence(layout, evidence_from_execution(request, execution))
        layout.revalidate()

    def record_execution(self, attempt: WritableAttemptState) -> WritableAttemptState:
        record = self._current(attempt)
        return _state(
            update_attempt(
                record,
                execution_path=EXECUTION_EVIDENCE_FILE,
                run_ownership=record.artifact_layout.run_ownership,
            )
        )

    def write_workspace_guard(
        self,
        layout: AttemptArtifactLayout,
        attempt: WritableAttemptState | None,
        inspection: WorkspaceGuardInspection,
    ) -> WorkspaceGuardInspection:
        if attempt is None:
            return inspection
        self._current(attempt)
        path = layout.path(WORKSPACE_GUARD_FILE)
        persisted = replace(inspection, artifact_path=path)
        write_workspace_guard_inspection(persisted)
        layout.revalidate()
        return persisted

    def _current(self, expected: WritableAttemptState) -> AttemptRecord:
        layout = expected.artifact_layout
        layout.revalidate()
        records = load_attempt_records(
            layout.run_root, run_ownership=layout.run_ownership
        )
        record = next(
            (item for item in records if item.sequence == expected.sequence), None
        )
        if record is None or _state(record) != expected:
            raise RuntimeError("attempt evidence changed before guarded transition")
        assert record.artifact_layout is not None
        record.artifact_layout.revalidate()
        return record


def _state(record: AttemptRecord) -> WritableAttemptState:
    if record.artifact_layout is None:
        raise RuntimeError("attempt record is missing its bound artifact layout")
    revision = hashlib.sha256(repr(record).encode("utf-8")).hexdigest()
    return WritableAttemptState(
        sequence=record.sequence,
        phase=record.phase,
        artifact_directory=str(record.artifact_directory),
        artifact_layout=record.artifact_layout,
        revision=revision,
        process_started=record.process_started,
        before_workspace_fingerprint=record.before_workspace_fingerprint,
        after_workspace_fingerprint=record.after_workspace_fingerprint,
        execution_path=record.execution_path,
    )


__all__ = ["FileSystemGuardedEvidenceStore"]
