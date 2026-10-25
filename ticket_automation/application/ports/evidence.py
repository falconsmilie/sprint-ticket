"""Application-owned contracts for guarded run evidence transitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, TypeVar

from ...domain.task_results import TaskResult
from ...models import AttemptPhase
from ..agent_execution import (
    AgentExecution,
    AgentExecutionRequest,
    AttemptArtifactLayout,
)
from .ownership import EvidenceOwnershipLost
from .workspace import WorkspaceGuardInspection

ResultT = TypeVar("ResultT", bound=TaskResult)


@dataclass(frozen=True)
class WritableAttemptState:
    sequence: int
    phase: AttemptPhase
    artifact_directory: str
    artifact_layout: AttemptArtifactLayout
    revision: str
    process_started: bool
    before_workspace_fingerprint: str | None
    after_workspace_fingerprint: str | None
    execution_path: str | None


@dataclass(frozen=True)
class WritableAttemptLoad:
    attempt: WritableAttemptState | None
    error: str | None = None


class GuardedEvidenceStore(Protocol):
    def revalidate(self, layout: AttemptArtifactLayout) -> None: ...

    def load_writable_attempt(
        self,
        layout: AttemptArtifactLayout,
        *,
        phase: AttemptPhase,
    ) -> WritableAttemptLoad: ...

    def record_before(
        self,
        attempt: WritableAttemptState,
        *,
        fingerprint: str | None,
        error: str | None,
    ) -> WritableAttemptState: ...

    def record_started(self, attempt: WritableAttemptState) -> WritableAttemptState: ...

    def record_after(
        self,
        attempt: WritableAttemptState,
        *,
        fingerprint: str | None,
        error: str | None,
    ) -> WritableAttemptState: ...

    def write_execution(
        self,
        request: AgentExecutionRequest[ResultT],
        execution: AgentExecution[ResultT],
    ) -> None: ...

    def record_execution(
        self, attempt: WritableAttemptState
    ) -> WritableAttemptState: ...

    def write_workspace_guard(
        self,
        layout: AttemptArtifactLayout,
        attempt: WritableAttemptState | None,
        inspection: WorkspaceGuardInspection,
    ) -> WorkspaceGuardInspection: ...


__all__ = [
    "EvidenceOwnershipLost",
    "GuardedEvidenceStore",
    "WritableAttemptLoad",
    "WritableAttemptState",
]
