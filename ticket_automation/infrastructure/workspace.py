"""Concrete Git and filesystem workspace inspection adapter."""

from __future__ import annotations

from pathlib import Path

from ..application.ports.inspection import InspectionPolicy
from ..application.ports.workspace import (
    ChangedFilesInspection,
    WorkspaceEnvironmentSnapshot,
    WorkspaceInspection,
    WorkspaceInspectionFailureKind,
    WorkspaceInspectionSession,
)
from ..audit import changed_files_including_untracked
from ..git import GitRepository
from ..git_safety import WorkspaceSnapshot
from ..inspection import InspectionBudget, InspectionFailure
from ..workspace_guard import capture_workspace_environment_snapshot


class GitWorkspaceInspector:
    """Capture bounded workspace facts without exposing a repository adapter."""

    def __init__(self, policy: InspectionPolicy) -> None:
        self._policy = policy

    def start_session(self, operation: str) -> InspectionBudget:
        return InspectionBudget(operation, self._policy)

    def inspect(
        self,
        repository_path: Path,
        *,
        operation: str,
        include_environment: bool,
        session: WorkspaceInspectionSession | None = None,
    ) -> WorkspaceInspection:
        repository = GitRepository(repository_path, policy=self._policy)
        budget = session or self.start_session(operation)
        environment = None
        if include_environment:
            try:
                environment = capture_workspace_environment_snapshot(
                    repository.path, budget=budget
                )
            except BaseException as error:  # noqa: BLE001 - evidence fails closed.
                environment = WorkspaceEnvironmentSnapshot(
                    repository_path=repository.path.absolute(),
                    environments=(),
                    inspection_errors=(f"scanner: {type(error).__name__}: {error}",),
                )
        try:
            snapshot = WorkspaceSnapshot.capture(repository, budget=budget)
            return WorkspaceInspection(snapshot=snapshot, environment=environment)
        except BaseException as error:  # noqa: BLE001 - boundary fails closed.
            kind = (
                WorkspaceInspectionFailureKind.INCOMPLETE
                if isinstance(error, InspectionFailure)
                else WorkspaceInspectionFailureKind.UNSAFE
            )
            return WorkspaceInspection(
                snapshot=None,
                environment=environment,
                error=f"{type(error).__name__}: {error}",
                failure_kind=kind,
            )

    def changed_files(
        self,
        repository_path: Path,
        baseline_sha: str,
        *,
        operation: str,
        session: WorkspaceInspectionSession | None = None,
    ) -> ChangedFilesInspection:
        repository = GitRepository(repository_path, policy=self._policy)
        budget = session or self.start_session(operation)
        try:
            return ChangedFilesInspection(
                paths=changed_files_including_untracked(
                    repository, baseline_sha, budget=budget
                )
            )
        except BaseException as error:  # noqa: BLE001 - boundary fails closed.
            return ChangedFilesInspection(
                paths=(), error=f"{type(error).__name__}: {error}"
            )


class GitWorkspaceInspectorFactory:
    def create(self, policy: InspectionPolicy) -> GitWorkspaceInspector:
        return GitWorkspaceInspector(policy)


__all__ = ["GitWorkspaceInspector", "GitWorkspaceInspectorFactory"]
