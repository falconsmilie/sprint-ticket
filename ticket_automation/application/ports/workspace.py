"""Application-owned workspace inspection values and port."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from ...inspection import InspectionPolicy
from ...models import AttemptPhase

WORKSPACE_GUARD_FORMAT = "ticket_automation.workspace_environment_guard"
WORKSPACE_GUARD_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class WorkspaceChange:
    name: str
    expected: str
    actual: str
    message: str


class WorkspaceSnapshot(Protocol):
    """Immutable facts returned by a concrete workspace inspection."""

    repository_path: Path
    branch: str | None
    head_sha: str | None
    staged_paths: tuple[str, ...]
    staged_diff_sha256: str | None
    tracked_diff_sha256: str | None
    untracked_paths: tuple[str, ...]
    untracked_file_hashes: tuple[tuple[str, str], ...]
    environment_roots: tuple[str, ...]
    inspection_complete: bool
    inspection_errors: tuple[str, ...]
    untracked_file_modes: tuple[tuple[str, str], ...]
    has_unstaged_changes: bool | None

    @property
    def fingerprint(self) -> str: ...

    def compare(self, current: WorkspaceSnapshot) -> tuple[WorkspaceChange, ...]: ...

    def matches(self, current: WorkspaceSnapshot) -> bool: ...

    def matches_fingerprint(self, expected_fingerprint: str) -> bool: ...


@dataclass(frozen=True)
class LocalEnvironment:
    kind: str
    root_path: Path
    marker_paths: tuple[Path, ...]

    @property
    def primary_marker_path(self) -> Path:
        return self.marker_paths[0]

    def to_dict(
        self, repository_path: Path, *, existed_before: bool | None = None
    ) -> dict[str, Any]:
        data: dict[str, Any] = {
            "kind": self.kind,
            "root": _relative_path(self.root_path, repository_path),
            "root_absolute_path": str(self.root_path),
            "markers": tuple(
                _relative_path(marker_path, repository_path)
                for marker_path in self.marker_paths
            ),
        }
        if existed_before is not None:
            data["existed_before"] = existed_before
        return data


@dataclass(frozen=True)
class WorkspaceEnvironmentSnapshot:
    repository_path: Path
    environments: tuple[LocalEnvironment, ...]
    inspection_errors: tuple[str, ...] = ()

    @property
    def inspection_complete(self) -> bool:
        return not self.inspection_errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_repository_path": str(self.repository_path),
            "environments": tuple(
                environment.to_dict(self.repository_path)
                for environment in self.environments
            ),
            "inspection_errors": self.inspection_errors,
        }


@dataclass(frozen=True)
class WorkspaceGuardInspection:
    phase: AttemptPhase
    timestamp: str
    artifact_path: Path | None
    before: WorkspaceEnvironmentSnapshot
    after: WorkspaceEnvironmentSnapshot
    new_environments: tuple[LocalEnvironment, ...]

    @property
    def has_violation(self) -> bool:
        return bool(self.new_environments)

    @property
    def has_inspection_failure(self) -> bool:
        return not (self.before.inspection_complete and self.after.inspection_complete)

    @property
    def requires_human(self) -> bool:
        return self.has_violation or self.has_inspection_failure

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": WORKSPACE_GUARD_SCHEMA_VERSION,
            "format": WORKSPACE_GUARD_FORMAT,
            "phase": self.phase.value,
            "timestamp": self.timestamp,
            "target_repository_path": str(self.after.repository_path),
            "environments_before": tuple(
                environment.to_dict(self.before.repository_path)
                for environment in self.before.environments
            ),
            "environments_after": tuple(
                environment.to_dict(self.after.repository_path)
                for environment in self.after.environments
            ),
            "new_environments": tuple(
                environment.to_dict(self.after.repository_path, existed_before=False)
                for environment in self.new_environments
            ),
            "inspection_errors_before": self.before.inspection_errors,
            "inspection_errors_after": self.after.inspection_errors,
        }


class WorkspaceInspectionFailureKind(StrEnum):
    INCOMPLETE = "incomplete"
    UNSAFE = "unsafe"


@dataclass(frozen=True)
class WorkspaceInspection:
    snapshot: WorkspaceSnapshot | None
    environment: WorkspaceEnvironmentSnapshot | None = None
    error: str | None = None
    failure_kind: WorkspaceInspectionFailureKind | None = None


@dataclass(frozen=True)
class ChangedFilesInspection:
    paths: tuple[str, ...]
    error: str | None = None


class WorkspaceInspector(Protocol):
    def start_session(self, operation: str) -> WorkspaceInspectionSession: ...

    def inspect(
        self,
        repository_path: Path,
        *,
        operation: str,
        include_environment: bool,
        session: WorkspaceInspectionSession | None = None,
    ) -> WorkspaceInspection: ...

    def changed_files(
        self,
        repository_path: Path,
        baseline_sha: str,
        *,
        operation: str,
        session: WorkspaceInspectionSession | None = None,
    ) -> ChangedFilesInspection: ...


class WorkspaceInspectionSession(Protocol):
    """Shared deadline token for one cohesive physical inspection."""

    operation: str
    policy: InspectionPolicy
    monotonic: Callable[[], float]

    @property
    def elapsed_seconds(self) -> float: ...

    @property
    def remaining_seconds(self) -> float: ...

    def check(self, step: str) -> float: ...

    def command_allowance(self, step: str) -> float: ...

    def confirm_before_deadline(self, step: str) -> None: ...


class WorkspaceInspectorFactory(Protocol):
    def create(self, policy: InspectionPolicy) -> WorkspaceInspector: ...


def workspace_safety_changes(
    snapshot: WorkspaceSnapshot,
    *,
    expected_repository_path: Path | str,
    expected_branch: str | None,
    expected_head_sha: str,
    require_empty_staging: bool = True,
    require_clean_worktree: bool = False,
) -> tuple[WorkspaceChange, ...]:
    """Evaluate immutable facts without performing filesystem or Git work."""

    changes: list[WorkspaceChange] = []
    if not snapshot.inspection_complete:
        changes.append(
            WorkspaceChange(
                "inspection-incomplete",
                "complete workspace inspection",
                _inspection_label(snapshot),
                "Workspace safety could not be established.",
            )
        )
    expected_value = Path(expected_repository_path)
    expected_path = (
        expected_value if expected_value.is_absolute() else expected_value.absolute()
    )
    if snapshot.repository_path != expected_path:
        changes.append(
            WorkspaceChange(
                "repository-path",
                str(expected_path),
                str(snapshot.repository_path),
                "Repository path no longer matches the recorded workspace.",
            )
        )
    if snapshot.branch != expected_branch:
        changes.append(
            WorkspaceChange(
                "branch",
                _optional(expected_branch),
                _optional(snapshot.branch),
                "Repository branch no longer matches the recorded workspace.",
            )
        )
    if snapshot.head_sha != expected_head_sha:
        changes.append(
            WorkspaceChange(
                "HEAD",
                expected_head_sha,
                _optional(snapshot.head_sha),
                "Repository HEAD no longer matches the recorded workspace.",
            )
        )
    if require_empty_staging and snapshot.staged_paths:
        changes.append(
            WorkspaceChange(
                "staging",
                "empty",
                _paths(snapshot.staged_paths),
                "Repository staging area is not empty.",
            )
        )
    if require_clean_worktree and snapshot.has_unstaged_changes:
        changes.append(
            WorkspaceChange(
                "tracked-diff",
                "Git-clean worktree",
                "Git-reported unstaged changes",
                "Tracked worktree is not clean.",
            )
        )
    if require_clean_worktree and snapshot.untracked_paths:
        changes.append(
            WorkspaceChange(
                "untracked-files",
                "empty",
                _paths(snapshot.untracked_paths),
                "Untracked paths are present.",
            )
        )
    return tuple(changes)


def new_environments(
    before: WorkspaceEnvironmentSnapshot,
    after: WorkspaceEnvironmentSnapshot,
) -> tuple[LocalEnvironment, ...]:
    before_roots = {_path_identity(item.root_path) for item in before.environments}
    return tuple(
        item
        for item in after.environments
        if _path_identity(item.root_path) not in before_roots
    )


def format_workspace_hygiene_violation(
    inspection: WorkspaceGuardInspection,
    *,
    operation: str,
    run_dir: Path | str,
    git_safety: str,
) -> str:
    environments = "; ".join(
        _format_environment(item, inspection.after.repository_path)
        for item in inspection.new_environments
    )
    artifact = (
        "writable execution record"
        if inspection.artifact_path is None
        else _relative_path(inspection.artifact_path, Path(run_dir))
    )
    return (
        "Workspace hygiene violation: "
        f"The writable agent operation for {operation} created a new local "
        f"Python/Conda environment inside the target repository: {environments}. "
        "The environment did not exist before that writable operation. "
        f"Git safety: {git_safety}. "
        "TicketAutomation has stopped for human inspection. "
        "No files were deleted automatically. "
        f"Workspace-guard artifact: {artifact}."
    )


def _format_environment(environment: LocalEnvironment, repository_path: Path) -> str:
    root = _relative_path(environment.root_path, repository_path)
    marker = _relative_path(environment.primary_marker_path, repository_path)
    formatted_root = root if root == "." else root.rstrip("/") + "/"
    kind = (
        "Conda environment"
        if environment.kind == "conda"
        else "Python virtual environment"
    )
    return f"{formatted_root} ({kind}; marker: {marker})"


def _path_identity(path: Path) -> str:
    return str(path).replace("\\", "/").casefold()


def _inspection_label(snapshot: WorkspaceSnapshot) -> str:
    if snapshot.inspection_complete:
        return "complete"
    return "; ".join(snapshot.inspection_errors) or "incomplete"


def _optional(value: str | None) -> str:
    return "<none>" if value is None else value


def _paths(values: tuple[str, ...]) -> str:
    return "<empty>" if not values else ", ".join(values)


def _relative_path(path: Path, base: Path) -> str:
    try:
        return path.relative_to(base).as_posix()
    except ValueError:
        return str(path)


__all__ = [
    "ChangedFilesInspection",
    "LocalEnvironment",
    "WorkspaceChange",
    "WorkspaceEnvironmentSnapshot",
    "WorkspaceGuardInspection",
    "WorkspaceInspection",
    "WorkspaceInspectionFailureKind",
    "WorkspaceInspectionSession",
    "WorkspaceInspector",
    "WorkspaceInspectorFactory",
    "WorkspaceSnapshot",
    "format_workspace_hygiene_violation",
    "new_environments",
    "workspace_safety_changes",
]
