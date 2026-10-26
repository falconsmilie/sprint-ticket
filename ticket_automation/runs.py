from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

from .application.agent_execution import AgentTaskKind
from .application.ports.inspection import InspectionPolicy
from .application.ports.preflight import PreflightResult, ProviderPreflight
from .config import AppConfig
from .git import GitCommandError, GitRepository
from .git_safety import WorkspaceSnapshot, workspace_safety_changes
from .inspection import (
    InspectionBudget,
    InspectionFailure,
    run_inspection_worker,
)
from .models import (
    StopCategory,
    StopReason,
    WorkflowState,
    validate_workflow_transition,
)
from .persistence import (
    CodecError,
    atomic_write_json,
    decode_json_object,
    exclusive_write_bytes,
    parse_timestamp,
    read_json_object,
    timestamp_now,
)
from .preflight import run_preflight
from .resolved_config import (
    ResolvedRunPolicy,
    ResolvedRunPolicyError,
)
from .run_ownership import (
    RunOwnership,
    RunOwnershipError,
    validate_run_id,
)
from .verification_evidence import verification_commands_fingerprint

RUN_SCHEMA_VERSION = 5
BASELINE_SCHEMA_VERSION = 2
RUN_RECORD_FORMAT = "ticket_automation.run"
BASELINE_RECORD_FORMAT = "ticket_automation.baseline"
RUNS_DIR_NAME = "runs"
RUN_RECORD_FILE = "run.json"
BASELINE_RECORD_FILE = "baseline.json"
RUN_TICKET_FILE = "ticket.md"
_BASELINE_RECORD_FIELDS = frozenset(
    {
        "schema_version",
        "format",
        "repository_path",
        "branch",
        "head_sha",
        "clean_worktree",
        "has_staged_files",
        "staging_status",
        "ticket_sha256",
        "verification_commands_fingerprint",
        "workspace_fingerprint",
        "snapshot_timestamp",
    }
)
_RUN_RECORD_FIELDS = frozenset(
    {
        "schema_version",
        "format",
        "run_id",
        "ticket_id",
        "original_ticket_path",
        "run_ticket_copy_path",
        "state",
        "starting_branch",
        "baseline_sha",
        "current_correction_round",
        "current_review_round",
        "resolved_policy",
        "terminal_reason",
        "stop_reason",
        "created_timestamp",
        "updated_timestamp",
    }
)


class RunError(RuntimeError):
    """Raised when a run cannot be created or inspected."""


class UnsupportedRunRecordError(RunError):
    """Raised when a run record declares an unsupported schema."""


class RunRecordIdentityError(RunError):
    """Raised when persisted identity does not match physical run ownership."""


class RunInspectionCategory(str, Enum):
    """Stable machine-readable reason that history inspection is incomplete."""

    INVALID_RECORD = "invalid_record"
    UNSUPPORTED_SCHEMA = "unsupported_schema"
    UNSAFE_PATH = "unsafe_path"
    IDENTITY_MISMATCH = "identity_mismatch"
    MISSING_RECORD = "missing_record"
    UNAVAILABLE_ENTRY = "unavailable_entry"
    ROOT_UNAVAILABLE = "root_unavailable"


@dataclass(frozen=True)
class RunInspectionIssue:
    entry: str
    category: RunInspectionCategory
    explanation: str


@dataclass(frozen=True)
class RunInventory:
    records: tuple[RunRecord, ...]
    issues: tuple[RunInspectionIssue, ...]

    @property
    def complete(self) -> bool:
        return not self.issues


class TicketInputError(RunError):
    """Raised when the ticket file is missing, unreadable, or empty."""


class RunPreflightError(RunError):
    def __init__(self, result: PreflightResult):
        super().__init__("Repository preflight failed.")
        self.result = result


@dataclass(frozen=True)
class BaselineRecord:
    repository_path: str
    branch: str
    head_sha: str
    clean_worktree: bool
    has_staged_files: bool
    staging_status: str
    ticket_sha256: str
    verification_commands_fingerprint: str
    workspace_fingerprint: str
    snapshot_timestamp: str
    schema_version: int = BASELINE_SCHEMA_VERSION
    format: str = BASELINE_RECORD_FORMAT

    @classmethod
    def capture(
        cls,
        repository: GitRepository,
        *,
        snapshot_timestamp: str,
        ticket_sha256: str,
        verification_commands_fingerprint: str,
    ) -> BaselineRecord:
        snapshot = WorkspaceSnapshot.capture(repository)
        violations = workspace_safety_changes(
            snapshot,
            expected_repository_path=snapshot.repository_path,
            expected_branch=snapshot.branch,
            expected_head_sha=snapshot.head_sha or "<unknown>",
            require_empty_staging=True,
            require_clean_worktree=True,
        )
        if violations:
            details = "; ".join(violation.message for violation in violations)
            raise RunError(f"Cannot capture repository baseline: {details}")
        if snapshot.branch is None:
            raise RunError("Cannot snapshot a repository in detached HEAD state.")
        assert snapshot.head_sha is not None
        has_staged_files = bool(snapshot.staged_paths)
        return cls(
            repository_path=str(snapshot.repository_path),
            branch=snapshot.branch,
            head_sha=snapshot.head_sha,
            clean_worktree=snapshot.worktree_clean and not has_staged_files,
            has_staged_files=has_staged_files,
            staging_status="dirty" if has_staged_files else "clean",
            ticket_sha256=ticket_sha256,
            verification_commands_fingerprint=verification_commands_fingerprint,
            workspace_fingerprint=snapshot.fingerprint,
            snapshot_timestamp=snapshot_timestamp,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "format": self.format,
            "repository_path": self.repository_path,
            "branch": self.branch,
            "head_sha": self.head_sha,
            "clean_worktree": self.clean_worktree,
            "has_staged_files": self.has_staged_files,
            "staging_status": self.staging_status,
            "ticket_sha256": self.ticket_sha256,
            "verification_commands_fingerprint": (
                self.verification_commands_fingerprint
            ),
            "workspace_fingerprint": self.workspace_fingerprint,
            "snapshot_timestamp": self.snapshot_timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BaselineRecord:
        schema_version = _require_exact_int(
            data,
            "schema_version",
            expected=BASELINE_SCHEMA_VERSION,
        )
        format_value = _require_exact_string(
            data,
            "format",
            expected=BASELINE_RECORD_FORMAT,
        )
        _require_exact_fields(
            data,
            _BASELINE_RECORD_FIELDS,
            record_name="Baseline record",
        )
        return cls(
            schema_version=schema_version,
            format=format_value,
            repository_path=_require_string(data, "repository_path"),
            branch=_require_string(data, "branch"),
            head_sha=_require_string(data, "head_sha"),
            clean_worktree=_require_bool(data, "clean_worktree"),
            has_staged_files=_require_bool(data, "has_staged_files"),
            staging_status=_require_string(data, "staging_status"),
            ticket_sha256=_require_sha256(data, "ticket_sha256"),
            verification_commands_fingerprint=_require_sha256(
                data,
                "verification_commands_fingerprint",
            ),
            workspace_fingerprint=_require_sha256(data, "workspace_fingerprint"),
            snapshot_timestamp=_require_string(data, "snapshot_timestamp"),
        )


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    ticket_id: str
    original_ticket_path: str
    run_ticket_copy_path: str
    state: WorkflowState
    starting_branch: str
    baseline_sha: str
    current_correction_round: int
    current_review_round: int
    resolved_policy: ResolvedRunPolicy
    terminal_reason: str | None
    stop_reason: StopReason | None
    created_timestamp: str
    updated_timestamp: str
    schema_version: int = RUN_SCHEMA_VERSION
    format: str = RUN_RECORD_FORMAT

    @property
    def target_repository_path(self) -> str:
        return self.resolved_policy.target_repository_path

    @property
    def max_correction_rounds(self) -> int:
        return self.resolved_policy.max_correction_rounds

    def __post_init__(self) -> None:
        """Keep terminal stop evidence inseparable from terminal failure state."""

        validate_run_id(self.run_id)
        if (
            not isinstance(self.schema_version, int)
            or isinstance(self.schema_version, bool)
            or self.schema_version != RUN_SCHEMA_VERSION
        ):
            raise ValueError(
                "Unsupported run record schema version: "
                f"{self.schema_version}; expected {RUN_SCHEMA_VERSION}. Start a new run."
            )
        if self.format != RUN_RECORD_FORMAT:
            raise ValueError(
                f"Unsupported run record format: {self.format!r}; "
                f"expected {RUN_RECORD_FORMAT!r}."
            )
        if not isinstance(self.resolved_policy, ResolvedRunPolicy):
            raise TypeError("Run record requires a ResolvedRunPolicy.")
        is_failure_stop = self.state in {
            WorkflowState.HUMAN_REQUIRED,
            WorkflowState.FAILED,
        }
        if is_failure_stop:
            if self.stop_reason is None:
                raise ValueError(
                    "Terminal HUMAN_REQUIRED and FAILED records require stop_reason."
                )
            if self.terminal_reason != self.stop_reason.message:
                raise ValueError(
                    "Terminal reason must exactly match stop_reason.message."
                )
            return
        if self.stop_reason is not None or self.terminal_reason is not None:
            raise ValueError(
                "Only HUMAN_REQUIRED and FAILED records may contain a terminal stop."
            )

    def transition_to(
        self,
        state: WorkflowState,
        *,
        updated_timestamp: str,
        current_correction_round: int | None = None,
        current_review_round: int | None = None,
        terminal_reason: str | None = None,
        stop_reason: StopReason | None = None,
    ) -> RunRecord:
        validate_workflow_transition(self.state, state)
        return replace(
            self,
            state=state,
            current_correction_round=(
                self.current_correction_round
                if current_correction_round is None
                else current_correction_round
            ),
            current_review_round=(
                self.current_review_round
                if current_review_round is None
                else current_review_round
            ),
            terminal_reason=terminal_reason,
            stop_reason=stop_reason,
            updated_timestamp=updated_timestamp,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "format": self.format,
            "run_id": self.run_id,
            "ticket_id": self.ticket_id,
            "original_ticket_path": self.original_ticket_path,
            "run_ticket_copy_path": self.run_ticket_copy_path,
            "state": self.state.value,
            "starting_branch": self.starting_branch,
            "baseline_sha": self.baseline_sha,
            "current_correction_round": self.current_correction_round,
            "current_review_round": self.current_review_round,
            "resolved_policy": self.resolved_policy.to_dict(),
            "terminal_reason": self.terminal_reason,
            "stop_reason": (
                None
                if self.stop_reason is None
                else {
                    "category": self.stop_reason.category.value,
                    "message": self.stop_reason.message,
                    "retryable": self.stop_reason.retryable,
                }
            ),
            "created_timestamp": self.created_timestamp,
            "updated_timestamp": self.updated_timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunRecord:
        schema_version = _require_run_schema_version(data)
        format_value = _require_exact_string(
            data,
            "format",
            expected=RUN_RECORD_FORMAT,
        )
        _require_exact_fields(data, _RUN_RECORD_FIELDS, record_name="Run record")
        try:
            return cls(
                schema_version=schema_version,
                format=format_value,
                run_id=_require_string(data, "run_id"),
                ticket_id=_require_string(data, "ticket_id"),
                original_ticket_path=_require_string(data, "original_ticket_path"),
                run_ticket_copy_path=_require_string(data, "run_ticket_copy_path"),
                state=_require_workflow_state(data, "state"),
                starting_branch=_require_string(data, "starting_branch"),
                baseline_sha=_require_string(data, "baseline_sha"),
                current_correction_round=_require_non_negative_int(
                    data,
                    "current_correction_round",
                ),
                current_review_round=_require_non_negative_int(
                    data,
                    "current_review_round",
                ),
                resolved_policy=ResolvedRunPolicy.from_dict(data["resolved_policy"]),
                terminal_reason=_require_nullable_string(data, "terminal_reason"),
                stop_reason=_require_stop_reason(data),
                created_timestamp=_require_string(data, "created_timestamp"),
                updated_timestamp=_require_string(data, "updated_timestamp"),
            )
        except (TypeError, ValueError, ResolvedRunPolicyError) as error:
            raise RunError(f"Invalid run record: {error}") from error


@dataclass(frozen=True)
class RunCreationResult:
    run_dir: Path
    run_ownership: RunOwnership
    run_record: RunRecord
    baseline_record: BaselineRecord
    preflight_result: PreflightResult


def create_run_snapshot(
    config: AppConfig,
    ticket_path: Path | str,
    *,
    runs_dir: Path | str,
    provider_preflight: ProviderPreflight,
    resolved_policy: ResolvedRunPolicy,
    clock: Callable[[], datetime] | None = None,
) -> RunCreationResult:
    source_ticket = _read_ticket(ticket_path)
    provider_result = provider_preflight(repository_path=config.project.repo)
    preflight_result = run_preflight(config, provider_result=provider_result)
    if not preflight_result.passed:
        raise RunPreflightError(preflight_result)

    repository = GitRepository(config.project.repo, policy=config.inspection)
    timestamp = timestamp_now(clock)
    baseline_record = _capture_baseline(
        repository,
        snapshot_timestamp=timestamp,
        ticket_sha256=hashlib.sha256(source_ticket.contents).hexdigest(),
        verification_commands_fingerprint=verification_commands_fingerprint(
            config.verification.commands
        ),
    )
    _validate_new_run_policy(config, baseline_record, resolved_policy)
    ticket_id = sanitize_ticket_id(source_ticket.path.stem)
    run_ownership = _reserve_run_directory(Path(runs_dir), timestamp, ticket_id)
    run_id = run_ownership.run_id
    run_dir = run_ownership.validate()
    run_ticket_path = run_dir / RUN_TICKET_FILE
    baseline_record_path = run_dir / BASELINE_RECORD_FILE

    try:
        run_record = RunRecord(
            run_id=run_id,
            ticket_id=ticket_id,
            original_ticket_path=str(source_ticket.path.resolve()),
            run_ticket_copy_path=str(run_ticket_path.resolve()),
            state=WorkflowState.PREPARING,
            starting_branch=baseline_record.branch,
            baseline_sha=baseline_record.head_sha,
            current_correction_round=0,
            current_review_round=0,
            resolved_policy=resolved_policy,
            terminal_reason=None,
            stop_reason=None,
            created_timestamp=timestamp,
            updated_timestamp=timestamp,
        )
        save_owned_run_record(run_ownership, run_record)

        _copy_ticket(
            source_ticket.contents,
            run_ticket_path,
            run_ownership=run_ownership,
        )
        run_ownership.validate_descendant(baseline_record_path)
        save_baseline_record(baseline_record, baseline_record_path)

    except Exception:
        _remove_incomplete_run_directory(run_ownership)
        raise

    return RunCreationResult(
        run_dir=run_dir,
        run_ownership=run_ownership,
        run_record=run_record,
        baseline_record=baseline_record,
        preflight_result=preflight_result,
    )


def _validate_new_run_policy(
    config: AppConfig,
    baseline_record: BaselineRecord,
    resolved_policy: ResolvedRunPolicy,
) -> None:
    if not isinstance(resolved_policy, ResolvedRunPolicy):
        raise RunError("Resolved run policy has the wrong type.")
    expected_repository = Path(baseline_record.repository_path)
    if not expected_repository.is_absolute():
        expected_repository = expected_repository.absolute()
    mismatches: list[str] = []
    resolved_repository = Path(resolved_policy.target_repository_path)
    if not resolved_repository.is_absolute():
        resolved_repository = resolved_repository.absolute()
    if resolved_repository != expected_repository:
        mismatches.append("target repository")
    if resolved_policy.protected_branches != config.project.protected_branches:
        mismatches.append("protected branches")
    if resolved_policy.verification_commands != config.verification.commands:
        mismatches.append("verification commands")
    if resolved_policy.verification_output != config.verification.output:
        mismatches.append("verification output policy")
    if resolved_policy.inspection != config.inspection:
        mismatches.append("inspection policy")
    if resolved_policy.max_correction_rounds != config.runner.max_correction_rounds:
        mismatches.append("correction limit")
    if resolved_policy.assignments != config.agents.assignments:
        mismatches.append("provider assignments")
    resolved_timeouts = {
        task_kind: int(
            resolved_policy.task_policy(task_kind).execution_policy.timeout_seconds
        )
        for task_kind in AgentTaskKind
    }
    if resolved_timeouts != config.agents.timeouts:
        mismatches.append("agent task deadlines")
    if mismatches:
        raise RunError(
            "Resolved run policy does not match the run configuration: "
            + ", ".join(mismatches)
            + "."
        )


def sanitize_ticket_id(value: str) -> str:
    normalized = value.strip()
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "-", normalized)
    normalized = normalized.strip(".-_")
    return normalized or "ticket"


def load_run_record(path: Path | str) -> RunRecord:
    data = _load_json_object(Path(path))
    return RunRecord.from_dict(data)


def load_owned_run_record(
    runs_dir: Path | str,
    run_id: str,
) -> tuple[Path, RunRecord]:
    """Load one run only when its physical directory and identity are owned."""

    try:
        ownership = RunOwnership.acquire(runs_dir, run_id)
    except (RunOwnershipError, ValueError) as error:
        raise RunError(str(error)) from error
    run_dir = ownership.run_dir
    record = load_run_record_for_owner(ownership)
    return run_dir, record


def load_run_record_for_owner(
    ownership: RunOwnership,
    *,
    expected_record_state: os.stat_result | None = None,
) -> RunRecord:
    """Load a run record after revalidating its stable physical owner."""

    if not isinstance(ownership, RunOwnership):
        raise TypeError("ownership must be a RunOwnership.")
    run_dir = ownership.validate()
    record_path = run_dir / RUN_RECORD_FILE
    try:
        data = decode_json_object(
            ownership.read_regular_descendant(
                record_path,
                expected_state=expected_record_state,
            ),
            source=str(record_path),
        )
    except CodecError as error:
        raise RunError(str(error)) from error
    record = RunRecord.from_dict(data)
    if record.run_id != ownership.run_id:
        raise RunRecordIdentityError(
            "Run record identity does not match its owning directory: "
            f"expected {ownership.run_id!r}, found {record.run_id!r}."
        )
    expected_ticket = run_dir / RUN_TICKET_FILE
    ticket_copy = Path(record.run_ticket_copy_path)
    if not ticket_copy.is_absolute() or ticket_copy != expected_ticket:
        raise RunRecordIdentityError(
            "Run record ticket path does not match its owning run directory."
        )
    ownership.validate()
    return record


def save_run_record(record: RunRecord, path: Path | str) -> None:
    atomic_write_json(Path(path), record.to_dict())


def save_owned_run_record(ownership: RunOwnership, record: RunRecord) -> None:
    """Persist a record only while its configured run owner remains authoritative."""

    if not isinstance(ownership, RunOwnership):
        raise TypeError("ownership must be a RunOwnership.")
    if record.run_id != ownership.run_id:
        raise RunError("Run record identity does not match its persistence owner.")
    run_dir = ownership.validate()
    atomic_write_json(run_dir / RUN_RECORD_FILE, record.to_dict())


def load_baseline_record(path: Path | str) -> BaselineRecord:
    data = _load_json_object(Path(path))
    return BaselineRecord.from_dict(data)


def load_baseline_record_for_owner(ownership: RunOwnership) -> BaselineRecord:
    """Load the baseline only while its physical run owner remains bound."""

    if not isinstance(ownership, RunOwnership):
        raise TypeError("ownership must be a RunOwnership.")
    return ownership.read_descendant(
        ownership.run_dir / BASELINE_RECORD_FILE,
        load_baseline_record,
    )


def save_baseline_record(record: BaselineRecord, path: Path | str) -> None:
    atomic_write_json(Path(path), record.to_dict())


@dataclass(frozen=True)
class _RunEntrySnapshot:
    name: str
    details: os.stat_result | None
    error: str | None = None


_ISSUE_EXPLANATION_LIMIT = 512


def list_run_records(
    runs_dir: Path | str,
    *,
    inspection_policy: InspectionPolicy | None = None,
) -> RunInventory:
    """Return trusted run records and isolated history-inspection issues."""

    selected_policy = (
        InspectionPolicy() if inspection_policy is None else inspection_policy
    )
    budget = InspectionBudget("run history inventory", selected_policy)
    try:
        return run_inspection_worker(
            _list_run_records_local,
            (Path(runs_dir),),
            budget=budget,
            step="inspect configured runs directory",
        )
    except (InspectionFailure, OSError) as error:
        return RunInventory(
            records=(),
            issues=(
                _run_issue(
                    ".",
                    RunInspectionCategory.ROOT_UNAVAILABLE,
                    f"The runs directory could not be inspected completely: {error}",
                ),
            ),
        )


def _list_run_records_local(requested_root: Path) -> RunInventory:
    root, root_identity, binding_issue = _bind_runs_root(requested_root)
    if binding_issue is not None:
        return RunInventory(records=(), issues=(binding_issue,))
    if root is None or root_identity is None:
        return RunInventory(records=(), issues=())

    snapshots: list[_RunEntrySnapshot] = []
    issues: list[RunInspectionIssue] = []
    try:
        scanner = os.scandir(root)
    except OSError as error:
        return RunInventory(
            records=(),
            issues=(
                _run_issue(
                    ".",
                    RunInspectionCategory.ROOT_UNAVAILABLE,
                    f"The runs directory could not be enumerated: {error}",
                ),
            ),
        )
    try:
        while True:
            try:
                entry = next(scanner)
            except StopIteration:
                break
            except OSError as error:
                issues.append(
                    _run_issue(
                        ".",
                        RunInspectionCategory.ROOT_UNAVAILABLE,
                        f"Runs-directory enumeration stopped early: {error}",
                    )
                )
                break
            try:
                details = (root / entry.name).lstat()
            except (OSError, RuntimeError) as error:
                snapshots.append(_RunEntrySnapshot(entry.name, None, str(error)))
            else:
                snapshots.append(_RunEntrySnapshot(entry.name, details))
    finally:
        try:
            scanner.close()
        except OSError as error:
            issues.append(
                _run_issue(
                    ".",
                    RunInspectionCategory.ROOT_UNAVAILABLE,
                    f"Runs-directory enumeration cleanup failed: {error}",
                )
            )

    if not _runs_root_matches(requested_root, root, root_identity):
        return RunInventory(
            records=(),
            issues=(
                _run_issue(
                    ".",
                    RunInspectionCategory.ROOT_UNAVAILABLE,
                    "The runs directory changed physical identity during enumeration.",
                ),
            ),
        )

    records: list[RunRecord] = []
    for snapshot in snapshots:
        if not _runs_root_matches(requested_root, root, root_identity):
            issues.append(
                _run_issue(
                    ".",
                    RunInspectionCategory.ROOT_UNAVAILABLE,
                    "The runs directory changed physical identity during inspection.",
                )
            )
            break
        record, issue = _inspect_run_candidate(root, snapshot)
        if not _runs_root_matches(requested_root, root, root_identity):
            issues.append(
                _run_issue(
                    ".",
                    RunInspectionCategory.ROOT_UNAVAILABLE,
                    "The runs directory changed physical identity during inspection.",
                )
            )
            break
        if record is not None:
            records.append(record)
        if issue is not None:
            issues.append(issue)

    if _runs_root_matches(requested_root, root, root_identity) is False and not any(
        issue.entry == "." for issue in issues
    ):
        issues.append(
            _run_issue(
                ".",
                RunInspectionCategory.ROOT_UNAVAILABLE,
                "The runs directory changed physical identity during inspection.",
            )
        )

    return RunInventory(
        records=tuple(
            sorted(
                records,
                key=lambda record: (record.updated_timestamp, record.run_id),
                reverse=True,
            )
        ),
        issues=tuple(
            sorted(
                issues,
                key=lambda issue: (
                    issue.entry,
                    issue.category.value,
                    issue.explanation,
                ),
            )
        ),
    )


def _bind_runs_root(
    requested_root: Path,
) -> tuple[Path | None, tuple[int, int] | None, RunInspectionIssue | None]:
    try:
        root = requested_root.resolve(strict=True)
    except FileNotFoundError:
        try:
            requested_root.lstat()
        except FileNotFoundError:
            return None, None, None
        except OSError as error:
            return (
                None,
                None,
                _run_issue(
                    ".",
                    RunInspectionCategory.ROOT_UNAVAILABLE,
                    f"The runs directory could not be classified: {error}",
                ),
            )
        return (
            None,
            None,
            _run_issue(
                ".",
                RunInspectionCategory.ROOT_UNAVAILABLE,
                "The configured runs-directory entry does not resolve to an available directory.",
            ),
        )
    except (OSError, RuntimeError) as error:
        return (
            None,
            None,
            _run_issue(
                ".",
                RunInspectionCategory.ROOT_UNAVAILABLE,
                f"The runs directory could not be resolved safely: {error}",
            ),
        )
    try:
        details = root.stat()
    except OSError as error:
        return (
            None,
            None,
            _run_issue(
                ".",
                RunInspectionCategory.ROOT_UNAVAILABLE,
                f"The runs directory could not be inspected: {error}",
            ),
        )
    if not stat.S_ISDIR(details.st_mode) or _is_reparse_point(details):
        return (
            None,
            None,
            _run_issue(
                ".",
                RunInspectionCategory.ROOT_UNAVAILABLE,
                "The configured runs root is not an inspectable directory.",
            ),
        )
    return root, (details.st_dev, details.st_ino), None


def _runs_root_matches(
    requested_root: Path,
    root: Path,
    identity: tuple[int, int],
) -> bool:
    try:
        current_root = requested_root.resolve(strict=True)
        details = root.stat()
    except (FileNotFoundError, OSError, RuntimeError):
        return False
    return (
        current_root == root
        and stat.S_ISDIR(details.st_mode)
        and not _is_reparse_point(details)
        and (details.st_dev, details.st_ino) == identity
    )


def _inspect_run_candidate(
    root: Path,
    snapshot: _RunEntrySnapshot,
) -> tuple[RunRecord | None, RunInspectionIssue | None]:
    name = snapshot.name
    if snapshot.error is not None:
        return None, _run_issue(
            name,
            RunInspectionCategory.UNAVAILABLE_ENTRY,
            f"The directory entry could not be classified: {snapshot.error}",
        )
    assert snapshot.details is not None
    initial = snapshot.details
    if _is_reparse_point(initial) or stat.S_ISLNK(initial.st_mode):
        return None, _run_issue(
            name,
            RunInspectionCategory.UNSAFE_PATH,
            "The entry is linked or a reparse point; its target was not inspected.",
        )
    if not stat.S_ISDIR(initial.st_mode):
        return None, None
    try:
        validate_run_id(name)
    except ValueError as error:
        return None, _run_issue(
            name,
            RunInspectionCategory.UNSAFE_PATH,
            f"The candidate name is not a safe run identifier: {error}",
        )

    candidate = root / name
    try:
        current = candidate.lstat()
    except (OSError, RuntimeError) as error:
        return None, _run_issue(
            name,
            RunInspectionCategory.UNAVAILABLE_ENTRY,
            f"The candidate disappeared or became unavailable: {error}",
        )
    if not _same_entry_state(initial, current):
        return None, _run_issue(
            name,
            RunInspectionCategory.UNAVAILABLE_ENTRY,
            "The candidate changed physical identity before it could be inspected.",
        )

    try:
        ownership = RunOwnership.acquire(root, name)
    except (RunOwnershipError, ValueError) as error:
        category = _ownership_failure_category(candidate, initial)
        return None, _run_issue(
            name,
            category,
            f"The candidate ownership check failed: {error}",
        )

    record_path = ownership.run_dir / RUN_RECORD_FILE
    try:
        record_details = record_path.lstat()
    except FileNotFoundError:
        return None, _run_issue(
            name,
            RunInspectionCategory.MISSING_RECORD,
            "The candidate directory has no run.json record.",
        )
    except (OSError, RuntimeError) as error:
        return None, _run_issue(
            name,
            RunInspectionCategory.UNAVAILABLE_ENTRY,
            f"The run.json entry could not be inspected: {error}",
        )
    if (
        _is_reparse_point(record_details)
        or not stat.S_ISREG(record_details.st_mode)
        or record_details.st_nlink != 1
    ):
        return None, _run_issue(
            name,
            RunInspectionCategory.UNSAFE_PATH,
            "run.json is linked, a reparse point, or not a singly linked regular file; "
            "it was not read.",
        )

    try:
        record = load_run_record_for_owner(
            ownership,
            expected_record_state=record_details,
        )
    except UnsupportedRunRecordError as error:
        return None, _run_issue(
            name,
            RunInspectionCategory.UNSUPPORTED_SCHEMA,
            f"The run record uses an unsupported schema and was preserved: {error}",
        )
    except RunRecordIdentityError as error:
        return None, _run_issue(
            name,
            RunInspectionCategory.IDENTITY_MISMATCH,
            f"The persisted run identity does not match its owner: {error}",
        )
    except RunOwnershipError as error:
        return None, _run_issue(
            name,
            _ownership_failure_category(candidate, initial),
            f"The owned run record could not be read safely: {error}",
        )
    except (FileNotFoundError, OSError) as error:
        return None, _run_issue(
            name,
            RunInspectionCategory.UNAVAILABLE_ENTRY,
            f"The run record disappeared or could not be read: {error}",
        )
    except RunError as error:
        return None, _run_issue(
            name,
            RunInspectionCategory.INVALID_RECORD,
            f"The run record is malformed or invalid: {error}",
        )
    return record, None


def _ownership_failure_category(
    candidate: Path,
    initial: os.stat_result,
) -> RunInspectionCategory:
    try:
        current = candidate.lstat()
    except (OSError, RuntimeError):
        return RunInspectionCategory.UNAVAILABLE_ENTRY
    if _is_reparse_point(current) or stat.S_ISLNK(current.st_mode):
        return RunInspectionCategory.UNSAFE_PATH
    if not _same_entry_state(initial, current):
        return RunInspectionCategory.UNAVAILABLE_ENTRY
    return RunInspectionCategory.UNSAFE_PATH


def _is_reparse_point(details: os.stat_result) -> bool:
    attributes = getattr(details, "st_file_attributes", 0) or 0
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(attributes & reparse_flag)


def _same_entry_state(left: os.stat_result, right: os.stat_result) -> bool:
    return (
        left.st_dev,
        left.st_ino,
        left.st_mode,
        left.st_nlink,
        left.st_size,
        left.st_mtime_ns,
        left.st_ctime_ns,
    ) == (
        right.st_dev,
        right.st_ino,
        right.st_mode,
        right.st_nlink,
        right.st_size,
        right.st_mtime_ns,
        right.st_ctime_ns,
    )


def _run_issue(
    entry: str,
    category: RunInspectionCategory,
    explanation: str,
) -> RunInspectionIssue:
    bounded = explanation.strip()
    if len(bounded) > _ISSUE_EXPLANATION_LIMIT:
        bounded = bounded[: _ISSUE_EXPLANATION_LIMIT - 3] + "..."
    return RunInspectionIssue(entry=entry, category=category, explanation=bounded)


def format_status(
    inventory: RunInventory,
    *,
    runs_dir: Path | str,
    active_ownerships: tuple[object, ...] = (),
    active_ownership_issues: tuple[object, ...] = (),
) -> str:
    records = inventory.records
    if not records and inventory.complete:
        rows = [f"No runs found in {_display_text(Path(runs_dir))}."]
    elif not records:
        rows = [
            (
                "No valid run records could be inspected in "
                f"{_display_text(Path(runs_dir))}."
            )
        ]
    else:
        header = (
            f"{'Run ID':<36} {'Ticket ID':<16} {'State':<16} {'Branch':<24} "
            f"{'Corr':<9} {'Review':<8} {'Updated':<20} Reason"
        )
        rows = [header]
        for record in records:
            run_id = _display_text(record.run_id)
            ticket_id = _display_text(record.ticket_id)
            state = _display_text(record.state.value)
            branch = _display_text(record.starting_branch)
            updated = _display_text(record.updated_timestamp)
            reason = _display_text(record.terminal_reason or "")
            correction_round = (
                f"{record.current_correction_round}/{record.max_correction_rounds}"
            )
            rows.append(
                f"{run_id:<36} {ticket_id:<16} "
                f"{state:<16} {branch:<24} "
                f"{correction_round:<9} "
                f"{record.current_review_round:<8} {updated:<20} "
                f"{reason}"
            )
    if inventory.issues:
        rows.extend(
            [
                "",
                "Run history inspection is incomplete; valid rows above remain trusted.",
                "Inspection issues",
            ]
        )
        for issue in inventory.issues:
            rows.append(
                f"  [{issue.category.value}] {_display_text(issue.entry)}: "
                f"{_display_text(issue.explanation)}"
            )
    if active_ownerships:
        rows.extend(["", "Active repository ownership (confirmed by OS lock)"])
        for ownership in active_ownerships:
            run_id = _display_text(_ownership_value(ownership, "run_id") or "<unknown>")
            state = _display_text(
                _ownership_value(ownership, "current_state") or "<unknown>"
            )
            target = _display_text(
                _ownership_value(ownership, "target_repository_path") or "<unknown>"
            )
            owner_pid = _display_text(
                _ownership_value(ownership, "owner_pid") or "<unknown>"
            )
            owner_host = _display_text(
                _ownership_value(ownership, "owner_hostname") or "<unknown>"
            )
            acquired = _display_text(
                _ownership_value(ownership, "acquired_timestamp") or "<unknown>"
            )
            rows.append(
                f"  {run_id}: {state} owns {target} "
                f"({owner_host} pid {owner_pid}, acquired {acquired})"
            )
    if active_ownership_issues:
        rows.extend(
            [
                "",
                "Active repository ownership is unknown or incomplete.",
                "Active ownership inspection issues",
            ]
        )
        for issue in active_ownership_issues:
            entry = _ownership_value(issue, "entry") or "."
            explanation = _ownership_value(issue, "explanation") or str(issue)
            rows.append(
                f"  {_display_text(entry)}: "
                f"{_display_text(str(explanation)[:_ISSUE_EXPLANATION_LIMIT])}"
            )
    return "\n".join(rows)


def _ownership_value(ownership: object, key: str) -> object:
    if isinstance(ownership, Mapping):
        return ownership.get(key)
    return getattr(ownership, key, None)


def _display_text(value: object) -> str:
    text = str(value)
    escaped: list[str] = []
    for character in text:
        codepoint = ord(character)
        if character == "\n":
            escaped.append("\\n")
        elif character == "\r":
            escaped.append("\\r")
        elif character == "\t":
            escaped.append("\\t")
        elif codepoint < 32 or 127 <= codepoint < 160:
            escaped.append(
                f"\\x{codepoint:02x}" if codepoint <= 0xFF else f"\\u{codepoint:04x}"
            )
        else:
            escaped.append(character)
    return "".join(escaped)


def _run_id_prefix(timestamp: str) -> str:
    parsed = parse_timestamp(timestamp, field="run timestamp")
    return parsed.strftime("%Y%m%d-%H%M%S")


def _reserve_run_directory(
    runs_dir: Path, timestamp: str, ticket_id: str
) -> RunOwnership:
    runs_dir.mkdir(parents=True, exist_ok=True)
    base_run_id = f"{_run_id_prefix(timestamp)}_{ticket_id}"
    for index in range(1, 1000):
        run_id = base_run_id if index == 1 else f"{base_run_id}_{index}"
        try:
            return RunOwnership.reserve(runs_dir, run_id)
        except FileExistsError:
            continue
    raise RunError(f"Could not reserve a unique run directory for {base_run_id}.")


def resolve_run_directory(runs_dir: Path | str, run_id: str) -> Path:
    """Resolve one direct, non-linked child of the configured runs root."""

    try:
        return RunOwnership.acquire(runs_dir, run_id).run_dir
    except (RunOwnershipError, ValueError) as error:
        raise RunError(str(error)) from error


def _capture_baseline(
    repository: GitRepository,
    *,
    snapshot_timestamp: str,
    ticket_sha256: str,
    verification_commands_fingerprint: str,
) -> BaselineRecord:
    try:
        return BaselineRecord.capture(
            repository,
            snapshot_timestamp=snapshot_timestamp,
            ticket_sha256=ticket_sha256,
            verification_commands_fingerprint=verification_commands_fingerprint,
        )
    except GitCommandError as error:
        raise RunError(f"Could not capture repository baseline: {error}") from error


@dataclass(frozen=True)
class _TicketSource:
    path: Path
    contents: bytes


def _read_ticket(ticket_path: Path | str) -> _TicketSource:
    path = Path(ticket_path)
    if not path.is_file():
        raise TicketInputError(f"Ticket file does not exist or is not a file: {path}")
    try:
        contents = path.read_bytes()
    except OSError as error:
        raise TicketInputError(
            f"Ticket file is not readable: {path}: {error}"
        ) from error
    if not contents:
        raise TicketInputError(f"Ticket file is empty: {path}")
    return _TicketSource(path=path, contents=contents)


def _copy_ticket(
    contents: bytes,
    destination: Path,
    *,
    run_ownership: RunOwnership,
) -> None:
    run_ownership.validate_descendant(destination)
    exclusive_write_bytes(destination, contents)


def _remove_incomplete_run_directory(ownership: RunOwnership) -> None:
    try:
        run_dir = ownership.validate()
    except RunOwnershipError:
        return
    try:
        for name in (RUN_RECORD_FILE, RUN_TICKET_FILE, BASELINE_RECORD_FILE):
            (run_dir / name).unlink(missing_ok=True)
        run_dir.rmdir()
    except OSError:
        # A directory whose contents or identity are no longer exactly the
        # incomplete snapshot is left for human inspection.
        pass


def _load_json_object(path: Path) -> dict[str, Any]:
    try:
        return read_json_object(path)
    except CodecError as error:
        raise RunError(str(error)) from error


def _require_string(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise RunError(f"Run record field must be a non-empty string: {key}")
    return value


def _require_int(data: dict[str, Any], key: str) -> int:
    value = data.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise RunError(f"Run record field must be an integer: {key}")
    return value


def _require_non_negative_int(data: dict[str, Any], key: str) -> int:
    value = _require_int(data, key)
    if value < 0:
        raise RunError(f"Run record field must be a non-negative integer: {key}")
    return value


def _require_nullable_string(data: dict[str, Any], key: str) -> str | None:
    value = data[key]
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise RunError(f"Run record field must be a non-empty string or null: {key}")
    return value


def _require_stop_reason(data: dict[str, Any]) -> StopReason | None:
    value = data["stop_reason"]
    if value is None:
        return None
    if not isinstance(value, dict):
        raise RunError("Run record field must be an object or null: stop_reason")
    _require_exact_fields(
        value,
        frozenset({"category", "message", "retryable"}),
        record_name="Run record stop_reason",
    )
    category_value = _require_nested_string(value, "stop_reason", "category")
    try:
        category = StopCategory(category_value)
    except ValueError as error:
        raise RunError(
            "Run record field has unsupported stop category: stop_reason.category"
        ) from error
    message = _require_nested_string(value, "stop_reason", "message")
    retryable = value.get("retryable")
    if not isinstance(retryable, bool):
        raise RunError("Run record field must be a boolean: stop_reason.retryable")
    return StopReason(category=category, message=message, retryable=retryable)


def _require_nested_string(data: dict[str, Any], parent: str, key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise RunError(f"Run record field must be a non-empty string: {parent}.{key}")
    return value.strip()


def _require_workflow_state(data: dict[str, Any], key: str) -> WorkflowState:
    return _workflow_state(_require_string(data, key), key=key)


def _workflow_state(value: str, *, key: str) -> WorkflowState:
    try:
        return WorkflowState(value)
    except ValueError as error:
        raise RunError(
            f"Run record field has unsupported workflow state: {key}"
        ) from error


def _require_run_schema_version(data: dict[str, Any]) -> int:
    value = _require_int(data, "schema_version")
    if value != RUN_SCHEMA_VERSION:
        raise UnsupportedRunRecordError(
            "Unsupported run record schema version: "
            f"{value}; expected {RUN_SCHEMA_VERSION}. Start a new run."
        )
    return value


def _require_exact_int(data: dict[str, Any], key: str, *, expected: int) -> int:
    value = _require_int(data, key)
    if value != expected:
        raise RunError(f"Unsupported {key}: {value}; expected {expected}.")
    return value


def _require_exact_string(data: dict[str, Any], key: str, *, expected: str) -> str:
    value = _require_string(data, key)
    if value != expected:
        raise RunError(f"Unsupported {key}: {value}; expected {expected}.")
    return value


def _require_bool(data: dict[str, Any], key: str) -> bool:
    value = data.get(key)
    if not isinstance(value, bool):
        raise RunError(f"Run record field must be a boolean: {key}")
    return value


def _require_sha256(data: dict[str, Any], key: str) -> str:
    value = _require_string(data, key)
    if re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise RunError(f"Run record field must be a lowercase SHA-256 digest: {key}")
    return value


def _require_exact_fields(
    data: dict[str, Any],
    expected: frozenset[str],
    *,
    record_name: str,
) -> None:
    actual = set(data)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if not missing and not unexpected:
        return
    details: list[str] = []
    if missing:
        details.append("missing " + ", ".join(missing))
    if unexpected:
        details.append("unexpected " + ", ".join(unexpected))
    raise RunError(f"{record_name} fields are invalid: {'; '.join(details)}.")


__all__ = [
    "BASELINE_RECORD_FILE",
    "BASELINE_RECORD_FORMAT",
    "BASELINE_SCHEMA_VERSION",
    "RUNS_DIR_NAME",
    "RUN_RECORD_FILE",
    "RUN_RECORD_FORMAT",
    "RUN_SCHEMA_VERSION",
    "RUN_TICKET_FILE",
    "BaselineRecord",
    "RunCreationResult",
    "RunError",
    "RunInspectionCategory",
    "RunInspectionIssue",
    "RunInventory",
    "RunOwnership",
    "RunOwnershipError",
    "RunPreflightError",
    "RunRecord",
    "RunRecordIdentityError",
    "TicketInputError",
    "UnsupportedRunRecordError",
    "create_run_snapshot",
    "format_status",
    "list_run_records",
    "load_baseline_record",
    "load_baseline_record_for_owner",
    "load_owned_run_record",
    "load_run_record",
    "load_run_record_for_owner",
    "resolve_run_directory",
    "sanitize_ticket_id",
    "save_baseline_record",
    "save_owned_run_record",
    "save_run_record",
]
