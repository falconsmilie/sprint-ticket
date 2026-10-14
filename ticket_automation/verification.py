"""Typed deterministic verification with one result per attempt."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from .application.agent_execution import AttemptArtifactLayout
from .attempts import (
    AttemptMetadata,
    StageAttempt,
    attempt_result_path,
    complete_stage_attempt,
    require_stage_attempt,
    start_attempt,
)
from .config import AppConfig, VerificationCommand
from .git import GitRepository
from .git_safety import WorkspaceChange, WorkspaceSnapshot, workspace_safety_changes
from .models import (
    PHASE_DEFINITIONS,
    AttemptPhase,
    StageOutcome,
    VerificationStatus,
    WorkflowState,
)
from .persistence import atomic_write_json, format_timestamp
from .process_output import decode_human_output
from .process_supervision import (
    OwnedProcessResult,
    run_owned_process,
)
from .resolved_config import config_from_resolved_run_policy
from .run_ownership import RunOwnership
from .runs import (
    BASELINE_RECORD_FILE,
    RUN_RECORD_FILE,
    RUN_TICKET_FILE,
    BaselineRecord,
    RunError,
    RunRecord,
    load_baseline_record,
    load_baseline_record_for_owner,
    load_run_record,
    load_run_record_for_owner,
)
from .verification_evidence import (
    VERIFICATION_ROUND_FORMAT,
    VERIFICATION_SCHEMA_VERSION,
)


class VerificationError(RunError):
    pass


class VerificationErrorKind(StrEnum):
    EXECUTABLE_UNAVAILABLE = "EXECUTABLE_UNAVAILABLE"
    PROCESS_START_FAILED = "PROCESS_START_FAILED"
    PROCESS_SUPERVISION_FAILED = "PROCESS_SUPERVISION_FAILED"
    CLEANUP_UNCERTAIN = "CLEANUP_UNCERTAIN"
    NOT_RUN_AFTER_INFRASTRUCTURE_ERROR = "NOT_RUN_AFTER_INFRASTRUCTURE_ERROR"
    TIMEOUT = "TIMEOUT"


@dataclass(frozen=True)
class VerificationFailure:
    """A deterministic gate failure owned by the verification domain."""

    gate_name: str
    command: tuple[str, ...]
    failure_summary: str
    stdout_excerpt: str
    stderr_excerpt: str
    exit_code: int | None
    result_path: Path

    def __post_init__(self) -> None:
        if not isinstance(self.gate_name, str) or not self.gate_name.strip():
            raise VerificationError("verification failure gate_name must be non-empty.")
        if (
            not isinstance(self.command, tuple)
            or not self.command
            or any(not isinstance(item, str) or not item for item in self.command)
        ):
            raise VerificationError(
                "verification failure command must be a non-empty string tuple."
            )
        if (
            not isinstance(self.failure_summary, str)
            or not self.failure_summary.strip()
        ):
            raise VerificationError(
                "verification failure failure_summary must be non-empty."
            )
        if not isinstance(self.stdout_excerpt, str) or not isinstance(
            self.stderr_excerpt, str
        ):
            raise VerificationError("verification failure excerpts must be strings.")
        if self.exit_code is not None and (
            not isinstance(self.exit_code, int) or isinstance(self.exit_code, bool)
        ):
            raise VerificationError(
                "verification failure exit_code must be an integer or null."
            )
        if not isinstance(self.result_path, Path):
            raise VerificationError("verification failure result_path must be a Path.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "VerificationFailure",
            "gate_name": self.gate_name,
            "command": list(self.command),
            "failure_summary": self.failure_summary,
            "stdout_excerpt": self.stdout_excerpt,
            "stderr_excerpt": self.stderr_excerpt,
            "exit_code": self.exit_code,
            "result_path": str(self.result_path),
        }

    @classmethod
    def from_dict(cls, value: object) -> VerificationFailure:
        """Reconstruct trusted verification evidence at its owning boundary."""

        if not isinstance(value, dict):
            raise VerificationError("verification failure evidence must be an object.")
        if any(not isinstance(key, str) for key in value):
            raise VerificationError(
                "verification failure evidence field names must be strings."
            )
        fields = {
            "kind",
            "gate_name",
            "command",
            "failure_summary",
            "stdout_excerpt",
            "stderr_excerpt",
            "exit_code",
            "result_path",
        }
        missing = sorted(fields - set(value))
        if missing:
            raise VerificationError(
                "verification failure evidence is missing fields: "
                + ", ".join(missing)
                + "."
            )
        extra = sorted(set(value) - fields)
        if extra:
            raise VerificationError(
                "verification failure evidence contains unsupported fields: "
                + ", ".join(extra)
                + "."
            )
        if value["kind"] != "VerificationFailure":
            raise VerificationError(
                "verification failure evidence has an unsupported kind."
            )
        command = value["command"]
        if not isinstance(command, list):
            raise VerificationError(
                "verification failure evidence command must be an array."
            )
        result_path = value["result_path"]
        if not isinstance(result_path, str) or not result_path.strip():
            raise VerificationError(
                "verification failure evidence result_path must be non-empty."
            )
        return cls(
            gate_name=value["gate_name"],
            command=tuple(command),
            failure_summary=value["failure_summary"],
            stdout_excerpt=value["stdout_excerpt"],
            stderr_excerpt=value["stderr_excerpt"],
            exit_code=value["exit_code"],
            result_path=Path(result_path),
        )


@dataclass(frozen=True)
class VerificationProcessCommand:
    argv: tuple[str, ...]
    cwd: Path


@dataclass(frozen=True)
class VerificationProcessResult:
    returncode: int
    stdout: str
    stderr: str


@dataclass(frozen=True)
class VerificationProcessTimeout:
    stdout: str
    stderr: str
    timeout_seconds: float


class VerificationProcessTimedOut(TimeoutError):
    def __init__(self, result: VerificationProcessTimeout):
        super().__init__(
            f"Verification command timed out after {result.timeout_seconds:g} seconds."
        )
        self.result = result


@dataclass(frozen=True)
class VerificationProcessInfrastructureFailure:
    stdout: str
    stderr: str
    message: str
    cleanup_confirmed: bool


class VerificationProcessInfrastructureFailed(RuntimeError):
    def __init__(self, result: VerificationProcessInfrastructureFailure):
        super().__init__(result.message)
        self.result = result


class VerificationProcessRunner(Protocol):
    def run(
        self,
        command: VerificationProcessCommand,
        *,
        timeout_seconds: float | None,
    ) -> VerificationProcessResult: ...


class SubprocessVerificationRunner:
    def __init__(
        self,
        *,
        supervisor: Callable[..., OwnedProcessResult] = run_owned_process,
    ) -> None:
        self._supervisor = supervisor

    def run(
        self,
        command: VerificationProcessCommand,
        *,
        timeout_seconds: float | None,
    ) -> VerificationProcessResult:
        process = self._supervisor(
            command.argv,
            cwd=command.cwd,
            timeout_seconds=timeout_seconds,
        )
        stdout = decode_human_output(process.stdout)
        stderr = decode_human_output(process.stderr)
        cleanup_confirmed = bool(
            process.cleanup.tree_termination_confirmed
            and process.cleanup.output_drained
        )
        if process.infrastructure_error is not None or not cleanup_confirmed:
            detail = process.infrastructure_error or (
                "verification process cleanup could not be confirmed"
            )
            raise VerificationProcessInfrastructureFailed(
                VerificationProcessInfrastructureFailure(
                    stdout=stdout,
                    stderr=stderr,
                    message=detail,
                    cleanup_confirmed=cleanup_confirmed,
                )
            )
        if process.timed_out:
            raise VerificationProcessTimedOut(
                VerificationProcessTimeout(
                    stdout=stdout,
                    stderr=stderr,
                    timeout_seconds=float(timeout_seconds or 0),
                )
            )
        assert process.returncode is not None
        return VerificationProcessResult(
            returncode=process.returncode,
            stdout=stdout,
            stderr=stderr,
        )


@dataclass(frozen=True)
class VerificationSafetyViolation:
    name: str
    expected: str
    actual: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {
            "name": self.name,
            "expected": self.expected,
            "actual": self.actual,
            "message": self.message,
        }


@dataclass(frozen=True)
class VerificationCommandResult:
    name: str
    argv: tuple[str, ...]
    cwd: Path
    started_at: str
    ended_at: str
    duration_seconds: float
    status: VerificationStatus
    exit_code: int | None
    stdout: str
    stderr: str
    error_kind: VerificationErrorKind | None = None
    error_message: str | None = None

    @property
    def passed(self) -> bool:
        return self.status == VerificationStatus.PASS

    @property
    def failed(self) -> bool:
        return self.status == VerificationStatus.FAIL

    @property
    def errored(self) -> bool:
        return self.status == VerificationStatus.ERROR

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "argv": list(self.argv),
            "cwd": str(self.cwd),
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "duration_seconds": self.duration_seconds,
            "status": self.status.value,
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "error_kind": None if self.error_kind is None else self.error_kind.value,
            "error_message": self.error_message,
        }


@dataclass(frozen=True)
class VerificationRound:
    round_index: int
    started_at: str
    ended_at: str
    duration_seconds: float
    status: VerificationStatus
    commands: tuple[VerificationCommandResult, ...]
    safety_violations: tuple[VerificationSafetyViolation, ...]
    failures: tuple[VerificationFailure, ...]
    result_path: Path
    schema_version: int = VERIFICATION_SCHEMA_VERSION
    format: str = VERIFICATION_ROUND_FORMAT

    @property
    def passed(self) -> bool:
        return self.status == VerificationStatus.PASS

    @property
    def failed_commands(self) -> tuple[VerificationCommandResult, ...]:
        return tuple(item for item in self.commands if item.failed)

    @property
    def errored_commands(self) -> tuple[VerificationCommandResult, ...]:
        return tuple(item for item in self.commands if item.errored)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "format": self.format,
            "round_index": self.round_index,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "duration_seconds": self.duration_seconds,
            "status": self.status.value,
            "commands": [item.to_dict() for item in self.commands],
            "safety_violations": [item.to_dict() for item in self.safety_violations],
            "correction_reasons": [item.to_dict() for item in self.failures],
        }


@dataclass(frozen=True)
class VerificationStageResult:
    run_dir: Path
    run_record: RunRecord
    outcome: StageOutcome
    artifact_directory: Path
    round_result: VerificationRound
    controller_message: str
    attempt_phase: AttemptPhase
    after_workspace_fingerprint: str | None
    process_started: bool

    @property
    def source_state(self) -> WorkflowState:
        return PHASE_DEFINITIONS[self.attempt_phase].active_state

    @property
    def successful(self) -> bool:
        return self.outcome == StageOutcome.COMPLETED


def run_baseline_verification_stage(
    config: AppConfig,
    run_dir: Path | str,
    *,
    process_runner: VerificationProcessRunner | None = None,
    attempt_record: StageAttempt,
    clock: Callable[[], datetime] | None = None,
    run_ownership: RunOwnership | None = None,
) -> VerificationStageResult:
    run_path = Path(run_dir)
    if run_ownership is not None:
        run_path = run_ownership.validate_run_path(run_path)
    run_record = (
        load_run_record(run_path / RUN_RECORD_FILE)
        if run_ownership is None
        else load_run_record_for_owner(run_ownership)
    )
    # The baseline is part of the same immutable run contract as later
    # verification. The caller's current configuration cannot alter it.
    del config
    config = config_from_resolved_run_policy(run_record.resolved_policy)
    if run_record.state != WorkflowState.PREPARING:
        raise VerificationError("Baseline verification requires PREPARING state.")
    attempt = require_stage_attempt(
        run_path,
        attempt_record,
        phase=AttemptPhase.PREPARING,
        run_ownership=run_ownership,
    )
    assert attempt.artifact_layout is not None
    artifact_layout = attempt.artifact_layout
    baseline = (
        load_baseline_record(run_path / BASELINE_RECORD_FILE)
        if run_ownership is None
        else load_baseline_record_for_owner(run_ownership)
    )
    repository = GitRepository(Path(run_record.target_repository_path))
    try:
        snapshot = WorkspaceSnapshot.capture(repository)
        violations = _baseline_violations(
            run_path,
            run_record,
            baseline,
            snapshot,
            run_ownership=run_ownership,
        )
        before = snapshot.fingerprint
    except (OSError, RuntimeError, ValueError) as error:
        snapshot = None
        before = None
        violations = (
            VerificationSafetyViolation(
                "repository-inspection",
                "complete clean-baseline inspection",
                f"{type(error).__name__}: {error}",
                "Clean baseline repository inspection failed.",
            ),
        )
    if before != attempt.before_workspace_fingerprint:
        violations += (
            VerificationSafetyViolation(
                "attempt-workspace",
                str(attempt.before_workspace_fingerprint),
                str(before),
                "Workspace changed after the controller started preparation.",
            ),
        )
    result_path = attempt_result_path(
        run_path,
        attempt,
        run_ownership=run_ownership,
    )
    if violations:
        round_result = _controller_error_round(
            result_path,
            0,
            violations,
            clock=clock,
            artifact_layout=artifact_layout,
        )
    else:
        assert snapshot is not None
        round_result = _run_round(
            config.verification.commands,
            cwd=repository.path,
            round_index=0,
            result_path=result_path,
            repository=repository,
            before_snapshot=snapshot,
            include_failures=False,
            process_runner=process_runner,
            clock=clock,
            artifact_layout=artifact_layout,
        )
    return _finish_stage(
        run_path,
        run_record,
        attempt_phase=AttemptPhase.PREPARING,
        artifact_directory=attempt.artifact_directory,
        round_result=round_result,
        baseline=True,
        artifact_layout=artifact_layout,
    )


def run_verification_stage(
    config: AppConfig,
    run_dir: Path | str,
    *,
    process_runner: VerificationProcessRunner | None = None,
    round_index: int | None = None,
    attempt_record: StageAttempt | None = None,
    clock: Callable[[], datetime] | None = None,
    run_ownership: RunOwnership | None = None,
) -> VerificationStageResult:
    run_path = Path(run_dir)
    if run_ownership is not None:
        run_path = run_ownership.validate_run_path(run_path)
    if attempt_record is not None:
        return _run_verification_stage(
            config,
            run_path,
            process_runner=process_runner,
            round_index=round_index,
            attempt_record=attempt_record,
            clock=clock,
            run_ownership=run_ownership,
        )
    run_record = (
        load_run_record(run_path / RUN_RECORD_FILE)
        if run_ownership is None
        else load_run_record_for_owner(run_ownership)
    )
    if run_record.state is not WorkflowState.VERIFYING:
        raise VerificationError("Verification requires VERIFYING state.")
    try:
        before = WorkspaceSnapshot.capture(
            GitRepository(Path(run_record.target_repository_path))
        ).fingerprint
    except (OSError, RuntimeError, ValueError):
        before = None
    owned_attempt = start_attempt(
        run_path,
        phase=AttemptPhase.VERIFYING,
        before_workspace_fingerprint=before,
        clock=clock,
        run_ownership=run_ownership,
    )
    result = _run_verification_stage(
        config,
        run_path,
        process_runner=process_runner,
        round_index=round_index,
        attempt_record=StageAttempt.from_record(owned_attempt),
        clock=clock,
        run_ownership=run_ownership,
    )
    complete_stage_attempt(
        run_path,
        owned_attempt,
        stage_outcome=result.outcome,
        after_workspace_fingerprint=result.after_workspace_fingerprint,
        process_started=result.process_started,
        metadata=AttemptMetadata(controller_message=result.controller_message),
        clock=clock,
        run_ownership=run_ownership,
    )
    return result


def _run_verification_stage(
    config: AppConfig,
    run_dir: Path | str,
    *,
    process_runner: VerificationProcessRunner | None = None,
    round_index: int | None = None,
    attempt_record: StageAttempt,
    clock: Callable[[], datetime] | None = None,
    run_ownership: RunOwnership | None = None,
) -> VerificationStageResult:
    run_path = Path(run_dir)
    if run_ownership is not None:
        run_path = run_ownership.validate_run_path(run_path)
    run_record = (
        load_run_record(run_path / RUN_RECORD_FILE)
        if run_ownership is None
        else load_run_record_for_owner(run_ownership)
    )
    config = config_from_resolved_run_policy(run_record.resolved_policy)
    if run_record.state != WorkflowState.VERIFYING:
        raise VerificationError("Verification requires VERIFYING state.")
    attempt = require_stage_attempt(
        run_path,
        attempt_record,
        phase=AttemptPhase.VERIFYING,
        run_ownership=run_ownership,
    )
    assert attempt.artifact_layout is not None
    artifact_layout = attempt.artifact_layout
    repository = GitRepository(Path(run_record.target_repository_path))
    selected_round = (
        run_record.current_correction_round if round_index is None else round_index
    )
    try:
        snapshot = WorkspaceSnapshot.capture(repository)
        before = snapshot.fingerprint
        violations = _verification_violations(repository, run_record, snapshot)
    except (OSError, RuntimeError, ValueError) as error:
        snapshot = None
        before = None
        violations = (
            VerificationSafetyViolation(
                "repository-inspection",
                "complete pre-verification inspection",
                f"{type(error).__name__}: {error}",
                "Repository inspection failed before deterministic verification.",
            ),
        )
    if before != attempt.before_workspace_fingerprint:
        violations += (
            VerificationSafetyViolation(
                "attempt-workspace",
                str(attempt.before_workspace_fingerprint),
                str(before),
                "Workspace changed after the controller started verification.",
            ),
        )
    result_path = attempt_result_path(
        run_path,
        attempt,
        run_ownership=run_ownership,
    )
    if violations:
        round_result = _controller_error_round(
            result_path,
            selected_round,
            violations,
            clock=clock,
            artifact_layout=artifact_layout,
        )
    else:
        assert snapshot is not None
        round_result = _run_round(
            config.verification.commands,
            cwd=repository.path,
            round_index=selected_round,
            result_path=result_path,
            repository=repository,
            before_snapshot=snapshot,
            include_failures=True,
            process_runner=process_runner,
            clock=clock,
            artifact_layout=artifact_layout,
        )
    return _finish_stage(
        run_path,
        run_record,
        attempt_phase=AttemptPhase.VERIFYING,
        artifact_directory=attempt.artifact_directory,
        round_result=round_result,
        baseline=False,
        artifact_layout=artifact_layout,
    )


def _run_round(
    commands: tuple[VerificationCommand, ...],
    *,
    cwd: Path,
    round_index: int,
    result_path: Path,
    repository: GitRepository | None,
    before_snapshot: WorkspaceSnapshot | None,
    include_failures: bool,
    process_runner: VerificationProcessRunner | None,
    clock: Callable[[], datetime] | None,
    artifact_layout: AttemptArtifactLayout,
) -> VerificationRound:
    started = _utcnow(clock)
    runner = process_runner or SubprocessVerificationRunner()
    command_results: list[VerificationCommandResult] = []
    for index, command in enumerate(commands):
        command_result = _run_command(
            command,
            cwd,
            runner,
            clock,
            artifact_layout=artifact_layout,
        )
        command_results.append(command_result)
        if command_result.errored:
            command_results.extend(
                _not_run_command(
                    remaining,
                    cwd,
                    preceding_gate=command.name,
                    clock=clock,
                )
                for remaining in commands[index + 1 :]
            )
            break
    commands_result = tuple(command_results)
    violations = _after_violations(repository, before_snapshot)
    ended = _utcnow(clock)
    result = VerificationRound(
        round_index=round_index,
        started_at=format_timestamp(started),
        ended_at=format_timestamp(ended),
        duration_seconds=(ended - started).total_seconds(),
        status=_round_status(commands_result, violations),
        commands=commands_result,
        safety_violations=violations,
        failures=(
            _verification_failures(commands_result, result_path)
            if include_failures
            else ()
        ),
        result_path=result_path,
    )
    artifact_layout.revalidate()
    atomic_write_json(result_path, result.to_dict())
    return result


def _finish_stage(
    run_path: Path,
    run_record: RunRecord,
    *,
    attempt_phase: AttemptPhase,
    artifact_directory: Path,
    round_result: VerificationRound,
    baseline: bool,
    artifact_layout: AttemptArtifactLayout,
) -> VerificationStageResult:
    artifact_layout.revalidate()
    if round_result.safety_violations or round_result.errored_commands:
        outcome = StageOutcome.HUMAN_REQUIRED
        message = (
            "Verification could not complete without a safety or infrastructure error."
        )
    elif baseline and (round_result.failed_commands or not round_result.passed):
        outcome = StageOutcome.HUMAN_REQUIRED
        message = "The clean repository baseline failed deterministic verification."
    elif round_result.failed_commands:
        outcome = StageOutcome.CORRECTION_REQUIRED
        message = "Verification failed; corrective work is required."
    else:
        outcome = StageOutcome.COMPLETED
        message = (
            "Baseline verification passed."
            if baseline
            else "Verification passed; review can start."
        )
    try:
        after = WorkspaceSnapshot.capture(
            GitRepository(Path(run_record.target_repository_path))
        ).fingerprint
    except (OSError, RuntimeError, ValueError):
        after = None
    process_started = _round_process_started(round_result.commands)
    return VerificationStageResult(
        run_dir=run_path,
        run_record=run_record,
        outcome=outcome,
        artifact_directory=artifact_directory,
        round_result=round_result,
        controller_message=message,
        attempt_phase=attempt_phase,
        after_workspace_fingerprint=after,
        process_started=process_started,
    )


def _controller_error_round(
    result_path: Path,
    round_index: int,
    violations: tuple[VerificationSafetyViolation, ...],
    *,
    clock: Callable[[], datetime] | None,
    artifact_layout: AttemptArtifactLayout,
) -> VerificationRound:
    now = _utcnow(clock)
    result = VerificationRound(
        round_index=round_index,
        started_at=format_timestamp(now),
        ended_at=format_timestamp(now),
        duration_seconds=0.0,
        status=VerificationStatus.ERROR,
        commands=(),
        safety_violations=violations,
        failures=(),
        result_path=result_path,
    )
    artifact_layout.revalidate()
    atomic_write_json(result_path, result.to_dict())
    return result


def _round_process_started(
    commands: tuple[VerificationCommandResult, ...],
) -> bool:
    return any(
        command.status != VerificationStatus.ERROR
        or command.error_kind
        in {
            VerificationErrorKind.TIMEOUT,
            VerificationErrorKind.PROCESS_SUPERVISION_FAILED,
            VerificationErrorKind.CLEANUP_UNCERTAIN,
        }
        for command in commands
    )


def _run_command(
    command: VerificationCommand,
    cwd: Path,
    runner: VerificationProcessRunner,
    clock: Callable[[], datetime] | None,
    *,
    artifact_layout: AttemptArtifactLayout,
) -> VerificationCommandResult:
    started = _utcnow(clock)
    try:
        artifact_layout.revalidate()
        process = runner.run(
            VerificationProcessCommand(command.argv, cwd),
            timeout_seconds=command.timeout_seconds,
        )
    except FileNotFoundError as error:
        artifact_layout.revalidate()
        return _command_error(
            command,
            cwd,
            started,
            VerificationErrorKind.EXECUTABLE_UNAVAILABLE,
            str(error),
            clock,
        )
    except VerificationProcessTimedOut as error:
        artifact_layout.revalidate()
        return _command_error(
            command,
            cwd,
            started,
            VerificationErrorKind.TIMEOUT,
            str(error),
            clock,
            stdout=error.result.stdout,
            stderr=error.result.stderr,
        )
    except VerificationProcessInfrastructureFailed as error:
        artifact_layout.revalidate()
        kind = (
            VerificationErrorKind.PROCESS_SUPERVISION_FAILED
            if error.result.cleanup_confirmed
            else VerificationErrorKind.CLEANUP_UNCERTAIN
        )
        return _command_error(
            command,
            cwd,
            started,
            kind,
            str(error),
            clock,
            stdout=error.result.stdout,
            stderr=error.result.stderr,
        )
    except OSError as error:
        artifact_layout.revalidate()
        return _command_error(
            command,
            cwd,
            started,
            VerificationErrorKind.PROCESS_START_FAILED,
            str(error),
            clock,
        )
    artifact_layout.revalidate()
    ended = _utcnow(clock)
    return VerificationCommandResult(
        command.name,
        command.argv,
        cwd,
        format_timestamp(started),
        format_timestamp(ended),
        (ended - started).total_seconds(),
        VerificationStatus.PASS if process.returncode == 0 else VerificationStatus.FAIL,
        process.returncode,
        process.stdout,
        process.stderr,
    )


def _command_error(
    command: VerificationCommand,
    cwd: Path,
    started: datetime,
    kind: VerificationErrorKind,
    message: str,
    clock: Callable[[], datetime] | None,
    *,
    stdout: str = "",
    stderr: str = "",
) -> VerificationCommandResult:
    ended = _utcnow(clock)
    return VerificationCommandResult(
        command.name,
        command.argv,
        cwd,
        format_timestamp(started),
        format_timestamp(ended),
        (ended - started).total_seconds(),
        VerificationStatus.ERROR,
        None,
        stdout,
        stderr,
        kind,
        message,
    )


def _not_run_command(
    command: VerificationCommand,
    cwd: Path,
    *,
    preceding_gate: str,
    clock: Callable[[], datetime] | None,
) -> VerificationCommandResult:
    now = _utcnow(clock)
    return VerificationCommandResult(
        command.name,
        command.argv,
        cwd,
        format_timestamp(now),
        format_timestamp(now),
        0.0,
        VerificationStatus.ERROR,
        None,
        "",
        "",
        VerificationErrorKind.NOT_RUN_AFTER_INFRASTRUCTURE_ERROR,
        f"Gate was not run after infrastructure error in {preceding_gate}.",
    )


def _baseline_violations(
    run_path: Path,
    record: RunRecord,
    baseline: BaselineRecord,
    snapshot: WorkspaceSnapshot,
    *,
    run_ownership: RunOwnership | None = None,
) -> tuple[VerificationSafetyViolation, ...]:
    changes = list(
        workspace_safety_changes(
            snapshot,
            expected_repository_path=record.target_repository_path,
            expected_branch=record.starting_branch,
            expected_head_sha=record.baseline_sha,
            require_clean_worktree=True,
        )
    )
    if snapshot.fingerprint != baseline.workspace_fingerprint:
        changes.append(
            WorkspaceChange(
                "baseline-workspace",
                baseline.workspace_fingerprint,
                snapshot.fingerprint,
                "Current workspace does not match the clean baseline.",
            )
        )
    ticket_path = run_path / RUN_TICKET_FILE
    ticket_exists = (
        ticket_path.is_file()
        if run_ownership is None
        else run_ownership.read_descendant(
            ticket_path,
            lambda source: source.is_file(),
        )
    )
    if not ticket_exists:
        changes.append(
            WorkspaceChange(
                "ticket", "snapshotted ticket", "missing", "Ticket snapshot is missing."
            )
        )
    return _as_violations(tuple(changes))


def _verification_violations(
    repository: GitRepository,
    record: RunRecord,
    snapshot: WorkspaceSnapshot,
) -> tuple[VerificationSafetyViolation, ...]:
    del repository
    return _as_violations(
        workspace_safety_changes(
            snapshot,
            expected_repository_path=record.target_repository_path,
            expected_branch=record.starting_branch,
            expected_head_sha=record.baseline_sha,
        )
    )


def _after_violations(
    repository: GitRepository | None,
    before: WorkspaceSnapshot | None,
) -> tuple[VerificationSafetyViolation, ...]:
    if repository is None or before is None:
        return ()
    try:
        return _as_violations(before.compare(WorkspaceSnapshot.capture(repository)))
    except (OSError, RuntimeError, ValueError) as error:
        return (
            VerificationSafetyViolation(
                "repository-inspection",
                "complete post-verification inspection",
                f"{type(error).__name__}: {error}",
                "Repository inspection failed after verification.",
            ),
        )


def _as_violations(
    changes: tuple[WorkspaceChange, ...],
) -> tuple[VerificationSafetyViolation, ...]:
    return tuple(
        VerificationSafetyViolation(item.name, item.expected, item.actual, item.message)
        for item in changes
    )


def _round_status(
    commands: tuple[VerificationCommandResult, ...],
    violations: tuple[VerificationSafetyViolation, ...],
) -> VerificationStatus:
    if violations or any(item.errored for item in commands):
        return VerificationStatus.ERROR
    if any(item.failed for item in commands):
        return VerificationStatus.FAIL
    return VerificationStatus.PASS


def _verification_failures(
    commands: tuple[VerificationCommandResult, ...], result_path: Path
) -> tuple[VerificationFailure, ...]:
    return tuple(
        VerificationFailure(
            gate_name=item.name,
            command=item.argv,
            failure_summary=f"Verification gate {item.name!r} exited with code {item.exit_code}.",
            stdout_excerpt=_excerpt(item.stdout),
            stderr_excerpt=_excerpt(item.stderr),
            exit_code=item.exit_code,
            result_path=result_path,
        )
        for item in commands
        if item.failed
    )


def _excerpt(value: str, limit: int = 4000) -> str:
    return value if len(value) <= limit else value[:limit] + "\n... <truncated>"


def _utcnow(clock: Callable[[], datetime] | None) -> datetime:
    value = datetime.now(UTC) if clock is None else clock()
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


__all__ = [
    "SubprocessVerificationRunner",
    "VerificationCommandResult",
    "VerificationError",
    "VerificationErrorKind",
    "VerificationFailure",
    "VerificationProcessCommand",
    "VerificationProcessInfrastructureFailed",
    "VerificationProcessInfrastructureFailure",
    "VerificationProcessResult",
    "VerificationProcessRunner",
    "VerificationProcessTimedOut",
    "VerificationProcessTimeout",
    "VerificationRound",
    "VerificationSafetyViolation",
    "VerificationStageResult",
    "VerificationStatus",
    "run_baseline_verification_stage",
    "run_verification_stage",
]
