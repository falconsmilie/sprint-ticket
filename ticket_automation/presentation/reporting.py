"""Render human handoff material from controller-owned evidence.

This module has no state-transition or acceptance authority.  The workflow
controller decides terminal state from the canonical workspace snapshot before
asking this renderer to describe the result.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from ..application.agent_execution import CORRECTION_TICKET_FILE
from ..application.ports.handoff import FINAL_PATCH_FILE
from ..attempts import (
    AttemptRecord,
    attempt_artifact_layout,
    latest_attempt,
    latest_writable_attempt,
    load_attempt_records,
)
from ..audit import (
    changed_files_including_untracked,
    diff_including_untracked,
    diff_stats_including_untracked,
)
from ..domain.task_results import (
    ImplementationResult,
    ResultValidationError,
    ReviewResult,
)
from ..execution_evidence import ExecutionEvidence, read_execution_evidence
from ..git import GitCommandError, GitRepository
from ..git_safety import WorkspaceSnapshot
from ..models import (
    PHASE_DEFINITIONS,
    AttemptPhase,
    AttemptStatus,
    ResultArtifactRole,
    StageOutcome,
    StopCategory,
    WorkflowState,
)
from ..persistence import PersistenceError, atomic_write_text
from ..persistence_codecs import (
    PersistenceCodecError,
    read_implementation_result,
    read_review_result,
)
from ..run_ownership import (
    RunOwnership,
    RunOwnershipError,
    validate_unlinked_run_directory,
)
from ..runs import (
    RUN_RECORD_FILE,
    RunError,
    RunRecord,
    load_run_record,
    load_run_record_for_owner,
)
from ..verification_evidence import VerificationEvidence, read_verification_evidence

FINAL_REPORT_FILE = "report.md"


class ReportError(RunError):
    pass


@dataclass(frozen=True)
class GitSafetyStatus:
    branch_expected: str
    branch_actual: str
    head_expected: str
    head_actual: str
    staged_files: tuple[str, ...]
    inspection_error: str | None = None
    _workspace_snapshot: WorkspaceSnapshot | None = None

    @property
    def branch_ok(self) -> bool:
        return (
            self.inspection_error is None and self.branch_expected == self.branch_actual
        )

    @property
    def head_ok(self) -> bool:
        return self.inspection_error is None and self.head_expected == self.head_actual

    @property
    def staging_ok(self) -> bool:
        return self.inspection_error is None and not self.staged_files

    @property
    def safe(self) -> bool:
        return self.branch_ok and self.head_ok and self.staging_ok


@dataclass(frozen=True)
class AttemptReportView:
    sequence: int
    phase: AttemptPhase
    status: AttemptStatus
    correction_ticket: str | None
    execution: ExecutionEvidence | None


@dataclass(frozen=True)
class ControllerReportView:
    attempts: tuple[AttemptReportView, ...]
    changed_files: tuple[str, ...] | None
    diff_stats: str
    additions: int
    deletions: int
    baseline_verification: VerificationEvidence | None
    verification_rounds: tuple[VerificationEvidence, ...]
    review_results: tuple[ReviewResult, ...]
    final_review: ReviewResult | None
    final_review_error: str | None
    review_result_errors: tuple[str, ...]
    correction_ticket_paths: tuple[str, ...]
    git_safety: GitSafetyStatus
    latest_writable_attempt: AttemptRecord | None
    final_patch_path: str
    final_patch_sha256: str | None
    final_patch_size_bytes: int | None
    final_report_path: str

    @property
    def changed_file_count(self) -> int | str:
        if self.changed_files is None:
            return "not available"
        return len(self.changed_files)


@dataclass(frozen=True)
class AgentReportView:
    implementation: ImplementationResult | None
    implementation_result_error: str | None


@dataclass(frozen=True)
class ReportViewModel:
    run_dir: Path
    run_record: RunRecord
    controller: ControllerReportView
    agent: AgentReportView


@dataclass(frozen=True)
class ReportStageResult:
    run_dir: Path
    run_record: RunRecord
    outcome: StageOutcome
    final_patch_path: Path
    final_report_path: Path
    changed_files: tuple[str, ...] | None
    additions: int
    deletions: int
    git_safety: GitSafetyStatus
    controller_message: str
    context: ReportViewModel | None = field(default=None, compare=False, repr=False)

    @property
    def successful(self) -> bool:
        return self.outcome == StageOutcome.COMPLETED


@dataclass(frozen=True)
class FilesystemTerminalReportPublisher:
    """Publish exactly one report from the persisted terminal run record."""

    def publish(
        self,
        run_dir: Path,
        run_record: RunRecord,
        *,
        run_ownership: RunOwnership | None = None,
    ) -> ReportStageResult | None:
        controller_ownership = run_ownership
        try:
            run_ownership = (
                RunOwnership.acquire(run_dir.parent, run_record.run_id)
                if run_ownership is None
                else run_ownership
            )
            run_ownership.validate_run_path(run_dir)
        except RunOwnershipError:
            if controller_ownership is not None:
                raise
            return None
        except ValueError:
            return None
        if (
            run_record.stop_reason is not None
            and run_record.stop_reason.category is StopCategory.REPOSITORY_UNCERTAIN
        ):
            self.publish_minimal(
                run_dir,
                run_record,
                run_ownership=run_ownership,
            )
            return None
        if run_record.state is WorkflowState.READY_FOR_HUMAN:
            try:
                return run_report_stage(
                    run_dir,
                    run_ownership=run_ownership,
                )
            except (OSError, PersistenceError, ReportError, ValueError):
                return None
        generate_terminal_report_best_effort(
            run_dir,
            run_ownership=run_ownership,
        )
        return None

    def publish_minimal(
        self,
        run_dir: Path,
        run_record: RunRecord,
        *,
        run_ownership: RunOwnership | None = None,
    ) -> None:
        """Render persisted stop evidence without touching the target repository."""

        run_path = (
            validate_unlinked_run_directory(run_dir)
            if run_ownership is None
            else run_ownership.validate_run_path(run_dir)
        )
        path = run_path / FINAL_REPORT_FILE
        if run_ownership is not None:
            run_ownership.validate_descendant(path)
        reason = run_record.terminal_reason or "Repository inspection was incomplete."
        _write_text(
            path,
            "\n".join(
                (
                    "# TicketAutomation terminal report",
                    "",
                    f"- Run: `{run_record.run_id}`",
                    f"- State: `{run_record.state.value}`",
                    "- Current repository state: unknown (inspection incomplete)",
                    f"- Reason: {reason}",
                    "",
                )
            ),
        )


def run_report_stage(
    run_dir: Path | str,
    *,
    run_ownership: RunOwnership | None = None,
) -> ReportStageResult:
    try:
        run_path = (
            validate_unlinked_run_directory(run_dir)
            if run_ownership is None
            else run_ownership.validate_run_path(run_dir)
        )
    except RunOwnershipError as error:
        raise ReportError(str(error)) from error
    run_record = (
        load_run_record(run_path / RUN_RECORD_FILE)
        if run_ownership is None
        else load_run_record_for_owner(run_ownership)
    )
    if run_record.state != WorkflowState.READY_FOR_HUMAN:
        raise ReportError(
            f"Report requires a READY_FOR_HUMAN run; found {run_record.state.value}."
        )
    final_patch_path = run_path / FINAL_PATCH_FILE
    try:
        patch_bytes = (
            final_patch_path.read_bytes()
            if run_ownership is None
            else run_ownership.read_descendant(
                final_patch_path,
                lambda source: source.read_bytes(),
            )
        )
    except OSError as error:
        raise ReportError(
            f"The controller did not persist the final patch before reporting: {error}"
        ) from error
    context = collect_report_context(
        run_path,
        run_record,
        patch_bytes=patch_bytes,
        persisted_patch=True,
        run_ownership=run_ownership,
    )
    final_report_path = run_path / FINAL_REPORT_FILE
    if run_ownership is not None:
        run_ownership.validate_descendant(final_report_path)
    _write_text(final_report_path, render_final_report(context))
    controller = context.controller
    return ReportStageResult(
        run_dir=run_path,
        run_record=run_record,
        outcome=StageOutcome.COMPLETED,
        final_patch_path=final_patch_path,
        final_report_path=final_report_path,
        changed_files=controller.changed_files,
        additions=controller.additions,
        deletions=controller.deletions,
        git_safety=controller.git_safety,
        controller_message="Report rendered from persisted run evidence.",
        context=context,
    )


def generate_terminal_report_best_effort(
    run_dir: Path | str,
    *,
    run_ownership: RunOwnership | None = None,
) -> Path | None:
    try:
        run_path = (
            validate_unlinked_run_directory(run_dir)
            if run_ownership is None
            else run_ownership.validate_run_path(run_dir)
        )
        record = (
            load_run_record(run_path / RUN_RECORD_FILE)
            if run_ownership is None
            else load_run_record_for_owner(run_ownership)
        )
        try:
            final_patch_path = run_path / FINAL_PATCH_FILE
            patch_bytes = (
                final_patch_path.read_bytes()
                if run_ownership is None
                else run_ownership.read_descendant(
                    final_patch_path,
                    lambda source: source.read_bytes(),
                )
            )
        except OSError:
            patch_bytes = None
        context = collect_report_context(
            run_path,
            record,
            patch_bytes=patch_bytes,
            persisted_patch=patch_bytes is not None,
            run_ownership=run_ownership,
        )
        path = run_path / FINAL_REPORT_FILE
        if run_ownership is not None:
            run_ownership.validate_descendant(path)
        _write_text(path, render_final_report(context))
        return path
    except Exception:  # noqa: BLE001 - never mask the terminal state.
        return None


def collect_report_context(
    run_dir: Path | str,
    run_record: RunRecord,
    *,
    patch_bytes: bytes | None = None,
    persisted_patch: bool = False,
    run_ownership: RunOwnership | None = None,
) -> ReportViewModel:
    run_path = Path(run_dir)
    if run_ownership is not None:
        run_path = run_ownership.validate_run_path(run_path)
    repository = GitRepository(
        Path(run_record.target_repository_path),
        policy=run_record.resolved_policy.inspection,
    ).for_operation("report repository collection")
    patch = (
        patch_bytes
        if patch_bytes is not None
        else _diff_or_empty(repository, run_record)
    )
    records = load_attempt_records(run_path, run_ownership=run_ownership)
    attempts = tuple(
        _attempt_view(
            run_path,
            record,
            run_ownership=run_ownership,
        )
        for record in records
    )
    verification = tuple(
        evidence
        for record in records
        if _has_result_role(record, ResultArtifactRole.VERIFICATION_ROUND)
        if (
            evidence := _verification_view(
                run_path,
                record,
                run_ownership=run_ownership,
            )
        )
        is not None
    )
    baseline = _latest_attempt_result(
        run_path,
        ResultArtifactRole.BASELINE_VERIFICATION,
        run_ownership=run_ownership,
    )
    reviews, review_result_errors = _review_results(
        run_path,
        records,
        run_ownership=run_ownership,
    )
    implementation, implementation_result_error = _latest_implementation_result(
        run_path,
        run_ownership=run_ownership,
    )
    correction_tickets = tuple(
        item.correction_ticket
        for item in attempts
        if item.correction_ticket is not None
    )
    changed_files = _git_changed_files(repository, run_record)
    diff_stats = _diff_stats_or_empty(repository, run_record)
    safety = inspect_git_safety(run_record, repository=repository)
    try:
        final_review = _latest_review_result(
            run_path,
            run_ownership=run_ownership,
        )
        final_review_error = None
    except ResultValidationError as error:
        final_review = None
        final_review_error = str(error)
    additions, deletions = count_patch_changes(patch)
    return ReportViewModel(
        run_dir=run_path,
        run_record=run_record,
        controller=ControllerReportView(
            attempts=attempts,
            changed_files=changed_files,
            diff_stats=diff_stats,
            additions=additions,
            deletions=deletions,
            baseline_verification=baseline,
            verification_rounds=verification,
            review_results=reviews,
            final_review=final_review,
            final_review_error=final_review_error,
            review_result_errors=review_result_errors,
            correction_ticket_paths=correction_tickets,
            git_safety=safety,
            latest_writable_attempt=latest_writable_attempt(
                run_path,
                run_ownership=run_ownership,
            ),
            final_patch_path=FINAL_PATCH_FILE,
            final_patch_sha256=(
                hashlib.sha256(patch).hexdigest() if persisted_patch else None
            ),
            final_patch_size_bytes=len(patch) if persisted_patch else None,
            final_report_path=FINAL_REPORT_FILE,
        ),
        agent=AgentReportView(
            implementation=implementation,
            implementation_result_error=implementation_result_error,
        ),
    )


def render_final_report(context: ReportViewModel) -> str:
    record = context.run_record
    controller = context.controller
    safety = controller.git_safety
    baseline = controller.baseline_verification
    verification = controller.verification_rounds
    final_review = controller.final_review
    lines = [
        f"# {record.ticket_id} report",
        "",
        "## Run",
        "",
        f"- Run ID: {record.run_id}",
        f"- State: {record.state.value}",
        f"- Target repository: {record.target_repository_path}",
        f"- Starting branch: {record.starting_branch}",
        f"- Baseline SHA: {record.baseline_sha}",
        f"- Baseline verification: {_status(baseline)}",
        f"- Verification attempts: {len(verification)}",
        f"- Final review: {_review_verdict(final_review, controller.final_review_error)}",
        f"- Correction rounds: {record.current_correction_round} / {record.max_correction_rounds}",
        "",
        "## Workspace",
        "",
        f"- Branch unchanged: {_yes_no(safety.branch_ok)}",
        f"- HEAD unchanged: {_yes_no(safety.head_ok)}",
        f"- Staging empty: {_yes_no(safety.staging_ok)}",
        f"- Changed files: {controller.changed_file_count}",
        f"- Patch line counts: +{controller.additions} / -{controller.deletions}",
        f"- Final patch: [{controller.final_patch_path}]({controller.final_patch_path})",
        "",
        "## Attempts",
        "",
    ]
    if controller.final_patch_sha256 is not None:
        lines.insert(
            len(lines) - 3,
            "- Final patch evidence: "
            f"SHA-256 `{controller.final_patch_sha256}`, "
            f"{controller.final_patch_size_bytes} bytes",
        )
    for attempt in controller.attempts:
        lines.append(
            f"- {attempt.sequence:03d} {attempt.phase.value}: {attempt.status.value}"
        )
        if attempt.execution is not None:
            execution = attempt.execution
            detail = (
                execution.status.value
                if execution.failure_category is None
                else f"{execution.status.value} ({execution.failure_category.value})"
            )
            lines.append(
                f"  - Provider {execution.provider_id.value}: {detail}; "
                f"invocation {execution.invocation_start.value}"
            )
    if not controller.attempts:
        lines.append("- none")
    if record.terminal_reason:
        lines.extend(["", "## Human handoff", "", f"- {record.terminal_reason}"])
    lines.append("")
    return "\n".join(lines)


def inspect_git_safety(
    run_record: RunRecord,
    *,
    repository: GitRepository | None = None,
) -> GitSafetyStatus:
    repository = repository or GitRepository(
        Path(run_record.target_repository_path),
        policy=run_record.resolved_policy.inspection,
    ).for_operation("report repository safety inspection")
    try:
        snapshot = WorkspaceSnapshot.capture(repository)
    except (GitCommandError, OSError, RuntimeError, ValueError) as error:
        return GitSafetyStatus(
            branch_expected=run_record.starting_branch,
            branch_actual="<unavailable>",
            head_expected=run_record.baseline_sha,
            head_actual="<unavailable>",
            staged_files=(),
            inspection_error=f"{type(error).__name__}: {error}",
        )
    return GitSafetyStatus(
        branch_expected=run_record.starting_branch,
        branch_actual="<detached>" if snapshot.branch is None else snapshot.branch,
        head_expected=run_record.baseline_sha,
        head_actual=snapshot.head_sha or "<unknown>",
        staged_files=snapshot.staged_paths,
        inspection_error=(
            None
            if snapshot.inspection_complete
            else "; ".join(snapshot.inspection_errors)
        ),
        _workspace_snapshot=snapshot,
    )


def count_patch_changes(patch_bytes: bytes) -> tuple[int, int]:
    additions = 0
    deletions = 0
    in_hunk = False
    for line in patch_bytes.splitlines():
        if line.startswith(b"diff --git "):
            in_hunk = False
        elif line.startswith(b"@@ "):
            in_hunk = True
        elif in_hunk and line.startswith(b"+"):
            additions += 1
        elif in_hunk and line.startswith(b"-"):
            deletions += 1
        elif in_hunk and not (
            line.startswith(b" ") or line == b"\\ No newline at end of file"
        ):
            in_hunk = False
    return additions, deletions


def latest_verification_round(
    run_dir: Path | str,
    *,
    run_ownership: RunOwnership | None = None,
) -> VerificationEvidence | None:
    return _latest_attempt_result(
        Path(run_dir),
        ResultArtifactRole.VERIFICATION_ROUND,
        run_ownership=run_ownership,
    )


def latest_review_result(
    run_dir: Path | str,
    *,
    run_ownership: RunOwnership | None = None,
) -> ReviewResult | None:
    return _latest_review_result(
        Path(run_dir),
        run_ownership=run_ownership,
    )


def _latest_review_result(
    run_path: Path,
    *,
    run_ownership: RunOwnership | None = None,
) -> ReviewResult | None:
    record = _latest_attempt_for_role(
        run_path,
        ResultArtifactRole.REVIEW_RESULT,
        run_ownership=run_ownership,
    )
    if record is None:
        return None
    try:
        return read_review_result(
            run_path,
            record,
            run_ownership=run_ownership,
        )
    except PersistenceCodecError as error:
        raise ResultValidationError(str(error)) from error


def _review_results(
    run_path: Path,
    records: tuple[AttemptRecord, ...],
    *,
    run_ownership: RunOwnership | None = None,
) -> tuple[tuple[ReviewResult, ...], tuple[str, ...]]:
    results: list[ReviewResult] = []
    errors: list[str] = []
    for record in records:
        if not _has_result_role(record, ResultArtifactRole.REVIEW_RESULT):
            continue
        try:
            result = read_review_result(
                run_path,
                record,
                run_ownership=run_ownership,
            )
            if result is None:
                continue
            results.append(result)
        except PersistenceCodecError as error:
            errors.append(f"Review attempt {record.sequence}: {error}")
    return tuple(results), tuple(errors)


def _latest_implementation_result(
    run_path: Path,
    *,
    run_ownership: RunOwnership | None = None,
) -> tuple[ImplementationResult | None, str | None]:
    record = _latest_attempt_for_role(
        run_path,
        ResultArtifactRole.IMPLEMENTATION_RESULT,
        run_ownership=run_ownership,
    )
    if record is None:
        return None, None
    try:
        return (
            read_implementation_result(
                run_path,
                record,
                run_ownership=run_ownership,
            ),
            None,
        )
    except PersistenceCodecError as error:
        return None, str(error)


def _latest_attempt_result(
    run_path: Path,
    role: ResultArtifactRole,
    *,
    run_ownership: RunOwnership | None = None,
) -> VerificationEvidence | None:
    record = _latest_attempt_for_role(
        run_path,
        role,
        run_ownership=run_ownership,
    )
    if record is None:
        return None
    return _verification_view(
        run_path,
        record,
        run_ownership=run_ownership,
    )


def _verification_view(
    run_path: Path,
    record: AttemptRecord,
    *,
    run_ownership: RunOwnership | None = None,
) -> VerificationEvidence | None:
    try:
        return read_verification_evidence(
            run_path,
            record,
            run_ownership=run_ownership,
        )
    except ValueError:
        return None


def _latest_attempt_for_role(
    run_path: Path,
    role: ResultArtifactRole,
    *,
    run_ownership: RunOwnership | None = None,
) -> AttemptRecord | None:
    phases = tuple(
        phase
        for phase, definition in PHASE_DEFINITIONS.items()
        if definition.result_artifact_role is role
    )
    return latest_attempt(
        run_path,
        phases=phases,
        run_ownership=run_ownership,
    )


def _has_result_role(record: AttemptRecord, role: ResultArtifactRole) -> bool:
    return PHASE_DEFINITIONS[record.phase].result_artifact_role is role


def _attempt_view(
    run_path: Path,
    record: AttemptRecord,
    *,
    run_ownership: RunOwnership | None = None,
) -> AttemptReportView:
    layout = attempt_artifact_layout(
        run_path,
        record,
        run_ownership=run_ownership,
    )
    correction_ticket = layout.path(CORRECTION_TICKET_FILE)
    execution = None
    if record.execution_path is not None:
        try:
            execution = read_execution_evidence(layout)
        except (OSError, ValueError):
            execution = None
    return AttemptReportView(
        sequence=record.sequence,
        phase=record.phase,
        status=record.status,
        correction_ticket=(
            correction_ticket.relative_to(layout.run_root).as_posix()
            if correction_ticket.is_file()
            else None
        ),
        execution=execution,
    )


def _diff_or_empty(repository: GitRepository, record: RunRecord) -> bytes:
    try:
        return diff_including_untracked(repository, record.baseline_sha)
    except (GitCommandError, OSError, ValueError):
        return b""


def _git_changed_files(
    repository: GitRepository, record: RunRecord
) -> tuple[str, ...] | None:
    try:
        tracked = repository.changed_files(record.baseline_sha)
        return tuple(dict.fromkeys((*tracked, *repository.untracked_files())))
    except (GitCommandError, OSError, ValueError):
        return None


def _diff_stats_or_empty(repository: GitRepository, record: RunRecord) -> str:
    try:
        return diff_stats_including_untracked(repository, record.baseline_sha)
    except (GitCommandError, OSError, ValueError):
        return ""


def _status(value: VerificationEvidence | None) -> str:
    return "NOT RUN" if value is None else value.status.value


def _review_verdict(value: ReviewResult | None, error: object) -> str:
    if isinstance(error, str):
        return "INVALID"
    return "NOT RUN" if value is None else value.verdict.value


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


def _write_text(path: Path, text: str) -> None:
    atomic_write_text(path, text)


__all__ = [
    "FINAL_PATCH_FILE",
    "FINAL_REPORT_FILE",
    "AgentReportView",
    "AttemptReportView",
    "ControllerReportView",
    "FilesystemTerminalReportPublisher",
    "ReportError",
    "ReportStageResult",
    "ReportViewModel",
    "changed_files_including_untracked",
    "collect_report_context",
    "count_patch_changes",
    "diff_including_untracked",
    "diff_stats_including_untracked",
    "generate_terminal_report_best_effort",
    "inspect_git_safety",
    "latest_review_result",
    "latest_verification_round",
    "render_final_report",
    "run_report_stage",
]
