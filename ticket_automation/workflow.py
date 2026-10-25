"""Synchronous lifecycle orchestration and transition authority."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .application.agent_execution import PersistedAgentExecutorFactory
from .application.lifecycle import (
    StageAttempt,
    StageContext,
    StageDecision,
    StageHandler,
    build_active_stage_handlers,
    dispatch_stage,
)
from .application.lifecycle.progress import LifecycleProgress
from .application.lifecycle.resume import resume_preflight_problem, resume_problem
from .application.ports.evidence import GuardedEvidenceStore
from .application.ports.handoff import FinalPatchCapture
from .application.ports.handoff_evidence import HandoffEvidenceStore
from .application.ports.preflight import PreflightResult, ProviderPreflight
from .application.ports.reporting import ReportPublication, TerminalReportPublisher
from .application.ports.verification import VerificationProcessRunner
from .application.ports.workspace import WorkspaceInspectorFactory
from .attempts import (
    AttemptMetadata,
    AttemptRecord,
    complete_stage_attempt,
    start_attempt,
    update_attempt,
)
from .config import AppConfig, ConfigError
from .corrections import CorrectionStageResult
from .failure_classification import (
    TerminalStop,
    classify_unexpected_controller_failure,
)
from .git import GitRepository
from .git_safety import WorkspaceSnapshot
from .implementation import ImplementationStageResult
from .inspection import InspectionFailure
from .locking import RepositoryRunLock, acquire_repository_run_lock
from .models import (
    TERMINAL_WORKFLOW_STATES,
    StopCategory,
    StopReason,
    WorkflowState,
    phase_for_active_state,
)
from .persistence import timestamp_now
from .persistence_codecs import write_stage_message_result
from .resolved_config import ResolvedRunPolicy, config_from_resolved_run_policy
from .review import ReviewStageResult
from .runs import (
    RUN_RECORD_FILE,
    RunError,
    RunOwnership,
    RunOwnershipError,
    RunRecord,
    create_run_snapshot,
    load_run_record,
    load_run_record_for_owner,
    save_owned_run_record,
    save_run_record,
)
from .verification import VerificationStageResult


@dataclass(frozen=True)
class LifecycleSafetyViolation:
    name: str
    expected: str
    actual: str
    message: str


@dataclass(frozen=True)
class LifecycleResult:
    run_dir: Path
    run_record: RunRecord
    preflight_result: PreflightResult
    implementation_result: ImplementationStageResult | None
    verification_results: tuple[VerificationStageResult, ...]
    review_results: tuple[ReviewStageResult, ...]
    correction_results: tuple[CorrectionStageResult, ...]
    report_result: ReportPublication | None = None
    safety_violations: tuple[LifecycleSafetyViolation, ...] = ()
    controller_error: str | None = None

    @property
    def successful(self) -> bool:
        return self.run_record.state is WorkflowState.READY_FOR_HUMAN

    @property
    def terminal_state(self) -> WorkflowState:
        return self.run_record.state


@dataclass
class LifecycleController:
    """Injectable synchronous controller used by run, resume, and unit tests."""

    handlers: Mapping[WorkflowState, StageHandler]
    repository_lock: RepositoryRunLock
    report_publisher: TerminalReportPublisher
    progress: LifecycleProgress
    clock: Callable[[], datetime] | None = None

    def drive(
        self,
        run_dir: Path,
        preflight_result: PreflightResult,
        run_record: RunRecord,
        *,
        run_ownership: RunOwnership | None = None,
    ) -> LifecycleResult:
        run_ownership = _controller_run_ownership(
            run_dir,
            run_record,
            run_ownership,
        )
        return _drive_lifecycle(
            run_dir,
            preflight_result,
            run_record,
            handlers=self.handlers,
            progress=self.progress,
            repository_lock=self.repository_lock,
            report_publisher=self.report_publisher,
            clock=self.clock,
            run_ownership=run_ownership,
        )

    def drive_safely(
        self,
        run_dir: Path,
        preflight_result: PreflightResult,
        run_record: RunRecord,
        *,
        exception_prefix: str,
        run_ownership: RunOwnership | None = None,
    ) -> LifecycleResult:
        try:
            run_ownership = _controller_run_ownership(
                run_dir,
                run_record,
                run_ownership,
            )
        except (RunOwnershipError, ValueError) as error:
            ownership_error = (
                error
                if isinstance(error, RunOwnershipError)
                else RunOwnershipError(str(error))
            )
            return _ownership_failure_result(
                run_dir,
                run_record,
                preflight_result,
                self.progress,
                ownership_error,
            )
        return _drive_lifecycle_safely(
            run_dir,
            preflight_result,
            run_record,
            handlers=self.handlers,
            progress=self.progress,
            repository_lock=self.repository_lock,
            report_publisher=self.report_publisher,
            exception_prefix=exception_prefix,
            clock=self.clock,
            run_ownership=run_ownership,
        )


def run_ticket_lifecycle(
    config: AppConfig,
    ticket_path: Path | str,
    *,
    runs_dir: Path | str,
    provider_preflight: ProviderPreflight,
    resolved_policy: ResolvedRunPolicy,
    agent_executor_factory: PersistedAgentExecutorFactory,
    final_patch_capture: FinalPatchCapture,
    report_publisher: TerminalReportPublisher,
    verification_runner: VerificationProcessRunner,
    workspace_inspector_factory: WorkspaceInspectorFactory,
    evidence_store: GuardedEvidenceStore,
    handoff_evidence_store: HandoffEvidenceStore,
    clock: Callable[[], datetime] | None = None,
) -> LifecycleResult:
    with acquire_repository_run_lock(
        config.project.repo,
        run_id=None,
        current_state=WorkflowState.PREPARING.value,
        clock=clock,
        inspection_policy=config.inspection,
    ) as repository_lock:
        return _run_ticket_lifecycle_locked(
            config,
            ticket_path,
            runs_dir=runs_dir,
            repository_lock=repository_lock,
            provider_preflight=provider_preflight,
            resolved_policy=resolved_policy,
            agent_executor_factory=agent_executor_factory,
            final_patch_capture=final_patch_capture,
            report_publisher=report_publisher,
            verification_runner=verification_runner,
            workspace_inspector_factory=workspace_inspector_factory,
            evidence_store=evidence_store,
            handoff_evidence_store=handoff_evidence_store,
            clock=clock,
        )


def _run_ticket_lifecycle_locked(
    config: AppConfig,
    ticket_path: Path | str,
    *,
    runs_dir: Path | str,
    repository_lock: RepositoryRunLock,
    provider_preflight: ProviderPreflight,
    resolved_policy: ResolvedRunPolicy,
    agent_executor_factory: PersistedAgentExecutorFactory,
    final_patch_capture: FinalPatchCapture,
    report_publisher: TerminalReportPublisher,
    verification_runner: VerificationProcessRunner,
    workspace_inspector_factory: WorkspaceInspectorFactory,
    evidence_store: GuardedEvidenceStore,
    handoff_evidence_store: HandoffEvidenceStore,
    clock: Callable[[], datetime] | None,
) -> LifecycleResult:
    executors = agent_executor_factory.create_executors(resolved_policy)
    snapshot = create_run_snapshot(
        config,
        ticket_path,
        runs_dir=runs_dir,
        provider_preflight=provider_preflight,
        resolved_policy=resolved_policy,
        clock=clock,
    )
    run_ownership = snapshot.run_ownership
    try:
        run_dir = run_ownership.validate_run_path(snapshot.run_dir)
    except RunOwnershipError as error:
        return _ownership_failure_result(
            snapshot.run_dir,
            snapshot.run_record,
            snapshot.preflight_result,
            LifecycleProgress(),
            error,
        )
    config = config_from_resolved_run_policy(snapshot.run_record.resolved_policy)
    _update_repository_lock(repository_lock, snapshot.run_record)
    handlers = build_active_stage_handlers(
        config=config,
        executors=executors,
        final_patch_capture=final_patch_capture,
        verification_runner=verification_runner,
        workspace_inspector=workspace_inspector_factory.create(config.inspection),
        evidence_store=evidence_store,
        handoff_evidence_store=handoff_evidence_store,
    )
    progress = LifecycleProgress()
    return LifecycleController(
        handlers=handlers,
        repository_lock=repository_lock,
        report_publisher=report_publisher,
        progress=progress,
        clock=clock,
    ).drive_safely(
        run_dir,
        snapshot.preflight_result,
        snapshot.run_record,
        exception_prefix="Internal TicketAutomation exception",
        run_ownership=run_ownership,
    )


def resume_ticket_lifecycle(
    run_id: str,
    *,
    runs_dir: Path | str,
    agent_executor_factory: PersistedAgentExecutorFactory,
    final_patch_capture: FinalPatchCapture,
    report_publisher: TerminalReportPublisher,
    verification_runner: VerificationProcessRunner,
    workspace_inspector_factory: WorkspaceInspectorFactory,
    evidence_store: GuardedEvidenceStore,
    handoff_evidence_store: HandoffEvidenceStore,
    clock: Callable[[], datetime] | None = None,
) -> LifecycleResult:
    try:
        run_ownership = RunOwnership.acquire(runs_dir, run_id)
        run_dir = run_ownership.run_dir
        run_record = load_run_record_for_owner(run_ownership)
    except (RunOwnershipError, ValueError) as error:
        raise RunError(str(error)) from error
    preflight_result = PreflightResult(())
    config = config_from_resolved_run_policy(run_record.resolved_policy)
    with acquire_repository_run_lock(
        run_record.target_repository_path,
        run_id=run_record.run_id,
        current_state=run_record.state.value,
        clock=clock,
        inspection_policy=config.inspection,
    ) as repository_lock:
        return _resume_ticket_lifecycle_locked(
            config,
            run_dir,
            preflight_result,
            run_record,
            repository_lock=repository_lock,
            agent_executor_factory=agent_executor_factory,
            final_patch_capture=final_patch_capture,
            report_publisher=report_publisher,
            verification_runner=verification_runner,
            workspace_inspector_factory=workspace_inspector_factory,
            evidence_store=evidence_store,
            handoff_evidence_store=handoff_evidence_store,
            clock=clock,
            run_ownership=run_ownership,
        )


def _resume_ticket_lifecycle_locked(
    config: AppConfig,
    run_dir: Path,
    preflight_result: PreflightResult,
    run_record: RunRecord,
    *,
    repository_lock: RepositoryRunLock,
    agent_executor_factory: PersistedAgentExecutorFactory,
    final_patch_capture: FinalPatchCapture,
    report_publisher: TerminalReportPublisher,
    verification_runner: VerificationProcessRunner,
    workspace_inspector_factory: WorkspaceInspectorFactory,
    evidence_store: GuardedEvidenceStore,
    handoff_evidence_store: HandoffEvidenceStore,
    clock: Callable[[], datetime] | None,
    run_ownership: RunOwnership,
) -> LifecycleResult:
    try:
        _require_owned_run(run_dir, run_ownership)
    except RunOwnershipError as error:
        return _ownership_failure_result(
            run_dir,
            run_record,
            preflight_result,
            LifecycleProgress(),
            error,
        )
    if run_record.state in TERMINAL_WORKFLOW_STATES:
        return _empty_result(run_dir, run_record, preflight_result)

    try:
        compatibility_problem = agent_executor_factory.compatibility_problem(
            run_record.resolved_policy
        )
        problem = compatibility_problem
        if problem is None:
            problem = resume_preflight_problem(
                config,
                run_dir,
                run_record,
                run_ownership=run_ownership,
            )
        if problem is None:
            problem = resume_problem(
                run_dir,
                run_record,
                run_ownership=run_ownership,
            )
        _require_owned_run(run_dir, run_ownership)
    except RunOwnershipError as error:
        return _ownership_failure_result(
            run_dir,
            run_record,
            preflight_result,
            LifecycleProgress(),
            error,
        )
    if problem is not None:
        run_record = _mark_human_required(
            run_dir,
            terminal_reason=problem,
            clock=clock,
            run_ownership=run_ownership,
        )
        _update_repository_lock(repository_lock, run_record)
        _publish_terminal_report(
            report_publisher,
            run_dir,
            run_record,
            run_ownership=run_ownership,
        )
        return _empty_result(run_dir, run_record, preflight_result)

    progress = LifecycleProgress()
    try:
        executors = agent_executor_factory.create_executors(run_record.resolved_policy)
        handlers = build_active_stage_handlers(
            config=config,
            executors=executors,
            final_patch_capture=final_patch_capture,
            verification_runner=verification_runner,
            workspace_inspector=workspace_inspector_factory.create(config.inspection),
            evidence_store=evidence_store,
            handoff_evidence_store=handoff_evidence_store,
        )
        return LifecycleController(
            handlers=handlers,
            repository_lock=repository_lock,
            report_publisher=report_publisher,
            progress=progress,
            clock=clock,
        ).drive_safely(
            run_dir,
            preflight_result,
            run_record,
            exception_prefix="Internal TicketAutomation exception during resume",
            run_ownership=run_ownership,
        )
    except ConfigError as error:
        run_record = _mark_human_required(
            run_dir,
            terminal_reason=str(error),
            clock=clock,
            run_ownership=run_ownership,
        )
        _update_repository_lock(repository_lock, run_record)
        _publish_terminal_report(
            report_publisher,
            run_dir,
            run_record,
            run_ownership=run_ownership,
        )
        return _empty_result(run_dir, run_record, preflight_result)
    except RunError as error:
        return _controller_failure_result(
            run_dir,
            preflight_result,
            repository_lock,
            progress,
            report_publisher,
            controller_error=str(error),
            clock=clock,
            run_record=run_record,
            run_ownership=run_ownership,
        )
    except Exception as error:  # noqa: BLE001 - terminal evidence must be persisted.
        return _controller_failure_result(
            run_dir,
            preflight_result,
            repository_lock,
            progress,
            report_publisher,
            controller_error=(
                "Internal TicketAutomation exception during resume: "
                f"{type(error).__name__}: {error}"
            ),
            clock=clock,
            run_record=run_record,
            run_ownership=run_ownership,
        )


def _drive_lifecycle(
    run_dir: Path,
    preflight_result: PreflightResult,
    run_record: RunRecord,
    *,
    handlers: Mapping[WorkflowState, StageHandler],
    progress: LifecycleProgress,
    repository_lock: RepositoryRunLock,
    report_publisher: TerminalReportPublisher,
    clock: Callable[[], datetime] | None,
    run_ownership: RunOwnership,
) -> LifecycleResult:
    while run_record.state not in TERMINAL_WORKFLOW_STATES:
        _require_owned_run(run_dir, run_ownership)
        _update_repository_lock(repository_lock, run_record)
        attempt = _start_stage_attempt(
            run_dir,
            run_record,
            clock=clock,
            run_ownership=run_ownership,
        )
        stage_attempt = (
            None
            if attempt is None
            else StageAttempt.from_record(attempt, run_ownership=run_ownership)
        )
        context = StageContext(
            run_dir,
            run_record,
            stage_attempt,
            clock,
            lambda active_attempt=attempt: _mark_attempt_process_started(
                active_attempt,
                run_ownership=run_ownership,
            ),
            run_ownership,
        )
        decision = dispatch_stage(context, handlers)
        if stage_attempt is not None:
            assert stage_attempt.artifact_layout is not None
            stage_attempt.artifact_layout.revalidate()
        _require_owned_run(run_dir, run_ownership)
        updated = _apply_stage_decision(run_record, decision, clock=clock)
        transition_persisted = False
        completion = decision.completion
        if completion is not None:
            if attempt is None:
                raise RunError(
                    "Executed stage decision has no controller-owned attempt."
                )
            reporting_evidence = completion.reporting_evidence
            if reporting_evidence is not None:
                _save_lifecycle_run(run_dir, updated, run_ownership)
                transition_persisted = True
                _require_owned_run(run_dir, run_ownership)
                write_stage_message_result(
                    run_dir,
                    attempt,
                    status=reporting_evidence.status,
                    message=reporting_evidence.message,
                )
            complete_stage_attempt(
                run_dir,
                stage_attempt,
                stage_outcome=completion.outcome,
                after_workspace_fingerprint=completion.after_workspace_fingerprint,
                process_started=completion.process_started,
                metadata=AttemptMetadata(controller_message=completion.message),
                clock=clock,
                run_ownership=run_ownership,
            )
        if not transition_persisted:
            _save_lifecycle_run(run_dir, updated, run_ownership)
        run_record = updated
        _update_repository_lock(repository_lock, run_record)
        progress.record(decision.result, run_record=run_record)

    report_result = _publish_terminal_report(
        report_publisher,
        run_dir,
        run_record,
        run_ownership=run_ownership,
    )
    _update_repository_lock(repository_lock, run_record)
    return LifecycleResult(
        run_dir=run_dir,
        run_record=run_record,
        preflight_result=preflight_result,
        implementation_result=progress.implementation_result,
        verification_results=tuple(progress.verification_results),
        review_results=tuple(progress.review_results),
        correction_results=tuple(progress.correction_results),
        report_result=report_result,
    )


def _drive_lifecycle_safely(
    run_dir: Path,
    preflight_result: PreflightResult,
    run_record: RunRecord,
    *,
    handlers: Mapping[WorkflowState, StageHandler],
    progress: LifecycleProgress,
    repository_lock: RepositoryRunLock,
    report_publisher: TerminalReportPublisher,
    exception_prefix: str,
    clock: Callable[[], datetime] | None,
    run_ownership: RunOwnership,
) -> LifecycleResult:
    try:
        return _drive_lifecycle(
            run_dir,
            preflight_result,
            run_record,
            handlers=handlers,
            progress=progress,
            repository_lock=repository_lock,
            report_publisher=report_publisher,
            clock=clock,
            run_ownership=run_ownership,
        )
    except RunOwnershipError as error:
        return _ownership_failure_result(
            run_dir,
            run_record,
            preflight_result,
            progress,
            error,
        )
    except RunError as error:
        controller_error = str(error)
        repository_uncertain = False
    except InspectionFailure as error:
        controller_error = str(error)
        repository_uncertain = True
    except Exception as error:  # noqa: BLE001 - terminal evidence must be persisted.
        controller_error = f"{exception_prefix}: {type(error).__name__}: {error}"
        repository_uncertain = False
    return _controller_failure_result(
        run_dir,
        preflight_result,
        repository_lock,
        progress,
        report_publisher,
        controller_error=controller_error,
        clock=clock,
        run_record=run_record,
        run_ownership=run_ownership,
        repository_uncertain=repository_uncertain,
    )


def _apply_stage_decision(
    run_record: RunRecord,
    decision: StageDecision,
    *,
    clock: Callable[[], datetime] | None = None,
) -> RunRecord:
    """Validate a handler request through the domain transition API."""

    if decision.source_state is not run_record.state:
        raise RunError("Stage decision source state does not match the run record.")

    stop_reason = (
        None if decision.terminal_stop is None else decision.terminal_stop.reason
    )
    return run_record.transition_to(
        decision.requested_state,
        updated_timestamp=timestamp_now(clock),
        current_correction_round=decision.current_correction_round,
        current_review_round=decision.current_review_round,
        terminal_reason=None if stop_reason is None else stop_reason.message,
        stop_reason=stop_reason,
    )


def _start_stage_attempt(
    run_dir: Path,
    run_record: RunRecord,
    *,
    clock: Callable[[], datetime] | None,
    run_ownership: RunOwnership | None,
) -> AttemptRecord | None:
    phase = phase_for_active_state(run_record.state)
    if phase is None:
        return None
    before_fingerprint = None
    if run_record.state in {
        WorkflowState.PREPARING,
        WorkflowState.VERIFYING,
        WorkflowState.REVIEWING,
        WorkflowState.REPORTING,
    }:
        try:
            before_fingerprint = WorkspaceSnapshot.capture(
                GitRepository(
                    Path(run_record.target_repository_path),
                    policy=run_record.resolved_policy.inspection,
                )
            ).fingerprint
        except InspectionFailure:
            raise
        except (OSError, RuntimeError, ValueError):
            pass
    return start_attempt(
        run_dir,
        phase=phase,
        before_workspace_fingerprint=before_fingerprint,
        clock=clock,
        run_ownership=run_ownership,
    )


def _mark_attempt_process_started(
    attempt: AttemptRecord | None,
    *,
    run_ownership: RunOwnership | None,
) -> None:
    if attempt is None:
        raise RunError("A state without an attempt cannot start a process.")
    update_attempt(
        attempt,
        process_started=True,
        run_ownership=run_ownership,
    )


def _controller_failure_result(
    run_dir: Path,
    preflight_result: PreflightResult,
    repository_lock: RepositoryRunLock,
    progress: LifecycleProgress,
    report_publisher: TerminalReportPublisher,
    *,
    controller_error: str,
    clock: Callable[[], datetime] | None,
    run_record: RunRecord,
    run_ownership: RunOwnership | None,
    repository_uncertain: bool = False,
) -> LifecycleResult:
    try:
        _require_owned_run(run_dir, run_ownership)
        run_record = _mark_controller_exception(
            run_dir,
            controller_error=controller_error,
            clock=clock,
            run_ownership=run_ownership,
            repository_uncertain=repository_uncertain,
        )
    except RunOwnershipError as error:
        return _ownership_failure_result(
            run_dir,
            run_record,
            preflight_result,
            progress,
            error,
        )
    _update_repository_lock(repository_lock, run_record)
    if repository_uncertain:
        _publish_minimal_terminal_report(
            report_publisher,
            run_dir,
            run_record,
            run_ownership=run_ownership,
        )
    else:
        _publish_terminal_report(
            report_publisher,
            run_dir,
            run_record,
            run_ownership=run_ownership,
        )
    return LifecycleResult(
        run_dir=run_dir,
        run_record=run_record,
        preflight_result=preflight_result,
        implementation_result=progress.implementation_result,
        verification_results=tuple(progress.verification_results),
        review_results=tuple(progress.review_results),
        correction_results=tuple(progress.correction_results),
        report_result=None,
        controller_error=controller_error,
    )


def _empty_result(
    run_dir: Path,
    run_record: RunRecord,
    preflight_result: PreflightResult,
) -> LifecycleResult:
    return LifecycleResult(
        run_dir=run_dir,
        run_record=run_record,
        preflight_result=preflight_result,
        implementation_result=None,
        verification_results=(),
        review_results=(),
        correction_results=(),
    )


def _publish_terminal_report(
    publisher: TerminalReportPublisher,
    run_dir: Path,
    run_record: RunRecord,
    *,
    run_ownership: RunOwnership | None = None,
) -> ReportPublication | None:
    """Keep terminal report I/O best-effort and exactly once per controller exit."""

    try:
        _require_owned_run(run_dir, run_ownership)
        return publisher.publish(
            run_dir,
            run_record,
            run_ownership=run_ownership,
        )
    except RunOwnershipError:
        raise
    except Exception:  # noqa: BLE001 - presentation cannot mask terminal state.
        return None


def _publish_minimal_terminal_report(
    publisher: TerminalReportPublisher,
    run_dir: Path,
    run_record: RunRecord,
    *,
    run_ownership: RunOwnership | None,
) -> None:
    publish = getattr(publisher, "publish_minimal", None)
    if publish is None:
        return
    try:
        _require_owned_run(run_dir, run_ownership)
        publish(run_dir, run_record, run_ownership=run_ownership)
    except RunOwnershipError:
        raise
    except Exception:  # noqa: BLE001 - reporting cannot mask terminal state.
        return


def _mark_controller_exception(
    run_dir: Path,
    *,
    controller_error: str,
    clock: Callable[[], datetime] | None,
    run_ownership: RunOwnership | None,
    repository_uncertain: bool = False,
) -> RunRecord:
    run_record = (
        load_run_record(run_dir / RUN_RECORD_FILE)
        if run_ownership is None
        else load_run_record_for_owner(run_ownership)
    )
    if run_record.state in TERMINAL_WORKFLOW_STATES:
        return run_record
    stop = classify_unexpected_controller_failure(
        run_dir,
        run_record,
        message=controller_error,
        repository_uncertain=repository_uncertain,
    )
    return _mark_terminal_stop(
        run_dir,
        stop=stop,
        clock=clock,
        run_ownership=run_ownership,
    )


def _mark_terminal_stop(
    run_dir: Path,
    *,
    stop: TerminalStop,
    clock: Callable[[], datetime] | None,
    run_ownership: RunOwnership | None = None,
) -> RunRecord:
    record_path = run_dir / RUN_RECORD_FILE
    run_record = (
        load_run_record(record_path)
        if run_ownership is None
        else load_run_record_for_owner(run_ownership)
    )
    updated = run_record.transition_to(
        stop.state,
        updated_timestamp=timestamp_now(clock),
        terminal_reason=stop.reason.message,
        stop_reason=stop.reason,
    )
    if run_ownership is None:
        save_run_record(updated, record_path)
    else:
        save_owned_run_record(run_ownership, updated)
    return updated


def _mark_human_required(
    run_dir: Path,
    *,
    terminal_reason: str,
    clock: Callable[[], datetime] | None,
    category: StopCategory = StopCategory.HUMAN_JUDGMENT_REQUIRED,
    run_ownership: RunOwnership | None = None,
) -> RunRecord:
    return _mark_terminal_stop(
        run_dir,
        stop=TerminalStop(
            state=WorkflowState.HUMAN_REQUIRED,
            reason=StopReason(
                category=category,
                message=terminal_reason,
                retryable=False,
            ),
        ),
        clock=clock,
        run_ownership=run_ownership,
    )


def _controller_run_ownership(
    run_dir: Path,
    run_record: RunRecord,
    run_ownership: RunOwnership | None,
) -> RunOwnership:
    ownership = (
        RunOwnership.acquire(run_dir.parent, run_record.run_id)
        if run_ownership is None
        else run_ownership
    )
    ownership.validate_run_path(run_dir)
    return ownership


def _require_owned_run(
    run_dir: Path,
    run_ownership: RunOwnership | None,
) -> Path:
    if run_ownership is None:
        return run_dir
    return run_ownership.validate_run_path(run_dir)


def _save_lifecycle_run(
    run_dir: Path,
    run_record: RunRecord,
    run_ownership: RunOwnership | None,
) -> None:
    if run_ownership is None:
        save_run_record(run_record, run_dir / RUN_RECORD_FILE)
        return
    _require_owned_run(run_dir, run_ownership)
    save_owned_run_record(run_ownership, run_record)


def _ownership_failure_result(
    run_dir: Path,
    run_record: RunRecord,
    preflight_result: PreflightResult,
    progress: LifecycleProgress,
    error: RunOwnershipError,
) -> LifecycleResult:
    message = (
        "Run directory ownership was lost. Lifecycle persistence and reporting "
        f"were stopped without writing through the untrusted path: {error}"
    )
    return LifecycleResult(
        run_dir=run_dir,
        run_record=run_record,
        preflight_result=preflight_result,
        implementation_result=progress.implementation_result,
        verification_results=tuple(progress.verification_results),
        review_results=tuple(progress.review_results),
        correction_results=tuple(progress.correction_results),
        report_result=None,
        safety_violations=(
            LifecycleSafetyViolation(
                name="run-directory-ownership",
                expected="the selected direct, non-linked child of the runs root",
                actual=str(error),
                message=message,
            ),
        ),
        controller_error=message,
    )


def _update_repository_lock(
    repository_lock: RepositoryRunLock,
    run_record: RunRecord,
) -> None:
    repository_lock.update(
        run_id=run_record.run_id,
        current_state=run_record.state.value,
        target_repository_path=run_record.target_repository_path,
    )


__all__ = [
    "LifecycleController",
    "LifecycleResult",
    "LifecycleSafetyViolation",
    "resume_ticket_lifecycle",
    "run_ticket_lifecycle",
]
