from __future__ import annotations

import json
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import ticket_automation.attempts as attempts_module
import ticket_automation.review as review_module
from tests.helpers import (
    completed_codex_process_result,
    create_git_repo,
    create_trusted_prepared_run,
    make_agent_executor,
    make_config,
    run_test_stage,
)
from ticket_automation.application.agent_execution import (
    AgentExecution,
    AgentExecutionStatus,
    AgentFailureCategory,
    InvocationStart,
    ProviderId,
)
from ticket_automation.attempts import latest_attempt
from ticket_automation.implementation import run_implementation_stage
from ticket_automation.models import (
    AttemptPhase,
    AttemptStatus,
    StageOutcome,
    WorkflowState,
)
from ticket_automation.review import run_review_stage
from ticket_automation.runs import save_run_record
from ticket_automation.verification import (
    VerificationProcessResult,
    run_verification_stage,
)


def fixed_clock() -> datetime:
    return datetime(2026, 9, 14, 10, 15, tzinfo=UTC)


class CompletingCodexRunner:
    def run(self, command, *, stdin, timeout_seconds, on_process_start=None):
        del stdin
        if on_process_start is not None:
            on_process_start()
        if command.argv[command.argv.index("--sandbox") + 1] == "read-only":
            result = {"verdict": "PASS", "summary": "passed", "findings": []}
        else:
            command.cwd.joinpath("implemented.txt").write_text(
                "done\n", encoding="utf-8"
            )
            result = {
                "status": "COMPLETED",
                "summary": "implemented",
                "tests_run": [],
                "assumptions": [],
                "known_issues": [],
            }
        Path(command.argv[command.argv.index("--output-last-message") + 1]).write_text(
            json.dumps(result),
            encoding="utf-8",
        )
        return completed_codex_process_result(
            result,
            timeout_seconds=timeout_seconds or 60,
        )


class PassingVerificationRunner:
    def run(self, command, *, timeout_seconds):
        del command, timeout_seconds
        return VerificationProcessResult(returncode=0, stdout="", stderr="")


def test_review_prompt_requires_requirement_to_evidence_traceability(
    tmp_path: Path,
) -> None:
    repository = create_git_repo(tmp_path / "target")
    config = make_config(repository)
    ticket = tmp_path / "TA-ARCH-009.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")
    snapshot = create_trusted_prepared_run(
        config,
        ticket,
        runs_dir=tmp_path / "runs",
        clock=fixed_clock,
    )

    prompt = review_module._render_review_prompt(
        ticket_text="# Ticket\n",
        run_record=snapshot.run_record,
        current_branch="main",
        verification_results="{}",
        implementation_summary="implemented",
    )

    assert "## Evidence-Based Requirement Review" in prompt
    assert "trace every testable ticket requirement and acceptance" in prompt
    normalized_prompt = " ".join(prompt.split())
    assert "trusted or internal direct construction" in normalized_prompt
    assert "leaves input data and observable state unchanged" in normalized_prompt
    assert "supported provenance-assembly boundary" in normalized_prompt


def test_review_snapshot_failure_is_recorded_as_human_required(
    tmp_path: Path,
    monkeypatch,
) -> None:
    repository = create_git_repo(tmp_path / "target")
    config = make_config(repository)
    ticket = tmp_path / "TA-ARCH-009.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")
    snapshot = create_trusted_prepared_run(
        config,
        ticket,
        runs_dir=tmp_path / "runs",
        clock=fixed_clock,
    )
    implementing = snapshot.run_record.transition_to(
        WorkflowState.IMPLEMENTING,
        updated_timestamp="2026-09-14T10:16:00Z",
    )
    save_run_record(implementing, snapshot.run_dir / "run.json")
    implementation = run_test_stage(
        run_implementation_stage,
        AttemptPhase.IMPLEMENTING,
        config,
        snapshot.run_dir,
        agent_executor=make_agent_executor(
            config, process_runner=CompletingCodexRunner()
        ),
        clock=fixed_clock,
    )
    verifying = implementation.run_record.transition_to(
        WorkflowState.VERIFYING,
        updated_timestamp="2026-09-14T10:17:00Z",
    )
    save_run_record(verifying, snapshot.run_dir / "run.json")
    verification = run_test_stage(
        run_verification_stage,
        AttemptPhase.VERIFYING,
        config,
        snapshot.run_dir,
        process_runner=PassingVerificationRunner(),
        clock=fixed_clock,
    )
    reviewing = verification.run_record.transition_to(
        WorkflowState.REVIEWING,
        updated_timestamp="2026-09-14T10:18:00Z",
    )
    save_run_record(reviewing, snapshot.run_dir / "run.json")

    def fail_capture(repository, *, budget=None, policy=None):
        del repository, budget, policy
        raise OSError("snapshot unavailable")

    monkeypatch.setattr(
        review_module.WorkspaceSnapshot,
        "capture",
        staticmethod(fail_capture),
    )
    result = run_review_stage(
        config,
        snapshot.run_dir,
        agent_executor=make_agent_executor(config),
        clock=fixed_clock,
    )

    attempt = latest_attempt(snapshot.run_dir, phases=(AttemptPhase.REVIEWING,))
    assert result.outcome is StageOutcome.HUMAN_REQUIRED
    assert attempt is not None
    assert attempt.process_started is False
    assert attempt.status is AttemptStatus.HUMAN_REQUIRED


def test_invalid_review_result_without_provider_artifacts_requires_human(
    tmp_path: Path,
) -> None:
    repository = create_git_repo(tmp_path / "target")
    config = make_config(repository)
    ticket = tmp_path / "TA-ARCH-009.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")
    snapshot = create_trusted_prepared_run(
        config,
        ticket,
        runs_dir=tmp_path / "runs",
        clock=fixed_clock,
    )
    implementing = snapshot.run_record.transition_to(
        WorkflowState.IMPLEMENTING,
        updated_timestamp="2026-09-14T10:16:00Z",
    )
    save_run_record(implementing, snapshot.run_dir / "run.json")
    implementation = run_test_stage(
        run_implementation_stage,
        AttemptPhase.IMPLEMENTING,
        config,
        snapshot.run_dir,
        agent_executor=make_agent_executor(
            config, process_runner=CompletingCodexRunner()
        ),
        clock=fixed_clock,
    )
    verifying = implementation.run_record.transition_to(
        WorkflowState.VERIFYING,
        updated_timestamp="2026-09-14T10:17:00Z",
    )
    save_run_record(verifying, snapshot.run_dir / "run.json")
    verification = run_test_stage(
        run_verification_stage,
        AttemptPhase.VERIFYING,
        config,
        snapshot.run_dir,
        process_runner=PassingVerificationRunner(),
        clock=fixed_clock,
    )
    reviewing = verification.run_record.transition_to(
        WorkflowState.REVIEWING,
        updated_timestamp="2026-09-14T10:18:00Z",
    )
    save_run_record(reviewing, snapshot.run_dir / "run.json")

    observed_started_before_return = False

    class InvalidResultExecutor:
        def execute(self, request, *, on_invocation_start=None):
            nonlocal observed_started_before_return
            if on_invocation_start is not None:
                on_invocation_start()
            active = latest_attempt(
                request.artifact_layout.run_root,
                phases=(AttemptPhase.REVIEWING,),
            )
            assert active is not None
            assert active.status is AttemptStatus.STARTED
            assert active.process_started is True
            observed_started_before_return = True
            now = fixed_clock()
            return AgentExecution(
                provider_id=ProviderId("test-provider"),
                task_kind=request.task_kind,
                status=AgentExecutionStatus.FAILED,
                invocation_start=InvocationStart.STARTED,
                started_at=now,
                ended_at=now,
                duration_seconds=0,
                failure_category=AgentFailureCategory.INVALID_RESULT,
                failure_message="Invalid review result.",
            )

    result = run_test_stage(
        run_review_stage,
        AttemptPhase.REVIEWING,
        config,
        snapshot.run_dir,
        agent_executor=InvalidResultExecutor(),
        clock=fixed_clock,
    )

    attempt = latest_attempt(snapshot.run_dir, phases=(AttemptPhase.REVIEWING,))
    assert result.outcome is StageOutcome.HUMAN_REQUIRED
    assert result.controller_message == "Invalid review result."
    assert result.processing_error == "Invalid review result."
    assert observed_started_before_return is True
    assert attempt is not None
    assert attempt.process_started is True
    assert attempt.status is AttemptStatus.HUMAN_REQUIRED


def test_delayed_review_start_writer_cannot_replace_finalized_attempt(
    tmp_path: Path,
    monkeypatch,
) -> None:
    repository = create_git_repo(tmp_path / "target")
    config = make_config(repository)
    ticket = tmp_path / "TA-ARCH-009.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")
    snapshot = create_trusted_prepared_run(
        config,
        ticket,
        runs_dir=tmp_path / "runs",
        clock=fixed_clock,
    )
    implementing = snapshot.run_record.transition_to(
        WorkflowState.IMPLEMENTING,
        updated_timestamp="2026-09-14T10:16:00Z",
    )
    save_run_record(implementing, snapshot.run_dir / "run.json")
    implementation = run_test_stage(
        run_implementation_stage,
        AttemptPhase.IMPLEMENTING,
        config,
        snapshot.run_dir,
        agent_executor=make_agent_executor(
            config, process_runner=CompletingCodexRunner()
        ),
        clock=fixed_clock,
    )
    verifying = implementation.run_record.transition_to(
        WorkflowState.VERIFYING,
        updated_timestamp="2026-09-14T10:17:00Z",
    )
    save_run_record(verifying, snapshot.run_dir / "run.json")
    verification = run_test_stage(
        run_verification_stage,
        AttemptPhase.VERIFYING,
        config,
        snapshot.run_dir,
        process_runner=PassingVerificationRunner(),
        clock=fixed_clock,
    )
    reviewing = verification.run_record.transition_to(
        WorkflowState.REVIEWING,
        updated_timestamp="2026-09-14T10:18:00Z",
    )
    save_run_record(reviewing, snapshot.run_dir / "run.json")

    recorder_entered = threading.Event()
    release_recorder = threading.Event()
    recorder_timeout_seconds = 20
    recorder_errors: list[BaseException] = []
    notifications: list[Path] = []
    real_atomic_write_json = attempts_module.atomic_write_json

    def delayed_atomic_write_json(path, value, **kwargs) -> None:
        if (
            threading.current_thread().name == "delayed-review-start"
            and value.get("process_started") is True
        ):
            notifications.append(Path(path))
            recorder_entered.set()
            release_recorder.wait(timeout=recorder_timeout_seconds)
        real_atomic_write_json(path, value, **kwargs)

    monkeypatch.setattr(
        attempts_module,
        "atomic_write_json",
        delayed_atomic_write_json,
    )

    class DelayedReviewExecutor:
        observer_thread: threading.Thread | None = None

        def execute(self, request, *, on_invocation_start=None):
            assert on_invocation_start is not None

            def notify() -> None:
                try:
                    on_invocation_start()
                except BaseException as error:  # noqa: BLE001 - test observation
                    recorder_errors.append(error)

            self.observer_thread = threading.Thread(
                target=notify,
                name="delayed-review-start",
            )
            self.observer_thread.start()
            assert recorder_entered.wait(timeout=2)
            now = fixed_clock()
            return AgentExecution(
                provider_id=ProviderId("test-provider"),
                task_kind=request.task_kind,
                status=AgentExecutionStatus.FAILED,
                invocation_start=InvocationStart.STARTED,
                started_at=now,
                ended_at=now,
                duration_seconds=0,
                failure_category=AgentFailureCategory.INVOCATION_CLEANUP_UNCERTAIN,
                failure_message="Review cleanup could not be confirmed.",
            )

    executor = DelayedReviewExecutor()
    started = time.monotonic()
    result = run_review_stage(
        config,
        snapshot.run_dir,
        agent_executor=executor,
        clock=fixed_clock,
    )
    assert time.monotonic() - started < recorder_timeout_seconds
    assert result.outcome is StageOutcome.HUMAN_REQUIRED
    attempt = latest_attempt(snapshot.run_dir, phases=(AttemptPhase.REVIEWING,))
    assert attempt is not None
    assert attempt.status is AttemptStatus.HUMAN_REQUIRED
    finalized = (attempt.artifact_directory / "attempt.json").read_bytes()

    release_recorder.set()
    assert executor.observer_thread is not None
    executor.observer_thread.join(timeout=2)

    assert not executor.observer_thread.is_alive()
    assert len(notifications) == 1
    assert recorder_errors
    assert (attempt.artifact_directory / "attempt.json").read_bytes() == finalized
    persisted = latest_attempt(snapshot.run_dir, phases=(AttemptPhase.REVIEWING,))
    assert persisted is not None
    assert persisted.status is AttemptStatus.HUMAN_REQUIRED
