from __future__ import annotations

import hashlib
import json
import sys
import threading
from pathlib import Path

import pytest

from tests.helpers import (
    create_git_repo,
    create_trusted_prepared_run,
    make_config,
    make_run_dependencies,
    run_test_stage,
    run_ticket_lifecycle,
)
from tests.lifecycle_characterization_fixtures import TickingClock
from tests.test_prompt_rendering import _recording_executor
from ticket_automation.application.agent_execution import AgentTaskKind
from ticket_automation.attempts import attempt_result_path, latest_attempt
from ticket_automation.config import VerificationCommand, VerificationOutputSettings
from ticket_automation.infrastructure.verification import SubprocessVerificationRunner
from ticket_automation.models import (
    AttemptPhase,
    StageOutcome,
    VerificationStatus,
    WorkflowState,
)
from ticket_automation.process_supervision import (
    OwnedProcessResult,
    ProcessCleanupEvidence,
)
from ticket_automation.runs import save_run_record
from ticket_automation.verification import (
    VerificationErrorKind,
    VerificationProcessCommand,
    run_verification_stage,
)
from ticket_automation.verification_capture import (
    OutputLimitReason,
    VerificationCaptureSession,
    VerificationRoundOutputBudget,
)
from ticket_automation.verification_evidence import (
    VerificationPresentationBudgetError,
    read_verification_result_text,
)

_GENERATE_OUTPUT = r"""
import os
import sys
import threading

size = int(sys.argv[1])
mode = sys.argv[2]

if mode == "invalid":
    os.write(1, b"head-\xe2")
    os.write(1, b"\x82\xac-\xff-tail")
    os.write(2, b"err-\xf0")
    os.write(2, b"\x9f\x92\xa9-\xfe-end")
else:
    def emit(fd, value):
        remaining = size
        while remaining:
            chunk_size = min(4096, remaining)
            os.write(fd, value * chunk_size)
            remaining -= chunk_size

    workers = (
        threading.Thread(target=emit, args=(1, b"O")),
        threading.Thread(target=emit, args=(2, b"E")),
    )
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
"""

_FAIL_NEAR_EOF_UNTIL_CORRECTED = r"""
import pathlib
import sys

implemented = any(pathlib.Path(".").glob("context-*.txt"))
if implemented and not pathlib.Path("corrected.txt").exists():
    sys.stderr.write("diagnostic-" * 4096)
    sys.stderr.write("\nFINAL_ERROR_NEAR_EOF\n")
    raise SystemExit(7)
print("verification passed")
"""


def _command(size: int, mode: str = "generated") -> tuple[str, ...]:
    return (sys.executable, "-c", _GENERATE_OUTPUT, str(size), mode)


def _capture(
    tmp_path: Path,
    *,
    size: int,
    policy: VerificationOutputSettings,
    mode: str = "generated",
):
    budget = VerificationRoundOutputBudget(policy)
    session = VerificationCaptureSession(
        directory=tmp_path,
        ordinal=1,
        policy=policy,
        round_budget=budget,
    )
    result = SubprocessVerificationRunner().run(
        VerificationProcessCommand(_command(size, mode), tmp_path, session),
        timeout_seconds=10,
    )
    return result, session, budget


def test_real_child_drains_concurrent_long_streams_with_exact_bounded_artifacts(
    tmp_path: Path,
) -> None:
    size = 256 * 1024
    policy = VerificationOutputSettings(
        max_bytes_per_command=2 * size,
        max_bytes_per_round=2 * size,
        excerpt_bytes_per_stream=257,
        review_summary_max_bytes=4096,
    )

    result, session, budget = _capture(tmp_path, size=size, policy=policy)

    assert result.returncode == 0
    assert session.limit_reason is None
    assert budget.retained_bytes == 2 * size
    for stream_name, byte in (("stdout", b"O"), ("stderr", b"E")):
        capture = getattr(result, f"{stream_name}_capture")
        assert capture is not None
        raw = tmp_path.joinpath(capture.path)
        assert raw.stat().st_size == size
        assert hashlib.sha256(raw.read_bytes()).hexdigest() == capture.sha256
        assert capture.observed_bytes == size
        assert capture.raw_complete is True
        assert capture.raw_truncated is False
        assert capture.excerpt_truncated is True
        assert len(capture.excerpt.encode("utf-8")) <= 257
        assert raw.read_bytes()[:1] == byte
    assert not any(
        thread.is_alive() and thread.name.startswith("owned-process-")
        for thread in threading.enumerate()
    )


def test_invalid_and_split_utf8_preserves_raw_bytes_and_valid_display(
    tmp_path: Path,
) -> None:
    policy = VerificationOutputSettings(
        max_bytes_per_command=1024,
        max_bytes_per_round=1024,
        excerpt_bytes_per_stream=64,
        review_summary_max_bytes=4096,
    )

    result, _, _ = _capture(tmp_path, size=0, policy=policy, mode="invalid")

    stdout = b"head-\xe2\x82\xac-\xff-tail"
    stderr = b"err-\xf0\x9f\x92\xa9-\xfe-end"
    assert tmp_path.joinpath("command-001.stdout.log").read_bytes() == stdout
    assert tmp_path.joinpath("command-001.stderr.log").read_bytes() == stderr
    assert result.stdout_capture is not None
    assert result.stderr_capture is not None
    assert "head-€-�-tail" == result.stdout_capture.excerpt
    assert "err-💩-�-end" == result.stderr_capture.excerpt


@pytest.mark.parametrize(("extra", "limited"), [(0, False), (1, True)])
def test_command_output_limit_allows_exact_boundary_and_stops_on_first_excess(
    tmp_path: Path,
    extra: int,
    limited: bool,
) -> None:
    per_stream = 512
    limit = per_stream * 2
    policy = VerificationOutputSettings(
        max_bytes_per_command=limit,
        max_bytes_per_round=limit,
        excerpt_bytes_per_stream=128,
        review_summary_max_bytes=4096,
    )

    result, session, budget = _capture(
        tmp_path,
        size=per_stream + extra,
        policy=policy,
    )

    assert budget.retained_bytes == limit
    if not limited:
        assert result.returncode == 0
        assert session.limit_reason is None
        assert result.stdout_capture is not None and result.stdout_capture.raw_complete
        assert result.stderr_capture is not None and result.stderr_capture.raw_complete
    else:
        assert session.limit_reason is OutputLimitReason.COMMAND
        captures = (result.stdout_capture, result.stderr_capture)
        assert all(capture is not None for capture in captures)
        assert sum(capture.retained_bytes for capture in captures if capture) == limit
        assert any(
            capture.observed_bytes > capture.retained_bytes
            for capture in captures
            if capture
        )
        assert all(capture.raw_truncated for capture in captures if capture)


def test_round_limit_stops_later_gates_and_persists_typed_infrastructure_error(
    tmp_path: Path,
) -> None:
    repository = create_git_repo(tmp_path / "target")
    marker = repository / "later-gate-ran"
    commands = (
        VerificationCommand("first", _command(400), 10),
        VerificationCommand("second", _command(400), 10),
        VerificationCommand(
            "later",
            (
                sys.executable,
                "-c",
                "import pathlib,sys; pathlib.Path(sys.argv[1]).write_text('ran')",
                str(marker),
            ),
            10,
        ),
    )
    output = VerificationOutputSettings(
        max_bytes_per_command=1024,
        max_bytes_per_round=1200,
        excerpt_bytes_per_stream=128,
        review_summary_max_bytes=8192,
    )
    config = make_config(
        repository,
        verification_commands=commands,
        verification_output=output,
    )
    ticket = tmp_path / "TA-REVIEW-F08.md"
    ticket.write_text("# F08\n", encoding="utf-8")
    snapshot = create_trusted_prepared_run(config, ticket, runs_dir=tmp_path / "runs")
    implementing = snapshot.run_record.transition_to(
        WorkflowState.IMPLEMENTING,
        updated_timestamp="2026-10-16T10:00:00Z",
    )
    save_run_record(
        implementing.transition_to(
            WorkflowState.VERIFYING,
            updated_timestamp="2026-10-16T10:01:00Z",
        ),
        snapshot.run_dir / "run.json",
    )

    result = run_test_stage(
        run_verification_stage,
        AttemptPhase.VERIFYING,
        config,
        snapshot.run_dir,
        process_runner=SubprocessVerificationRunner(),
    )

    first, second, later = result.round_result.commands
    assert result.outcome is StageOutcome.HUMAN_REQUIRED
    assert first.status is VerificationStatus.PASS
    assert second.error_kind is VerificationErrorKind.ROUND_OUTPUT_LIMIT_EXCEEDED
    assert second.limit_reason is OutputLimitReason.ROUND
    assert later.error_kind is VerificationErrorKind.NOT_RUN_AFTER_INFRASTRUCTURE_ERROR
    assert later.process_started is False
    assert not marker.exists()
    captures = [
        capture
        for command in (first, second)
        for capture in (command.stdout_capture, command.stderr_capture)
        if capture is not None
    ]
    assert sum(capture.retained_bytes for capture in captures) == 1200


def test_output_limit_wins_over_an_eventual_zero_exit(tmp_path: Path) -> None:
    def zero_exit_supervisor(
        argv,
        *,
        cwd,
        timeout_seconds,
        stdout_sink,
        stderr_sink,
    ):
        del argv, cwd, timeout_seconds, stderr_sink
        assert stdout_sink(b"a" * 64)
        assert not stdout_sink(b"b")
        return OwnedProcessResult(
            returncode=0,
            stdout=b"",
            stderr=b"",
            timed_out=False,
            process_started=True,
            cleanup=ProcessCleanupEvidence(
                outcome="completed",
                method="test-owned",
                tree_termination_confirmed=True,
                output_drained=True,
                duration_seconds=0.0,
            ),
            output_stopped=True,
        )

    repository = create_git_repo(tmp_path / "target")
    output = VerificationOutputSettings(
        max_bytes_per_command=64,
        max_bytes_per_round=64,
        excerpt_bytes_per_stream=32,
        review_summary_max_bytes=4096,
    )
    config = make_config(
        repository,
        verification_commands=(
            VerificationCommand(
                "zero-after-excess", (sys.executable, "-c", "pass"), 10
            ),
        ),
        verification_output=output,
    )
    ticket = tmp_path / "TA-REVIEW-F08.md"
    ticket.write_text("# F08 zero exit\n", encoding="utf-8")
    snapshot = create_trusted_prepared_run(config, ticket, runs_dir=tmp_path / "runs")
    implementing = snapshot.run_record.transition_to(
        WorkflowState.IMPLEMENTING,
        updated_timestamp="2026-10-16T10:00:00Z",
    )
    save_run_record(
        implementing.transition_to(
            WorkflowState.VERIFYING,
            updated_timestamp="2026-10-16T10:01:00Z",
        ),
        snapshot.run_dir / "run.json",
    )

    result = run_test_stage(
        run_verification_stage,
        AttemptPhase.VERIFYING,
        config,
        snapshot.run_dir,
        process_runner=SubprocessVerificationRunner(supervisor=zero_exit_supervisor),
    )

    gate = result.round_result.commands[0]
    assert result.outcome is StageOutcome.HUMAN_REQUIRED
    assert gate.exit_code == 0
    assert gate.status is VerificationStatus.ERROR
    assert gate.error_kind is VerificationErrorKind.COMMAND_OUTPUT_LIMIT_EXCEEDED


def test_evidence_rejects_tampered_excerpt_and_too_small_summary_before_rendering(
    tmp_path: Path,
) -> None:
    repository = create_git_repo(tmp_path / "target")
    output = VerificationOutputSettings(
        max_bytes_per_command=4096,
        max_bytes_per_round=4096,
        excerpt_bytes_per_stream=128,
        review_summary_max_bytes=4096,
    )
    config = make_config(
        repository,
        verification_commands=(VerificationCommand("gate", _command(200), 10),),
        verification_output=output,
    )
    ticket = tmp_path / "TA-REVIEW-F08.md"
    ticket.write_text("# F08\n", encoding="utf-8")
    snapshot = create_trusted_prepared_run(config, ticket, runs_dir=tmp_path / "runs")
    implementing = snapshot.run_record.transition_to(
        WorkflowState.IMPLEMENTING,
        updated_timestamp="2026-10-16T10:00:00Z",
    )
    save_run_record(
        implementing.transition_to(
            WorkflowState.VERIFYING,
            updated_timestamp="2026-10-16T10:01:00Z",
        ),
        snapshot.run_dir / "run.json",
    )
    result = run_test_stage(
        run_verification_stage,
        AttemptPhase.VERIFYING,
        config,
        snapshot.run_dir,
        process_runner=SubprocessVerificationRunner(),
    )
    assert result.outcome is StageOutcome.COMPLETED
    attempt = latest_attempt(snapshot.run_dir, phases=(AttemptPhase.VERIFYING,))
    assert attempt is not None and attempt.result_path is not None
    result_path = attempt_result_path(snapshot.run_dir, attempt)

    with pytest.raises(VerificationPresentationBudgetError, match="essential metadata"):
        read_verification_result_text(
            snapshot.run_dir,
            attempt,
            expected_statuses=frozenset({VerificationStatus.PASS}),
            max_bytes=32,
            expected_output_policy=output,
        )

    payload = json.loads(result_path.read_text(encoding="utf-8"))
    payload["commands"][0]["stdout"]["excerpt"] = "forged review evidence"
    result_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="excerpt is inconsistent"):
        read_verification_result_text(
            snapshot.run_dir,
            attempt,
            expected_statuses=frozenset({VerificationStatus.PASS}),
            max_bytes=4096,
            expected_output_policy=output,
        )


def test_existing_run_uses_snapshotted_output_limits_after_local_policy_edit(
    tmp_path: Path,
) -> None:
    class TextRunner:
        def run(self, command, *, timeout_seconds):
            del command, timeout_seconds
            from ticket_automation.verification import VerificationProcessResult

            return VerificationProcessResult(0, "persisted-policy-output", "")

    repository = create_git_repo(tmp_path / "target")
    persisted = VerificationOutputSettings(
        max_bytes_per_command=2048,
        max_bytes_per_round=4096,
        excerpt_bytes_per_stream=96,
        review_summary_max_bytes=3072,
    )
    command = VerificationCommand("gate", (sys.executable, "-c", "pass"), 10)
    original = make_config(
        repository,
        verification_commands=(command,),
        verification_output=persisted,
    )
    ticket = tmp_path / "TA-REVIEW-F08.md"
    ticket.write_text("# F08 immutable policy\n", encoding="utf-8")
    snapshot = create_trusted_prepared_run(original, ticket, runs_dir=tmp_path / "runs")
    implementing = snapshot.run_record.transition_to(
        WorkflowState.IMPLEMENTING,
        updated_timestamp="2026-10-16T10:00:00Z",
    )
    save_run_record(
        implementing.transition_to(
            WorkflowState.VERIFYING,
            updated_timestamp="2026-10-16T10:01:00Z",
        ),
        snapshot.run_dir / "run.json",
    )
    changed_local = make_config(
        repository,
        verification_commands=(command,),
        verification_output=VerificationOutputSettings(),
    )

    result = run_test_stage(
        run_verification_stage,
        AttemptPhase.VERIFYING,
        changed_local,
        snapshot.run_dir,
        process_runner=TextRunner(),
    )

    gate = result.round_result.commands[0]
    assert result.outcome is StageOutcome.COMPLETED
    assert gate.max_bytes_per_command == persisted.max_bytes_per_command
    assert gate.max_bytes_per_round == persisted.max_bytes_per_round
    assert gate.excerpt_bytes_per_stream == persisted.excerpt_bytes_per_stream


def test_large_complete_logs_contribute_only_bounded_evidence_to_actual_review_prompt(
    tmp_path: Path,
) -> None:
    repository = create_git_repo(tmp_path / "target")
    output = VerificationOutputSettings(
        max_bytes_per_command=2 * 1024 * 1024,
        max_bytes_per_round=2 * 1024 * 1024,
        excerpt_bytes_per_stream=256,
        review_summary_max_bytes=4096,
    )
    config = make_config(
        repository,
        verification_commands=(
            VerificationCommand("large-pass", _command(1024 * 1024), 20),
        ),
        verification_output=output,
    )
    ticket = tmp_path / "TA-REVIEW-F08.md"
    ticket.write_text("# F08 bounded review evidence\n", encoding="utf-8")
    executor = _recording_executor("implemented F08")

    lifecycle = run_ticket_lifecycle(
        config,
        ticket,
        runs_dir=tmp_path / "runs",
        verification_runner=SubprocessVerificationRunner(),
        **make_run_dependencies(config, agent_executor=executor),
        clock=TickingClock(),
    )

    assert lifecycle.run_record.state is WorkflowState.READY_FOR_HUMAN
    review_request = next(
        request
        for request in executor.requests
        if request.task_kind is AgentTaskKind.REVIEW
    )
    attempt = latest_attempt(
        lifecycle.run_dir,
        phases=(AttemptPhase.VERIFYING,),
    )
    assert attempt is not None
    section = read_verification_result_text(
        lifecycle.run_dir,
        attempt,
        expected_statuses=frozenset({VerificationStatus.PASS}),
        max_bytes=output.review_summary_max_bytes,
        expected_output_policy=output,
    )
    assert section in review_request.prompt
    assert len(section.encode("utf-8")) <= output.review_summary_max_bytes
    assert len(review_request.prompt.encode("utf-8")) < 32 * 1024
    assert "x" * 1024 not in review_request.prompt


def test_real_failure_tail_reaches_actual_correction_prompt(tmp_path: Path) -> None:
    repository = create_git_repo(tmp_path / "target")
    output = VerificationOutputSettings(
        max_bytes_per_command=1024 * 1024,
        max_bytes_per_round=1024 * 1024,
        excerpt_bytes_per_stream=512,
        review_summary_max_bytes=4096,
    )
    command = VerificationCommand(
        "tail-failure",
        (sys.executable, "-c", _FAIL_NEAR_EOF_UNTIL_CORRECTED),
        20,
    )
    config = make_config(
        repository,
        verification_commands=(command,),
        verification_output=output,
    )
    ticket = tmp_path / "TA-REVIEW-F08.md"
    ticket.write_text("# F08 useful correction tail\n", encoding="utf-8")
    executor = _recording_executor("implemented F08")

    lifecycle = run_ticket_lifecycle(
        config,
        ticket,
        runs_dir=tmp_path / "runs",
        verification_runner=SubprocessVerificationRunner(),
        **make_run_dependencies(config, agent_executor=executor),
        clock=TickingClock(),
    )

    assert lifecycle.run_record.state is WorkflowState.READY_FOR_HUMAN
    correction_request = next(
        request
        for request in executor.requests
        if request.task_kind is AgentTaskKind.CORRECTION
    )
    assert "FINAL_ERROR_NEAR_EOF" in correction_request.prompt
    assert len(correction_request.prompt.encode("utf-8")) < 32 * 1024
