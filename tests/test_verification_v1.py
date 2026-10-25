from __future__ import annotations

import _thread
import sys
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pytest

import ticket_automation.process_supervision as process_supervision_module
from tests.helpers import (
    create_git_repo,
    create_test_run_snapshot,
    create_trusted_prepared_run,
    make_config,
    run_test_stage,
)
from ticket_automation.attempts import latest_attempt
from ticket_automation.config import VerificationCommand
from ticket_automation.git_safety import WorkspaceSnapshot
from ticket_automation.infrastructure.verification import SubprocessVerificationRunner
from ticket_automation.models import AttemptPhase, StageOutcome, WorkflowState
from ticket_automation.runs import save_run_record
from ticket_automation.verification import (
    VerificationErrorKind,
    VerificationProcessCommand,
    VerificationProcessInfrastructureFailed,
    VerificationProcessInfrastructureFailure,
    VerificationProcessResult,
    VerificationProcessTimedOut,
    VerificationProcessTimeout,
    run_baseline_verification_stage,
    run_verification_stage,
)


def fixed_clock() -> datetime:
    return datetime(2026, 9, 14, 10, 15, tzinfo=UTC)


@dataclass
class RecordingVerificationRunner:
    commands: list[tuple[str, ...]]

    def run(self, command, *, timeout_seconds):
        del timeout_seconds
        self.commands.append(command.argv)
        return VerificationProcessResult(returncode=0, stdout="", stderr="")


_DELAYED_CHILD_SOURCE = """
import pathlib
import sys
import time

pathlib.Path(sys.argv[1] + ".started").write_text("started", encoding="utf-8")
time.sleep(float(sys.argv[2]))
pathlib.Path(sys.argv[1]).write_text("late child write", encoding="utf-8")
"""

_SPAWNING_PARENT_SOURCE = """
import pathlib
import subprocess
import sys
import time

streams = {}
if sys.argv[5] == "detached-streams":
    streams = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
subprocess.Popen(
    [sys.executable, "-c", sys.argv[2], sys.argv[1], sys.argv[3]],
    close_fds=True,
    **streams,
)
pathlib.Path(sys.argv[1] + ".parent-complete").write_text(
    str(time.time()), encoding="utf-8"
)
print("parent complete", flush=True)
time.sleep(float(sys.argv[4]))
"""

_PARTIAL_OUTPUT_SOURCE = """
import sys
import time

print("partial stdout", flush=True)
print("partial stderr", file=sys.stderr, flush=True)
time.sleep(10)
"""


@pytest.fixture
def uncertain_process_supervisor(monkeypatch):
    real_contain_process = process_supervision_module.contain_process
    owned_processes = []
    supervision_results = []

    class RefusingContainment:
        def __init__(self, inner) -> None:
            self.inner = inner

        def terminate(self) -> str:
            raise OSError("simulated containment termination failure")

        def active(self) -> bool:
            return True

        def close(self) -> None:
            pass

    def refuse_process_cleanup(process):
        inner = real_contain_process(process)
        original_kill = process.kill

        def refuse_fallback_kill() -> None:
            raise OSError("simulated fallback termination failure")

        process.kill = refuse_fallback_kill
        owned_processes.append((process, inner, original_kill))
        return RefusingContainment(inner)

    def supervisor(
        argv,
        *,
        cwd,
        timeout_seconds,
        stdout_sink=None,
        stderr_sink=None,
    ):
        with monkeypatch.context() as context:
            context.setattr(
                process_supervision_module,
                "contain_process",
                refuse_process_cleanup,
            )
            result = process_supervision_module.run_owned_process(
                argv,
                cwd=cwd,
                timeout_seconds=timeout_seconds,
                cleanup_seconds=0.25,
                stdout_sink=stdout_sink,
                stderr_sink=stderr_sink,
            )
        supervision_results.append(result)
        return result

    yield supervisor, owned_processes, supervision_results

    for process, containment, original_kill in owned_processes:
        process.kill = original_kill
        try:
            containment.terminate()
        except (OSError, RuntimeError):
            try:
                process.kill()
            except (OSError, RuntimeError):
                pass
        try:
            process.wait(timeout=2)
        except (OSError, RuntimeError):
            pass
        containment.close()


def _spawning_verification_command(
    marker: Path,
    *,
    child_delay: float = 0.6,
    parent_delay: float = 0.0,
    inherit_streams: bool = False,
) -> VerificationProcessCommand:
    return VerificationProcessCommand(
        (
            sys.executable,
            "-c",
            _SPAWNING_PARENT_SOURCE,
            str(marker),
            _DELAYED_CHILD_SOURCE,
            str(child_delay),
            str(parent_delay),
            "inherited-streams" if inherit_streams else "detached-streams",
        ),
        marker.parent,
    )


@pytest.mark.parametrize(
    ("parent_delay", "timeout_seconds", "times_out"),
    [(2.0, 0.75, True), (0.0, 5.0, False)],
    ids=["timeout", "successful-parent-exit"],
)
def test_subprocess_verification_contains_delayed_child_writes(
    tmp_path: Path,
    parent_delay: float,
    timeout_seconds: float,
    times_out: bool,
) -> None:
    marker = tmp_path / "late-write"
    runner = SubprocessVerificationRunner()

    if times_out:
        with pytest.raises(VerificationProcessTimedOut):
            runner.run(
                _spawning_verification_command(
                    marker,
                    child_delay=1.2,
                    parent_delay=parent_delay,
                ),
                timeout_seconds=timeout_seconds,
            )
    else:
        result = runner.run(
            _spawning_verification_command(marker, parent_delay=parent_delay),
            timeout_seconds=timeout_seconds,
        )
        assert result.returncode == 0

    assert not marker.exists()
    time.sleep(1.3)
    assert not marker.exists()


def test_subprocess_verification_bounds_inherited_pipe_cleanup(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "late-write"
    runner = SubprocessVerificationRunner()

    result = runner.run(
        _spawning_verification_command(
            marker,
            child_delay=1.0,
            inherit_streams=True,
        ),
        timeout_seconds=5.0,
    )

    assert result.returncode == 0
    assert "parent complete" in result.stdout
    parent_completed_at = float(
        Path(f"{marker}.parent-complete").read_text(encoding="utf-8")
    )
    assert time.time() - parent_completed_at < 0.8
    time.sleep(1.1)
    assert not marker.exists()


def test_subprocess_verification_cleans_children_on_interruption(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "late-write"
    runner = SubprocessVerificationRunner()
    started_marker = Path(f"{marker}.started")

    def interrupt() -> None:
        deadline = time.monotonic() + 5.0
        while not started_marker.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        _thread.interrupt_main()

    interrupter = threading.Thread(target=interrupt)
    interrupter.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            runner.run(
                _spawning_verification_command(
                    marker,
                    child_delay=0.8,
                    parent_delay=8.0,
                ),
                timeout_seconds=10.0,
            )
    finally:
        interrupter.join()

    assert started_marker.exists()
    time.sleep(0.9)
    assert not marker.exists()


def test_subprocess_verification_stops_readers_when_cleanup_is_uncertain(
    uncertain_process_supervisor,
) -> None:
    supervisor, owned_processes, supervision_results = uncertain_process_supervisor
    runner = SubprocessVerificationRunner(supervisor=supervisor)
    started = time.monotonic()

    with pytest.raises(VerificationProcessInfrastructureFailed) as raised:
        runner.run(
            VerificationProcessCommand(
                (sys.executable, "-c", _PARTIAL_OUTPUT_SOURCE),
                Path.cwd(),
            ),
            timeout_seconds=1,
        )

    assert time.monotonic() - started < 2
    assert raised.value.result.cleanup_confirmed is False
    assert "partial stdout" in raised.value.result.stdout
    assert "partial stderr" in raised.value.result.stderr
    assert len(supervision_results) == 1
    cleanup = supervision_results[0].cleanup
    assert cleanup.tree_termination_confirmed is False
    assert cleanup.output_drained is False
    assert len(owned_processes) == 1
    process = owned_processes[0][0]
    assert process.poll() is None
    assert process.stdout is not None and process.stdout.closed
    assert process.stderr is not None and process.stderr.closed
    assert not any(
        thread.is_alive() and thread.name.startswith("owned-process-")
        for thread in threading.enumerate()
    )


@pytest.mark.parametrize(
    ("failure_kind", "expected_error_kind"),
    [
        ("timeout", VerificationErrorKind.TIMEOUT),
        ("uncertain-cleanup", VerificationErrorKind.CLEANUP_UNCERTAIN),
    ],
)
def test_verification_infrastructure_error_stops_later_gates(
    tmp_path: Path,
    failure_kind: str,
    expected_error_kind: VerificationErrorKind,
) -> None:
    repository = create_git_repo(tmp_path / "target")
    commands = (
        VerificationCommand(
            name="first",
            argv=(sys.executable, "-c", "pass"),
            timeout_seconds=1,
        ),
        VerificationCommand(
            name="must-not-run",
            argv=(sys.executable, "-c", "pass # second gate"),
            timeout_seconds=1,
        ),
    )
    config = make_config(repository, verification_commands=commands)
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
    verifying = implementing.transition_to(
        WorkflowState.VERIFYING,
        updated_timestamp="2026-09-14T10:17:00Z",
    )
    save_run_record(verifying, snapshot.run_dir / "run.json")

    class InfrastructureFailureRunner:
        def __init__(self) -> None:
            self.commands: list[tuple[str, ...]] = []

        def run(self, command, *, timeout_seconds):
            self.commands.append(command.argv)
            if failure_kind == "timeout":
                raise VerificationProcessTimedOut(
                    VerificationProcessTimeout(
                        stdout="before timeout",
                        stderr="",
                        timeout_seconds=float(timeout_seconds),
                    )
                )
            raise VerificationProcessInfrastructureFailed(
                VerificationProcessInfrastructureFailure(
                    stdout="partial output",
                    stderr="",
                    message="cleanup could not be confirmed",
                    cleanup_confirmed=False,
                )
            )

    runner = InfrastructureFailureRunner()
    result = run_test_stage(
        run_verification_stage,
        AttemptPhase.VERIFYING,
        config,
        snapshot.run_dir,
        process_runner=runner,
        clock=fixed_clock,
    )

    assert runner.commands == [commands[0].argv]
    assert result.outcome is StageOutcome.HUMAN_REQUIRED
    assert len(result.round_result.commands) == 2
    assert result.round_result.commands[0].error_kind is expected_error_kind
    assert (
        result.round_result.commands[1].error_kind
        is VerificationErrorKind.NOT_RUN_AFTER_INFRASTRUCTURE_ERROR
    )


def test_verification_records_actual_cleanup_uncertainty_and_stops_gates(
    tmp_path: Path,
    uncertain_process_supervisor,
) -> None:
    repository = create_git_repo(tmp_path / "target")
    later_gate_marker = tmp_path / "later-gate-ran"
    commands = (
        VerificationCommand(
            name="uncertain-cleanup",
            argv=(sys.executable, "-c", _PARTIAL_OUTPUT_SOURCE),
            timeout_seconds=1,
        ),
        VerificationCommand(
            name="must-not-run",
            argv=(
                sys.executable,
                "-c",
                "import pathlib,sys; pathlib.Path(sys.argv[1]).touch()",
                str(later_gate_marker),
            ),
            timeout_seconds=1,
        ),
    )
    config = make_config(repository, verification_commands=commands)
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
    verifying = implementing.transition_to(
        WorkflowState.VERIFYING,
        updated_timestamp="2026-09-14T10:17:00Z",
    )
    save_run_record(verifying, snapshot.run_dir / "run.json")
    supervisor, _, _ = uncertain_process_supervisor

    result = run_test_stage(
        run_verification_stage,
        AttemptPhase.VERIFYING,
        config,
        snapshot.run_dir,
        process_runner=SubprocessVerificationRunner(supervisor=supervisor),
        clock=fixed_clock,
    )

    attempt = latest_attempt(snapshot.run_dir, phases=(AttemptPhase.VERIFYING,))
    first, second = result.round_result.commands
    assert result.outcome is StageOutcome.HUMAN_REQUIRED
    assert result.process_started is True
    assert attempt is not None and attempt.process_started is True
    assert first.error_kind is VerificationErrorKind.CLEANUP_UNCERTAIN
    assert "partial stdout" in first.stdout
    assert "partial stderr" in first.stderr
    assert second.error_kind is VerificationErrorKind.NOT_RUN_AFTER_INFRASTRUCTURE_ERROR
    assert not later_gate_marker.exists()


def test_baseline_verification_uses_the_persisted_resolved_commands(
    tmp_path: Path,
) -> None:
    repository = create_git_repo(tmp_path / "target")
    ticket = tmp_path / "TA-ARCH-009.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")
    original = make_config(repository)
    snapshot = create_test_run_snapshot(
        original,
        ticket,
        runs_dir=tmp_path / "runs",
        clock=fixed_clock,
    )
    changed_local_config = make_config(
        repository,
        verification_commands=(
            VerificationCommand(
                name="different",
                argv=("different-tool", "--unexpected"),
                timeout_seconds=30,
            ),
        ),
    )
    runner = RecordingVerificationRunner([])

    result = run_test_stage(
        run_baseline_verification_stage,
        AttemptPhase.PREPARING,
        changed_local_config,
        snapshot.run_dir,
        process_runner=runner,
        clock=fixed_clock,
    )

    assert result.successful
    assert runner.commands == [original.verification.commands[0].argv]


def test_verification_snapshot_failure_is_recorded_without_starting_a_process(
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
    verifying = implementing.transition_to(
        WorkflowState.VERIFYING,
        updated_timestamp="2026-09-14T10:17:00Z",
    )
    save_run_record(verifying, snapshot.run_dir / "run.json")

    def fail_capture(repository, *, budget=None, policy=None):
        del repository, budget, policy
        raise OSError("snapshot unavailable")

    monkeypatch.setattr(
        WorkspaceSnapshot,
        "capture",
        staticmethod(fail_capture),
    )
    result = run_test_stage(
        run_verification_stage,
        AttemptPhase.VERIFYING,
        config,
        snapshot.run_dir,
        clock=fixed_clock,
    )

    attempt = latest_attempt(snapshot.run_dir, phases=(AttemptPhase.VERIFYING,))
    assert result.outcome is StageOutcome.HUMAN_REQUIRED
    assert attempt is not None
    assert attempt.process_started is False
    assert attempt.status == "HUMAN_REQUIRED"


def test_verification_process_start_failure_is_not_recorded_as_a_started_process(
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
    verifying = implementing.transition_to(
        WorkflowState.VERIFYING,
        updated_timestamp="2026-09-14T10:17:00Z",
    )
    save_run_record(verifying, snapshot.run_dir / "run.json")

    class UnavailableRunner:
        def run(self, command, *, timeout_seconds):
            del command, timeout_seconds
            raise FileNotFoundError("missing verifier")

    result = run_test_stage(
        run_verification_stage,
        AttemptPhase.VERIFYING,
        config,
        snapshot.run_dir,
        process_runner=UnavailableRunner(),
        clock=fixed_clock,
    )

    attempt = latest_attempt(snapshot.run_dir, phases=(AttemptPhase.VERIFYING,))
    assert result.outcome is StageOutcome.HUMAN_REQUIRED
    assert attempt is not None
    assert attempt.process_started is False
