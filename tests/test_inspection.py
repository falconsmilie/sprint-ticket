from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

import ticket_automation.inspection as inspection_module
from ticket_automation.application.ports.inspection import InspectionPolicy
from ticket_automation.inspection import (
    InspectionBudget,
    InspectionFailure,
    run_inspection_command,
)
from ticket_automation.process_supervision import (
    OwnedProcessResult,
    ProcessCleanupEvidence,
    run_owned_process,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_PROCESS_HELPER = Path(__file__).with_name("inspection_process_helper.py")


def test_concrete_inspection_module_does_not_reexport_application_policy() -> None:
    assert not hasattr(inspection_module, "InspectionPolicy")


class ManualClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _run_real_process_probe(mode: str, tmp_path: Path) -> dict[str, object]:
    result = run_owned_process(
        (sys.executable, str(_PROCESS_HELPER), mode, str(tmp_path)),
        cwd=_PROJECT_ROOT,
        timeout_seconds=6,
        cleanup_seconds=4,
    )
    assert not result.timed_out, "inspection regression exceeded its outer watchdog"
    assert result.cleanup.tree_termination_confirmed
    assert result.cleanup.output_drained
    assert result.infrastructure_error is None
    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")
    return json.loads(result.stdout)


def test_shared_budget_decreases_and_does_not_renew_per_command() -> None:
    clock = ManualClock()
    budget = InspectionBudget(
        "snapshot",
        InspectionPolicy(timeout_seconds=10, command_timeout_seconds=6),
        monotonic=clock,
    )

    assert budget.command_allowance("first") == 6
    clock.advance(4)
    assert budget.command_allowance("second") == 6
    clock.advance(4)
    assert budget.command_allowance("third") == 2


def test_completion_observed_exactly_at_deadline_is_not_success() -> None:
    clock = ManualClock()
    budget = InspectionBudget(
        "snapshot",
        InspectionPolicy(timeout_seconds=5, command_timeout_seconds=5),
        monotonic=clock,
    )

    clock.advance(5)
    with pytest.raises(InspectionFailure, match="shared operation deadline"):
        budget.confirm_before_deadline("HEAD")


def test_no_further_command_starts_after_shared_deadline() -> None:
    clock = ManualClock()
    budget = InspectionBudget(
        "snapshot",
        InspectionPolicy(timeout_seconds=3, command_timeout_seconds=2),
        monotonic=clock,
    )
    clock.advance(3)

    with pytest.raises(InspectionFailure) as raised:
        budget.command_allowance("git status")

    assert raised.value.step == "git status"
    assert raised.value.command is None


def test_successive_commands_share_deadline_and_exact_completion_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = ManualClock()
    budget = InspectionBudget(
        "shared command operation",
        InspectionPolicy(timeout_seconds=10, command_timeout_seconds=6),
        monotonic=clock,
    )
    allowances: list[float] = []

    def complete_after_allowance(*args, timeout_seconds, stdout_sink, **kwargs):
        del args, kwargs
        allowances.append(timeout_seconds)
        clock.advance(min(4, timeout_seconds))
        stdout_sink(b"ok\n")
        return OwnedProcessResult(
            returncode=0,
            stdout=b"",
            stderr=b"",
            timed_out=False,
            process_started=True,
            cleanup=ProcessCleanupEvidence(
                outcome="completed",
                method=None,
                tree_termination_confirmed=True,
                output_drained=True,
                duration_seconds=0,
            ),
        )

    monkeypatch.setattr(
        inspection_module, "run_owned_process", complete_after_allowance
    )

    for step in ("first", "second"):
        result = run_inspection_command(
            ("git", "status"),
            cwd=tmp_path,
            budget=budget,
            step=step,
        )
        assert result.stdout == b"ok\n"
    with pytest.raises(InspectionFailure, match="shared operation deadline"):
        run_inspection_command(
            ("git", "status"),
            cwd=tmp_path,
            budget=budget,
            step="exact deadline",
        )
    with pytest.raises(InspectionFailure):
        run_inspection_command(
            ("git", "status"),
            cwd=tmp_path,
            budget=budget,
            step="must not start",
        )

    assert allowances == [6, 6, 2]


def test_real_stalled_command_has_typed_timeout_and_confirmed_cleanup(
    tmp_path: Path,
) -> None:
    payload = _run_real_process_probe("command", tmp_path)

    assert payload["type"] == "InspectionFailure"
    assert payload["elapsed"] < 4
    assert payload["tree_termination_confirmed"] is True
    assert payload["output_drained"] is True
    assert payload["failure_elapsed"] >= 1


def test_parent_exit_with_inherited_pipes_accounts_for_descendant(
    tmp_path: Path,
) -> None:
    payload = _run_real_process_probe("inherited-pipe", tmp_path)

    assert payload["returncode"] == 0
    assert payload["elapsed"] < 6


def test_blocking_worker_returns_under_bound_with_cleanup_evidence() -> None:
    payload = _run_real_process_probe("worker", Path.cwd())

    assert payload["type"] == "InspectionFailure"
    assert payload["elapsed"] < 4
    assert payload["tree_termination_confirmed"] is True


def test_timed_out_worker_cannot_publish_a_late_result(tmp_path: Path) -> None:
    destination = tmp_path / "late-evidence.txt"
    payload = _run_real_process_probe("late-worker", tmp_path)

    assert payload["tree_termination_confirmed"] is True
    assert payload["late_evidence_exists"] is False
    assert not destination.exists()


def test_unconfirmed_command_cleanup_is_explicit_uncertainty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cleanup = ProcessCleanupEvidence(
        outcome="incomplete",
        method="forced-test-result",
        tree_termination_confirmed=False,
        output_drained=False,
        duration_seconds=10.0,
    )

    def incomplete_cleanup(*args, **kwargs) -> OwnedProcessResult:
        del args, kwargs
        return OwnedProcessResult(
            returncode=0,
            stdout=b"apparently successful\n",
            stderr=b"",
            timed_out=False,
            process_started=True,
            cleanup=cleanup,
        )

    monkeypatch.setattr(inspection_module, "run_owned_process", incomplete_cleanup)
    budget = InspectionBudget(
        "uncertain cleanup",
        InspectionPolicy(timeout_seconds=5, command_timeout_seconds=2),
    )

    with pytest.raises(InspectionFailure) as raised:
        run_inspection_command(
            ("git", "status"),
            cwd=tmp_path,
            budget=budget,
            step="git status",
        )

    assert raised.value.cleanup == cleanup
    assert "could not be confirmed" in raised.value.reason
    assert "NOT confirmed" in str(raised.value)


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object coverage")
def test_real_process_cleanup_is_observed_on_windows(tmp_path: Path) -> None:
    test_real_stalled_command_has_typed_timeout_and_confirmed_cleanup(tmp_path)


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group coverage")
def test_real_process_cleanup_is_observed_on_posix(tmp_path: Path) -> None:
    test_real_stalled_command_has_typed_timeout_and_confirmed_cleanup(tmp_path)
