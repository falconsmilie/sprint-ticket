from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from tests.helpers import (
    GIT,
    create_git_repo,
    create_test_run_snapshot,
    make_config,
)
from ticket_automation.application.ports.handoff_evidence import (
    HandoffEvidenceRequest,
)
from ticket_automation.attempts import complete_attempt, start_attempt
from ticket_automation.infrastructure.handoff_evidence import (
    FileSystemHandoffEvidenceStore,
)
from ticket_automation.models import AttemptPhase, AttemptStatus


def _fixed_clock() -> datetime:
    return datetime(2026, 10, 26, 10, 0, tzinfo=UTC)


def _read_with_git_object_fingerprint(
    tmp_path: Path,
    phase: AttemptPhase,
    *,
    status: AttemptStatus = AttemptStatus.STARTED,
):
    repository = create_git_repo(tmp_path / "target")
    config = make_config(repository)
    ticket = tmp_path / "TA-RV-001.md"
    ticket.write_text("# Restore the resume evidence contract\n", encoding="utf-8")
    snapshot = create_test_run_snapshot(
        config,
        ticket,
        runs_dir=tmp_path / "runs",
        clock=_fixed_clock,
    )
    attempt = start_attempt(
        snapshot.run_dir,
        phase=phase,
        before_workspace_fingerprint=snapshot.run_record.baseline_sha,
        clock=_fixed_clock,
    )
    if status is not AttemptStatus.STARTED:
        attempt = complete_attempt(
            attempt,
            status=status,
            after_workspace_fingerprint=None,
            clock=_fixed_clock,
        )
    evidence = FileSystemHandoffEvidenceStore().read(
        HandoffEvidenceRequest(snapshot.run_dir, snapshot.run_record)
    )
    return attempt, evidence


@pytest.mark.skipif(GIT is None, reason="git executable is required")
def test_stale_preparation_is_explicit_diagnostic_not_handoff_authority(
    tmp_path: Path,
) -> None:
    attempt, evidence = _read_with_git_object_fingerprint(
        tmp_path, AttemptPhase.PREPARING
    )

    assert evidence.attempt_problem is None
    assert evidence.attempts == ()
    assert len(evidence.diagnostic_attempts) == 1
    diagnostic = evidence.diagnostic_attempts[0]
    assert (diagnostic.sequence, diagnostic.phase, diagnostic.status) == (
        attempt.sequence,
        AttemptPhase.PREPARING,
        AttemptStatus.STARTED,
    )
    assert "does not authorize final handoff" in diagnostic.reason


@pytest.mark.skipif(GIT is None, reason="git executable is required")
def test_git_object_fingerprint_on_authoritative_attempt_fails_closed(
    tmp_path: Path,
) -> None:
    _, evidence = _read_with_git_object_fingerprint(tmp_path, AttemptPhase.IMPLEMENTING)

    assert evidence.attempts == ()
    assert evidence.diagnostic_attempts == ()
    assert evidence.attempt_problem is not None
    assert "workspace fingerprint must be a lowercase SHA-256 digest" in (
        evidence.attempt_problem
    )


@pytest.mark.skipif(GIT is None, reason="git executable is required")
def test_terminal_preparation_diagnostic_still_fails_closed(tmp_path: Path) -> None:
    _, evidence = _read_with_git_object_fingerprint(
        tmp_path,
        AttemptPhase.PREPARING,
        status=AttemptStatus.HUMAN_REQUIRED,
    )

    assert len(evidence.diagnostic_attempts) == 1
    assert evidence.attempt_problem is not None
    assert "Preparation attempt evidence contains a terminal outcome" in (
        evidence.attempt_problem
    )


@pytest.mark.skipif(GIT is None, reason="git executable is required")
def test_out_of_order_preparation_diagnostic_still_fails_closed(
    tmp_path: Path,
) -> None:
    repository = create_git_repo(tmp_path / "target")
    config = make_config(repository)
    ticket = tmp_path / "TA-RV-001.md"
    ticket.write_text("# Restore the resume evidence contract\n", encoding="utf-8")
    snapshot = create_test_run_snapshot(
        config,
        ticket,
        runs_dir=tmp_path / "runs",
        clock=_fixed_clock,
    )
    start_attempt(
        snapshot.run_dir,
        phase=AttemptPhase.IMPLEMENTING,
        before_workspace_fingerprint=None,
        clock=_fixed_clock,
    )
    start_attempt(
        snapshot.run_dir,
        phase=AttemptPhase.PREPARING,
        before_workspace_fingerprint=snapshot.run_record.baseline_sha,
        clock=_fixed_clock,
    )

    evidence = FileSystemHandoffEvidenceStore().read(
        HandoffEvidenceRequest(snapshot.run_dir, snapshot.run_record)
    )

    assert len(evidence.diagnostic_attempts) == 1
    assert evidence.attempt_problem is not None
    assert "appears after handoff-relevant history" in evidence.attempt_problem
