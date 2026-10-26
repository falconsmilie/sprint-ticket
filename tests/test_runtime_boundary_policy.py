from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass, replace
from pathlib import Path

import pytest

from ticket_automation.application.guarded_writable_operation import (
    WritableBaseline,
    evaluate_writable_start,
)
from ticket_automation.application.handoff_acceptance import (
    HandoffPolicyRequest,
    evaluate_handoff_policy,
)
from ticket_automation.application.ports.handoff_evidence import (
    HandoffAttemptEvidence,
    ReviewHandoffEvidence,
    VerificationHandoffEvidence,
)
from ticket_automation.application.ports.inspection import InspectionPolicy
from ticket_automation.application.ports.verification import (
    VerificationProcessCommand,
    VerificationProcessResult,
)
from ticket_automation.application.ports.workspace import WorkspaceInspectorFactory
from ticket_automation.composition.root import production_workspace_inspector_factory
from ticket_automation.domain.task_results import ReviewVerdict
from ticket_automation.models import AttemptPhase, AttemptStatus

_FINGERPRINT = "a" * 64
_HEAD = "b" * 40
_REPOSITORY = Path.cwd() / "in-memory-policy-workspace"


@dataclass(frozen=True)
class FakeWorkspaceSnapshot:
    repository_path: Path = _REPOSITORY
    branch: str | None = "feature/test"
    head_sha: str | None = _HEAD
    staged_paths: tuple[str, ...] = ()
    untracked_paths: tuple[str, ...] = ()
    inspection_complete: bool = True
    inspection_errors: tuple[str, ...] = ()
    has_unstaged_changes: bool | None = False
    fingerprint: str = _FINGERPRINT

    def matches_fingerprint(self, expected: str) -> bool:
        return self.fingerprint == expected


def test_workspace_policy_port_supports_a_small_process_free_factory() -> None:
    @dataclass(frozen=True)
    class FakeInspectionSession:
        operation: str
        policy: InspectionPolicy

    class FakeInspector:
        def __init__(self, policy: InspectionPolicy) -> None:
            self.policy = policy

        def start_session(self, operation: str) -> FakeInspectionSession:
            return FakeInspectionSession(operation, self.policy)

    class FakeFactory:
        def __init__(self) -> None:
            self.received: list[InspectionPolicy] = []

        def create(self, policy: InspectionPolicy) -> FakeInspector:
            self.received.append(policy)
            return FakeInspector(policy)

    policy = InspectionPolicy(timeout_seconds=47, command_timeout_seconds=13)
    fake = FakeFactory()
    factory: WorkspaceInspectorFactory = fake
    session = factory.create(policy).start_session("fake workspace inspection")

    assert fake.received == [policy]
    assert session.operation == "fake workspace inspection"
    assert session.policy is policy
    with pytest.raises(FrozenInstanceError):
        policy.timeout_seconds = 99  # type: ignore[misc]


def test_production_workspace_adapter_receives_the_same_effective_policy() -> None:
    policy = InspectionPolicy(timeout_seconds=47, command_timeout_seconds=13)

    session = (
        production_workspace_inspector_factory()
        .create(policy)
        .start_session("production adapter policy")
    )

    assert session.policy is policy
    assert 0 < session.remaining_seconds <= 47
    assert session.command_allowance("bounded command") <= 13


def test_writable_start_policy_uses_only_typed_workspace_facts() -> None:
    baseline = WritableBaseline(
        _REPOSITORY,
        "feature/test",
        _HEAD,
        _FINGERPRINT,
        True,
    )

    assert evaluate_writable_start(FakeWorkspaceSnapshot(), baseline) == ()

    violations = evaluate_writable_start(
        replace(FakeWorkspaceSnapshot(), staged_paths=("staged.txt",)),
        baseline,
    )
    assert tuple(item.name for item in violations) == ("staging",)


def test_handoff_policy_accepts_and_rejects_in_memory_evidence() -> None:
    attempts = (
        HandoffAttemptEvidence(
            1,
            AttemptPhase.IMPLEMENTING,
            AttemptStatus.COMPLETED,
            _FINGERPRINT,
            _FINGERPRINT,
        ),
        HandoffAttemptEvidence(
            2,
            AttemptPhase.VERIFYING,
            AttemptStatus.COMPLETED,
            _FINGERPRINT,
            _FINGERPRINT,
        ),
        HandoffAttemptEvidence(
            3,
            AttemptPhase.REVIEWING,
            AttemptStatus.COMPLETED,
            _FINGERPRINT,
            _FINGERPRINT,
        ),
        HandoffAttemptEvidence(
            4,
            AttemptPhase.REPORTING,
            AttemptStatus.STARTED,
            _FINGERPRINT,
            None,
        ),
    )
    request = HandoffPolicyRequest(
        repository_path=_REPOSITORY,
        expected_branch="feature/test",
        expected_head_sha=_HEAD,
        current_correction_round=0,
        max_correction_rounds=1,
        current_review_round=1,
        workspace=FakeWorkspaceSnapshot(),
        attempts=attempts,
        verification=VerificationHandoffEvidence(2, _FINGERPRINT, _FINGERPRINT),
        review=ReviewHandoffEvidence(
            3,
            _FINGERPRINT,
            _FINGERPRINT,
            ReviewVerdict.PASS,
        ),
    )

    assert evaluate_handoff_policy(request) is None
    rejected = evaluate_handoff_policy(replace(request, verification=None))
    assert rejected is not None
    assert "missing evidence" in rejected.reason


def test_verification_execution_contract_supports_a_process_free_fake() -> None:
    class FakeRunner:
        def __init__(self) -> None:
            self.calls: list[tuple[tuple[str, ...], float]] = []

        def run(self, command, *, timeout_seconds):
            self.calls.append((command.argv, timeout_seconds))
            return VerificationProcessResult(0, "passed", "")

    runner = FakeRunner()
    command = VerificationProcessCommand(
        ("offline-check", "--fast"),
        _REPOSITORY,
        capture=object(),
    )

    result = runner.run(command, timeout_seconds=3.0)

    assert result.returncode == 0
    assert result.stdout == "passed"
    assert runner.calls == [(("offline-check", "--fast"), 3.0)]
