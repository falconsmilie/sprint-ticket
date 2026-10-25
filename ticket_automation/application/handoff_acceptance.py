"""Authoritative final handoff acceptance policy and application service."""

from __future__ import annotations

import re
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from typing import TypeAlias, final

from ..domain.task_results import ReviewVerdict
from ..models import (
    PHASE_DEFINITIONS,
    AttemptPhase,
    AttemptStatus,
    StopCategory,
    WorkflowState,
)
from .ports.handoff import (
    FINAL_PATCH_FILE,
    FinalPatchCapture,
    FinalPatchCaptureRequest,
    FinalPatchReference,
)
from .ports.handoff_evidence import (
    HandoffAttemptEvidence,
    HandoffEvidenceRequest,
    HandoffEvidenceStore,
    ReviewHandoffEvidence,
    VerificationHandoffEvidence,
)
from .ports.inspection import InspectionIncomplete
from .ports.ownership import EvidenceOwnershipLost
from .ports.workspace import (
    WorkspaceInspectionFailureKind,
    WorkspaceInspector,
    WorkspaceSnapshot,
)

_PASSING_HANDOFF_MESSAGE = "Final workspace and evidence consistency checks passed."
_HANDOFF_OUTCOME_SEAL = object()
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


HandoffAcceptanceRequest = HandoffEvidenceRequest


@dataclass(frozen=True)
class HandoffPolicyRequest:
    repository_path: Path
    expected_branch: str
    expected_head_sha: str
    current_correction_round: int
    max_correction_rounds: int
    current_review_round: int
    workspace: WorkspaceSnapshot | None
    attempts: tuple[HandoffAttemptEvidence, ...]
    verification: VerificationHandoffEvidence | None
    review: ReviewHandoffEvidence | None
    attempt_problem: str | None = None
    verification_problem: str | None = None
    review_problem: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.repository_path, Path):
            raise TypeError("repository_path must be a Path.")
        for value, name in (
            (self.expected_branch, "expected_branch"),
            (self.expected_head_sha, "expected_head_sha"),
        ):
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string.")
        if not isinstance(self.attempts, tuple) or any(
            not isinstance(item, HandoffAttemptEvidence) for item in self.attempts
        ):
            raise TypeError("attempts must be an immutable tuple of handoff evidence.")
        if self.verification is not None and not isinstance(
            self.verification,
            VerificationHandoffEvidence,
        ):
            raise TypeError("verification must be VerificationHandoffEvidence or None.")
        if self.review is not None and not isinstance(
            self.review,
            ReviewHandoffEvidence,
        ):
            raise TypeError("review must be ReviewHandoffEvidence or None.")
        for value, name in (
            (self.attempt_problem, "attempt_problem"),
            (self.verification_problem, "verification_problem"),
            (self.review_problem, "review_problem"),
        ):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a non-empty string or None.")
        for value, name in (
            (self.current_correction_round, "current_correction_round"),
            (self.max_correction_rounds, "max_correction_rounds"),
            (self.current_review_round, "current_review_round"),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")


@dataclass(frozen=True)
class HandoffPolicyProblem:
    stop_category: StopCategory
    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.stop_category, StopCategory):
            raise TypeError("stop_category must be a StopCategory.")
        _validate_reason(self.reason)


@final
@dataclass(frozen=True)
class HandoffAccepted:
    initial_workspace: WorkspaceSnapshot
    final_workspace: WorkspaceSnapshot
    verification: VerificationHandoffEvidence
    review: ReviewHandoffEvidence
    patch: FinalPatchReference
    reason: str = _PASSING_HANDOFF_MESSAGE
    _seal: InitVar[object] = field(default=None, kw_only=True)

    def __post_init__(self, _seal: object) -> None:
        _require_trusted_outcome(_seal)
        if not self.initial_workspace.inspection_complete:
            raise ValueError("Accepted handoff requires a complete initial inspection.")
        if not self.initial_workspace.matches(self.final_workspace):
            raise ValueError("Accepted handoff requires an unchanged final workspace.")
        if self.review.verdict is not ReviewVerdict.PASS:
            raise ValueError("Accepted handoff requires passing review evidence.")
        _validate_reason(self.reason)


@final
@dataclass(frozen=True)
class HandoffRejected:
    stop_category: StopCategory
    reason: str
    initial_workspace: WorkspaceSnapshot | None = None
    final_workspace: WorkspaceSnapshot | None = None
    _seal: InitVar[object] = field(default=None, kw_only=True)

    def __post_init__(self, _seal: object) -> None:
        _require_trusted_outcome(_seal)
        if self.stop_category not in {
            StopCategory.SAFETY_VIOLATION,
            StopCategory.REPOSITORY_UNCERTAIN,
        }:
            raise ValueError(
                "Handoff rejection requires a conservative repository stop category."
            )
        _validate_reason(self.reason)


HandoffAcceptanceResult: TypeAlias = HandoffAccepted | HandoffRejected


class HandoffAcceptanceService:
    """Evaluate final evidence, capture the patch, and return one typed decision."""

    def __init__(
        self,
        *,
        patch_capture: FinalPatchCapture,
        workspace_inspector: WorkspaceInspector,
        evidence_store: HandoffEvidenceStore,
    ) -> None:
        self._patch_capture = patch_capture
        self._workspace_inspector = workspace_inspector
        self._evidence_store = evidence_store

    def accept(self, request: HandoffAcceptanceRequest) -> HandoffAcceptanceResult:
        run_record = request.run_record
        evidence_request = HandoffEvidenceRequest(
            request.run_dir,
            request.run_record,
            request.attempt,
            request.run_ownership,
        )
        try:
            self._evidence_store.revalidate_run(evidence_request)
        except EvidenceOwnershipLost as error:
            return HandoffRejected(
                stop_category=StopCategory.SAFETY_VIOLATION,
                reason=str(error),
                _seal=_HANDOFF_OUTCOME_SEAL,
            )
        request_problem = _acceptance_request_problem(request)
        if request_problem is not None:
            return HandoffRejected(
                stop_category=StopCategory.SAFETY_VIOLATION,
                reason=request_problem,
                _seal=_HANDOFF_OUTCOME_SEAL,
            )
        inspection_session = self._workspace_inspector.start_session(
            "final handoff inspection"
        )
        initial_inspection = self._workspace_inspector.inspect(
            Path(run_record.target_repository_path),
            operation="final handoff inspection",
            include_environment=False,
            session=inspection_session,
        )
        initial_workspace = initial_inspection.snapshot
        if initial_workspace is None:
            detail = initial_inspection.error or "workspace snapshot unavailable"
            category = (
                StopCategory.REPOSITORY_UNCERTAIN
                if initial_inspection.failure_kind
                is WorkspaceInspectionFailureKind.INCOMPLETE
                else StopCategory.SAFETY_VIOLATION
            )
            return HandoffRejected(
                stop_category=category,
                reason=(
                    f"Could not inspect the workspace before human handoff: {detail}"
                ),
                _seal=_HANDOFF_OUTCOME_SEAL,
            )

        try:
            self._evidence_store.bind_reporting_workspace(
                evidence_request, initial_workspace.fingerprint
            )
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            return HandoffRejected(
                stop_category=StopCategory.SAFETY_VIOLATION,
                reason=(
                    "Could not persist the initial handoff workspace evidence: "
                    f"{type(error).__name__}: {error}"
                ),
                initial_workspace=initial_workspace,
                final_workspace=initial_workspace,
                _seal=_HANDOFF_OUTCOME_SEAL,
            )

        try:
            evidence = self._evidence_store.read(evidence_request)
            policy_request = HandoffPolicyRequest(
                repository_path=Path(run_record.target_repository_path),
                expected_branch=run_record.starting_branch,
                expected_head_sha=run_record.baseline_sha,
                current_correction_round=run_record.current_correction_round,
                max_correction_rounds=run_record.max_correction_rounds,
                current_review_round=run_record.current_review_round,
                workspace=initial_workspace,
                attempts=evidence.attempts,
                verification=evidence.verification,
                review=evidence.review,
                attempt_problem=evidence.attempt_problem,
                verification_problem=evidence.verification_problem,
                review_problem=evidence.review_problem,
            )
            self._evidence_store.revalidate_run(evidence_request)
        except EvidenceOwnershipLost as error:
            return HandoffRejected(
                stop_category=StopCategory.SAFETY_VIOLATION,
                reason=str(error),
                initial_workspace=initial_workspace,
                final_workspace=initial_workspace,
                _seal=_HANDOFF_OUTCOME_SEAL,
            )
        problem = evaluate_handoff_policy(policy_request)
        if problem is not None:
            return HandoffRejected(
                stop_category=problem.stop_category,
                reason=problem.reason,
                initial_workspace=initial_workspace,
                final_workspace=initial_workspace,
                _seal=_HANDOFF_OUTCOME_SEAL,
            )

        assert policy_request.verification is not None
        assert policy_request.review is not None
        try:
            self._evidence_store.revalidate_run(evidence_request)
            patch = self._patch_capture.capture(
                FinalPatchCaptureRequest(
                    repository_path=Path(run_record.target_repository_path),
                    baseline_sha=run_record.baseline_sha,
                    destination=request.run_dir / FINAL_PATCH_FILE,
                    run_ownership=request.run_ownership,
                    inspection_budget=inspection_session,
                )
            )
            self._evidence_store.revalidate_run(evidence_request)
            _validate_captured_patch(
                patch,
                expected_destination=request.run_dir / FINAL_PATCH_FILE,
            )
            self._evidence_store.validate_final_patch(
                evidence_request,
                patch,
                expected_destination=request.run_dir / FINAL_PATCH_FILE,
            )
            final_inspection = self._workspace_inspector.inspect(
                Path(run_record.target_repository_path),
                operation="final handoff post-capture inspection",
                include_environment=False,
                session=inspection_session,
            )
            final_workspace = final_inspection.snapshot
            if final_workspace is None:
                detail = final_inspection.error or "workspace snapshot unavailable"
                if (
                    final_inspection.failure_kind
                    is WorkspaceInspectionFailureKind.INCOMPLETE
                ):
                    raise InspectionIncomplete(detail)
                raise RuntimeError(detail)
            self._evidence_store.revalidate_run(evidence_request)
        except InspectionIncomplete as error:
            return HandoffRejected(
                stop_category=StopCategory.REPOSITORY_UNCERTAIN,
                reason=(
                    "Could not capture the final handoff patch safely: "
                    f"{type(error).__name__}: {error}"
                ),
                initial_workspace=initial_workspace,
                final_workspace=None,
                _seal=_HANDOFF_OUTCOME_SEAL,
            )
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            return HandoffRejected(
                stop_category=StopCategory.SAFETY_VIOLATION,
                reason=(
                    "Could not capture the final handoff patch safely: "
                    f"{type(error).__name__}: {error}"
                ),
                initial_workspace=initial_workspace,
                final_workspace=None,
                _seal=_HANDOFF_OUTCOME_SEAL,
            )
        if not initial_workspace.matches(final_workspace):
            return HandoffRejected(
                stop_category=StopCategory.SAFETY_VIOLATION,
                reason=(
                    "Workspace changed while the final handoff patch was being "
                    "captured."
                ),
                initial_workspace=initial_workspace,
                final_workspace=final_workspace,
                _seal=_HANDOFF_OUTCOME_SEAL,
            )
        return HandoffAccepted(
            initial_workspace=initial_workspace,
            final_workspace=final_workspace,
            verification=policy_request.verification,
            review=policy_request.review,
            patch=patch,
            _seal=_HANDOFF_OUTCOME_SEAL,
        )


def evaluate_handoff_policy(
    request: HandoffPolicyRequest,
) -> HandoffPolicyProblem | None:
    """Apply the pure, ordered final handoff policy to trusted inputs."""

    reject = _policy_rejection
    if request.attempt_problem is not None:
        return reject(request.attempt_problem)
    workspace = request.workspace
    if workspace is None or not workspace.inspection_complete:
        return reject(
            "Repository safety invariants were violated before human handoff."
        )
    expected_repository = (
        request.repository_path
        if request.repository_path.is_absolute()
        else request.repository_path.absolute()
    )
    if workspace.repository_path != expected_repository:
        return reject("Repository path changed before human handoff.")
    if workspace.branch != request.expected_branch:
        return reject("Repository branch changed before human handoff.")
    if workspace.head_sha != request.expected_head_sha:
        return reject("Repository HEAD changed before human handoff.")
    if workspace.staged_paths:
        return reject("Repository has staged changes before human handoff.")
    if request.current_correction_round > request.max_correction_rounds:
        return reject(
            "Correction-round evidence is contradictory before human handoff."
        )

    reporting = _latest_attempt(request.attempts, AttemptPhase.REPORTING)
    if reporting is None or reporting.status is not AttemptStatus.STARTED:
        return reject("Final handoff attempt is missing or incomplete.")
    if reporting.sequence != max(item.sequence for item in request.attempts):
        return reject("Final handoff attempt is not the current attempt.")

    writable_attempts = tuple(
        item
        for item in request.attempts
        if PHASE_DEFINITIONS[item.phase].writes_target_repository
    )
    if not writable_attempts:
        return reject("No completed writable attempt has a workspace fingerprint.")
    if any(item.status is not AttemptStatus.COMPLETED for item in writable_attempts):
        return reject("Writable attempt evidence is incomplete before human handoff.")
    writable = writable_attempts[-1]
    if (
        writable.status is not AttemptStatus.COMPLETED
        or writable.after_workspace_fingerprint is None
    ):
        return reject("No completed writable attempt has a workspace fingerprint.")
    if not workspace.matches_fingerprint(writable.after_workspace_fingerprint):
        return reject(
            "Current workspace no longer matches the completed writable attempt."
        )

    if any(
        item.status in {AttemptStatus.FAILED, AttemptStatus.HUMAN_REQUIRED}
        for item in request.attempts
        if not PHASE_DEFINITIONS[item.phase].writes_target_repository
    ):
        return reject(
            "Read-only attempt evidence contains a terminal outcome before human "
            "handoff."
        )

    correction_attempts = tuple(
        item for item in request.attempts if item.phase is AttemptPhase.CORRECTING
    )
    if len(correction_attempts) != request.current_correction_round:
        return reject(
            "Correction-round evidence is contradictory before human handoff."
        )
    if request.verification_problem is not None:
        return reject(request.verification_problem)
    verification = request.verification
    if verification is None:
        return reject(
            "Deterministic verification evidence is not passing: missing evidence."
        )
    verification_attempt = _latest_attempt(
        request.attempts,
        AttemptPhase.VERIFYING,
    )
    if verification_attempt is None:
        return reject(
            "Deterministic verification evidence is not passing: missing evidence."
        )
    if verification_attempt.status is not AttemptStatus.COMPLETED:
        return reject("Deterministic verification evidence is incomplete.")
    if verification_attempt.sequence != verification.attempt_sequence:
        return reject(
            "Deterministic verification evidence is stale for the final source."
        )
    if (
        verification_attempt.before_workspace_fingerprint
        != verification.before_workspace_fingerprint
        or verification_attempt.after_workspace_fingerprint
        != verification.after_workspace_fingerprint
    ):
        return reject("Deterministic verification evidence is contradictory.")
    if verification.attempt_sequence <= writable.sequence:
        return reject(
            "Deterministic verification evidence is stale for the final source."
        )
    if not workspace.matches_fingerprint(
        verification.before_workspace_fingerprint
    ) or not workspace.matches_fingerprint(verification.after_workspace_fingerprint):
        return reject(
            "Deterministic verification evidence is stale for the final source."
        )

    if request.review_problem is not None:
        return reject(request.review_problem)
    review = request.review
    if review is None:
        return reject("Final independent review evidence is missing.")
    review_attempt = _latest_attempt(request.attempts, AttemptPhase.REVIEWING)
    if review_attempt is None:
        return reject("Final independent review evidence is missing.")
    if review_attempt.status is not AttemptStatus.COMPLETED:
        return reject("Final independent review evidence is incomplete.")
    if review_attempt.sequence != review.attempt_sequence:
        return reject("Final independent review evidence is stale.")
    if (
        review_attempt.before_workspace_fingerprint
        != review.before_workspace_fingerprint
        or review_attempt.after_workspace_fingerprint
        != review.after_workspace_fingerprint
    ):
        return reject("Final independent review evidence is contradictory.")
    if review.verdict is not ReviewVerdict.PASS:
        return reject("Final independent review did not pass.")
    if review.attempt_sequence <= verification.attempt_sequence:
        return reject("Final independent review evidence is stale.")
    if review.attempt_sequence >= reporting.sequence:
        return reject("Final independent review evidence is contradictory.")
    if (
        review.before_workspace_fingerprint != verification.after_workspace_fingerprint
        or review.after_workspace_fingerprint
        != verification.after_workspace_fingerprint
    ):
        return reject(
            "Final independent review did not pass for the verified final source."
        )
    review_attempts = tuple(
        item
        for item in request.attempts
        if item.phase is AttemptPhase.REVIEWING
        and item.status is AttemptStatus.COMPLETED
    )
    if (
        request.current_review_round < 1
        or len(review_attempts) < request.current_review_round
    ):
        return reject("Review-round evidence is contradictory before human handoff.")

    latest_non_reporting = next(
        (
            item
            for item in reversed(request.attempts)
            if item.phase is not AttemptPhase.REPORTING
        ),
        None,
    )
    if (
        latest_non_reporting is None
        or latest_non_reporting.sequence != review.attempt_sequence
    ):
        return reject("Attempt completion evidence is stale or contradictory.")
    return None


def _acceptance_request_problem(request: HandoffAcceptanceRequest) -> str | None:
    if request.run_record.state is not WorkflowState.REPORTING:
        return "Final handoff can only be evaluated while the run is reporting."
    if request.run_dir.name != request.run_record.run_id:
        return "Final handoff run directory does not belong to the run record."
    return None


def _latest_attempt(
    attempts: tuple[HandoffAttemptEvidence, ...],
    phase: AttemptPhase,
) -> HandoffAttemptEvidence | None:
    return next(
        (item for item in reversed(attempts) if item.phase is phase),
        None,
    )


def _validate_captured_patch(
    patch: FinalPatchReference,
    *,
    expected_destination: Path,
) -> None:
    if not isinstance(patch, FinalPatchReference):
        raise TypeError("Patch capture returned an invalid reference type.")
    expected = expected_destination.absolute()
    if patch.path.absolute() != expected:
        raise ValueError("Patch capture returned an unexpected artifact path.")


def _require_trusted_outcome(seal: object) -> None:
    if seal is not _HANDOFF_OUTCOME_SEAL:
        raise TypeError(
            "Handoff outcomes can only be constructed by HandoffAcceptanceService."
        )


def _validate_attempt_sequence(value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError("attempt_sequence must be a positive integer.")


def _validate_fingerprint(value: str, *, field_name: str) -> None:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ValueError(f"{field_name} must be a lowercase SHA-256 digest.")


def _validate_optional_fingerprint(value: str | None, *, field_name: str) -> None:
    if value is not None:
        _validate_fingerprint(value, field_name=field_name)


def _validate_optional_text(value: str | None, *, field_name: str) -> None:
    if value is not None and (not isinstance(value, str) or not value):
        raise ValueError(f"{field_name} must be a non-empty string or None.")


def _validate_reason(value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("handoff reason must be a non-empty string.")


def _policy_rejection(reason: str) -> HandoffPolicyProblem:
    return HandoffPolicyProblem(
        stop_category=StopCategory.SAFETY_VIOLATION,
        reason=reason,
    )


__all__ = [
    "HandoffAcceptanceRequest",
    "HandoffAcceptanceResult",
    "HandoffAcceptanceService",
    "HandoffAccepted",
    "HandoffAttemptEvidence",
    "HandoffPolicyProblem",
    "HandoffPolicyRequest",
    "HandoffRejected",
    "ReviewHandoffEvidence",
    "VerificationHandoffEvidence",
    "evaluate_handoff_policy",
]
