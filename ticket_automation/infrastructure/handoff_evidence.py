"""Filesystem-backed, ownership-checked handoff evidence adapter."""

from __future__ import annotations

import hashlib
from pathlib import Path

from ..application.agent_execution import (
    EXECUTION_EVIDENCE_FILE,
    AgentExecutionStatus,
    AgentTaskKind,
    InvocationStart,
)
from ..application.ports.handoff import FinalPatchReference
from ..application.ports.handoff_evidence import (
    DiagnosticHandoffAttempt,
    HandoffAttemptEvidence,
    HandoffEvidenceRead,
    HandoffEvidenceRequest,
    ReviewHandoffEvidence,
    VerificationHandoffEvidence,
)
from ..attempts import (
    AttemptError,
    AttemptRecord,
    attempt_artifact_layout,
    load_attempt_records,
    require_stage_attempt,
    update_attempt,
)
from ..domain.task_results import ResultValidationError
from ..execution_evidence import read_execution_evidence
from ..models import AttemptPhase, AttemptStatus, VerificationStatus
from ..persistence_codecs import (
    PersistenceCodecError,
    read_implementation_result,
    read_review_result,
)
from ..verification_evidence import read_verification_source_fingerprint

_AGENT_TASK_BY_PHASE = {
    AttemptPhase.IMPLEMENTING: AgentTaskKind.IMPLEMENTATION,
    AttemptPhase.REVIEWING: AgentTaskKind.REVIEW,
    AttemptPhase.CORRECTING: AgentTaskKind.CORRECTION,
}
_PREPARATION_DIAGNOSTIC_REASON = (
    "Preparation attempt history is diagnostic and does not authorize final handoff."
)


class FileSystemHandoffEvidenceStore:
    def revalidate_run(self, request: HandoffEvidenceRequest) -> None:
        if request.run_ownership is None:
            return
        owned_path = request.run_ownership.validate()
        if request.run_dir.absolute() != owned_path:
            raise RuntimeError(
                "Final handoff run path does not match its configured owner."
            )

    def bind_reporting_workspace(
        self,
        request: HandoffEvidenceRequest,
        fingerprint: str,
    ) -> None:
        if request.attempt is None:
            records = load_attempt_records(
                request.run_dir, run_ownership=request.run_ownership
            )
            matches = tuple(
                item
                for item in records
                if item.phase is AttemptPhase.REPORTING
                and item.status is AttemptStatus.STARTED
            )
            if len(matches) != 1:
                raise AttemptError(
                    "Reporting handoff requires exactly one active reporting attempt."
                )
            update_attempt(
                matches[0],
                before_workspace_fingerprint=fingerprint,
                run_ownership=request.run_ownership,
            )
            return
        attempt = require_stage_attempt(
            request.run_dir,
            request.attempt,
            phase=AttemptPhase.REPORTING,
            run_ownership=request.run_ownership,
        )
        if attempt.before_workspace_fingerprint != fingerprint:
            raise AttemptError(
                "Workspace changed after the controller started reporting."
            )

    def read(self, request: HandoffEvidenceRequest) -> HandoffEvidenceRead:
        record = request.run_record
        attempt_problem: str | None = None
        verification_problem: str | None = None
        review_problem: str | None = None
        verification = None
        review = None
        try:
            attempt_records = load_attempt_records(
                request.run_dir, run_ownership=request.run_ownership
            )
            attempts, diagnostic_attempts, attempt_problem = _select_attempt_evidence(
                attempt_records
            )
            if attempt_problem is None:
                attempt_problem = _agent_evidence_problem(request, attempt_records)
        except (AttemptError, OSError, TypeError, ValueError) as error:
            attempt_records = ()
            attempts = ()
            diagnostic_attempts = ()
            attempt_problem = (
                f"Attempt evidence is invalid before human handoff: {error}"
            )
        if attempt_problem is None:
            verification_attempt = _latest(attempts, AttemptPhase.VERIFYING)
            if verification_attempt is None:
                verification_problem = "Deterministic verification evidence is not passing: missing evidence."
            elif verification_attempt.status is not AttemptStatus.COMPLETED:
                verification_problem = (
                    "Deterministic verification evidence is incomplete."
                )
            else:
                try:
                    fingerprint = read_verification_source_fingerprint(
                        request.run_dir,
                        record,
                        expected_statuses=frozenset({VerificationStatus.PASS}),
                        verification_commands=record.resolved_policy.verification_commands,
                        require_all_commands_pass=True,
                        require_authoritative_pass=True,
                        expected_command_cwd=Path(record.target_repository_path),
                        expected_attempt_sequence=verification_attempt.sequence,
                        expected_round_index=record.current_correction_round,
                        run_ownership=request.run_ownership,
                    )
                    before = verification_attempt.before_workspace_fingerprint
                    if before is None:
                        raise ValueError("verification attempt fingerprint is missing")
                    verification = VerificationHandoffEvidence(
                        verification_attempt.sequence, before, fingerprint
                    )
                except (TypeError, ValueError) as error:
                    verification_problem = (
                        "Deterministic verification evidence is not passing: "
                        + str(error)
                    )
        if attempt_problem is None:
            review_attempt = _latest(attempts, AttemptPhase.REVIEWING)
            if review_attempt is None:
                review_problem = "Final independent review evidence is missing."
            elif review_attempt.status is not AttemptStatus.COMPLETED:
                review_problem = "Final independent review evidence is incomplete."
            else:
                try:
                    attempt_record = next(
                        item
                        for item in attempt_records
                        if item.sequence == review_attempt.sequence
                    )
                    result = read_review_result(
                        request.run_dir,
                        attempt_record,
                        run_ownership=request.run_ownership,
                    )
                    if result is None:
                        raise PersistenceCodecError(
                            "Final independent review result artifact is missing."
                        )
                    review = ReviewHandoffEvidence(
                        review_attempt.sequence,
                        review_attempt.before_workspace_fingerprint,
                        review_attempt.after_workspace_fingerprint,
                        result.verdict,
                    )
                except (
                    AttemptError,
                    OSError,
                    PersistenceCodecError,
                    ResultValidationError,
                    TypeError,
                    ValueError,
                ) as error:
                    review_problem = (
                        "Final independent review evidence is invalid: " + str(error)
                    )
        return HandoffEvidenceRead(
            attempts=attempts,
            verification=verification,
            review=review,
            attempt_problem=attempt_problem,
            verification_problem=verification_problem,
            review_problem=review_problem,
            diagnostic_attempts=diagnostic_attempts,
        )

    def validate_final_patch(
        self,
        request: HandoffEvidenceRequest,
        patch: FinalPatchReference,
        *,
        expected_destination: Path,
    ) -> None:
        if not isinstance(patch, FinalPatchReference):
            raise TypeError("Patch capture returned an invalid reference type.")
        expected = expected_destination.absolute()
        if patch.path.absolute() != expected:
            raise ValueError("Patch capture returned an unexpected artifact path.")
        self.revalidate_run(request)
        if request.run_ownership is None:
            payload = expected.read_bytes()
        else:
            owned = request.run_ownership.validate_descendant(expected)
            payload = request.run_ownership.read_descendant(
                owned, lambda source: source.read_bytes()
            )
        self.revalidate_run(request)
        if hashlib.sha256(payload).hexdigest() != patch.sha256:
            raise ValueError("Patch capture returned an invalid artifact digest.")
        if len(payload) != patch.size_bytes:
            raise ValueError("Patch capture returned an invalid artifact size.")


def _agent_evidence_problem(
    request: HandoffEvidenceRequest,
    attempts: tuple[AttemptRecord, ...],
) -> str | None:
    for attempt in attempts:
        task_kind = _AGENT_TASK_BY_PHASE.get(attempt.phase)
        if task_kind is None or attempt.status is not AttemptStatus.COMPLETED:
            continue
        try:
            if attempt.execution_path != EXECUTION_EVIDENCE_FILE:
                raise ValueError(
                    "attempt does not reference neutral execution evidence"
                )
            layout = attempt_artifact_layout(
                request.run_dir,
                attempt,
                run_ownership=request.run_ownership,
            )
            evidence = read_execution_evidence(layout)
            expected = request.run_record.resolved_policy.task_policy(task_kind)
            if evidence.provider_id != expected.provider_id:
                raise ValueError("provider identity does not match resolved policy")
            if evidence.task_kind is not task_kind:
                raise ValueError("task kind does not match the attempt phase")
            if evidence.repository_access is not expected.repository_access:
                raise ValueError("repository access does not match resolved policy")
            if evidence.required_capabilities != expected.required_capabilities:
                raise ValueError("capabilities do not match resolved policy")
            if (
                evidence.status is not AgentExecutionStatus.SUCCESS
                or evidence.invocation_start is not InvocationStart.STARTED
                or not attempt.process_started
            ):
                raise ValueError("completed agent attempt is not a started success")
            if evidence.typed_result_artifact is None:
                raise ValueError("typed result artifact reference is missing")
            layout.resolve(evidence.typed_result_artifact, require_exists=True)
            if task_kind is AgentTaskKind.REVIEW:
                stage_result = read_review_result(
                    request.run_dir,
                    attempt,
                    run_ownership=request.run_ownership,
                )
            else:
                stage_result = read_implementation_result(
                    request.run_dir,
                    attempt,
                    run_ownership=request.run_ownership,
                )
            if stage_result is None or stage_result != evidence.typed_result:
                raise ValueError(
                    "typed stage result does not match neutral execution evidence"
                )
        except (AttemptError, OSError, RuntimeError, TypeError, ValueError) as error:
            return (
                "Agent execution evidence is invalid for attempt "
                f"{attempt.sequence}: {error}"
            )
    return None


def _attempt_evidence(record: AttemptRecord) -> HandoffAttemptEvidence:
    return HandoffAttemptEvidence(
        record.sequence,
        record.phase,
        record.status,
        record.before_workspace_fingerprint,
        record.after_workspace_fingerprint,
    )


def _select_attempt_evidence(
    records: tuple[AttemptRecord, ...],
) -> tuple[
    tuple[HandoffAttemptEvidence, ...],
    tuple[DiagnosticHandoffAttempt, ...],
    str | None,
]:
    authoritative: list[HandoffAttemptEvidence] = []
    diagnostics: list[DiagnosticHandoffAttempt] = []
    problem: str | None = None
    for record in records:
        if record.phase is AttemptPhase.PREPARING:
            diagnostics.append(
                DiagnosticHandoffAttempt(
                    sequence=record.sequence,
                    phase=record.phase,
                    status=record.status,
                    reason=_PREPARATION_DIAGNOSTIC_REASON,
                )
            )
            if authoritative:
                problem = (
                    "Preparation attempt evidence appears after handoff-relevant "
                    "history."
                )
            elif record.status in {
                AttemptStatus.FAILED,
                AttemptStatus.HUMAN_REQUIRED,
            }:
                problem = (
                    "Preparation attempt evidence contains a terminal outcome "
                    "before human handoff."
                )
            continue
        authoritative.append(_attempt_evidence(record))
    return tuple(authoritative), tuple(diagnostics), problem


def _latest(
    attempts: tuple[HandoffAttemptEvidence, ...], phase: AttemptPhase
) -> HandoffAttemptEvidence | None:
    matches = [item for item in attempts if item.phase is phase]
    return None if not matches else max(matches, key=lambda item: item.sequence)


__all__ = ["FileSystemHandoffEvidenceStore"]
