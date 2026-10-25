"""Application-owned contract for authoritative handoff evidence reads."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ...attempts import StageAttempt
from ...domain.task_results import ReviewVerdict
from ...models import AttemptPhase, AttemptStatus
from ...run_ownership import RunOwnership
from ...runs import RunRecord
from .handoff import FinalPatchReference

_SHA256_RE = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class HandoffEvidenceRequest:
    run_dir: Path
    run_record: RunRecord
    attempt: StageAttempt | None = None
    run_ownership: RunOwnership | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.run_dir, Path):
            raise TypeError("run_dir must be a Path")
        if not isinstance(self.run_record, RunRecord):
            raise TypeError("run_record must be a RunRecord")
        if self.attempt is not None and not isinstance(self.attempt, StageAttempt):
            raise TypeError("attempt must be a StageAttempt or None")
        if self.run_ownership is not None and not isinstance(
            self.run_ownership, RunOwnership
        ):
            raise TypeError("run_ownership must be a RunOwnership or None")


@dataclass(frozen=True)
class VerificationHandoffEvidence:
    attempt_sequence: int
    before_workspace_fingerprint: str
    after_workspace_fingerprint: str

    def __post_init__(self) -> None:
        _sequence(self.attempt_sequence)
        _fingerprint(self.before_workspace_fingerprint)
        _fingerprint(self.after_workspace_fingerprint)


@dataclass(frozen=True)
class ReviewHandoffEvidence:
    attempt_sequence: int
    before_workspace_fingerprint: str | None
    after_workspace_fingerprint: str | None
    verdict: ReviewVerdict

    def __post_init__(self) -> None:
        _sequence(self.attempt_sequence)
        for value in (
            self.before_workspace_fingerprint,
            self.after_workspace_fingerprint,
        ):
            if value is not None:
                _fingerprint(value)
        if not isinstance(self.verdict, ReviewVerdict):
            raise TypeError("verdict must be a ReviewVerdict")


@dataclass(frozen=True)
class HandoffAttemptEvidence:
    sequence: int
    phase: AttemptPhase
    status: AttemptStatus
    before_workspace_fingerprint: str | None
    after_workspace_fingerprint: str | None

    def __post_init__(self) -> None:
        _sequence(self.sequence)
        if not isinstance(self.phase, AttemptPhase):
            raise TypeError("phase must be an AttemptPhase")
        if not isinstance(self.status, AttemptStatus):
            raise TypeError("status must be an AttemptStatus")
        for value in (
            self.before_workspace_fingerprint,
            self.after_workspace_fingerprint,
        ):
            if value is not None:
                _fingerprint(value)


@dataclass(frozen=True)
class HandoffEvidenceRead:
    attempts: tuple[HandoffAttemptEvidence, ...]
    verification: VerificationHandoffEvidence | None
    review: ReviewHandoffEvidence | None
    attempt_problem: str | None = None
    verification_problem: str | None = None
    review_problem: str | None = None


class HandoffEvidenceStore(Protocol):
    def revalidate_run(self, request: HandoffEvidenceRequest) -> None: ...

    def bind_reporting_workspace(
        self,
        request: HandoffEvidenceRequest,
        fingerprint: str,
    ) -> None: ...

    def read(self, request: HandoffEvidenceRequest) -> HandoffEvidenceRead: ...

    def validate_final_patch(
        self,
        request: HandoffEvidenceRequest,
        patch: FinalPatchReference,
        *,
        expected_destination: Path,
    ) -> None: ...


def _sequence(value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError("attempt sequence must be a positive integer")


def _fingerprint(value: str) -> None:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ValueError("workspace fingerprint must be a lowercase SHA-256 digest")


__all__ = [
    "HandoffAttemptEvidence",
    "HandoffEvidenceRead",
    "HandoffEvidenceRequest",
    "HandoffEvidenceStore",
    "ReviewHandoffEvidence",
    "VerificationHandoffEvidence",
]
