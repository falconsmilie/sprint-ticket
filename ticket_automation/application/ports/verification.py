"""Application-owned contract for deterministic verification execution."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol


class OutputLimitReason(StrEnum):
    COMMAND = "COMMAND_OUTPUT_LIMIT_EXCEEDED"
    ROUND = "ROUND_OUTPUT_LIMIT_EXCEEDED"


@dataclass(frozen=True)
class VerificationStreamCapture:
    """Immutable evidence describing one bounded process stream."""

    path: str
    retained_bytes: int
    sha256: str
    observed_bytes: int
    raw_complete: bool
    raw_truncated: bool
    capture_failure: str | None
    excerpt: str
    excerpt_truncated: bool
    excerpt_max_bytes: int

    def to_dict(self) -> dict[str, object]:
        return {
            "artifact": {
                "path": self.path,
                "retained_bytes": self.retained_bytes,
                "sha256": self.sha256,
            },
            "observed_bytes": self.observed_bytes,
            "raw_complete": self.raw_complete,
            "raw_truncated": self.raw_truncated,
            "capture_failure": self.capture_failure,
            "excerpt": self.excerpt,
            "excerpt_truncated": self.excerpt_truncated,
            "excerpt_max_bytes": self.excerpt_max_bytes,
        }


@dataclass(frozen=True)
class VerificationProcessCommand:
    argv: tuple[str, ...]
    cwd: Path
    capture: object | None = None


@dataclass(frozen=True)
class VerificationProcessResult:
    returncode: int
    stdout: str
    stderr: str
    cleanup_confirmed: bool = True
    stdout_capture: VerificationStreamCapture | None = None
    stderr_capture: VerificationStreamCapture | None = None


@dataclass(frozen=True)
class VerificationProcessTimeout:
    stdout: str
    stderr: str
    timeout_seconds: float
    stdout_capture: VerificationStreamCapture | None = None
    stderr_capture: VerificationStreamCapture | None = None


class VerificationProcessTimedOut(TimeoutError):
    def __init__(self, result: VerificationProcessTimeout):
        super().__init__(
            f"Verification command timed out after {result.timeout_seconds:g} seconds."
        )
        self.result = result


@dataclass(frozen=True)
class VerificationProcessInfrastructureFailure:
    stdout: str
    stderr: str
    message: str
    cleanup_confirmed: bool
    capture_failed: bool = False
    stdout_capture: VerificationStreamCapture | None = None
    stderr_capture: VerificationStreamCapture | None = None


class VerificationProcessInfrastructureFailed(RuntimeError):
    def __init__(self, result: VerificationProcessInfrastructureFailure):
        super().__init__(result.message)
        self.result = result


class VerificationProcessRunner(Protocol):
    def run(
        self,
        command: VerificationProcessCommand,
        *,
        timeout_seconds: float | None,
    ) -> VerificationProcessResult: ...


__all__ = [
    "OutputLimitReason",
    "VerificationProcessCommand",
    "VerificationProcessInfrastructureFailed",
    "VerificationProcessInfrastructureFailure",
    "VerificationProcessResult",
    "VerificationProcessRunner",
    "VerificationProcessTimedOut",
    "VerificationProcessTimeout",
    "VerificationStreamCapture",
]
