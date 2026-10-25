"""Concrete bounded subprocess execution for deterministic verification."""

from __future__ import annotations

from collections.abc import Callable

from ..application.ports.verification import (
    VerificationProcessCommand,
    VerificationProcessInfrastructureFailed,
    VerificationProcessInfrastructureFailure,
    VerificationProcessResult,
    VerificationProcessTimedOut,
    VerificationProcessTimeout,
)
from ..config import VerificationOutputSettings
from ..process_supervision import OwnedProcessResult, run_owned_process
from ..verification_capture import VerificationCaptureSession


class SubprocessVerificationRunner:
    """Execute verification commands through the shared safe process supervisor."""

    def __init__(
        self,
        *,
        supervisor: Callable[..., OwnedProcessResult] = run_owned_process,
    ) -> None:
        self._supervisor = supervisor

    def run(
        self,
        command: VerificationProcessCommand,
        *,
        timeout_seconds: float | None,
    ) -> VerificationProcessResult:
        owns_capture = command.capture is None
        capture = command.capture or VerificationCaptureSession.temporary(
            VerificationOutputSettings()
        )
        if not isinstance(capture, VerificationCaptureSession):
            raise TypeError("verification capture must be a VerificationCaptureSession")
        try:
            process = self._supervisor(
                command.argv,
                cwd=command.cwd,
                timeout_seconds=timeout_seconds,
                stdout_sink=capture.stdout,
                stderr_sink=capture.stderr,
            )
            cleanup_confirmed = bool(
                process.cleanup.tree_termination_confirmed
                and process.cleanup.output_drained
            )
            captures = capture.finalize(
                process_completed=not process.timed_out
                and process.returncode is not None,
                output_drained=process.cleanup.output_drained,
                external_failure=process.infrastructure_error,
            )
            stdout = captures[0].excerpt
            stderr = captures[1].excerpt
            if (
                capture.capture_failure is not None
                or process.infrastructure_error is not None
                or not cleanup_confirmed
            ):
                detail = (
                    capture.capture_failure
                    or process.infrastructure_error
                    or "verification process cleanup could not be confirmed"
                )
                raise VerificationProcessInfrastructureFailed(
                    VerificationProcessInfrastructureFailure(
                        stdout=stdout,
                        stderr=stderr,
                        message=detail,
                        cleanup_confirmed=cleanup_confirmed,
                        capture_failed=capture.capture_failure is not None,
                        stdout_capture=captures[0],
                        stderr_capture=captures[1],
                    )
                )
            if process.timed_out:
                raise VerificationProcessTimedOut(
                    VerificationProcessTimeout(
                        stdout=stdout,
                        stderr=stderr,
                        timeout_seconds=float(timeout_seconds or 0),
                        stdout_capture=captures[0],
                        stderr_capture=captures[1],
                    )
                )
            assert process.returncode is not None
            return VerificationProcessResult(
                returncode=process.returncode,
                stdout=stdout,
                stderr=stderr,
                stdout_capture=captures[0],
                stderr_capture=captures[1],
                cleanup_confirmed=cleanup_confirmed,
            )
        finally:
            if owns_capture:
                capture.cleanup_temporary()


__all__ = ["SubprocessVerificationRunner"]
