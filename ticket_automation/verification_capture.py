"""Bounded, attempt-owned verification output capture."""

from __future__ import annotations

import hashlib
import tempfile
import threading
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import BinaryIO

from .config import VerificationOutputSettings
from .persistence import atomic_copy_file


class OutputLimitReason(StrEnum):
    COMMAND = "COMMAND_OUTPUT_LIMIT_EXCEEDED"
    ROUND = "ROUND_OUTPUT_LIMIT_EXCEEDED"


class VerificationCaptureError(OSError):
    """Raised when attempt-owned output cannot be opened or finalized."""


@dataclass(frozen=True)
class VerificationStreamCapture:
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


class VerificationRoundOutputBudget:
    """Serialize allocation across stdout/stderr readers and all round commands."""

    def __init__(self, policy: VerificationOutputSettings) -> None:
        self.policy = policy
        self.retained_bytes = 0
        self._lock = threading.Lock()

    def retain(self, sink: _StreamSink, chunk: bytes) -> bool:
        """Retain an allowed prefix; return false after the first excess byte."""

        with self._lock:
            if sink.session.limit_reason is not None or sink.session.capture_failure:
                return False
            command_remaining = max(
                0,
                self.policy.max_bytes_per_command - sink.session.retained_bytes,
            )
            round_remaining = max(
                0,
                self.policy.max_bytes_per_round - self.retained_bytes,
            )
            allowed = min(len(chunk), command_remaining, round_remaining)
            if allowed:
                try:
                    sink._retain(chunk[:allowed])
                except (OSError, ValueError) as error:
                    sink.session.capture_failure = f"{type(error).__name__}: {error}"
                    return False
                sink.session.retained_bytes += allowed
                self.retained_bytes += allowed
            if allowed == len(chunk):
                return True
            sink.session.limit_reason = (
                OutputLimitReason.COMMAND
                if command_remaining <= round_remaining
                else OutputLimitReason.ROUND
            )
            return False


class _StreamSink:
    def __init__(
        self,
        session: VerificationCaptureSession,
        path: Path,
        relative_path: str,
    ) -> None:
        self.session = session
        self.path = path
        self.relative_path = relative_path
        self.file: BinaryIO = path.open("xb", buffering=0)
        self.digest = hashlib.sha256()
        self.observed_bytes = 0
        self.retained_bytes = 0
        window = session.policy.excerpt_bytes_per_stream
        self._head_limit = max(1, window // 4)
        self._tail_limit = max(1, window)
        self._head = bytearray()
        self._tail = bytearray()
        self._closed = False

    def __call__(self, chunk: bytes) -> bool:
        self.observed_bytes += len(chunk)
        return self.session.round_budget.retain(self, chunk)

    def _retain(self, chunk: bytes) -> None:
        written = self.file.write(chunk)
        if written != len(chunk):
            raise OSError(
                f"short verification log write: expected {len(chunk)}, wrote {written}"
            )
        self.digest.update(chunk)
        self.retained_bytes += len(chunk)
        if len(self._head) < self._head_limit:
            needed = self._head_limit - len(self._head)
            self._head.extend(chunk[:needed])
        self._tail.extend(chunk)
        if len(self._tail) > self._tail_limit:
            del self._tail[: len(self._tail) - self._tail_limit]

    def close(self) -> str | None:
        if self._closed:
            return None
        self._closed = True
        try:
            self.file.flush()
            self.file.close()
        except OSError as error:
            try:
                self.file.close()
            except OSError:
                pass
            return f"{type(error).__name__}: {error}"
        return None

    def evidence(
        self,
        *,
        raw_complete: bool,
        capture_failure: str | None,
    ) -> VerificationStreamCapture:
        excerpt, excerpt_truncated = render_verification_excerpt(
            head=bytes(self._head),
            tail=bytes(self._tail),
            retained_bytes=self.retained_bytes,
            max_bytes=self.session.policy.excerpt_bytes_per_stream,
        )
        return VerificationStreamCapture(
            path=self.relative_path,
            retained_bytes=self.retained_bytes,
            sha256=self.digest.hexdigest(),
            observed_bytes=self.observed_bytes,
            raw_complete=raw_complete,
            raw_truncated=not raw_complete,
            capture_failure=capture_failure,
            excerpt=excerpt,
            excerpt_truncated=excerpt_truncated,
            excerpt_max_bytes=self.session.policy.excerpt_bytes_per_stream,
        )


class VerificationCaptureSession:
    """One command's two authoritative raw log writers."""

    def __init__(
        self,
        *,
        directory: Path,
        ordinal: int,
        policy: VerificationOutputSettings,
        round_budget: VerificationRoundOutputBudget,
        temporary_owner: tempfile.TemporaryDirectory[str] | None = None,
    ) -> None:
        self.policy = policy
        self.round_budget = round_budget
        self.retained_bytes = 0
        self.limit_reason: OutputLimitReason | None = None
        self.capture_failure: str | None = None
        self._temporary_owner = temporary_owner
        directory.mkdir(parents=True, exist_ok=True)
        stdout_name = f"command-{ordinal:03d}.stdout.log"
        stderr_name = f"command-{ordinal:03d}.stderr.log"
        self.stdout = _StreamSink(self, directory / stdout_name, stdout_name)
        try:
            self.stderr = _StreamSink(self, directory / stderr_name, stderr_name)
        except BaseException:
            self.stdout.close()
            raise
        self._finalized: (
            tuple[VerificationStreamCapture, VerificationStreamCapture] | None
        ) = None

    @classmethod
    def temporary(
        cls,
        policy: VerificationOutputSettings,
        *,
        ordinal: int = 1,
        round_budget: VerificationRoundOutputBudget | None = None,
    ) -> VerificationCaptureSession:
        owner = tempfile.TemporaryDirectory(prefix="ticket-automation-verification-")
        return cls(
            directory=Path(owner.name),
            ordinal=ordinal,
            policy=policy,
            round_budget=round_budget or VerificationRoundOutputBudget(policy),
            temporary_owner=owner,
        )

    def retain_legacy_text(self, stdout: str, stderr: str) -> None:
        """Adapt bounded stage test doubles without changing production transport."""

        for sink, value in ((self.stdout, stdout), (self.stderr, stderr)):
            data = value.encode("utf-8")
            if data:
                sink(data)

    def finalize(
        self,
        *,
        process_completed: bool,
        output_drained: bool,
        external_failure: str | None = None,
    ) -> tuple[VerificationStreamCapture, VerificationStreamCapture]:
        if self._finalized is not None:
            return self._finalized
        failures = [
            value for value in (self.capture_failure, external_failure) if value
        ]
        close_failures = [self.stdout.close(), self.stderr.close()]
        failures.extend(value for value in close_failures if value)
        failure = "; ".join(failures) or None
        if failure is not None:
            self.capture_failure = failure
        complete = bool(
            process_completed
            and output_drained
            and self.limit_reason is None
            and failure is None
        )
        self._finalized = (
            self.stdout.evidence(raw_complete=complete, capture_failure=failure),
            self.stderr.evidence(raw_complete=complete, capture_failure=failure),
        )
        return self._finalized

    def cleanup_temporary(self) -> None:
        """Close and remove storage owned by ``temporary()``."""

        owner = self._temporary_owner
        if owner is None:
            return
        self.stdout.close()
        self.stderr.close()
        owner.cleanup()
        self._temporary_owner = None

    def publish_to(self, directory: Path) -> None:
        """Publish finalized raw logs to their authoritative attempt directory."""

        if self._finalized is None:
            raise VerificationCaptureError(
                "verification capture must be finalized before publication"
            )
        atomic_copy_file(self.stdout.path, directory / self.stdout.relative_path)
        atomic_copy_file(self.stderr.path, directory / self.stderr.relative_path)


_EXCERPT_MARKER = b"\n... <middle omitted; inspect owned raw artifact> ...\n"


def render_verification_excerpt(
    *,
    head: bytes,
    tail: bytes,
    retained_bytes: int,
    max_bytes: int,
) -> tuple[str, bool]:
    if retained_bytes == 0:
        return "", False
    if retained_bytes <= len(head):
        rendered = head.decode("utf-8", errors="replace")
        fitted = _fit_utf8(rendered, max_bytes)
        return fitted, len(fitted.encode("utf-8")) < len(rendered.encode("utf-8"))

    marker = _fit_utf8(_EXCERPT_MARKER.decode("ascii"), max_bytes)
    marker_size = len(marker.encode("utf-8"))
    available = max(0, max_bytes - marker_size)
    head_budget = available // 4
    tail_budget = available - head_budget
    rendered_head = _fit_utf8(head.decode("utf-8", errors="replace"), head_budget)
    rendered_tail = _fit_utf8(
        tail.decode("utf-8", errors="replace"), tail_budget, tail=True
    )
    rendered = rendered_head + marker + rendered_tail
    return _fit_utf8(rendered, max_bytes), True


def _fit_utf8(value: str, max_bytes: int, *, tail: bool = False) -> str:
    if max_bytes <= 0:
        return ""
    encoded = value.encode("utf-8")
    if len(encoded) <= max_bytes:
        return value
    selected = encoded[-max_bytes:] if tail else encoded[:max_bytes]
    while selected:
        try:
            return selected.decode("utf-8")
        except UnicodeDecodeError as error:
            selected = (
                selected[error.end :]
                if tail and error.start == 0
                else selected[: error.start]
            )
    return ""


__all__ = [
    "OutputLimitReason",
    "VerificationCaptureError",
    "VerificationCaptureSession",
    "VerificationRoundOutputBudget",
    "VerificationStreamCapture",
    "render_verification_excerpt",
]
