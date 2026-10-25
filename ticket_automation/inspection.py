"""Finite shared budgets and typed failures for repository inspection."""

from __future__ import annotations

import multiprocessing
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .application.ports.inspection import InspectionIncomplete
from .process_output import BinaryProcessResult
from .process_supervision import ProcessCleanupEvidence, run_owned_process

DEFAULT_INSPECTION_TIMEOUT_SECONDS = 120
DEFAULT_INSPECTION_COMMAND_TIMEOUT_SECONDS = 30
INSPECTION_CLEANUP_SECONDS = 10.0
INSPECTION_DIAGNOSTIC_BYTES = 8192


@dataclass(frozen=True)
class InspectionPolicy:
    timeout_seconds: int = DEFAULT_INSPECTION_TIMEOUT_SECONDS
    command_timeout_seconds: int = DEFAULT_INSPECTION_COMMAND_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        for name in ("timeout_seconds", "command_timeout_seconds"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"inspection.{name} must be a positive integer.")
        if self.command_timeout_seconds > self.timeout_seconds:
            raise ValueError(
                "inspection.command_timeout_seconds must not exceed "
                "inspection.timeout_seconds."
            )


@dataclass
class InspectionBudget:
    """One absolute monotonic work deadline for a coherent inspection."""

    operation: str
    policy: InspectionPolicy = field(default_factory=InspectionPolicy)
    monotonic: Callable[[], float] = time.monotonic
    started: float = field(init=False)
    deadline: float = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.operation, str) or not self.operation.strip():
            raise ValueError("inspection operation must be non-empty.")
        self.started = self.monotonic()
        self.deadline = self.started + self.policy.timeout_seconds

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, self.monotonic() - self.started)

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, self.deadline - self.monotonic())

    def check(self, step: str) -> float:
        now = self.monotonic()
        if now >= self.deadline:
            raise InspectionFailure.expired(self, step=step)
        return self.deadline - now

    def command_allowance(self, step: str) -> float:
        return min(self.policy.command_timeout_seconds, self.check(step))

    def confirm_before_deadline(self, step: str) -> None:
        self.check(step)


@dataclass(frozen=True)
class InspectionFailure(InspectionIncomplete):
    operation: str
    step: str
    limit_seconds: float
    elapsed_seconds: float
    reason: str
    command: tuple[str, ...] | None = None
    stdout_diagnostic: str = ""
    stderr_diagnostic: str = ""
    cleanup: ProcessCleanupEvidence | None = None

    def __str__(self) -> str:
        command = "" if self.command is None else f" Command: {' '.join(self.command)}."
        cleanup = ""
        if self.cleanup is not None:
            certainty = (
                "confirmed"
                if self.cleanup.tree_termination_confirmed
                and self.cleanup.output_drained
                else "NOT confirmed"
            )
            cleanup = (
                f" Cleanup {certainty} in {self.cleanup.duration_seconds:.3f}s "
                f"({self.cleanup.outcome})."
            )
        diagnostic = self.stderr_diagnostic or self.stdout_diagnostic
        detail = "" if not diagnostic else f" Diagnostic: {diagnostic}"
        return (
            f"Repository inspection '{self.operation}' failed at {self.step}: "
            f"{self.reason} after {self.elapsed_seconds:.3f}s "
            f"(limit {self.limit_seconds:.3f}s).{command}{cleanup}{detail}"
        )

    @classmethod
    def expired(cls, budget: InspectionBudget, *, step: str) -> InspectionFailure:
        return cls(
            operation=budget.operation,
            step=step,
            limit_seconds=float(budget.policy.timeout_seconds),
            elapsed_seconds=budget.elapsed_seconds,
            reason="the shared operation deadline was reached",
        )


def run_inspection_command(
    args: Sequence[str],
    *,
    cwd: Path,
    budget: InspectionBudget,
    step: str,
    stdin: bytes | None = None,
    env: Mapping[str, str] | None = None,
) -> BinaryProcessResult:
    """Run a read-only command with descendant containment and bounded cleanup."""

    argv = tuple(args)
    budget.check(f"prepare {step}")
    stdout_diagnostic_bytes = bytearray()
    stderr = bytearray()

    def collect(target: bytearray, chunk: bytes) -> bool:
        if len(target) < INSPECTION_DIAGNOSTIC_BYTES:
            target.extend(chunk[: INSPECTION_DIAGNOSTIC_BYTES - len(target)])
        return True

    def collect_stdout(output: Any, chunk: bytes) -> bool:
        collect(stdout_diagnostic_bytes, chunk)
        return output.write(chunk) == len(chunk)

    input_context = (
        tempfile.TemporaryFile(  # noqa: SIM115 - entered below with output.
            prefix="ticket-automation-inspection-input-"
        )
        if stdin is not None
        else nullcontext(None)
    )
    with (
        tempfile.TemporaryFile(prefix="ticket-automation-inspection-") as output,
        input_context as input_file,
    ):
        if stdin is not None:
            assert input_file is not None
            for offset in range(0, len(stdin), 64 * 1024):
                budget.check(f"prepare input for {step}")
                input_file.write(stdin[offset : offset + 64 * 1024])
            input_file.seek(0)
            budget.confirm_before_deadline(f"prepare input for {step}")
        allowance = budget.command_allowance(step)
        result = run_owned_process(
            argv,
            cwd=cwd,
            timeout_seconds=allowance,
            cleanup_seconds=INSPECTION_CLEANUP_SECONDS,
            monotonic=budget.monotonic,
            stdout_sink=lambda chunk: collect_stdout(output, chunk),
            stderr_sink=lambda chunk: collect(stderr, chunk),
            stdin_file=input_file,
            env=env,
        )
        stdout_diagnostic = _diagnostic(bytes(stdout_diagnostic_bytes))
        stdout = b""
        if not result.timed_out and result.infrastructure_error is None:
            budget.check(step)
            output.seek(0)
            chunks: list[bytes] = []
            while True:
                budget.check(step)
                chunk = output.read(64 * 1024)
                if not chunk:
                    break
                chunks.append(chunk)
            stdout = b"".join(chunks)
    if result.timed_out:
        raise InspectionFailure(
            operation=budget.operation,
            step=step,
            command=argv,
            limit_seconds=allowance,
            elapsed_seconds=budget.elapsed_seconds,
            reason="the Git command deadline was reached",
            stdout_diagnostic=stdout_diagnostic,
            stderr_diagnostic=_diagnostic(bytes(stderr)),
            cleanup=result.cleanup,
        )
    if result.infrastructure_error is not None or result.output_stopped:
        raise InspectionFailure(
            operation=budget.operation,
            step=step,
            command=argv,
            limit_seconds=allowance,
            elapsed_seconds=budget.elapsed_seconds,
            reason=result.infrastructure_error or "output collection stopped",
            stdout_diagnostic=stdout_diagnostic,
            stderr_diagnostic=_diagnostic(bytes(stderr)),
            cleanup=result.cleanup,
        )
    if (
        not result.cleanup.tree_termination_confirmed
        or not result.cleanup.output_drained
    ):
        raise InspectionFailure(
            operation=budget.operation,
            step=step,
            command=argv,
            limit_seconds=allowance,
            elapsed_seconds=budget.elapsed_seconds,
            reason="process or stream cleanup could not be confirmed",
            stdout_diagnostic=stdout_diagnostic,
            stderr_diagnostic=_diagnostic(bytes(stderr)),
            cleanup=result.cleanup,
        )
    budget.confirm_before_deadline(step)
    return BinaryProcessResult(
        args=argv,
        returncode=-1 if result.returncode is None else result.returncode,
        stdout=stdout,
        stderr=bytes(stderr),
    )


def run_inspection_worker(
    function: Callable[..., Any],
    args: tuple[object, ...],
    *,
    budget: InspectionBudget,
    step: str,
) -> Any:
    """Run one blocking read unit out of process and adopt only timely results."""

    allowance = budget.check(step)
    context = multiprocessing.get_context(
        "spawn" if __import__("os").name == "nt" else "fork"
    )
    receiving, sending = context.Pipe(duplex=False)
    process = context.Process(
        target=_inspection_worker_entry,
        args=(sending, function, args),
        name="ticket-automation-inspection-worker",
        daemon=False,
    )
    payloads: list[tuple[bool, object, str]] = []
    receive_errors: list[BaseException] = []
    process_started = False
    receiver_started = False

    def receive_payload() -> None:
        try:
            payloads.append(receiving.recv())
        except BaseException as error:  # noqa: BLE001 - cleanup records pipe failure.
            receive_errors.append(error)

    receiver = threading.Thread(
        target=receive_payload,
        name="ticket-automation-inspection-worker-reader",
        daemon=True,
    )
    try:
        process.start()
        process_started = True
        sending.close()
        receiver.start()
        receiver_started = True
        while budget.monotonic() < budget.deadline:
            process.join(timeout=min(0.01, budget.remaining_seconds))
            if not process.is_alive() and not receiver.is_alive():
                break

        if payloads and not process.is_alive() and not receiver.is_alive():
            budget.confirm_before_deadline(step)
            receiving.close()
            ok, value, detail = payloads[0]
            if ok:
                return value
            if isinstance(value, Exception):
                raise value
            raise InspectionFailure(
                operation=budget.operation,
                step=step,
                limit_seconds=allowance,
                elapsed_seconds=budget.elapsed_seconds,
                reason=f"filesystem worker failed: {detail}",
            )
    except BaseException as error:
        try:
            sending.close()
        except OSError:
            pass
        cleanup = _cleanup_inspection_worker(
            process,
            receiving,
            receiver,
            process_started=process_started,
            receiver_started=receiver_started,
        )
        if not (cleanup.tree_termination_confirmed and cleanup.output_drained):
            error.add_note("Inspection worker cleanup could not be confirmed.")
        raise

    work_elapsed = budget.elapsed_seconds
    cleanup = _cleanup_inspection_worker(
        process,
        receiving,
        receiver,
        process_started=process_started,
        receiver_started=receiver_started,
    )
    if receive_errors and budget.monotonic() < budget.deadline:
        reason = (
            "filesystem worker result stream failed: "
            f"{type(receive_errors[0]).__name__}: {receive_errors[0]}"
        )
    else:
        reason = (
            "the shared operation deadline was reached"
            if budget.monotonic() >= budget.deadline
            else "the filesystem worker exited without an authoritative result"
        )
    raise InspectionFailure(
        operation=budget.operation,
        step=step,
        limit_seconds=allowance,
        elapsed_seconds=work_elapsed,
        reason=reason,
        cleanup=cleanup,
    )


def _cleanup_inspection_worker(
    process: multiprocessing.Process,
    receiving: Any,
    receiver: threading.Thread,
    *,
    process_started: bool,
    receiver_started: bool,
) -> ProcessCleanupEvidence:
    cleanup_started = time.monotonic()
    cleanup_deadline = cleanup_started + INSPECTION_CLEANUP_SECONDS
    method: str | None = None
    if process_started and process.is_alive():
        method = "worker-terminate"
        process.terminate()
    while (
        process_started and process.is_alive() and time.monotonic() < cleanup_deadline
    ):
        process.join(timeout=min(0.01, cleanup_deadline - time.monotonic()))
    if process_started and process.is_alive() and hasattr(process, "kill"):
        method = "worker-kill"
        process.kill()
        while process.is_alive() and time.monotonic() < cleanup_deadline:
            process.join(timeout=min(0.01, cleanup_deadline - time.monotonic()))
    try:
        receiving.close()
    except OSError:
        pass
    if receiver_started:
        receiver.join(timeout=max(0.0, cleanup_deadline - time.monotonic()))
    tree_confirmed = not process_started or not process.is_alive()
    output_drained = not receiver_started or not receiver.is_alive()
    return ProcessCleanupEvidence(
        outcome="completed" if tree_confirmed and output_drained else "incomplete",
        method=method,
        tree_termination_confirmed=tree_confirmed,
        output_drained=output_drained,
        duration_seconds=max(0.0, time.monotonic() - cleanup_started),
    )


def _inspection_worker_entry(
    connection: Any,
    function: Callable[..., Any],
    args: tuple[object, ...],
) -> None:
    try:
        connection.send((True, function(*args), ""))
    except BaseException as error:  # noqa: BLE001 - worker reports interruption.
        try:
            connection.send((False, error, f"{type(error).__name__}: {error}"))
        except (OSError, TypeError):
            connection.send((False, None, f"{type(error).__name__}: {error}"))
    finally:
        connection.close()


def _diagnostic(value: bytes) -> str:
    return value.decode("utf-8", errors="replace").replace("\r\n", "\n").strip()


__all__ = [
    "DEFAULT_INSPECTION_COMMAND_TIMEOUT_SECONDS",
    "DEFAULT_INSPECTION_TIMEOUT_SECONDS",
    "INSPECTION_CLEANUP_SECONDS",
    "InspectionBudget",
    "InspectionFailure",
    "InspectionPolicy",
    "run_inspection_command",
    "run_inspection_worker",
]
