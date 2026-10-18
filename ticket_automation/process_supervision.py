"""Owned subprocess containment with bounded cleanup and output draining."""

from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Protocol

PROCESS_CLEANUP_SECONDS = 5.0
_READ_SIZE = 64 * 1024
_POLL_SECONDS = 0.01
_GRACEFUL_TERMINATION_SECONDS = 0.2
_COLLECTOR_SHUTDOWN_SECONDS = 0.1


class ProcessContainment(Protocol):
    """Ownership boundary for one invocation and all of its descendants."""

    def terminate(self) -> str: ...

    def active(self) -> bool: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class ProcessCleanupEvidence:
    outcome: str
    method: str | None
    tree_termination_confirmed: bool
    output_drained: bool
    duration_seconds: float


@dataclass(frozen=True)
class OwnedProcessResult:
    returncode: int | None
    stdout: bytes
    stderr: bytes
    timed_out: bool
    process_started: bool
    cleanup: ProcessCleanupEvidence
    infrastructure_error: str | None = None
    output_stopped: bool = False


class _OutputCollector:
    def __init__(
        self,
        stream: BinaryIO,
        *,
        name: str,
        sink: Callable[[bytes], bool] | None = None,
        stop_requested: threading.Event | None = None,
    ) -> None:
        self.stream = stream
        self.chunks: list[bytes] = []
        self.error: Exception | None = None
        self.sink = sink
        self.stop_requested = stop_requested
        self.lock = threading.Lock()
        self.cancel_requested = threading.Event()
        self.cancelled = False
        self.descriptor: int | None = None
        self.nonblocking = False
        try:
            self.descriptor = stream.fileno()
            os.set_blocking(self.descriptor, False)
            self.nonblocking = True
        except (AttributeError, OSError, ValueError):
            pass
        self.thread = threading.Thread(
            target=self._run,
            name=f"owned-process-{name}-reader",
            daemon=True,
        )

    def start(self) -> None:
        self.thread.start()

    def _run(self) -> None:
        try:
            while not self.cancel_requested.is_set():
                try:
                    if self.nonblocking:
                        assert self.descriptor is not None
                        chunk = os.read(self.descriptor, _READ_SIZE)
                    else:
                        read = getattr(self.stream, "read1", self.stream.read)
                        chunk = read(_READ_SIZE)
                except BlockingIOError:
                    self.cancel_requested.wait(_POLL_SECONDS)
                    continue
                except BrokenPipeError:
                    return
                if not chunk:
                    return
                if self.sink is None:
                    with self.lock:
                        self.chunks.append(chunk)
                else:
                    if not self.sink(chunk) and self.stop_requested is not None:
                        self.stop_requested.set()
        except (OSError, RuntimeError, ValueError) as error:
            if not self.cancel_requested.is_set():
                self.error = error
                if self.stop_requested is not None:
                    self.stop_requested.set()

    def cancel(self) -> bool:
        if not self.thread.is_alive():
            return True
        self.cancelled = True
        self.cancel_requested.set()
        if self.nonblocking:
            return True
        return _cancel_blocked_windows_thread(self.thread)

    def value(self) -> bytes:
        with self.lock:
            return b"".join(self.chunks)


class _PosixProcessGroup:
    def __init__(self, process: subprocess.Popen[bytes]) -> None:
        self.pgid = process.pid
        self.killed = False

    def terminate(self) -> str:
        selected_signal = signal.SIGKILL if self.killed else signal.SIGTERM
        try:
            os.killpg(self.pgid, selected_signal)
        except ProcessLookupError:
            pass
        self.killed = True
        return "posix-process-group"

    def active(self) -> bool:
        try:
            os.killpg(self.pgid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def close(self) -> None:
        pass


class _BasicLimitInformation(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", ctypes.c_uint32),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_uint32),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_uint32),
        ("SchedulingClass", ctypes.c_uint32),
    ]


class _IoCounters(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_ulonglong)
        for name in (
            "ReadOperationCount",
            "WriteOperationCount",
            "OtherOperationCount",
            "ReadTransferCount",
            "WriteTransferCount",
            "OtherTransferCount",
        )
    ]


class _ExtendedLimitInformation(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimitInformation),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _BasicAccountingInformation(ctypes.Structure):
    _fields_ = [
        ("TotalUserTime", ctypes.c_longlong),
        ("TotalKernelTime", ctypes.c_longlong),
        ("ThisPeriodTotalUserTime", ctypes.c_longlong),
        ("ThisPeriodTotalKernelTime", ctypes.c_longlong),
        ("TotalPageFaultCount", ctypes.c_uint32),
        ("TotalProcesses", ctypes.c_uint32),
        ("ActiveProcesses", ctypes.c_uint32),
        ("TotalTerminatedProcesses", ctypes.c_uint32),
    ]


class _WindowsJob:
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9

    def __init__(self, process: subprocess.Popen[bytes]) -> None:
        self.kernel32 = windows_kernel32()
        self.handle = self.kernel32.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            info = _ExtendedLimitInformation()
            info.BasicLimitInformation.LimitFlags = (
                self._JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            )
            if not self.kernel32.SetInformationJobObject(
                self.handle,
                self._JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                ctypes.byref(info),
                ctypes.sizeof(info),
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            if not self.kernel32.AssignProcessToJobObject(
                self.handle,
                ctypes.c_void_p(int(process._handle)),  # type: ignore[attr-defined]
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            resume_windows_process(process.pid)
        except BaseException:
            self.close()
            raise

    def terminate(self) -> str:
        if self.handle and not self.kernel32.TerminateJobObject(self.handle, 1):
            raise ctypes.WinError(ctypes.get_last_error())
        return "windows-job-object"

    def active(self) -> bool:
        if not self.handle:
            return False
        info = _BasicAccountingInformation()
        if not self.kernel32.QueryInformationJobObject(
            self.handle,
            1,
            ctypes.byref(info),
            ctypes.sizeof(info),
            None,
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return bool(info.ActiveProcesses)

    def close(self) -> None:
        if self.handle:
            self.kernel32.CloseHandle(self.handle)
            self.handle = None


class SingleProcessContainment:
    """Compatibility containment for Popen-shaped test doubles."""

    def __init__(self, process: object) -> None:
        self.process = process

    def terminate(self) -> str:
        self.process.kill()  # type: ignore[attr-defined]
        return "single-process-fallback"

    def active(self) -> bool:
        return getattr(self.process, "returncode", None) is None

    def close(self) -> None:
        pass


def containment_popen_options() -> dict[str, object]:
    """Return launch flags that allow containment before child work begins."""

    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_SUSPENDED", 0x4)}
    return {"start_new_session": True}


def contain_process(process: subprocess.Popen[bytes]) -> ProcessContainment:
    if not hasattr(process, "pid"):
        return SingleProcessContainment(process)
    if os.name == "nt":
        if not hasattr(process, "_handle"):
            return SingleProcessContainment(process)
        return _WindowsJob(process)
    return _PosixProcessGroup(process)


def run_owned_process(
    argv: tuple[str, ...],
    *,
    cwd: Path,
    timeout_seconds: float | None,
    cleanup_seconds: float = PROCESS_CLEANUP_SECONDS,
    monotonic: Callable[[], float] = time.monotonic,
    popen: Callable[..., subprocess.Popen[bytes]] | None = None,
    stdout_sink: Callable[[bytes], bool] | None = None,
    stderr_sink: Callable[[bytes], bool] | None = None,
    stdin: bytes | None = None,
    stdin_file: BinaryIO | None = None,
    env: Mapping[str, str] | None = None,
) -> OwnedProcessResult:
    """Run one command while owning descendants until confirmed cleanup."""

    if stdin is not None and stdin_file is not None:
        raise ValueError("stdin and stdin_file are mutually exclusive")
    owned_input_file = None
    if stdin is not None:
        owned_input_file = tempfile.TemporaryFile(  # noqa: SIM115 - finalizer.
            prefix="ticket-automation-process-input-"
        )
        owned_input_file.write(stdin)
        owned_input_file.seek(0)
    process_input = stdin_file if stdin_file is not None else owned_input_file
    popen_options: dict[str, object] = {
        "cwd": cwd,
        "stdin": subprocess.DEVNULL if process_input is None else process_input,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "shell": False,
        "env": env,
    }
    popen_options.update(containment_popen_options())
    started = monotonic()
    launcher = subprocess.Popen if popen is None else popen
    try:
        process = launcher(argv, **popen_options)
    except BaseException:
        if owned_input_file is not None:
            owned_input_file.close()
        raise
    containment: ProcessContainment | None = None
    collectors: tuple[_OutputCollector, _OutputCollector] | None = None
    output_stop_requested = threading.Event()
    try:
        try:
            containment = contain_process(process)
        except BaseException as error:
            cleanup = _cleanup_uncontained_process(
                process,
                deadline=monotonic() + cleanup_seconds,
                started=started,
                monotonic=monotonic,
            )
            if not isinstance(error, Exception):
                if not cleanup.tree_termination_confirmed or not cleanup.output_drained:
                    error.add_note("Owned process cleanup could not be confirmed.")
                raise
            return OwnedProcessResult(
                returncode=process.returncode,
                stdout=b"",
                stderr=b"",
                timed_out=False,
                process_started=True,
                cleanup=cleanup,
                infrastructure_error=f"process containment setup failed: {error}",
            )
        assert process.stdout is not None
        assert process.stderr is not None
        collectors = (
            _OutputCollector(
                process.stdout,
                name="stdout",
                sink=stdout_sink,
                stop_requested=output_stop_requested,
            ),
            _OutputCollector(
                process.stderr,
                name="stderr",
                sink=stderr_sink,
                stop_requested=output_stop_requested,
            ),
        )
        for collector in collectors:
            collector.start()
        deadline = None if timeout_seconds is None else started + timeout_seconds
        timed_out = False
        while process.poll() is None:
            if output_stop_requested.is_set():
                break
            if deadline is not None and monotonic() >= deadline:
                timed_out = True
                break
            wait_seconds = _POLL_SECONDS
            if deadline is not None:
                wait_seconds = min(wait_seconds, max(0.0, deadline - monotonic()))
            threading.Event().wait(wait_seconds)
        cleanup = _cleanup_contained_process(
            process,
            containment,
            collectors,
            deadline=monotonic() + cleanup_seconds,
            terminate_tree=timed_out or output_stop_requested.is_set(),
            monotonic=monotonic,
        )
        collector_error = next(
            (
                collector.error
                for collector in collectors
                if collector.error is not None
            ),
            None,
        )
        return OwnedProcessResult(
            returncode=process.returncode,
            stdout=collectors[0].value(),
            stderr=collectors[1].value(),
            timed_out=timed_out,
            process_started=True,
            cleanup=cleanup,
            infrastructure_error=(
                None
                if collector_error is None
                else f"output capture failed: {collector_error}"
            ),
            output_stopped=output_stop_requested.is_set(),
        )
    except BaseException as error:
        if containment is not None:
            cleanup = _cleanup_contained_process(
                process,
                containment,
                () if collectors is None else collectors,
                deadline=monotonic() + cleanup_seconds,
                terminate_tree=True,
                monotonic=monotonic,
            )
            if not cleanup.tree_termination_confirmed or not cleanup.output_drained:
                error.add_note("Owned process cleanup could not be confirmed.")
        raise
    finally:
        if containment is not None:
            try:
                containment.close()
            except (OSError, RuntimeError):
                pass
        if owned_input_file is not None:
            try:
                owned_input_file.close()
            except (OSError, ValueError):
                pass


def _cleanup_contained_process(
    process: subprocess.Popen[bytes],
    containment: ProcessContainment,
    collectors: tuple[_OutputCollector, ...],
    *,
    deadline: float,
    terminate_tree: bool,
    monotonic: Callable[[], float],
) -> ProcessCleanupEvidence:
    started = monotonic()
    collector_reserve = min(
        _COLLECTOR_SHUTDOWN_SECONDS,
        max(0.0, deadline - started) / 2,
    )
    process_deadline = deadline - collector_reserve if collectors else deadline
    method: str | None = None
    termination_failed = False
    reaped = _reap_process(process, deadline=monotonic(), monotonic=monotonic)
    try:
        active = containment.active()
    except (OSError, RuntimeError):
        active = True
        termination_failed = True
    if active:
        terminate_tree = True
    if terminate_tree:
        try:
            method = containment.terminate()
        except (OSError, RuntimeError):
            method = "termination-failed"
            termination_failed = True
            try:
                process.kill()
            except (OSError, RuntimeError):
                pass
        graceful_deadline = min(
            process_deadline, monotonic() + _GRACEFUL_TERMINATION_SECONDS
        )
        active = _wait_for_inactive(
            containment,
            deadline=graceful_deadline,
            monotonic=monotonic,
        )
        if active and monotonic() < process_deadline:
            try:
                method = containment.terminate()
            except (OSError, RuntimeError):
                method = "termination-failed"
                termination_failed = True
                try:
                    process.kill()
                except (OSError, RuntimeError):
                    pass
    reaped = (
        _reap_process(process, deadline=process_deadline, monotonic=monotonic) or reaped
    )
    active = _containment_active(containment)
    output_drained = _finish_output_collection(
        collectors,
        deadline=deadline,
        monotonic=monotonic,
    )
    if not collectors:
        for stream in (process.stdout, process.stderr):
            if stream is None:
                continue
            try:
                stream.close()
            except (OSError, ValueError):
                output_drained = False
    confirmed = bool(not active and reaped and not termination_failed)
    return ProcessCleanupEvidence(
        outcome="completed" if confirmed and output_drained else "incomplete",
        method=method,
        tree_termination_confirmed=confirmed,
        output_drained=output_drained,
        duration_seconds=max(0.0, monotonic() - started),
    )


def _finish_output_collection(
    collectors: tuple[_OutputCollector, ...],
    *,
    deadline: float,
    monotonic: Callable[[], float],
) -> bool:
    remaining = max(0.0, deadline - monotonic())
    cancellation_window = min(
        _COLLECTOR_SHUTDOWN_SECONDS / 2,
        remaining / 2,
    )
    _join_collectors(
        collectors,
        deadline=deadline - cancellation_window,
        monotonic=monotonic,
    )
    cancellation_succeeded = True
    for collector in collectors:
        if collector.thread.is_alive():
            cancellation_succeeded = collector.cancel() and cancellation_succeeded
    _join_collectors(collectors, deadline=deadline, monotonic=monotonic)

    output_drained = cancellation_succeeded and all(
        not collector.thread.is_alive()
        and collector.error is None
        and not collector.cancelled
        for collector in collectors
    )
    for collector in collectors:
        if collector.thread.is_alive():
            output_drained = False
            continue
        try:
            collector.stream.close()
        except (OSError, ValueError):
            if not collector.stream.closed:
                output_drained = False
    return output_drained


def _join_collectors(
    collectors: tuple[_OutputCollector, ...],
    *,
    deadline: float,
    monotonic: Callable[[], float],
) -> None:
    while monotonic() < deadline:
        active = tuple(
            collector
            for collector in collectors
            if collector.thread.ident is not None and collector.thread.is_alive()
        )
        if not active:
            return
        for collector in active:
            collector.thread.join(min(_POLL_SECONDS, max(0.0, deadline - monotonic())))


def _cancel_blocked_windows_thread(thread: threading.Thread) -> bool:
    if os.name != "nt" or thread.native_id is None:
        return os.name != "nt"
    kernel32 = windows_kernel32()
    handle = kernel32.OpenThread(0x0001, False, thread.native_id)
    if not handle:
        return False
    try:
        if kernel32.CancelSynchronousIo(handle):
            return True
        return ctypes.get_last_error() == 1168
    finally:
        kernel32.CloseHandle(handle)


def _cleanup_uncontained_process(
    process: subprocess.Popen[bytes],
    *,
    deadline: float,
    started: float,
    monotonic: Callable[[], float],
) -> ProcessCleanupEvidence:
    termination_failed = False
    try:
        process.kill()
    except (OSError, RuntimeError):
        termination_failed = True
    reaped = _reap_process(process, deadline=deadline, monotonic=monotonic)
    streams_closed = True
    for name in ("stdout", "stderr", "stdin"):
        stream = getattr(process, name, None)
        if stream is None:
            continue
        try:
            stream.close()
        except (OSError, RuntimeError, ValueError):
            streams_closed = False
    confirmed = bool(reaped and not termination_failed)
    return ProcessCleanupEvidence(
        outcome="completed" if confirmed and streams_closed else "incomplete",
        method="single-process-fallback",
        tree_termination_confirmed=confirmed,
        output_drained=streams_closed,
        duration_seconds=max(0.0, monotonic() - started),
    )


def _wait_for_inactive(
    containment: ProcessContainment,
    *,
    deadline: float,
    monotonic: Callable[[], float],
) -> bool:
    while monotonic() < deadline:
        try:
            if not containment.active():
                return False
        except (OSError, RuntimeError):
            return True
        threading.Event().wait(min(_POLL_SECONDS, max(0.0, deadline - monotonic())))
    return _containment_active(containment)


def _containment_active(containment: ProcessContainment) -> bool:
    try:
        return containment.active()
    except (OSError, RuntimeError):
        return True


def _reap_process(
    process: subprocess.Popen[bytes],
    *,
    deadline: float,
    monotonic: Callable[[], float],
) -> bool:
    try:
        process.wait(timeout=max(0.0, deadline - monotonic()))
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return False
    return process.returncode is not None


def resume_windows_process(pid: int) -> None:
    kernel32 = windows_kernel32()

    class ThreadEntry(ctypes.Structure):
        _fields_ = [
            ("dwSize", ctypes.c_uint32),
            ("cntUsage", ctypes.c_uint32),
            ("th32ThreadID", ctypes.c_uint32),
            ("th32OwnerProcessID", ctypes.c_uint32),
            ("tpBasePri", ctypes.c_long),
            ("tpDeltaPri", ctypes.c_long),
            ("dwFlags", ctypes.c_uint32),
        ]

    snapshot = kernel32.CreateToolhelp32Snapshot(0x00000004, 0)
    invalid = ctypes.c_void_p(-1).value
    if snapshot == invalid:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        entry = ThreadEntry()
        entry.dwSize = ctypes.sizeof(entry)
        found = kernel32.Thread32First(snapshot, ctypes.byref(entry))
        while found:
            if entry.th32OwnerProcessID == pid:
                thread = kernel32.OpenThread(0x0002, False, entry.th32ThreadID)
                if not thread:
                    raise ctypes.WinError(ctypes.get_last_error())
                try:
                    if kernel32.ResumeThread(thread) == 0xFFFFFFFF:
                        raise ctypes.WinError(ctypes.get_last_error())
                finally:
                    kernel32.CloseHandle(thread)
                return
            found = kernel32.Thread32Next(snapshot, ctypes.byref(entry))
        raise RuntimeError("Could not find the suspended process thread.")
    finally:
        kernel32.CloseHandle(snapshot)


def windows_kernel32():
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    void_p = ctypes.c_void_p
    kernel32.CreateJobObjectW.argtypes = (void_p, ctypes.c_wchar_p)
    kernel32.CreateJobObjectW.restype = void_p
    kernel32.SetInformationJobObject.argtypes = (
        void_p,
        ctypes.c_int,
        void_p,
        ctypes.c_uint32,
    )
    kernel32.SetInformationJobObject.restype = ctypes.c_int
    kernel32.AssignProcessToJobObject.argtypes = (void_p, void_p)
    kernel32.AssignProcessToJobObject.restype = ctypes.c_int
    kernel32.TerminateJobObject.argtypes = (void_p, ctypes.c_uint32)
    kernel32.TerminateJobObject.restype = ctypes.c_int
    kernel32.QueryInformationJobObject.argtypes = (
        void_p,
        ctypes.c_int,
        void_p,
        ctypes.c_uint32,
        void_p,
    )
    kernel32.QueryInformationJobObject.restype = ctypes.c_int
    kernel32.CloseHandle.argtypes = (void_p,)
    kernel32.CloseHandle.restype = ctypes.c_int
    kernel32.CreateToolhelp32Snapshot.argtypes = (ctypes.c_uint32, ctypes.c_uint32)
    kernel32.CreateToolhelp32Snapshot.restype = void_p
    kernel32.Thread32First.argtypes = (void_p, void_p)
    kernel32.Thread32First.restype = ctypes.c_int
    kernel32.Thread32Next.argtypes = (void_p, void_p)
    kernel32.Thread32Next.restype = ctypes.c_int
    kernel32.OpenThread.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32)
    kernel32.OpenThread.restype = void_p
    kernel32.ResumeThread.argtypes = (void_p,)
    kernel32.ResumeThread.restype = ctypes.c_uint32
    kernel32.CancelSynchronousIo.argtypes = (void_p,)
    kernel32.CancelSynchronousIo.restype = ctypes.c_int
    return kernel32


__all__ = [
    "PROCESS_CLEANUP_SECONDS",
    "OwnedProcessResult",
    "ProcessCleanupEvidence",
    "ProcessContainment",
    "SingleProcessContainment",
    "contain_process",
    "containment_popen_options",
    "run_owned_process",
]
