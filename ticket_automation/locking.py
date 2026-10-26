from __future__ import annotations

import errno
import hashlib
import os
import socket
import stat
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Self

from .application.ports.inspection import InspectionPolicy
from .inspection import (
    InspectionBudget,
    InspectionFailure,
    run_inspection_command,
    run_inspection_worker,
)
from .persistence import (
    CodecError,
    atomic_write_json,
    decode_json_object,
    read_json_object,
    timestamp_now,
)
from .process_output import decode_human_output

if os.name == "nt":
    import msvcrt
else:
    import fcntl


LOCKS_DIR_NAME = ".locks"
LOCK_METADATA_FORMAT = "ticket_automation.repository_lock"
LOCK_METADATA_SCHEMA_VERSION = 1
PENDING_RUN_ID = "<pending>"
_LOCK_ROOT_ENV = "_TICKET_AUTOMATION_LOCK_ROOT"
_MAX_LOCK_METADATA_BYTES = 64 * 1024
_LOCK_ISSUE_EXPLANATION_LIMIT = 512


class RepositoryLockError(RuntimeError):
    """Raised when another active process owns a target repository lock."""


@dataclass(frozen=True)
class RepositoryLockMetadata:
    run_id: str
    target_repository_path: str
    canonical_repository_identity: str
    owner_pid: int
    owner_hostname: str
    acquired_timestamp: str
    updated_timestamp: str
    current_state: str | None
    lock_file: Path
    metadata_file: Path

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": LOCK_METADATA_SCHEMA_VERSION,
            "format": LOCK_METADATA_FORMAT,
            "run_id": self.run_id,
            "target_repository_path": self.target_repository_path,
            "canonical_repository_identity": self.canonical_repository_identity,
            "owner_pid": self.owner_pid,
            "owner_hostname": self.owner_hostname,
            "acquired_timestamp": self.acquired_timestamp,
            "updated_timestamp": self.updated_timestamp,
            "current_state": self.current_state,
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        lock_file: Path,
        metadata_file: Path,
    ) -> RepositoryLockMetadata | None:
        if data.get("format") != LOCK_METADATA_FORMAT:
            return None
        if data.get("schema_version") != LOCK_METADATA_SCHEMA_VERSION:
            return None
        run_id = data.get("run_id")
        target_repository_path = data.get("target_repository_path")
        canonical_repository_identity = data.get("canonical_repository_identity")
        owner_pid = data.get("owner_pid")
        owner_hostname = data.get("owner_hostname")
        acquired_timestamp = data.get("acquired_timestamp")
        updated_timestamp = data.get("updated_timestamp")
        current_state = data.get("current_state")
        if not isinstance(run_id, str) or not run_id:
            return None
        if not isinstance(target_repository_path, str) or not target_repository_path:
            return None
        if (
            not isinstance(canonical_repository_identity, str)
            or not canonical_repository_identity
        ):
            return None
        if not isinstance(owner_pid, int) or isinstance(owner_pid, bool):
            return None
        if not isinstance(owner_hostname, str) or not owner_hostname:
            return None
        if not isinstance(acquired_timestamp, str) or not acquired_timestamp:
            return None
        if not isinstance(updated_timestamp, str) or not updated_timestamp:
            return None
        if current_state is not None and not isinstance(current_state, str):
            return None
        return cls(
            run_id=run_id,
            target_repository_path=target_repository_path,
            canonical_repository_identity=canonical_repository_identity,
            owner_pid=owner_pid,
            owner_hostname=owner_hostname,
            acquired_timestamp=acquired_timestamp,
            updated_timestamp=updated_timestamp,
            current_state=current_state,
            lock_file=lock_file,
            metadata_file=metadata_file,
        )


@dataclass(frozen=True)
class RepositoryLockInspectionIssue:
    entry: str
    explanation: str


@dataclass(frozen=True)
class RepositoryLockInventory:
    active_locks: tuple[RepositoryLockMetadata, ...]
    issues: tuple[RepositoryLockInspectionIssue, ...]

    @property
    def complete(self) -> bool:
        return not self.issues


@dataclass(frozen=True)
class _LockMetadataEntrySnapshot:
    name: str
    details: os.stat_result | None
    error: str | None = None


class RepositoryRunLock:
    def __init__(
        self,
        *,
        file_handle: Any,
        lock_file: Path,
        metadata_file: Path,
        canonical_repository_identity: str,
        target_repository_path: str,
        run_id: str | None,
        current_state: str | None,
        acquired_timestamp: str,
        clock: Callable[[], datetime] | None,
    ) -> None:
        self._file_handle = file_handle
        self._metadata_file = metadata_file
        self._lock_file = lock_file
        self._canonical_repository_identity = canonical_repository_identity
        self._target_repository_path = target_repository_path
        self._run_id = run_id or PENDING_RUN_ID
        self._current_state = current_state
        self._acquired_timestamp = acquired_timestamp
        self._clock = clock
        self._released = False
        self.update(run_id=run_id, current_state=current_state)

    @property
    def metadata(self) -> RepositoryLockMetadata:
        return RepositoryLockMetadata(
            run_id=self._run_id,
            target_repository_path=self._target_repository_path,
            canonical_repository_identity=self._canonical_repository_identity,
            owner_pid=os.getpid(),
            owner_hostname=socket.gethostname(),
            acquired_timestamp=self._acquired_timestamp,
            updated_timestamp=timestamp_now(self._clock),
            current_state=self._current_state,
            lock_file=self._lock_file,
            metadata_file=self._metadata_file,
        )

    def update(
        self,
        *,
        run_id: str | None = None,
        current_state: str | None = None,
        target_repository_path: str | Path | None = None,
    ) -> None:
        if self._released:
            raise RuntimeError("Cannot update a released repository lock.")
        if run_id:
            self._run_id = run_id
        if current_state is not None:
            self._current_state = current_state
        if target_repository_path is not None:
            path = Path(target_repository_path)
            self._target_repository_path = str(
                path if path.is_absolute() else path.absolute()
            )
        _write_metadata(self._metadata_file, self.metadata.to_dict())

    def release(self) -> None:
        if self._released:
            return
        try:
            self._metadata_file.unlink(missing_ok=True)
        finally:
            try:
                _unlock_file(self._file_handle)
            finally:
                self._file_handle.close()
                self._released = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.release()


def acquire_repository_run_lock(
    target_repository: str | Path,
    *,
    run_id: str | None,
    current_state: str | None,
    clock: Callable[[], datetime] | None = None,
    inspection_policy: InspectionPolicy | None = None,
) -> RepositoryRunLock:
    selected_policy = (
        InspectionPolicy() if inspection_policy is None else inspection_policy
    )
    budget = InspectionBudget("repository lock acquisition", selected_policy)
    resolved_target = run_inspection_worker(
        _resolve_path,
        (Path(target_repository),),
        budget=budget,
        step="resolve configured repository path",
    )
    canonical_identity = canonical_repository_identity(
        resolved_target,
        policy=selected_policy,
        budget=budget,
    )
    target_repository_path = str(resolved_target)
    locks_dir = _lock_root()
    locks_dir.mkdir(parents=True, exist_ok=True)
    lock_file, metadata_file = _lock_paths(locks_dir, canonical_identity)
    file_handle = _open_lock_file(lock_file)
    try:
        if not _try_lock_file(file_handle):
            metadata = _read_metadata(metadata_file, lock_file=lock_file)
            raise RepositoryLockError(
                _format_lock_error(
                    target_repository=target_repository_path,
                    canonical_identity=canonical_identity,
                    metadata=metadata,
                )
            )
        return RepositoryRunLock(
            file_handle=file_handle,
            lock_file=lock_file,
            metadata_file=metadata_file,
            canonical_repository_identity=canonical_identity,
            target_repository_path=target_repository_path,
            run_id=run_id,
            current_state=current_state,
            acquired_timestamp=timestamp_now(clock),
            clock=clock,
        )
    except Exception:
        file_handle.close()
        raise


def canonical_repository_identity(
    target_repository: str | Path,
    *,
    policy: InspectionPolicy | None = None,
    budget: InspectionBudget | None = None,
) -> str:
    selected_policy = InspectionPolicy() if policy is None else policy
    operation_budget = budget or InspectionBudget(
        "canonical repository lock identity", selected_policy
    )
    path = run_inspection_worker(
        _resolve_path,
        (Path(target_repository),),
        budget=operation_budget,
        step="resolve configured repository path",
    )
    git_root = _git_working_tree_root(path, budget=operation_budget)
    identity_path = path if git_root is None else git_root
    return run_inspection_worker(
        _canonical_identity,
        (identity_path,),
        budget=operation_budget,
        step="canonicalize repository identity",
    )


def active_repository_locks() -> tuple[RepositoryLockMetadata, ...]:
    inventory = _inspect_active_repository_locks_local(_lock_root())
    if inventory.issues:
        details = "; ".join(
            f"{issue.entry}: {issue.explanation}" for issue in inventory.issues
        )
        raise RepositoryLockError(
            f"Could not inspect active repository ownership completely: {details}"
        )
    return inventory.active_locks


def inspect_active_repository_locks(
    *,
    inspection_policy: InspectionPolicy | None = None,
) -> RepositoryLockInventory:
    """Inspect confirmed OS locks without creating or rewriting lock evidence."""

    selected_policy = (
        InspectionPolicy() if inspection_policy is None else inspection_policy
    )
    budget = InspectionBudget("active repository ownership", selected_policy)
    try:
        return run_inspection_worker(
            _inspect_active_repository_locks_local,
            (_lock_root(),),
            budget=budget,
            step="inspect repository lock directory",
        )
    except (InspectionFailure, OSError) as error:
        return RepositoryLockInventory(
            active_locks=(),
            issues=(
                _lock_issue(".", f"Lock ownership could not be inspected: {error}"),
            ),
        )


def _inspect_active_repository_locks_local(
    requested_root: Path,
) -> RepositoryLockInventory:
    try:
        locks_dir = requested_root.resolve(strict=True)
    except FileNotFoundError:
        try:
            requested_root.lstat()
        except FileNotFoundError:
            return RepositoryLockInventory(active_locks=(), issues=())
        except OSError as error:
            return _lock_root_failure(f"Lock directory is unavailable: {error}")
        return _lock_root_failure(
            "The configured lock-directory entry has no available target."
        )
    except (OSError, RuntimeError) as error:
        return _lock_root_failure(f"Lock directory could not be resolved: {error}")
    try:
        root_details = locks_dir.stat()
    except OSError as error:
        return _lock_root_failure(f"Lock directory could not be inspected: {error}")
    if not stat.S_ISDIR(root_details.st_mode) or _is_reparse_point(root_details):
        return _lock_root_failure("The configured lock root is not a directory.")
    root_identity = (root_details.st_dev, root_details.st_ino)

    try:
        scanner = os.scandir(locks_dir)
    except OSError as error:
        return _lock_root_failure(f"Lock directory could not be enumerated: {error}")
    entries: list[_LockMetadataEntrySnapshot] = []
    issues: list[RepositoryLockInspectionIssue] = []
    try:
        while True:
            try:
                entry = next(scanner)
            except StopIteration:
                break
            except OSError as error:
                issues.append(
                    _lock_issue(
                        ".",
                        f"Lock-directory enumeration stopped early: {error}",
                    )
                )
                break
            if not entry.name.endswith(".json"):
                continue
            try:
                details = (locks_dir / entry.name).lstat()
            except (OSError, RuntimeError) as error:
                entries.append(_LockMetadataEntrySnapshot(entry.name, None, str(error)))
            else:
                entries.append(_LockMetadataEntrySnapshot(entry.name, details))
    finally:
        try:
            scanner.close()
        except OSError as error:
            issues.append(
                _lock_issue(".", f"Lock-directory enumeration cleanup failed: {error}")
            )
    if not _lock_root_matches(requested_root, locks_dir, root_identity):
        return _lock_root_failure(
            "The lock directory changed physical identity during enumeration."
        )

    active: list[RepositoryLockMetadata] = []
    for snapshot in sorted(entries, key=lambda item: item.name):
        name = snapshot.name
        if not _lock_root_matches(requested_root, locks_dir, root_identity):
            issues.append(
                _lock_issue(
                    ".",
                    "The lock directory changed physical identity during inspection.",
                )
            )
            break
        if snapshot.error is not None:
            issues.append(
                _lock_issue(
                    name,
                    f"Lock metadata could not be classified: {snapshot.error}",
                )
            )
            continue
        assert snapshot.details is not None
        metadata_details = snapshot.details
        metadata_file = locks_dir / name
        lock_file = metadata_file.with_suffix(".lock")
        if not _is_owned_regular_file(metadata_details):
            issues.append(
                _lock_issue(
                    name,
                    "Lock metadata is linked, a reparse point, or not a singly "
                    "linked regular file.",
                )
            )
            continue
        try:
            data = decode_json_object(
                _read_stable_regular_bytes(
                    metadata_file,
                    expected_state=metadata_details,
                    maximum_bytes=_MAX_LOCK_METADATA_BYTES,
                ),
                source=str(metadata_file),
            )
        except (CodecError, OSError, ValueError) as error:
            issues.append(
                _lock_issue(name, f"Lock metadata could not be read safely: {error}")
            )
            continue
        metadata = RepositoryLockMetadata.from_dict(
            data,
            lock_file=lock_file,
            metadata_file=metadata_file,
        )
        if metadata is None:
            issues.append(
                _lock_issue(
                    name, "Lock metadata is invalid or uses an unsupported schema."
                )
            )
            continue
        try:
            lock_details = lock_file.lstat()
        except FileNotFoundError:
            continue
        except OSError as error:
            issues.append(
                _lock_issue(
                    lock_file.name, f"Lock evidence could not be inspected: {error}"
                )
            )
            continue
        if not _is_owned_regular_file(lock_details) or lock_details.st_size < 1:
            issues.append(
                _lock_issue(
                    lock_file.name,
                    "Lock evidence is linked, empty, or not a singly linked regular "
                    "file.",
                )
            )
            continue
        try:
            held = _lock_is_currently_held(
                lock_file,
                expected_state=lock_details,
            )
        except FileNotFoundError:
            continue
        except OSError as error:
            issues.append(
                _lock_issue(
                    lock_file.name, f"The OS lock could not be tested safely: {error}"
                )
            )
            continue
        if held:
            active.append(metadata)

    if not _lock_root_matches(requested_root, locks_dir, root_identity) and not any(
        issue.entry == "." for issue in issues
    ):
        issues.append(
            _lock_issue(
                ".", "The lock directory changed physical identity during inspection."
            )
        )
    return RepositoryLockInventory(
        active_locks=tuple(
            sorted(
                active,
                key=lambda metadata: (
                    metadata.canonical_repository_identity,
                    metadata.run_id,
                ),
            )
        ),
        issues=tuple(
            sorted(issues, key=lambda issue: (issue.entry, issue.explanation))
        ),
    )


def _lock_root_failure(explanation: str) -> RepositoryLockInventory:
    return RepositoryLockInventory(
        active_locks=(),
        issues=(_lock_issue(".", explanation),),
    )


def _lock_issue(entry: str, explanation: str) -> RepositoryLockInspectionIssue:
    bounded = explanation.strip()
    if len(bounded) > _LOCK_ISSUE_EXPLANATION_LIMIT:
        bounded = bounded[: _LOCK_ISSUE_EXPLANATION_LIMIT - 3] + "..."
    return RepositoryLockInspectionIssue(entry=entry, explanation=bounded)


def _lock_root_matches(
    requested_root: Path,
    locks_dir: Path,
    identity: tuple[int, int],
) -> bool:
    try:
        current = requested_root.resolve(strict=True)
        details = locks_dir.stat()
    except (FileNotFoundError, OSError, RuntimeError):
        return False
    return (
        current == locks_dir
        and stat.S_ISDIR(details.st_mode)
        and not _is_reparse_point(details)
        and (details.st_dev, details.st_ino) == identity
    )


def _open_lock_file(lock_file: Path) -> Any:
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    file_handle = lock_file.open("a+b")
    file_handle.seek(0, os.SEEK_END)
    if file_handle.tell() == 0:
        file_handle.write(b"\0")
        file_handle.flush()
        os.fsync(file_handle.fileno())
    file_handle.seek(0)
    return file_handle


def _try_lock_file(file_handle: Any) -> bool:
    file_handle.seek(0)
    try:
        if os.name == "nt":
            msvcrt.locking(file_handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(file_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        if error.errno in (
            errno.EACCES,
            errno.EAGAIN,
            errno.EDEADLK,
            errno.EPERM,
        ):
            return False
        raise
    return True


def _unlock_file(file_handle: Any) -> None:
    file_handle.seek(0)
    if os.name == "nt":
        msvcrt.locking(file_handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(file_handle.fileno(), fcntl.LOCK_UN)


def _lock_is_currently_held(
    lock_file: Path,
    *,
    expected_state: os.stat_result | None = None,
) -> bool:
    initial = lock_file.lstat()
    if expected_state is not None and not _same_entry_state(
        expected_state,
        initial,
    ):
        raise OSError("Lock evidence changed before the OS lock could be tested.")
    if not _is_owned_regular_file(initial) or initial.st_size < 1:
        raise OSError("Lock evidence is not a non-empty owned regular file.")
    flags = os.O_RDWR
    for name in ("O_BINARY", "O_NOFOLLOW", "O_NONBLOCK"):
        flags |= getattr(os, name, 0)
    descriptor = os.open(lock_file, flags)
    file_handle = os.fdopen(descriptor, "r+b")
    try:
        opened = os.fstat(file_handle.fileno())
        current = lock_file.lstat()
        if not (
            _is_owned_regular_file(opened)
            and _is_owned_regular_file(current)
            and _same_file_identity(initial, opened)
            and _same_file_identity(opened, current)
            and _same_file_state(initial, opened)
            and _same_file_state(opened, current)
            and _same_entry_state(initial, current)
        ):
            raise OSError("Lock evidence changed before the OS lock could be tested.")
        if _try_lock_file(file_handle):
            _unlock_file(file_handle)
            held = False
        else:
            held = True
        final = os.fstat(file_handle.fileno())
        final_entry = lock_file.lstat()
        if not (
            _same_file_identity(opened, final)
            and _same_file_identity(final, final_entry)
            and _same_file_state(opened, final)
            and _same_file_state(final, final_entry)
            and _same_entry_state(initial, final_entry)
        ):
            raise OSError("Lock evidence changed while the OS lock was tested.")
        return held
    finally:
        file_handle.close()


def _read_stable_regular_bytes(
    path: Path,
    *,
    expected_state: os.stat_result,
    maximum_bytes: int,
) -> bytes:
    initial = path.lstat()
    if not _same_entry_state(expected_state, initial):
        raise OSError("Filesystem entry changed before it could be read.")
    _validate_owned_regular_file(initial, maximum_bytes=maximum_bytes)
    flags = os.O_RDONLY
    for name in ("O_BINARY", "O_NOFOLLOW", "O_NONBLOCK"):
        flags |= getattr(os, name, 0)
    descriptor = os.open(path, flags)
    try:
        opened = os.fstat(descriptor)
        current = path.lstat()
        _validate_owned_regular_file(opened, maximum_bytes=maximum_bytes)
        _validate_owned_regular_file(current, maximum_bytes=maximum_bytes)
        if not (
            _same_file_identity(initial, opened)
            and _same_file_identity(opened, current)
            and _same_file_state(initial, opened)
            and _same_file_state(opened, current)
            and _same_entry_state(initial, current)
        ):
            raise OSError("Filesystem entry changed before it could be read.")
        chunks: list[bytes] = []
        observed = 0
        while True:
            chunk = os.read(descriptor, min(64 * 1024, maximum_bytes - observed + 1))
            if not chunk:
                break
            chunks.append(chunk)
            observed += len(chunk)
            if observed > maximum_bytes:
                raise OSError(
                    f"Filesystem entry exceeds the {maximum_bytes}-byte limit."
                )
        final = os.fstat(descriptor)
        final_entry = path.lstat()
        _validate_owned_regular_file(final, maximum_bytes=maximum_bytes)
        _validate_owned_regular_file(final_entry, maximum_bytes=maximum_bytes)
        if not (
            _same_file_identity(opened, final)
            and _same_file_identity(final, final_entry)
            and _same_file_state(opened, final)
            and _same_file_state(final, final_entry)
            and _same_entry_state(initial, final_entry)
            and final.st_size == observed
        ):
            raise OSError("Filesystem entry changed while it was being read.")
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def _validate_owned_regular_file(
    details: os.stat_result,
    *,
    maximum_bytes: int,
) -> None:
    if not _is_owned_regular_file(details):
        raise OSError(
            "Filesystem entry is linked, a reparse point, or not a singly linked "
            "regular file."
        )
    if details.st_size > maximum_bytes:
        raise OSError(f"Filesystem entry exceeds the {maximum_bytes}-byte limit.")


def _is_owned_regular_file(details: os.stat_result) -> bool:
    return (
        stat.S_ISREG(details.st_mode)
        and details.st_nlink == 1
        and not _is_reparse_point(details)
    )


def _is_reparse_point(details: os.stat_result) -> bool:
    attributes = getattr(details, "st_file_attributes", 0) or 0
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(attributes & reparse_flag)


def _same_entry_state(left: os.stat_result, right: os.stat_result) -> bool:
    return (
        left.st_dev,
        left.st_ino,
        left.st_mode,
        left.st_nlink,
        left.st_size,
        left.st_mtime_ns,
        left.st_ctime_ns,
    ) == (
        right.st_dev,
        right.st_ino,
        right.st_mode,
        right.st_nlink,
        right.st_size,
        right.st_mtime_ns,
        right.st_ctime_ns,
    )


def _same_file_identity(left: os.stat_result, right: os.stat_result) -> bool:
    return (left.st_dev, left.st_ino) == (right.st_dev, right.st_ino)


def _same_file_state(left: os.stat_result, right: os.stat_result) -> bool:
    return (
        left.st_mode,
        left.st_nlink,
        left.st_size,
        left.st_mtime_ns,
    ) == (
        right.st_mode,
        right.st_nlink,
        right.st_size,
        right.st_mtime_ns,
    )


def _git_working_tree_root(path: Path, *, budget: InspectionBudget) -> Path | None:
    exists, is_directory = run_inspection_worker(
        _path_kind,
        (path,),
        budget=budget,
        step="inspect lock identity path",
    )
    if not exists:
        return None
    cwd = path if is_directory else path.parent
    try:
        completed = run_inspection_command(
            ("git", "rev-parse", "--show-toplevel"),
            cwd=cwd,
            budget=budget,
            step="git rev-parse --show-toplevel",
        )
    except (FileNotFoundError, OSError):
        return None
    result_stdout = decode_human_output(completed.stdout)
    if completed.returncode != 0:
        return None
    root = result_stdout.strip()
    if not root:
        return None
    return run_inspection_worker(
        _resolve_path,
        (Path(root),),
        budget=budget,
        step="resolve Git working-tree root",
    )


def _resolve_path(path: Path) -> Path:
    return path.resolve(strict=False)


def _path_kind(path: Path) -> tuple[bool, bool]:
    return path.exists(), path.is_dir()


def _canonical_identity(path: Path) -> str:
    return os.path.normcase(os.path.realpath(str(path)))


def _lock_paths(locks_dir: Path, canonical_identity: str) -> tuple[Path, Path]:
    digest = hashlib.sha256(canonical_identity.encode("utf-8")).hexdigest()
    stem = f"repository-{digest}"
    return locks_dir / f"{stem}.lock", locks_dir / f"{stem}.json"


def _lock_root() -> Path:
    override = os.environ.get(_LOCK_ROOT_ENV)
    if override:
        return Path(override)
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir())
        return base / "TicketAutomation" / "locks"
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
    if runtime_dir:
        return Path(runtime_dir) / "ticket-automation" / "locks"
    owner = os.getuid() if hasattr(os, "getuid") else "user"
    return Path(tempfile.gettempdir()) / f"ticket-automation-{owner}" / "locks"


def _write_metadata(path: Path, data: Mapping[str, Any]) -> None:
    atomic_write_json(path, dict(data))


def _read_metadata(
    metadata_file: Path,
    *,
    lock_file: Path,
) -> RepositoryLockMetadata | None:
    try:
        data = read_json_object(metadata_file)
    except (FileNotFoundError, CodecError):
        return None
    return RepositoryLockMetadata.from_dict(
        data,
        lock_file=lock_file,
        metadata_file=metadata_file,
    )


def _format_lock_error(
    *,
    target_repository: str,
    canonical_identity: str,
    metadata: RepositoryLockMetadata | None,
) -> str:
    lines = [
        "Target repository is already owned by an active TicketAutomation process.",
        f"Target repository: {target_repository}",
        f"Canonical repository identity: {canonical_identity}",
    ]
    if metadata is None:
        lines.append("Owning run ID: unknown")
        lines.append("Owning state: unknown")
        return "\n".join(lines)

    lines.extend(
        [
            f"Owning run ID: {metadata.run_id}",
            f"Owning state: {metadata.current_state or 'unknown'}",
            (f"Owner process: {metadata.owner_hostname} pid {metadata.owner_pid}"),
            f"Acquired: {metadata.acquired_timestamp}",
        ]
    )
    return "\n".join(lines)


__all__ = [
    "RepositoryLockError",
    "RepositoryLockInspectionIssue",
    "RepositoryLockInventory",
    "acquire_repository_run_lock",
    "active_repository_locks",
    "inspect_active_repository_locks",
]
