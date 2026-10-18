from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .audit import physical_tracked_diff
from .git import GitCommandError, GitRepository
from .inspection import (
    InspectionBudget,
    InspectionFailure,
    InspectionPolicy,
    run_inspection_worker,
)
from .workspace_guard import capture_workspace_environment_snapshot

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_GIT_OBJECT_RE = re.compile(r"[0-9a-fA-F]{40,64}")
_EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
_WORKSPACE_SNAPSHOT_FORMAT = "ticket_automation.workspace_snapshot"
_WORKSPACE_SNAPSHOT_SCHEMA_VERSION = 3
MAX_UNTRACKED_FILE_BYTES = 64 * 1024 * 1024
_REGULAR_FILE_MODE = "100644"
_EXECUTABLE_FILE_MODE = "100755"
_SYMBOLIC_LINK_MODE = "120000"
_WINDOWS_STAT_MODES = os.name == "nt"
_GIT_ENTRY_MODES = frozenset(
    {_REGULAR_FILE_MODE, _EXECUTABLE_FILE_MODE, _SYMBOLIC_LINK_MODE}
)


@dataclass(frozen=True)
class WorkspaceChange:
    name: str
    expected: str
    actual: str
    message: str


@dataclass(frozen=True)
class WorkspaceSnapshot:
    """Canonical, read-only identity of a repository and its local workspace."""

    repository_path: Path
    branch: str | None
    head_sha: str | None
    staged_paths: tuple[str, ...]
    staged_diff_sha256: str | None
    tracked_diff_sha256: str | None
    untracked_paths: tuple[str, ...]
    untracked_file_hashes: tuple[tuple[str, str], ...]
    environment_roots: tuple[str, ...]
    inspection_complete: bool
    inspection_errors: tuple[str, ...] = ()
    untracked_file_modes: tuple[tuple[str, str], ...] = ()
    has_unstaged_changes: bool | None = None

    def __post_init__(self) -> None:
        errors = set(self.inspection_errors)
        repository_value = Path(self.repository_path)
        # Capture resolves the path inside a supervised worker. Construction and
        # deserialization must not start a second, unbudgeted filesystem probe.
        repository_path = (
            repository_value
            if repository_value.is_absolute()
            else repository_value.absolute()
        )
        object.__setattr__(
            self,
            "repository_path",
            repository_path,
        )
        object.__setattr__(
            self,
            "staged_paths",
            tuple(sorted({_canonical_path(path) for path in self.staged_paths})),
        )
        object.__setattr__(
            self,
            "untracked_paths",
            tuple(sorted({_canonical_path(path) for path in self.untracked_paths})),
        )
        hashes: dict[str, str] = {}
        for path, content_hash in self.untracked_file_hashes:
            canonical_path = _canonical_path(path)
            previous = hashes.get(canonical_path)
            if previous is not None and previous != content_hash:
                errors.add(
                    "untracked-content: conflicting hashes for " + canonical_path
                )
            hashes[canonical_path] = content_hash
            if not _is_sha256(content_hash):
                errors.add(
                    f"untracked-content:{canonical_path}: invalid SHA-256 digest"
                )
        object.__setattr__(self, "untracked_file_hashes", tuple(sorted(hashes.items())))
        modes: dict[str, str] = {}
        for path, git_mode in self.untracked_file_modes:
            canonical_path = _canonical_path(path)
            previous = modes.get(canonical_path)
            if previous is not None and previous != git_mode:
                errors.add("untracked-mode: conflicting modes for " + canonical_path)
            modes[canonical_path] = git_mode
            if git_mode not in _GIT_ENTRY_MODES:
                errors.add(f"untracked-mode:{canonical_path}: invalid Git entry mode")
        object.__setattr__(self, "untracked_file_modes", tuple(sorted(modes.items())))
        object.__setattr__(
            self,
            "environment_roots",
            tuple(sorted({_canonical_path(path) for path in self.environment_roots})),
        )
        if not isinstance(self.head_sha, str) or not _GIT_OBJECT_RE.fullmatch(
            self.head_sha
        ):
            errors.add("HEAD: unavailable or invalid Git object ID")
        if not _is_sha256(self.staged_diff_sha256):
            errors.add("staged-diff: unavailable or invalid SHA-256 digest")
        if not _is_sha256(self.tracked_diff_sha256):
            errors.add("tracked-worktree: unavailable or invalid SHA-256 digest")
        if not isinstance(self.has_unstaged_changes, bool):
            errors.add("unstaged-worktree: Git cleanliness status is unavailable")
        if set(self.untracked_paths) != set(hashes):
            errors.add(
                "untracked-content: paths and content hashes do not describe "
                "the same files"
            )
        if set(self.untracked_paths) != set(modes):
            errors.add(
                "untracked-mode: paths and Git modes do not describe the same files"
            )
        sorted_errors = tuple(sorted(errors))
        object.__setattr__(self, "inspection_errors", sorted_errors)
        if sorted_errors:
            object.__setattr__(self, "inspection_complete", False)

    @classmethod
    def capture(
        cls,
        repository: GitRepository | Path | str,
        *,
        budget: InspectionBudget | None = None,
        policy: InspectionPolicy | None = None,
    ) -> WorkspaceSnapshot:
        return capture_workspace_snapshot(repository, budget=budget, policy=policy)

    @property
    def fingerprint(self) -> str:
        return _sha256(self.canonical_json().encode("utf-8"))

    @property
    def tracked_worktree_clean(self) -> bool:
        return (
            self.inspection_complete
            and not self.staged_paths
            and self.has_unstaged_changes is False
        )

    @property
    def worktree_clean(self) -> bool:
        return self.tracked_worktree_clean and not self.untracked_paths

    @property
    def unstaged_worktree_clean(self) -> bool:
        return self.inspection_complete and self.has_unstaged_changes is False

    def canonical_data(self) -> dict[str, Any]:
        return {
            "branch": self.branch,
            "environment_roots": list(self.environment_roots),
            "format": _WORKSPACE_SNAPSHOT_FORMAT,
            "head_sha": self.head_sha,
            "has_unstaged_changes": self.has_unstaged_changes,
            "inspection_complete": self.inspection_complete,
            "inspection_errors": list(self.inspection_errors),
            "repository_path": self.repository_path.as_posix(),
            "schema_version": _WORKSPACE_SNAPSHOT_SCHEMA_VERSION,
            "staged_diff_sha256": self.staged_diff_sha256,
            "staged_paths": list(self.staged_paths),
            "tracked_diff_sha256": self.tracked_diff_sha256,
            "untracked_file_hashes": [
                [path, content_hash]
                for path, content_hash in self.untracked_file_hashes
            ],
            "untracked_file_modes": [
                [path, git_mode] for path, git_mode in self.untracked_file_modes
            ],
            "untracked_paths": list(self.untracked_paths),
        }

    def canonical_json(self) -> str:
        return json.dumps(
            self.canonical_data(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    def compare(self, current: WorkspaceSnapshot) -> tuple[WorkspaceChange, ...]:
        return compare_workspace_snapshots(self, current)

    def matches(self, current: WorkspaceSnapshot) -> bool:
        return not compare_workspace_snapshots(self, current)

    def matches_fingerprint(self, expected_fingerprint: str) -> bool:
        return (
            self.inspection_complete
            and _is_sha256(expected_fingerprint)
            and self.fingerprint == expected_fingerprint
        )


def capture_workspace_snapshot(
    repository: GitRepository | Path | str,
    *,
    budget: InspectionBudget | None = None,
    policy: InspectionPolicy | None = None,
) -> WorkspaceSnapshot:
    selected_policy = (
        repository.policy
        if isinstance(repository, GitRepository) and policy is None
        else (InspectionPolicy() if policy is None else policy)
    )
    operation_budget = budget or InspectionBudget("workspace snapshot", selected_policy)
    repository_path_value = (
        repository.path if isinstance(repository, GitRepository) else Path(repository)
    )
    if isinstance(repository, GitRepository):
        git_repository = copy(repository)
        git_repository.policy = selected_policy
        git_repository.budget = operation_budget
    else:
        git_repository = GitRepository(
            repository_path_value,
            policy=selected_policy,
            budget=operation_budget,
        )
    errors: list[str] = []
    repository_path, repository_path_error = run_inspection_worker(
        _resolve_repository_path,
        (git_repository.path,),
        budget=operation_budget,
        step="resolve repository path",
    )
    if repository_path_error is not None:
        errors.append(f"repository-path: {repository_path_error}")

    branch: str | None = None
    try:
        branch = git_repository.current_branch()
    except InspectionFailure:
        raise
    except (OSError, RuntimeError, ValueError) as error:
        errors.append(f"branch: {error}")

    head_sha: str | None = None
    try:
        head_sha = git_repository.head_sha()
    except InspectionFailure:
        raise
    except (OSError, RuntimeError, ValueError) as error:
        errors.append(f"HEAD: {error}")

    staged_paths: tuple[str, ...] = ()
    try:
        staged_paths = git_repository.staged_files()
    except InspectionFailure:
        raise
    except (OSError, RuntimeError, ValueError) as error:
        errors.append(f"staging: {error}")

    staged_diff_sha256: str | None = None
    try:
        staged_diff_sha256 = _sha256(git_repository.staged_diff())
    except InspectionFailure:
        raise
    except (OSError, RuntimeError, ValueError) as error:
        errors.append(f"staged-diff: {error}")

    has_unstaged_changes: bool | None = None
    cleanliness_filter_error: GitCommandError | None = None
    try:
        has_unstaged_changes = git_repository.has_unstaged_changes()
    except InspectionFailure:
        raise
    except GitCommandError as error:
        if "clean filter" in str(error):
            cleanliness_filter_error = error
        else:
            errors.append(f"unstaged-worktree: {error}")
    except (OSError, RuntimeError, ValueError) as error:
        errors.append(f"unstaged-worktree: {error}")

    tracked_diff_sha256: str | None = None
    if head_sha is None:
        errors.append("tracked-worktree: HEAD is unavailable")
    else:
        try:
            tracked_diff_sha256 = _sha256(
                physical_tracked_diff(git_repository, head_sha)
            )
        except InspectionFailure:
            raise
        except (OSError, RuntimeError, ValueError) as error:
            errors.append(f"tracked-worktree: {error}")

    if cleanliness_filter_error is not None:
        if tracked_diff_sha256 is None:
            errors.append(f"unstaged-worktree: {cleanliness_filter_error}")
        else:
            has_unstaged_changes = bool(staged_paths) or (
                tracked_diff_sha256 != _EMPTY_SHA256
            )

    untracked_paths: tuple[str, ...] = ()
    untracked_file_hashes: tuple[tuple[str, str], ...] = ()
    untracked_file_modes: tuple[tuple[str, str], ...] = ()
    try:
        untracked_paths = git_repository.untracked_files()
    except InspectionFailure:
        raise
    except (OSError, RuntimeError, ValueError) as error:
        errors.append(f"untracked-paths: {error}")
    else:
        hashes: list[tuple[str, str]] = []
        modes: list[tuple[str, str]] = []
        for relative_path in sorted(untracked_paths):
            operation_budget.check(f"inspect untracked entry {relative_path}")
            try:
                git_mode, content_hash = run_inspection_worker(
                    _inspect_untracked_entry_worker,
                    (
                        repository_path,
                        relative_path,
                        MAX_UNTRACKED_FILE_BYTES,
                    ),
                    budget=operation_budget,
                    step=f"inspect and hash untracked entry {relative_path}",
                )
                hashes.append((relative_path, content_hash))
                modes.append((relative_path, git_mode))
            except (OSError, ValueError) as error:
                errors.append(f"untracked-content:{relative_path}: {error}")
            operation_budget.confirm_before_deadline(
                f"inspect untracked entry {relative_path}"
            )
        untracked_file_hashes = tuple(hashes)
        untracked_file_modes = tuple(modes)

    environment_roots: tuple[str, ...] = ()
    try:
        environment_scan = capture_workspace_environment_snapshot(
            repository_path,
            budget=operation_budget,
        )
        environment_roots = tuple(
            _relative_path(environment.root_path, repository_path)
            for environment in environment_scan.environments
        )
    except InspectionFailure:
        raise
    except (OSError, RuntimeError, ValueError) as error:
        errors.append(f"environment-roots: {error}")
    else:
        errors.extend(
            f"environment-roots: {error}"
            for error in environment_scan.inspection_errors
        )

    return WorkspaceSnapshot(
        repository_path=repository_path,
        branch=branch,
        head_sha=head_sha,
        staged_paths=staged_paths,
        staged_diff_sha256=staged_diff_sha256,
        tracked_diff_sha256=tracked_diff_sha256,
        untracked_paths=untracked_paths,
        untracked_file_hashes=untracked_file_hashes,
        untracked_file_modes=untracked_file_modes,
        environment_roots=environment_roots,
        inspection_complete=not errors,
        inspection_errors=tuple(errors),
        has_unstaged_changes=has_unstaged_changes,
    )


def compare_workspace_snapshots(
    expected: WorkspaceSnapshot,
    current: WorkspaceSnapshot,
) -> tuple[WorkspaceChange, ...]:
    changes: list[WorkspaceChange] = []
    if not expected.inspection_complete or not current.inspection_complete:
        changes.append(
            WorkspaceChange(
                name="inspection-incomplete",
                expected=_inspection_label(expected),
                actual=_inspection_label(current),
                message=(
                    "Workspace inspection was incomplete; unchanged state cannot "
                    "be established."
                ),
            )
        )
    if expected.repository_path != current.repository_path:
        changes.append(
            _change(
                "repository-path",
                str(expected.repository_path),
                str(current.repository_path),
                "Repository path changed.",
            )
        )
    if expected.branch != current.branch:
        changes.append(
            _change(
                "branch",
                _optional(expected.branch),
                _optional(current.branch),
                "Repository branch changed.",
            )
        )
    if expected.head_sha != current.head_sha:
        changes.append(
            _change(
                "HEAD",
                _optional(expected.head_sha),
                _optional(current.head_sha),
                "Repository HEAD changed.",
            )
        )
    if (
        expected.staged_paths != current.staged_paths
        or expected.staged_diff_sha256 != current.staged_diff_sha256
    ):
        changes.append(
            _change(
                "staging",
                _paths(expected.staged_paths),
                _paths(current.staged_paths),
                "Repository staging area changed.",
            )
        )
    if (
        expected.tracked_diff_sha256 != current.tracked_diff_sha256
        or expected.has_unstaged_changes != current.has_unstaged_changes
    ):
        changes.append(
            _change(
                "tracked-diff",
                _optional(expected.tracked_diff_sha256),
                _optional(current.tracked_diff_sha256),
                "Tracked worktree diff changed.",
            )
        )
    if expected.untracked_paths != current.untracked_paths:
        changes.append(
            _change(
                "untracked-files",
                _paths(expected.untracked_paths),
                _paths(current.untracked_paths),
                "Untracked path set changed.",
            )
        )
    expected_hashes = dict(expected.untracked_file_hashes)
    current_hashes = dict(current.untracked_file_hashes)
    shared_untracked_paths = set(expected_hashes) & set(current_hashes)
    if any(
        expected_hashes[path] != current_hashes[path] for path in shared_untracked_paths
    ):
        changes.append(
            _change(
                "untracked-content",
                "unchanged",
                "changed",
                "Untracked file content changed.",
            )
        )
    expected_modes = dict(expected.untracked_file_modes)
    current_modes = dict(current.untracked_file_modes)
    shared_mode_paths = set(expected_modes) & set(current_modes)
    if any(expected_modes[path] != current_modes[path] for path in shared_mode_paths):
        changes.append(
            _change(
                "untracked-mode",
                "unchanged",
                "changed",
                "Untracked file type or executable mode changed.",
            )
        )
    if expected.environment_roots != current.environment_roots:
        changes.append(
            _change(
                "environment-roots",
                _paths(expected.environment_roots),
                _paths(current.environment_roots),
                "Detected local Python/Conda environment roots changed.",
            )
        )
    return tuple(changes)


def workspace_safety_changes(
    snapshot: WorkspaceSnapshot,
    *,
    expected_repository_path: Path | str,
    expected_branch: str | None,
    expected_head_sha: str,
    require_empty_staging: bool = True,
    require_clean_worktree: bool = False,
) -> tuple[WorkspaceChange, ...]:
    changes: list[WorkspaceChange] = []
    if not snapshot.inspection_complete:
        changes.append(
            WorkspaceChange(
                name="inspection-incomplete",
                expected="complete workspace inspection",
                actual=_inspection_label(snapshot),
                message="Workspace safety could not be established.",
            )
        )
    expected_value = Path(expected_repository_path)
    expected_path = (
        expected_value if expected_value.is_absolute() else expected_value.absolute()
    )
    if snapshot.repository_path != expected_path:
        changes.append(
            _change(
                "repository-path",
                str(expected_path),
                str(snapshot.repository_path),
                "Repository path no longer matches the recorded workspace.",
            )
        )
    if snapshot.branch != expected_branch:
        changes.append(
            _change(
                "branch",
                _optional(expected_branch),
                _optional(snapshot.branch),
                "Repository branch no longer matches the recorded workspace.",
            )
        )
    if snapshot.head_sha != expected_head_sha:
        changes.append(
            _change(
                "HEAD",
                expected_head_sha,
                _optional(snapshot.head_sha),
                "Repository HEAD no longer matches the recorded workspace.",
            )
        )
    if require_empty_staging and snapshot.staged_paths:
        changes.append(
            _change(
                "staging",
                "empty",
                _paths(snapshot.staged_paths),
                "Repository staging area is not empty.",
            )
        )
    if require_clean_worktree:
        if snapshot.has_unstaged_changes:
            changes.append(
                _change(
                    "tracked-diff",
                    "Git-clean worktree",
                    "Git-reported unstaged changes",
                    "Tracked worktree is not clean.",
                )
            )
        if snapshot.untracked_paths:
            changes.append(
                _change(
                    "untracked-files",
                    "empty",
                    _paths(snapshot.untracked_paths),
                    "Untracked paths are present.",
                )
            )
    return tuple(changes)


def _validated_untracked_path(
    repository_path: Path,
    relative_path: str,
) -> tuple[Path, tuple[tuple[Path, os.stat_result], ...]]:
    relative = Path(relative_path)
    if (
        not relative_path
        or relative.is_absolute()
        or bool(relative.drive)
        or any(part in {os.curdir, os.pardir} for part in relative.parts)
    ):
        raise ValueError(f"Git returned unsafe untracked path {relative_path!r}.")

    ancestor_states: list[tuple[Path, os.stat_result]] = []
    candidate = repository_path
    for index, component in enumerate(relative.parts[:-1]):
        candidate /= component
        ancestor_path = Path(*relative.parts[: index + 1]).as_posix()
        details = candidate.lstat()
        if _is_reparse_point(details) or stat.S_ISLNK(details.st_mode):
            raise ValueError(
                f"Untracked path {relative_path!r} has linked or reparse-point "
                f"parent {ancestor_path!r}; refusing to follow it."
            )
        if not stat.S_ISDIR(details.st_mode):
            raise ValueError(
                f"Untracked path {relative_path!r} has non-directory parent "
                f"{ancestor_path!r}; refusing to inspect through it."
            )
        ancestor_states.append((candidate, details))
    return repository_path / relative, tuple(ancestor_states)


def _require_unchanged_untracked_ancestors(
    relative_path: str,
    ancestor_states: tuple[tuple[Path, os.stat_result], ...],
) -> None:
    for ancestor, initial in ancestor_states:
        current = ancestor.lstat()
        if (
            _is_reparse_point(current)
            or not stat.S_ISDIR(current.st_mode)
            or not _same_entry_state(initial, current)
        ):
            raise OSError(
                f"Parent of untracked path {relative_path!r} changed while it "
                "was inspected."
            )


def _untracked_entry_identity(
    path: Path,
    *,
    maximum_bytes: int,
    budget: InspectionBudget | None = None,
    step: str = "hash untracked entry",
) -> tuple[str, str]:
    if budget is not None:
        budget.check(step)
    initial = path.lstat()
    if budget is not None:
        budget.confirm_before_deadline(step)
    if stat.S_ISLNK(initial.st_mode):
        link_target = os.readlink(path)
        target_bytes = (
            link_target if isinstance(link_target, bytes) else os.fsencode(link_target)
        )
        final = path.lstat()
        if budget is not None:
            budget.confirm_before_deadline(step)
        if not stat.S_ISLNK(final.st_mode) or not _same_entry_state(initial, final):
            raise OSError("Untracked symbolic link changed while it was inspected.")
        return _SYMBOLIC_LINK_MODE, _sha256(target_bytes)

    _validate_regular_entry(initial, maximum_bytes=maximum_bytes)
    git_mode = _git_regular_file_mode(initial)
    return git_mode, _regular_file_sha256(
        path,
        initial=initial,
        maximum_bytes=maximum_bytes,
        budget=budget,
        step=step,
    )


def _regular_file_sha256(
    path: Path,
    *,
    initial: os.stat_result,
    maximum_bytes: int,
    budget: InspectionBudget | None = None,
    step: str = "hash untracked entry",
) -> str:
    digest = hashlib.sha256()
    flags = os.O_RDONLY
    for name in ("O_BINARY", "O_NOFOLLOW", "O_NONBLOCK"):
        flags |= getattr(os, name, 0)
    descriptor = os.open(path, flags)
    try:
        opened = os.fstat(descriptor)
        current = path.lstat()
        _validate_regular_entry(opened, maximum_bytes=maximum_bytes)
        _validate_regular_entry(current, maximum_bytes=maximum_bytes)
        if not (
            _same_identity(initial, opened)
            and _same_identity(opened, current)
            and _same_file_content_state(initial, opened)
            and _same_file_content_state(opened, current)
            and _same_entry_state(initial, current)
        ):
            raise OSError("Untracked regular file changed before it could be read.")

        observed = 0
        while True:
            if budget is not None:
                budget.check(step)
            chunk = os.read(descriptor, min(1024 * 1024, maximum_bytes - observed + 1))
            if not chunk:
                break
            digest.update(chunk)
            observed += len(chunk)
            if observed > maximum_bytes:
                raise OSError(
                    "Untracked regular file exceeds the "
                    f"{maximum_bytes}-byte size limit."
                )

        final = os.fstat(descriptor)
        final_entry = path.lstat()
        if budget is not None:
            budget.confirm_before_deadline(step)
        _validate_regular_entry(final, maximum_bytes=maximum_bytes)
        _validate_regular_entry(final_entry, maximum_bytes=maximum_bytes)
        if not (
            _same_identity(opened, final)
            and _same_identity(final, final_entry)
            and _same_file_content_state(opened, final)
            and _same_file_content_state(final, final_entry)
            and _same_entry_state(initial, final_entry)
            and (opened.st_nlink, opened.st_ctime_ns)
            == (final.st_nlink, final.st_ctime_ns)
            and final.st_size == observed
        ):
            raise OSError("Untracked regular file changed while it was being read.")
        return digest.hexdigest()
    finally:
        os.close(descriptor)


def _inspect_untracked_entry_worker(
    repository_path: Path,
    relative_path: str,
    maximum_bytes: int,
) -> tuple[str, str]:
    physical_path, ancestor_states = _validated_untracked_path(
        repository_path,
        relative_path,
    )
    identity = _untracked_entry_identity(
        physical_path,
        maximum_bytes=maximum_bytes,
    )
    _require_unchanged_untracked_ancestors(relative_path, ancestor_states)
    return identity


def _validate_regular_entry(
    details: os.stat_result,
    *,
    maximum_bytes: int,
) -> None:
    if not stat.S_ISREG(details.st_mode) or _is_reparse_point(details):
        raise ValueError(
            "Untracked entry is a reparse point or unsupported file type; "
            "expected a regular file or symbolic link."
        )
    if details.st_size > maximum_bytes:
        raise ValueError(
            f"Untracked regular file exceeds the {maximum_bytes}-byte size limit."
        )


def _is_reparse_point(details: os.stat_result) -> bool:
    attributes = getattr(details, "st_file_attributes", 0) or 0
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(attributes & reparse_flag)


def _git_regular_file_mode(details: os.stat_result) -> str:
    if not _WINDOWS_STAT_MODES and details.st_mode & stat.S_IXUSR:
        return _EXECUTABLE_FILE_MODE
    return _REGULAR_FILE_MODE


def _stable_stat_mode(details: os.stat_result) -> int:
    if _WINDOWS_STAT_MODES and stat.S_ISREG(details.st_mode):
        return stat.S_IFREG
    return details.st_mode


def _same_entry_state(left: os.stat_result, right: os.stat_result) -> bool:
    return (
        left.st_dev,
        left.st_ino,
        _stable_stat_mode(left),
        left.st_nlink,
        left.st_size,
        left.st_mtime_ns,
        left.st_ctime_ns,
    ) == (
        right.st_dev,
        right.st_ino,
        _stable_stat_mode(right),
        right.st_nlink,
        right.st_size,
        right.st_mtime_ns,
        right.st_ctime_ns,
    )


def _same_identity(left: os.stat_result, right: os.stat_result) -> bool:
    return (left.st_dev, left.st_ino) == (right.st_dev, right.st_ino)


def _same_file_content_state(
    left: os.stat_result,
    right: os.stat_result,
) -> bool:
    return (
        _stable_stat_mode(left),
        left.st_nlink,
        left.st_size,
        left.st_mtime_ns,
    ) == (
        _stable_stat_mode(right),
        right.st_nlink,
        right.st_size,
        right.st_mtime_ns,
    )


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value))


def _relative_path(path: Path, repository_path: Path) -> str:
    # Both values originate from the supervised capture worker and are absolute.
    resolved_path = path
    try:
        return resolved_path.relative_to(repository_path).as_posix() or "."
    except ValueError:
        return _canonical_path(os.path.relpath(resolved_path, repository_path))


def _canonical_path(value: str) -> str:
    canonical = value.replace("\\", "/") if os.name == "nt" else value
    while canonical.startswith("./"):
        canonical = canonical[2:]
    return canonical or "."


def _resolve_repository_path(path: Path) -> tuple[Path, str | None]:
    try:
        return path.resolve(strict=False), None
    except OSError as error:
        return path.absolute(), str(error)


def _inspection_label(snapshot: WorkspaceSnapshot) -> str:
    if snapshot.inspection_complete:
        return "complete"
    if not snapshot.inspection_errors:
        return "incomplete"
    return "incomplete: " + "; ".join(snapshot.inspection_errors)


def _optional(value: str | None) -> str:
    return "<unknown>" if value is None else value


def _paths(values: tuple[str, ...]) -> str:
    return "empty" if not values else ", ".join(values)


def _change(
    name: str,
    expected: str,
    actual: str,
    message: str,
) -> WorkspaceChange:
    return WorkspaceChange(
        name=name,
        expected=expected,
        actual=actual,
        message=message,
    )


__all__ = [
    "MAX_UNTRACKED_FILE_BYTES",
    "WorkspaceChange",
    "WorkspaceSnapshot",
    "capture_workspace_snapshot",
    "compare_workspace_snapshots",
    "workspace_safety_changes",
]
