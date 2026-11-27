from __future__ import annotations

import os
import re
import stat
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from os import devnull
from pathlib import Path

from .application.ports.inspection import InspectionPolicy
from .git import GitCommandError, GitRepository
from .inspection import InspectionBudget, run_inspection_command, run_inspection_worker
from .process_output import (
    BinaryProcessResult,
    decode_human_output,
)

_REGULAR_MODE = "100644"
_EXECUTABLE_MODE = "100755"
_SYMLINK_MODE = "120000"
_GITLINK_MODE = "160000"
_TRACKED_BATCH_SIZE = 64
_OBJECT_ID_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_TRANSFORM_ATTRIBUTES = (
    "text",
    "eol",
    "filter",
    "working-tree-encoding",
    "ident",
    "crlf",
)
_INACTIVE_ATTRIBUTE_VALUES = frozenset({"unspecified", "unset"})
_ATTRIBUTE_FIELD_SEPARATOR = re.compile(rb"([\t ]+)")
_REPOSITORY_ATTRIBUTE_SOURCE = "repository"
_INFO_ATTRIBUTE_SOURCE = "info"
_GLOBAL_ATTRIBUTE_SOURCE = "global"
_SYSTEM_ATTRIBUTE_SOURCE = "system"


@dataclass(frozen=True)
class _IndexEntry:
    mode: str
    object_id: str
    path: str
    skip_worktree: bool = field(default=False, compare=False)


@dataclass(frozen=True)
class _RepositoryPathInspection:
    physical_path: Path
    ancestor_states: tuple[tuple[Path, os.stat_result], ...]
    blocking_ancestor: str | None = None
    blocking_kind: str | None = None


@dataclass(frozen=True)
class _CapturedRepositoryEntry:
    repository_path: Path
    physical_path: Path
    ancestor_states: tuple[tuple[Path, os.stat_result], ...]
    entry_state: os.stat_result
    mode: str
    content: bytes


@dataclass(frozen=True)
class _AttributeSource:
    content: bytes
    source: str
    path: str | None = None


class _InspectionEnvironment(dict[str, str]):
    def __init__(self, values: Mapping[str, str], budget: InspectionBudget):
        super().__init__(values)
        self.budget = budget


def _inspection_budget(
    repository: GitRepository,
    operation: str,
    budget: InspectionBudget | None,
) -> InspectionBudget:
    return budget or repository.budget or InspectionBudget(operation, repository.policy)


def diff_including_untracked(
    repository: GitRepository,
    baseline_sha: str,
    *,
    budget: InspectionBudget | None = None,
) -> bytes:
    """Return a replayable patch without decoding or normalising its bytes."""

    budget = _inspection_budget(repository, "final patch capture", budget)
    repository = GitRepository(repository.path, policy=repository.policy, budget=budget)
    untracked = repository.untracked_files()
    with tempfile.TemporaryDirectory(prefix="ticket-automation-final-patch-") as root:
        scratch = Path(root)
        environment = _temporary_git_environment(
            repository.path, scratch, budget=budget
        )
        baseline = _baseline_entries(repository.path, baseline_sha, budget=budget)
        tracked = _tracked_entries(repository.path, budget=budget)
        desired = _physical_tracked_entries(
            repository.path,
            baseline,
            tracked,
            untracked_paths=untracked,
            environment=environment,
            budget=budget,
        )
        changed_regular_paths = _changed_regular_paths(baseline, desired)
        untracked_regular_paths = _untracked_regular_paths(
            repository.path,
            untracked,
            budget=budget,
        )
        _prepare_baseline_index(
            repository.path,
            baseline_sha,
            environment=environment,
            budget=budget,
        )
        _reject_content_transformations(
            repository.path,
            (*changed_regular_paths, *untracked_regular_paths),
            baseline_sha=baseline_sha,
            baseline_environment=environment,
            budget=budget,
        )
        tracked_patch = _tracked_patch(
            repository.path,
            baseline_sha,
            desired,
            environment=environment,
            budget=budget,
        )

    sections = [tracked_patch]
    sections.extend(
        git_no_index_diff(repository.path, path, budget=budget)
        for path in untracked
        if path not in desired
    )
    return _join_git_sections(sections)


def physical_tracked_diff(
    repository: GitRepository,
    baseline_sha: str,
    *,
    budget: InspectionBudget | None = None,
) -> bytes:
    """Return a raw-byte tracked diff for workspace identity checks."""

    budget = _inspection_budget(repository, "physical tracked diff", budget)
    repository = GitRepository(repository.path, policy=repository.policy, budget=budget)
    with tempfile.TemporaryDirectory(
        prefix="ticket-automation-workspace-diff-"
    ) as root:
        environment = _temporary_git_environment(
            repository.path, Path(root), budget=budget
        )
        baseline = _baseline_entries(repository.path, baseline_sha, budget=budget)
        untracked = repository.untracked_files()
        desired = _physical_tracked_entries(
            repository.path,
            baseline,
            _tracked_entries(repository.path, budget=budget),
            untracked_paths=untracked,
            environment=environment,
            budget=budget,
        )
        return _tracked_patch(
            repository.path,
            baseline_sha,
            desired,
            environment=environment,
            budget=budget,
        )


def diff_stats_including_untracked(
    repository: GitRepository,
    baseline_sha: str,
    *,
    budget: InspectionBudget | None = None,
) -> str:
    budget = _inspection_budget(repository, "diff statistics", budget)
    repository = GitRepository(repository.path, policy=repository.policy, budget=budget)
    parts = [repository.diff_stats(baseline_sha).rstrip()]
    for file_path in repository.untracked_files():
        parts.append(
            _git_no_index_stats(repository.path, file_path, budget=budget).rstrip()
        )
    return _join_text_sections(parts)


def changed_files_including_untracked(
    repository: GitRepository,
    baseline_sha: str,
    *,
    budget: InspectionBudget | None = None,
) -> tuple[str, ...]:
    budget = _inspection_budget(repository, "changed-file inspection", budget)
    repository = GitRepository(repository.path, policy=repository.policy, budget=budget)
    untracked = repository.untracked_files()
    with tempfile.TemporaryDirectory(prefix="ticket-automation-final-patch-") as root:
        environment = _temporary_git_environment(
            repository.path, Path(root), budget=budget
        )
        baseline = _baseline_entries(repository.path, baseline_sha, budget=budget)
        desired = _physical_tracked_entries(
            repository.path,
            baseline,
            _tracked_entries(repository.path, budget=budget),
            untracked_paths=untracked,
            environment=environment,
            budget=budget,
        )
    tracked_changes = (
        path
        for path in dict.fromkeys((*baseline, *desired))
        if baseline.get(path) != desired.get(path)
    )
    return _unique((*tracked_changes, *untracked))


def git_no_index_diff(
    repo_path: Path,
    file_path: str,
    *,
    budget: InspectionBudget | None = None,
) -> bytes:
    budget = budget or InspectionBudget("untracked patch capture", InspectionPolicy())
    _reject_current_content_transformations(repo_path, (file_path,), budget=budget)
    return _git_no_index(repo_path, file_path, stats=False, budget=budget)


def _git_no_index_stats(
    repo_path: Path,
    file_path: str,
    *,
    budget: InspectionBudget | None = None,
) -> str:
    budget = budget or InspectionBudget("untracked diff statistics", InspectionPolicy())
    return decode_human_output(
        _git_no_index(repo_path, file_path, stats=True, budget=budget)
    )


def _git_no_index(
    repo_path: Path,
    file_path: str,
    *,
    stats: bool,
    budget: InspectionBudget,
) -> bytes:
    captured = _require_supported_untracked_entry(repo_path, file_path, budget=budget)
    null_candidates = (
        ("/dev/null",) if devnull == "/dev/null" else ("/dev/null", devnull)
    )
    last_result: BinaryProcessResult | None = None
    for null_path in null_candidates:
        command = [
            "git",
            "-c",
            "core.autocrlf=false",
            "-c",
            "core.eol=lf",
            "diff",
            "--no-color",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            "--binary",
            "--full-index",
            "--no-ext-diff",
            "--no-textconv",
            "--no-renames",
            "--no-index",
        ]
        if stats:
            command.append("--stat")
        command.extend(("--", null_path, file_path))
        result = run_inspection_command(
            command,
            cwd=repo_path,
            budget=budget,
            step=f"git diff --no-index {file_path}",
        )
        if captured is not None:
            _require_captured_entry_unchanged(file_path, captured, budget=budget)
        if result.returncode == 1 and _valid_no_index_difference(result, stats=stats):
            return result.stdout
        if result.returncode == 0 and not result.stdout and not result.stderr:
            raise GitCommandError(
                "git diff --no-index did not emit an addition for existing "
                f"untracked path {file_path!r}."
            )
        last_result = result
    assert last_result is not None
    raise _git_binary_error(last_result)


def _valid_no_index_difference(
    result: BinaryProcessResult,
    *,
    stats: bool,
) -> bool:
    return (
        bool(result.stdout)
        and not result.stderr.strip()
        and (stats or result.stdout.startswith(b"diff --git "))
        and result.stdout.endswith(b"\n")
    )


def _temporary_git_environment(
    repo_path: Path,
    scratch: Path,
    *,
    budget: InspectionBudget,
) -> _InspectionEnvironment:
    common_dir_result = _run_git(
        repo_path,
        ("rev-parse", "--path-format=absolute", "--git-common-dir"),
        budget=budget,
    )
    common_dir_text = os.fsdecode(common_dir_result.stdout)
    if not common_dir_text.endswith("\n"):
        raise GitCommandError("Git common-directory output was not line terminated.")
    common_dir = Path(common_dir_text[:-1].removesuffix("\r"))
    object_format_result = _run_git(
        repo_path,
        ("rev-parse", "--show-object-format"),
        budget=budget,
    )
    try:
        object_format = object_format_result.stdout.decode("ascii").strip()
    except UnicodeDecodeError as error:
        raise GitCommandError("Git returned a non-ASCII object format.") from error
    if object_format not in {"sha1", "sha256"}:
        raise GitCommandError(
            f"Git returned unsupported object format {object_format!r}."
        )

    xdg_config = scratch / "xdg-config"
    xdg_config.mkdir()
    template_directory = scratch / "templates"
    template_directory.mkdir()
    environment = _InspectionEnvironment(os.environ, budget)
    for name in (
        "GIT_ATTR_SOURCE",
        "GIT_COMMON_DIR",
        "GIT_CONFIG_PARAMETERS",
        "GIT_DEFAULT_HASH",
        "GIT_DIR",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_WORK_TREE",
    ):
        environment.pop(name, None)
    for name in tuple(environment):
        if name == "GIT_CONFIG_COUNT" or name.startswith(
            ("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
        ):
            environment.pop(name)
    environment["GIT_ATTR_NOSYSTEM"] = "1"
    environment["GIT_CONFIG_GLOBAL"] = os.devnull
    environment["GIT_CONFIG_NOSYSTEM"] = "1"
    environment["GIT_TEMPLATE_DIR"] = str(template_directory)
    environment["XDG_CONFIG_HOME"] = str(xdg_config)

    metadata_directory = scratch / "git"
    init_args = [
        "init",
        "--bare",
        "--quiet",
        f"--object-format={object_format}",
    ]
    init_args.append(str(metadata_directory))
    _run_git(repo_path, init_args, environment=environment)

    object_directory = metadata_directory / "objects"
    environment["GIT_DIR"] = str(metadata_directory)
    environment["GIT_INDEX_FILE"] = str(scratch / "index")
    environment["GIT_OBJECT_DIRECTORY"] = str(object_directory)
    # The owning inspection resolved this path under its supervised budget.
    environment["GIT_WORK_TREE"] = str(repo_path)
    alternates = [str(common_dir / "objects")]
    inherited_alternates = environment.get("GIT_ALTERNATE_OBJECT_DIRECTORIES")
    if inherited_alternates:
        alternates.append(inherited_alternates)
    environment["GIT_ALTERNATE_OBJECT_DIRECTORIES"] = os.pathsep.join(alternates)
    return environment


def _baseline_entries(
    repo_path: Path,
    baseline_sha: str,
    *,
    environment: Mapping[str, str] | None = None,
    budget: InspectionBudget | None = None,
) -> dict[str, _IndexEntry]:
    result = _run_git(
        repo_path,
        ("ls-tree", "-r", "-z", "--full-tree", baseline_sha, "--"),
        environment=environment,
        budget=budget,
    )
    entries: dict[str, _IndexEntry] = {}
    for item in _nul_items(result.stdout, description="baseline tree"):
        try:
            metadata, encoded_path = item.split(b"\t", 1)
            mode, object_type, object_id = metadata.decode("ascii").split(" ")
        except (UnicodeDecodeError, ValueError) as error:
            raise GitCommandError(
                "Git returned a malformed baseline tree entry."
            ) from error
        if object_type not in {"blob", "commit"}:
            raise GitCommandError(
                f"Git returned unsupported baseline object type {object_type!r}."
            )
        path = os.fsdecode(encoded_path)
        entries[path] = _IndexEntry(mode=mode, object_id=object_id, path=path)
    return entries


def _tracked_entries(
    repo_path: Path,
    *,
    environment: Mapping[str, str] | None = None,
    budget: InspectionBudget | None = None,
) -> dict[str, _IndexEntry]:
    result = _run_git(
        repo_path,
        ("ls-files", "--stage", "-v", "-z", "--"),
        environment=environment,
        budget=budget,
    )
    entries: dict[str, _IndexEntry] = {}
    for item in _nul_items(result.stdout, description="tracked index"):
        if len(item) < 3 or item[1:2] != b" ":
            raise GitCommandError(
                "Git returned a tracked index entry without a valid state tag."
            )
        tag = item[:1]
        if tag.upper() not in {b"H", b"S", b"M"}:
            raise GitCommandError(
                "Cannot safely inspect tracked index state with unexpected "
                f"ls-files tag {os.fsdecode(tag)!r}."
            )
        try:
            metadata, encoded_path = item[2:].split(b"\t", 1)
            mode, object_id, stage = metadata.decode("ascii").split(" ")
        except (UnicodeDecodeError, ValueError) as error:
            raise GitCommandError(
                "Git returned a malformed tracked index entry."
            ) from error
        path = os.fsdecode(encoded_path)
        if stage != "0":
            raise GitCommandError(
                f"Cannot capture unmerged tracked entry {path!r} at index stage {stage}."
            )
        if path in entries:
            raise GitCommandError(f"Git returned duplicate tracked entry {path!r}.")
        entries[path] = _IndexEntry(
            mode=mode,
            object_id=object_id,
            path=path,
            skip_worktree=tag.upper() == b"S",
        )
    return entries


def _physical_tracked_entries(
    repo_path: Path,
    baseline: Mapping[str, _IndexEntry],
    tracked: Mapping[str, _IndexEntry],
    *,
    untracked_paths: Iterable[str],
    environment: Mapping[str, str],
    budget: InspectionBudget,
) -> dict[str, _IndexEntry]:
    desired: dict[str, _IndexEntry] = {}
    replacement_ancestors: set[str] = set()
    symlink_placeholders = any(
        entry.mode == _SYMLINK_MODE for entry in tracked.values()
    ) and _uses_symlink_placeholders(repo_path, budget=budget)
    baseline_gitlinks = {
        path: entry for path, entry in baseline.items() if entry.mode == _GITLINK_MODE
    }
    current_gitlinks = {
        path: entry for path, entry in tracked.items() if entry.mode == _GITLINK_MODE
    }
    if baseline_gitlinks.keys() != current_gitlinks.keys():
        path = next(iter(baseline_gitlinks.keys() ^ current_gitlinks.keys()))
        raise GitCommandError(
            f"Cannot capture changed gitlink/submodule entry {path!r}; "
            "gitlinks are unsupported by final.patch."
        )

    for path, entry in current_gitlinks.items():
        if baseline_gitlinks[path] != entry or _gitlink_has_changes(
            repo_path, path, budget=budget
        ):
            raise GitCommandError(
                f"Cannot capture changed gitlink/submodule entry {path!r}; "
                "gitlinks are unsupported by final.patch."
            )
        desired[path] = entry

    files = [entry for entry in tracked.values() if entry.mode != _GITLINK_MODE]
    for start in range(0, len(files), _TRACKED_BATCH_SIZE):
        batch = files[start : start + _TRACKED_BATCH_SIZE]
        with tempfile.TemporaryDirectory(prefix="ticket-automation-blobs-") as root:
            spool = Path(root)
            preserved, captured, replacements = run_inspection_worker(
                _capture_tracked_batch_local,
                (repo_path, batch, symlink_placeholders, spool, budget),
                budget=budget,
                step=f"capture tracked entries {batch[0].path!r} through {batch[-1].path!r}",
            )
            desired.update((entry.path, entry) for entry in preserved)
            replacement_ancestors.update(replacements)
            desired.update(_hash_captured_files(spool, captured, environment, budget))

    for path in sorted(replacement_ancestors & set(untracked_paths)):
        mode, content = run_inspection_worker(
            _read_repository_entry_local,
            (repo_path, path, None, budget),
            budget=budget,
            step=f"capture replacement repository entry {path}",
        )
        object_id = _hash_blob(repo_path, content, environment=environment)
        desired[path] = _IndexEntry(mode=mode, object_id=object_id, path=path)
    return desired


def _capture_tracked_batch_local(
    repo_path: Path,
    entries: Sequence[_IndexEntry],
    symlink_placeholders: bool,
    spool: Path,
    budget: InspectionBudget,
) -> tuple[list[_IndexEntry], list[tuple[str, str]], set[str]]:
    preserved: list[_IndexEntry] = []
    captured: list[tuple[str, str]] = []
    replacements: set[str] = set()
    for entry in entries:
        if entry.mode not in {_REGULAR_MODE, _EXECUTABLE_MODE, _SYMLINK_MODE}:
            raise GitCommandError(
                f"Cannot capture tracked entry {entry.path!r} with unsupported Git mode "
                f"{entry.mode}."
            )
        kind, ancestor, blob = _capture_tracked_entry_local(
            repo_path,
            entry.path,
            entry.mode,
            entry.skip_worktree,
            entry.mode == _SYMLINK_MODE and symlink_placeholders,
            budget,
        )
        if kind == "preserve":
            preserved.append(entry)
        elif kind == "replacement":
            assert ancestor is not None
            replacements.add(ancestor)
        elif kind == "content":
            assert blob is not None
            mode, content = blob
            # Hash only the bytes we checked. Git must never reopen the live path.
            (spool / str(len(captured))).write_bytes(content)
            captured.append((entry.path, mode))
    return preserved, captured, replacements


def _hash_captured_files(
    spool: Path,
    captured: Sequence[tuple[str, str]],
    environment: Mapping[str, str],
    budget: InspectionBudget,
) -> dict[str, _IndexEntry]:
    if not captured:
        return {}
    blob_names = [str(index) for index in range(len(captured))]
    result = _run_git(
        spool,
        ("hash-object", "-w", "--no-filters", "--", *blob_names),
        environment=environment,
        budget=budget,
    )
    object_ids = result.stdout.decode("ascii", errors="replace").splitlines()
    if len(object_ids) != len(captured) or not all(
        _OBJECT_ID_RE.fullmatch(value) for value in object_ids
    ):
        raise GitCommandError("Git hash-object returned invalid batch results.")
    return {
        path: _IndexEntry(mode=mode, object_id=object_id, path=path)
        for (path, mode), object_id in zip(captured, object_ids, strict=True)
    }


def _inspect_repository_path(
    repo_path: Path,
    path: str,
    *,
    budget: InspectionBudget,
) -> _RepositoryPathInspection:
    relative = Path(path)
    if (
        not path
        or relative.is_absolute()
        or bool(relative.drive)
        or any(part in {os.curdir, os.pardir} for part in relative.parts)
    ):
        raise GitCommandError(f"Git returned unsafe repository-relative path {path!r}.")

    ancestor_states: list[tuple[Path, os.stat_result]] = []
    candidate = repo_path
    for index, component in enumerate(relative.parts[:-1]):
        budget.check(f"inspect repository path {path}")
        candidate /= component
        ancestor_path = Path(*relative.parts[: index + 1]).as_posix()
        try:
            details = candidate.lstat()
        except FileNotFoundError:
            return _RepositoryPathInspection(
                physical_path=repo_path / relative,
                ancestor_states=tuple(ancestor_states),
                blocking_ancestor=ancestor_path,
                blocking_kind="missing",
            )
        if _is_reparse_point(details) and not stat.S_ISLNK(details.st_mode):
            raise GitCommandError(
                f"Cannot capture {path!r}: repository-relative parent "
                f"{ancestor_path!r} is an unsupported reparse point."
            )
        if stat.S_ISLNK(details.st_mode):
            return _RepositoryPathInspection(
                physical_path=repo_path / relative,
                ancestor_states=tuple(ancestor_states),
                blocking_ancestor=ancestor_path,
                blocking_kind="symbolic link",
            )
        if not stat.S_ISDIR(details.st_mode):
            if not stat.S_ISREG(details.st_mode):
                raise GitCommandError(
                    f"Cannot capture {path!r}: repository-relative parent "
                    f"{ancestor_path!r} is an unsupported special entry."
                )
            return _RepositoryPathInspection(
                physical_path=repo_path / relative,
                ancestor_states=tuple(ancestor_states),
                blocking_ancestor=ancestor_path,
                blocking_kind="regular file",
            )
        ancestor_states.append((candidate, details))
        budget.confirm_before_deadline(f"inspect repository path {path}")

    return _RepositoryPathInspection(
        physical_path=repo_path / relative,
        ancestor_states=tuple(ancestor_states),
    )


def _require_unchanged_ancestors(
    display_path: str,
    ancestor_states: tuple[tuple[Path, os.stat_result], ...],
    *,
    budget: InspectionBudget,
) -> None:
    for ancestor, initial in ancestor_states:
        budget.check(f"recheck repository path {display_path}")
        current = ancestor.lstat()
        budget.confirm_before_deadline(f"recheck repository path {display_path}")
        if (
            _is_reparse_point(current)
            or not stat.S_ISDIR(current.st_mode)
            or not _same_entry_state(initial, current)
        ):
            raise OSError(
                f"Repository-relative parent of {display_path!r} changed while "
                "it was captured."
            )


def _read_repository_entry(
    repo_path: Path,
    path: str,
    *,
    tracked_mode: str | None,
    budget: InspectionBudget,
) -> tuple[str, bytes]:
    captured = run_inspection_worker(
        _capture_repository_entry_local,
        (repo_path, path, tracked_mode, budget),
        budget=budget,
        step=f"capture repository entry {path}",
    )
    return captured.mode, captured.content


def _capture_repository_entry(
    repo_path: Path,
    path: str,
    *,
    tracked_mode: str | None,
    budget: InspectionBudget,
) -> _CapturedRepositoryEntry:
    return run_inspection_worker(
        _capture_repository_entry_local,
        (repo_path, path, tracked_mode, budget),
        budget=budget,
        step=f"capture repository entry {path}",
    )


def _capture_repository_entry_local(
    repo_path: Path,
    path: str,
    tracked_mode: str | None,
    budget: InspectionBudget,
) -> _CapturedRepositoryEntry:
    inspection = _inspect_repository_path(repo_path, path, budget=budget)
    if inspection.blocking_ancestor is not None:
        raise GitCommandError(
            f"Cannot capture {path!r}: repository-relative parent "
            f"{inspection.blocking_ancestor!r} is a "
            f"{inspection.blocking_kind}; refusing to follow it."
        )
    initial = inspection.physical_path.lstat()
    mode, content = _read_supported_entry_local(
        inspection.physical_path,
        path,
        tracked_mode,
        False,
        budget,
    )
    final = inspection.physical_path.lstat()
    if not _same_entry_state(initial, final):
        raise OSError(f"Repository entry {path!r} changed while it was captured.")
    _require_unchanged_ancestors(path, inspection.ancestor_states, budget=budget)
    return _CapturedRepositoryEntry(
        repository_path=repo_path,
        physical_path=inspection.physical_path,
        ancestor_states=inspection.ancestor_states,
        entry_state=final,
        mode=mode,
        content=content,
    )


def _read_repository_entry_local(
    repo_path: Path,
    path: str,
    tracked_mode: str | None,
    budget: InspectionBudget,
) -> tuple[str, bytes]:
    captured = _capture_repository_entry_local(repo_path, path, tracked_mode, budget)
    return captured.mode, captured.content


def _capture_tracked_entry_local(
    repo_path: Path,
    path: str,
    tracked_mode: str,
    skip_worktree: bool,
    symlink_placeholder: bool,
    budget: InspectionBudget,
) -> tuple[str, str | None, tuple[str, bytes] | None]:
    inspection = _inspect_repository_path(repo_path, path, budget=budget)
    if inspection.blocking_ancestor is not None:
        if inspection.blocking_kind == "missing":
            return ("preserve" if skip_worktree else "missing"), None, None
        return "replacement", inspection.blocking_ancestor, None
    physical = inspection.physical_path
    try:
        details = physical.lstat()
    except FileNotFoundError:
        return ("preserve" if skip_worktree else "missing"), None, None
    if _is_reparse_point(details) and not stat.S_ISLNK(details.st_mode):
        raise GitCommandError(
            f"Cannot capture {path!r}: reparse points other than symbolic links "
            "are unsupported."
        )
    if stat.S_ISDIR(details.st_mode) and not stat.S_ISLNK(details.st_mode):
        return "directory", None, None
    mode, content = _read_supported_entry_local(
        physical,
        path,
        tracked_mode,
        symlink_placeholder,
        budget,
    )
    _require_unchanged_ancestors(path, inspection.ancestor_states, budget=budget)
    return "content", None, (mode, content)


def _gitlink_has_changes(
    repo_path: Path, path: str, *, budget: InspectionBudget
) -> bool:
    result = _run_git(
        repo_path,
        (
            "diff",
            "--quiet",
            "--no-ext-diff",
            "--no-textconv",
            "--ignore-submodules=none",
            "--",
            path,
        ),
        accepted_returncodes=(0, 1),
        budget=budget,
    )
    return result.returncode == 1


def _uses_symlink_placeholders(repo_path: Path, *, budget: InspectionBudget) -> bool:
    result = _run_git(
        repo_path,
        ("config", "--type=bool", "--get", "core.symlinks"),
        accepted_returncodes=(0, 1),
        budget=budget,
    )
    if result.returncode == 1:
        return os.name == "nt"
    value = result.stdout.strip()
    if value == b"false":
        return True
    if value == b"true":
        return False
    raise GitCommandError("Git returned an invalid core.symlinks boolean value.")


def _read_supported_entry_local(
    physical_path: Path,
    display_path: str,
    tracked_mode: str | None,
    symlink_placeholder: bool,
    budget: InspectionBudget,
) -> tuple[str, bytes]:
    step = f"read repository entry {display_path}"
    budget.check(step)
    initial = physical_path.lstat()
    budget.confirm_before_deadline(step)
    if stat.S_ISLNK(initial.st_mode):
        budget.check(step)
        target = os.readlink(physical_path)
        content = target if isinstance(target, bytes) else os.fsencode(target)
        final = physical_path.lstat()
        budget.confirm_before_deadline(step)
        if not stat.S_ISLNK(final.st_mode) or not _same_entry_state(initial, final):
            raise OSError(
                f"Symbolic link {display_path!r} changed while it was captured."
            )
        return _SYMLINK_MODE, content
    if not stat.S_ISREG(initial.st_mode) or _is_reparse_point(initial):
        raise GitCommandError(
            f"Cannot capture {display_path!r}: expected a regular file or symbolic "
            "link, but found an unsupported special entry."
        )

    flags = os.O_RDONLY
    for name in ("O_BINARY", "O_NOFOLLOW", "O_NONBLOCK"):
        flags |= getattr(os, name, 0)
    budget.check(step)
    descriptor = os.open(physical_path, flags)
    try:
        budget.confirm_before_deadline(step)
        opened = os.fstat(descriptor)
        current = physical_path.lstat()
        budget.confirm_before_deadline(step)
        if (
            not stat.S_ISREG(opened.st_mode)
            or _is_reparse_point(current)
            or not _same_file_state(initial, opened)
            or not _same_file_state(opened, current)
            or not _same_entry_state(initial, current)
        ):
            raise OSError(
                f"Regular file {display_path!r} changed before it could be captured."
            )
        chunks: list[bytes] = []
        while True:
            budget.check(step)
            chunk = os.read(descriptor, 1024 * 1024)
            budget.confirm_before_deadline(step)
            if not chunk:
                break
            chunks.append(chunk)
        budget.check(step)
        final = os.fstat(descriptor)
        final_entry = physical_path.lstat()
        budget.confirm_before_deadline(step)
        if (
            not _same_file_state(opened, final)
            or not _same_file_state(final, final_entry)
            or not _same_entry_state(initial, final_entry)
            or (opened.st_nlink, opened.st_ctime_ns)
            != (final.st_nlink, final.st_ctime_ns)
        ):
            raise OSError(
                f"Regular file {display_path!r} changed while it was captured."
            )
    finally:
        os.close(descriptor)

    if symlink_placeholder:
        mode = _SYMLINK_MODE
    elif os.name == "nt":
        mode = _EXECUTABLE_MODE if tracked_mode == _EXECUTABLE_MODE else _REGULAR_MODE
    else:
        mode = _EXECUTABLE_MODE if initial.st_mode & stat.S_IXUSR else _REGULAR_MODE
    return mode, b"".join(chunks)


def _untracked_regular_paths(
    repo_path: Path,
    paths: Iterable[str],
    *,
    budget: InspectionBudget,
) -> tuple[str, ...]:
    regular: list[str] = []
    for path in paths:
        mode, _ = _read_repository_entry(
            repo_path,
            path,
            tracked_mode=None,
            budget=budget,
        )
        if mode in {_REGULAR_MODE, _EXECUTABLE_MODE}:
            regular.append(path)
    return tuple(regular)


def _require_supported_untracked_entry(
    repo_path: Path,
    path: str,
    *,
    budget: InspectionBudget,
) -> _CapturedRepositoryEntry:
    return _capture_repository_entry(
        repo_path,
        path,
        tracked_mode=None,
        budget=budget,
    )


def _require_captured_entry_unchanged(
    path: str,
    captured: _CapturedRepositoryEntry,
    *,
    budget: InspectionBudget,
) -> None:
    current = _capture_repository_entry(
        captured.repository_path,
        path,
        tracked_mode=None,
        budget=budget,
    )
    same_ancestors = len(captured.ancestor_states) == len(
        current.ancestor_states
    ) and all(
        left_path == right_path and _same_entry_state(left_state, right_state)
        for (left_path, left_state), (right_path, right_state) in zip(
            captured.ancestor_states,
            current.ancestor_states,
            strict=True,
        )
    )
    if (
        captured.physical_path != current.physical_path
        or not same_ancestors
        or not _same_entry_state(captured.entry_state, current.entry_state)
        or captured.mode != current.mode
        or captured.content != current.content
    ):
        raise OSError(f"Untracked entry {path!r} changed while Git captured its patch.")


def _hash_blob(
    repo_path: Path,
    content: bytes,
    *,
    environment: Mapping[str, str],
) -> str:
    result = _run_git(
        repo_path,
        ("hash-object", "-w", "--stdin", "--no-filters"),
        environment=environment,
        stdin=content,
    )
    try:
        object_id = result.stdout.decode("ascii").strip()
    except UnicodeDecodeError as error:
        raise GitCommandError(
            "Git hash-object returned a non-ASCII object ID."
        ) from error
    if not _OBJECT_ID_RE.fullmatch(object_id):
        raise GitCommandError("Git hash-object returned an invalid object ID.")
    return object_id


def _changed_regular_paths(
    baseline: Mapping[str, _IndexEntry],
    desired: Mapping[str, _IndexEntry],
) -> tuple[str, ...]:
    paths: list[str] = []
    for path in sorted(baseline.keys() | desired.keys()):
        before = baseline.get(path)
        after = desired.get(path)
        if before == after:
            continue
        if (
            before is not None and before.mode in {_REGULAR_MODE, _EXECUTABLE_MODE}
        ) or (after is not None and after.mode in {_REGULAR_MODE, _EXECUTABLE_MODE}):
            paths.append(path)
    return tuple(paths)


def _prepare_baseline_index(
    repo_path: Path,
    baseline_sha: str,
    *,
    environment: Mapping[str, str],
    budget: InspectionBudget,
) -> None:
    _run_git(
        repo_path,
        ("read-tree", baseline_sha),
        environment=environment,
        budget=budget,
    )


def _reject_content_transformations(
    repo_path: Path,
    paths: Iterable[str],
    *,
    baseline_sha: str,
    baseline_environment: Mapping[str, str],
    budget: InspectionBudget,
) -> None:
    current_environment = os.environ.copy()
    for path in _unique(paths):
        current = _attributes(
            repo_path,
            path,
            cached=False,
            environment=current_environment,
            budget=budget,
        )
        baseline = _attributes(
            repo_path,
            path,
            cached=True,
            environment=baseline_environment,
            budget=budget,
        )
        for source, values, environment, attribute_source in (
            ("current", current, current_environment, None),
            ("baseline", baseline, baseline_environment, baseline_sha),
        ):
            active = _active_transformations(
                repo_path,
                path,
                values,
                environment=environment,
                attribute_source=attribute_source,
                budget=budget,
            )
            if active:
                detail = ", ".join(active)
                raise GitCommandError(
                    f"Cannot capture {path!r} losslessly because its {source} Git "
                    f"attributes enable content transformation ({detail}). Disable "
                    "the transformation for this changed path or preserve it outside "
                    "the automated handoff."
                )


def _reject_current_content_transformations(
    repo_path: Path,
    paths: Iterable[str],
    *,
    budget: InspectionBudget,
) -> None:
    current_environment = os.environ.copy()
    for path in paths:
        values = _attributes(
            repo_path,
            path,
            cached=False,
            environment=current_environment,
            budget=budget,
        )
        active = _active_transformations(
            repo_path,
            path,
            values,
            environment=current_environment,
            attribute_source=None,
            budget=budget,
        )
        if active:
            raise GitCommandError(
                f"Cannot capture {path!r} losslessly because its Git attributes "
                f"enable content transformation ({', '.join(active)})."
            )


def _active_transformations(
    repo_path: Path,
    path: str,
    values: Mapping[str, str],
    *,
    environment: Mapping[str, str] | None,
    attribute_source: str | None,
    budget: InspectionBudget,
) -> list[str]:
    ambiguous = {
        name: value
        for name, value in values.items()
        if value in _INACTIVE_ATTRIBUTE_VALUES
    }
    literal_values = _ambiguous_attribute_values_are_active(
        repo_path,
        path,
        ambiguous,
        environment=environment,
        attribute_source=attribute_source,
        budget=budget,
    )
    return [
        f"{name}={value}"
        for name, value in values.items()
        if value not in _INACTIVE_ATTRIBUTE_VALUES or name in literal_values
    ]


def _ambiguous_attribute_values_are_active(
    repo_path: Path,
    path: str,
    values: Mapping[str, str],
    *,
    environment: Mapping[str, str] | None,
    attribute_source: str | None,
    budget: InspectionBudget,
) -> frozenset[str]:
    if any(value not in _INACTIVE_ATTRIBUTE_VALUES for value in values.values()):
        raise ValueError("Only reserved-looking attribute values are ambiguous.")
    if not values:
        return frozenset()
    if attribute_source is None:
        if environment is None:
            raise ValueError("Current attribute inspection requires its environment.")
        sources = _current_attribute_sources(
            repo_path,
            path,
            environment=environment,
            budget=budget,
        )
    else:
        if environment is None:
            raise ValueError("Baseline attribute inspection requires its environment.")
        sources = _baseline_attribute_sources(
            repo_path,
            path,
            attribute_source,
            environment=environment,
            budget=budget,
        )
    markers = _attribute_probe_markers(values, sources)
    replacements = {
        f"{name}={value}".encode("ascii"): f"{name}={markers[name]}".encode("ascii")
        for name, value in values.items()
    }
    transformed_sources: list[_AttributeSource] = []
    any_replaced = False
    for source in sources:
        transformed, replaced = _replace_attribute_assignments(
            source.content,
            replacements,
        )
        any_replaced = any_replaced or replaced
        transformed_sources.append(
            _AttributeSource(
                content=transformed,
                source=source.source,
                path=source.path,
            )
        )
    if not any_replaced:
        return frozenset()

    probed = _git_evaluated_attributes(
        repo_path,
        path,
        transformed_sources,
        budget=budget,
    )
    return frozenset(name for name, marker in markers.items() if probed[name] == marker)


def _attribute_probe_markers(
    values: Mapping[str, str],
    sources: Sequence[_AttributeSource],
) -> dict[str, str]:
    combined = b"\0".join(source.content for source in sources)
    markers: dict[str, str] = {}
    for offset, name in enumerate(values):
        suffix = offset
        while True:
            marker = f"ticket-automation-attribute-probe-{suffix}"
            if (
                marker.encode("ascii") not in combined
                and marker not in markers.values()
            ):
                markers[name] = marker
                break
            suffix += len(values)
    return markers


def _replace_attribute_assignments(
    content: bytes,
    replacements: Mapping[bytes, bytes],
) -> tuple[bytes, bool]:
    output: list[bytes] = []
    replaced = False
    for line in content.splitlines(keepends=True):
        body = line.rstrip(b"\r\n")
        ending = line[len(body) :]
        fields_offset = _attribute_fields_offset(body)
        if fields_offset is None:
            output.append(line)
            continue
        parts = _ATTRIBUTE_FIELD_SEPARATOR.split(body[fields_offset:])
        for offset, part in enumerate(parts):
            replacement = replacements.get(part)
            if replacement is not None:
                parts[offset] = replacement
                replaced = True
        output.append(body[:fields_offset] + b"".join(parts) + ending)
    return b"".join(output), replaced


def _attribute_fields_offset(line: bytes) -> int | None:
    offset = 0
    while offset < len(line) and line[offset] in b" \t":
        offset += 1
    if offset == len(line) or line[offset : offset + 1] == b"#":
        return None

    if line[offset : offset + 1] == b'"':
        offset += 1
        while offset < len(line):
            if line[offset : offset + 1] == b"\\":
                offset += 2
                continue
            if line[offset : offset + 1] == b'"':
                offset += 1
                break
            offset += 1
        else:
            return None
        if offset == len(line):
            return None
        return offset
    else:
        while offset < len(line) and line[offset] not in b" \t":
            offset += 1

    if offset == len(line) or line[offset] not in b" \t":
        return None
    return offset


def _git_evaluated_attributes(
    repo_path: Path,
    path: str,
    sources: Sequence[_AttributeSource],
    *,
    budget: InspectionBudget,
) -> dict[str, str]:
    with tempfile.TemporaryDirectory(
        prefix="ticket-automation-attribute-probe-"
    ) as root:
        scratch = Path(root)
        environment = _temporary_git_environment(repo_path, scratch, budget=budget)
        worktree = scratch / "worktree"
        worktree.mkdir()
        environment["GIT_WORK_TREE"] = str(worktree)

        for source in sources:
            if source.source != _REPOSITORY_ATTRIBUTE_SOURCE:
                continue
            if source.path is None:
                raise GitCommandError("Repository attribute source has no path.")
            destination = worktree / Path(source.path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(source.content)

        info_sources = [
            source.content
            for source in sources
            if source.source == _INFO_ATTRIBUTE_SOURCE
        ]
        if info_sources:
            info_path = Path(environment["GIT_DIR"]) / "info" / "attributes"
            info_path.parent.mkdir(parents=True, exist_ok=True)
            info_path.write_bytes(_join_attribute_source_content(info_sources))

        external_sources = [
            source.content
            for source_type in (_SYSTEM_ATTRIBUTE_SOURCE, _GLOBAL_ATTRIBUTE_SOURCE)
            for source in sources
            if source.source == source_type
        ]
        if external_sources:
            external_path = scratch / "external-attributes"
            external_path.write_bytes(_join_attribute_source_content(external_sources))
            _run_git(
                repo_path,
                ("config", "core.attributesFile", str(external_path)),
                environment=environment,
                budget=budget,
            )

        return _attributes(
            repo_path,
            path,
            cached=False,
            environment=environment,
            budget=budget,
        )


def _join_attribute_source_content(contents: Sequence[bytes]) -> bytes:
    result = b""
    for content in contents:
        if result and not result.endswith((b"\n", b"\r")):
            result += b"\n"
        result += content
    return result


def _baseline_attribute_sources(
    repo_path: Path,
    path: str,
    baseline_sha: str,
    *,
    environment: Mapping[str, str],
    budget: InspectionBudget,
) -> tuple[_AttributeSource, ...]:
    baseline = _baseline_entries(
        repo_path,
        baseline_sha,
        environment=environment,
        budget=budget,
    )
    sources: list[_AttributeSource] = []
    for attribute_path in _repository_attribute_paths(path):
        entry = baseline.get(attribute_path)
        if entry is None:
            continue
        if entry.mode not in {_REGULAR_MODE, _EXECUTABLE_MODE}:
            raise GitCommandError(
                f"Cannot safely inspect baseline attribute source {attribute_path!r}."
            )
        result = _run_git(
            repo_path,
            ("cat-file", "blob", entry.object_id),
            environment=environment,
            budget=budget,
        )
        sources.append(
            _AttributeSource(
                content=result.stdout,
                source=_REPOSITORY_ATTRIBUTE_SOURCE,
                path=attribute_path,
            )
        )
    return tuple(sources)


def _current_attribute_sources(
    repo_path: Path,
    path: str,
    *,
    environment: Mapping[str, str],
    budget: InspectionBudget,
) -> tuple[_AttributeSource, ...]:
    sources: list[_AttributeSource] = []
    alternate_tree = environment.get("GIT_ATTR_SOURCE")
    relative_paths = () if alternate_tree else _repository_attribute_paths(path)
    external = _external_attribute_paths(
        repo_path, environment=environment, budget=budget
    )
    candidates = tuple(repo_path / relative for relative in relative_paths) + tuple(
        candidate for _, candidate in external
    )
    contents = run_inspection_worker(
        _read_optional_attribute_sources_local,
        (candidates, budget),
        budget=budget,
        step=f"inspect Git attribute sources for {path!r}",
    )
    if alternate_tree:
        sources.extend(
            _baseline_attribute_sources(
                repo_path,
                path,
                alternate_tree,
                environment=environment,
                budget=budget,
            )
        )
    else:
        index = _tracked_entries(repo_path, environment=environment, budget=budget)
        for relative_path in relative_paths:
            candidate = repo_path / Path(relative_path)
            source = contents[candidate]
            if source is None:
                entry = index.get(relative_path)
                if entry is not None:
                    if entry.mode not in {_REGULAR_MODE, _EXECUTABLE_MODE}:
                        raise GitCommandError(
                            "Cannot safely inspect current attribute source "
                            f"{relative_path!r}."
                        )
                    source = _run_git(
                        repo_path,
                        ("cat-file", "blob", entry.object_id),
                        environment=environment,
                        budget=budget,
                    ).stdout
            if source is not None:
                sources.append(
                    _AttributeSource(
                        content=source,
                        source=_REPOSITORY_ATTRIBUTE_SOURCE,
                        path=relative_path,
                    )
                )

    for source_type, candidate in external:
        source = contents[candidate]
        if source is not None:
            sources.append(
                _AttributeSource(
                    content=source,
                    source=source_type,
                )
            )
    return tuple(sources)


def _repository_attribute_paths(path: str) -> tuple[str, ...]:
    relative = Path(path)
    parents = tuple(reversed(relative.parents))
    return tuple(
        (parent / ".gitattributes").as_posix()
        for parent in parents
        if parent != Path(os.pardir)
    )


def _external_attribute_paths(
    repo_path: Path,
    *,
    environment: Mapping[str, str],
    budget: InspectionBudget,
) -> tuple[tuple[str, Path], ...]:
    paths: list[tuple[str, Path]] = []
    info_result = _run_git(
        repo_path,
        ("rev-parse", "--path-format=absolute", "--git-path", "info/attributes"),
        environment=environment,
        budget=budget,
    )
    paths.append(
        (
            _INFO_ATTRIBUTE_SOURCE,
            _single_git_path(info_result.stdout, "info attributes"),
        )
    )
    for variable, source_type in (
        ("GIT_ATTR_GLOBAL", _GLOBAL_ATTRIBUTE_SOURCE),
        ("GIT_ATTR_SYSTEM", _SYSTEM_ATTRIBUTE_SOURCE),
    ):
        if variable == "GIT_ATTR_SYSTEM" and environment.get("GIT_ATTR_NOSYSTEM"):
            continue
        result = _run_git(
            repo_path,
            ("var", variable),
            environment=environment,
            budget=budget,
            accepted_returncodes=(0, 1),
        )
        if result.returncode == 0:
            paths.append((source_type, _single_git_path(result.stdout, variable)))
    return tuple(paths)


def _single_git_path(output: bytes, description: str) -> Path:
    if b"\0" in output or not output.endswith(b"\n"):
        raise GitCommandError(f"Git returned malformed {description} path output.")
    encoded = output[:-1]
    if encoded.endswith(b"\r"):
        encoded = encoded[:-1]
    if not encoded or b"\n" in encoded or b"\r" in encoded:
        raise GitCommandError(f"Git returned malformed {description} path output.")
    return Path(os.fsdecode(encoded))


def _read_optional_attribute_sources_local(
    candidates: Sequence[Path], budget: InspectionBudget
) -> dict[Path, bytes | None]:
    contents: dict[Path, bytes | None] = {}
    for path in candidates:
        budget.check(f"read Git attribute source {path}")
        contents[path] = _read_optional_attribute_source_local(path, budget)
    return contents


def _read_optional_attribute_source_local(
    path: Path, budget: InspectionBudget
) -> bytes | None:
    try:
        details = path.lstat()
    except FileNotFoundError:
        return None
    if _is_reparse_point(details) or not stat.S_ISREG(details.st_mode):
        raise GitCommandError(
            f"Cannot safely inspect Git attribute source {str(path)!r}; "
            "expected a non-linked regular file."
        )
    _, content = _read_supported_entry_local(
        path,
        str(path),
        _REGULAR_MODE,
        False,
        budget,
    )
    return content


def _attributes(
    repo_path: Path,
    path: str,
    *,
    cached: bool,
    environment: Mapping[str, str] | None = None,
    budget: InspectionBudget,
) -> dict[str, str]:
    args = ["check-attr", "-z"]
    if cached:
        args.append("--cached")
    args.extend((*_TRANSFORM_ATTRIBUTES, "--", path))
    result = _run_git(repo_path, args, environment=environment, budget=budget)
    items = result.stdout.split(b"\0")
    if not items or items[-1] != b"":
        raise GitCommandError("Git attribute output was not NUL-terminated.")
    items.pop()
    if len(items) != len(_TRANSFORM_ATTRIBUTES) * 3:
        raise GitCommandError("Git returned malformed attribute output.")
    values: dict[str, str] = {}
    for offset in range(0, len(items), 3):
        encoded_path, encoded_name, encoded_value = items[offset : offset + 3]
        if os.fsdecode(encoded_path) != path:
            raise GitCommandError(
                "Git attribute output referred to an unexpected path."
            )
        try:
            name = encoded_name.decode("ascii")
            value = encoded_value.decode("utf-8", errors="surrogateescape")
        except UnicodeDecodeError as error:
            raise GitCommandError("Git returned malformed attribute output.") from error
        values[name] = value
    return values


def _tracked_patch(
    repo_path: Path,
    baseline_sha: str,
    desired: Mapping[str, _IndexEntry],
    *,
    environment: Mapping[str, str],
    budget: InspectionBudget,
) -> bytes:
    _run_git(
        repo_path,
        ("read-tree", "--empty"),
        environment=environment,
        budget=budget,
    )
    if desired:
        payload = b"".join(
            f"{entry.mode} {entry.object_id}\t".encode("ascii")
            + os.fsencode(entry.path)
            + b"\0"
            for entry in desired.values()
        )
        _run_git(
            repo_path,
            ("update-index", "-z", "--index-info"),
            environment=environment,
            stdin=payload,
            budget=budget,
        )
    result = _run_git(
        repo_path,
        (
            "diff",
            "--cached",
            "--no-color",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            "--binary",
            "--full-index",
            "--no-ext-diff",
            "--no-textconv",
            "--no-renames",
            baseline_sha,
            "--",
        ),
        environment=environment,
        budget=budget,
    )
    if result.stdout and not result.stdout.endswith(b"\n"):
        raise GitCommandError("Tracked Git patch output was not line-terminated.")
    return result.stdout


def _run_git(
    repo_path: Path,
    args: Sequence[str],
    *,
    environment: Mapping[str, str] | None = None,
    stdin: bytes | None = None,
    accepted_returncodes: tuple[int, ...] = (0,),
    budget: InspectionBudget | None = None,
) -> BinaryProcessResult:
    command = ("git", *args)
    if budget is None and isinstance(environment, _InspectionEnvironment):
        budget = environment.budget
    budget = budget or InspectionBudget("Git audit probe", InspectionPolicy())
    result = run_inspection_command(
        command,
        cwd=repo_path,
        budget=budget,
        step="git " + " ".join(args),
        stdin=stdin,
        env=environment,
    )
    if result.returncode not in accepted_returncodes:
        raise _git_binary_error(result)
    return result


def _git_binary_error(result: BinaryProcessResult) -> GitCommandError:
    stderr = decode_human_output(result.stderr).strip()
    stdout = decode_human_output(result.stdout).strip()
    message = stderr or stdout or "no output"
    command = " ".join(str(argument) for argument in result.args)
    return GitCommandError(
        f"{command} failed with exit code {result.returncode}: {message}"
    )


def _nul_items(output: bytes, *, description: str) -> tuple[bytes, ...]:
    if not output:
        return ()
    if not output.endswith(b"\0"):
        raise GitCommandError(f"Git {description} output was not NUL-terminated.")
    items = tuple(output[:-1].split(b"\0"))
    if any(not item for item in items):
        raise GitCommandError(f"Git {description} output contained an empty entry.")
    return items


def _join_git_sections(parts: Iterable[bytes]) -> bytes:
    sections: list[bytes] = []
    for part in parts:
        if not part:
            continue
        if not part.endswith(b"\n"):
            raise GitCommandError("Git patch section was not line-terminated.")
        sections.append(part)
    return b"".join(sections)


def _join_text_sections(parts: Iterable[str]) -> str:
    content = "\n".join(part for part in parts if part)
    return "" if not content else f"{content}\n"


def _unique(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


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


def _same_file_state(left: os.stat_result, right: os.stat_result) -> bool:
    return (
        left.st_dev,
        left.st_ino,
        left.st_size,
        left.st_mtime_ns,
    ) == (
        right.st_dev,
        right.st_ino,
        right.st_size,
        right.st_mtime_ns,
    )


__all__ = [
    "changed_files_including_untracked",
    "diff_including_untracked",
    "diff_stats_including_untracked",
    "git_no_index_diff",
    "physical_tracked_diff",
]
