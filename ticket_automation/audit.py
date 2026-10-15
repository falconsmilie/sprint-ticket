from __future__ import annotations

import os
import re
import stat
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from os import devnull
from pathlib import Path

from .git import GitCommandError, GitRepository
from .process_output import (
    BinaryProcessResult,
    decode_human_output,
    run_binary_command,
)

_REGULAR_MODE = "100644"
_EXECUTABLE_MODE = "100755"
_SYMLINK_MODE = "120000"
_GITLINK_MODE = "160000"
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


@dataclass(frozen=True)
class _IndexEntry:
    mode: str
    object_id: str
    path: str


def diff_including_untracked(
    repository: GitRepository,
    baseline_sha: str,
) -> bytes:
    """Return a replayable patch without decoding or normalising its bytes."""

    untracked = repository.untracked_files()
    with tempfile.TemporaryDirectory(prefix="ticket-automation-final-patch-") as root:
        scratch = Path(root)
        environment = _temporary_git_environment(repository.path, scratch)
        baseline = _baseline_entries(repository.path, baseline_sha)
        tracked = _tracked_entries(repository.path)
        desired = _physical_tracked_entries(
            repository.path,
            baseline,
            tracked,
            environment=environment,
        )
        changed_regular_paths = _changed_regular_paths(baseline, desired)
        untracked_regular_paths = _untracked_regular_paths(
            repository.path,
            untracked,
        )
        _prepare_baseline_index(
            repository.path,
            baseline_sha,
            environment=environment,
        )
        _reject_content_transformations(
            repository.path,
            (*changed_regular_paths, *untracked_regular_paths),
            baseline_environment=environment,
        )
        tracked_patch = _tracked_patch(
            repository.path,
            baseline_sha,
            desired,
            environment=environment,
        )

    sections = [tracked_patch]
    sections.extend(git_no_index_diff(repository.path, path) for path in untracked)
    return _join_git_sections(sections)


def diff_stats_including_untracked(
    repository: GitRepository,
    baseline_sha: str,
) -> str:
    parts = [repository.diff_stats(baseline_sha).rstrip()]
    for file_path in repository.untracked_files():
        parts.append(_git_no_index_stats(repository.path, file_path).rstrip())
    return _join_text_sections(parts)


def changed_files_including_untracked(
    repository: GitRepository,
    baseline_sha: str,
) -> tuple[str, ...]:
    untracked = repository.untracked_files()
    with tempfile.TemporaryDirectory(prefix="ticket-automation-final-patch-") as root:
        environment = _temporary_git_environment(repository.path, Path(root))
        baseline = _baseline_entries(repository.path, baseline_sha)
        desired = _physical_tracked_entries(
            repository.path,
            baseline,
            _tracked_entries(repository.path),
            environment=environment,
        )
    tracked_changes = (
        path
        for path in dict.fromkeys((*baseline, *desired))
        if baseline.get(path) != desired.get(path)
    )
    return _unique((*tracked_changes, *untracked))


def git_no_index_diff(repo_path: Path, file_path: str) -> bytes:
    _reject_current_content_transformations(repo_path, (file_path,))
    return _git_no_index(repo_path, file_path, stats=False)


def _git_no_index_stats(repo_path: Path, file_path: str) -> str:
    return decode_human_output(_git_no_index(repo_path, file_path, stats=True))


def _git_no_index(repo_path: Path, file_path: str, *, stats: bool) -> bytes:
    _require_supported_untracked_entry(repo_path, file_path)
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
        result = run_binary_command(command, cwd=repo_path)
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


def _temporary_git_environment(repo_path: Path, scratch: Path) -> dict[str, str]:
    common_dir_result = _run_git(
        repo_path,
        ("rev-parse", "--path-format=absolute", "--git-common-dir"),
    )
    common_dir_text = os.fsdecode(common_dir_result.stdout)
    if not common_dir_text.endswith("\n"):
        raise GitCommandError("Git common-directory output was not line terminated.")
    common_dir = Path(common_dir_text[:-1].removesuffix("\r"))
    object_directory = scratch / "objects"
    object_directory.mkdir()
    environment = os.environ.copy()
    environment["GIT_INDEX_FILE"] = str(scratch / "index")
    environment["GIT_OBJECT_DIRECTORY"] = str(object_directory)
    alternates = [str(common_dir / "objects")]
    inherited_alternates = environment.get("GIT_ALTERNATE_OBJECT_DIRECTORIES")
    if inherited_alternates:
        alternates.append(inherited_alternates)
    environment["GIT_ALTERNATE_OBJECT_DIRECTORIES"] = os.pathsep.join(alternates)
    return environment


def _baseline_entries(repo_path: Path, baseline_sha: str) -> dict[str, _IndexEntry]:
    result = _run_git(
        repo_path,
        ("ls-tree", "-r", "-z", "--full-tree", baseline_sha, "--"),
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


def _tracked_entries(repo_path: Path) -> dict[str, _IndexEntry]:
    result = _run_git(repo_path, ("ls-files", "--stage", "-z", "--"))
    entries: dict[str, _IndexEntry] = {}
    for item in _nul_items(result.stdout, description="tracked index"):
        try:
            metadata, encoded_path = item.split(b"\t", 1)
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
        entries[path] = _IndexEntry(mode=mode, object_id=object_id, path=path)
    return entries


def _physical_tracked_entries(
    repo_path: Path,
    baseline: Mapping[str, _IndexEntry],
    tracked: Mapping[str, _IndexEntry],
    *,
    environment: Mapping[str, str],
) -> dict[str, _IndexEntry]:
    desired: dict[str, _IndexEntry] = {}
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

    for path, entry in tracked.items():
        baseline_entry = baseline.get(path)
        if entry.mode == _GITLINK_MODE:
            assert baseline_entry is not None
            if baseline_entry != entry or _gitlink_has_changes(repo_path, path):
                raise GitCommandError(
                    f"Cannot capture changed gitlink/submodule entry {path!r}; "
                    "gitlinks are unsupported by final.patch."
                )
            desired[path] = entry
            continue
        if entry.mode not in {_REGULAR_MODE, _EXECUTABLE_MODE, _SYMLINK_MODE}:
            raise GitCommandError(
                f"Cannot capture tracked entry {path!r} with unsupported Git mode "
                f"{entry.mode}."
            )
        physical = repo_path / path
        try:
            details = physical.lstat()
        except FileNotFoundError:
            continue
        if _is_reparse_point(details) and not stat.S_ISLNK(details.st_mode):
            raise GitCommandError(
                f"Cannot capture {path!r}: reparse points other than symbolic "
                "links are unsupported."
            )
        if stat.S_ISDIR(details.st_mode) and not stat.S_ISLNK(details.st_mode):
            continue
        mode, content = _read_supported_entry(
            physical,
            display_path=path,
            tracked_mode=entry.mode,
        )
        object_id = _hash_blob(repo_path, content, environment=environment)
        desired[path] = _IndexEntry(mode=mode, object_id=object_id, path=path)
    return desired


def _gitlink_has_changes(repo_path: Path, path: str) -> bool:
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
    )
    return result.returncode == 1


def _read_supported_entry(
    physical_path: Path,
    *,
    display_path: str,
    tracked_mode: str | None,
) -> tuple[str, bytes]:
    initial = physical_path.lstat()
    if stat.S_ISLNK(initial.st_mode):
        target = os.readlink(physical_path)
        content = target if isinstance(target, bytes) else os.fsencode(target)
        final = physical_path.lstat()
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
    descriptor = os.open(physical_path, flags)
    try:
        opened = os.fstat(descriptor)
        current = physical_path.lstat()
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
        while chunk := os.read(descriptor, 1024 * 1024):
            chunks.append(chunk)
        final = os.fstat(descriptor)
        final_entry = physical_path.lstat()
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

    if os.name == "nt":
        mode = _EXECUTABLE_MODE if tracked_mode == _EXECUTABLE_MODE else _REGULAR_MODE
    else:
        mode = _EXECUTABLE_MODE if initial.st_mode & stat.S_IXUSR else _REGULAR_MODE
    return mode, b"".join(chunks)


def _untracked_regular_paths(
    repo_path: Path,
    paths: Iterable[str],
) -> tuple[str, ...]:
    regular: list[str] = []
    for path in paths:
        mode, _ = _read_supported_entry(
            repo_path / path,
            display_path=path,
            tracked_mode=None,
        )
        if mode in {_REGULAR_MODE, _EXECUTABLE_MODE}:
            regular.append(path)
    return tuple(regular)


def _require_supported_untracked_entry(repo_path: Path, path: str) -> None:
    _read_supported_entry(
        repo_path / path,
        display_path=path,
        tracked_mode=None,
    )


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
) -> None:
    _run_git(
        repo_path,
        ("read-tree", baseline_sha),
        environment=environment,
    )


def _reject_content_transformations(
    repo_path: Path,
    paths: Iterable[str],
    *,
    baseline_environment: Mapping[str, str],
) -> None:
    for path in _unique(paths):
        current = _attributes(repo_path, path, cached=False)
        baseline = _attributes(
            repo_path,
            path,
            cached=True,
            environment=baseline_environment,
        )
        for source, values in (("current", current), ("baseline", baseline)):
            active = [
                f"{name}={value}"
                for name, value in values.items()
                if value not in _INACTIVE_ATTRIBUTE_VALUES
            ]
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
) -> None:
    for path in paths:
        values = _attributes(repo_path, path, cached=False)
        active = [
            f"{name}={value}"
            for name, value in values.items()
            if value not in _INACTIVE_ATTRIBUTE_VALUES
        ]
        if active:
            raise GitCommandError(
                f"Cannot capture {path!r} losslessly because its Git attributes "
                f"enable content transformation ({', '.join(active)})."
            )


def _attributes(
    repo_path: Path,
    path: str,
    *,
    cached: bool,
    environment: Mapping[str, str] | None = None,
) -> dict[str, str]:
    args = ["check-attr", "-z"]
    if cached:
        args.append("--cached")
    args.extend((*_TRANSFORM_ATTRIBUTES, "--", path))
    result = _run_git(repo_path, args, environment=environment)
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
) -> bytes:
    _run_git(repo_path, ("read-tree", "--empty"), environment=environment)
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
        )
    result = _run_git(
        repo_path,
        (
            "diff",
            "--cached",
            "--binary",
            "--full-index",
            "--no-ext-diff",
            "--no-textconv",
            "--no-renames",
            baseline_sha,
            "--",
        ),
        environment=environment,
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
) -> BinaryProcessResult:
    command = ("git", *args)
    result = run_binary_command(
        command,
        cwd=repo_path,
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
]
