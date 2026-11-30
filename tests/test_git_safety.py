from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import FrozenInstanceError, replace

import pytest

from tests.helpers import GIT, create_git_repo, run_git
from ticket_automation import git_safety as git_safety_module
from ticket_automation.git import GitCommandError, GitRepository
from ticket_automation.git_safety import WorkspaceSnapshot
from ticket_automation.workspace_guard import WorkspaceEnvironmentSnapshot

pytestmark = pytest.mark.skipif(
    GIT is None,
    reason="git executable is required for workspace snapshot tests",
)


def _inline_inspection_worker(function, args, **kwargs):
    del kwargs
    return function(*args)


def test_identical_workspace_has_deterministic_fingerprint(tmp_path):
    repository = GitRepository(create_git_repo(tmp_path / "repo"))

    first = WorkspaceSnapshot.capture(repository)
    second = WorkspaceSnapshot.capture(repository)

    assert first.inspection_complete
    assert first.fingerprint == second.fingerprint
    assert first.canonical_json() == second.canonical_json()
    assert first.matches(second)


def test_tracked_modification_changes_fingerprint(tmp_path):
    repository = GitRepository(create_git_repo(tmp_path / "repo"))
    before = WorkspaceSnapshot.capture(repository)

    repository.path.joinpath("file.txt").write_text("changed\n", encoding="utf-8")
    after = WorkspaceSnapshot.capture(repository)

    assert before.fingerprint != after.fingerprint
    assert {change.name for change in before.compare(after)} == {"tracked-diff"}


def test_tracked_identity_distinguishes_autocrlf_equivalent_physical_bytes(
    tmp_path,
):
    repository = GitRepository(create_git_repo(tmp_path / "repo"))
    tracked = repository.path / "file.txt"
    run_git(repository.path, "config", "core.autocrlf", "true")

    tracked.write_bytes(b"same physical text\n")
    lf_snapshot = WorkspaceSnapshot.capture(repository)
    tracked.write_bytes(b"same physical text\r\n")
    crlf_snapshot = WorkspaceSnapshot.capture(repository)

    assert lf_snapshot.inspection_complete
    assert crlf_snapshot.inspection_complete
    assert lf_snapshot.has_unstaged_changes
    assert crlf_snapshot.has_unstaged_changes
    assert lf_snapshot.tracked_diff_sha256 != crlf_snapshot.tracked_diff_sha256
    assert {change.name for change in lf_snapshot.compare(crlf_snapshot)} == {
        "tracked-diff"
    }


def test_physical_tracked_identity_is_stable_for_mixed_non_utf8_content(tmp_path):
    repository = GitRepository(create_git_repo(tmp_path / "repo"))
    run_git(repository.path, "config", "core.autocrlf", "true")
    repository.path.joinpath("file.txt").write_bytes(
        b"non-utf8:\xff\r\nmixed\nwithout-final"
    )

    first = WorkspaceSnapshot.capture(repository)
    second = WorkspaceSnapshot.capture(repository)

    assert first.inspection_complete
    assert first.tracked_diff_sha256 == second.tracked_diff_sha256
    assert first.matches(second)


def test_untracked_path_addition_and_removal_change_fingerprint(tmp_path):
    repository = GitRepository(create_git_repo(tmp_path / "repo"))
    before = WorkspaceSnapshot.capture(repository)
    untracked = repository.path / "new.txt"

    untracked.write_text("new\n", encoding="utf-8")
    added = WorkspaceSnapshot.capture(repository)
    untracked.unlink()
    removed = WorkspaceSnapshot.capture(repository)

    assert before.fingerprint != added.fingerprint
    assert {change.name for change in before.compare(added)} == {"untracked-files"}
    assert removed.fingerprint == before.fingerprint


def test_untracked_content_change_changes_fingerprint(tmp_path):
    repository = GitRepository(create_git_repo(tmp_path / "repo"))
    untracked = repository.path / "new.txt"
    untracked.write_text("one\n", encoding="utf-8")
    before = WorkspaceSnapshot.capture(repository)

    untracked.write_text("two\n", encoding="utf-8")
    after = WorkspaceSnapshot.capture(repository)

    assert before.fingerprint != after.fingerprint
    assert {change.name for change in before.compare(after)} == {"untracked-content"}


def test_untracked_executable_mode_change_changes_fingerprint(
    monkeypatch,
    tmp_path,
):
    """Exercise POSIX mode semantics through a controlled filesystem seam."""

    monkeypatch.setattr(
        git_safety_module, "run_inspection_worker", _inline_inspection_worker
    )
    monkeypatch.setattr(git_safety_module, "_WINDOWS_STAT_MODES", False)
    repository = GitRepository(create_git_repo(tmp_path / "repo"))
    untracked = repository.path / "script.sh"
    untracked.write_text("#!/bin/sh\n", encoding="utf-8")
    original_lstat = type(untracked).lstat
    original_fstat = os.fstat
    executable = False

    class StatWithMode:
        def __init__(self, details, mode):
            self._details = details
            self.st_mode = mode

        def __getattr__(self, name):
            return getattr(self._details, name)

    def with_current_mode(details):
        mode = details.st_mode
        if executable:
            mode |= stat.S_IXUSR
        else:
            mode &= ~stat.S_IXUSR
        return StatWithMode(details, mode)

    def controlled_lstat(path):
        details = original_lstat(path)
        if path == untracked:
            return with_current_mode(details)
        return details

    def controlled_fstat(descriptor):
        return with_current_mode(original_fstat(descriptor))

    monkeypatch.setattr(type(untracked), "lstat", controlled_lstat)
    monkeypatch.setattr(os, "fstat", controlled_fstat)
    before = WorkspaceSnapshot.capture(repository)
    executable = True
    after = WorkspaceSnapshot.capture(repository)

    assert before.inspection_complete
    assert after.inspection_complete
    assert before.fingerprint != after.fingerprint
    assert {change.name for change in before.compare(after)} == {"untracked-mode"}


@pytest.mark.skipif(os.name != "nt", reason="Windows stat behavior is required")
def test_windows_untracked_executable_extension_has_stable_git_identity(tmp_path):
    repository = GitRepository(create_git_repo(tmp_path / "repo"))
    untracked = repository.path / "stable.exe"
    content = b"stable executable content\n"
    untracked.write_bytes(content)

    snapshot = WorkspaceSnapshot.capture(repository)

    assert snapshot.inspection_complete
    assert snapshot.untracked_file_modes == (("stable.exe", "100644"),)
    assert snapshot.untracked_file_hashes == (
        ("stable.exe", hashlib.sha256(content).hexdigest()),
    )


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable mode is required")
def test_real_untracked_executable_mode_change_changes_fingerprint(tmp_path):
    repository = GitRepository(create_git_repo(tmp_path / "repo"))
    untracked = repository.path / "script.sh"
    untracked.write_text("#!/bin/sh\n", encoding="utf-8")
    untracked.chmod(0o644)
    before = WorkspaceSnapshot.capture(repository)

    untracked.chmod(0o755)
    after = WorkspaceSnapshot.capture(repository)

    assert before.inspection_complete
    assert after.inspection_complete
    assert dict(before.untracked_file_modes)["script.sh"] == "100644"
    assert dict(after.untracked_file_modes)["script.sh"] == "100755"
    assert before.fingerprint != after.fingerprint
    assert {change.name for change in before.compare(after)} == {"untracked-mode"}


def test_untracked_link_retargeting_hashes_link_text_without_following(tmp_path):
    repository = GitRepository(create_git_repo(tmp_path / "repo"))
    first_target = tmp_path / "first.txt"
    second_target = tmp_path / "second.txt"
    first_target.write_text("identical\n", encoding="utf-8")
    second_target.write_text("identical\n", encoding="utf-8")
    link = repository.path / "linked.txt"
    try:
        link.symlink_to(first_target)
    except OSError as error:
        pytest.skip(f"symbolic links are unavailable: {error}")
    before = WorkspaceSnapshot.capture(repository)

    link.unlink()
    link.symlink_to(second_target)
    after = WorkspaceSnapshot.capture(repository)

    assert before.inspection_complete
    assert after.inspection_complete
    assert before.untracked_file_modes == (("linked.txt", "120000"),)
    assert after.untracked_file_modes == (("linked.txt", "120000"),)
    assert before.untracked_file_hashes != after.untracked_file_hashes
    assert before.fingerprint != after.fingerprint
    assert {change.name for change in before.compare(after)} == {"untracked-content"}


def test_dangling_untracked_link_has_a_complete_stable_identity(tmp_path):
    repository = GitRepository(create_git_repo(tmp_path / "repo"))
    link = repository.path / "dangling.txt"
    try:
        link.symlink_to("missing-target.txt")
    except OSError as error:
        pytest.skip(f"symbolic links are unavailable: {error}")

    snapshot = WorkspaceSnapshot.capture(repository)

    assert snapshot.inspection_complete
    assert snapshot.untracked_file_modes == (("dangling.txt", "120000"),)
    assert snapshot.untracked_file_hashes == (
        ("dangling.txt", hashlib.sha256(os.fsencode("missing-target.txt")).hexdigest()),
    )


def test_regular_file_to_link_replacement_changes_type_identity(tmp_path):
    repository = GitRepository(create_git_repo(tmp_path / "repo"))
    target = repository.path / "target.txt"
    target.write_text("target\n", encoding="utf-8")
    entry = repository.path / "entry.txt"
    entry.write_text("target.txt", encoding="utf-8")
    before = WorkspaceSnapshot.capture(repository)

    entry.unlink()
    try:
        entry.symlink_to("target.txt")
    except OSError as error:
        pytest.skip(f"symbolic links are unavailable: {error}")
    after = WorkspaceSnapshot.capture(repository)

    assert before.inspection_complete
    assert after.inspection_complete
    assert before.untracked_file_hashes == after.untracked_file_hashes
    assert before.fingerprint != after.fingerprint
    assert {change.name for change in before.compare(after)} == {"untracked-mode"}


def test_oversized_untracked_regular_file_fails_closed(
    monkeypatch,
    tmp_path,
):
    repository = GitRepository(create_git_repo(tmp_path / "repo"))
    repository.path.joinpath("large.bin").write_bytes(b"12345")
    monkeypatch.setattr(git_safety_module, "MAX_UNTRACKED_FILE_BYTES", 4)

    snapshot = WorkspaceSnapshot.capture(repository)

    assert not snapshot.inspection_complete
    assert any("4-byte size limit" in error for error in snapshot.inspection_errors)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFO creation is unavailable")
def test_untracked_fifo_is_rejected_before_open(monkeypatch, tmp_path):
    repository = GitRepository(create_git_repo(tmp_path / "repo"))
    fifo = repository.path / "workspace.fifo"
    os.mkfifo(fifo)
    # Git never enumerates FIFOs, so one reaches inspection only when it
    # replaces a path Git has already listed. Model that listing here.
    assert repository.untracked_files() == ()
    monkeypatch.setattr(
        GitRepository, "untracked_files", lambda self: ("workspace.fifo",)
    )

    snapshot = WorkspaceSnapshot.capture(repository)

    assert not snapshot.inspection_complete
    assert any(
        "untracked-content:workspace.fifo" in error and "unsupported file type" in error
        for error in snapshot.inspection_errors
    )


def test_untracked_special_entry_is_rejected_through_capture(monkeypatch, tmp_path):
    monkeypatch.setattr(
        git_safety_module, "run_inspection_worker", _inline_inspection_worker
    )
    repository = GitRepository(create_git_repo(tmp_path / "repo"))
    entry = repository.path / "special-entry"
    entry.write_bytes(b"content")
    original_lstat = type(entry).lstat

    class StatWithFifoMode:
        def __init__(self, details):
            self._details = details
            self.st_mode = stat.S_IFIFO | stat.S_IRUSR | stat.S_IWUSR

        def __getattr__(self, name):
            return getattr(self._details, name)

    def controlled_lstat(path):
        details = original_lstat(path)
        return StatWithFifoMode(details) if path == entry else details

    monkeypatch.setattr(type(entry), "lstat", controlled_lstat)

    snapshot = WorkspaceSnapshot.capture(repository)

    assert not snapshot.inspection_complete
    assert any(
        "untracked-content:special-entry" in error and "unsupported file type" in error
        for error in snapshot.inspection_errors
    )


def test_untracked_reparse_entry_is_rejected_through_capture(monkeypatch, tmp_path):
    monkeypatch.setattr(
        git_safety_module, "run_inspection_worker", _inline_inspection_worker
    )
    repository = GitRepository(create_git_repo(tmp_path / "repo"))
    entry = repository.path / "reparse-entry"
    entry.write_bytes(b"content")
    original_lstat = type(entry).lstat
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)

    class StatWithReparseAttribute:
        def __init__(self, details):
            self._details = details
            self.st_file_attributes = (
                getattr(details, "st_file_attributes", 0) or 0
            ) | reparse_flag

        def __getattr__(self, name):
            return getattr(self._details, name)

    def controlled_lstat(path):
        details = original_lstat(path)
        return StatWithReparseAttribute(details) if path == entry else details

    monkeypatch.setattr(type(entry), "lstat", controlled_lstat)

    snapshot = WorkspaceSnapshot.capture(repository)

    assert not snapshot.inspection_complete
    assert any(
        "untracked-content:reparse-entry" in error and "reparse point" in error
        for error in snapshot.inspection_errors
    )


def test_regular_file_replacement_during_open_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(
        git_safety_module, "run_inspection_worker", _inline_inspection_worker
    )
    repository = GitRepository(create_git_repo(tmp_path / "repo"))
    entry = repository.path / "entry.txt"
    replacement = tmp_path / "replacement.txt"
    entry.write_text("same content\n", encoding="utf-8")
    replacement.write_text("same content\n", encoding="utf-8")
    original_open = os.open

    def replacing_open(path, flags, *args, **kwargs):
        if path == entry:
            entry.unlink()
            replacement.replace(entry)
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", replacing_open)

    snapshot = WorkspaceSnapshot.capture(repository)

    assert not snapshot.inspection_complete
    assert any(
        "untracked-content:entry.txt" in error
        and "changed before it could be read" in error
        for error in snapshot.inspection_errors
    )


@pytest.mark.parametrize("replacement_timing", ["during", "after"])
def test_regular_file_replacement_while_reading_is_rejected(
    monkeypatch,
    tmp_path,
    replacement_timing,
):
    monkeypatch.setattr(
        git_safety_module, "run_inspection_worker", _inline_inspection_worker
    )
    repository = GitRepository(create_git_repo(tmp_path / "repo"))
    entry = repository.path / "entry.txt"
    entry.write_text("same content\n", encoding="utf-8")
    original_open = os.open
    original_read = os.read
    original_lstat = type(entry).lstat
    entry_descriptor = None
    replaced = False
    entry_path = os.path.normcase(os.path.abspath(entry))

    class StatWithReplacementIdentity:
        def __init__(self, details):
            self._details = details
            self.st_ino = details.st_ino + 1

        def __getattr__(self, name):
            return getattr(self._details, name)

    def is_entry_path(path):
        return os.path.normcase(os.path.abspath(path)) == entry_path

    def controlled_open(path, flags, *args, **kwargs):
        nonlocal entry_descriptor
        descriptor = original_open(path, flags, *args, **kwargs)
        if is_entry_path(path):
            entry_descriptor = descriptor
        return descriptor

    def controlled_lstat(path):
        details = original_lstat(path)
        if is_entry_path(path) and replaced:
            return StatWithReplacementIdentity(details)
        return details

    def replacing_read(descriptor, size):
        nonlocal replaced
        if (
            descriptor == entry_descriptor
            and replacement_timing == "during"
            and not replaced
        ):
            replaced = True
        chunk = original_read(descriptor, size)
        if (
            descriptor == entry_descriptor
            and replacement_timing == "after"
            and not chunk
            and not replaced
        ):
            replaced = True
        return chunk

    monkeypatch.setattr(os, "open", controlled_open)
    monkeypatch.setattr(os, "read", replacing_read)
    monkeypatch.setattr(type(entry), "lstat", controlled_lstat)

    snapshot = WorkspaceSnapshot.capture(repository)

    assert replaced
    assert not snapshot.inspection_complete
    assert any(
        "untracked-content:entry.txt" in error
        and "changed while it was being read" in error
        for error in snapshot.inspection_errors
    )


def test_untracked_path_and_existing_content_changes_are_both_reported(tmp_path):
    repository = GitRepository(create_git_repo(tmp_path / "repo"))
    existing = repository.path / "existing.txt"
    existing.write_text("before\n", encoding="utf-8")
    before = WorkspaceSnapshot.capture(repository)

    existing.write_text("after\n", encoding="utf-8")
    repository.path.joinpath("added.txt").write_text("added\n", encoding="utf-8")
    after = WorkspaceSnapshot.capture(repository)

    assert {change.name for change in before.compare(after)} == {
        "untracked-content",
        "untracked-files",
    }


def test_staging_change_changes_fingerprint(tmp_path):
    repository = GitRepository(create_git_repo(tmp_path / "repo"))
    repository.path.joinpath("file.txt").write_text("changed\n", encoding="utf-8")
    before = WorkspaceSnapshot.capture(repository)

    run_git(repository.path, "add", "file.txt")
    after = WorkspaceSnapshot.capture(repository)

    assert before.fingerprint != after.fingerprint
    assert "staging" in {change.name for change in before.compare(after)}


def test_staged_content_change_with_same_paths_changes_fingerprint(tmp_path):
    repository = GitRepository(create_git_repo(tmp_path / "repo"))
    tracked = repository.path / "file.txt"
    tracked.write_text("first staged version\n", encoding="utf-8")
    run_git(repository.path, "add", "file.txt")
    tracked.write_text("same worktree version\n", encoding="utf-8")
    before = WorkspaceSnapshot.capture(repository)

    run_git(repository.path, "add", "file.txt")
    after = WorkspaceSnapshot.capture(repository)

    assert before.staged_paths == after.staged_paths
    assert before.tracked_diff_sha256 == after.tracked_diff_sha256
    assert before.fingerprint != after.fingerprint
    assert "staging" in {change.name for change in before.compare(after)}


def test_branch_and_head_changes_change_fingerprint(tmp_path):
    repository = GitRepository(create_git_repo(tmp_path / "repo"))
    before = WorkspaceSnapshot.capture(repository)

    run_git(repository.path, "checkout", "-b", "snapshot-branch")
    branch_changed = WorkspaceSnapshot.capture(repository)
    repository.path.joinpath("file.txt").write_text("committed\n", encoding="utf-8")
    run_git(repository.path, "add", "file.txt")
    run_git(repository.path, "commit", "-m", "snapshot head")
    head_changed = WorkspaceSnapshot.capture(repository)

    assert before.fingerprint != branch_changed.fingerprint
    assert "branch" in {change.name for change in before.compare(branch_changed)}
    assert branch_changed.fingerprint != head_changed.fingerprint
    assert "HEAD" in {change.name for change in branch_changed.compare(head_changed)}


def test_environment_root_change_changes_fingerprint(tmp_path):
    repository = GitRepository(create_git_repo(tmp_path / "repo"))
    before = WorkspaceSnapshot.capture(repository)

    environment = repository.path / ".venv"
    environment.mkdir()
    environment.joinpath("pyvenv.cfg").write_text(
        "home = synthetic\n", encoding="utf-8"
    )
    after = WorkspaceSnapshot.capture(repository)

    assert before.fingerprint != after.fingerprint
    assert "environment-roots" in {change.name for change in before.compare(after)}


def test_inspection_error_is_explicit_and_never_matches(monkeypatch, tmp_path):
    repository = GitRepository(create_git_repo(tmp_path / "repo"))

    def fail_head() -> str:
        raise GitCommandError("synthetic inspection failure")

    monkeypatch.setattr(repository, "head_sha", fail_head)
    first = WorkspaceSnapshot.capture(repository)
    second = WorkspaceSnapshot.capture(repository)

    assert not first.inspection_complete
    assert "synthetic inspection failure" in " ".join(first.inspection_errors)
    assert not first.matches(second)
    assert not first.matches_fingerprint(first.fingerprint)
    assert "inspection-incomplete" in {change.name for change in first.compare(second)}


@pytest.mark.parametrize(
    "method_name",
    [
        "current_branch",
        "head_sha",
        "staged_files",
        "staged_diff",
        "has_unstaged_changes",
        "untracked_files",
    ],
)
def test_each_git_inspection_failure_marks_snapshot_incomplete(
    monkeypatch,
    tmp_path,
    method_name,
):
    repository = GitRepository(create_git_repo(tmp_path / "repo"))

    def fail_inspection():
        raise GitCommandError(f"synthetic {method_name} failure")

    monkeypatch.setattr(repository, method_name, fail_inspection)

    snapshot = WorkspaceSnapshot.capture(repository)

    assert not snapshot.inspection_complete
    assert any(method_name in error for error in snapshot.inspection_errors)


def test_physical_tracked_inspection_failure_marks_snapshot_incomplete(
    monkeypatch,
    tmp_path,
):
    repository = GitRepository(create_git_repo(tmp_path / "repo"))

    def fail_inspection(repository, baseline_sha):
        del repository, baseline_sha
        raise GitCommandError("synthetic physical tracked failure")

    monkeypatch.setattr(
        git_safety_module,
        "physical_tracked_diff",
        fail_inspection,
    )

    snapshot = WorkspaceSnapshot.capture(repository)

    assert not snapshot.inspection_complete
    assert any(
        "physical tracked failure" in error for error in snapshot.inspection_errors
    )


def test_untracked_content_read_failure_marks_snapshot_incomplete(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        git_safety_module, "run_inspection_worker", _inline_inspection_worker
    )
    repository = GitRepository(create_git_repo(tmp_path / "repo"))
    repository.path.joinpath("untracked.txt").write_text("content\n", encoding="utf-8")

    def fail_identity(path, *, maximum_bytes):
        raise PermissionError(f"denied: {path}")

    monkeypatch.setattr(
        "ticket_automation.git_safety._untracked_entry_identity",
        fail_identity,
    )

    snapshot = WorkspaceSnapshot.capture(repository)

    assert not snapshot.inspection_complete
    assert any(
        "untracked-content:untracked.txt" in error
        for error in snapshot.inspection_errors
    )


def test_environment_inspection_error_marks_snapshot_incomplete(
    monkeypatch,
    tmp_path,
):
    repository = GitRepository(create_git_repo(tmp_path / "repo"))
    monkeypatch.setattr(
        "ticket_automation.git_safety.capture_workspace_environment_snapshot",
        lambda path, *, budget=None: WorkspaceEnvironmentSnapshot(
            repository_path=path,
            environments=(),
            inspection_errors=("denied environment directory",),
        ),
    )

    snapshot = WorkspaceSnapshot.capture(repository)

    assert not snapshot.inspection_complete
    assert any(
        "denied environment directory" in error for error in snapshot.inspection_errors
    )


def test_snapshot_paths_are_sorted_deterministically(tmp_path):
    repository = GitRepository(create_git_repo(tmp_path / "repo"))
    repository.path.joinpath("z.txt").write_text("z\n", encoding="utf-8")
    repository.path.joinpath("a.txt").write_text("a\n", encoding="utf-8")

    snapshot = WorkspaceSnapshot.capture(repository)
    reordered = replace(
        snapshot,
        untracked_paths=tuple(reversed(snapshot.untracked_paths)),
        untracked_file_hashes=tuple(reversed(snapshot.untracked_file_hashes)),
        untracked_file_modes=tuple(reversed(snapshot.untracked_file_modes)),
    )

    assert snapshot.untracked_paths == ("a.txt", "z.txt")
    assert snapshot.fingerprint == reordered.fingerprint


def test_trusted_snapshot_construction_is_canonical_and_immutable(tmp_path):
    empty_hash = hashlib.sha256(b"").hexdigest()
    a_hash = hashlib.sha256(b"a").hexdigest()
    z_hash = hashlib.sha256(b"z").hexdigest()
    snapshot = WorkspaceSnapshot(
        repository_path=tmp_path / "repo",
        branch="feature/example",
        head_sha="a" * 40,
        staged_paths=("z.py", "a.py"),
        staged_diff_sha256=empty_hash,
        tracked_diff_sha256=empty_hash,
        untracked_paths=("z.txt", "a.txt"),
        untracked_file_hashes=(("z.txt", z_hash), ("a.txt", a_hash)),
        untracked_file_modes=(("z.txt", "100755"), ("a.txt", "100644")),
        environment_roots=("z-env", "a-env"),
        inspection_complete=True,
        has_unstaged_changes=False,
    )

    assert snapshot.inspection_complete
    assert snapshot.staged_paths == ("a.py", "z.py")
    assert snapshot.untracked_paths == ("a.txt", "z.txt")
    assert snapshot.untracked_file_hashes == (("a.txt", a_hash), ("z.txt", z_hash))
    assert snapshot.untracked_file_modes == (
        ("a.txt", "100644"),
        ("z.txt", "100755"),
    )
    assert snapshot.environment_roots == ("a-env", "z-env")
    expected_json = (
        '{"branch":"feature/example","environment_roots":["a-env","z-env"],'
        '"format":"ticket_automation.workspace_snapshot",'
        '"has_unstaged_changes":false,'
        f'"head_sha":"{"a" * 40}","inspection_complete":true,'
        '"inspection_errors":[],"repository_path":'
        f"{json.dumps(snapshot.repository_path.as_posix())},"
        '"schema_version":3,'
        f'"staged_diff_sha256":"{empty_hash}",'
        '"staged_paths":["a.py","z.py"],'
        f'"tracked_diff_sha256":"{empty_hash}",'
        f'"untracked_file_hashes":[["a.txt","{a_hash}"],["z.txt","{z_hash}"]],'
        '"untracked_file_modes":[["a.txt","100644"],["z.txt","100755"]],'
        '"untracked_paths":["a.txt","z.txt"]}'
    )
    assert snapshot.canonical_json() == expected_json
    assert snapshot.fingerprint == hashlib.sha256(expected_json.encode()).hexdigest()
    with pytest.raises(FrozenInstanceError):
        snapshot.__setattr__("branch", "other")


def test_workspace_snapshot_preserves_legacy_positional_inspection_errors(tmp_path):
    empty_hash = hashlib.sha256(b"").hexdigest()

    snapshot = WorkspaceSnapshot(
        tmp_path / "repo",
        "feature/example",
        "a" * 40,
        (),
        empty_hash,
        empty_hash,
        (),
        (),
        (),
        True,
        ("legacy inspection error",),
        (),
        False,
    )

    assert snapshot.inspection_errors == ("legacy inspection error",)
    assert not snapshot.inspection_complete
    assert snapshot.untracked_file_modes == ()


@pytest.mark.parametrize(
    ("changes", "error_fragment"),
    [
        ({"head_sha": None}, "HEAD"),
        ({"staged_diff_sha256": None}, "staged-diff"),
        ({"tracked_diff_sha256": "invalid"}, "tracked-worktree"),
        ({"untracked_file_hashes": ()}, "paths and content hashes"),
        ({"untracked_file_modes": ()}, "paths and Git modes"),
        (
            {
                "untracked_file_modes": (
                    ("file.txt", "100644"),
                    ("file.txt", "100755"),
                )
            },
            "conflicting modes",
        ),
        (
            {"untracked_file_modes": (("file.txt", "100600"),)},
            "invalid Git entry mode",
        ),
    ],
)
def test_invalid_trusted_construction_is_forced_incomplete(
    tmp_path,
    changes,
    error_fragment,
):
    content_hash = hashlib.sha256(b"content").hexdigest()
    empty_hash = hashlib.sha256(b"").hexdigest()
    valid = WorkspaceSnapshot(
        repository_path=tmp_path / "repo",
        branch="feature/example",
        head_sha="a" * 40,
        staged_paths=(),
        staged_diff_sha256=empty_hash,
        tracked_diff_sha256=empty_hash,
        untracked_paths=("file.txt",),
        untracked_file_hashes=(("file.txt", content_hash),),
        untracked_file_modes=(("file.txt", "100644"),),
        environment_roots=(),
        inspection_complete=True,
        has_unstaged_changes=False,
    )

    invalid = replace(
        valid,
        **changes,
        inspection_complete=True,
        inspection_errors=(),
    )

    assert not invalid.inspection_complete
    assert any(error_fragment in error for error in invalid.inspection_errors)
    assert not invalid.matches(invalid)


def test_snapshot_capture_does_not_mutate_git(tmp_path):
    repository = GitRepository(create_git_repo(tmp_path / "repo"))
    repository.path.joinpath("file.txt").write_text("changed\n", encoding="utf-8")
    repository.path.joinpath("untracked.txt").write_text("new\n", encoding="utf-8")
    before_status = run_git(repository.path, "status", "--porcelain=v1")
    before_head = run_git(repository.path, "rev-parse", "HEAD")

    WorkspaceSnapshot.capture(repository)

    assert run_git(repository.path, "status", "--porcelain=v1") == before_status
    assert run_git(repository.path, "rev-parse", "HEAD") == before_head
