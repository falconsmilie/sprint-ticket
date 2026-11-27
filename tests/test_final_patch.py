from __future__ import annotations

import hashlib
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from tests.helpers import GIT, create_git_repo, run_git
from ticket_automation import audit as audit_module
from ticket_automation.application.ports.handoff import FinalPatchCaptureRequest
from ticket_automation.application.ports.inspection import InspectionPolicy
from ticket_automation.audit import changed_files_including_untracked
from ticket_automation.git import GitCommandError, GitRepository
from ticket_automation.git_safety import WorkspaceSnapshot
from ticket_automation.infrastructure import final_patch as final_patch_module
from ticket_automation.infrastructure.final_patch import FileSystemFinalPatchCapture
from ticket_automation.inspection import InspectionBudget, InspectionFailure
from ticket_automation.process_output import BinaryProcessResult


def _git_bytes(
    repository: Path,
    *args: str,
    stdin: bytes | None = None,
    env: dict[str, str] | None = None,
) -> bytes:
    assert GIT is not None
    result = subprocess.run(
        (GIT, *args),
        cwd=repository,
        check=False,
        capture_output=True,
        input=stdin,
        env=env,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")
    return result.stdout


def _capture(repository: Path, baseline: str, destination: Path):
    return FileSystemFinalPatchCapture().capture(
        FinalPatchCaptureRequest(
            repository_path=repository,
            baseline_sha=baseline,
            destination=destination,
        )
    )


@pytest.mark.skipif(GIT is None, reason="git executable is required")
def test_tracked_diff_captures_and_hashes_in_batches(tmp_path, monkeypatch):
    repository = create_git_repo(tmp_path / "repo")
    for name in ("0", "1", "space in name", "z"):
        (repository / name).write_bytes(b"original " + name.encode())
    run_git(repository, "add", ".")
    run_git(repository, "commit", "-m", "tracked files spanning batches")
    baseline = run_git(repository, "rev-parse", "HEAD")
    for name in ("0", "space in name", "z"):
        (repository / name).write_bytes(b"\x00changed\r\n" + name.encode())

    monkeypatch.setattr(audit_module, "_TRACKED_BATCH_SIZE", 2)
    worker = audit_module.run_inspection_worker
    command = audit_module.run_inspection_command
    worker_calls = []
    hash_calls = []

    def observe_worker(function, args, **kwargs):
        worker_calls.append(function)
        return worker(function, args, **kwargs)

    def observe_command(argv, **kwargs):
        if argv[1] == "hash-object":
            hash_calls.append(argv)
        return command(argv, **kwargs)

    monkeypatch.setattr(audit_module, "run_inspection_worker", observe_worker)
    monkeypatch.setattr(audit_module, "run_inspection_command", observe_command)
    patch = audit_module.physical_tracked_diff(GitRepository(repository), baseline)

    assert patch == _git_bytes(
        repository, "diff", "--binary", "--full-index", "--no-renames", baseline, "--"
    )
    assert len(worker_calls) == len(hash_calls) == 3


def test_final_patch_adapter_uses_the_handoff_shared_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    budget = InspectionBudget(
        "final handoff inspection",
        InspectionPolicy(timeout_seconds=7, command_timeout_seconds=3),
    )
    observed: list[InspectionBudget | None] = []

    def capture_diff(repository, baseline_sha, *, budget=None):
        del repository, baseline_sha
        observed.append(budget)
        return b"patch bytes\n"

    monkeypatch.setattr(final_patch_module, "diff_including_untracked", capture_diff)
    destination = tmp_path / "final.patch"

    FileSystemFinalPatchCapture().capture(
        FinalPatchCaptureRequest(
            repository_path=tmp_path,
            baseline_sha="a" * 40,
            destination=destination,
            inspection_budget=budget,
        )
    )

    assert observed == [budget]
    assert destination.read_bytes() == b"patch bytes\n"


@pytest.mark.skipif(GIT is None, reason="git executable is required")
def test_final_patch_filesystem_timeout_does_not_publish_partial_patch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = create_git_repo(tmp_path / "repository")
    baseline = run_git(repository, "rev-parse", "HEAD")
    repository.joinpath("file.txt").write_text("changed\n", encoding="utf-8")
    destination = tmp_path / "run" / "final.patch"
    destination.parent.mkdir()
    budget = InspectionBudget(
        "final handoff inspection",
        InspectionPolicy(timeout_seconds=5, command_timeout_seconds=2),
    )

    def fail_read_worker(function, args, *, budget, step):
        del function, args
        raise InspectionFailure(
            operation=budget.operation,
            step=step,
            limit_seconds=budget.remaining_seconds,
            elapsed_seconds=budget.elapsed_seconds,
            reason="the shared operation deadline was reached",
        )

    monkeypatch.setattr(audit_module, "run_inspection_worker", fail_read_worker)

    with pytest.raises(InspectionFailure, match="final handoff inspection"):
        FileSystemFinalPatchCapture().capture(
            FinalPatchCaptureRequest(
                repository_path=repository,
                baseline_sha=baseline,
                destination=destination,
                inspection_budget=budget,
            )
        )

    assert not destination.exists()


def _prepare_replay(
    repository: Path,
    source: Path,
    baseline: str,
    *,
    symlinks: str = "true",
) -> None:
    repository.mkdir()
    environment = os.environ.copy()
    environment["GIT_ATTR_NOSYSTEM"] = "1"
    global_attributes = repository.parent / f"{repository.name}-global-attributes"
    global_attributes.write_bytes(b"")
    object_format = (
        _git_bytes(
            source,
            "rev-parse",
            "--show-object-format",
            env=environment,
        )
        .decode("ascii")
        .strip()
    )
    _git_bytes(
        repository,
        "init",
        "-q",
        f"--object-format={object_format}",
        env=environment,
    )
    _git_bytes(repository, "config", "core.autocrlf", "false", env=environment)
    _git_bytes(repository, "config", "core.eol", "lf", env=environment)
    _git_bytes(
        repository,
        "config",
        "core.attributesFile",
        str(global_attributes.resolve()),
        env=environment,
    )
    _git_bytes(repository, "config", "core.symlinks", symlinks, env=environment)
    _git_bytes(
        repository,
        "fetch",
        "--no-tags",
        str(source),
        baseline,
        env=environment,
    )
    _git_bytes(repository, "checkout", "--detach", baseline, env=environment)


def _apply_exact_patch(repository: Path, patch: bytes) -> None:
    environment = os.environ.copy()
    environment["GIT_ATTR_NOSYSTEM"] = "1"
    _git_bytes(
        repository,
        "apply",
        "--check",
        "--whitespace=nowarn",
        "-",
        stdin=patch,
        env=environment,
    )
    _git_bytes(
        repository,
        "apply",
        "--whitespace=nowarn",
        "-",
        stdin=patch,
        env=environment,
    )


def _repository_git_state(repository: Path) -> tuple[bytes, str, str, dict[str, bytes]]:
    object_directory = repository / ".git" / "objects"
    objects = {
        path.relative_to(object_directory).as_posix(): path.read_bytes()
        for path in object_directory.rglob("*")
        if path.is_file()
    }
    return (
        repository.joinpath(".git", "index").read_bytes(),
        run_git(repository, "rev-parse", "HEAD"),
        run_git(repository, "symbolic-ref", "--short", "HEAD"),
        objects,
    )


@pytest.mark.skipif(GIT is None, reason="git executable is required")
def test_production_capture_replays_exact_bytes_presence_and_supported_modes(
    tmp_path: Path,
) -> None:
    repository = create_git_repo(tmp_path / "repository")
    run_git(repository, "config", "core.autocrlf", "false")
    run_git(repository, "config", "core.eol", "lf")
    run_git(repository, "config", "core.symlinks", "true")

    baseline_files = {
        ".gitignore": b"ignored.bin\n",
        "binary-mod.bin": b"\x00old-binary\xff\x00",
        "binary-delete.bin": b"\x00delete-me\xfe\x00",
        "nonutf.txt": b"old:\xff\n",
        "lf.txt": b"old lf\n",
        "crlf.txt": b"old crlf\r\n",
        "mixed.txt": b"old\r\nmixed\nend",
        "no-final-newline.txt": b"old without newline",
        "empty-delete.txt": b"",
        "executable.sh": b"#!/bin/sh\necho stable\n",
    }
    for name, content in baseline_files.items():
        repository.joinpath(name).write_bytes(content)

    symlinks_supported = False
    tracked_link = repository / "tracked-link"
    try:
        tracked_link.symlink_to("lf.txt")
        symlinks_supported = tracked_link.is_symlink()
    except OSError:
        symlinks_supported = False

    run_git(repository, "add", "--", *baseline_files)
    if symlinks_supported:
        run_git(repository, "add", "--", "tracked-link")
    run_git(repository, "commit", "-m", "replay baseline")
    baseline = run_git(repository, "rev-parse", "HEAD")

    expected_regular = {
        "file.txt": b"ordinary utf-8 change\n",
        "binary-mod.bin": b"\x00new-binary\x8d\xff\x00payload",
        "binary-add.bin": b"\x00added\x90\xff\x00payload",
        "nonutf.txt": b"changed:\xff\xfe\n",
        "nonutf-added.txt": b"added:\x80\xff\n",
        "lf.txt": b"new lf\nsecond\n",
        "crlf.txt": b"new crlf\r\nsecond\r\n",
        "mixed.txt": b"new\r\nmixed\nlast\r\nwithout-final",
        "no-final-newline.txt": b"new without newline",
        "empty-add.txt": b"",
        "executable.sh": baseline_files["executable.sh"],
        "space and résumé.txt": b"unicode path bytes\xff\n",
    }
    for name, content in expected_regular.items():
        repository.joinpath(name).write_bytes(content)
    repository.joinpath("binary-delete.bin").unlink()
    repository.joinpath("empty-delete.txt").unlink()
    repository.joinpath("ignored.bin").write_bytes(b"not part of final.patch")
    if os.name != "nt":
        repository.joinpath("executable.sh").chmod(0o755)

    expected_links: dict[str, str] = {}
    if symlinks_supported:
        tracked_link.unlink()
        tracked_link.symlink_to("crlf.txt")
        repository.joinpath("added-link").symlink_to("missing-target.txt")
        expected_links = {
            "tracked-link": "crlf.txt",
            "added-link": "missing-target.txt",
        }

    index_path = repository / ".git" / "index"
    index_before = index_path.read_bytes()
    objects_before = {
        path.relative_to(repository / ".git" / "objects"): path.read_bytes()
        for path in repository.joinpath(".git", "objects").rglob("*")
        if path.is_file()
    }
    head_before = run_git(repository, "rev-parse", "HEAD")
    branch_before = run_git(repository, "branch", "--show-current")
    source_before = {
        path: repository.joinpath(path).read_bytes() for path in expected_regular
    }
    destination = tmp_path / "run" / "final.patch"

    reference = _capture(repository, baseline, destination)
    patch = destination.read_bytes()

    assert b"GIT binary patch" in patch
    assert b"Binary files /dev/null" not in patch
    assert b"ignored.bin" not in patch
    assert reference.sha256 == hashlib.sha256(patch).hexdigest()
    assert reference.size_bytes == len(patch)
    assert index_path.read_bytes() == index_before
    assert {
        path.relative_to(repository / ".git" / "objects"): path.read_bytes()
        for path in repository.joinpath(".git", "objects").rglob("*")
        if path.is_file()
    } == objects_before
    assert run_git(repository, "rev-parse", "HEAD") == head_before
    assert run_git(repository, "branch", "--show-current") == branch_before
    assert {
        path: repository.joinpath(path).read_bytes() for path in expected_regular
    } == source_before

    replay = tmp_path / "replay"
    _prepare_replay(replay, repository, baseline)
    _apply_exact_patch(replay, patch)

    for path, expected in expected_regular.items():
        assert replay.joinpath(path).read_bytes() == expected
    assert not replay.joinpath("binary-delete.bin").exists()
    assert not replay.joinpath("empty-delete.txt").exists()
    assert replay.joinpath("empty-add.txt").is_file()
    assert not replay.joinpath("ignored.bin").exists()
    if os.name != "nt":
        assert replay.joinpath("executable.sh").stat().st_mode & stat.S_IXUSR
    for path, target in expected_links.items():
        replayed = replay / path
        assert replayed.is_symlink()
        assert os.readlink(replayed) == target


@pytest.mark.skipif(GIT is None, reason="git executable is required")
def test_capture_bypasses_core_autocrlf_and_replays_physical_crlf_bytes(
    tmp_path: Path,
) -> None:
    repository = create_git_repo(tmp_path / "repository")
    path = repository / "autocrlf.txt"
    path.write_bytes(b"baseline\n")
    run_git(repository, "add", "autocrlf.txt")
    run_git(repository, "commit", "-m", "autocrlf baseline")
    baseline = run_git(repository, "rev-parse", "HEAD")
    run_git(repository, "config", "core.autocrlf", "true")
    path.write_bytes(b"physical\r\nbytes\r\n")
    repository.joinpath("autocrlf-added.txt").write_bytes(b"added\r\nphysical\r\n")

    assert set(
        changed_files_including_untracked(GitRepository(repository), baseline)
    ) == {"autocrlf.txt", "autocrlf-added.txt"}

    destination = tmp_path / "run" / "final.patch"
    _capture(repository, baseline, destination)
    patch = destination.read_bytes()
    replay = tmp_path / "replay"
    _prepare_replay(replay, repository, baseline)
    _apply_exact_patch(replay, patch)

    assert replay.joinpath("autocrlf.txt").read_bytes() == b"physical\r\nbytes\r\n"
    assert replay.joinpath("autocrlf-added.txt").read_bytes() == (
        b"added\r\nphysical\r\n"
    )


@pytest.mark.skipif(GIT is None, reason="git executable is required")
def test_controlled_replay_overrides_hostile_apply_whitespace_policy(
    tmp_path: Path,
) -> None:
    repository = create_git_repo(tmp_path / "repository")
    path = repository / "trailing.txt"
    path.write_bytes(b"baseline\n")
    run_git(repository, "add", "trailing.txt")
    run_git(repository, "commit", "-m", "whitespace baseline")
    baseline = run_git(repository, "rev-parse", "HEAD")
    expected = b"kept trailing spaces  \nkept tab\t\n"
    path.write_bytes(expected)
    destination = tmp_path / "run" / "final.patch"

    _capture(repository, baseline, destination)
    replay = tmp_path / "replay"
    _prepare_replay(replay, repository, baseline)
    run_git(replay, "config", "apply.whitespace", "fix")
    _apply_exact_patch(replay, destination.read_bytes())

    assert replay.joinpath("trailing.txt").read_bytes() == expected


@pytest.mark.skipif(GIT is None, reason="git executable is required")
def test_directory_to_symlink_capture_never_reads_through_linked_parent(
    tmp_path: Path,
) -> None:
    repository = create_git_repo(tmp_path / "repository")
    nested = repository / "nested"
    nested.mkdir()
    nested.joinpath("tracked.txt").write_bytes(b"tracked baseline\n")
    run_git(repository, "add", "nested/tracked.txt")
    run_git(repository, "commit", "-m", "directory baseline")
    baseline = run_git(repository, "rev-parse", "HEAD")

    referent = tmp_path / "outside-referent"
    referent.mkdir()
    referent_bytes = b"outside bytes must never enter the patch\n"
    referent.joinpath("tracked.txt").write_bytes(referent_bytes)
    nested.joinpath("tracked.txt").unlink()
    nested.rmdir()
    try:
        nested.symlink_to(referent, target_is_directory=True)
    except OSError as error:
        pytest.skip(f"native directory symbolic links are unavailable: {error}")
    destination = tmp_path / "run" / "final.patch"

    snapshot = WorkspaceSnapshot.capture(GitRepository(repository))
    assert snapshot.inspection_complete, snapshot.inspection_errors
    _capture(repository, baseline, destination)
    patch = destination.read_bytes()

    assert referent_bytes not in patch
    replay = tmp_path / "replay"
    _prepare_replay(replay, repository, baseline)
    _apply_exact_patch(replay, patch)
    replayed = replay / "nested"
    assert replayed.is_symlink()
    assert os.readlink(replayed) == os.readlink(nested)


@pytest.mark.skipif(
    os.name != "nt" or GIT is None,
    reason="Windows junctions and git are required",
)
def test_reparse_point_parent_fails_capture_and_workspace_inspection(
    tmp_path: Path,
) -> None:
    repository = create_git_repo(tmp_path / "repository")
    nested = repository / "nested"
    nested.mkdir()
    nested.joinpath("tracked.txt").write_bytes(b"tracked baseline\n")
    run_git(repository, "add", "nested/tracked.txt")
    run_git(repository, "commit", "-m", "junction baseline")
    baseline = run_git(repository, "rev-parse", "HEAD")
    nested.joinpath("tracked.txt").unlink()
    nested.rmdir()
    referent = tmp_path / "junction-referent"
    referent.mkdir()
    referent.joinpath("tracked.txt").write_bytes(b"outside junction bytes\n")
    created = subprocess.run(
        ("cmd.exe", "/c", "mklink", "/J", str(nested), str(referent)),
        check=False,
        capture_output=True,
    )
    if created.returncode != 0:
        pytest.skip(
            "native junction creation is unavailable: "
            + created.stderr.decode("utf-8", errors="replace")
        )
    destination = tmp_path / "run" / "final.patch"

    with pytest.raises(GitCommandError, match="unsupported reparse point"):
        _capture(repository, baseline, destination)

    snapshot = WorkspaceSnapshot.capture(GitRepository(repository))
    assert not snapshot.inspection_complete
    assert any(
        "unsupported reparse point" in error for error in snapshot.inspection_errors
    )
    assert not destination.exists()


@pytest.mark.skipif(GIT is None, reason="git executable is required")
def test_sparse_checkout_does_not_turn_excluded_entries_into_deletions(
    tmp_path: Path,
) -> None:
    repository = create_git_repo(tmp_path / "repository")
    included = repository / "included" / "changed.bin"
    excluded = repository / "excluded" / "stable.bin"
    deleted = repository / "deleted" / "removed.bin"
    for path, content in (
        (included, b"included baseline\n"),
        (excluded, b"\x00excluded stable\xff"),
        (deleted, b"delete this\n"),
    ):
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(content)
    run_git(repository, "add", "included", "excluded", "deleted")
    run_git(repository, "commit", "-m", "sparse baseline")
    baseline = run_git(repository, "rev-parse", "HEAD")

    run_git(repository, "sparse-checkout", "init", "--cone")
    run_git(repository, "sparse-checkout", "set", "included", "deleted")
    assert not excluded.exists()
    assert run_git(
        repository, "ls-files", "-v", "--", "excluded/stable.bin"
    ).startswith("S ")
    included.write_bytes(b"\x00included changed\x8d\xff")
    deleted.unlink()
    destination = tmp_path / "run" / "final.patch"

    _capture(repository, baseline, destination)
    patch = destination.read_bytes()
    assert b"excluded/stable.bin" not in patch

    replay = tmp_path / "replay"
    _prepare_replay(replay, repository, baseline)
    _apply_exact_patch(replay, patch)

    assert replay.joinpath("included", "changed.bin").read_bytes() == (
        b"\x00included changed\x8d\xff"
    )
    assert replay.joinpath("excluded", "stable.bin").read_bytes() == (
        b"\x00excluded stable\xff"
    )
    assert not replay.joinpath("deleted", "removed.bin").exists()


@pytest.mark.skipif(GIT is None, reason="git executable is required")
def test_capture_rejects_uninspectable_index_state_before_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = create_git_repo(tmp_path / "repository")
    baseline = run_git(repository, "rev-parse", "HEAD")
    destination = tmp_path / "run" / "final.patch"
    original_run = audit_module.run_inspection_command

    def invalid_index_state(command, **kwargs):
        result = original_run(command, **kwargs)
        if "ls-files" in command and "--stage" in command:
            return BinaryProcessResult(
                args=result.args,
                returncode=result.returncode,
                stdout=b"X" + result.stdout[1:],
                stderr=result.stderr,
            )
        return result

    monkeypatch.setattr(audit_module, "run_inspection_command", invalid_index_state)

    with pytest.raises(GitCommandError, match="unexpected ls-files tag 'X'"):
        _capture(repository, baseline, destination)

    assert not destination.exists()


@pytest.mark.skipif(GIT is None, reason="git executable is required")
def test_production_capture_ignores_hostile_diff_presentation_configuration(
    tmp_path: Path,
) -> None:
    repository = create_git_repo(tmp_path / "repository")
    tracked = repository / "nested" / "tracked.bin"
    tracked.parent.mkdir()
    tracked.write_bytes(b"\x00baseline\xff")
    run_git(repository, "add", "nested/tracked.bin")
    run_git(repository, "commit", "-m", "nested baseline")
    baseline = run_git(repository, "rev-parse", "HEAD")

    run_git(repository, "config", "diff.noprefix", "true")
    run_git(repository, "config", "diff.srcPrefix", "hostile-source/")
    run_git(repository, "config", "diff.dstPrefix", "hostile-destination/")
    run_git(repository, "config", "color.diff", "always")
    run_git(repository, "config", "color.ui", "always")
    tracked_bytes = b"\x00tracked-change\x8d\xff"
    untracked_bytes = b"\x00untracked-addition\x90\xff"
    tracked.write_bytes(tracked_bytes)
    untracked = repository / "nested" / "deeper" / "untracked.bin"
    untracked.parent.mkdir()
    untracked.write_bytes(untracked_bytes)
    destination = tmp_path / "run" / "final.patch"

    _capture(repository, baseline, destination)
    patch = destination.read_bytes()

    assert b"\x1b[" not in patch
    assert b"hostile-source/" not in patch
    assert b"hostile-destination/" not in patch
    assert b"diff --git a/nested/tracked.bin b/nested/tracked.bin" in patch
    assert (
        b"diff --git a/nested/deeper/untracked.bin "
        b"b/nested/deeper/untracked.bin" in patch
    )

    replay = tmp_path / "replay"
    _prepare_replay(replay, repository, baseline)
    _apply_exact_patch(replay, patch)

    assert replay.joinpath("nested", "tracked.bin").read_bytes() == tracked_bytes
    assert (
        replay.joinpath("nested", "deeper", "untracked.bin").read_bytes()
        == untracked_bytes
    )


@pytest.mark.skipif(GIT is None, reason="git executable is required")
def test_symlink_addition_and_change_replay_link_text(tmp_path: Path) -> None:
    repository = create_git_repo(tmp_path / "repository")
    run_git(repository, "config", "core.symlinks", "true")
    tracked = repository / "tracked-link"
    try:
        tracked.symlink_to("file.txt")
    except OSError as error:
        pytest.skip(f"native symbolic links are unavailable: {error}")
    run_git(repository, "add", "tracked-link")
    run_git(repository, "commit", "-m", "symlink baseline")
    baseline = run_git(repository, "rev-parse", "HEAD")
    tracked.unlink()
    tracked.symlink_to("new-target.txt")
    repository.joinpath("added-link").symlink_to("missing-target.txt")
    destination = tmp_path / "run" / "final.patch"

    _capture(repository, baseline, destination)
    replay = tmp_path / "replay"
    _prepare_replay(replay, repository, baseline)
    _apply_exact_patch(replay, destination.read_bytes())

    assert replay.joinpath("tracked-link").is_symlink()
    assert os.readlink(replay / "tracked-link") == "new-target.txt"
    assert replay.joinpath("added-link").is_symlink()
    assert os.readlink(replay / "added-link") == "missing-target.txt"


@pytest.mark.skipif(GIT is None, reason="git executable is required")
def test_symlink_placeholder_is_retained_and_target_change_replays_as_symlink_mode(
    tmp_path: Path,
) -> None:
    repository = create_git_repo(tmp_path / "repository")
    old_target = b"old-target.txt"
    object_id = (
        _git_bytes(
            repository,
            "hash-object",
            "-w",
            "--stdin",
            stdin=old_target,
        )
        .decode("ascii")
        .strip()
    )
    run_git(
        repository,
        "update-index",
        "--add",
        "--cacheinfo",
        f"120000,{object_id},tracked-link",
    )
    run_git(repository, "commit", "-m", "placeholder symlink baseline")
    baseline = run_git(repository, "rev-parse", "HEAD")
    run_git(repository, "config", "core.symlinks", "false")
    _git_bytes(repository, "checkout-index", "--force", "--", "tracked-link")
    placeholder = repository / "tracked-link"
    assert not placeholder.is_symlink()
    assert placeholder.read_bytes() == old_target

    unchanged_destination = tmp_path / "unchanged-run" / "final.patch"
    _capture(repository, baseline, unchanged_destination)

    assert unchanged_destination.read_bytes() == b""

    new_target = b"new-target.txt"
    placeholder.write_bytes(new_target)
    changed_destination = tmp_path / "changed-run" / "final.patch"
    _capture(repository, baseline, changed_destination)
    patch = changed_destination.read_bytes()

    assert b"diff --git a/tracked-link b/tracked-link" in patch
    assert b"new mode 100644" not in patch

    replay = tmp_path / "placeholder-replay"
    _prepare_replay(replay, repository, baseline, symlinks="false")
    environment = os.environ.copy()
    environment["GIT_ATTR_NOSYSTEM"] = "1"
    _git_bytes(
        replay,
        "apply",
        "--check",
        "--index",
        "--whitespace=nowarn",
        "-",
        stdin=patch,
        env=environment,
    )
    _git_bytes(
        replay,
        "apply",
        "--index",
        "--whitespace=nowarn",
        "-",
        stdin=patch,
        env=environment,
    )

    assert replay.joinpath("tracked-link").read_bytes() == new_target
    assert run_git(replay, "ls-files", "--stage", "--", "tracked-link").startswith(
        "120000 "
    )


@pytest.mark.skipif(GIT is None, reason="git executable is required")
def test_untracked_aba_mutation_during_no_index_read_fails_before_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = create_git_repo(tmp_path / "repository")
    baseline = run_git(repository, "rev-parse", "HEAD")
    untracked = repository / "untracked.bin"
    accepted = b"\x00accepted-untracked\xff"
    transient = b"\x00transient-race\xfe"
    untracked.write_bytes(accepted)
    destination = tmp_path / "run" / "final.patch"
    original_run = audit_module.run_inspection_command
    raced = False

    def race_no_index(command, **kwargs):
        nonlocal raced
        if not raced and "--no-index" in command:
            raced = True
            untracked.write_bytes(transient)
            try:
                return original_run(command, **kwargs)
            finally:
                untracked.write_bytes(accepted)
        return original_run(command, **kwargs)

    monkeypatch.setattr(audit_module, "run_inspection_command", race_no_index)

    with pytest.raises(OSError, match="changed while Git captured its patch"):
        _capture(repository, baseline, destination)

    assert raced
    assert untracked.read_bytes() == accepted
    assert not destination.exists()


@pytest.mark.skipif(
    os.name == "nt" or GIT is None,
    reason="POSIX executable mode and git are required",
)
def test_untracked_mode_aba_during_no_index_read_fails_before_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = create_git_repo(tmp_path / "repository")
    baseline = run_git(repository, "rev-parse", "HEAD")
    untracked = repository / "script.sh"
    untracked.write_bytes(b"#!/bin/sh\n")
    untracked.chmod(0o644)
    destination = tmp_path / "run" / "final.patch"
    original_run = audit_module.run_inspection_command
    raced = False

    def race_no_index(command, **kwargs):
        nonlocal raced
        if not raced and "--no-index" in command:
            raced = True
            untracked.chmod(0o755)
            try:
                return original_run(command, **kwargs)
            finally:
                untracked.chmod(0o644)
        return original_run(command, **kwargs)

    monkeypatch.setattr(audit_module, "run_inspection_command", race_no_index)

    with pytest.raises(OSError, match="changed while Git captured its patch"):
        _capture(repository, baseline, destination)

    assert raced
    assert not destination.exists()


@pytest.mark.skipif(
    os.name == "nt" or GIT is None,
    reason="POSIX executable mode and git are required",
)
def test_mode_only_executable_change_replays_git_mode(tmp_path: Path) -> None:
    repository = create_git_repo(tmp_path / "repository")
    script = repository / "mode-only.sh"
    script.write_bytes(b"#!/bin/sh\nexit 0\n")
    script.chmod(0o644)
    run_git(repository, "add", "mode-only.sh")
    run_git(repository, "commit", "-m", "mode baseline")
    baseline = run_git(repository, "rev-parse", "HEAD")
    script.chmod(0o755)
    destination = tmp_path / "run" / "final.patch"

    _capture(repository, baseline, destination)
    replay = tmp_path / "replay"
    _prepare_replay(replay, repository, baseline)
    _apply_exact_patch(replay, destination.read_bytes())

    assert replay.joinpath("mode-only.sh").stat().st_mode & stat.S_IXUSR


def _git_helper_command(script: Path) -> str:
    return f'"{Path(sys.executable).as_posix()}" "{script.as_posix()}"'


@pytest.mark.skipif(GIT is None, reason="git executable is required")
def test_capture_rejects_changed_content_filter_without_executing_it(
    tmp_path: Path,
) -> None:
    repository = create_git_repo(tmp_path / "repository")
    repository.joinpath(".gitattributes").write_bytes(b"filtered.txt filter=f07\n")
    repository.joinpath("filtered.txt").write_bytes(b"baseline\n")
    run_git(repository, "add", ".gitattributes", "filtered.txt")
    run_git(repository, "commit", "-m", "filtered baseline")
    baseline = run_git(repository, "rev-parse", "HEAD")

    marker = tmp_path / "filter-ran"
    helper = tmp_path / "filter.py"
    helper.write_text(
        "import pathlib, sys\n"
        f"pathlib.Path({str(marker)!r}).write_bytes(b'ran')\n"
        "sys.stdout.buffer.write(sys.stdin.buffer.read())\n",
        encoding="utf-8",
    )
    run_git(repository, "config", "filter.f07.clean", _git_helper_command(helper))
    run_git(repository, "config", "filter.f07.required", "true")
    repository.joinpath("filtered.txt").write_bytes(b"physical change\xff\n")
    destination = tmp_path / "run" / "final.patch"

    with pytest.raises(GitCommandError, match=r"filtered\.txt.*filter=f07"):
        _capture(repository, baseline, destination)

    assert not marker.exists()
    assert not destination.exists()


@pytest.mark.skipif(GIT is None, reason="git executable is required")
@pytest.mark.parametrize("driver", ("unset", "unspecified"))
def test_capture_rejects_ambiguous_literal_filter_driver_without_executing_it(
    tmp_path: Path,
    driver: str,
) -> None:
    repository = create_git_repo(tmp_path / "repository")
    repository.joinpath(".gitattributes").write_bytes(
        f"filtered.txt filter={driver}\n".encode("ascii")
    )
    repository.joinpath("filtered.txt").write_bytes(b"baseline\n")
    run_git(repository, "add", ".gitattributes", "filtered.txt")
    run_git(repository, "commit", "-m", "ambiguous filter baseline")
    baseline = run_git(repository, "rev-parse", "HEAD")
    marker = tmp_path / f"{driver}-filter-ran"
    helper = tmp_path / f"{driver}-filter.py"
    helper.write_text(
        "import pathlib, sys\n"
        f"pathlib.Path({str(marker)!r}).write_bytes(b'ran')\n"
        "sys.stdout.buffer.write(sys.stdin.buffer.read())\n",
        encoding="utf-8",
    )
    run_git(repository, "config", f"filter.{driver}.clean", _git_helper_command(helper))
    run_git(
        repository,
        "config",
        f"filter.{driver}.process",
        _git_helper_command(helper),
    )
    run_git(repository, "config", f"filter.{driver}.required", "true")
    repository.joinpath("filtered.txt").write_bytes(b"physical change\xff\n")
    destination = tmp_path / "run" / "final.patch"

    with pytest.raises(
        GitCommandError,
        match=rf"filtered\.txt.*filter={driver}",
    ):
        _capture(repository, baseline, destination)

    assert not marker.exists()
    assert not destination.exists()


@pytest.mark.skipif(GIT is None, reason="git executable is required")
def test_genuinely_unset_and_unspecified_filters_remain_supported(
    tmp_path: Path,
) -> None:
    repository = create_git_repo(tmp_path / "repository")
    repository.joinpath(".gitattributes").write_bytes(b"disabled.txt -filter\n")
    repository.joinpath("disabled.txt").write_bytes(b"disabled baseline\n")
    repository.joinpath("unspecified.txt").write_bytes(b"unspecified baseline\n")
    run_git(repository, "add", ".gitattributes", "disabled.txt", "unspecified.txt")
    run_git(repository, "commit", "-m", "inactive filters baseline")
    baseline = run_git(repository, "rev-parse", "HEAD")
    marker = tmp_path / "inactive-filter-ran"
    helper = tmp_path / "inactive-filter.py"
    helper.write_text(
        "import pathlib, sys\n"
        f"pathlib.Path({str(marker)!r}).write_bytes(b'ran')\n"
        "sys.stdout.buffer.write(sys.stdin.buffer.read())\n",
        encoding="utf-8",
    )
    for driver in ("unset", "unspecified"):
        run_git(
            repository,
            "config",
            f"filter.{driver}.clean",
            _git_helper_command(helper),
        )
        run_git(repository, "config", f"filter.{driver}.required", "true")
    expected_disabled = b"disabled physical change\xff\n"
    expected_unspecified = b"unspecified physical change\xfe\n"
    repository.joinpath("disabled.txt").write_bytes(expected_disabled)
    repository.joinpath("unspecified.txt").write_bytes(expected_unspecified)
    destination = tmp_path / "run" / "final.patch"

    _capture(repository, baseline, destination)

    assert not marker.exists()
    replay = tmp_path / "replay"
    _prepare_replay(replay, repository, baseline)
    _apply_exact_patch(replay, destination.read_bytes())
    assert replay.joinpath("disabled.txt").read_bytes() == expected_disabled
    assert replay.joinpath("unspecified.txt").read_bytes() == expected_unspecified


@pytest.mark.skipif(GIT is None, reason="git executable is required")
@pytest.mark.parametrize("source", ("baseline", "current"))
@pytest.mark.parametrize("value", ("unset", "unspecified"))
@pytest.mark.parametrize(
    "attribute",
    ("text", "eol", "filter", "working-tree-encoding", "ident", "crlf"),
)
def test_reserved_literal_transform_values_are_rejected_from_each_source(
    tmp_path: Path,
    source: str,
    value: str,
    attribute: str,
) -> None:
    repository = create_git_repo(tmp_path / "repository")
    changed = repository / "ambiguous.txt"
    changed.write_bytes(b"baseline\n")
    run_git(repository, "add", "ambiguous.txt")
    baseline_rule = (
        f"ambiguous.txt {attribute}={value}\n"
        if source == "baseline"
        else f"ambiguous.txt -{attribute}\n"
    )
    current_rule = (
        f"ambiguous.txt -{attribute}\n"
        if source == "baseline"
        else f"ambiguous.txt {attribute}={value}\n"
    )
    repository.joinpath(".gitattributes").write_bytes(baseline_rule.encode("ascii"))
    run_git(repository, "add", ".gitattributes")
    run_git(repository, "commit", "-m", "ambiguous attribute baseline")
    baseline = run_git(repository, "rev-parse", "HEAD")
    repository.joinpath(".gitattributes").write_bytes(current_rule.encode("ascii"))
    changed.write_bytes(b"physical change\xff\r\n")
    destination = tmp_path / "run" / "final.patch"

    with pytest.raises(
        GitCommandError,
        match=rf"ambiguous\.txt.*{source}.*{attribute}={value}",
    ):
        _capture(repository, baseline, destination)

    assert not destination.exists()


@pytest.mark.skipif(GIT is None, reason="git executable is required")
@pytest.mark.parametrize("value", ("unset", "unspecified"))
@pytest.mark.parametrize("attribute", ("working-tree-encoding", "filter"))
def test_capture_rejects_reserved_transform_from_git_attr_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    value: str,
    attribute: str,
) -> None:
    repository = create_git_repo(tmp_path / "repository")
    changed = repository / "ambiguous.txt"
    changed.write_bytes(b"baseline\n")
    inactive_rule = f"ambiguous.txt -{attribute}\n"
    repository.joinpath(".gitattributes").write_bytes(inactive_rule.encode("ascii"))
    run_git(repository, "add", ".gitattributes", "ambiguous.txt")
    run_git(repository, "commit", "-m", "inactive attribute baseline")
    baseline = run_git(repository, "rev-parse", "HEAD")

    repository.joinpath(".gitattributes").write_bytes(
        f"ambiguous.txt {attribute}={value}\n".encode("ascii")
    )
    run_git(repository, "add", ".gitattributes")
    run_git(repository, "commit", "-m", "alternate attribute tree")
    alternate = run_git(repository, "rev-parse", "HEAD")
    repository.joinpath(".gitattributes").write_bytes(inactive_rule.encode("ascii"))

    marker = tmp_path / "filter-ran"
    helper = tmp_path / "filter.py"
    helper.write_text(
        "import pathlib, sys\n"
        f"pathlib.Path({str(marker)!r}).write_bytes(b'ran')\n"
        "sys.stdout.buffer.write(sys.stdin.buffer.read())\n",
        encoding="utf-8",
    )
    run_git(repository, "config", f"filter.{value}.clean", _git_helper_command(helper))
    run_git(repository, "config", f"filter.{value}.required", "true")
    changed.write_bytes(b"physical change\xff\r\n")
    destination = tmp_path / "run" / "final.patch"
    environment = os.environ.copy()
    environment["GIT_ATTR_SOURCE"] = alternate
    selected = _git_bytes(
        repository,
        "check-attr",
        attribute,
        "--",
        "ambiguous.txt",
        env=environment,
    )
    assert selected.endswith(f"{attribute}: {value}\n".encode("ascii"))
    monkeypatch.setenv("GIT_ATTR_SOURCE", alternate)

    with pytest.raises(
        GitCommandError,
        match=rf"ambiguous\.txt.*current.*{attribute}={value}",
    ):
        _capture(repository, baseline, destination)

    assert not marker.exists()
    assert not destination.exists()


@pytest.mark.skipif(GIT is None, reason="git executable is required")
@pytest.mark.parametrize(
    ("state", "alternate_assignment", "worktree_assignment"),
    (
        ("unset", "-working-tree-encoding", "!working-tree-encoding"),
        ("unspecified", "!working-tree-encoding", "-working-tree-encoding"),
    ),
)
def test_git_attr_source_preserves_genuine_inactive_transform_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    state: str,
    alternate_assignment: str,
    worktree_assignment: str,
) -> None:
    repository = create_git_repo(tmp_path / "repository")
    changed = repository / "inactive.txt"
    changed.write_bytes(b"baseline\n")
    repository.joinpath(".gitattributes").write_bytes(
        b"inactive.txt -working-tree-encoding\n"
    )
    run_git(repository, "add", ".gitattributes", "inactive.txt")
    run_git(repository, "commit", "-m", "inactive attribute baseline")
    baseline = run_git(repository, "rev-parse", "HEAD")

    repository.joinpath(".gitattributes").write_bytes(
        f"inactive.txt {alternate_assignment}\n".encode("ascii")
    )
    run_git(repository, "add", ".gitattributes")
    run_git(
        repository,
        "commit",
        "--allow-empty",
        "-m",
        "alternate inactive attribute tree",
    )
    alternate = run_git(repository, "rev-parse", "HEAD")
    repository.joinpath(".gitattributes").write_bytes(
        f"inactive.txt {worktree_assignment}\n".encode("ascii")
    )
    expected = b"physical change\xff\r\nwithout-final"
    changed.write_bytes(expected)
    destination = tmp_path / "run" / "final.patch"
    environment = os.environ.copy()
    environment["GIT_ATTR_SOURCE"] = alternate
    selected = _git_bytes(
        repository,
        "check-attr",
        "working-tree-encoding",
        "--",
        "inactive.txt",
        env=environment,
    )
    assert selected.endswith(f"working-tree-encoding: {state}\n".encode("ascii"))
    monkeypatch.setenv("GIT_ATTR_SOURCE", alternate)

    _capture(repository, baseline, destination)
    monkeypatch.delenv("GIT_ATTR_SOURCE")

    replay = tmp_path / "replay"
    _prepare_replay(replay, repository, baseline)
    _apply_exact_patch(replay, destination.read_bytes())
    assert replay.joinpath("inactive.txt").read_bytes() == expected


@pytest.mark.skipif(GIT is None, reason="git executable is required")
@pytest.mark.parametrize("source", ("baseline", "current"))
@pytest.mark.parametrize("value", ("unset", "unspecified"))
@pytest.mark.parametrize(
    "attribute",
    ("text", "eol", "filter", "working-tree-encoding", "ident", "crlf"),
)
def test_quoted_pattern_without_separator_cannot_hide_reserved_literal(
    tmp_path: Path,
    source: str,
    value: str,
    attribute: str,
) -> None:
    repository = create_git_repo(tmp_path / "repository")
    changed = repository / "ambiguous.txt"
    changed.write_bytes(b"baseline\n")
    run_git(repository, "add", "ambiguous.txt")
    literal_rule = f'"ambiguous.txt"{attribute}={value}\n'
    inactive_rule = f'"ambiguous.txt"-{attribute}\n'
    baseline_rule = literal_rule if source == "baseline" else inactive_rule
    current_rule = inactive_rule if source == "baseline" else literal_rule
    repository.joinpath(".gitattributes").write_bytes(baseline_rule.encode("ascii"))
    run_git(repository, "add", ".gitattributes")
    run_git(repository, "commit", "-m", "quoted ambiguous attribute baseline")
    baseline = run_git(repository, "rev-parse", "HEAD")
    repository.joinpath(".gitattributes").write_bytes(current_rule.encode("ascii"))

    marker = tmp_path / "filter-ran"
    helper = tmp_path / "filter.py"
    helper.write_text(
        "import pathlib, sys\n"
        f"pathlib.Path({str(marker)!r}).write_bytes(b'ran')\n"
        "sys.stdout.buffer.write(sys.stdin.buffer.read())\n",
        encoding="utf-8",
    )
    run_git(repository, "config", f"filter.{value}.clean", _git_helper_command(helper))
    run_git(repository, "config", f"filter.{value}.required", "true")
    changed.write_bytes(b"physical change\xff\r\n")
    destination = tmp_path / "run" / "final.patch"

    with pytest.raises(
        GitCommandError,
        match=rf"ambiguous\.txt.*{source}.*{attribute}={value}",
    ):
        _capture(repository, baseline, destination)

    assert not marker.exists()
    assert not destination.exists()


@pytest.mark.skipif(GIT is None, reason="git executable is required")
@pytest.mark.parametrize(
    ("attribute", "state"),
    tuple(
        (attribute, state)
        for attribute in (
            "text",
            "eol",
            "filter",
            "working-tree-encoding",
            "ident",
            "crlf",
        )
        for state in ("unset", "unspecified")
    ),
)
def test_quoted_pattern_without_separator_preserves_genuine_inactive_state(
    tmp_path: Path,
    attribute: str,
    state: str,
) -> None:
    repository = create_git_repo(tmp_path / "repository")
    changed = repository / "inactive.txt"
    changed.write_bytes(b"baseline\n")
    run_git(repository, "add", "inactive.txt")
    assignment = f"-{attribute}" if state == "unset" else f"!{attribute}"
    repository.joinpath(".gitattributes").write_bytes(
        f'"inactive.txt"{assignment}\n'.encode("ascii")
    )
    run_git(repository, "add", ".gitattributes")
    run_git(repository, "commit", "-m", "quoted inactive attribute baseline")
    baseline = run_git(repository, "rev-parse", "HEAD")
    expected = b"physical change\xff\r\nwithout-final"
    changed.write_bytes(expected)
    destination = tmp_path / "run" / "final.patch"

    _capture(repository, baseline, destination)

    replay = tmp_path / "replay"
    _prepare_replay(replay, repository, baseline)
    _apply_exact_patch(replay, destination.read_bytes())
    assert replay.joinpath("inactive.txt").read_bytes() == expected


@pytest.mark.skipif(GIT is None, reason="git executable is required")
@pytest.mark.parametrize(
    ("attribute", "state"),
    tuple(
        (attribute, state)
        for attribute in (
            "text",
            "eol",
            "filter",
            "working-tree-encoding",
            "ident",
            "crlf",
        )
        for state in ("unset", "unspecified")
    ),
)
def test_genuinely_inactive_transform_attributes_remain_replayable(
    tmp_path: Path,
    attribute: str,
    state: str,
) -> None:
    repository = create_git_repo(tmp_path / "repository")
    changed = repository / "inactive.txt"
    changed.write_bytes(b"baseline\n")
    run_git(repository, "add", "inactive.txt")
    assignment = f"-{attribute}" if state == "unset" else f"!{attribute}"
    repository.joinpath(".gitattributes").write_bytes(
        f"inactive.txt {assignment}\n".encode("ascii")
    )
    run_git(repository, "add", ".gitattributes")
    run_git(repository, "commit", "-m", "inactive attribute baseline")
    baseline = run_git(repository, "rev-parse", "HEAD")
    expected = b"physical change\xff\r\nwithout-final"
    changed.write_bytes(expected)
    destination = tmp_path / "run" / "final.patch"

    _capture(repository, baseline, destination)

    replay = tmp_path / "replay"
    _prepare_replay(replay, repository, baseline)
    _apply_exact_patch(replay, destination.read_bytes())
    assert replay.joinpath("inactive.txt").read_bytes() == expected


@pytest.mark.skipif(GIT is None, reason="git executable is required")
@pytest.mark.parametrize("source", ("baseline", "current"))
@pytest.mark.parametrize("value", ("unset", "unspecified"))
def test_git_pattern_selected_reserved_values_are_rejected(
    tmp_path: Path,
    source: str,
    value: str,
) -> None:
    repository = create_git_repo(tmp_path / "repository")
    changed = repository / "1.txt"
    changed.write_bytes(b"baseline\n")
    run_git(repository, "add", "1.txt")
    literal_rule = f"[[:digit:]].txt working-tree-encoding={value}\n"
    inactive_rule = "[[:digit:]].txt -working-tree-encoding\n"
    baseline_rule = literal_rule if source == "baseline" else inactive_rule
    current_rule = inactive_rule if source == "baseline" else literal_rule
    repository.joinpath(".gitattributes").write_bytes(baseline_rule.encode("ascii"))
    run_git(repository, "add", ".gitattributes")
    run_git(repository, "commit", "-m", "pattern attribute baseline")
    baseline = run_git(repository, "rev-parse", "HEAD")
    repository.joinpath(".gitattributes").write_bytes(current_rule.encode("ascii"))
    changed.write_bytes(b"physical change\xff\r\n")
    destination = tmp_path / "run" / "final.patch"

    with pytest.raises(
        GitCommandError,
        match=rf"1\.txt.*{source}.*working-tree-encoding={value}",
    ):
        _capture(repository, baseline, destination)

    assert not destination.exists()


@pytest.mark.skipif(GIT is None, reason="git executable is required")
def test_git_attribute_precedence_and_unrelated_patterns_remain_replayable(
    tmp_path: Path,
) -> None:
    repository = create_git_repo(tmp_path / "repository")
    repository.joinpath("nested").mkdir()
    repository.joinpath(".gitattributes").write_bytes(
        b"[attr]unused working-tree-encoding=unset\n"
        b'"quoted\\040name.txt" eol=unset\n'
        b"escaped\\?.txt filter=unset\n"
        b"unrelated/** crlf=unspecified\n"
        b"*.txt text=unset ident=unspecified\n"
        b"later.txt -text !ident\n"
    )
    repository.joinpath("nested", ".gitattributes").write_bytes(
        b"target.txt -text -ident\n"
    )
    baseline_files = {
        "later.txt": b"later baseline\n",
        "nested/target.txt": b"nested baseline\n",
    }
    for name, content in baseline_files.items():
        repository.joinpath(*name.split("/")).write_bytes(content)
    run_git(repository, "add", ".gitattributes", "nested", "later.txt")
    run_git(repository, "commit", "-m", "inactive precedence baseline")
    baseline = run_git(repository, "rev-parse", "HEAD")

    expected = {
        "later.txt": b"later physical\xff\r\nwithout-final",
        "nested/target.txt": b"nested physical\xfe\nwithout-final",
    }
    for name, content in expected.items():
        repository.joinpath(*name.split("/")).write_bytes(content)
    destination = tmp_path / "run" / "final.patch"

    _capture(repository, baseline, destination)

    replay = tmp_path / "replay"
    _prepare_replay(replay, repository, baseline)
    _apply_exact_patch(replay, destination.read_bytes())
    for name, content in expected.items():
        assert replay.joinpath(*name.split("/")).read_bytes() == content


@pytest.mark.skipif(GIT is None, reason="git executable is required")
def test_sha1_capture_and_replay_ignore_conflicting_default_hash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = create_git_repo(tmp_path / "repository")
    assert run_git(repository, "rev-parse", "--show-object-format") == "sha1"
    baseline = run_git(repository, "rev-parse", "HEAD")
    expected = b"sha1 physical change\xff\r\nwithout-final"
    repository.joinpath("file.txt").write_bytes(expected)
    before_git = _repository_git_state(repository)
    monkeypatch.setenv("GIT_DEFAULT_HASH", "sha256")
    before_workspace = WorkspaceSnapshot.capture(GitRepository(repository))
    destination = tmp_path / "run" / "final.patch"

    _capture(repository, baseline, destination)

    assert WorkspaceSnapshot.capture(GitRepository(repository)) == before_workspace
    assert _repository_git_state(repository) == before_git
    assert repository.joinpath("file.txt").read_bytes() == expected
    replay = tmp_path / "replay"
    _prepare_replay(replay, repository, baseline)
    assert run_git(replay, "rev-parse", "--show-object-format") == "sha1"
    _apply_exact_patch(replay, destination.read_bytes())
    assert replay.joinpath("file.txt").read_bytes() == expected


@pytest.mark.skipif(GIT is None, reason="git executable is required")
def test_sha256_repository_capture_and_replay_use_matching_object_format(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert GIT is not None
    repository = tmp_path / "repository"
    repository.mkdir()
    init = subprocess.run(
        (GIT, "init", "--object-format=sha256"),
        cwd=repository,
        check=False,
        capture_output=True,
    )
    if init.returncode != 0:
        pytest.skip(
            "installed Git does not support SHA-256 repositories: "
            + init.stderr.decode("utf-8", errors="replace").strip()
        )
    run_git(repository, "config", "user.email", "ticket-automation@example.test")
    run_git(repository, "config", "user.name", "Ticket Automation")
    run_git(repository, "config", "core.autocrlf", "false")
    repository.joinpath("file.txt").write_bytes(b"sha256 baseline\n")
    run_git(repository, "add", "file.txt")
    run_git(repository, "commit", "-m", "sha256 baseline")
    assert run_git(repository, "rev-parse", "--show-object-format") == "sha256"
    baseline = run_git(repository, "rev-parse", "HEAD")
    expected = b"sha256 physical change\xfe\nwithout-final"
    repository.joinpath("file.txt").write_bytes(expected)
    before_git = _repository_git_state(repository)
    monkeypatch.setenv("GIT_DEFAULT_HASH", "sha1")
    before_workspace = WorkspaceSnapshot.capture(GitRepository(repository))
    destination = tmp_path / "run" / "final.patch"

    _capture(repository, baseline, destination)

    assert WorkspaceSnapshot.capture(GitRepository(repository)) == before_workspace
    assert _repository_git_state(repository) == before_git
    assert repository.joinpath("file.txt").read_bytes() == expected
    replay = tmp_path / "replay"
    _prepare_replay(replay, repository, baseline)
    assert run_git(replay, "rev-parse", "--show-object-format") == "sha256"
    _apply_exact_patch(replay, destination.read_bytes())
    assert replay.joinpath("file.txt").read_bytes() == expected


@pytest.mark.skipif(GIT is None, reason="git executable is required")
def test_source_info_attributes_cannot_mask_a_baseline_transformation(
    tmp_path: Path,
) -> None:
    repository = create_git_repo(tmp_path / "repository")
    changed = repository / "masked.txt"
    changed.write_bytes(b"baseline\r\n")
    run_git(repository, "add", "masked.txt")
    repository.joinpath(".gitattributes").write_bytes(b"masked.txt text\n")
    run_git(repository, "add", ".gitattributes")
    run_git(repository, "commit", "-m", "baseline transformation")
    baseline = run_git(repository, "rev-parse", "HEAD")
    repository.joinpath(".git", "info", "attributes").write_bytes(b"masked.txt -text\n")
    assert run_git(
        repository,
        "check-attr",
        "--cached",
        "text",
        "--",
        "masked.txt",
    ).endswith("text: unset")
    changed.write_bytes(b"physical change\xff\r\n")
    destination = tmp_path / "run" / "final.patch"

    with pytest.raises(
        GitCommandError,
        match=r"masked\.txt.*baseline.*text=set",
    ):
        _capture(repository, baseline, destination)

    assert not destination.exists()
    replay = tmp_path / "replay"
    _prepare_replay(replay, repository, baseline)
    environment = os.environ.copy()
    environment["GIT_ATTR_NOSYSTEM"] = "1"
    replay_value = _git_bytes(
        replay,
        "check-attr",
        "--cached",
        "text",
        "--",
        "masked.txt",
        env=environment,
    )
    assert replay_value.endswith(b"text: set\n")


@pytest.mark.skipif(GIT is None, reason="git executable is required")
def test_textconv_and_external_diff_helpers_cannot_replace_patch_content(
    tmp_path: Path,
) -> None:
    repository = create_git_repo(tmp_path / "repository")
    repository.joinpath(".gitattributes").write_bytes(b"real.bin diff=f07\n")
    repository.joinpath("real.bin").write_bytes(b"\x00baseline\xff")
    run_git(repository, "add", ".gitattributes", "real.bin")
    run_git(repository, "commit", "-m", "diff helper baseline")
    baseline = run_git(repository, "rev-parse", "HEAD")

    marker = tmp_path / "diff-helper-ran"
    helper = tmp_path / "diff-helper.py"
    helper.write_text(
        "import pathlib, sys\n"
        f"pathlib.Path({str(marker)!r}).write_bytes(b'ran')\n"
        "sys.stdout.write('TRANSFORMED CONTENT\\n')\n",
        encoding="utf-8",
    )
    command = _git_helper_command(helper)
    run_git(repository, "config", "diff.f07.textconv", command)
    run_git(repository, "config", "diff.external", command)
    expected = b"\x00physical-change\x8d\xff\x00"
    repository.joinpath("real.bin").write_bytes(expected)
    destination = tmp_path / "run" / "final.patch"

    _capture(repository, baseline, destination)
    patch = destination.read_bytes()

    assert not marker.exists()
    assert b"TRANSFORMED CONTENT" not in patch
    assert b"GIT binary patch" in patch
    replay = tmp_path / "replay"
    _prepare_replay(replay, repository, baseline)
    _apply_exact_patch(replay, patch)
    assert replay.joinpath("real.bin").read_bytes() == expected


@pytest.mark.skipif(GIT is None, reason="git executable is required")
def test_changed_gitlink_is_an_explicit_capture_failure(tmp_path: Path) -> None:
    repository = create_git_repo(tmp_path / "repository")
    submodule = create_git_repo(tmp_path / "submodule")
    first = run_git(submodule, "rev-parse", "HEAD")
    submodule.joinpath("file.txt").write_bytes(b"second\n")
    run_git(submodule, "add", "file.txt")
    run_git(submodule, "commit", "-m", "second")
    second = run_git(submodule, "rev-parse", "HEAD")
    run_git(
        repository, "update-index", "--add", "--cacheinfo", f"160000,{first},module"
    )
    run_git(repository, "commit", "-m", "gitlink baseline")
    baseline = run_git(repository, "rev-parse", "HEAD")
    run_git(repository, "update-index", "--cacheinfo", f"160000,{second},module")
    destination = tmp_path / "run" / "final.patch"

    with pytest.raises(GitCommandError, match="gitlink/submodule entry 'module'"):
        _capture(repository, baseline, destination)

    assert not destination.exists()
