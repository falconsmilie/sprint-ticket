from __future__ import annotations

import hashlib
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from tests.helpers import GIT, create_git_repo, run_git
from ticket_automation.application.ports.handoff import FinalPatchCaptureRequest
from ticket_automation.audit import changed_files_including_untracked
from ticket_automation.git import GitCommandError, GitRepository
from ticket_automation.infrastructure.final_patch import FileSystemFinalPatchCapture


def _git_bytes(
    repository: Path,
    *args: str,
    stdin: bytes | None = None,
) -> bytes:
    assert GIT is not None
    result = subprocess.run(
        (GIT, *args),
        cwd=repository,
        check=False,
        capture_output=True,
        input=stdin,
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


def _prepare_replay(repository: Path, source: Path, baseline: str) -> None:
    repository.mkdir()
    _git_bytes(repository, "init", "-q")
    _git_bytes(repository, "config", "core.autocrlf", "false")
    _git_bytes(repository, "config", "core.eol", "lf")
    _git_bytes(repository, "config", "core.symlinks", "true")
    _git_bytes(repository, "fetch", "--no-tags", str(source), baseline)
    _git_bytes(repository, "checkout", "--detach", baseline)


def _apply_exact_patch(repository: Path, patch: bytes) -> None:
    _git_bytes(repository, "apply", "--check", "-", stdin=patch)
    _git_bytes(repository, "apply", "-", stdin=patch)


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
