from __future__ import annotations

import pytest

from tests.helpers import GIT, create_git_repo, run_git
from ticket_automation import audit as audit_module
from ticket_automation.audit import (
    changed_files_including_untracked,
    diff_including_untracked,
    diff_stats_including_untracked,
    git_no_index_diff,
)
from ticket_automation.git import GitCommandError, GitRepository
from ticket_automation.process_output import BinaryProcessResult


@pytest.mark.skipif(GIT is None, reason="git executable is required for audit tests")
def test_unicode_untracked_file_is_represented_in_baseline_diff(tmp_path):
    repo = create_git_repo(tmp_path / "repo")
    repository = GitRepository(repo)
    baseline = repository.head_sha()
    contents = "kinase α/β signal č - en dash – em dash — José 😀\n"
    repo.joinpath("unicode.txt").write_text(contents, encoding="utf-8")

    patch = diff_including_untracked(repository, baseline)
    stats = diff_stats_including_untracked(repository, baseline)

    assert isinstance(patch, bytes)
    assert b"diff --git a/unicode.txt b/unicode.txt" in patch
    assert f"+{contents.rstrip()}".encode() in patch
    assert "unicode.txt" in stats


@pytest.mark.skipif(GIT is None, reason="git executable is required for audit tests")
@pytest.mark.parametrize("quote_path", ("true", "false"))
def test_unicode_filename_is_used_as_native_path_in_audit(tmp_path, quote_path):
    repo = create_git_repo(tmp_path / "repo")
    repository = GitRepository(repo)
    baseline = repository.head_sha()
    filename = "résumé.txt"
    repo.joinpath(filename).write_text("curriculum vitae\n", encoding="utf-8")
    run_git(repo, "config", "core.quotePath", quote_path)

    changed_files = changed_files_including_untracked(repository, baseline)
    patch = diff_including_untracked(repository, baseline)
    stats = diff_stats_including_untracked(repository, baseline)

    assert changed_files == (filename,)
    assert b"+curriculum vitae" in patch
    assert stats


@pytest.mark.skipif(GIT is None, reason="git executable is required for audit tests")
def test_binary_untracked_file_has_safe_diff_representation(tmp_path):
    repo = create_git_repo(tmp_path / "repo")
    repository = GitRepository(repo)
    baseline = repository.head_sha()
    repo.joinpath("payload.bin").write_bytes(b"\x00\x8d\xffbinary\x00payload")

    patch = diff_including_untracked(repository, baseline)
    stats = diff_stats_including_untracked(repository, baseline)

    assert isinstance(patch, bytes)
    assert b"payload.bin" in patch
    assert b"GIT binary patch" in patch
    assert "payload.bin" in stats


def test_no_index_diff_raises_controlled_error_instead_of_returning_none(
    monkeypatch, tmp_path
):
    def fake_run(command, *, cwd, **kwargs):
        del command, cwd, kwargs
        return BinaryProcessResult(
            args=("git", "diff", "--no-index"),
            returncode=1,
            stdout=None,  # type: ignore[arg-type]
            stderr=b"",
        )

    monkeypatch.setattr(audit_module, "run_inspection_command", fake_run)
    monkeypatch.setattr(
        audit_module,
        "_reject_current_content_transformations",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        audit_module,
        "_require_supported_untracked_entry",
        lambda *args, **kwargs: None,
    )

    with pytest.raises(GitCommandError, match="failed with exit code 1"):
        git_no_index_diff(tmp_path, "file.txt")


def test_no_index_diff_rejects_exit_one_without_difference_output(
    monkeypatch, tmp_path
):
    def fake_run(command, *, cwd, **kwargs):
        del cwd, kwargs
        return BinaryProcessResult(
            args=tuple(command),
            returncode=1,
            stdout=b"",
            stderr=b"fatal: path does not exist",
        )

    monkeypatch.setattr(audit_module, "run_inspection_command", fake_run)
    monkeypatch.setattr(
        audit_module,
        "_reject_current_content_transformations",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        audit_module,
        "_require_supported_untracked_entry",
        lambda *args, **kwargs: None,
    )

    with pytest.raises(GitCommandError, match="path does not exist"):
        git_no_index_diff(tmp_path, "missing.txt")
