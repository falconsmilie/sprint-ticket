from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import ticket_automation.cli as cli_module
import ticket_automation.locking as locking_module
import ticket_automation.runs as runs_module
from tests.helpers import (
    GIT,
    create_directory_link,
    create_git_repo,
    remove_directory_link,
    run_cli,
)
from tests.test_locking import start_lock_holder, stop_lock_holder
from tests.test_runs import trusted_run_record
from ticket_automation.locking import (
    RepositoryLockError,
    RepositoryLockInspectionIssue,
    RepositoryLockInventory,
    active_repository_locks,
)
from ticket_automation.models import WorkflowState
from ticket_automation.runs import (
    RUN_SCHEMA_VERSION,
    RunInspectionCategory,
    UnsupportedRunRecordError,
    list_run_records,
    load_owned_run_record,
    save_run_record,
)


def _write_valid_run(
    runs_dir: Path,
    run_id: str,
    *,
    updated_timestamp: str,
) -> Path:
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True)
    record = replace(
        trusted_run_record(WorkflowState.PREPARING, runs_dir.parent / "repository"),
        run_id=run_id,
        ticket_id=run_id.upper(),
        run_ticket_copy_path=str(run_dir / "ticket.md"),
        updated_timestamp=updated_timestamp,
    )
    save_run_record(record, run_dir / "run.json")
    return run_dir


def _direct_inspection_worker(function, args, **_kwargs):
    return function(*args)


def test_mixed_history_returns_ordered_records_and_typed_issues_and_cli_exit_one(
    tmp_path: Path,
) -> None:
    config_dir = tmp_path / "config"
    runs_dir = config_dir / "runs"
    older = _write_valid_run(
        runs_dir,
        "healthy-older",
        updated_timestamp="2026-10-20T10:00:00Z",
    )
    newer = _write_valid_run(
        runs_dir,
        "healthy-newer",
        updated_timestamp="2026-10-21T10:00:00Z",
    )

    malformed = runs_dir / "bad-json"
    malformed.mkdir()
    malformed.joinpath("run.json").write_bytes(b'{"schema_version":')
    unsupported = _write_valid_run(
        runs_dir,
        "old-schema",
        updated_timestamp="2026-10-19T10:00:00Z",
    )
    unsupported_path = unsupported / "run.json"
    unsupported_data = json.loads(unsupported_path.read_text(encoding="utf-8"))
    unsupported_data["schema_version"] = RUN_SCHEMA_VERSION - 1
    unsupported_path.write_text(json.dumps(unsupported_data), encoding="utf-8")
    mismatch = _write_valid_run(
        runs_dir,
        "identity-mismatch",
        updated_timestamp="2026-10-18T10:00:00Z",
    )
    mismatch_path = mismatch / "run.json"
    mismatch_data = json.loads(mismatch_path.read_text(encoding="utf-8"))
    mismatch_data["run_id"] = "somewhere-else"
    mismatch_path.write_text(json.dumps(mismatch_data), encoding="utf-8")
    (runs_dir / "missing-record").mkdir()
    runs_dir.joinpath(".gitkeep").write_text("", encoding="utf-8")

    evidence_paths = (
        older / "run.json",
        newer / "run.json",
        malformed / "run.json",
        unsupported_path,
        mismatch_path,
    )
    before = {
        path: (path.read_bytes(), path.stat().st_mtime_ns) for path in evidence_paths
    }

    inventory = list_run_records(runs_dir)

    assert [record.run_id for record in inventory.records] == [
        "healthy-newer",
        "healthy-older",
    ]
    assert [(issue.entry, issue.category) for issue in inventory.issues] == [
        ("bad-json", RunInspectionCategory.INVALID_RECORD),
        ("identity-mismatch", RunInspectionCategory.IDENTITY_MISMATCH),
        ("missing-record", RunInspectionCategory.MISSING_RECORD),
        ("old-schema", RunInspectionCategory.UNSUPPORTED_SCHEMA),
    ]
    assert not inventory.complete
    with pytest.raises(UnsupportedRunRecordError):
        load_owned_run_record(runs_dir, "old-schema")

    result = run_cli("--config-dir", str(config_dir), "status", cwd=config_dir)

    assert result.returncode == 1
    assert result.stderr == ""
    assert "Run history inspection is incomplete" in result.stdout
    assert result.stdout.index("healthy-newer") < result.stdout.index("healthy-older")
    assert "[invalid_record] bad-json" in result.stdout
    assert "[identity_mismatch] identity-mismatch" in result.stdout
    assert "[missing_record] missing-record" in result.stdout
    assert "[unsupported_schema] old-schema" in result.stdout
    assert {
        path: (path.read_bytes(), path.stat().st_mtime_ns) for path in evidence_paths
    } == before


def test_missing_and_empty_history_are_complete_and_cli_returns_zero(
    tmp_path: Path,
) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()

    missing = run_cli("--config-dir", str(config_dir), "status", cwd=config_dir)
    (config_dir / "runs").mkdir()
    empty = run_cli("--config-dir", str(config_dir), "status", cwd=config_dir)

    assert missing.returncode == 0
    assert empty.returncode == 0
    assert "No runs found" in missing.stdout
    assert "No runs found" in empty.stdout


def test_linked_candidate_is_not_read_or_mutated(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    external = tmp_path / "external"
    runs_dir.mkdir()
    external.mkdir()
    external_record = external / "run.json"
    external_record.write_text('contains "EXTERNAL-SECRET"', encoding="utf-8")
    before = (external_record.read_bytes(), external_record.stat().st_mtime_ns)
    linked = runs_dir / "linked-run"
    link_kind = create_directory_link(linked, external)
    if link_kind is None:
        pytest.skip("directory links are unavailable on this platform")
    try:
        inventory = list_run_records(runs_dir)
        rendered = runs_module.format_status(inventory, runs_dir=runs_dir)

        assert inventory.records == ()
        assert inventory.issues[0].category is RunInspectionCategory.UNSAFE_PATH
        assert "EXTERNAL-SECRET" not in rendered
        assert (
            external_record.read_bytes(),
            external_record.stat().st_mtime_ns,
        ) == before
    finally:
        remove_directory_link(linked)


def test_linked_record_is_not_read_or_mutated(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "linked-record"
    run_dir.mkdir(parents=True)
    external_record = tmp_path / "external-run.json"
    external_record.write_text('contains "EXTERNAL-RECORD"', encoding="utf-8")
    record_path = run_dir / "run.json"
    try:
        record_path.symlink_to(external_record)
    except OSError:
        pytest.skip("file symbolic links are unavailable on this platform")
    before = (external_record.read_bytes(), external_record.stat().st_mtime_ns)

    inventory = list_run_records(runs_dir)
    rendered = runs_module.format_status(inventory, runs_dir=runs_dir)

    assert inventory.records == ()
    assert inventory.issues[0].category is RunInspectionCategory.UNSAFE_PATH
    assert "EXTERNAL-RECORD" not in rendered
    assert (external_record.read_bytes(), external_record.stat().st_mtime_ns) == before


@pytest.mark.skipif(os.name == "nt", reason="native FIFO records require POSIX")
def test_fifo_record_is_rejected_before_read(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "fifo-run"
    run_dir.mkdir(parents=True)
    os.mkfifo(run_dir / "run.json")

    inventory = list_run_records(runs_dir)

    assert inventory.records == ()
    assert inventory.issues[0].category is RunInspectionCategory.UNSAFE_PATH


def test_partial_root_enumeration_retains_observed_healthy_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runs_dir = tmp_path / "runs"
    _write_valid_run(
        runs_dir,
        "healthy-run",
        updated_timestamp="2026-10-21T10:00:00Z",
    )

    class PartialScanner:
        def __init__(self) -> None:
            self._calls = 0

        def __next__(self):
            self._calls += 1
            if self._calls == 1:
                return SimpleNamespace(name="healthy-run")
            raise PermissionError("simulated enumeration failure")

        def close(self) -> None:
            pass

    monkeypatch.setattr(runs_module, "run_inspection_worker", _direct_inspection_worker)
    monkeypatch.setattr(runs_module.os, "scandir", lambda _path: PartialScanner())

    inventory = list_run_records(runs_dir)

    assert [record.run_id for record in inventory.records] == ["healthy-run"]
    assert inventory.issues[0].category is RunInspectionCategory.ROOT_UNAVAILABLE


def test_root_enumeration_cleanup_failure_retains_observed_healthy_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runs_dir = tmp_path / "runs"
    _write_valid_run(
        runs_dir,
        "healthy-run",
        updated_timestamp="2026-10-21T10:00:00Z",
    )

    class CloseFailingScanner:
        def __init__(self) -> None:
            self._returned_entry = False

        def __next__(self):
            if not self._returned_entry:
                self._returned_entry = True
                return SimpleNamespace(name="healthy-run")
            raise StopIteration

        def close(self) -> None:
            raise PermissionError("simulated scanner cleanup failure")

    monkeypatch.setattr(runs_module, "run_inspection_worker", _direct_inspection_worker)
    monkeypatch.setattr(runs_module.os, "scandir", lambda _path: CloseFailingScanner())

    inventory = list_run_records(runs_dir)

    assert [record.run_id for record in inventory.records] == ["healthy-run"]
    assert len(inventory.issues) == 1
    assert inventory.issues[0].category is RunInspectionCategory.ROOT_UNAVAILABLE
    assert "simulated scanner cleanup failure" in inventory.issues[0].explanation


def test_replaced_and_unreadable_entries_do_not_hide_healthy_sibling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runs_dir = tmp_path / "runs"
    _write_valid_run(
        runs_dir,
        "healthy-run",
        updated_timestamp="2026-10-21T10:00:00Z",
    )
    replaced = _write_valid_run(
        runs_dir,
        "replaced-run",
        updated_timestamp="2026-10-20T10:00:00Z",
    )
    _write_valid_run(
        runs_dir,
        "unreadable-run",
        updated_timestamp="2026-10-19T10:00:00Z",
    )
    disappearing = _write_valid_run(
        runs_dir,
        "disappearing-run",
        updated_timestamp="2026-10-18T10:00:00Z",
    )
    original_loader = runs_module.load_run_record_for_owner

    def racing_loader(ownership, *, expected_record_state=None):
        if ownership.run_id == "replaced-run":
            original = replaced.joinpath("run.json").read_bytes()
            replacement = replaced / "replacement.json"
            replacement.write_bytes(original)
            os.replace(replacement, replaced / "run.json")
        if ownership.run_id == "unreadable-run":
            raise PermissionError("simulated unreadable record")
        if ownership.run_id == "disappearing-run":
            disappearing.joinpath("run.json").unlink()
        return original_loader(
            ownership,
            expected_record_state=expected_record_state,
        )

    monkeypatch.setattr(runs_module, "run_inspection_worker", _direct_inspection_worker)
    monkeypatch.setattr(runs_module, "load_run_record_for_owner", racing_loader)

    inventory = list_run_records(runs_dir)

    assert [record.run_id for record in inventory.records] == ["healthy-run"]
    assert [(issue.entry, issue.category) for issue in inventory.issues] == [
        ("disappearing-run", RunInspectionCategory.UNAVAILABLE_ENTRY),
        ("replaced-run", RunInspectionCategory.UNAVAILABLE_ENTRY),
        ("unreadable-run", RunInspectionCategory.UNAVAILABLE_ENTRY),
    ]


def test_root_identity_loss_stops_before_adopting_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runs_dir = tmp_path / "runs"
    _write_valid_run(
        runs_dir,
        "healthy-run",
        updated_timestamp="2026-10-21T10:00:00Z",
    )
    original_matches = runs_module._runs_root_matches
    checks = 0

    def replaced_after_enumeration(requested_root, root, identity):
        nonlocal checks
        checks += 1
        return original_matches(requested_root, root, identity) and checks == 1

    monkeypatch.setattr(runs_module, "run_inspection_worker", _direct_inspection_worker)
    monkeypatch.setattr(runs_module, "_runs_root_matches", replaced_after_enumeration)

    inventory = list_run_records(runs_dir)

    assert inventory.records == ()
    assert inventory.issues[0].category is RunInspectionCategory.ROOT_UNAVAILABLE


@pytest.mark.parametrize("root_kind", ["file", "unreadable"])
def test_unavailable_root_is_not_reported_as_complete_empty_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    root_kind: str,
) -> None:
    runs_dir = tmp_path / "runs"
    if root_kind == "file":
        runs_dir.write_text("not a directory", encoding="utf-8")
    else:
        runs_dir.mkdir()
        monkeypatch.setattr(
            runs_module, "run_inspection_worker", _direct_inspection_worker
        )

        def fail_scandir(_path):
            raise PermissionError("simulated root denial")

        monkeypatch.setattr(runs_module.os, "scandir", fail_scandir)

    inventory = list_run_records(runs_dir)

    assert inventory.records == ()
    assert not inventory.complete
    assert inventory.issues[0].category is RunInspectionCategory.ROOT_UNAVAILABLE


def test_control_characters_are_escaped_in_issue_output(tmp_path: Path) -> None:
    issue = runs_module.RunInspectionIssue(
        entry="bad\nname",
        category=RunInspectionCategory.INVALID_RECORD,
        explanation="bad\rrecord\ttext",
    )
    inventory = runs_module.RunInventory(records=(), issues=(issue,))

    rendered = runs_module.format_status(inventory, runs_dir=tmp_path / "runs")

    assert "bad\\nname" in rendered
    assert "bad\\rrecord\\ttext" in rendered
    assert "bad\nname" not in rendered


def test_cli_keeps_healthy_history_when_ownership_probe_is_incomplete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_dir = tmp_path / "config"
    _write_valid_run(
        config_dir / "runs",
        "healthy-run",
        updated_timestamp="2026-10-21T10:00:00Z",
    )
    monkeypatch.setattr(
        cli_module,
        "inspect_active_repository_locks",
        lambda: RepositoryLockInventory(
            active_locks=(),
            issues=(
                RepositoryLockInspectionIssue(
                    entry="locks",
                    explanation="simulated ownership probe failure",
                ),
            ),
        ),
    )

    exit_code = cli_module._handle_status(argparse.Namespace(config_dir=config_dir))
    output = capsys.readouterr().out

    assert exit_code == 1
    assert "healthy-run" in output
    assert "ownership is unknown or incomplete" in output
    assert "simulated ownership probe failure" in output


@pytest.mark.skipif(GIT is None, reason="git is required for the active-owner probe")
def test_active_owner_remains_visible_with_damaged_record_and_status_is_read_only(
    tmp_path: Path,
) -> None:
    config_dir = tmp_path / "config"
    run_dir = config_dir / "runs" / "active-damaged"
    run_dir.mkdir(parents=True)
    record_path = run_dir / "run.json"
    record_path.write_text("{ damaged", encoding="utf-8")
    repo = create_git_repo(tmp_path / "repo")
    holder = start_lock_holder(repo, run_id="active-damaged", state="IMPLEMENTING")
    lock = None
    lock_mtime_ns = None
    try:
        lock = active_repository_locks()[0]
        evidence_paths = (record_path, lock.metadata_file)
        before = {
            path: (path.read_bytes(), path.stat().st_mtime_ns)
            for path in evidence_paths
        }
        lock_mtime_ns = lock.lock_file.stat().st_mtime_ns

        first = run_cli("--config-dir", str(config_dir), "status", cwd=config_dir)
        second = run_cli("--config-dir", str(config_dir), "status", cwd=config_dir)

        assert first.returncode == 1
        assert second.returncode == 1
        assert "No valid run records could be inspected" in first.stdout
        assert "[invalid_record] active-damaged" in first.stdout
        assert "Active repository ownership (confirmed by OS lock)" in first.stdout
        assert "active-damaged: IMPLEMENTING owns" in first.stdout
        assert {
            path: (path.read_bytes(), path.stat().st_mtime_ns)
            for path in evidence_paths
        } == before
        assert lock.lock_file.stat().st_mtime_ns == lock_mtime_ns
    finally:
        stop_lock_holder(holder)
    assert lock is not None
    assert lock.lock_file.read_bytes() == b"\0"
    assert lock.lock_file.stat().st_mtime_ns == lock_mtime_ns


def test_disappearing_lock_is_not_recreated(tmp_path: Path) -> None:
    locks_dir = tmp_path / "locks"
    locks_dir.mkdir()
    metadata_file = locks_dir / "repository-stale.json"
    lock_file = metadata_file.with_suffix(".lock")
    metadata_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "format": "ticket_automation.repository_lock",
                "run_id": "stale-run",
                "target_repository_path": str(tmp_path / "repo"),
                "canonical_repository_identity": "stale-identity",
                "owner_pid": 1,
                "owner_hostname": "test-host",
                "acquired_timestamp": "2026-10-20T10:00:00Z",
                "updated_timestamp": "2026-10-20T10:00:00Z",
                "current_state": "IMPLEMENTING",
            }
        ),
        encoding="utf-8",
    )
    before = metadata_file.read_bytes()

    inventory = locking_module._inspect_active_repository_locks_local(locks_dir)

    assert inventory.complete
    assert inventory.active_locks == ()
    assert not lock_file.exists()
    assert metadata_file.read_bytes() == before


def test_lock_probe_failure_returns_partial_inventory_without_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    locks_dir = tmp_path / "locks"
    locks_dir.mkdir()
    metadata_file = locks_dir / "repository-test.json"
    lock_file = metadata_file.with_suffix(".lock")
    lock_file.write_bytes(b"\0")
    metadata_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "format": "ticket_automation.repository_lock",
                "run_id": "test-run",
                "target_repository_path": str(tmp_path / "repo"),
                "canonical_repository_identity": "test-identity",
                "owner_pid": 1,
                "owner_hostname": "test-host",
                "acquired_timestamp": "2026-10-20T10:00:00Z",
                "updated_timestamp": "2026-10-20T10:00:00Z",
                "current_state": "IMPLEMENTING",
            }
        ),
        encoding="utf-8",
    )
    before = {
        path: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in (lock_file, metadata_file)
    }

    def fail_probe(*_args, **_kwargs):
        raise PermissionError("simulated lock probe failure")

    monkeypatch.setattr(locking_module, "_lock_is_currently_held", fail_probe)

    inventory = locking_module._inspect_active_repository_locks_local(locks_dir)

    assert inventory.active_locks == ()
    assert not inventory.complete
    assert "simulated lock probe failure" in inventory.issues[0].explanation
    monkeypatch.setenv("_TICKET_AUTOMATION_LOCK_ROOT", str(locks_dir))
    with pytest.raises(RepositoryLockError, match="could not be tested safely"):
        active_repository_locks()
    assert {
        path: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in (lock_file, metadata_file)
    } == before


def test_unavailable_lock_entry_does_not_hide_confirmed_active_owner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    locks_dir = tmp_path / "locks"
    locks_dir.mkdir()
    active_metadata = locks_dir / "repository-active.json"
    unavailable_metadata = locks_dir / "repository-unavailable.json"
    active_lock = active_metadata.with_suffix(".lock")
    active_lock.write_bytes(b"\0")
    unavailable_metadata.write_text("unavailable", encoding="utf-8")
    active_metadata.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "format": "ticket_automation.repository_lock",
                "run_id": "active-run",
                "target_repository_path": str(tmp_path / "repo"),
                "canonical_repository_identity": "active-identity",
                "owner_pid": 1,
                "owner_hostname": "test-host",
                "acquired_timestamp": "2026-10-20T10:00:00Z",
                "updated_timestamp": "2026-10-20T10:00:00Z",
                "current_state": "IMPLEMENTING",
            }
        ),
        encoding="utf-8",
    )
    original_lstat = Path.lstat

    def selective_lstat(path: Path):
        if path == unavailable_metadata:
            raise PermissionError("simulated unavailable lock metadata")
        return original_lstat(path)

    monkeypatch.setattr(Path, "lstat", selective_lstat)
    monkeypatch.setattr(
        locking_module,
        "_lock_is_currently_held",
        lambda *_args, **_kwargs: True,
    )

    inventory = locking_module._inspect_active_repository_locks_local(locks_dir)

    assert [metadata.run_id for metadata in inventory.active_locks] == ["active-run"]
    assert len(inventory.issues) == 1
    assert inventory.issues[0].entry == unavailable_metadata.name
    assert "simulated unavailable lock metadata" in inventory.issues[0].explanation
