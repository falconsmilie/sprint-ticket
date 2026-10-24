from __future__ import annotations

import json
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

import ticket_automation.persistence as persistence_module
import ticket_automation.runs as runs_module
from tests.helpers import (
    GIT,
    create_directory_link,
    create_git_repo,
    create_test_run_snapshot,
    make_config,
    remove_directory_link,
    run_git,
)
from ticket_automation.config import (
    ConfigError,
    VerificationCommand,
    VerificationOutputSettings,
)
from ticket_automation.models import StopCategory, StopReason, WorkflowState
from ticket_automation.persistence import PersistenceError
from ticket_automation.resolved_config import RESOLVED_RUN_POLICY_SCHEMA_VERSION
from ticket_automation.runs import (
    BASELINE_RECORD_FORMAT,
    RUN_RECORD_FORMAT,
    RUN_SCHEMA_VERSION,
    RunError,
    RunInspectionCategory,
    RunPreflightError,
    RunRecord,
    TicketInputError,
    list_run_records,
    load_baseline_record,
    load_owned_run_record,
    load_run_record,
    resolve_run_directory,
    sanitize_ticket_id,
    save_run_record,
)
from ticket_automation.workflow import resume_ticket_lifecycle


def fixed_clock() -> datetime:
    return datetime(2026, 9, 11, 13, 5, 12, tzinfo=UTC)


@pytest.mark.parametrize("run_id", ["../external", "..\\external", "C:\\external"])
def test_run_directory_resolution_rejects_non_component_run_ids(
    tmp_path: Path,
    run_id: str,
) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()

    with pytest.raises(RunError, match="Run ID"):
        resolve_run_directory(runs_dir, run_id)


def test_run_directory_resolution_and_listing_reject_a_linked_run(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "runs"
    external = tmp_path / "external-run"
    runs_dir.mkdir()
    external.mkdir()
    external.joinpath("run.json").write_text("{}", encoding="utf-8")
    linked = runs_dir / "linked-run"
    link_kind = create_directory_link(linked, external)
    if link_kind is None:
        pytest.skip("directory links are unavailable on this platform")
    try:
        with pytest.raises(RunError, match="direct, non-linked child"):
            resolve_run_directory(runs_dir, linked.name)
        inventory = list_run_records(runs_dir)
        assert inventory.records == ()
        assert len(inventory.issues) == 1
        assert inventory.issues[0].entry == linked.name
        assert inventory.issues[0].category is RunInspectionCategory.UNSAFE_PATH
    finally:
        remove_directory_link(linked)


_ACTIVE_STATES = (
    WorkflowState.PREPARING,
    WorkflowState.PREPARED,
    WorkflowState.IMPLEMENTING,
    WorkflowState.VERIFYING,
    WorkflowState.REVIEWING,
    WorkflowState.CORRECTION_PENDING,
    WorkflowState.CORRECTING,
    WorkflowState.REPORTING,
)
_NORMAL_AND_CORRECTION_TRANSITIONS = (
    (WorkflowState.PREPARING, WorkflowState.PREPARED),
    (WorkflowState.PREPARED, WorkflowState.IMPLEMENTING),
    (WorkflowState.IMPLEMENTING, WorkflowState.VERIFYING),
    (WorkflowState.VERIFYING, WorkflowState.REVIEWING),
    (WorkflowState.VERIFYING, WorkflowState.CORRECTION_PENDING),
    (WorkflowState.REVIEWING, WorkflowState.REPORTING),
    (WorkflowState.REVIEWING, WorkflowState.CORRECTION_PENDING),
    (WorkflowState.CORRECTION_PENDING, WorkflowState.CORRECTING),
    (WorkflowState.CORRECTING, WorkflowState.VERIFYING),
    (WorkflowState.REPORTING, WorkflowState.READY_FOR_HUMAN),
)
_VALID_TRANSITIONS = (
    *_NORMAL_AND_CORRECTION_TRANSITIONS,
    *((state, WorkflowState.HUMAN_REQUIRED) for state in _ACTIVE_STATES),
    *((state, WorkflowState.FAILED) for state in _ACTIVE_STATES),
)


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
def test_valid_run_directory_creation(tmp_path):
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "QDEB-003.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")

    result = create_test_run_snapshot(
        make_config(repo),
        ticket,
        runs_dir=tmp_path / "runs",
        clock=fixed_clock,
    )

    assert result.run_dir.name == "20260911-130512_QDEB-003"
    assert result.run_dir.joinpath("run.json").is_file()
    assert result.run_dir.joinpath("ticket.md").is_file()
    assert result.run_dir.joinpath("baseline.json").is_file()
    assert result.run_record.state == WorkflowState.PREPARING
    assert "last_completed_state" not in json.loads(
        result.run_dir.joinpath("run.json").read_text(encoding="utf-8")
    )


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
def test_owned_run_loading_rejects_a_record_with_another_run_id(tmp_path: Path) -> None:
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "TA-REV-001.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")
    runs_dir = tmp_path / "runs"
    result = create_test_run_snapshot(
        make_config(repo),
        ticket,
        runs_dir=runs_dir,
        clock=fixed_clock,
    )
    save_run_record(
        replace(result.run_record, run_id="different-run"),
        result.run_dir / "run.json",
    )

    with pytest.raises(RunError, match="identity does not match"):
        load_owned_run_record(runs_dir, result.run_dir.name)


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
def test_owned_run_loading_accepts_the_canonical_ticket_copy(tmp_path: Path) -> None:
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "TA-REV-002.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")
    runs_dir = tmp_path / "runs"
    result = create_test_run_snapshot(
        make_config(repo),
        ticket,
        runs_dir=runs_dir,
        clock=fixed_clock,
    )

    run_dir, record = load_owned_run_record(runs_dir, result.run_dir.name)

    assert run_dir == result.run_dir
    assert record == result.run_record


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
@pytest.mark.parametrize("ticket_path_location", ["outside", "different-in-run"])
def test_resume_rejects_a_ticket_copy_outside_its_owned_location_without_mutation(
    tmp_path: Path,
    ticket_path_location: str,
) -> None:
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "TA-REV-002.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")
    runs_dir = tmp_path / "runs"
    result = create_test_run_snapshot(
        make_config(repo),
        ticket,
        runs_dir=runs_dir,
        clock=fixed_clock,
    )
    external_artifact = tmp_path / "external-artifact.txt"
    external_artifact.write_text("external evidence\n", encoding="utf-8")
    wrong_ticket = (
        external_artifact
        if ticket_path_location == "outside"
        else result.run_dir / "other-ticket.md"
    )
    if wrong_ticket != external_artifact:
        wrong_ticket.write_text("other ticket\n", encoding="utf-8")
    save_run_record(
        replace(
            result.run_record,
            run_ticket_copy_path=str(wrong_ticket.resolve()),
        ),
        result.run_dir / "run.json",
    )
    before_files = {
        path.relative_to(result.run_dir).as_posix(): path.read_bytes()
        for path in result.run_dir.rglob("*")
        if path.is_file()
    }

    with pytest.raises(RunError, match="ticket path does not match"):
        resume_ticket_lifecycle(
            result.run_record.run_id,
            runs_dir=runs_dir,
            agent_executor_factory=object(),
            final_patch_capture=object(),
            report_publisher=object(),
            clock=fixed_clock,
        )

    after_files = {
        path.relative_to(result.run_dir).as_posix(): path.read_bytes()
        for path in result.run_dir.rglob("*")
        if path.is_file()
    }
    assert after_files == before_files
    assert external_artifact.read_text(encoding="utf-8") == "external evidence\n"
    assert not (result.run_dir / "attempts").exists()
    assert load_run_record(result.run_dir / "run.json").state is (
        WorkflowState.PREPARING
    )


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
def test_ticket_is_copied_byte_for_byte(tmp_path):
    repo = create_git_repo(tmp_path / "repo")
    contents = b"# QDEB-003\r\n\r\nPreserve these bytes.  \r\n"
    ticket = tmp_path / "QDEB-003.md"
    ticket.write_bytes(contents)

    result = create_test_run_snapshot(
        make_config(repo),
        ticket,
        runs_dir=tmp_path / "runs",
        clock=fixed_clock,
    )

    assert result.run_dir.joinpath("ticket.md").read_bytes() == contents


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
def test_branch_and_sha_are_recorded(tmp_path):
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "QDEB-003.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")
    expected_branch = run_git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    expected_sha = run_git(repo, "rev-parse", "--verify", "HEAD")
    expected_status = run_git(repo, "status", "--short")

    result = create_test_run_snapshot(
        make_config(repo),
        ticket,
        runs_dir=tmp_path / "runs",
        clock=fixed_clock,
    )
    run_record = load_run_record(result.run_dir / "run.json")
    baseline_record = load_baseline_record(result.run_dir / "baseline.json")

    assert run_record.starting_branch == expected_branch
    assert run_record.baseline_sha == expected_sha
    assert baseline_record.branch == expected_branch
    assert baseline_record.head_sha == expected_sha
    assert baseline_record.clean_worktree is True
    assert baseline_record.has_staged_files is False
    assert baseline_record.staging_status == "clean"
    assert run_git(repo, "status", "--short") == expected_status


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
def test_run_json_survives_load_save_round_trip(tmp_path):
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "QDEB-003.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")
    result = create_test_run_snapshot(
        make_config(repo),
        ticket,
        runs_dir=tmp_path / "runs",
        clock=fixed_clock,
    )
    round_trip_path = tmp_path / "round-trip.json"

    save_run_record(result.run_record, round_trip_path)

    assert load_run_record(round_trip_path) == result.run_record


@pytest.mark.parametrize(("source", "target"), _VALID_TRANSITIONS)
def test_run_record_accepts_every_legal_transition(source, target, tmp_path):
    run_record = trusted_run_record(source, tmp_path / "trusted-repository")
    stop_reason = terminal_stop_reason(target)

    transitioned = run_record.transition_to(
        target,
        updated_timestamp="2026-09-11T13:05:13Z",
        terminal_reason=None if stop_reason is None else stop_reason.message,
        stop_reason=stop_reason,
    )

    assert transitioned.state == target
    assert run_record.state == source


@pytest.mark.parametrize(
    ("source", "target"),
    [
        (WorkflowState.PREPARING, WorkflowState.IMPLEMENTING),
        (WorkflowState.PREPARED, WorkflowState.VERIFYING),
        (WorkflowState.VERIFYING, WorkflowState.REPORTING),
        (WorkflowState.CORRECTION_PENDING, WorkflowState.VERIFYING),
        (WorkflowState.READY_FOR_HUMAN, WorkflowState.PREPARING),
        (WorkflowState.HUMAN_REQUIRED, WorkflowState.FAILED),
        (WorkflowState.FAILED, WorkflowState.HUMAN_REQUIRED),
    ],
)
def test_run_record_rejects_representative_invalid_transitions(
    source, target, tmp_path
):
    with pytest.raises(ValueError, match=rf"{source.value} -> {target.value}"):
        trusted_run_record(source, tmp_path / "trusted-repository").transition_to(
            target,
            updated_timestamp="2026-09-11T13:05:13Z",
        )


@pytest.mark.parametrize("state", list(WorkflowState))
def test_run_record_accepts_each_state_at_trusted_deserialization_boundary(
    state, tmp_path
):
    assert trusted_run_record(state, tmp_path / "trusted-repository").state == state


@pytest.mark.parametrize(
    "schema_version",
    [RUN_SCHEMA_VERSION - 1, float(RUN_SCHEMA_VERSION), True],
)
def test_trusted_run_record_construction_rejects_invalid_schema_version(
    schema_version,
    tmp_path,
):
    with pytest.raises(ValueError, match="Unsupported run record schema version"):
        replace(
            trusted_run_record(
                WorkflowState.PREPARING, tmp_path / "trusted-repository"
            ),
            schema_version=schema_version,
        )


@pytest.mark.parametrize(
    "state",
    (WorkflowState.HUMAN_REQUIRED, WorkflowState.FAILED),
)
def test_terminal_stop_requires_typed_reason(state, tmp_path):
    with pytest.raises(ValueError, match="require stop_reason"):
        trusted_run_record(
            WorkflowState.PREPARING, tmp_path / "trusted-repository"
        ).transition_to(
            state,
            updated_timestamp="2026-09-11T13:05:13Z",
        )


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"stop_reason": None}, "require stop_reason"),
        (
            {
                "stop_reason": {
                    "category": "UNSUPPORTED",
                    "message": "stop",
                    "retryable": False,
                }
            },
            "unsupported stop category",
        ),
        (
            {
                "stop_reason": {
                    "category": "CONTROLLER_FAILURE",
                    "message": "stop",
                    "retryable": "no",
                }
            },
            "boolean: stop_reason.retryable",
        ),
        (
            {
                "terminal_reason": "different message",
            },
            "must exactly match",
        ),
    ],
)
def test_terminal_stop_record_rejects_missing_or_inconsistent_evidence(
    patch, message, tmp_path
):
    data = trusted_run_record(
        WorkflowState.FAILED, tmp_path / "trusted-repository"
    ).to_dict()
    data.update(patch)

    with pytest.raises(RunError, match=message):
        RunRecord.from_dict(data)


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
@pytest.mark.parametrize("old_version", [1, 2, 3, 4])
def test_old_run_schemas_instruct_operator_to_start_a_new_run(tmp_path, old_version):
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "QDEB-003.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")
    result = create_test_run_snapshot(
        make_config(repo),
        ticket,
        runs_dir=tmp_path / "runs",
        clock=fixed_clock,
    )
    record_path = result.run_dir / "run.json"
    data = json.loads(record_path.read_text(encoding="utf-8"))
    data["schema_version"] = old_version
    data["resolved_config"] = representative_old_resolved_config()
    data.pop("resolved_policy")
    data["state"] = "SNAPSHOT"
    data["last_completed_state"] = "SNAPSHOT"
    record_path.write_text(json.dumps(data), encoding="utf-8")
    old_contents = record_path.read_bytes()

    with pytest.raises(RunError, match="Start a new run"):
        load_run_record(record_path)
    assert record_path.read_bytes() == old_contents
    assert result.run_dir.is_dir()


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("schema_version", 999, "Unsupported run record schema version"),
        ("format", "ticket_automation.future_run", "Unsupported format"),
    ],
)
def test_run_record_rejects_unsupported_schema_metadata(
    tmp_path,
    field,
    value,
    message,
):
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "QDEB-003.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")
    result = create_test_run_snapshot(
        make_config(repo),
        ticket,
        runs_dir=tmp_path / "runs",
        clock=fixed_clock,
    )
    record_path = result.run_dir / "run.json"
    data = json.loads(record_path.read_text(encoding="utf-8"))
    data[field] = value
    record_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(RunError, match=message):
        load_run_record(record_path)


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("schema_version", 999, "Unsupported schema_version"),
        ("format", "ticket_automation.future_baseline", "Unsupported format"),
    ],
)
def test_baseline_record_rejects_unsupported_schema_metadata(
    tmp_path,
    field,
    value,
    message,
):
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "QDEB-003.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")
    result = create_test_run_snapshot(
        make_config(repo),
        ticket,
        runs_dir=tmp_path / "runs",
        clock=fixed_clock,
    )
    record_path = result.run_dir / "baseline.json"
    data = json.loads(record_path.read_text(encoding="utf-8"))
    data[field] = value
    record_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(RunError, match=message):
        load_baseline_record(record_path)


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda data: data.pop("workspace_fingerprint"),
            "missing workspace_fingerprint",
        ),
        (
            lambda data: data.update({"legacy_repository": "repository"}),
            "unexpected legacy_repository",
        ),
    ],
    ids=["missing-field", "unknown-legacy-field"],
)
def test_baseline_record_requires_exact_fields_without_rewriting(
    tmp_path,
    mutate,
    message,
):
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "QDEB-003.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")
    result = create_test_run_snapshot(
        make_config(repo),
        ticket,
        runs_dir=tmp_path / "runs",
        clock=fixed_clock,
    )
    record_path = result.run_dir / "baseline.json"
    data = json.loads(record_path.read_text(encoding="utf-8"))
    mutate(data)
    record_path.write_text(json.dumps(data), encoding="utf-8")
    rejected_contents = record_path.read_bytes()

    with pytest.raises(RunError, match=message):
        load_baseline_record(record_path)

    assert record_path.read_bytes() == rejected_contents


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
@pytest.mark.parametrize(
    "field",
    [
        "ticket_sha256",
        "verification_commands_fingerprint",
        "workspace_fingerprint",
    ],
)
@pytest.mark.parametrize("value", ["too-short", "A" * 64, "g" * 64])
def test_baseline_record_rejects_invalid_sha256_evidence(tmp_path, field, value):
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "QDEB-003.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")
    result = create_test_run_snapshot(
        make_config(repo),
        ticket,
        runs_dir=tmp_path / "runs",
        clock=fixed_clock,
    )
    record_path = result.run_dir / "baseline.json"
    data = json.loads(record_path.read_text(encoding="utf-8"))
    data[field] = value
    record_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(RunError, match="lowercase SHA-256 digest"):
        load_baseline_record(record_path)


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
def test_record_schema_metadata_uses_current_supported_formats(tmp_path):
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "QDEB-003.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")

    result = create_test_run_snapshot(
        make_config(repo),
        ticket,
        runs_dir=tmp_path / "runs",
        clock=fixed_clock,
    )
    run_data = json.loads(
        result.run_dir.joinpath("run.json").read_text(encoding="utf-8")
    )
    baseline_data = json.loads(
        result.run_dir.joinpath("baseline.json").read_text(encoding="utf-8")
    )

    assert run_data["schema_version"] == 5
    assert run_data["format"] == RUN_RECORD_FORMAT
    assert baseline_data["schema_version"] == 2
    assert baseline_data["format"] == BASELINE_RECORD_FORMAT


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
def test_correction_round_and_maximum_are_persisted(tmp_path):
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "QDEB-003.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")

    result = create_test_run_snapshot(
        make_config(repo, max_correction_rounds=7),
        ticket,
        runs_dir=tmp_path / "runs",
        clock=fixed_clock,
    )
    data = json.loads(result.run_dir.joinpath("run.json").read_text(encoding="utf-8"))

    assert data["current_correction_round"] == 0
    assert data["resolved_policy"]["verification"]["max_correction_rounds"] == 7
    assert data["current_review_round"] == 0
    assert "last_completed_state" not in data
    assert data["terminal_reason"] is None
    assert data["stop_reason"] is None


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
def test_codex_execution_config_is_persisted_in_run_record(tmp_path):
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "QDEB-003.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")

    result = create_test_run_snapshot(
        make_config(
            repo,
            codex_model="configured-model",
            codex_reasoning_effort="high",
        ),
        ticket,
        runs_dir=tmp_path / "runs",
        clock=fixed_clock,
    )
    data = json.loads(result.run_dir.joinpath("run.json").read_text(encoding="utf-8"))

    payload = data["resolved_policy"]["providers"]["codex-cli"]["payload"]
    assert payload["model"] == "configured-model"
    assert payload["reasoning_effort"] == "high"
    loaded_payload = (
        load_run_record(result.run_dir / "run.json")
        .resolved_policy.provider_policies[0]
        .payload()
    )
    assert isinstance(loaded_payload, dict)
    assert loaded_payload["model"] == "configured-model"
    assert loaded_payload["reasoning_effort"] == "high"


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
def test_run_record_persists_one_complete_resolved_execution_snapshot(tmp_path):
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "TA-ARCH-007.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")
    command = VerificationCommand(
        name="targeted tests",
        argv=("python", "-m", "pytest", "tests/test_config.py"),
        timeout_seconds=91,
    )

    result = create_test_run_snapshot(
        make_config(
            repo,
            protected_branches=("main", "release"),
            codex_model="resolved-model",
            codex_reasoning_effort="high",
            max_correction_rounds=2,
            verification_commands=(command,),
        ),
        ticket,
        runs_dir=tmp_path / "runs",
        clock=fixed_clock,
    )
    data = json.loads(result.run_dir.joinpath("run.json").read_text(encoding="utf-8"))
    resolved = data["resolved_policy"]

    assert set(data) >= {"resolved_policy", "run_id", "state"}
    assert "codex" not in data
    assert "max_correction_rounds" not in data
    assert resolved["target_repository"]["path"] == str(repo.resolve())
    assert resolved["target_repository"]["protected_branches"] == ["main", "release"]
    assert set(resolved["tasks"]) == {"implementation", "review", "correction"}
    assert {task["provider_id"] for task in resolved["tasks"].values()} == {"codex-cli"}
    assert resolved["tasks"]["implementation"]["execution_policy"] == {
        "timeout_seconds": 3600.0,
        "network_access": "allowed",
    }
    assert resolved["tasks"]["review"]["execution_policy"] == {
        "timeout_seconds": 3600.0,
        "network_access": "denied",
    }
    provider = resolved["providers"]["codex-cli"]
    assert provider["provider_id"] == "codex-cli"
    assert provider["adapter_policy_version"] == "1"
    assert provider["declared_capabilities"]
    assert provider["payload"]["model"] == "resolved-model"
    assert provider["payload"]["reasoning_effort"] == "high"
    assert Path(provider["payload"]["executable"]).is_absolute()
    assert provider["payload"]["cli_version"]
    assert provider["payload"]["ephemeral"] is True
    assert resolved["verification"]["commands"] == [
        {
            "name": "targeted tests",
            "argv": ["python", "-m", "pytest", "tests/test_config.py"],
            "timeout_seconds": 91,
        }
    ]
    assert resolved["verification"]["max_correction_rounds"] == 2
    assert resolved["ticket_automation"]["version"]
    assert resolved["ticket_automation"]["source"]
    assert resolved["policy_assets"]
    assert all(
        isinstance(identifier, str) and isinstance(digest, str) and len(digest) == 64
        for identifier, digest in resolved["policy_assets"].items()
    )


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
def test_composition_rejects_executable_without_ephemeral_support(tmp_path):
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "TA-ARCH-007.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="does not support required --ephemeral"):
        create_test_run_snapshot(
            make_config(repo, codex_executable=sys.executable),
            ticket,
            runs_dir=tmp_path / "runs",
            clock=fixed_clock,
        )


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda data: data.pop("resolved_policy"), "missing resolved_policy"),
        (
            lambda data: data["resolved_policy"]["tasks"]["review"].update(
                {"repository_access": "workspace-write"}
            ),
            "task requirements are incompatible: review",
        ),
        (
            lambda data: data["resolved_policy"]["providers"].pop("codex-cli"),
            "providers must contain at least one provider",
        ),
        (
            lambda data: data["resolved_policy"]["tasks"]["implementation"].update(
                {"provider_id": "unknown"}
            ),
            "providers must exactly match task assignments",
        ),
        (
            lambda data: data["resolved_policy"]["target_repository"].update(
                {"path": "target/repository"}
            ),
            "target_repository.path must be absolute",
        ),
    ],
)
def test_run_record_rejects_missing_or_incompatible_resolved_policy(
    tmp_path,
    mutate,
    message,
):
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "TA-ARCH-007.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")
    result = create_test_run_snapshot(
        make_config(repo),
        ticket,
        runs_dir=tmp_path / "runs",
        clock=fixed_clock,
    )
    record_path = result.run_dir / "run.json"
    data = json.loads(record_path.read_text(encoding="utf-8"))
    mutate(data)
    record_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(RunError, match=message):
        load_run_record(record_path)


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
@pytest.mark.parametrize(
    "field",
    ["current_review_round", "terminal_reason", "stop_reason"],
)
def test_run_record_rejects_missing_lifecycle_fields(tmp_path, field):
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "QDEB-003.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")
    result = create_test_run_snapshot(
        make_config(repo),
        ticket,
        runs_dir=tmp_path / "runs",
        clock=fixed_clock,
    )
    record_path = result.run_dir / "run.json"
    data = json.loads(record_path.read_text(encoding="utf-8"))
    del data[field]
    record_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(RunError, match=f"missing {field}"):
        load_run_record(record_path)


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
def test_run_record_rejects_unknown_fields(tmp_path):
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "QDEB-003.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")
    result = create_test_run_snapshot(
        make_config(repo),
        ticket,
        runs_dir=tmp_path / "runs",
        clock=fixed_clock,
    )
    record_path = result.run_dir / "run.json"
    data = json.loads(record_path.read_text(encoding="utf-8"))
    data["legacy_state"] = "PREPARED"
    record_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(RunError, match="unexpected legacy_state"):
        load_run_record(record_path)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda reason: reason.pop("retryable"),
            "missing retryable",
        ),
        (
            lambda reason: reason.update({"legacy_code": "STOP"}),
            "unexpected legacy_code",
        ),
    ],
    ids=["missing-field", "unknown-field"],
)
def test_run_record_stop_reason_requires_exact_fields_without_rewriting(
    tmp_path,
    mutate,
    message,
):
    record_path = tmp_path / "run.json"
    data = trusted_run_record(
        WorkflowState.FAILED, tmp_path / "trusted-repository"
    ).to_dict()
    stop_reason = data["stop_reason"]
    assert isinstance(stop_reason, dict)
    mutate(stop_reason)
    record_path.write_text(json.dumps(data), encoding="utf-8")
    rejected_contents = record_path.read_bytes()

    with pytest.raises(RunError, match=message):
        load_run_record(record_path)

    assert record_path.read_bytes() == rejected_contents


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        (
            "state",
            "UNSUPPORTED",
            "unsupported workflow state: state",
        ),
        (
            "current_correction_round",
            -1,
            "non-negative integer: current_correction_round",
        ),
        (
            "current_review_round",
            -1,
            "non-negative integer: current_review_round",
        ),
    ],
)
def test_run_record_rejects_malformed_or_negative_lifecycle_fields(
    tmp_path,
    field,
    value,
    message,
):
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "QDEB-003.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")
    result = create_test_run_snapshot(
        make_config(repo),
        ticket,
        runs_dir=tmp_path / "runs",
        clock=fixed_clock,
    )
    record_path = result.run_dir / "run.json"
    data = json.loads(record_path.read_text(encoding="utf-8"))
    data[field] = value
    record_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(RunError, match=message):
        load_run_record(record_path)


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
def test_invalid_ticket_input_fails_before_creating_misleading_run(tmp_path):
    repo = create_git_repo(tmp_path / "repo")
    runs_dir = tmp_path / "runs"

    with pytest.raises(TicketInputError):
        create_test_run_snapshot(
            make_config(repo),
            tmp_path / "missing.md",
            runs_dir=runs_dir,
            clock=fixed_clock,
        )

    assert not runs_dir.exists()


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
def test_empty_ticket_input_fails_before_creating_misleading_run(tmp_path):
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "empty.md"
    ticket.write_bytes(b"")
    runs_dir = tmp_path / "runs"

    with pytest.raises(TicketInputError):
        create_test_run_snapshot(
            make_config(repo),
            ticket,
            runs_dir=runs_dir,
            clock=fixed_clock,
        )

    assert not runs_dir.exists()


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
def test_dirty_repository_fails_during_preflight_without_run_directory(tmp_path):
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "QDEB-003.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")
    repo.joinpath("file.txt").write_text("dirty\n", encoding="utf-8")
    runs_dir = tmp_path / "runs"

    with pytest.raises(RunPreflightError):
        create_test_run_snapshot(
            make_config(repo),
            ticket,
            runs_dir=runs_dir,
            clock=fixed_clock,
        )

    assert not runs_dir.exists()


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
def test_snapshot_persistence_failure_does_not_leave_listed_partial_run(
    tmp_path,
    monkeypatch,
):
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "QDEB-003.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")
    runs_dir = tmp_path / "runs"

    def fail_save_baseline(*args, **kwargs) -> None:
        raise OSError("cannot persist baseline")

    monkeypatch.setattr(runs_module, "save_baseline_record", fail_save_baseline)

    with pytest.raises(OSError, match="cannot persist baseline"):
        create_test_run_snapshot(
            make_config(repo),
            ticket,
            runs_dir=runs_dir,
            clock=fixed_clock,
        )

    assert runs_dir.is_dir()
    assert not any(runs_dir.iterdir())
    inventory = list_run_records(runs_dir)
    assert inventory.records == ()
    assert inventory.complete


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
def test_existing_run_directories_are_not_silently_clobbered(tmp_path):
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "QDEB-003.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")
    runs_dir = tmp_path / "runs"
    existing = runs_dir / "20260911-130512_QDEB-003"
    existing.mkdir(parents=True)
    existing.joinpath("run.json").write_text('{"sentinel": true}\n', encoding="utf-8")

    result = create_test_run_snapshot(
        make_config(repo),
        ticket,
        runs_dir=runs_dir,
        clock=fixed_clock,
    )

    assert result.run_dir.name == "20260911-130512_QDEB-003_2"
    assert json.loads(existing.joinpath("run.json").read_text(encoding="utf-8")) == {
        "sentinel": True
    }


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
def test_atomic_run_persistence_keeps_previous_record_when_replace_fails(
    tmp_path,
    monkeypatch,
):
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "QDEB-003.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")
    result = create_test_run_snapshot(
        make_config(repo),
        ticket,
        runs_dir=tmp_path / "runs",
        clock=fixed_clock,
    )
    record_path = result.run_dir / "run.json"
    original_record = result.run_record
    changed_record = original_record.transition_to(
        WorkflowState.PREPARED,
        updated_timestamp="2026-09-11T13:05:13Z",
    )

    def fail_replace(source: Path | str, destination: Path | str) -> None:
        raise OSError(f"cannot replace {source} -> {destination}")

    monkeypatch.setattr(persistence_module.os, "replace", fail_replace)

    with pytest.raises(PersistenceError):
        save_run_record(changed_record, record_path)

    assert load_run_record(record_path) == original_record
    assert not tuple(result.run_dir.glob("*.tmp"))


@pytest.mark.skipif(GIT is None, reason="git executable is required for run tests")
def test_status_can_read_multiple_run_records(tmp_path):
    repo = create_git_repo(tmp_path / "repo")
    first_ticket = tmp_path / "QDEB-003.md"
    second_ticket = tmp_path / "QDEB-004.md"
    first_ticket.write_text("# First\n", encoding="utf-8")
    second_ticket.write_text("# Second\n", encoding="utf-8")
    runs_dir = tmp_path / "runs"

    create_test_run_snapshot(
        make_config(repo), first_ticket, runs_dir=runs_dir, clock=fixed_clock
    )
    create_test_run_snapshot(
        make_config(repo), second_ticket, runs_dir=runs_dir, clock=fixed_clock
    )

    inventory = list_run_records(runs_dir)

    assert inventory.complete
    assert {record.ticket_id for record in inventory.records} == {
        "QDEB-003",
        "QDEB-004",
    }
    assert {record.state for record in inventory.records} == {WorkflowState.PREPARING}


def test_ticket_id_is_sanitized_for_paths():
    assert sanitize_ticket_id(" QDEB 003: first pass ") == "QDEB-003-first-pass"
    assert sanitize_ticket_id("...") == "ticket"


def trusted_run_record(state: WorkflowState, repository_path: Path) -> RunRecord:
    stop_reason = terminal_stop_reason(state)
    return RunRecord.from_dict(
        {
            "schema_version": RUN_SCHEMA_VERSION,
            "format": RUN_RECORD_FORMAT,
            "run_id": "trusted-run",
            "ticket_id": "TA-ARCH-001",
            "original_ticket_path": "ticket.md",
            "run_ticket_copy_path": "runs/trusted-run/ticket.md",
            "state": state.value,
            "starting_branch": "feature/state-machine",
            "baseline_sha": "abc123",
            "current_correction_round": 0,
            "current_review_round": 0,
            "resolved_policy": trusted_resolved_policy(repository_path),
            "terminal_reason": None if stop_reason is None else stop_reason.message,
            "stop_reason": (
                None
                if stop_reason is None
                else {
                    "category": stop_reason.category.value,
                    "message": stop_reason.message,
                    "retryable": stop_reason.retryable,
                }
            ),
            "created_timestamp": "2026-09-11T13:05:12Z",
            "updated_timestamp": "2026-09-11T13:05:12Z",
        }
    )


def trusted_resolved_policy(repository_path: Path) -> dict[str, object]:
    digest = "0" * 64
    output = VerificationOutputSettings()
    declared = [
        "diagnostic-artifact-capture",
        "isolated-invocation",
        "network-policy-control",
        "read-only-execution",
        "structured-result",
        "workspace-write-execution",
    ]
    shared = [
        "diagnostic-artifact-capture",
        "isolated-invocation",
        "network-policy-control",
        "structured-result",
    ]
    return {
        "schema_version": RESOLVED_RUN_POLICY_SCHEMA_VERSION,
        "target_repository": {
            "path": str(repository_path.resolve()),
            "protected_branches": ["main"],
        },
        "inspection": {
            "timeout_seconds": 120,
            "command_timeout_seconds": 30,
        },
        "tasks": {
            "implementation": {
                "provider_id": "codex-cli",
                "repository_access": "workspace-write",
                "required_capabilities": sorted([*shared, "workspace-write-execution"]),
                "execution_policy": {
                    "timeout_seconds": 3600.0,
                    "network_access": "allowed",
                },
            },
            "review": {
                "provider_id": "codex-cli",
                "repository_access": "read-only",
                "required_capabilities": sorted([*shared, "read-only-execution"]),
                "execution_policy": {
                    "timeout_seconds": 3600.0,
                    "network_access": "denied",
                },
            },
            "correction": {
                "provider_id": "codex-cli",
                "repository_access": "workspace-write",
                "required_capabilities": sorted([*shared, "workspace-write-execution"]),
                "execution_policy": {
                    "timeout_seconds": 3600.0,
                    "network_access": "allowed",
                },
            },
        },
        "providers": {
            "codex-cli": {
                "provider_id": "codex-cli",
                "adapter_policy_version": "1",
                "declared_capabilities": declared,
                "payload": {
                    "model": "test-model",
                    "reasoning_effort": "high",
                    "executable": str(repository_path.resolve() / "codex"),
                    "cli_version": "test-codex 1.0",
                    "ephemeral": True,
                },
            }
        },
        "verification": {
            "commands": [
                {
                    "name": "tests",
                    "argv": ["python", "-m", "pytest"],
                    "timeout_seconds": 1800,
                }
            ],
            "max_correction_rounds": 3,
            "output": {
                "max_bytes_per_command": output.max_bytes_per_command,
                "max_bytes_per_round": output.max_bytes_per_round,
                "excerpt_bytes_per_stream": output.excerpt_bytes_per_stream,
                "review_summary_max_bytes": output.review_summary_max_bytes,
            },
        },
        "ticket_automation": {
            "package": "ticket-automation",
            "version": "0.1.0",
            "source": {"kind": "installed-package", "revision": None},
        },
        "policy_assets": {
            "prompt.implementation": digest,
            "prompt.correction": digest,
            "prompt.review": digest,
            "result-contract.implementation": digest,
            "result-contract.review": digest,
        },
    }


def representative_old_resolved_config() -> dict[str, object]:
    digest = "0" * 64
    return {
        "schema_version": 1,
        "target_repository_path": "C:/old/repository",
        "protected_branches": ["main"],
        "codex": {
            "model": "old-model",
            "reasoning_effort": "high",
            "executable": "C:/old/codex.exe",
            "cli_version": "old-codex 1.0",
            "ephemeral": True,
        },
        "sandbox_policy": {
            "implementation": "workspace-write",
            "review": "read-only",
        },
        "verification": {
            "commands": [
                {
                    "name": "tests",
                    "argv": ["python", "-m", "pytest"],
                    "timeout_seconds": 1800,
                }
            ]
        },
        "max_correction_rounds": 1,
        "ticket_automation": {
            "package": "ticket-automation",
            "version": "0.1.0",
            "git_sha": "0" * 40,
        },
        "prompt_schema_versions": {
            "implementation_prompt": digest,
            "correction_prompt": digest,
            "review_prompt": digest,
            "implementation_result_schema": digest,
            "review_result_schema": digest,
        },
    }


def terminal_stop_reason(state: WorkflowState) -> StopReason | None:
    if state not in {WorkflowState.HUMAN_REQUIRED, WorkflowState.FAILED}:
        return None
    return StopReason(
        category=StopCategory.CONTROLLER_FAILURE,
        message=f"Trusted terminal stop: {state.value}.",
        retryable=False,
    )
