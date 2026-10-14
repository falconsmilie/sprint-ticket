from __future__ import annotations

import json
import sys

import pytest

from tests.helpers import (
    GIT,
    create_git_repo,
    create_test_run_snapshot,
    make_config,
    run_cli,
    run_git,
    write_fake_codex_executable,
    write_preflight_config,
)
from ticket_automation.cli import main
from ticket_automation.config import VerificationCommand
from ticket_automation.providers.codex_cli import (
    DEFAULT_CODEX_MODEL,
    DEFAULT_CODEX_REASONING_EFFORT,
)
from ticket_automation.providers.codex_cli.composition import (
    CodexCliProviderRegistration,
)


def test_cli_help_succeeds(tmp_path):
    result = run_cli("--help", cwd=tmp_path)

    assert result.returncode == 0
    assert "config" in result.stdout
    assert "preflight" in result.stdout
    assert "run" in result.stdout
    assert "bounded correction" in result.stdout
    assert "status" in result.stdout


def test_cli_config_output(tmp_path):
    configured_repo = (tmp_path / "configured-project").resolve()
    tmp_path.joinpath("config.local.toml").write_text(
        f"""
[project]
name = "Configured project"
repo = {json.dumps(str(configured_repo))}
protected_branches = ["main"]

[agents.assignments]
implementation = "codex-cli"
review = "codex-cli"
correction = "codex-cli"

[agents.providers.codex-cli]
executable = "codex"

[[verification.commands]]
name = "tests"
argv = ["python", "-m", "pytest"]
timeout_seconds = 1800
""".strip(),
        encoding="utf-8",
    )

    result = run_cli("config", cwd=tmp_path)

    assert result.returncode == 0
    assert "TicketAutomation configuration" in result.stdout
    assert "Configured project" in result.stdout
    assert str(configured_repo) in result.stdout
    assert f"model: {DEFAULT_CODEX_MODEL}" in result.stdout
    assert f"reasoning_effort: {DEFAULT_CODEX_REASONING_EFFORT}" in result.stdout
    assert "tests (1800s): python -m pytest" in result.stdout


def test_cli_config_reports_unknown_assigned_provider(tmp_path):
    configured_repo = (tmp_path / "configured-project").resolve()
    tmp_path.joinpath("config.local.toml").write_text(
        f"""
[project]
name = "Configured project"
repo = {json.dumps(str(configured_repo))}
protected_branches = ["main"]

[agents.assignments]
implementation = "stub"
review = "stub"
correction = "stub"

[agents.providers.stub]

[[verification.commands]]
name = "tests"
argv = ["python", "-m", "pytest"]
timeout_seconds = 1800
""".strip(),
        encoding="utf-8",
    )

    result = run_cli("config", cwd=tmp_path)

    assert result.returncode == 2
    assert "stub is not registered" in result.stderr
    assert "Codex CLI overrides" not in result.stderr


@pytest.mark.skipif(
    GIT is None, reason="git executable is required for preflight CLI tests"
)
def test_cli_preflight_output_and_exit_code(tmp_path):
    config_dir = tmp_path / "config"
    repo = create_git_repo(tmp_path / "repo")
    config_dir.mkdir()
    write_preflight_config(config_dir, repo)

    result = run_cli("--config-dir", str(config_dir), "preflight", cwd=config_dir)

    assert result.returncode == 0
    assert "Repository" in result.stdout
    assert "Branch" in result.stdout
    assert "feature/example" in result.stdout
    assert "PREFLIGHT PASSED" in result.stdout


@pytest.mark.skipif(
    GIT is None, reason="git executable is required for preflight CLI tests"
)
def test_cli_preflight_failure_returns_nonzero(tmp_path):
    config_dir = tmp_path / "config"
    repo = create_git_repo(tmp_path / "repo")
    config_dir.mkdir()
    write_preflight_config(config_dir, repo, codex="ticket-automation-missing-codex")

    result = run_cli("--config-dir", str(config_dir), "preflight", cwd=config_dir)

    assert result.returncode == 1
    assert "Provider codex-cli" in result.stdout
    assert "ticket-automation-missing-codex" in result.stdout
    assert "PREFLIGHT FAILED" in result.stdout


@pytest.mark.skipif(GIT is None, reason="git executable is required for run CLI tests")
def test_cli_provider_composition_failure_does_not_create_a_run(
    tmp_path, monkeypatch, capsys
):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "QDEB-COMPOSE.md"
    ticket.write_text("# Ticket\n", encoding="utf-8")
    fake_codex = write_fake_codex_executable(tmp_path / "fake-bin")
    write_preflight_config(
        config_dir,
        repo,
        codex=str(fake_codex),
        model="cli-model",
        reasoning_effort="high",
    )

    def fail_executor_creation(self, policy):
        del self, policy
        raise RuntimeError("executor construction failed")

    monkeypatch.setattr(
        CodexCliProviderRegistration,
        "create_executor",
        fail_executor_creation,
    )

    with pytest.raises(SystemExit) as raised:
        main(
            [
                "--config-dir",
                str(config_dir),
                "run",
                str(ticket),
            ]
        )

    assert raised.value.code == 2
    assert "executor construction failed" in capsys.readouterr().err
    assert not config_dir.joinpath("runs").exists()


@pytest.mark.skipif(GIT is None, reason="git executable is required for run CLI tests")
def test_cli_run_invokes_fake_codex_and_runs_verification(tmp_path, monkeypatch):
    config_dir = tmp_path / "config"
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "QDEB-003.md"
    ticket.write_text("# Ticket\n\nDo the thing.\n", encoding="utf-8")
    fake_codex = write_fake_codex_executable(tmp_path / "fake-bin")
    record_path = tmp_path / "fake-codex-record.json"
    config_dir.mkdir()
    write_preflight_config(
        config_dir,
        repo,
        codex=str(fake_codex),
        model="cli-model",
        reasoning_effort="high",
    )
    monkeypatch.setenv("TA_FAKE_CODEX_ACTION", "modify")
    monkeypatch.setenv("TA_FAKE_CODEX_RECORD", str(record_path))

    result = run_cli(
        "--config-dir",
        str(config_dir),
        "run",
        str(ticket),
        cwd=config_dir,
    )

    assert result.returncode == 0
    assert "QDEB-003 - READY FOR HUMAN REVIEW" in result.stdout
    assert "Verification:" in result.stdout
    assert "  PASS" in result.stdout
    assert "Review:" in result.stdout
    assert "No files have been staged or committed." in result.stdout
    assert run_git(repo, "diff", "--name-only") == "file.txt"
    fake_record = json.loads(record_path.read_text(encoding="utf-8"))
    assert [sandbox_value(tuple(call["argv"])) for call in fake_record["calls"]] == [
        "workspace-write",
        "read-only",
    ]
    assert [
        option_value(tuple(call["argv"]), "--model") for call in fake_record["calls"]
    ] == ["cli-model", "cli-model"]
    assert [
        option_values(tuple(call["argv"]), "-c") for call in fake_record["calls"]
    ] == [
        (
            'model_reasoning_effort="high"',
            "sandbox_workspace_write.network_access=true",
        ),
        ('model_reasoning_effort="high"',),
    ]
    run_record_path = next(config_dir.joinpath("runs").glob("*/run.json"))
    run_record = json.loads(run_record_path.read_text(encoding="utf-8"))
    payload = run_record["resolved_policy"]["providers"]["codex-cli"]["payload"]
    assert payload["model"] == "cli-model"
    assert payload["reasoning_effort"] == "high"


@pytest.mark.skipif(GIT is None, reason="git executable is required for run CLI tests")
def test_cli_resume_uses_only_persisted_policy_after_local_config_changes(
    tmp_path, monkeypatch
):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "QDEB-RESUME.md"
    ticket.write_text("# Ticket\n\nResume from stored policy.\n", encoding="utf-8")
    fake_codex = write_fake_codex_executable(tmp_path / "fake-bin")
    snapshot = create_test_run_snapshot(
        make_config(
            repo,
            codex_executable=str(fake_codex),
            codex_model="persisted-model",
            codex_reasoning_effort="high",
        ),
        ticket,
        runs_dir=config_dir / "runs",
    )
    config_dir.joinpath("config.local.toml").write_text(
        "this is no longer valid TOML = [",
        encoding="utf-8",
    )
    record_path = tmp_path / "resume-codex-record.json"
    monkeypatch.setenv("TA_FAKE_CODEX_ACTION", "modify")
    monkeypatch.setenv("TA_FAKE_CODEX_RECORD", str(record_path))

    result = run_cli(
        "--config-dir",
        str(config_dir),
        "resume",
        snapshot.run_record.run_id,
        cwd=config_dir,
    )

    assert result.returncode == 0
    calls = json.loads(record_path.read_text(encoding="utf-8"))["calls"]
    assert [option_value(tuple(call["argv"]), "--model") for call in calls] == [
        "persisted-model",
        "persisted-model",
    ]


@pytest.mark.skipif(GIT is None, reason="git executable is required for run CLI tests")
def test_cli_verification_failure_overrides_agent_claimed_tests(tmp_path, monkeypatch):
    config_dir = tmp_path / "config"
    repo = create_git_repo(tmp_path / "repo")
    ticket = tmp_path / "QDEB-003.md"
    ticket.write_text("# Ticket\n\nDo the thing.\n", encoding="utf-8")
    fake_codex = write_fake_codex_executable(tmp_path / "fake-bin")
    config_dir.mkdir()
    write_preflight_config(
        config_dir,
        repo,
        codex=str(fake_codex),
        verification_commands=(
            VerificationCommand(
                name="runner-gate",
                argv=(
                    sys.executable,
                    "-c",
                    (
                        "import pathlib, sys; "
                        "changed = pathlib.Path('file.txt').read_text() != "
                        "'initial\\n'; "
                        "print('runner failed' if changed else 'baseline passed'); "
                        "raise SystemExit(7 if changed else 0)"
                    ),
                ),
                timeout_seconds=1800,
            ),
        ),
    )
    monkeypatch.setenv("TA_FAKE_CODEX_ACTION", "modify")

    result = run_cli(
        "--config-dir", str(config_dir), "run", str(ticket), cwd=config_dir
    )

    assert result.returncode == 1
    assert "QDEB-003 - HUMAN REQUIRED" in result.stdout
    assert "Verification:" in result.stdout
    assert "  FAIL" in result.stdout
    assert "Review:" in result.stdout
    assert "  NOT RUN" in result.stdout
    assert "Maximum corrective rounds exhausted" in result.stdout


@pytest.mark.skipif(
    GIT is None, reason="git executable is required for status CLI tests"
)
def test_cli_status_reads_multiple_run_records(tmp_path, monkeypatch):
    config_dir = tmp_path / "config"
    repo = create_git_repo(tmp_path / "repo")
    first_ticket = tmp_path / "QDEB-003.md"
    second_ticket = tmp_path / "QDEB-004.md"
    first_ticket.write_text("# First\n", encoding="utf-8")
    second_ticket.write_text("# Second\n", encoding="utf-8")
    fake_codex = write_fake_codex_executable(tmp_path / "fake-bin")
    config_dir.mkdir()
    write_preflight_config(config_dir, repo, codex=str(fake_codex))
    monkeypatch.setenv("TA_FAKE_CODEX_ACTION", "no-change")

    first_result = run_cli(
        "--config-dir",
        str(config_dir),
        "run",
        str(first_ticket),
        cwd=config_dir,
    )
    second_result = run_cli(
        "--config-dir",
        str(config_dir),
        "run",
        str(second_ticket),
        cwd=config_dir,
    )
    status_result = run_cli("--config-dir", str(config_dir), "status", cwd=config_dir)

    assert first_result.returncode == 1
    assert second_result.returncode == 1
    assert status_result.returncode == 0
    assert "QDEB-003" in status_result.stdout
    assert "QDEB-004" in status_result.stdout
    assert "HUMAN_REQUIRED" in status_result.stdout
    assert "feature/example" in status_result.stdout


def sandbox_value(argv: tuple[str, ...]) -> str:
    sandbox_index = argv.index("--sandbox")
    return argv[sandbox_index + 1]


def option_value(argv: tuple[str, ...], option: str) -> str:
    option_index = argv.index(option)
    return argv[option_index + 1]


def option_values(argv: tuple[str, ...], option: str) -> tuple[str, ...]:
    return tuple(
        argv[index + 1] for index, argument in enumerate(argv) if argument == option
    )
