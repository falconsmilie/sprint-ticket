from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .composition import (
    prepare_production_agents,
    production_agent_executor_factory,
    production_evidence_store,
    production_final_patch_capture,
    production_handoff_evidence_store,
    production_verification_runner,
    production_workspace_inspector_factory,
)
from .config import (
    ConfigError,
    format_config_summary,
    load_config,
)
from .inspection import InspectionFailure
from .locking import RepositoryLockError, inspect_active_repository_locks
from .preflight import format_preflight_result, run_preflight
from .presentation.lifecycle import format_lifecycle_result
from .presentation.reporting import FilesystemTerminalReportPublisher
from .runs import (
    RUNS_DIR_NAME,
    RunError,
    RunPreflightError,
    TicketInputError,
    format_status,
    list_run_records,
)
from .workflow import resume_ticket_lifecycle, run_ticket_lifecycle


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ticket_automation",
        description="Coordinate one ticket-automation run at a time.",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=Path.cwd(),
        help="Directory containing config.local.toml and run records.",
    )

    subparsers = parser.add_subparsers(dest="command")
    subparsers.required = True

    config_parser = subparsers.add_parser(
        "config",
        help="Load, validate, and summarize the effective configuration.",
    )
    config_parser.set_defaults(handler=_handle_config)

    preflight_parser = subparsers.add_parser(
        "preflight",
        help="Inspect the configured repository and reject unsafe starting states.",
    )
    preflight_parser.set_defaults(handler=_handle_preflight)

    run_parser = subparsers.add_parser(
        "run",
        help=(
            "Run one ticket through implementation, verification, review, "
            "and bounded correction."
        ),
    )
    run_parser.add_argument(
        "ticket",
        type=Path,
        help="Local Markdown ticket file to copy into the run directory.",
    )
    run_parser.set_defaults(handler=_handle_run)

    status_parser = subparsers.add_parser(
        "status",
        help=(
            "List validated runs and confirmed active ownership, including "
            "inspection issues."
        ),
    )
    status_parser.set_defaults(handler=_handle_status)

    resume_parser = subparsers.add_parser(
        "resume",
        help="Resume a known run when its current phase is safe to rerun.",
    )
    resume_parser.add_argument(
        "run_id",
        help="Run ID under the configured runs directory.",
    )
    resume_parser.set_defaults(handler=_handle_resume)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except ConfigError as error:
        parser.exit(status=2, message=f"Configuration error: {error}\n")


def _handle_config(args: argparse.Namespace) -> int:
    config = load_config(args.config_dir)
    providers = prepare_production_agents(config)
    print(format_config_summary(config, provider_settings=providers.display_settings()))
    return 0


def _handle_preflight(args: argparse.Namespace) -> int:
    config = load_config(args.config_dir)
    providers = prepare_production_agents(config)
    result = run_preflight(
        config,
        provider_result=providers.run_preflight(repository_path=config.project.repo),
    )
    print(format_preflight_result(result))
    return 0 if result.passed else 1


def _handle_run(args: argparse.Namespace) -> int:
    config = load_config(args.config_dir)
    providers = prepare_production_agents(config)
    resolved_policy = providers.resolve_run_policy(
        config,
        target_repository_path=config.project.repo,
    )
    runs_dir = args.config_dir / RUNS_DIR_NAME
    try:
        result = run_ticket_lifecycle(
            config,
            args.ticket,
            runs_dir=runs_dir,
            provider_preflight=providers.run_preflight,
            resolved_policy=resolved_policy,
            agent_executor_factory=providers,
            final_patch_capture=production_final_patch_capture(),
            report_publisher=FilesystemTerminalReportPublisher(),
            verification_runner=production_verification_runner(),
            workspace_inspector_factory=production_workspace_inspector_factory(),
            evidence_store=production_evidence_store(),
            handoff_evidence_store=production_handoff_evidence_store(),
        )
    except TicketInputError as error:
        print(f"Ticket input error: {error}", file=sys.stderr)
        return 2
    except RunPreflightError as error:
        print(format_preflight_result(error.result))
        return 1
    except RepositoryLockError as error:
        print(f"Run error: {error}", file=sys.stderr)
        return 1
    except InspectionFailure as error:
        print(f"Inspection error: {error}", file=sys.stderr)
        return 1
    except RunError as error:
        print(f"Run error: {error}", file=sys.stderr)
        return 1

    print(format_lifecycle_result(result))
    return 0 if result.successful else 1


def _handle_status(args: argparse.Namespace) -> int:
    runs_dir = args.config_dir / RUNS_DIR_NAME
    inventory = list_run_records(runs_dir)
    ownership = inspect_active_repository_locks()
    print(
        format_status(
            inventory,
            runs_dir=runs_dir,
            active_ownerships=ownership.active_locks,
            active_ownership_issues=ownership.issues,
        )
    )
    return 0 if inventory.complete and ownership.complete else 1


def _handle_resume(args: argparse.Namespace) -> int:
    runs_dir = args.config_dir / RUNS_DIR_NAME
    try:
        result = resume_ticket_lifecycle(
            args.run_id,
            runs_dir=runs_dir,
            agent_executor_factory=production_agent_executor_factory(),
            final_patch_capture=production_final_patch_capture(),
            report_publisher=FilesystemTerminalReportPublisher(),
            verification_runner=production_verification_runner(),
            workspace_inspector_factory=production_workspace_inspector_factory(),
            evidence_store=production_evidence_store(),
            handoff_evidence_store=production_handoff_evidence_store(),
        )
    except RunError as error:
        print(f"Run error: {error}", file=sys.stderr)
        return 1
    except RepositoryLockError as error:
        print(f"Run error: {error}", file=sys.stderr)
        return 1
    except InspectionFailure as error:
        print(f"Inspection error: {error}", file=sys.stderr)
        return 1

    print(format_lifecycle_result(result))
    return 0 if result.successful else 1
