"""Out-of-process probes for inspection watchdog regressions."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from ticket_automation.application.ports.inspection import InspectionPolicy
from ticket_automation.inspection import (
    InspectionBudget,
    InspectionFailure,
    run_inspection_command,
    run_inspection_worker,
)


def _blocking_read_helper() -> None:
    time.sleep(60)


def _late_write_helper(path: Path) -> None:
    time.sleep(1.5)
    path.write_text("late", encoding="utf-8")


def _failure_payload(error: InspectionFailure, elapsed: float) -> dict[str, object]:
    cleanup = error.cleanup
    return {
        "type": type(error).__name__,
        "reason": error.reason,
        "elapsed": elapsed,
        "failure_elapsed": error.elapsed_seconds,
        "tree_termination_confirmed": (
            cleanup is not None and cleanup.tree_termination_confirmed
        ),
        "output_drained": cleanup is not None and cleanup.output_drained,
        "cleanup_seconds": None if cleanup is None else cleanup.duration_seconds,
    }


def _command_probe(path: Path) -> dict[str, object]:
    budget = InspectionBudget(
        "real command timeout",
        InspectionPolicy(timeout_seconds=2, command_timeout_seconds=1),
    )
    started = time.monotonic()
    try:
        run_inspection_command(
            (sys.executable, "-c", "import time; time.sleep(60)"),
            cwd=path,
            budget=budget,
            step="stalled helper",
        )
    except InspectionFailure as error:
        return _failure_payload(error, time.monotonic() - started)
    raise AssertionError("stalled command unexpectedly succeeded")


def _worker_probe() -> dict[str, object]:
    budget = InspectionBudget(
        "blocking filesystem read",
        InspectionPolicy(timeout_seconds=1, command_timeout_seconds=1),
    )
    started = time.monotonic()
    try:
        run_inspection_worker(
            _blocking_read_helper,
            (),
            budget=budget,
            step="blocking read",
        )
    except InspectionFailure as error:
        return _failure_payload(error, time.monotonic() - started)
    raise AssertionError("blocking worker unexpectedly succeeded")


def _late_worker_probe(path: Path) -> dict[str, object]:
    destination = path / "late-evidence.txt"
    budget = InspectionBudget(
        "revoked filesystem worker",
        InspectionPolicy(timeout_seconds=1, command_timeout_seconds=1),
    )
    started = time.monotonic()
    try:
        run_inspection_worker(
            _late_write_helper,
            (destination,),
            budget=budget,
            step="delayed evidence write",
        )
    except InspectionFailure as error:
        payload = _failure_payload(error, time.monotonic() - started)
        time.sleep(0.75)
        payload["late_evidence_exists"] = destination.exists()
        return payload
    raise AssertionError("late worker unexpectedly succeeded")


def _inherited_pipe_probe(path: Path) -> dict[str, object]:
    child = "import time; time.sleep(60)"
    parent = (
        "import subprocess,sys; "
        f"subprocess.Popen([sys.executable, '-c', {child!r}]); "
        "raise SystemExit(0)"
    )
    budget = InspectionBudget(
        "surviving child",
        InspectionPolicy(timeout_seconds=5, command_timeout_seconds=3),
    )
    started = time.monotonic()
    result = run_inspection_command(
        (sys.executable, "-c", parent),
        cwd=path,
        budget=budget,
        step="parent exits",
    )
    return {
        "returncode": result.returncode,
        "elapsed": time.monotonic() - started,
    }


def main() -> int:
    mode = sys.argv[1]
    path = Path(sys.argv[2])
    probes = {
        "command": lambda: _command_probe(path),
        "worker": _worker_probe,
        "late-worker": lambda: _late_worker_probe(path),
        "inherited-pipe": lambda: _inherited_pipe_probe(path),
    }
    try:
        payload = probes[mode]()
    except BaseException as error:  # noqa: BLE001 - communicate probe failure.
        print(json.dumps({"probe_error": repr(error)}))
        return 2
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
