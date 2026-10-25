"""Isolated F08 controller-memory measurement; not collected by pytest."""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import subprocess
import sys
import tempfile
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

from ticket_automation.config import VerificationOutputSettings
from ticket_automation.infrastructure.verification import SubprocessVerificationRunner
from ticket_automation.models import VerificationStatus
from ticket_automation.review import _render_review_prompt
from ticket_automation.verification import (
    VerificationCommandResult,
    VerificationErrorKind,
    VerificationProcessCommand,
    VerificationRound,
)
from ticket_automation.verification_capture import (
    OutputLimitReason,
    VerificationCaptureSession,
    VerificationRoundOutputBudget,
)
from ticket_automation.verification_evidence import (
    _render_review_summary,
    _validate_log_file,
)

_OUTPUT_CHILD = r"""
import os
import sys

remaining = int(sys.argv[1])
while remaining:
    size = min(65536, remaining)
    os.write(1, b"x" * size)
    remaining -= size
"""


def _rss_snapshot() -> tuple[int | None, int | None, str]:
    if os.name == "nt":

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.argtypes = ()
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = (
            ctypes.c_void_p,
            ctypes.POINTER(Counters),
            ctypes.c_ulong,
        )
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        process = kernel32.GetCurrentProcess()
        if not psapi.GetProcessMemoryInfo(
            process, ctypes.byref(counters), ctypes.sizeof(counters)
        ):
            return None, None, "Windows GetProcessMemoryInfo failed"
        return (
            int(counters.WorkingSetSize),
            int(counters.PeakWorkingSetSize),
            "Windows process working set; verifier child excluded",
        )
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        scale = 1024 if sys.platform.startswith("linux") else 1
        peak = int(usage.ru_maxrss * scale)
        return None, peak, "RUSAGE_SELF peak RSS; verifier child excluded"
    except (ImportError, OSError, ValueError) as error:
        return None, None, f"RSS NOT OBSERVED: {type(error).__name__}: {error}"


def _measure_case(
    output_bytes: int,
    *,
    command_limit: int,
    round_limit: int,
    workspace: Path,
) -> dict[str, object]:
    policy = VerificationOutputSettings(
        max_bytes_per_command=command_limit,
        max_bytes_per_round=round_limit,
        excerpt_bytes_per_stream=8192,
        review_summary_max_bytes=65536,
    )
    with tempfile.TemporaryDirectory(prefix="f08-memory-", dir=workspace) as raw:
        directory = Path(raw)
        budget = VerificationRoundOutputBudget(policy)
        capture = VerificationCaptureSession(
            directory=directory,
            ordinal=1,
            policy=policy,
            round_budget=budget,
        )
        command = VerificationProcessCommand(
            (sys.executable, "-c", _OUTPUT_CHILD, str(output_bytes)),
            directory,
            capture,
        )
        result = SubprocessVerificationRunner().run(command, timeout_seconds=60)
        assert result.stdout_capture is not None
        assert result.stderr_capture is not None
        limited = capture.limit_reason is not None
        status = VerificationStatus.ERROR if limited else VerificationStatus.PASS
        error_kind = (
            VerificationErrorKind(capture.limit_reason.value) if limited else None
        )
        command_result = VerificationCommandResult(
            name="generated-output",
            argv=command.argv,
            cwd=directory,
            started_at="2026-10-16T10:00:00Z",
            ended_at="2026-10-16T10:00:01Z",
            duration_seconds=1.0,
            status=status,
            exit_code=result.returncode,
            stdout_capture=result.stdout_capture,
            stderr_capture=result.stderr_capture,
            process_started=True,
            cleanup_confirmed=result.cleanup_confirmed,
            max_bytes_per_command=policy.max_bytes_per_command,
            max_bytes_per_round=policy.max_bytes_per_round,
            excerpt_bytes_per_stream=policy.excerpt_bytes_per_stream,
            limit_reason=capture.limit_reason,
            error_kind=error_kind,
            error_message=("output limit exceeded" if limited else None),
        )
        round_result = VerificationRound(
            round_index=1,
            started_at="2026-10-16T10:00:00Z",
            ended_at="2026-10-16T10:00:01Z",
            duration_seconds=1.0,
            status=status,
            commands=(command_result,),
            safety_violations=(),
            failures=(),
            result_path=directory / "result.json",
        )
        encoded = json.dumps(
            round_result.to_dict(),
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
        round_result.result_path.write_bytes(encoded)
        reread = json.loads(round_result.result_path.read_text(encoding="utf-8"))
        for stream_name, stream_capture in (
            ("stdout", result.stdout_capture),
            ("stderr", result.stderr_capture),
        ):
            stream = reread["commands"][0][stream_name]
            _validate_log_file(
                directory / stream_capture.path,
                stream["artifact"],
                stream=stream,
                excerpt_max_bytes=policy.excerpt_bytes_per_stream,
            )
        section = _render_review_summary(
            reread,
            max_bytes=policy.review_summary_max_bytes,
        )
        prompt = _render_review_prompt(
            ticket_text="# fixed ticket\n",
            run_record=SimpleNamespace(
                baseline_sha="0" * 40,
                starting_branch="feature/f08",
            ),
            current_branch="feature/f08",
            verification_results=section,
            implementation_summary="fixed implementation summary",
        )
        return {
            "output_bytes": output_bytes,
            "retained_bytes": budget.retained_bytes,
            "limit_reason": (
                None if capture.limit_reason is None else capture.limit_reason.value
            ),
            "result_json_bytes": len(encoded),
            "review_section_bytes": len(section.encode("utf-8")),
            "prompt_bytes": len(prompt.encode("utf-8")),
            "excerpt_bytes": len(result.stdout_capture.excerpt.encode("utf-8")),
        }


def _worker(output_bytes: int, command_limit: int, workspace: Path) -> None:
    # Warm imports, process containment, filesystem publication, and decoders before
    # starting the traced interval.
    _measure_case(
        64 * 1024,
        command_limit=max(command_limit, 128 * 1024),
        round_limit=max(command_limit, 128 * 1024),
        workspace=workspace,
    )
    gc.collect()
    _, peak_before, rss_note = _rss_snapshot()
    tracemalloc.start()
    tracemalloc.reset_peak()
    traced_before, _ = tracemalloc.get_traced_memory()
    measured = _measure_case(
        output_bytes,
        command_limit=command_limit,
        round_limit=command_limit,
        workspace=workspace,
    )
    traced_current, traced_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_current, peak_after, _ = _rss_snapshot()
    measured.update(
        {
            "traced_current_increment": max(0, traced_current - traced_before),
            "traced_peak_increment": max(0, traced_peak - traced_before),
            "rss_current_bytes": rss_current,
            "rss_peak_increment": (
                None
                if peak_before is None or peak_after is None
                else max(0, peak_after - peak_before)
            ),
            "rss_note": rss_note,
        }
    )
    print(json.dumps(measured, sort_keys=True))


def _run_parent(workspace: Path) -> int:
    cases = (
        (1 * 1024 * 1024, 64 * 1024 * 1024),
        (32 * 1024 * 1024, 64 * 1024 * 1024),
        (1 * 1024 * 1024, 64 * 1024),
    )
    results: list[dict[str, object]] = []
    for output_bytes, limit in cases:
        completed = subprocess.run(
            (
                sys.executable,
                __file__,
                "--worker",
                str(output_bytes),
                "--command-limit",
                str(limit),
                "--workspace",
                str(workspace),
            ),
            check=True,
            capture_output=True,
            text=True,
        )
        results.append(json.loads(completed.stdout))

    small, large, overflow = results
    traced_growth = int(large["traced_peak_increment"]) - int(
        small["traced_peak_increment"]
    )
    assert traced_growth <= 8 * 1024 * 1024, traced_growth
    assert abs(int(large["result_json_bytes"]) - int(small["result_json_bytes"])) < 256
    assert (
        abs(int(large["review_section_bytes"]) - int(small["review_section_bytes"]))
        < 256
    )
    assert overflow["limit_reason"] == OutputLimitReason.COMMAND.value
    assert int(overflow["retained_bytes"]) == 64 * 1024
    report = {
        "harness": "fresh warmed controller process per case; verifier output generated in child",
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "allowed_traced_growth_bytes": 8 * 1024 * 1024,
        "observed_traced_growth_bytes": traced_growth,
        "cases": results,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int)
    parser.add_argument("--command-limit", type=int, default=64 * 1024 * 1024)
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    args.workspace.mkdir(parents=True, exist_ok=True)
    if args.worker is not None:
        _worker(args.worker, args.command_limit, args.workspace)
        return 0
    return _run_parent(args.workspace)


if __name__ == "__main__":
    raise SystemExit(main())
