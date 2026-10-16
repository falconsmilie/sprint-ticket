"""Public codecs for typed verification evidence stored by attempts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .attempts import (
    AttemptError,
    AttemptRecord,
    attempt_artifact_layout,
    attempt_result_path,
    latest_attempt,
)
from .config import (
    DEFAULT_REVIEW_SUMMARY_MAX_BYTES,
    VerificationCommand,
    VerificationOutputSettings,
)
from .models import AttemptPhase, AttemptStatus, VerificationStatus
from .persistence import CodecError, read_json_object
from .run_ownership import RunOwnership
from .verification_capture import OutputLimitReason, render_verification_excerpt

if TYPE_CHECKING:
    from .runs import BaselineRecord, RunRecord


VERIFICATION_SCHEMA_VERSION = 2
VERIFICATION_ROUND_FORMAT = "ticket_automation.verification_round"


class _VerificationArtifactError(ValueError):
    pass


class VerificationPresentationBudgetError(_VerificationArtifactError):
    """Essential verification metadata cannot fit the configured review budget."""


@dataclass(frozen=True)
class VerificationEvidence:
    round_index: int
    status: VerificationStatus
    started_at: str
    ended_at: str
    duration_seconds: float
    command_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.status, VerificationStatus):
            raise TypeError(
                "Verification evidence status must be a VerificationStatus."
            )


def read_verification_evidence(
    run_path: Path,
    record: AttemptRecord,
    *,
    run_ownership: RunOwnership | None = None,
) -> VerificationEvidence:
    data = _read_result(run_path, record, run_ownership=run_ownership)
    _validate_verification_result_shape(data)
    _validate_result_artifacts(
        run_path,
        record,
        data,
        run_ownership=run_ownership,
    )
    commands = data["commands"]
    assert isinstance(commands, list)
    return VerificationEvidence(
        round_index=data["round_index"],
        status=_verification_status(data["status"], source="result"),
        started_at=data["started_at"],
        ended_at=data["ended_at"],
        duration_seconds=float(data["duration_seconds"]),
        command_count=len(commands),
    )


def read_verification_result_text(
    run_path: Path,
    record: AttemptRecord,
    *,
    expected_statuses: frozenset[VerificationStatus],
    max_bytes: int = DEFAULT_REVIEW_SUMMARY_MAX_BYTES,
    expected_output_policy: VerificationOutputSettings | None = None,
    run_ownership: RunOwnership | None = None,
) -> str:
    """Render a validated, byte-bounded summary without loading raw logs."""

    if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes < 1:
        raise _VerificationArtifactError(
            "Verification review summary budget must be a positive integer."
        )

    data = _read_result(run_path, record, run_ownership=run_ownership)
    _validate_verification_result_shape(data)
    _validate_result_artifacts(
        run_path,
        record,
        data,
        run_ownership=run_ownership,
        expected_output_policy=expected_output_policy,
    )
    if _verification_status(data["status"], source="result") not in expected_statuses:
        raise _VerificationArtifactError(
            "Verification result does not have an allowed status."
        )
    return _render_review_summary(data, max_bytes=max_bytes)


def _validate_verification_result_shape(data: dict[str, Any]) -> None:
    if data.get("schema_version") != VERIFICATION_SCHEMA_VERSION:
        raise _VerificationArtifactError(
            "Verification result has an unsupported schema version."
        )
    if data.get("format") != VERIFICATION_ROUND_FORMAT:
        raise _VerificationArtifactError(
            "Verification result has an unsupported format."
        )
    _verification_status(data.get("status"), source="result")
    if not isinstance(data.get("round_index"), int) or isinstance(
        data.get("round_index"), bool
    ):
        raise _VerificationArtifactError(
            "Verification result has an invalid round index."
        )
    for field in ("started_at", "ended_at"):
        if not isinstance(data.get(field), str) or not data[field]:
            raise _VerificationArtifactError(
                f"Verification result has invalid {field}."
            )
    duration = data.get("duration_seconds")
    if (
        isinstance(duration, bool)
        or not isinstance(duration, int | float)
        or duration < 0
    ):
        raise _VerificationArtifactError(
            "Verification result has invalid duration_seconds."
        )
    if not isinstance(data.get("commands"), list):
        raise _VerificationArtifactError(
            "Verification result commands must be an array."
        )


def read_verification_source_fingerprint(
    run_path: Path,
    run_record: RunRecord,
    *,
    expected_statuses: frozenset[VerificationStatus],
    verification_commands: tuple[VerificationCommand, ...],
    require_all_commands_pass: bool = False,
    require_authoritative_pass: bool = False,
    expected_command_cwd: Path | None = None,
    expected_attempt_sequence: int | None = None,
    expected_round_index: int | None = None,
    run_ownership: RunOwnership | None = None,
) -> str:
    try:
        record = latest_attempt(
            run_path,
            phases=(AttemptPhase.VERIFYING,),
            statuses=(AttemptStatus.COMPLETED,),
            run_ownership=run_ownership,
        )
        if record is None:
            raise _VerificationArtifactError(
                "No completed verification attempt exists."
            )
        if (
            expected_attempt_sequence is not None
            and record.sequence != expected_attempt_sequence
        ):
            raise _VerificationArtifactError(
                "Completed verification evidence is not the current verification "
                "attempt."
            )
        data = _read_result(
            run_path,
            record,
            run_ownership=run_ownership,
        )
        _validate_verification_result(
            data,
            expected_statuses=expected_statuses,
            verification_commands=verification_commands,
            require_all_commands_pass=require_all_commands_pass,
            require_authoritative_pass=require_authoritative_pass,
            expected_command_cwd=expected_command_cwd,
            expected_round_index=expected_round_index,
        )
        _validate_result_artifacts(
            run_path,
            record,
            data,
            run_ownership=run_ownership,
            expected_output_policy=run_record.resolved_policy.verification_output,
        )
        fingerprint = record.after_workspace_fingerprint
        if not isinstance(fingerprint, str):
            raise _VerificationArtifactError(
                "Verification attempt has no post-verification workspace fingerprint."
            )
        return fingerprint
    except AttemptError as error:
        raise _VerificationArtifactError(
            f"Attempt evidence is invalid: {error}"
        ) from error


def baseline_verification_evidence_problem(
    run_path: Path,
    run_record: RunRecord,
    baseline_record: BaselineRecord,
    *,
    verification_commands: tuple[VerificationCommand, ...],
    run_ownership: RunOwnership | None = None,
) -> str | None:
    if (
        baseline_record.verification_commands_fingerprint
        != verification_commands_fingerprint(verification_commands)
    ):
        return "Configured verification commands no longer match the recorded baseline."
    try:
        ticket_path = run_path / "ticket.md"
        if run_ownership is not None:
            run_ownership.validate_run_path(run_path)
            run_ownership.validate_descendant(ticket_path)
        ticket_contents = (
            ticket_path.read_bytes()
            if run_ownership is None
            else run_ownership.read_descendant(
                ticket_path,
                lambda source: source.read_bytes(),
            )
        )
        ticket_sha256 = hashlib.sha256(ticket_contents).hexdigest()
    except OSError as error:
        return f"Could not inspect the snapshotted baseline ticket: {error}"
    if ticket_sha256 != baseline_record.ticket_sha256:
        return "Snapshotted ticket no longer matches the recorded baseline."

    try:
        record = latest_attempt(
            run_path,
            phases=(AttemptPhase.PREPARING,),
            statuses=(AttemptStatus.COMPLETED,),
            run_ownership=run_ownership,
        )
        if record is None:
            return "No completed clean-baseline verification attempt exists."
        if (
            record.before_workspace_fingerprint != baseline_record.workspace_fingerprint
            or record.after_workspace_fingerprint
            != baseline_record.workspace_fingerprint
        ):
            return "Clean-baseline verification does not match the recorded baseline workspace."
        data = _read_result(
            run_path,
            record,
            run_ownership=run_ownership,
        )
        _validate_verification_result(
            data,
            expected_statuses=frozenset({VerificationStatus.PASS}),
            verification_commands=verification_commands,
            require_all_commands_pass=True,
        )
        _validate_result_artifacts(
            run_path,
            record,
            data,
            run_ownership=run_ownership,
            expected_output_policy=run_record.resolved_policy.verification_output,
        )
    except (_VerificationArtifactError, AttemptError) as error:
        return f"Clean baseline verification evidence is invalid: {error}"
    return None


def _read_result(
    run_path: Path,
    record: AttemptRecord,
    *,
    run_ownership: RunOwnership | None = None,
) -> dict[str, Any]:
    path = attempt_result_path(
        run_path,
        record,
        run_ownership=run_ownership,
    )
    try:
        data = (
            read_json_object(path)
            if run_ownership is None
            else run_ownership.read_descendant(path, read_json_object)
        )
    except CodecError as error:
        raise _VerificationArtifactError(
            f"Could not read verification result: {error}"
        ) from error
    return data


def _validate_verification_result(
    data: dict[str, Any],
    *,
    expected_statuses: frozenset[VerificationStatus],
    verification_commands: tuple[VerificationCommand, ...],
    require_all_commands_pass: bool = False,
    require_authoritative_pass: bool = False,
    expected_command_cwd: Path | None = None,
    expected_round_index: int | None = None,
) -> None:
    if data.get("schema_version") != VERIFICATION_SCHEMA_VERSION:
        raise _VerificationArtifactError(
            "Verification result has an unsupported schema version."
        )
    if data.get("format") != VERIFICATION_ROUND_FORMAT:
        raise _VerificationArtifactError(
            "Verification result has an unsupported format."
        )
    if (
        _verification_status(data.get("status"), source="result")
        not in expected_statuses
    ):
        raise _VerificationArtifactError(
            "Verification result does not have an allowed status."
        )
    commands = data.get("commands")
    if not isinstance(commands, list) or len(commands) != len(verification_commands):
        raise _VerificationArtifactError(
            "Verification result has an unexpected command set."
        )
    for result, command in zip(commands, verification_commands, strict=True):
        if not isinstance(result, dict):
            raise _VerificationArtifactError(
                "Verification command evidence must be an object."
            )
        if result.get("name") != command.name or result.get("argv") != list(
            command.argv
        ):
            raise _VerificationArtifactError(
                "Verification command evidence does not match configuration."
            )
        if require_all_commands_pass and (
            _verification_status(result.get("status"), source="command")
            is not VerificationStatus.PASS
            or result.get("exit_code") != 0
            or result.get("error_kind") is not None
            or result.get("error_message") is not None
        ):
            message = (
                "Verification command evidence is not passing."
                if require_authoritative_pass
                else "Baseline verification command evidence is not passing."
            )
            raise _VerificationArtifactError(message)
        if require_authoritative_pass:
            _validate_authoritative_command_evidence(
                result,
                expected_command_cwd=expected_command_cwd,
            )
    if require_authoritative_pass:
        _validate_authoritative_round_evidence(
            data,
            expected_round_index=expected_round_index,
        )


def _verification_status(value: object, *, source: str) -> VerificationStatus:
    if not isinstance(value, str):
        raise _VerificationArtifactError(
            f"Verification {source} has an unsupported status."
        )
    try:
        return VerificationStatus(value)
    except ValueError as error:
        raise _VerificationArtifactError(
            f"Verification {source} has an unsupported status."
        ) from error


def _validate_authoritative_command_evidence(
    data: dict[str, Any],
    *,
    expected_command_cwd: Path | None,
) -> None:
    cwd = data.get("cwd")
    if not isinstance(cwd, str) or not cwd:
        raise _VerificationArtifactError(
            "Verification command evidence has no working directory."
        )
    if expected_command_cwd is None:
        raise _VerificationArtifactError(
            "Authoritative verification requires an expected working directory."
        )
    if Path(cwd).resolve(strict=False) != expected_command_cwd.resolve(strict=False):
        raise _VerificationArtifactError(
            "Verification command evidence has an unexpected working directory."
        )
    for field in ("started_at", "ended_at"):
        if not isinstance(data.get(field), str) or not data[field]:
            raise _VerificationArtifactError(
                f"Verification command evidence has invalid {field}."
            )
    duration = data.get("duration_seconds")
    if (
        not isinstance(duration, int | float)
        or isinstance(duration, bool)
        or duration < 0
    ):
        raise _VerificationArtifactError(
            "Verification command evidence has invalid duration_seconds."
        )
    if (
        data.get("process_started") is not True
        or data.get("cleanup_confirmed") is not True
    ):
        raise _VerificationArtifactError(
            "Verification command process start or cleanup is not authoritative."
        )
    if data.get("limit_reason") is not None:
        raise _VerificationArtifactError(
            "Verification command evidence contains an output limit error."
        )
    for stream_name in ("stdout", "stderr"):
        stream = data.get(stream_name)
        if not isinstance(stream, dict):
            raise _VerificationArtifactError(
                "Verification command evidence has invalid process output."
            )
        if (
            stream.get("raw_complete") is not True
            or stream.get("raw_truncated") is not False
            or stream.get("capture_failure") is not None
        ):
            raise _VerificationArtifactError(
                "Verification command raw output is incomplete or invalid."
            )


def _validate_authoritative_round_evidence(
    data: dict[str, Any],
    *,
    expected_round_index: int | None,
) -> None:
    round_index = data.get("round_index")
    if (
        not isinstance(round_index, int)
        or isinstance(round_index, bool)
        or round_index < 0
    ):
        raise _VerificationArtifactError(
            "Verification result has an invalid round index."
        )
    if expected_round_index is None or round_index != expected_round_index:
        raise _VerificationArtifactError(
            "Verification result round does not match the final correction round."
        )
    for field in ("started_at", "ended_at"):
        if not isinstance(data.get(field), str) or not data[field]:
            raise _VerificationArtifactError(
                f"Verification result has invalid {field}."
            )
    duration = data.get("duration_seconds")
    if (
        not isinstance(duration, int | float)
        or isinstance(duration, bool)
        or duration < 0
    ):
        raise _VerificationArtifactError(
            "Verification result has invalid duration_seconds."
        )
    if data.get("safety_violations") != []:
        raise _VerificationArtifactError(
            "Verification result contains safety violations or invalid safety evidence."
        )
    if data.get("correction_reasons") != []:
        raise _VerificationArtifactError(
            "Verification result contains correction reasons or invalid correction "
            "evidence."
        )


_REVIEW_SECTION_PREFIX = (
    "## Deterministic Verification Results\n\n"
    "These runner-owned deterministic verification results already passed before "
    "this review was requested. Artifact paths are human-inspection locations.\n\n"
    "```json\n"
)
_REVIEW_SECTION_SUFFIX = "\n```"


def _render_review_summary(data: dict[str, Any], *, max_bytes: int) -> str:
    summary: dict[str, Any] = {
        "round_index": data["round_index"],
        "status": data["status"],
        "started_at": data["started_at"],
        "ended_at": data["ended_at"],
        "duration_seconds": data["duration_seconds"],
        "commands": [],
    }
    commands = data["commands"]
    assert isinstance(commands, list)
    for command in commands:
        assert isinstance(command, dict)
        rendered_command = {
            key: command.get(key)
            for key in (
                "name",
                "argv",
                "cwd",
                "started_at",
                "ended_at",
                "duration_seconds",
                "status",
                "exit_code",
                "process_started",
                "cleanup_confirmed",
                "output_limits",
                "limit_reason",
                "error_kind",
                "error_message",
            )
        }
        for stream_name in ("stdout", "stderr"):
            stream = command.get(stream_name)
            if stream is None:
                rendered_command[stream_name] = None
                continue
            assert isinstance(stream, dict)
            rendered_command[stream_name] = {
                "artifact": stream["artifact"],
                "access": "human-inspection-only",
                "observed_bytes": stream["observed_bytes"],
                "raw_complete": stream["raw_complete"],
                "raw_truncated": stream["raw_truncated"],
                "capture_failure": stream["capture_failure"],
                "excerpt": stream["excerpt"],
                "excerpt_truncated": stream["excerpt_truncated"],
            }
        summary["commands"].append(rendered_command)

    def render() -> str:
        payload = json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False)
        return _REVIEW_SECTION_PREFIX + payload + _REVIEW_SECTION_SUFFIX

    rendered = render()
    while len(rendered.encode("utf-8")) > max_bytes:
        changed = False
        for command in summary["commands"]:
            for stream_name in ("stdout", "stderr"):
                stream = command.get(stream_name)
                if not isinstance(stream, dict):
                    continue
                excerpt = stream["excerpt"]
                if not excerpt:
                    continue
                encoded_size = len(excerpt.encode("utf-8"))
                stream["excerpt"] = _truncate_summary_excerpt(
                    excerpt, encoded_size // 2
                )
                stream["excerpt_truncated"] = True
                changed = True
        rendered = render()
        if not changed:
            raise VerificationPresentationBudgetError(
                "verification.output.review_summary_max_bytes is too small for "
                "essential metadata for every verification gate; increase the budget."
            )
    return rendered


def _truncate_utf8(value: str, max_bytes: int) -> str:
    encoded = value.encode("utf-8")[:max_bytes]
    while encoded:
        try:
            return encoded.decode("utf-8")
        except UnicodeDecodeError as error:
            encoded = encoded[: error.start]
    return ""


_REVIEW_EXCERPT_REDUCTION_MARKER = (
    "\n... <review excerpt reduced to fit section budget> ...\n"
)


def _truncate_summary_excerpt(value: str, max_bytes: int) -> str:
    if len(value.encode("utf-8")) <= max_bytes:
        return value
    marker = _truncate_utf8(_REVIEW_EXCERPT_REDUCTION_MARKER, max_bytes)
    available = max(0, max_bytes - len(marker.encode("utf-8")))
    head_budget = available // 4
    tail_budget = available - head_budget
    return (
        _truncate_utf8(value, head_budget)
        + marker
        + _truncate_utf8_tail(value, tail_budget)
    )


def _truncate_utf8_tail(value: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    encoded = value.encode("utf-8")
    if len(encoded) <= max_bytes:
        return value
    selected = encoded[-max_bytes:]
    while selected:
        try:
            return selected.decode("utf-8")
        except UnicodeDecodeError as error:
            selected = (
                selected[error.end :] if error.start == 0 else selected[: error.start]
            )
    return ""


def _validate_result_artifacts(
    run_path: Path,
    record: AttemptRecord,
    data: dict[str, Any],
    *,
    run_ownership: RunOwnership | None,
    expected_output_policy: VerificationOutputSettings | None = None,
) -> None:
    layout = attempt_artifact_layout(
        run_path,
        record,
        run_ownership=run_ownership,
    )
    commands = data.get("commands")
    if not isinstance(commands, list):
        raise _VerificationArtifactError(
            "Verification result commands must be an array."
        )
    round_retained = 0
    round_limit: int | None = None
    for ordinal, command in enumerate(commands, start=1):
        if not isinstance(command, dict):
            raise _VerificationArtifactError(
                "Verification command evidence must be an object."
            )
        _validate_command_capture_shape(command)
        limits = command["output_limits"]
        assert isinstance(limits, dict)
        if expected_output_policy is not None:
            expected_limits = {
                "max_bytes_per_command": expected_output_policy.max_bytes_per_command,
                "max_bytes_per_round": expected_output_policy.max_bytes_per_round,
                "excerpt_bytes_per_stream": expected_output_policy.excerpt_bytes_per_stream,
            }
            if limits != expected_limits:
                raise _VerificationArtifactError(
                    "Verification output limits do not match the immutable run policy."
                )
        if round_limit is None:
            round_limit = limits["max_bytes_per_round"]
        elif round_limit != limits["max_bytes_per_round"]:
            raise _VerificationArtifactError(
                "Verification commands disagree about the round output limit."
            )
        command_retained = 0
        for stream_name in ("stdout", "stderr"):
            stream = command.get(stream_name)
            if stream is None:
                if command.get("process_started") is not False:
                    raise _VerificationArtifactError(
                        "Started verification command has no stream artifact."
                    )
                continue
            assert isinstance(stream, dict)
            expected_name = f"command-{ordinal:03d}.{stream_name}.log"
            artifact = stream["artifact"]
            assert isinstance(artifact, dict)
            command_retained += artifact["retained_bytes"]
            round_retained += artifact["retained_bytes"]
            if artifact.get("path") != expected_name:
                raise _VerificationArtifactError(
                    "Verification log reference does not match its command ordinal."
                )
            try:
                path = layout.path(expected_name)
            except (OSError, RuntimeError, ValueError) as error:
                raise _VerificationArtifactError(
                    f"Verification log reference is unsafe: {error}"
                ) from error
            reader = lambda source, expected=artifact, stream=stream, limits=limits: (
                _validate_log_file(
                    source,
                    expected,
                    stream=stream,
                    excerpt_max_bytes=limits["excerpt_bytes_per_stream"],
                )
            )
            try:
                if run_ownership is None:
                    reader(path)
                else:
                    run_ownership.read_descendant(path, reader)
            except (OSError, RuntimeError, ValueError) as error:
                if isinstance(error, _VerificationArtifactError):
                    raise
                raise _VerificationArtifactError(
                    f"Verification log artifact is invalid: {error}"
                ) from error
        if command_retained > limits["max_bytes_per_command"]:
            raise _VerificationArtifactError(
                "Verification command artifacts exceed the configured output limit."
            )
        if round_retained > limits["max_bytes_per_round"]:
            raise _VerificationArtifactError(
                "Verification round artifacts exceed the configured output limit."
            )


def _validate_command_capture_shape(command: dict[str, Any]) -> None:
    _verification_status(command.get("status"), source="command")
    for field in ("name", "cwd", "started_at", "ended_at"):
        if not isinstance(command.get(field), str) or not command[field]:
            raise _VerificationArtifactError(
                f"Verification command has invalid {field}."
            )
    argv = command.get("argv")
    if (
        not isinstance(argv, list)
        or not argv
        or not all(isinstance(value, str) and value for value in argv)
    ):
        raise _VerificationArtifactError("Verification command has invalid argv.")
    duration = command.get("duration_seconds")
    if (
        not isinstance(duration, int | float)
        or isinstance(duration, bool)
        or duration < 0
    ):
        raise _VerificationArtifactError(
            "Verification command has invalid duration_seconds."
        )
    exit_code = command.get("exit_code")
    if exit_code is not None and (
        not isinstance(exit_code, int) or isinstance(exit_code, bool)
    ):
        raise _VerificationArtifactError("Verification command has invalid exit_code.")
    if not isinstance(command.get("process_started"), bool):
        raise _VerificationArtifactError(
            "Verification command has invalid process-start evidence."
        )
    cleanup = command.get("cleanup_confirmed")
    if cleanup is not None and not isinstance(cleanup, bool):
        raise _VerificationArtifactError(
            "Verification command has invalid cleanup evidence."
        )
    limits = command.get("output_limits")
    limit_fields = {
        "max_bytes_per_command",
        "max_bytes_per_round",
        "excerpt_bytes_per_stream",
    }
    if not isinstance(limits, dict) or set(limits) != limit_fields:
        raise _VerificationArtifactError(
            "Verification command has invalid output limits."
        )
    for name in (
        "max_bytes_per_command",
        "max_bytes_per_round",
        "excerpt_bytes_per_stream",
    ):
        value = limits.get(name)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise _VerificationArtifactError(
                "Verification command has invalid output limits."
            )
    if limits["max_bytes_per_round"] < limits["max_bytes_per_command"]:
        raise _VerificationArtifactError(
            "Verification command has invalid output limits."
        )
    limit_reason = command.get("limit_reason")
    if limit_reason is not None:
        try:
            OutputLimitReason(limit_reason)
        except (TypeError, ValueError) as error:
            raise _VerificationArtifactError(
                "Verification command has an invalid output limit reason."
            ) from error
    error_kind = command.get("error_kind")
    error_message = command.get("error_message")
    if error_kind is not None and (not isinstance(error_kind, str) or not error_kind):
        raise _VerificationArtifactError(
            "Verification command has invalid infrastructure error evidence."
        )
    if error_message is not None and (
        not isinstance(error_message, str) or not error_message
    ):
        raise _VerificationArtifactError(
            "Verification command has invalid infrastructure error evidence."
        )
    if (error_kind is None) != (error_message is None):
        raise _VerificationArtifactError(
            "Verification command has inconsistent infrastructure error evidence."
        )
    if limit_reason is not None and error_kind != limit_reason:
        raise _VerificationArtifactError(
            "Verification command output limit evidence is inconsistent."
        )
    for stream_name in ("stdout", "stderr"):
        stream = command.get(stream_name)
        if stream is None:
            continue
        if not isinstance(stream, dict):
            raise _VerificationArtifactError(
                "Verification stream evidence must be an object."
            )
        artifact = stream.get("artifact")
        if not isinstance(artifact, dict) or set(artifact) != {
            "path",
            "retained_bytes",
            "sha256",
        }:
            raise _VerificationArtifactError(
                "Verification stream artifact reference is invalid."
            )
        retained = artifact.get("retained_bytes")
        observed = stream.get("observed_bytes")
        digest = artifact.get("sha256")
        path = artifact.get("path")
        if (
            not isinstance(retained, int)
            or isinstance(retained, bool)
            or retained < 0
            or not isinstance(observed, int)
            or isinstance(observed, bool)
            or observed < retained
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
            or not isinstance(path, str)
            or not path
        ):
            raise _VerificationArtifactError(
                "Verification stream byte or digest metadata is invalid."
            )
        if not isinstance(stream.get("raw_complete"), bool) or (
            stream.get("raw_truncated") is stream.get("raw_complete")
        ):
            raise _VerificationArtifactError(
                "Verification stream completeness metadata is invalid."
            )
        if stream["raw_complete"] and (
            observed != retained or stream.get("capture_failure") is not None
        ):
            raise _VerificationArtifactError(
                "Complete verification stream metadata is inconsistent."
            )
        excerpt = stream.get("excerpt")
        if not isinstance(excerpt, str) or not isinstance(
            stream.get("excerpt_truncated"), bool
        ):
            raise _VerificationArtifactError(
                "Verification stream excerpt metadata is invalid."
            )
        if len(excerpt.encode("utf-8")) > limits["excerpt_bytes_per_stream"]:
            raise _VerificationArtifactError(
                "Verification stream excerpt exceeds its configured byte budget."
            )
        if stream.get("excerpt_max_bytes") != limits["excerpt_bytes_per_stream"]:
            raise _VerificationArtifactError(
                "Verification stream excerpt limit is inconsistent."
            )
        capture_failure = stream.get("capture_failure")
        if capture_failure is not None and (
            not isinstance(capture_failure, str) or not capture_failure
        ):
            raise _VerificationArtifactError(
                "Verification stream capture failure is invalid."
            )


def _validate_log_file(
    path: Path,
    expected: dict[str, Any],
    *,
    stream: dict[str, Any],
    excerpt_max_bytes: int,
) -> None:
    try:
        details = path.lstat()
    except FileNotFoundError as error:
        raise _VerificationArtifactError(
            f"Verification log artifact is missing: {path.name}."
        ) from error
    if path.is_symlink() or details.st_nlink != 1 or not path.is_file():
        raise _VerificationArtifactError(
            f"Verification log artifact is linked or not a regular file: {path.name}."
        )
    expected_bytes = expected["retained_bytes"]
    digest = hashlib.sha256()
    seen = 0
    head_limit = max(1, excerpt_max_bytes // 4)
    head = bytearray()
    tail = bytearray()
    with path.open("rb") as source:
        while seen <= expected_bytes:
            chunk = source.read(min(64 * 1024, expected_bytes + 1 - seen))
            if not chunk:
                break
            seen += len(chunk)
            digest.update(chunk)
            if len(head) < head_limit:
                head.extend(chunk[: head_limit - len(head)])
            tail.extend(chunk)
            if len(tail) > excerpt_max_bytes:
                del tail[: len(tail) - excerpt_max_bytes]
    if seen != expected_bytes or details.st_size != expected_bytes:
        raise _VerificationArtifactError(
            f"Verification log artifact length is inconsistent: {path.name}."
        )
    if digest.hexdigest() != expected["sha256"]:
        raise _VerificationArtifactError(
            f"Verification log artifact digest is inconsistent: {path.name}."
        )
    excerpt, truncated = render_verification_excerpt(
        head=bytes(head),
        tail=bytes(tail),
        retained_bytes=seen,
        max_bytes=excerpt_max_bytes,
    )
    if (
        stream.get("excerpt") != excerpt
        or stream.get("excerpt_truncated") is not truncated
    ):
        raise _VerificationArtifactError(
            f"Verification log excerpt is inconsistent: {path.name}."
        )


def verification_commands_fingerprint(
    commands: tuple[VerificationCommand, ...],
) -> str:
    payload = [
        {
            "name": command.name,
            "argv": list(command.argv),
            "timeout_seconds": command.timeout_seconds,
        }
        for command in commands
    ]
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


__all__ = [
    "VERIFICATION_ROUND_FORMAT",
    "VERIFICATION_SCHEMA_VERSION",
    "VerificationEvidence",
    "VerificationPresentationBudgetError",
    "baseline_verification_evidence_problem",
    "read_verification_evidence",
    "read_verification_result_text",
    "read_verification_source_fingerprint",
    "verification_commands_fingerprint",
]
