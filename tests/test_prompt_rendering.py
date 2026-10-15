from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

import ticket_automation.corrections as corrections_module
import ticket_automation.implementation as implementation_module
import ticket_automation.review as review_module
from tests.fake_agent_executor import InMemoryAgentExecutor
from tests.helpers import GIT, create_git_repo, make_config, make_run_dependencies
from tests.lifecycle_characterization_fixtures import TickingClock
from ticket_automation.application.agent_execution import (
    AgentExecution,
    AgentExecutionRequest,
    AgentTaskKind,
    ArtifactRole,
    ProviderId,
    RepositoryAccess,
    required_execution_capabilities,
)
from ticket_automation.application.prompt_rendering import (
    substitute_prompt_placeholders,
)
from ticket_automation.attempts import load_attempt_records
from ticket_automation.domain.task_results import (
    ImplementationResult,
    ImplementationStatus,
    ReviewResult,
    ReviewVerdict,
    TaskResult,
)
from ticket_automation.models import AttemptPhase, VerificationStatus, WorkflowState
from ticket_automation.verification import VerificationProcessResult
from ticket_automation.verification_evidence import read_verification_result_text
from ticket_automation.workflow import run_ticket_lifecycle

_REVIEW_TOKENS = (
    "{{ORIGINAL_TICKET}}",
    "{{BASELINE_SHA}}",
    "{{STARTING_BRANCH}}",
    "{{CURRENT_BRANCH}}",
    "{{VERIFICATION_RESULTS}}",
    "{{IMPLEMENTATION_SUMMARY}}",
)
_CORRECTION_TOKENS = (
    "{{ORIGINAL_TICKET}}",
    "{{CORRECTION_TICKET}}",
    "{{REPOSITORY_CONTEXT}}",
)
_ALL_STAGE_TOKENS = tuple(dict.fromkeys((*_REVIEW_TOKENS, *_CORRECTION_TOKENS)))


def _opaque_payload(label: str, tokens: tuple[str, ...]) -> str:
    return (
        f"  {label} — 雪 $5 "
        + r'C:\opaque\path {"json": true}'
        + "\n"
        + " ".join(tokens)
        + "\n  "
    )


def test_single_pass_substitution_is_order_independent_and_replaces_repeats() -> None:
    template = "{{A}} | {{B}} | {{A}}"
    first = {
        "{{A}}": r"α {{A}} {{B}} \1 $1",
        "{{B}}": "β {{B}} {{A}}",
    }
    reversed_order = dict(reversed(tuple(first.items())))
    expected = (
        r"α {{A}} {{B}} \1 $1"
        " | β {{B}} {{A}} | "
        r"α {{A}} {{B}} \1 $1"
    )

    assert substitute_prompt_placeholders(template, first) == expected
    assert substitute_prompt_placeholders(template, reversed_order) == expected


def test_review_renderer_preserves_all_payloads_as_opaque_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    template_path = tmp_path / "review.md"
    template_path.write_text(
        "ticket=[{{ORIGINAL_TICKET}}]\n"
        "baseline=[{{BASELINE_SHA}}]\n"
        "starting=[{{STARTING_BRANCH}}]\n"
        "current=[{{CURRENT_BRANCH}}]\n"
        "verification=[{{VERIFICATION_RESULTS}}]\n"
        "summary=[{{IMPLEMENTATION_SUMMARY}}]\n"
        "ticket-again=[{{ORIGINAL_TICKET}}]",
        encoding="utf-8",
    )
    monkeypatch.setattr(review_module, "_REVIEW_PROMPT_TEMPLATE", template_path)
    ticket = _opaque_payload("ticket", _REVIEW_TOKENS)
    verification = _opaque_payload("verification", _REVIEW_TOKENS)
    summary = _opaque_payload("summary", _REVIEW_TOKENS)

    rendered = review_module._render_review_prompt(
        ticket_text=ticket,
        run_record=SimpleNamespace(baseline_sha="abc123", starting_branch="main"),
        current_branch="feature/ordinary",
        verification_results=verification,
        implementation_summary=summary,
    )

    assert rendered == (
        "ticket=[" + ticket + "]\nbaseline=[abc123]\nstarting=[main]\n"
        "current=[feature/ordinary]\nverification=["
        + verification
        + "]\nsummary=["
        + summary
        + "]\nticket-again=["
        + ticket
        + "]"
    )


def test_correction_renderer_preserves_all_payloads_as_opaque_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    template_path = tmp_path / "correct.md"
    template_path.write_text(
        "context=[{{REPOSITORY_CONTEXT}}]\n"
        "original=[{{ORIGINAL_TICKET}}]\n"
        "correction=[{{CORRECTION_TICKET}}]\n"
        "context-again=[{{REPOSITORY_CONTEXT}}]",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        corrections_module,
        "_CORRECTION_PROMPT_TEMPLATE",
        template_path,
    )
    original = _opaque_payload("original", _CORRECTION_TOKENS)
    correction = _opaque_payload("correction", _CORRECTION_TOKENS)
    context = _opaque_payload("context", _CORRECTION_TOKENS)

    rendered = corrections_module.render_correction_prompt(
        original_ticket=original,
        correction_ticket=correction,
        repository_context=context,
    )

    assert rendered == (
        "context=["
        + context
        + "]\noriginal=["
        + original
        + "]\ncorrection=["
        + correction
        + "]\ncontext-again=["
        + context
        + "]"
    )


def test_implementation_renderer_retains_literal_tokens_in_ticket(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    template_path = tmp_path / "implement.md"
    template_path.write_text(
        "before\n{{SNAPSHOTTED_TICKET}}\nafter",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        implementation_module,
        "_IMPLEMENTATION_PROMPT_TEMPLATE",
        template_path,
    )
    ticket = _opaque_payload(
        "implementation ticket",
        ("{{SNAPSHOTTED_TICKET}}", *_ALL_STAGE_TOKENS),
    )

    assert implementation_module._render_implementation_prompt(ticket) == (
        "before\n" + ticket + "\nafter"
    )


@dataclass
class _ScriptedVerificationRunner:
    outcomes: list[tuple[int, str, str]]

    def run(self, command, *, timeout_seconds):
        del command, timeout_seconds
        if not self.outcomes:
            raise AssertionError("No scripted verification outcome remains.")
        returncode, stdout, stderr = self.outcomes.pop(0)
        return VerificationProcessResult(returncode, stdout, stderr)


class _RecordingWorkspaceExecutor:
    def __init__(self, inner: InMemoryAgentExecutor) -> None:
        self.inner = inner

    @property
    def capabilities(self):
        return self.inner.capabilities

    @property
    def requests(self) -> list[AgentExecutionRequest[TaskResult]]:
        return self.inner.requests

    def execute(self, request, *, on_invocation_start=None):
        def start() -> None:
            if on_invocation_start is not None:
                on_invocation_start()
            if request.task_kind is AgentTaskKind.IMPLEMENTATION:
                request.repository_path.joinpath(
                    "context-{{ORIGINAL_TICKET}}-{{CORRECTION_TICKET}}-"
                    "{{REPOSITORY_CONTEXT}}-雪.txt"
                ).write_text("implemented\n", encoding="utf-8")
            elif request.task_kind is AgentTaskKind.CORRECTION:
                request.repository_path.joinpath("corrected.txt").write_text(
                    "corrected\n",
                    encoding="utf-8",
                )

        return self.inner.execute(request, on_invocation_start=start)


def _recording_executor(implementation_summary: str) -> _RecordingWorkspaceExecutor:
    capabilities = required_execution_capabilities(
        RepositoryAccess.READ_ONLY
    ) | required_execution_capabilities(RepositoryAccess.WORKSPACE_WRITE)
    return _RecordingWorkspaceExecutor(
        InMemoryAgentExecutor(
            {
                AgentTaskKind.IMPLEMENTATION: ImplementationResult(
                    ImplementationStatus.COMPLETED,
                    implementation_summary,
                    (),
                    (),
                    (),
                ),
                AgentTaskKind.CORRECTION: ImplementationResult(
                    ImplementationStatus.COMPLETED,
                    "ordinary correction result",
                    (),
                    (),
                    (),
                ),
                AgentTaskKind.REVIEW: ReviewResult(
                    ReviewVerdict.PASS,
                    "ordinary review result",
                    (),
                ),
            },
            capabilities=capabilities,
            provider_id=ProviderId("codex-cli"),
        )
    )


def _run_recorded_lifecycle(
    tmp_path: Path,
    *,
    ticket_text: str,
    implementation_summary: str,
    verification_outcomes: list[tuple[int, str, str]],
):
    repository = create_git_repo(tmp_path / "target")
    config = make_config(repository)
    ticket_path = tmp_path / "TA-REVIEW-F06.md"
    ticket_path.write_bytes(ticket_text.encode("utf-8"))
    executor = _recording_executor(implementation_summary)
    result = run_ticket_lifecycle(
        config,
        ticket_path,
        runs_dir=tmp_path / "runs",
        verification_runner=_ScriptedVerificationRunner(verification_outcomes),
        **make_run_dependencies(config, agent_executor=executor),
        clock=TickingClock(),
    )
    return result, executor


def _persisted_prompt(
    run_dir: Path,
    execution: AgentExecution[TaskResult],
) -> str:
    reference = next(
        artifact
        for artifact in execution.artifacts
        if artifact.role is ArtifactRole.PROMPT
    )
    return (run_dir / reference.run_relative_path).read_text(encoding="utf-8")


@pytest.mark.skipif(GIT is None, reason="git executable is required")
def test_review_and_correction_stage_prompts_preserve_recorded_inputs(
    tmp_path: Path,
) -> None:
    ticket_text = _opaque_payload("snapshotted ticket", _ALL_STAGE_TOKENS)
    implementation_summary = _opaque_payload(
        "implementation summary",
        _REVIEW_TOKENS,
    )
    correction_evidence = _opaque_payload(
        "correction evidence",
        _CORRECTION_TOKENS,
    )
    review_verification = _opaque_payload(
        "review verification",
        _REVIEW_TOKENS,
    )
    result, executor = _run_recorded_lifecycle(
        tmp_path,
        ticket_text=ticket_text,
        implementation_summary=implementation_summary,
        verification_outcomes=[
            (0, "ordinary baseline verification\n", ""),
            (1, correction_evidence, ""),
            (0, review_verification, ""),
        ],
    )

    assert result.run_record.state is WorkflowState.READY_FOR_HUMAN
    assert (result.run_dir / "ticket.md").read_bytes() == ticket_text.encode("utf-8")
    requests = {request.task_kind: request for request in executor.requests}
    correction_request = requests[AgentTaskKind.CORRECTION]
    review_request = requests[AgentTaskKind.REVIEW]
    correction_prompt = correction_request.prompt
    review_prompt = review_request.prompt

    assert ticket_text in correction_prompt
    assert ticket_text in review_prompt
    assert implementation_summary in review_prompt
    correction_result = result.correction_results[0]
    assert correction_result.ticket_path is not None
    correction_ticket = correction_result.ticket_path.read_text(encoding="utf-8")
    assert correction_ticket in correction_prompt
    assert correction_evidence.rstrip() in correction_ticket

    repository_context = correction_prompt.split(
        "## Repository Context\n\n",
        1,
    )[1].split("\n\n## Original Ticket", 1)[0]
    assert (
        "context-{{ORIGINAL_TICKET}}-{{CORRECTION_TICKET}}-"
        "{{REPOSITORY_CONTEXT}}-雪.txt"
    ) in repository_context
    for token in _CORRECTION_TOKENS:
        assert token in repository_context

    verification_attempt = next(
        attempt
        for attempt in reversed(load_attempt_records(result.run_dir))
        if attempt.phase is AttemptPhase.VERIFYING
    )
    verification_text = read_verification_result_text(
        result.run_dir,
        verification_attempt,
        expected_statuses=frozenset({VerificationStatus.PASS}),
    )
    assert verification_text in review_prompt
    for token in _REVIEW_TOKENS:
        assert token in verification_text

    baseline_sha = result.run_record.baseline_sha
    starting_branch = result.run_record.starting_branch
    assert f"Baseline SHA: {baseline_sha}" in review_prompt
    assert f"Starting branch: {starting_branch}" in review_prompt
    assert f"Current branch: {starting_branch}" in review_prompt
    assert f"Baseline SHA: {baseline_sha}" in repository_context
    assert f"Starting branch: {starting_branch}" in repository_context
    assert f"Current branch: {starting_branch}" in repository_context

    review_execution = result.review_results[0].agent_execution
    correction_execution = correction_result.agent_execution
    assert review_execution is not None
    assert correction_execution is not None
    assert _persisted_prompt(result.run_dir, review_execution) == review_prompt
    assert _persisted_prompt(result.run_dir, correction_execution) == correction_prompt


@pytest.mark.skipif(GIT is None, reason="git executable is required")
@pytest.mark.parametrize("stage", ["review", "correction"])
def test_missing_stage_template_slot_stops_before_agent_invocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    ticket_text = _opaque_payload("ticket with decoy tokens", _ALL_STAGE_TOKENS)
    if stage == "review":
        original_template = review_module._REVIEW_PROMPT_TEMPLATE.read_text(
            encoding="utf-8"
        )
        missing_token = "{{BASELINE_SHA}}"
        missing_template = original_template.replace(missing_token, "missing baseline")
        template_path = tmp_path / "review-missing.md"
        template_path.write_text(missing_template, encoding="utf-8")
        monkeypatch.setattr(review_module, "_REVIEW_PROMPT_TEMPLATE", template_path)
        outcomes = [
            (0, "ordinary baseline verification\n", ""),
            (0, "ordinary review verification\n", ""),
        ]
    else:
        original_template = corrections_module._CORRECTION_PROMPT_TEMPLATE.read_text(
            encoding="utf-8"
        )
        missing_token = "{{CORRECTION_TICKET}}"
        missing_template = original_template.replace(
            missing_token, "missing correction"
        )
        template_path = tmp_path / "correction-missing.md"
        template_path.write_text(missing_template, encoding="utf-8")
        monkeypatch.setattr(
            corrections_module,
            "_CORRECTION_PROMPT_TEMPLATE",
            template_path,
        )
        outcomes = [
            (0, "ordinary baseline verification\n", ""),
            (1, f"failure includes decoy {missing_token}\n", ""),
        ]

    result, executor = _run_recorded_lifecycle(
        tmp_path,
        ticket_text=ticket_text,
        implementation_summary="ordinary implementation summary",
        verification_outcomes=outcomes,
    )

    assert result.run_record.state is WorkflowState.HUMAN_REQUIRED
    assert [request.task_kind for request in executor.requests] == [
        AgentTaskKind.IMPLEMENTATION
    ]
    if stage == "review":
        stage_result = result.review_results[0]
        assert stage_result.processing_error is not None
        assert missing_token in stage_result.processing_error
    else:
        stage_result = result.correction_results[0]
        assert missing_token in stage_result.controller_message
    assert stage_result.process_started is False
    assert not (stage_result.artifact_directory / "request.txt").exists()
