"""The small explicit production composition root."""

from __future__ import annotations

from types import MappingProxyType

from ..application.agent_execution import PersistedAgentExecutorFactory, ProviderId
from ..application.ports.evidence import GuardedEvidenceStore
from ..application.ports.handoff import FinalPatchCapture
from ..application.ports.handoff_evidence import HandoffEvidenceStore
from ..application.ports.verification import VerificationProcessRunner
from ..application.ports.workspace import WorkspaceInspectorFactory
from ..config import AppConfig
from ..infrastructure.evidence import FileSystemGuardedEvidenceStore
from ..infrastructure.final_patch import FileSystemFinalPatchCapture
from ..infrastructure.handoff_evidence import FileSystemHandoffEvidenceStore
from ..infrastructure.verification import SubprocessVerificationRunner
from ..infrastructure.workspace import GitWorkspaceInspectorFactory
from ..providers.codex_cli.composition import CodexCliProviderRegistration
from .providers import (
    PreparedAgentProviders,
    ProviderRegistration,
    RegisteredProviderExecutorFactory,
    prepare_agent_providers,
)


def production_provider_registry() -> MappingProxyType[
    ProviderId, ProviderRegistration
]:
    codex = CodexCliProviderRegistration()
    return MappingProxyType({codex.provider_id: codex})


def prepare_production_agents(config: AppConfig) -> PreparedAgentProviders:
    return prepare_agent_providers(
        config.agents,
        registry=production_provider_registry(),
        configuration_directory=config.configuration_directory,
    )


def production_agent_executor_factory() -> PersistedAgentExecutorFactory:
    return RegisteredProviderExecutorFactory(production_provider_registry())


def production_final_patch_capture() -> FinalPatchCapture:
    return FileSystemFinalPatchCapture()


def production_evidence_store() -> GuardedEvidenceStore:
    return FileSystemGuardedEvidenceStore()


def production_handoff_evidence_store() -> HandoffEvidenceStore:
    return FileSystemHandoffEvidenceStore()


def production_verification_runner() -> VerificationProcessRunner:
    return SubprocessVerificationRunner()


def production_workspace_inspector_factory() -> WorkspaceInspectorFactory:
    return GitWorkspaceInspectorFactory()


__all__ = [
    "prepare_production_agents",
    "production_agent_executor_factory",
    "production_evidence_store",
    "production_final_patch_capture",
    "production_handoff_evidence_store",
    "production_verification_runner",
    "production_workspace_inspector_factory",
]
