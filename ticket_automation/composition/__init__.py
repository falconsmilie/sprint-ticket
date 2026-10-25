"""Application assembly and concrete adapter wiring."""

from .providers import (
    ProviderRegistration,
    prepare_agent_providers,
)
from .root import (
    prepare_production_agents,
    production_agent_executor_factory,
    production_evidence_store,
    production_final_patch_capture,
    production_handoff_evidence_store,
    production_verification_runner,
    production_workspace_inspector_factory,
)

__all__ = [
    "ProviderRegistration",
    "prepare_agent_providers",
    "prepare_production_agents",
    "production_agent_executor_factory",
    "production_evidence_store",
    "production_final_patch_capture",
    "production_handoff_evidence_store",
    "production_verification_runner",
    "production_workspace_inspector_factory",
]
