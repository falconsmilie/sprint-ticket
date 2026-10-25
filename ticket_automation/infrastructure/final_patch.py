"""Filesystem adapter for final handoff patch capture."""

from __future__ import annotations

import hashlib

from ..application.ports.handoff import (
    FinalPatchCaptureRequest,
    FinalPatchReference,
)
from ..audit import diff_including_untracked
from ..git import GitRepository
from ..persistence import atomic_write_bytes
from ..run_ownership import RunOwnershipError


class FileSystemFinalPatchCapture:
    def capture(self, request: FinalPatchCaptureRequest) -> FinalPatchReference:
        repository = GitRepository(
            request.repository_path,
            budget=request.inspection_budget,
            policy=(
                None
                if request.inspection_budget is None
                else request.inspection_budget.policy
            ),
        )
        patch = diff_including_untracked(
            repository,
            request.baseline_sha,
            budget=request.inspection_budget,
        )
        if request.run_ownership is not None:
            run_dir = request.run_ownership.validate()
            destination = request.run_ownership.validate_descendant(request.destination)
            if destination.parent != run_dir:
                raise RunOwnershipError(
                    "Final patch destination does not match its configured run owner."
                )
        atomic_write_bytes(request.destination, patch)
        if request.run_ownership is not None:
            destination = request.run_ownership.validate_descendant(request.destination)
            persisted = request.run_ownership.read_descendant(
                destination, lambda source: source.read_bytes()
            )
        else:
            persisted = request.destination.read_bytes()
        if persisted != patch:
            raise OSError("Final patch changed during authoritative persistence.")
        return FinalPatchReference(
            path=request.destination,
            sha256=hashlib.sha256(persisted).hexdigest(),
            size_bytes=len(persisted),
        )


__all__ = ["FileSystemFinalPatchCapture"]
