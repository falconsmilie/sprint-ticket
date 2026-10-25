"""Application-owned failure vocabulary for bound runtime identities."""


class EvidenceOwnershipLost(RuntimeError):
    """The bound run or attempt identity changed during an operation."""


__all__ = ["EvidenceOwnershipLost"]
