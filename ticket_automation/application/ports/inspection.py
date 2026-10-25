"""Application-owned inspection failure vocabulary."""


class InspectionIncomplete(RuntimeError):
    """A bounded physical inspection did not complete safely."""


__all__ = ["InspectionIncomplete"]
