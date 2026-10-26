"""Application-owned values for bounded workspace inspection."""

from dataclasses import dataclass

DEFAULT_INSPECTION_TIMEOUT_SECONDS = 120
DEFAULT_INSPECTION_COMMAND_TIMEOUT_SECONDS = 30


@dataclass(frozen=True)
class InspectionPolicy:
    """Immutable limits supplied to a concrete workspace inspector."""

    timeout_seconds: int = DEFAULT_INSPECTION_TIMEOUT_SECONDS
    command_timeout_seconds: int = DEFAULT_INSPECTION_COMMAND_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        for name in ("timeout_seconds", "command_timeout_seconds"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"inspection.{name} must be a positive integer.")
        if self.command_timeout_seconds > self.timeout_seconds:
            raise ValueError(
                "inspection.command_timeout_seconds must not exceed "
                "inspection.timeout_seconds."
            )


class InspectionIncomplete(RuntimeError):
    """A bounded physical inspection did not complete safely."""


__all__ = [
    "DEFAULT_INSPECTION_COMMAND_TIMEOUT_SECONDS",
    "DEFAULT_INSPECTION_TIMEOUT_SECONDS",
    "InspectionIncomplete",
    "InspectionPolicy",
]
