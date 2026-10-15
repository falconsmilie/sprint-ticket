"""Provider-neutral prompt template substitution."""

from __future__ import annotations

import re
from collections.abc import Mapping


def substitute_prompt_placeholders(
    template: str,
    replacements: Mapping[str, str],
) -> str:
    """Replace recognized placeholders once, only in the original template."""

    if not replacements:
        return template
    tokens = sorted(replacements, key=lambda token: (-len(token), token))
    pattern = re.compile("|".join(re.escape(token) for token in tokens))
    return pattern.sub(lambda match: replacements[match.group(0)], template)


__all__ = ["substitute_prompt_placeholders"]
