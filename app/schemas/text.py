"""Text that a user typed. Characters nobody can see are removed, so none of it is blank."""

from typing import Annotated

from pydantic import BeforeValidator, StringConstraints

from app.guardrails.text import clean


def _visible(value: object) -> object:
    return clean(value, ()) if isinstance(value, str) else value


Name = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=120),
    BeforeValidator(_visible),  # last, so that the constraints see its result
]
Spoken = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=8000),
    BeforeValidator(_visible),
]
