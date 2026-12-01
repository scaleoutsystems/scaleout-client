"""Read settings from environment variables."""

import os
import warnings
from typing import Optional

_TRUE_VALUES = frozenset({"true", "1", "yes", "on"})
_FALSE_VALUES = frozenset({"false", "0", "no", "off"})


def env_bool(name: str, default: Optional[bool], *, strict: bool = True) -> Optional[bool]:
    """Read a boolean setting from the environment variable ``name``.

    The value is stripped and compared without regard to case. ``true``, ``1``,
    ``yes`` and ``on`` mean True; ``false``, ``0``, ``no`` and ``off`` mean False.
    An unset or empty variable gives ``default``.

    Any other value raises ``ValueError`` naming the variable. With ``strict=False``
    it instead warns and gives ``default``, for settings where failing to start is
    worse than running with the default.
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value == "":
        return default
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    message = f"{name}={raw!r} is not a boolean. Use one of true/1/yes/on or false/0/no/off."
    if strict:
        raise ValueError(message)
    warnings.warn(f"{message} Using the default ({default}).", stacklevel=2)
    return default
