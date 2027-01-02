"""What the database keeps of a value a thing holds, and back: what the thing may have held for a value to stand in its
row.  All of it is read from the Spec's class: the types of its columns, the lengths it cuts at, the columns that hold 0
for nothing, those kept in another table."""

from __future__ import annotations

import datetime
import functools
import math
import re
from typing import Any, NamedTuple, Optional

#: Any other value.
OPEN = object()


class Near(NamedTuple):
    """A number that the database would round to the row's: stands for all between it and that."""

    value: Any


class AsText(NamedTuple):
    """A text that reads as the number in the row; how it is written is not known."""

    value: Any


@functools.lru_cache(maxsize=None)
def types_of(spec: type) -> dict[str, Optional[str]]:
    """column -> the type its class declares, as a word"""
    found: dict[str, Optional[str]] = {}
    for base in reversed(spec.__mro__):
        declared = (
            base.__dict__.get("__annotations__")
            or getattr(base, "__annotations__", None)
            or {}
        )
        for name, said in declared.items():
            text = said if isinstance(said, str) else repr(said)
            word = re.search(r"\[(\w+)", text) or re.search(
                r"(int|str|float|datetime)", str(said)
            )
            found[name] = word[1] if word else None
    return found


@functools.lru_cache(maxsize=None)
def _nothing(spec: Any) -> tuple[Any, ...]:
    """What a column that holds nothing gives when it is read."""
    one = spec.__new__(spec)
    try:
        object.__setattr__(one, spec._attributes[0], None)
        return (getattr(one, spec._attributes[0]),)
    except Exception:
        return ("NULL", None)


def _of(spec: type, name: str) -> Any:
    return getattr(spec, name, None) or ()


def _kept(spec: type, column: str, value: Any) -> tuple[bool, Any]:
    """(whether it can be said, what the row holds)"""
    if column in _of(spec, "_suppAttrs"):
        return False, None
    if value is None or isinstance(value, str) and value == "NULL":
        return True, 0 if column in _of(spec, "_zeroAttrs") else None
    cuts, kind = _of(spec, "_limitLength"), types_of(spec).get(column)
    if isinstance(value, str) and column in cuts:
        value = value[: cuts[column]]
    if isinstance(value, str) and value == "":
        return True, None
    if kind == "int":
        try:
            number = float(value) if isinstance(value, (str, float)) else value
        except ValueError:
            return False, None
        if (
            type(number) not in (int, float, bool)
            or number != number
            or abs(number) == math.inf
        ):
            return False, None
        if isinstance(number, int):
            return True, int(number)
        return True, math.floor(abs(number) + 0.5) * (1 if number >= 0 else -1)
    if kind == "str" and (isinstance(value, str) or type(value) is int):
        return True, str(value)
    return False, None


def differs(spec: type, column: str, value: Any, shown: Any) -> bool:
    """Whether a thing that held *value* cannot be what put *shown* into the row."""
    if shown == "NULL":
        shown = None
    kind = types_of(spec).get(column)
    if kind == "float" and type(value) in (int, float) and type(shown) in (int, float):
        return bool(
            abs(value - shown) >= 1
        )  # how many digits are kept is not in the class
    known, kept = _kept(spec, column, value)
    if not known:
        return False
    if kept is None or shown is None:
        return (kept is None) != (shown is None)
    if kind == "int":
        try:
            return bool(
                (int(float(shown)) if isinstance(shown, str) else shown) != kept
            )
        except ValueError:
            return False
    return bool(str(shown) != kept)


def held(spec: type, column: str, shown: Any, level: int = 0) -> list[Any]:
    """All that the thing may have held where the row shows *shown*: values, :class:`Near`, :class:`AsText`, OPEN.

    level: what PanDA's code puts into the column: 2 whole numbers only, 1 numbers only, 0 not told.
    """
    if shown == "NULL":
        shown = None
    if column in _of(spec, "_suppAttrs"):
        return [OPEN]
    if shown is None:
        return [*_nothing(spec), ""]
    cuts = _of(spec, "_limitLength")
    if isinstance(shown, str):
        if column in cuts and len(shown) >= cuts[column]:
            return [OPEN]
        if re.fullmatch(r"-?\d{1,18}", shown) and str(int(shown)) == shown:
            return [shown, int(shown)]
        if re.fullmatch(r"-?\d*\.\d+(e[+-]?\d+)?", shown, re.I):
            return [shown, OPEN]
        return [shown]
    if type(shown) is int:
        found: list[Any] = [shown]
        if shown == 0 and column in _of(spec, "_zeroAttrs"):
            found += _nothing(spec)
        if level < 2:
            below = 0.5 if shown > 0 else 0.5 - 1e-9
            over = 0.5 if shown < 0 else 0.5 - 1e-9
            found += [Near(shown - below), Near(shown + over)]
        if level < 1:
            found.append(AsText(shown))
        if level < 2 and shown in (0, 1):
            found.append(bool(shown))
        return found
    if type(shown) is float:
        digits = len(repr(shown).split(".")[-1]) if "e" not in repr(shown) else 0
        half = 0.5 * 10**-digits
        return [shown, Near(shown - half), Near(shown + half), AsText(shown)]
    if isinstance(shown, datetime.datetime) and not shown.microsecond:
        return [shown, Near(shown + datetime.timedelta(microseconds=999999))]
    return [shown]
