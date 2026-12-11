"""Point's value kinds and how each compares (spec 7.6 v0.35, Point's value kinds; the design's 3.2-3.3).

A value read through a binding decides only where it cannot change in place:

- a **settled** value: str, bytes, int, float, complex, bool, None, Ellipsis, and tuples and frozensets of them
  (931456d9);
- a display's **Shape** (a display handed through a binding, its items unread): a tuple's decides by its length --
  unequal to a container of another length, to a set, a dict, a string, a number or None; equal lengths undecided;
  in it nothing when it is empty -- and a list's or a set's decides nothing;
- **NOT_NONE** (the querier's "not None, nothing else"): a value that is no None -- ``is None`` False, ``is not None``
  True -- and nothing else (``is True`` / ``is False`` stay unknown: such a value may be either).

A **MATCH** is what ``re.search`` / ``re.match`` / ``re.fullmatch`` give where the pattern matches: a Match object --
true, none of the singletons, equal to no value Point reads (cause (ix): today's evaluator read it as True).  It is
not settled: no reader hands it today (an Env handing one would be read soundly: a Match is no singleton, and its
identity does not change).

A display written in the test itself is built fresh where the test runs, so it is read as its items: a list, a tuple,
a frozenset (each item settled).  ``is`` / ``is not`` decide only where one side is None, True, False or Ellipsis:
elsewhere identity is not a value's fact.  Everything else unknown: :data:`UNKNOWN`.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Any, Callable

#: The values a binding hands that decide: none can change in place.
_SCALARS = (str, bytes, int, float, complex, bool, type(None), type(Ellipsis))
#: The values ``is`` decides against: each is the one object of its value.
_SINGLETONS = (None, True, False, Ellipsis)


class _Unknown:
    def __repr__(self) -> str:
        return "UNKNOWN"

    def __bool__(self) -> bool:
        raise TypeError("an unknown value has no truth value")


#: What a value or a test is where what is known does not say.
UNKNOWN: Any = _Unknown()


class _NotNone:
    def __repr__(self) -> str:
        return "NOT_NONE"


#: A value known to be no None, and nothing else (v0.35).
NOT_NONE: Any = _NotNone()


class _Match:
    def __repr__(self) -> str:
        return "MATCH"


#: A regular expression's match: true, none of the singletons, equal to nothing Point reads (cause (ix)).
MATCH: Any = _Match()


@dataclass(frozen=True, slots=True)
class Shape:
    """A display a binding hands: its kind (``list`` / ``tuple`` / ``set``) and how many items it spells."""

    kind: str
    length: int


def settled(value: object) -> bool:
    """Whether *value* cannot change in place: a scalar, or a tuple / frozenset of settled values."""
    if isinstance(value, _SCALARS):
        return True
    if isinstance(value, (tuple, frozenset)):
        return all(settled(one) for one in value)
    return False


def point_value(value: object) -> object:
    """*value* as Point reads it: itself where it is settled, a Shape, NOT_NONE or MATCH; else UNKNOWN."""
    if value is NOT_NONE or value is MATCH or isinstance(value, Shape) or settled(value):
        return value
    return UNKNOWN


def same(one: object, other: object) -> bool:
    """Whether two values bindings give are one value: of one type and equal, items alike."""
    if type(one) is not type(other):
        return False
    if isinstance(one, (tuple, frozenset)):
        assert isinstance(other, (tuple, frozenset))
        if len(one) != len(other):
            return False
        if isinstance(one, tuple):
            return all(same(a, b) for a, b in zip(one, other, strict=True))
        return one == other and all(any(same(a, b) for b in other) for a in one)
    return one == other


def truthy(value: object) -> object:
    """True / False / UNKNOWN: Python's truth of *value* where its kind decides it."""
    if value is UNKNOWN or value is NOT_NONE:
        return UNKNOWN
    if value is MATCH:
        return True
    if isinstance(value, Shape):
        return value.length > 0 if value.kind == "tuple" else UNKNOWN
    try:
        return bool(value)
    except Exception:  # noqa: BLE001 -- an inner error is unknown (7.6's promise)
        return UNKNOWN


_PYTHON: dict[str, Callable[[Any, Any], Any]] = {
    "Eq": operator.eq,
    "NotEq": operator.ne,
    "Lt": operator.lt,
    "LtE": operator.le,
    "Gt": operator.gt,
    "GtE": operator.ge,
    "In": lambda a, b: a in b,
    "NotIn": lambda a, b: a not in b,
}


def compare(op: str, left: object, right: object) -> object:
    """``left op right`` (one pair of a comparison chain): True / False / UNKNOWN."""
    if left is UNKNOWN or right is UNKNOWN:
        return UNKNOWN
    if op in ("Is", "IsNot"):
        held = _identical(left, right)
        return held if held is UNKNOWN or op == "Is" else not held
    if op in ("In", "NotIn") and isinstance(right, (list, tuple, frozenset)):
        held = _member(left, right)  # item by item, so a Shape on the left compares as it does with each
        return held if held is UNKNOWN or op == "In" else not held
    if left is MATCH or right is MATCH:
        return UNKNOWN  # a Match equals, orders and holds nothing Point reads
    if isinstance(left, Shape) or isinstance(right, Shape) or left is NOT_NONE or right is NOT_NONE:
        return _with_shape(op, left, right)
    try:
        return _PYTHON[op](left, right)
    except Exception:  # noqa: BLE001
        return UNKNOWN


def _identical(left: object, right: object) -> object:
    """``left is right`` where one side is a singleton; UNKNOWN elsewhere (v0.35)."""
    if not any(left is one or right is one for one in _SINGLETONS):
        return UNKNOWN
    if isinstance(left, Shape) or isinstance(right, Shape) or left is MATCH or right is MATCH:
        return False  # a container, a Match: none of the singletons
    if left is NOT_NONE or right is NOT_NONE:
        # no None, nothing else (v0.35): it may be True, False or Ellipsis (the auditor's Q430 2)
        return False if left is None or right is None else UNKNOWN
    return left is right


def _member(item: object, items: tuple[object, ...] | list[object] | frozenset[object]) -> object:
    """``item in items`` for a display written in the test, by equality item by item (three-valued)."""
    pending = False
    for one in items:
        held = compare("Eq", item, one)
        if held is UNKNOWN:
            pending = True
        elif held:
            return True
    return UNKNOWN if pending else False


def _with_shape(op: str, left: object, right: object) -> object:
    """A comparison with a Shape or NOT_NONE on a side (``is`` handled before): what a tuple's length decides."""
    if op in ("Eq", "NotEq"):
        # the side holding a tuple Shape decides (a list Shape against a tuple Shape is False either way round)
        shape: object
        if isinstance(right, Shape) and right.kind == "tuple":
            shape, other = right, left
        else:
            shape, other = (left, right) if isinstance(left, Shape) else (right, left)
        if not isinstance(shape, Shape) or shape.kind != "tuple" or other is NOT_NONE:
            return UNKNOWN
        equal = _tuple_equal(shape, other)
        return equal if equal is UNKNOWN or op == "Eq" else not equal
    if op in ("In", "NotIn") and isinstance(right, Shape) and right.kind == "tuple" and right.length == 0:
        return op == "NotIn"  # nothing is in an empty tuple
    return UNKNOWN


def _tuple_equal(shape: Shape, other: object) -> object:
    """A tuple display's equality: unequal to a tuple of another length, and to anything not a tuple -- a list (a
    tuple never equals one; under (vii) a list in Point is a real list or a list's Shape), a set, a dict, a string, a
    number, None; a tuple of its length undecided (its items are not read)."""
    if isinstance(other, Shape):
        return False if other.kind != "tuple" or other.length != shape.length else UNKNOWN
    if isinstance(other, tuple):
        return False if len(other) != shape.length else UNKNOWN
    return False
