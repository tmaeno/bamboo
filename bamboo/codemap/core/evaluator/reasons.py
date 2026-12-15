"""Verdict and Reason (spec 7.6, the results): what the evaluator answers, and why, leaf by leaf -- no words in it (the
reader renders them)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

from bamboo.codemap.core.expr import Expr
from bamboo.codemap.core.keys import AttributeKey, Binding

#: The rule names (spec 7.6's list; adding one is a spec change).  Point uses constant, env-value, env-call,
#: python-op, other-shape, not-known and raised.
RULES = frozenset(
    {
        "constant",
        "env-value",
        "env-call",
        "python-op",
        "sql-null-fails",
        "sql-is-null",
        "sql-in",
        "sql-compare",
        "clock-turn",
        "timeline-piece",
        "set-product",
        "set-bound",
        "rows-exists",
        "rows-forall",
        "assumed-not-written",
        "other-shape",
        "not-known",
        "raised",
    }
)


@dataclass(frozen=True, slots=True)
class Used:
    """One Env value a leaf read: its key (a binding, or an attribute by what declares it) and the reader's token,
    returned unread."""

    key: Union[Binding, AttributeKey]
    token: object


@dataclass(frozen=True, slots=True)
class Reason:
    """Why one leaf (an atom, by its key: 7.2.2) has its value.

    *missing*: the keys whose values were not known (the bindings of a Name; a Name no binding reaches is itself the
    key).  *shape*: what kept the value unknown besides the missing keys -- a form Point does not read (Other's ast
    type, a 7.2 node it leaves unknown, "Subscript" where asking for the container or index can decide it), a form it
    declines on known values ("declined: BinOp Mult (str, int)"), an error Python meets only if it reaches it ("raises
    if reached: TypeError"), or "bindings differ" (R469-R474; :mod:`.run` says when).  *detail*: the type of an inner
    error (rule ``raised``), certain on the known values."""

    leaf: Expr
    value: object  # True / False / UNKNOWN
    rule: str
    used: tuple[Used, ...] = ()
    missing: tuple[object, ...] = ()
    shape: Optional[str] = None
    detail: Optional[str] = None

    def __post_init__(self) -> None:
        if self.rule not in RULES:
            raise ValueError(f"not a rule name: {self.rule!r}")


@dataclass(frozen=True, slots=True)
class Verdict:
    """A test's value -- True, False or UNKNOWN -- with a Reason per leaf read."""

    value: object
    why: tuple[Reason, ...]
