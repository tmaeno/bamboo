"""The map's one evaluator (spec 7.6), over its own expressions (7.2, :mod:`bamboo.codemap.core.expr`).

7.6a1 (the map's design x13_cx/p226/design_76a.md draft 3, OK'd 2026-12-11; spec v0.35): the domain Point only, with
the mouths :func:`evaluate` and :func:`truth` (``atoms`` is :func:`bamboo.codemap.core.expr.atoms`); ``solve`` and
``decidable`` wait for their first reader (the design's amendment A2).  Set / Timeline / Rows are 7.6c.

- :mod:`.domains`: Point's value kinds -- settled values, a display's shape, NotNone, a Match -- and how each compares.
- :mod:`.reasons`: Verdict and Reason, the rule names.
- :mod:`.run`: the Env a reader fills, and the mouths.
"""

from bamboo.codemap.core.evaluator.domains import (
    MATCH,
    NOT_NONE,
    UNKNOWN,
    Shape,
    settled,
)
from bamboo.codemap.core.evaluator.reasons import RULES, Reason, Verdict
from bamboo.codemap.core.evaluator.run import NOT_KNOWN, Env, Known, evaluate, truth

__all__ = [
    "MATCH",
    "NOT_KNOWN",
    "NOT_NONE",
    "RULES",
    "UNKNOWN",
    "Env",
    "Known",
    "Reason",
    "Shape",
    "Verdict",
    "evaluate",
    "settled",
    "truth",
]
