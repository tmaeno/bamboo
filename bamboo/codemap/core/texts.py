"""Spec 7.4's SQL text Template (style ``sql``, v0.43; the map's design_76b.md 3.1 / 3.3): the parts a call's text is
assembled from along a chain of bindings, and the text as the SQL reading takes it.

- :class:`Literal` -- text the Python source wrote: the Span of the statement that wrote it (``at``; spec v0.43,
  today's ``Via.written``) and the statements of the run's own function that carried it to the run (``via``; a
  carrier in a callee is not one, as today's ``Build.via``).
- :class:`Hole` -- a value read at run time: its Expr where known, why it is a hole.  It matches any string.
- :class:`Repeat` -- the part a loop of unknown length appends to a text name it only appends to (today's
  ``sqleval.HoleAt`` with ``REPEATED``): one or more passes, each one of its alternatives; the passes less a final
  ``end``; joined by ``joiner`` when ``listed``.  Past ``MAX_TEMPLATES`` alternatives it holds none and matches any
  string.  Zero passes are not represented (``UNKNOWN_EMPTY`` False, spec v0.43).  With ``first`` (v0.43.2), the
  first pass is one of ``first`` and every later pass one of ``alternatives``.

:func:`reading` writes a template as today's ``sql.reading_text`` does: a hole ``{}``, a repeat part between
:data:`REPEAT_OPEN` and :data:`REPEAT_CLOSE` with each alternative once, run together or joined, less its end (with
``first``: its first alternative once, then each alternative once -- a parseable text of one pass sequence's form,
not necessarily one that runs, spec v0.43.2) -- with
each stretch's place (kind ``literal`` with its Span, ``hole`` with none; adjacent literals of one place and one set of
carriers one stretch, as today's runs of one way) and the run's statements that carried any stretch.  Core holds no PanDA name and imports no sql module: the two marks are sqltext's, equal by a test.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import NamedTuple, Optional, Union

from bamboo.codemap.core.expr import Expr
from bamboo.codemap.core.keys import Span, StmtKey

#: How a hole reads in a text (today's ``"{}"``).
HOLE = "{}"
#: Where a repeat part's passes open and close in a text (sqltext.REPEAT_OPEN / REPEAT_CLOSE).
REPEAT_OPEN = ""
REPEAT_CLOSE = ""


@dataclass(frozen=True, slots=True)
class Literal:
    """Text the source wrote, with the statement that wrote it (``at``) and the run's statements that carried it
    (``via``)."""

    text: str
    at: Span
    via: tuple[StmtKey, ...] = ()
    #: The name that put it into a name last (today's Via.name), None before any or after a callee's return: a
    #: statement putting it into the same name again carries nothing new (today's sqleval.carried).
    holder: Optional[str] = None


@dataclass(frozen=True, slots=True)
class Hole:
    """A value read at run time: its Expr where known (``value``), why (``why``), and the run's statements that
    carried it (``via``).  ``made``: a text operation made it (a join of items not known) -- it entered the text at
    that operation's statement and is carried from there, like text; otherwise a value not known at all, which
    enters where it is read."""

    value: Optional[Expr]
    why: str
    via: tuple[StmtKey, ...] = ()
    made: bool = False
    holder: Optional[str] = None


@dataclass(frozen=True, slots=True)
class Repeat:
    """The part a loop of unknown length appends (spec v0.43 7.4): one or more passes, each one of
    ``alternatives``, less a final ``end``; joined by ``joiner`` when ``listed``.  No alternatives: matches any
    string (past MAX_TEMPLATES).  ``first`` (v0.43.2, R1): where not empty, the first pass is one of these and the
    later passes are ``alternatives``' -- a loop that writes its separator on every pass but the first."""

    alternatives: tuple[tuple["Part", ...], ...]
    end: str = ""
    listed: bool = False
    joiner: Optional[str] = None
    via: tuple[StmtKey, ...] = ()
    holder: Optional[str] = None
    first: tuple[tuple["Part", ...], ...] = ()


Part = Union[Literal, Hole, Repeat]


@dataclass(frozen=True, slots=True)
class SqlTemplate:
    """A text a call may run (spec 7.4 style ``sql``; ``prefix`` empty)."""

    parts: tuple[Part, ...]

    @property
    def style(self) -> str:
        return "sql"


class Piece(NamedTuple):
    """One stretch of a reading: ``[start, end)``, its kind (``literal`` / ``hole``) and, for a literal, its Span."""

    start: int
    end: int
    kind: str
    span: Optional[Span]


class Reading(NamedTuple):
    """A template as the SQL reading takes it: the text, each stretch's place, and the run's statements that carried
    any stretch, in first-seen order."""

    text: str
    pieces: tuple[Piece, ...]
    via: tuple[StmtKey, ...]


def joined(*templates: SqlTemplate) -> SqlTemplate:
    """The templates' parts run together (``a + b``, ``a += b``)."""
    return SqlTemplate(tuple(part for one in templates for part in one.parts))


def carried(template: SqlTemplate, stmt: Optional[StmtKey], name: Optional[str] = None) -> SqlTemplate:
    """*template* put into the name *name* by *stmt* (a statement of the run's function, else None): each part not
    held by *name* already gets *stmt* among its carriers and *name* as its holder; a part *name* holds keeps its
    carriers (today's sqleval.carried: a piece whose Via names the same name is not carried again)."""
    return SqlTemplate(tuple(_carried(part, stmt, name) for part in template.parts))


def released(template: SqlTemplate) -> SqlTemplate:
    """*template* as a callee's return hands it back: held by no name (today's RETURNED way)."""
    return SqlTemplate(tuple(replace(part, holder=None) for part in template.parts))


def _carried(part: Part, stmt: Optional[StmtKey], name: Optional[str]) -> Part:
    if name is not None and part.holder == name:
        return part
    via = part.via if stmt is None or stmt in part.via else (*part.via, stmt)
    return replace(part, via=via, holder=name if name is not None else part.holder)


def reading(template: SqlTemplate) -> Reading:
    """*template* written as today's ``sql.reading_text`` writes a rendering (see the module)."""
    out: list[str] = []
    pieces: list[Piece] = []
    via: dict[StmtKey, None] = {}
    length = 0
    last_way: list = [None]  # the (place, carriers) of the literal piece written last, else None

    def put(text: str, kind: str, span: Optional[Span], way: Optional[tuple] = None) -> None:
        nonlocal length
        if not text:
            return
        if way is not None and last_way[0] == way and pieces and pieces[-1].end == length:
            # adjacent literals written at one place and carried by the same statements: one stretch (today's
            # sqleval.rendered joins runs of one way)
            pieces[-1] = pieces[-1]._replace(end=length + len(text))
        else:
            pieces.append(Piece(length, length + len(text), kind, span))
        last_way[0] = way
        out.append(text)
        length += len(text)

    def mark(text: str) -> None:
        nonlocal length
        last_way[0] = None
        out.append(text)
        length += len(text)

    def write(parts: tuple[Part, ...], carry: bool = True) -> None:
        nonlocal length
        for part in parts:
            if carry and not (isinstance(part, Literal) and not part.text):
                # a literal with no text puts no piece, so nothing carries it (today's: an empty write is no way)
                via.update(dict.fromkeys(part.via))
            if isinstance(part, Literal):
                put(part.text, "literal", part.at, (part.at, part.via))
            elif isinstance(part, Hole):
                put(HOLE, "hole", None)
            else:
                mark(REPEAT_OPEN)
                start = len(pieces)
                before = length
                # with `first`, one pass sequence's form: its first alternative, then each later one (v0.43.2)
                passes = (part.first[0], *part.alternatives) if part.first else part.alternatives
                for index, alternative in enumerate(passes):
                    if index and part.listed and part.joiner:
                        mark(part.joiner)
                    write(alternative, carry=False)  # the part's own carriers stand for its passes (today's way)
                if part.end:
                    _cut_end(out, pieces, part.end, before, start)
                    length = sum(len(one) for one in out)
                mark(REPEAT_CLOSE)

    write(template.parts)
    return Reading("".join(out), tuple(pieces), tuple(via))


def _cut_end(out: list[str], pieces: list[Piece], end: str, before: int, first: int) -> None:
    """Drop a final *end* from the passes written since offset *before* (sql._passes: the passes less their end),
    trimming the pieces it covered."""
    text = "".join(out)
    if not text[before:].endswith(end):
        return
    keep = len(text) - len(end)
    joined_text = text[:keep]
    out[:] = [joined_text]
    trimmed: list[Piece] = pieces[:first]
    for piece in pieces[first:]:
        if piece.start >= keep:
            continue
        trimmed.append(piece._replace(end=min(piece.end, keep)))
    pieces[:] = trimmed
