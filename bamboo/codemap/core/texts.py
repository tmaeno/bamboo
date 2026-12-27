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

import itertools
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import NamedTuple, Optional, Union

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.expr import Expr
from bamboo.codemap.core.keys import Span, StmtKey

#: How a hole reads in a text (today's ``"{}"``).
HOLE = "{}"
#: Where a repeat part's passes open and close in a text (sqltext.REPEAT_OPEN / REPEAT_CLOSE).
REPEAT_OPEN = ""
REPEAT_CLOSE = ""
#: How a part that can only be an SQL comment reads (:attr:`Literal.comment`): a mark of its own, never :data:`HOLE`, so
#: two readings that differ in it alone stay two.  The panda layer writes it out (renderedtexts).
COMMENT = "\ue002"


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
    #: Where the part is a value read at run time that can only be an SQL comment (Hooks.only_comment), the premises that
    #: rests on, and ``text`` is :data:`COMMENT`; None for text the source wrote.
    comment: Optional[tuple[str, ...]] = None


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
    """One stretch of a reading: ``[start, end)``, its kind (``literal`` / ``hole`` / ``comment``, a :data:`COMMENT`) and,
    for all but a hole, its Span."""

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
            if isinstance(part, Literal) and part.comment is not None:
                put(part.text, "comment", part.at)
            elif isinstance(part, Literal):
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


# --- spec 7.4's views on a log Template (M1 step 1; design 2.10 section 2) -----------------------------------------
#
# A print record's Template is core.expr's (style fstring / percent / format / concat), its ``prefix`` the logger's
# mark before the message and its ``suffix`` what the logger writes after it (7.4, v0.44.7).  The views read prefix,
# parts and suffix as one sequence, the line's message region: the part of a record's line after the line form's head
# (time, logger, level), which the caller cuts.


@dataclass(frozen=True, slots=True)
class HoleKey:
    """One hole of one record (spec 7.4 v0.44, v0.44.7): *template* the print record's PrintKey or a mark's Span,
    *in_prefix* whether the hole is in the logger's prefix, *index* its place among the prefix's, the parts' or the
    suffix's holes, from 0, *in_suffix* whether it is in the logger's suffix (never with *in_prefix*)."""

    template: object
    in_prefix: bool
    index: int
    in_suffix: bool = False

    def __post_init__(self) -> None:
        if self.in_prefix and self.in_suffix:
            raise ValueError("a hole is in the prefix, the message or the suffix: one of them")


#: A hole's format that prints only an integer: ``%d`` / ``%i`` / ``%u`` with flags, a width and a precision, or a
#: format spec (f-string ``:spec``, ``.format``'s ``{field:spec}``) of type ``d`` with no grouping, a fill that is
#: absent or a blank, or zeros (a ``0`` fill or the ``0`` flag) only with ``=`` alignment or none (``{:d}``,
#: ``{:>5d}``, ``{:=+6d}``, ``{:06d}``).  Such a hole reads blanks, a sign, blanks or zeros and digits (``=`` puts the
#: padding between the sign and the digits); any other hole reads any text.  A grouping (``1,234``), a fill such as
#: ``*``, zeros aligned around the sign (``{:>06d}`` prints ``000-42``) and ``{:>5}`` (the value's type is not in the
#: format) read any text (R461; template_regex is tested against Python's own output over a grid of specs).
_PERCENT_INTEGER = re.compile(r"%[-+ 0#]*(?:\d+|\*)?(?:\.(?:\d+|\*))?[diu]")
_SPEC_REST = re.compile(r"(?P<sign>[-+ ])?#?(?P<zero>0)?\d*(?P<group>[,_])?d")
_INTEGER_HOLE = r"\s*[-+]?\s*\d+\s*"


#: Where a part of a print record's Template sits: the logger's prefix, the message, the logger's suffix.
PREFIX, MESSAGE, SUFFIX = "prefix", "message", "suffix"


def _sequence(template: E.Template) -> list[tuple[str, Union[E.Literal, E.Hole]]]:
    """*template*'s parts in the order a line holds them, each with its place: prefix, message, suffix."""
    return ([(PREFIX, one) for one in template.prefix] + [(MESSAGE, one) for one in template.parts]
            + [(SUFFIX, one) for one in template.suffix])  # fmt: skip


def hole_keys(template: E.Template, owner: object) -> dict[int, HoleKey]:
    """Each hole's HoleKey by its place in :func:`_sequence`: numbered within its place, from 0."""
    keys: dict[int, HoleKey] = {}
    counts = {PREFIX: 0, MESSAGE: 0, SUFFIX: 0}
    for i, (place, part) in enumerate(_sequence(template)):
        if isinstance(part, E.Hole):
            keys[i] = HoleKey(owner, place == PREFIX, counts[place], place == SUFFIX)
            counts[place] += 1
    return keys


def _integer(hole: E.Hole) -> bool:
    """Whether *hole*'s format prints only an integer: a %-format by its conversion, a ``{field:spec}`` or an
    f-string's ``:spec`` by the spec's type.  A conversion (``!r``) or a spec holding a hole is not read."""
    if hole.conversion is not None:
        return False
    spelled = hole.format
    if spelled.startswith("%"):
        return _PERCENT_INTEGER.fullmatch(spelled) is not None
    if spelled.startswith("{") and spelled.endswith("}"):
        inner = spelled[1:-1]
        if "!" in inner or ":" not in inner:
            return False
        spelled = ":" + inner.split(":", 1)[1]
    if not spelled.startswith(":") or "{" in spelled:
        return False
    return _spec_integer(spelled[1:])


def _spec_integer(spec: str) -> bool:
    """Whether a format spec prints only an integer that the integer hole reads: type ``d``, no grouping, a fill that
    is absent or a blank, and zeros only with ``=`` alignment or none."""
    fill, align, rest = None, None, spec
    if len(spec) >= 2 and spec[1] in "<>=^":
        fill, align, rest = spec[0], spec[1], spec[2:]
    elif spec[:1] in ("<", ">", "=", "^"):
        align, rest = spec[0], spec[1:]
    found = _SPEC_REST.fullmatch(rest)
    if found is None or found.group("group") is not None or fill not in (None, " ", "0"):
        return False
    zeros = fill == "0" or found.group("zero") is not None
    return not zeros or align in (None, "=")


def template_regex(template: E.Template) -> str:
    """A regular expression a record's message region matches whole (``re.fullmatch``, ``re.S``) where *template*
    can print it: each literal as written, each hole a group -- an integer-format hole blanks, a sign and digits, any
    other any text, the last hole greedy to the end (it takes a record's continuation lines, as today's capture does).
    A hole with *after* (LogWrapper's mark that may be "": R483 2) is optional with its after-text, the value grouped
    inside: ``(?:(.*?) )?`` -- nothing, or the value and the blank.
    Sound: a text the template prints always matches; a match need not be one it prints.  Two holes side by side split
    their text by the first way that matches (the usual ambiguity of adjacent holes): with the optional mark before a
    message that begins with a hole, ``abc 7 end`` reads as mark ``abc`` though a mark "" and a value ``abc 7`` print
    it too."""
    sequence = _sequence(template)
    last = max((i for i, (_, part) in enumerate(sequence) if isinstance(part, E.Hole)), default=-1)
    out = []
    for i, (_, part) in enumerate(sequence):
        if isinstance(part, E.Literal):
            out.append(re.escape(part.text))
            continue
        group = f"({_INTEGER_HOLE})" if _integer(part) else ("(.*)" if i == last else "(.*?)")
        out.append(group if part.after is None else f"(?:{group}{re.escape(part.after)})?")
    return "".join(out)


def literals(template: E.Template) -> list[str]:
    """*template*'s literal texts in order, prefix first, empty ones left out: the strings a search may look for."""
    return [part.text for _, part in _sequence(template) if isinstance(part, E.Literal) and part.text]


#: Unbounded: the patterns are bounded by the corpus's prints and fills (std15s: 31,854 patterns, 25.5 MiB compiled),
#: and a bound below that made a run recompile (4,096 against the querier's 8,050 after 80 records; R1242 2 / R1267 3).
@lru_cache(maxsize=None)
def _compiled(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.S)


def _ends(sequence: list[tuple[str, Union[E.Literal, E.Hole]]]) -> tuple[str, str]:
    """The literal text a fullmatch of the sequence's pattern starts with and ends with: the first and the last part's
    where it is a Literal, else "" (any)."""
    first = sequence[0][1] if sequence else None
    last = sequence[-1][1] if sequence else None
    return (first.text if isinstance(first, E.Literal) else "", last.text if isinstance(last, E.Literal) else "")


def _placed(texts: list[str], line: str, anchored: tuple[bool, bool], greedy: bool = False) -> Optional[list[int]]:
    """Where *texts* stand in *line* in order, each a literal of a pattern whose holes are any text, *anchored* saying
    whether the pattern begins / ends with the first / last of them (a fullmatch then holds it at 0 / at the end):
    lazy, each at its leftmost place -- ``str.find`` from the previous one's end; greedy, each at its rightmost --
    ``str.rfind`` before the next one's start, from the end backwards.  None where no fullmatch places them.  Placing
    a literal earlier leaves at least as much room for the rest, so the leftmost feasible place of each is its
    leftmost place once the rest fits, re's order for ``.*?``; greedy is the mirror (sole_holes' lattice)."""
    if not texts:
        return []
    if anchored[0] and not line.startswith(texts[0]):
        return None
    if anchored[1] and not line.endswith(texts[-1]):
        return None
    if anchored[0] and anchored[1] and len(texts) == 1:
        # one literal at both ends (a variant with no hole): the line must be that literal, not start and end with
        # two of its occurrences (the auditor's R1289)
        return [0] if line == texts[0] else None
    places = [0] * len(texts)
    if not greedy:
        at = 0
        for i, text in enumerate(texts):
            found = line.find(text, at)
            if found < 0:
                return None
            places[i] = found
            at = found + len(text)
        if anchored[1]:
            places[-1] = len(line) - len(texts[-1])  # at or after the leftmost place found: the rest still fits
        return places
    until = len(line)
    for i in range(len(texts) - 1, -1, -1):
        found = line.rfind(texts[i], 0, until)
        if found < 0:
            return None
        places[i] = found
        until = found
    if anchored[0]:
        if places[0] != 0 and (len(texts) == 1 or len(texts[0]) <= places[1]):
            places[0] = 0
        if places[0] != 0:
            return None
    return places


def _possible(texts: list[str], line: str, ends: tuple[str, str]) -> bool:
    """Whether *line* may fullmatch a pattern whose literals are *texts*, in order, starting and ending with *ends*
    (R1262 3, the auditor's R1267): the lazy chain of :func:`_placed` places every one (R1274 1: one walk for the
    pre-test and the placements).  A fullmatch places its literals in that order at increasing places, and the
    leftmost search from each previous end finds each no later, so this is False only where no fullmatch exists: a
    reader asks the regex only where it is True, with every answer the same (a line lacking a carried suffix's
    literal no longer backtracks through the line, R1249)."""
    if not (line.startswith(ends[0]) and line.endswith(ends[1])):
        return False
    return _placed(texts, line, (False, False)) is not None


def may_fit(template: E.Template, line: str) -> bool:
    """Whether *line* may fullmatch *template*'s regex: :func:`_possible` on its :func:`literals` (the walk
    template_regex writes them by) -- False only where template_regex cannot fullmatch the line, at the cost of one
    search per literal; True says nothing more (match decides).  Published for readers (the querier's 3.15.79: a
    removed print that cannot have printed the record rests on no premise)."""
    return _possible(literals(template), line, _ends(_sequence(template)))


# --- a log file's line form (spec 7.4 / v0.44 N6, built at v0.45.13; design_lineform d3, R1117 / R1118) -----------
#
# A record's line is a handler Formatter's output; its head (time, logger, level) comes before the message region the
# views above read.  The head's holes do not cut as free holes -- the time holds a blank, and the name and the level
# are padded with blanks --, so the form carries each hole's values and its own cut.

#: logging's level names; a number with no name prints ``Level <n>``.
LOG_LEVELS = ("CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG")
_LEVEL_NUMBER = re.compile(r"Level -?\d+")
#: The time forms a form may name, and what each reads: logging.Formatter's default (no datefmt).
TIME_FORMS = {"%Y-%m-%d %H:%M:%S,%03d": re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}")}


@dataclass(frozen=True, slots=True)
class LineForm:
    """A log file's line form: the handler Formatter's Template, the time's form (:data:`TIME_FORMS`), the level names
    the level hole reads (None: the hole is open -- any text that does not end in a blank), and the widths the name
    and the level are padded to.  The one shape built is logging.Formatter's ``"%(asctime)s %(name)-12s:
    %(levelname)-8s %(message)s"``: ``<time> <name, padded to 12>: <level, padded to 8> <message>``."""

    template: E.Template
    time_form: str
    levels: Optional[tuple[str, ...]]
    name_width: int = 12
    level_width: int = 8

    def __post_init__(self) -> None:
        if self.time_form not in TIME_FORMS:
            raise ValueError(f"no reading for the time form {self.time_form!r}")


class Cut(NamedTuple):
    """One split of a line by a :class:`LineForm`: the time's text, the logger's name, the level's name, the message."""

    time: str
    name: str
    level: str
    message: str


def cuts(form: LineForm, line: str) -> list[Cut]:
    """Every split of *line* *form* allows, in order of where the name ends, then where the level ends.

    The time is read at the start by its form, then a blank.  The name is any text at least the name width long
    (shorter names are padded with blanks; a name's own trailing blanks inside the padding are not told from it, and
    the name is read without them); it ends at a ``": "`` the level follows.  The level is one of the form's names, or
    ``Level <n>``, padded to the level width, then a blank; with the names None, any text that does not end in a blank,
    so the padding stays readable.  The message is the rest.

    One cut is the line's only split, and a reader may tie or group on it; several are each kept, none preferred -- a
    name or a message holding ``": <LEVEL> "`` makes several, and a reader that knows which loggers write the file
    narrows them by the name.  None: the line does not have the form.  A line that cuts says it has the form, not that
    it starts a record: a message holding ``\\n`` then text in the form makes such a line inside one record."""
    found = TIME_FORMS[form.time_form].match(line)
    if found is None or line[found.end() : found.end() + 1] != " ":
        return []
    time, rest = found.group(0), line[found.end() + 1 :]
    out: list[Cut] = []
    at = rest.find(": ")
    while at >= 0:
        padded = rest[:at]
        if len(padded) >= form.name_width:
            name = padded.rstrip(" ") if len(padded) == form.name_width else padded
            out.extend(Cut(time, name, level, message) for level, message in _levels(form, rest[at + 2 :]))
        at = rest.find(": ", at + 1)
    return out


def _levels(form: LineForm, after: str) -> list[tuple[str, str]]:
    """Each (level, message) *after* the name's ``": "`` splits into, in order of where the level ends."""
    found: list[tuple[str, str]] = []
    if form.levels is not None:
        number = _LEVEL_NUMBER.match(after)
        for level in (*form.levels, *((number.group(0),) if number else ())):
            token = level.ljust(form.level_width) + " "
            if after.startswith(token):
                found.append((level, after[len(token) :]))
        return sorted(found, key=lambda one: len(one[0].ljust(form.level_width)))
    for end in range(1, len(after)):
        level = after[:end]
        if level.endswith(" "):
            continue
        pad = max(0, form.level_width - len(level))
        if after[end : end + pad] == " " * pad and after[end + pad : end + pad + 1] == " ":
            found.append((level, after[end + pad + 1 :]))
    return found


def match(template: E.Template, line: str, owner: object) -> Optional[dict[HoleKey, str]]:
    """*line*'s message region read by *template*: each hole's text by its :class:`HoleKey` (*owner* the record's
    PrintKey or a mark's Span), or None where it does not match whole.  Prefix, parts and suffix holes are
    numbered apart, each from 0.  A hole with *after* gives its value without the after-text, and "" where the line
    has none (no mark): a reader strips nothing (R483 2).  Where two splits print the line the first one is read:
    :func:`sole_holes` says which captures are the line's only split, the ones a reader may tie or group on."""
    found = _compiled(template_regex(template)).fullmatch(line) if may_fit(template, line) else None
    if found is None:
        return None
    keys = list(hole_keys(template, owner).values())
    return dict(zip(keys, (one if one is not None else "" for one in found.groups()), strict=True))


def sole_holes(template: E.Template, line: str, owner: object) -> frozenset[HoleKey]:
    """The holes whose capture in *line* is the only one *template* allows (the querier's 2f8384d3, the auditor's
    R484; spec 7.4 v0.44.5): a reader ties a line to a row, or groups lines, only on these.  Empty where the line does
    not match.

    Shown, not guessed.  Every hole is read as any text: the splits that reading allows hold every split the holes
    allow (an integer hole's digits included).  For such holes the literals' placements form a lattice -- two splits'
    placements taken least by least, or greatest by greatest, place each literal where it occurs and in order, so they
    are splits too -- and the least (lazy) and the greatest (greedy) split bound every split: a hole both place at one
    span, every split places there.  So no line exists where lazy and greedy agree and another split differs, and no
    test can plant one; a brute force over every split of short lines checks it (tests).  An optional hole (*after*)
    is read in each of its two ways, absent and present (its after-text then a literal): it is sole only where every
    way that matches places it alike -- absent in all, or at one span in all -- and so is every other hole.  A hole
    not shown sole may still be (an integer hole the relaxation widens, a way that matches only in the relaxation)."""
    if not may_fit(template, line) or _compiled(template_regex(template)).fullmatch(line) is None:
        return frozenset()
    sequence = _sequence(template)
    optional = [i for i, (_, part) in enumerate(sequence) if isinstance(part, E.Hole) and part.after is not None]
    placed: dict[int, set] = {}
    for present in itertools.product((False, True), repeat=len(optional)):
        shown = dict(zip(optional, present, strict=True))
        tokens = _variant(sequence, shown)
        least = _hole_spans(tokens, line, greedy=False)
        if least is None:
            continue
        greatest = _hole_spans(tokens, line, greedy=True)
        assert greatest is not None  # one placing, two orders: a lazy placing has a greedy one
        for i in optional:
            if not shown[i]:
                placed.setdefault(i, set()).add("absent")
        for i, low in least.items():
            high = greatest[i]
            placed.setdefault(i, set()).add(low if low == high else ("loose", low, high))
    keys = hole_keys(template, owner)
    return frozenset(keys[i] for i, ways in placed.items() if len(ways) == 1 and not _loose(next(iter(ways))))


def _variant(sequence: list[tuple[str, Union[E.Literal, E.Hole]]], shown: dict[int, bool]) -> list[tuple[str, object]]:
    """One way of reading *sequence* with its optional holes shown or not: ("lit", text) for each non-empty literal
    and each shown hole's after-text, ("hole", i) for each shown hole, in line order -- the parts sole_holes' lazy and
    greedy readings place, every hole read as any text (an integer hole too: the relaxation its docstring states).
    Texts with no hole between them are one literal (a shown hole's after-text and the literal after it, two literals
    side by side): they stand together, so they are placed together."""
    tokens: list[tuple[str, object]] = []

    def literal(text: str) -> None:
        if tokens and tokens[-1][0] == "lit":
            tokens[-1] = ("lit", str(tokens[-1][1]) + text)
        else:
            tokens.append(("lit", text))

    for i, (_, part) in enumerate(sequence):
        if isinstance(part, E.Literal):
            if part.text:
                literal(part.text)
        elif shown.get(i, True):
            tokens.append(("hole", i))
            if part.after:
                literal(part.after)
    return tokens


def _hole_spans(tokens: list[tuple[str, object]], line: str, greedy: bool) -> Optional[dict[int, tuple[int, int]]]:
    """Each hole's span in *line* when *tokens* fullmatch it with every hole any text, lazily (each hole as short as
    the rest allows, left to right) or greedily (as long); None where they do not.  The literals stand where
    :func:`_placed` puts them; a hole spans the gap between its neighbours (0 / the end at the ends).  Holes side by
    side share one gap: lazily the first ones are empty at its start and the last takes it, greedily the first takes
    it and the rest are empty at its end -- what re does for ``(.*?)(.*?)`` and ``(.*)(.*)`` (R1273 1)."""
    texts = [str(value) for kind, value in tokens if kind == "lit"]
    anchored = (bool(tokens) and tokens[0][0] == "lit", bool(tokens) and tokens[-1][0] == "lit")
    places = _placed(texts, line, anchored, greedy)
    if places is None:
        return None
    spans: dict[int, tuple[int, int]] = {}
    run: list[int] = []  # the holes since the last literal
    start, literal = 0, 0
    for kind, value in [*tokens, ("end", None)]:
        if kind == "hole":
            run.append(value)  # type: ignore[arg-type]
            continue
        end = places[literal] if kind == "lit" else len(line)
        for k, i in enumerate(run):
            last = k == len(run) - 1
            if greedy:
                spans[i] = (start, end) if k == 0 else (end, end)
            else:
                spans[i] = (start, end) if last else (start, start)
        run = []
        if kind == "lit":
            start = places[literal] + len(str(value))
            literal += 1
    return spans


def _loose(way: object) -> bool:
    return isinstance(way, tuple) and len(way) == 3 and way[0] == "loose"


def may_overlap(first: E.Template, second: E.Template) -> Optional[bool]:
    """Whether some text matches both templates' regexes (spec 7.4 v0.44): True where one is shown -- both all literal
    and equal, or one all literal and matching the other's regex; False where the two are shown disjoint, only at an
    anchored end -- the literal text before the first hole (or after the last) differs where both have it, or an
    integer-format hole at an anchored end meets a literal character that is no digit, sign or blank there; None
    (unknown) otherwise: holes in the middle, formats not shown to be integer."""
    one, two = _sequence(first), _sequence(second)
    plain_one = all(isinstance(part, E.Literal) for _, part in one)
    plain_two = all(isinstance(part, E.Literal) for _, part in two)
    text_one = "".join(part.text for _, part in one if isinstance(part, E.Literal))
    text_two = "".join(part.text for _, part in two if isinstance(part, E.Literal))
    if plain_one and plain_two:
        return text_one == text_two
    if plain_one:
        return may_fit(second, text_one) and _compiled(template_regex(second)).fullmatch(text_one) is not None
    if plain_two:
        return may_fit(first, text_two) and _compiled(template_regex(first)).fullmatch(text_two) is not None
    head_one, head_two = _end(one, head=True), _end(two, head=True)
    size = min(len(head_one), len(head_two))
    if head_one[:size] != head_two[:size]:
        return False
    tail_one, tail_two = _end(one, head=False), _end(two, head=False)
    size = min(len(tail_one), len(tail_two))
    if size and tail_one[-size:] != tail_two[-size:]:
        return False
    for this, that_head, that_tail in ((one, head_two, tail_two), (two, head_one, tail_one)):
        first_part, last_part = this[0][1], this[-1][1]
        # an optional hole (after) may print nothing, so its digits may not stand at the end: not read
        if _fixed_integer(first_part) and that_head and that_head[0] not in _NUMERIC:
            return False
        if _fixed_integer(last_part) and that_tail and that_tail[-1] not in _DIGITS_BLANK:
            return False
    return None


def _fixed_integer(part: Union[E.Literal, E.Hole]) -> bool:
    return isinstance(part, E.Hole) and part.after is None and _integer(part)


_NUMERIC = frozenset("0123456789+- \t\n\r\f\v")
_DIGITS_BLANK = frozenset("0123456789 \t\n\r\f\v")


def _end(sequence: list[tuple[str, Union[E.Literal, E.Hole]]], head: bool) -> str:
    """The literal text before the first hole (*head*) or after the last."""
    parts = [part for _, part in sequence]
    if not head:
        parts = parts[::-1]
    out = []
    for part in parts:
        if isinstance(part, E.Hole):
            break
        out.append(part.text)
    return "".join(out if head else out[::-1])
