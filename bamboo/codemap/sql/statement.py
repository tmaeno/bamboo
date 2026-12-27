"""The statement record (spec 11.1 ``Statement``, 7.5): one text a call runs, read for what it asks of rows.

A :class:`Statement` is read from one text (:func:`read_statement`) by :mod:`bamboo.codemap.sql.text`; nothing here
looks at Python.  Where the text came from -- the stretches of Python source it was assembled from -- is handed in
(:class:`Piece`), as is the column-to-attribute reading (*subject_of*): the sql layer names no dialect and no PanDA
name.

- **Values are places in the text** (spec v0.25, v0.26): a pair's, a limit's and a condition leaf's value is a
  :class:`TextSpan` of :attr:`Statement.text` until Expr (7.2) is built.  A value the text does not name -- a hole, a
  subquery -- is ``None``.  What a bind is filled with is not here: it differs by the way the call is reached, and the
  per-call matching reads it (:mod:`bamboo.codemap.sql.view`).
  Nothing evaluated is here either (tmaeno's Q4 with the auditor's Q301 1, Q308 1): a value's kind, its place, its
  binds and a column it names, but not a clock's base and offset, which the reader reads off the value's place.
- **The WHERE is :attr:`Statement.where`, whole** (spec 11.1, 7.5; the auditor's Q308 2): an ``all`` of every term
  the rows' ``WHERE`` s ``AND`` together (:func:`bamboo.codemap.sql.text.conjoined_twins`), each a tree, and after them
  of what that reading leaves out (:func:`bamboo.codemap.sql.text.left_out`: a part the code fills, a join, ``ROWNUM``),
  each an entry whose text is empty and, where it reads as no comparison, a leaf ``other``.  :func:`reads_whole` says
  whether every part is read.  The pairs
  (:attr:`Statement.pairs`: the terms that compare a column with values) are leaves of it, each with its leaf's
  path (:attr:`Pair.leaf`, a :class:`~bamboo.codemap.sql.keys.CondKey`'s).  Today's ``conditions``, the entries
  ``selects`` does not say, is a call's field, and the per-call fold derives it (:mod:`bamboo.codemap.sql.view`).
- **Correlation** (11.1 ``correlated``) is a subquery's: it lives on each subquery's :class:`Rows`, and a top-level
  statement has none.
- **Subjects** are the column (:class:`~bamboo.codemap.sql.keys.ColumnKey`), and the attribute where *subject_of*
  places one: ``JobSpec.jobStatus`` rather than ``jobsactive4.jobstatus``.
"""

from __future__ import annotations

import functools
import re
import typing
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterator, Optional, Union

from bamboo.codemap.core import keys as core_keys
from bamboo.codemap.core.keys import AttributeKey, KeyFormError, ModuleTable, Span
from bamboo.codemap.sql import keys as sql_keys
from bamboo.codemap.sql import text as sqltext
from bamboo.codemap.sql.keys import ColumnKey, StatementKey, TableKey

#: A column, or the attribute the column holds.
Subject = Union[ColumnKey, AttributeKey]
#: The column-to-attribute reading the database's layer hands in: the attribute a column holds, or ``None``.
SubjectOf = Callable[[ColumnKey], Optional[AttributeKey]]

OPS = ("select", "insert", "update", "delete", "merge", "other")
PIECE_KINDS = ("literal", "hole")
NODES = ("any", "all", "compare", "equal", "unequal", "null", "not_null", "other")


@dataclass(frozen=True, slots=True)
class TextSpan:
    """A stretch of :attr:`Statement.text`: offsets from 0, *end* past the end (spec v0.26)."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise KeyFormError(f"not a text span: {self.start}-{self.end}")


@dataclass(frozen=True, slots=True)
class Piece:
    """Where a stretch of the text was written (spec 11.1 ``text_spans``): a literal of the Python source (*span*), or
    a hole the code fills; *span* ``None`` where the reading of the text does not say."""

    at: TextSpan
    kind: str
    span: Optional[Span] = None

    def __post_init__(self) -> None:
        if self.kind not in PIECE_KINDS:
            raise KeyFormError(f"not a piece kind: {self.kind!r}")


@dataclass(frozen=True, slots=True)
class UsedTable:
    """The *index*-th table the statement names (its :class:`~bamboo.codemap.sql.keys.TableUse`)."""

    index: int
    table: TableKey


@dataclass(frozen=True, slots=True)
class Pair:
    """A column compared with one value (spec 7.5 ``Pair``), as :class:`bamboo.codemap.sql.text.Term` reads it.

    *scope* is whose rows the comparison is about (``row``, ``consult``, ``negated``, ``picks``); *excluding* says the
    rows are those without the value; *verb* whose rows the term picks.  *bind* names the bind where the value is one.
    *value* ``None``: a value the text does not name -- today's ``subject={}``.  *term*: the term's place among
    the statement's terms (:func:`bamboo.codemap.sql.text.terms`), so the pairs of one term are read together.
    *leaf*: the path of the term's leaf in :attr:`Statement.where`, ``None`` where the WHERE's reading holds it in no
    leaf (a subquery's term, a term of a ``SET``)."""

    term: int
    subject: Subject
    column: ColumnKey
    verb: str
    scope: str
    excluding: bool
    decided: bool
    value: Optional[TextSpan] = None
    bind: Optional[str] = None
    leaf: Optional[tuple[int, ...]] = None


@dataclass(frozen=True, slots=True)
class Value:
    """One side a condition leaf compares its column with (:class:`bamboo.codemap.sql.text.Side`): its kind
    (``bind``, ``constant``, ``column``, ``clock``, ``other``), its place, the binds in it and a column it names.  A
    clock's base and offset are an evaluation of the place's text, and the reader's (Q4, Q308 1)."""

    kind: str
    at: Optional[TextSpan]
    binds: tuple[str, ...] = ()
    column: Optional[ColumnKey] = None


@dataclass(frozen=True, slots=True)
class Rows:
    """What a leaf asks of rows other than the statement's own, as its subquery says (:class:`sqltext.Rows`)."""

    op: str
    tables: tuple[TableKey, ...] = ()
    correlated: tuple[tuple[ColumnKey, ColumnKey], ...] = ()
    column: Optional[ColumnKey] = None
    selected: Optional[ColumnKey] = None
    tree: Optional["Cond"] = None


@dataclass(frozen=True, slots=True)
class Cond:
    """A node of the condition tree (spec 7.5 ``ConditionNode``); its key is the statement's and its child numbers
    (:class:`~bamboo.codemap.sql.keys.CondKey`)."""

    node: str
    items: tuple["Cond", ...] = ()
    text: Optional[TextSpan] = None
    subject: Optional[Subject] = None
    column: Optional[ColumnKey] = None
    op: str = ""
    values: tuple[Value, ...] = ()
    rows: Optional[Rows] = None
    entry: str = ""

    def __post_init__(self) -> None:
        if self.node not in NODES:
            raise KeyFormError(f"not a condition node: {self.node!r}")


@dataclass(frozen=True, slots=True)
class Limit:
    """How many rows come back at most (spec 7.5 ``Limit``): ``lt`` or ``le`` the value."""

    op: str
    value: Optional[TextSpan]


@dataclass(frozen=True, slots=True)
class SetItem:
    """A column a write sets (spec 11.1 ``sets``), and what with, as :class:`bamboo.codemap.sql.text.ColumnValue` reads
    it: ``bind``, ``literal``, ``column`` or ``expression``.  *may* (spec v0.45.3; M2 step 3, R760 2): the set stands
    in a repeated part of the text (between sqltext's REPEAT_OPEN and REPEAT_CLOSE: a loop of unknown length, the
    column-method census's changed columns), so a run may not write it; written to the record only where true."""

    subject: Subject
    column: ColumnKey
    kind: str
    value: Optional[TextSpan]
    may: bool = False


@dataclass(frozen=True, slots=True)
class Item:
    """An item of the select list, in order (spec v0.16 ``items``): a column, or what else it is."""

    kind: str
    column: Optional[ColumnKey] = None


@dataclass(frozen=True, slots=True)
class BindUse:
    """A bind the text names, where it first does."""

    name: str
    at: Optional[TextSpan]


@dataclass(frozen=True, slots=True)
class Deferred:
    """Where a statement is stored with its binds to run later (spec 11.1 v0.45, statements run later; M2 step 5):
    the mapping a put stores it in (``extracted_sqls``) and its key (``"job"``).  The run that runs it names the key in
    its ``runs_deferred`` (panda.bulktie)."""

    mapping: str
    key: str


@dataclass(frozen=True, slots=True)
class Statement:
    """One text a call runs (spec 11.1): its key, the text normalized, and what it reads."""

    key: StatementKey
    text: str
    text_spans: tuple[Piece, ...]
    op: str
    tables: tuple[UsedTable, ...]
    sets: tuple[SetItem, ...]
    items: Optional[tuple[Item, ...]]
    where: Cond
    pairs: tuple[Pair, ...]
    limits: tuple[Limit, ...]
    order_by: tuple[str, ...]
    for_update: bool
    binds: tuple[BindUse, ...]
    unresolved: tuple[str, ...]
    #: v0.45.11: where the statement is stored to run later (a deferred run's put); None for one run where it is.
    deferred: Optional[Deferred] = None
    #: M2b step 8 (panda.sqlqueue): the topic of the queue the statement is handed to, to run later at the topic's
    #: runner (``Write.runs_at``); "?" where the queue census opens the call; None for any other statement.
    queued: Optional[str] = None
    #: v0.45.57: the premises that reading the text's comments stands on (panda.tagvalues), in the keys' order: that a
    #: value the code puts in can only be a comment, or that what it fills inside one ends none.
    rests: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.op not in OPS:
            raise KeyFormError(f"not a statement op: {self.op!r}")


# --- reading ------------------------------------------------------------------------------------------------------


class _Text:
    """One statement's text, normalized (:func:`bamboo.codemap.sql.keys.normalized`: what the record holds and every
    reading here reads), and :func:`sqltext.plain` of it, whose offsets the term readings give."""

    def __init__(self, reading: str) -> None:
        self.text = sql_keys.normalized(reading)
        self.plain = sqltext.plain(self.text)
        self._regions = sqltext.repeated_parts(self.text)

    def span(self, start: int, end: int) -> Optional[TextSpan]:
        """The text's stretch at *start*..*end* of the plain text; a part a loop repeats, ``{}`` there, is whole."""
        if self.plain == self.text:
            return TextSpan(start, end)
        if end <= start:
            return None
        return TextSpan(self._at(start), self._at(end, end=True))

    def _at(self, offset: int, end: bool = False) -> int:
        shift = 0
        for a, b in self._regions:
            at = a - shift
            if offset < at or (end and offset == at):
                break
            if offset < at + 2 or (end and offset == at + 2):
                return b if end else a
            shift += b - a - 2
        return offset + shift

    def find(self, needle: str, within: Optional[tuple[int, int]] = None) -> Optional[TextSpan]:
        """Where *needle* is in the plain text as words of its own (``:hs06``, not in ``:hs06sec``), inside *within*
        where given, as a span of the text; with none given, the first place the text itself has it, a part a loop
        repeats (a SET's items) among them."""
        if not needle:
            return None
        lo, hi = within if within is not None else (0, len(self.plain))
        words = re.compile(_alone(re.escape(needle), needle))
        spot = words.search(self.plain, lo, hi)
        if spot is not None and within is None:
            spot = words.search(self.text)
            return TextSpan(*spot.span()) if spot is not None else None
        if spot is not None:
            return self.span(*spot.span())
        # The reading may spell a value as sqlglot renders it (``CURRENT_DATE - 3`` for ``CURRENT_DATE-3``): the
        # same tokens, other blanks and case.
        loose = re.compile(_loose(needle), re.IGNORECASE)
        found = loose.search(self.plain, lo, hi)
        return self.span(found.start(), found.end()) if found else None


def _loose(needle: str) -> str:
    """A pattern of *needle*'s words with any blanks between, as words of their own."""
    return _alone(r"\s*".join(re.escape(token) for token in needle.split()), needle)


def _alone(pattern: str, needle: str) -> str:
    """*pattern*, of *needle*, as no part of a longer word."""
    return (r"(?<!\w)" if needle[0].isalnum() else "") + pattern + (r"(?!\w)" if re.match(r"\w", needle[-1]) else "")


def _column(table: str, column: str) -> Optional[ColumnKey]:
    if not table or not column or table == "{}" or not re.fullmatch(r"[A-Za-z_$#][\w$#]*", table):
        return None
    try:
        return ColumnKey(TableKey(table.lower()), column.lower())
    except KeyFormError:
        return None


def _subject(column: ColumnKey, subject_of: SubjectOf) -> Subject:
    attribute = subject_of(column)
    return attribute if attribute is not None else column


def _op(reading: str, read: sqltext.Parsed) -> str:
    tree = read.tree
    if tree is not None:
        for kind, name in (
            (sqltext.exp.Merge, "merge"), (sqltext.exp.Insert, "insert"), (sqltext.exp.Update, "update"),
            (sqltext.exp.Delete, "delete"), (sqltext.exp.Query, "select"),
        ):  # fmt: skip
            if isinstance(tree, kind):
                return name
    if sqltext.merges(reading):
        return "merge"
    if sqltext.creates(reading):
        return "insert"
    if sqltext.updates(reading):
        return "update"
    if sqltext.deletes(reading):
        return "delete"
    head = reading.lstrip().split(None, 1)[0].lower() if reading.strip() else ""
    return "select" if head in ("select", "with") else "other"


def _value(side: sqltext.Side, text: _Text, within: Optional[tuple[int, int]]) -> Value:
    return Value(
        kind=side.kind,
        at=text.find(side.text, within),
        binds=side.binds,
        column=_column(side.table, side.column),
    )


def _cond(twin: sqltext.Twin, text: _Text, subject_of: SubjectOf, entry: str = "") -> Cond:
    if twin.test is None:
        return Cond(node=twin.node, items=tuple(_cond(one, text, subject_of) for one in twin.items), entry=entry)
    test = twin.test
    within = test.at  # where the reading took it: the same words may stand in the SET, or in another branch
    column = _column(test.table, test.column)
    return Cond(
        node=test.kind,
        text=text.span(*within) if within is not None else None,
        subject=_subject(column, subject_of) if column is not None else None,
        column=column,
        op=test.op,
        values=tuple(_value(side, text, within) for side in test.sides),
        rows=_rows(test.rows, text, subject_of) if test.rows is not None else None,
        entry=entry,
    )


def _rows(rows: sqltext.Rows, text: _Text, subject_of: SubjectOf) -> Rows:
    correlated = []
    for (inner_table, inner), (outer_table, outer) in rows.correlated:
        a, b = _column(inner_table, inner), _column(outer_table, outer)
        if a is not None and b is not None:
            correlated.append((a, b))
    return Rows(
        op=rows.op,
        tables=tuple(TableKey(one.lower()) for one in rows.tables if _column(one, "x") is not None),
        correlated=tuple(correlated),
        column=_column(*rows.column),
        selected=_column(*rows.selected),
        tree=(_with_left(_cond(rows.tree, text, subject_of), rows.left, text, subject_of)
              if rows.tree is not None else None),  # fmt: skip
    )


def _with_left(tree: Cond, left: tuple[sqltext.Twin, ...], text: _Text, subject_of: SubjectOf) -> Cond:
    """*tree* and what its clause asks beside it."""
    if not left:
        return tree
    kept = tree.items if tree.node == "all" else (tree,)
    return Cond(node="all", items=(*kept, *(_cond(one, text, subject_of) for one in left)))


def _pairs(
    reading: str, text: _Text, subject_of: SubjectOf
) -> tuple[tuple[Pair, ...], tuple[str, ...], dict[int, Optional[TextSpan]]]:
    """The pairs, the reading's stops, and each term's place in the text (its leaf is found by it)."""
    read = sqltext.terms(reading)
    spans = sqltext.term_spans(reading)
    found: list[Pair] = []
    places: dict[int, Optional[TextSpan]] = {}
    for index, (term, (start, end)) in enumerate(zip(read.terms, spans, strict=True)):
        column = _column(term.table, term.column)
        if column is None:
            continue
        subject = _subject(column, subject_of)
        within = (start, end)
        places[index] = text.span(start, end)
        values: list[tuple[Optional[TextSpan], Optional[str]]] = [
            (text.find(f"'{literal}'", within) or text.find(literal, within), None) for literal in term.literals
        ]
        values += [(text.find(bind, within), bind) for bind in term.binds]
        if term.undecided or not (term.literals or term.binds):
            values.append((None, None))
        found.extend(
            Pair(index, subject, column, term.verb, term.scope, term.excluding, term.decided, value=value, bind=bind)
            for value, bind in values
        )
    return tuple(found), read.unresolved, places


def _leaves(node: Cond, path: tuple[int, ...] = ()) -> Iterator[tuple[tuple[int, ...], Cond]]:
    if node.node in ("any", "all"):
        for index, item in enumerate(node.items):
            yield from _leaves(item, (*path, index))
    else:
        yield path, node


def _leaf_of(where: Cond, pair: Pair, place: Optional[TextSpan]) -> Optional[tuple[int, ...]]:
    """The path of the leaf of *where* that tests *pair*'s column where its term is written; else, for a term of the
    statement's own rows, of the leaf written there that names no column -- an ``other`` leaf, as ``x IN (SELECT ...)``
    reads.  A subquery's own term (``consult``, ``negated``) is in no leaf of where: its subquery's
    tree (:attr:`Rows.tree`) holds it."""
    if place is None:
        return None
    overlapping = [
        (path, leaf)
        for path, leaf in _leaves(where)
        if leaf.text is not None and leaf.text.start < place.end and place.start < leaf.text.end
    ]
    for path, leaf in overlapping:
        if leaf.column == pair.column:
            return path
    if pair.scope != "row":
        return None
    for path, leaf in overlapping:
        if leaf.column is None:
            return path
    return None


#: A part the code fills; not the schema's name before a table's (``{}.JEDI_Tasks``).
_FILLED = re.compile(r"\{\d*\}(?!\.)")


def reads_whole(statement: Statement) -> bool:
    """Whether :attr:`Statement.where` says all the statement asks of a row: every leaf reads as a comparison, or asks
    by a subquery that does, and no part of a leaf is one the code fills (``a={}`` may be filled with ``1 OR 1=1``).

    It says that nothing is left out, not what is asked: ``id=:id AND status=:old`` is whole.  A ``NOT`` is carried to
    the terms it stands before (:func:`bamboo.codemap.sql.text._test`): ``NOT status=:old`` is whole too, and
    ``NOT a LIKE :b`` is not, as ``a LIKE :b`` is not."""
    return all(_reads(leaf, statement.text) for _path, leaf in _leaves(statement.where))


def _reads(leaf: Cond, text: str) -> bool:
    if leaf.text is None:
        return False
    said = text[leaf.text.start : leaf.text.end]
    if _FILLED.search(said) or sqltext.REPEAT_OPEN in said:
        return False
    if leaf.node != "other":
        return True
    if leaf.rows is None or leaf.rows.tree is None or len(re.findall(r"(?i)\bselect\b", said)) != 1:
        return False  # a subquery of a subquery: its own rows are in no record
    return all(_reads(one, text) for _path, one in _leaves(leaf.rows.tree))


def filled_where(statement: Statement) -> bool:
    """Whether the ``WHERE`` has a part the code fills, a schema's name apart: a term false for a row is then not
    false of the statement.  ``AND`` binds tighter than ``OR``, and ``a=:a AND {}`` filled with ``b=1 OR c=2`` takes
    rows with another ``a``.

    What this and :func:`reads_whole` rest on where the text has a part filled at all (:func:`filled_at_all`), and
    nothing checks: it stays in its place -- a schema's name is a name, what a ``SET`` is given ends no ``SET``."""
    return where_is_filled(statement.text)


def where_is_filled(text: str) -> bool:
    """:func:`filled_where` of a Statement's *text*."""
    first = re.search(r"(?i)\bwhere\b", text)
    return first is not None and _FILLED.search(text, first.end()) is not None


def filled_at_all(statement: Statement) -> bool:
    """Whether the code fills any part of the text, a schema's name among them."""
    return re.search(r"\{\d*\}", statement.text) is not None


def entry_text(condition: sqltext.Condition) -> str:
    """One entry of ``conditions`` as the statement writes it: its branches joined by ``OR``, a branch of several
    terms parenthesised.  Where a run fills a bind (``@<line>``) is the per-call matching's to add."""
    parts = [" AND ".join(branch.terms) for branch in condition.branches]
    if len(parts) > 1:
        parts = [
            f"({part})" if len(branch.terms) > 1 else part
            for part, branch in zip(parts, condition.branches, strict=True)
        ]
    return " OR ".join(parts)


def _limits(reading: str, text: _Text) -> tuple[Limit, ...]:
    _orders, limits = sqltext.ordering(reading)
    found: list[Limit] = []
    for value, strict in limits:
        spot = re.search(rf"(?i)(rownum\s*(?:<=|<|=)\s*|fetch\s+first\s+|limit\s+)({re.escape(value)})", text.plain)
        found.append(Limit("lt" if strict else "le", text.span(spot.start(2), spot.end(2)) if spot else None))
    return tuple(found)


def filled(reading: str, subject_of: SubjectOf) -> tuple[str, tuple[UsedTable, ...], tuple[SetItem, ...]]:
    """The text, tables and sets of *reading* as :func:`read_statement` reads them, for a text its caller filled: a
    write whose text names its table by a hole, read as the filling parameter's default (panda.sqlwrites, R767 2).
    Run inside :func:`bamboo.codemap.sql.text.with_schema`, as every reading of a text is."""
    text = _Text(reading)
    return text.text, _tables(text.text), _sets(text.text, text, subject_of)


def _tables(reading: str) -> tuple[UsedTable, ...]:
    return tuple(
        UsedTable(index, TableKey(name.lower()))
        for index, name in enumerate(sqltext.tables_named(reading))
        if _column(name, "x") is not None
    )


def _sets(reading: str, text: _Text, subject_of: SubjectOf) -> tuple[SetItem, ...]:
    found: list[SetItem] = []
    repeated = _repeated(text.text)
    set_part = re.search(r"\bset\b(.*?)(\bwhere\b|$)", text.text, re.I | re.S) if repeated else None
    for write in sqltext.writes(reading):
        for name, value in write.columns.items():
            column = _column(write.table, name)
            if column is None:
                continue
            place = write.places.get(name)
            at = _value_at(reading, place, value.kind) if place is not None else text.find(value.text)
            may = False
            if repeated and set_part is not None:
                # an UPDATE's set is may where every `name =` of its SET part stands in a repeated part
                places = [set_part.start(1) + one.start() for one in
                          re.finditer(rf"(?<![\w]){re.escape(name)}\s*=", set_part.group(1), re.I)]  # fmt: skip
                may = bool(places) and all(any(lo <= place < hi for lo, hi in repeated) for place in places)
            elif repeated and at is not None:
                may = any(lo <= at.start < hi for lo, hi in repeated)
            found.append(SetItem(_subject(column, subject_of), column, value.kind, at, may))
    return tuple(found)


def _value_at(reading: str, place: tuple[int, int], kind: str) -> TextSpan:
    """The span of a value the reader read at *place*: of a quoted string, what the quotes hold."""
    start, end = place
    quoted = kind == "literal" and reading[start] == "'"
    return TextSpan(start + 1, end - 1) if quoted else TextSpan(start, end)


def _repeated(text: str) -> list[tuple[int, int]]:
    """The stretches of *text* inside a repeated part: each REPEAT_OPEN to its REPEAT_CLOSE (nested ones inside their
    outer one; an unmatched mark runs to the end)."""
    out: list[tuple[int, int]] = []
    depth, start = 0, 0
    for at, char in enumerate(text):
        if char == sqltext.REPEAT_OPEN:
            if depth == 0:
                start = at
            depth += 1
        elif char == sqltext.REPEAT_CLOSE and depth:
            depth -= 1
            if depth == 0:
                out.append((start, at))
    if depth:
        out.append((start, len(text)))
    return out


def _items(reading: str) -> Optional[tuple[Item, ...]]:
    items = sqltext.select_items(reading)
    if items is None:
        return None
    return tuple(Item(one.kind, _column(one.table, one.column)) for one in items)


def read_statement(
    key: StatementKey, reading: str, pieces: tuple[Piece, ...], subject_of: SubjectOf,
    written_of: Optional[SubjectOf] = None,
) -> Statement:
    """The statement *key* names, read off *reading* -- the text as the SQL reading takes it, normalized first: the
    record holds that text and every field is read off it -- with the pieces it was assembled from (spans of that
    text) and the column-to-attribute reading the database's layer hands in: *subject_of* for a column a condition
    tests, *written_of* for one a write sets (*subject_of* where None) -- a column may name a row of another table and
    hold no attribute of its own to write.  Run inside :func:`bamboo.codemap.sql.text.with_schema`, as every reading of
    a text is."""
    text = _Text(reading)
    reading = text.text
    read = sqltext.parsed(reading)
    found, unresolved, places = _pairs(reading, text, subject_of)
    entries = sqltext.conjoined(reading)
    twins = sqltext.conjoined_twins(reading)
    held = Cond(
        node="all",
        items=tuple(
            _cond(twin, text, subject_of, entry_text(entry)) for entry, twin in zip(entries, twins, strict=True)
        ),
    )
    where = _with_left(held, sqltext.left_out(reading), text, subject_of)
    pairs = tuple(replace(pair, leaf=_leaf_of(where, pair, places.get(pair.term))) for pair in found)
    _orders, _limits_read = sqltext.ordering(reading)
    return Statement(
        key=key,
        text=text.text,
        text_spans=pieces,
        op=_op(reading, read),
        tables=_tables(reading),
        sets=_sets(reading, text, written_of or subject_of),
        items=_items(reading),
        where=where,
        pairs=pairs,
        limits=_limits(reading, text),
        order_by=tuple(_orders),
        for_update=bool(re.search(r"(?i)\bfor\s+update\b", text.text)),
        binds=tuple(BindUse(name, text.find(name)) for name in sqltext.bind_keys(text.plain)),
        unresolved=unresolved,
    )


# --- JSON ---------------------------------------------------------------------------------------------------------

_RECORDS = (TextSpan, Piece, UsedTable, Pair, Value, Rows, Cond, Limit, SetItem, Item, BindUse, Deferred, Statement)
#: Fields added after a form was fixed: written only where they differ from their default, read as the default where
#: absent, so no record without them moves (SetItem.may, spec v0.45.3; Statement.deferred, v0.45.11;
#: Statement.queued, M2b step 8; Statement.rests, v0.45.57).
_ADDITIVE = {(SetItem, "may"), (Statement, "deferred"), (Statement, "queued"), (Statement, "rests")}
_CORE_KEYS = {Span: "Span", AttributeKey: "AttributeKey"}
_SQL_KEYS = {TableKey: "TableKey", ColumnKey: "ColumnKey", StatementKey: "StatementKey"}


def _encode(value: Any, table: Optional[ModuleTable]) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, tuple):
        return [_encode(one, table) for one in value]
    if type(value) in _CORE_KEYS:
        return core_keys.to_json(value, table)
    if type(value) in _SQL_KEYS:
        return sql_keys.to_json(value, table)
    if isinstance(value, _RECORDS):
        return {
            name: _encode(getattr(value, name), table)
            for name, spec in value.__dataclass_fields__.items()
            if (type(value), name) not in _ADDITIVE or getattr(value, name) != spec.default
        }
    raise KeyFormError(f"not a statement record part: {type(value).__name__}")


def statement_json(statement: Statement, table: Optional[ModuleTable] = None) -> dict[str, Any]:
    """*statement* as the dump writes it; a module as its number in *table* where one is given."""
    found = _encode(statement, table)
    assert isinstance(found, dict)
    return found


def _decode(value: Any, hint: Any, table: Optional[ModuleTable]) -> Any:
    origin = typing.get_origin(hint)
    if hint is Any:
        return value
    if origin is Union:
        options = [one for one in typing.get_args(hint) if one is not type(None)]
        if value is None:
            return None
        if len(options) == 1:
            return _decode(value, options[0], table)
        for option in options:
            try:
                return _decode(value, option, table)
            except KeyFormError:
                continue
        raise KeyFormError(f"no form of {hint} reads {value!r}")
    if origin is tuple:
        args = typing.get_args(hint)
        if not isinstance(value, list):
            raise KeyFormError(f"expected a list, got {type(value).__name__}")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_decode(one, args[0], table) for one in value)
        return tuple(_decode(one, arg, table) for one, arg in zip(value, args, strict=True))
    if hint in _CORE_KEYS:
        return core_keys.from_json(value, _CORE_KEYS[hint], table)  # type: ignore[arg-type]
    if hint in _SQL_KEYS:
        return sql_keys.from_json(value, _SQL_KEYS[hint], table)  # type: ignore[arg-type]
    if hint in _RECORDS:
        fields = hint.__dataclass_fields__
        if not isinstance(value, dict) or set(value) - set(fields) or any(
            name not in value and (hint, name) not in _ADDITIVE for name in fields
        ):
            raise KeyFormError(f"not a {hint.__name__}: {sorted(value) if isinstance(value, dict) else value!r}")
        hints = _hints(hint)
        return hint(**{name: _decode(value[name], hints[name], table) for name in fields if name in value})
    if hint in (str, int, float, bool):
        if not isinstance(value, hint) or (hint is int and isinstance(value, bool)):
            if not (hint is float and isinstance(value, int) and not isinstance(value, bool)):
                raise KeyFormError(f"expected {hint.__name__}, got {type(value).__name__}")
        return value
    raise KeyFormError(f"no reading of {hint}")


@functools.lru_cache(maxsize=None)
def _hints(record: type) -> dict[str, Any]:
    return typing.get_type_hints(record, globalns=globals())


def statement_from_json(value: Any, table: Optional[ModuleTable] = None) -> Statement:
    """The statement *value* writes.  Raises :class:`KeyFormError` on anything else."""
    found = _decode(value, Statement, table)
    assert isinstance(found, Statement)
    return found
