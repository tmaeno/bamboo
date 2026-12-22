"""What a statement of a def is shown to have written when it ran (designs 3.15.129 and 3.15.130): that it set the
attribute, and that it matched a row.  A statement that *may* write the attribute shows neither.

- ``surely_set``: the calls that set the attribute whichever of their texts they run.  Such a call hides what was
  written before it, so only an UPDATE or an INSERT that names a column of the attribute counts.  A SET list built from
  the columns an object changed may leave the attribute out, and so may one text of several.  A statement put aside to
  run later is not one either: it does not run where it stands.
- ``matched``: how the run of a statement before a place is shown to have matched a row wherever the place runs.  The
  place is the call of the attribute's recorder, and that the statement ran before it is PATH.alone's to say.

  - ``COUNTED``: every way from the statement to the place takes the side of a test on its row count that says so (the
    map's ``rows_shown``).
  - ``BY_IDENTITY``: the statement picks its row by the identity alone, in the very table the recorder copies the row
    from.  The history row R is there, so the row was there when the recorder copied it.  Say it was not there yet when
    the statement ran: then another transaction made it in between, and that commit has a history row of its own,
    before R and with the value it made.  R copies that same value, since the statement changed nothing, and begins no
    stay.  So this holds for an R that begins one (stays.Beginning), on the premise that the log records every commit,
    which Beginning names.  Of a row in another table the copy says nothing: the statement may match none there while
    the recorder copies what was written here before it.  Nor does a recorder that is handed the value.

  An INSERT that puts in one row or raises is a third way.  The statement's record does not say which INSERT that is,
  so it is not read here: such a statement is not shown.

Neither says which row.  That the statement took the asked one is not read yet."""

from __future__ import annotations

import re
from typing import Any, Collection, Iterable, Mapping, Optional, Protocol, Sequence

from bamboo.codemap.core.keys import SiteKey, StmtKey
from bamboo.codemap.core.view import FlowView
from bamboo.codemap.panda.view import rows_shown
from bamboo.codemap.sql.keys import ColumnKey, StatementKey

COUNTED, BY_IDENTITY = "the row count", "the identity alone"

#: the kinds of a Write that puts a value into a column it names
_SETS = frozenset({"update", "insert"})
_COMMENT = re.compile(r"/\*.*?\*/", re.S)


class CondLike(Protocol):
    """sql.statement.Cond: a node of a WHERE's tree."""

    @property
    def items(self) -> Sequence[Any]: ...
    @property
    def text(self) -> Any: ...
    @property
    def column(self) -> Optional[ColumnKey]: ...
    @property
    def op(self) -> str: ...
    @property
    def values(self) -> Sequence[Any]: ...


class StatementLike(Protocol):
    """sql.statement.Statement: one text a call runs, as panda.view.WritesReader.statements holds it."""

    @property
    def op(self) -> str: ...
    @property
    def text(self) -> str: ...
    @property
    def where(self) -> CondLike: ...
    @property
    def deferred(self) -> Any: ...
    @property
    def queued(self) -> Optional[str]: ...


class WriteLike(Protocol):
    """panda.writes.Write: one of writers_of's answer."""

    @property
    def kind(self) -> str: ...
    @property
    def role(self) -> Optional[str]: ...
    @property
    def columns(self) -> Sequence[Any]: ...
    @property
    def statement(self) -> Any: ...
    @property
    def if_changed(self) -> bool: ...


def surely_set(writes: Iterable[WriteLike], statements: Mapping[StatementKey, StatementLike],
               columns: Collection[ColumnKey]) -> frozenset[SiteKey]:
    """The calls every text of which sets one of *columns*, those the attribute lives in (SpecColumns.columns_of), in
    the run itself.  *writes*: writers_of the attribute; *statements*: every text of the corpus, a call's among them."""
    sets = {one.statement for one in writes
            if one.kind in _SETS and one.role is None and any(column in columns for column in one.columns)
            and one.statement is not None and not one.if_changed}  # fmt: skip
    texts: dict[SiteKey, list[bool]] = {}
    for key, one in statements.items():
        texts.setdefault(key.site, []).append(key in sets and one.deferred is None and one.queued is None)
    return frozenset(site for site, all_set in texts.items() if all(all_set))


def matched(view: FlowView, statement: StmtKey, place: StmtKey, texts: Sequence[StatementLike], *,
            copied_by: Optional[ColumnKey]) -> Optional[str]:
    """How *statement*, whose texts are *texts*, is shown to have matched a row wherever *place* runs after it (module
    docstring); None where it is not shown.  *copied_by*: the column that alone names a row of the table the recorder
    called at *place* copies the row from, by which it picks it; None where it is handed the value."""
    if rows_shown(view, [statement], place) is not None:
        return COUNTED
    if copied_by is not None and texts and all(_by_identity(one, copied_by) for one in texts):
        return BY_IDENTITY
    return None


def _by_identity(statement: StatementLike, identity: ColumnKey) -> bool:
    """Whether *statement* is an UPDATE whose whole WHERE is *identity*, a column of its table, equal to one bind.  The
    tree leaves out a part of the WHERE that a value of the code fills, so the condition has to be all the text has
    there."""
    if statement.op != "update" or statement.deferred is not None or statement.queued is not None:
        return False
    one = statement.where
    while one.items:
        one = one.items[0]
    if one.op != "=" or one.column != identity or one.text is None or [x.kind for x in one.values] != ["bind"]:
        return False
    before, after = (_COMMENT.sub(" ", part).split() for part in (statement.text[: one.text.start],
                                                                  statement.text[one.text.end :]))
    return bool(before) and before[-1].upper() == "WHERE" and not after
