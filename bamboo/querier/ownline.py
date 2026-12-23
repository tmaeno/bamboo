"""What a line that shows the binds of a statement says of the run that printed it (design 3.15.141).

PanDA prints a statement with its binds beside many a run of it, ``tmpLog.debug(sqlU + sql + comment + str(varMap))``,
and the map says which prints do and reads a line of one (panda.view.BindPrints).

**Which print a line is of** (``not_of``).  One def often prints several statements in that one form, and a line of any
of them may stand at every such print.  The text in the line tells them apart: where all the runs whose binds a print
shows have every text read, and the line's is none of them, the line is not that print's.

**What it says** (``said``).  A line is an **own line** of a statement where it can be of the statement's prints alone,
and one of them reads it as one of the statement's texts.  It says:

- **the row** the run was to take: every row the printed statement changes has the identity equal to one bind
  (ownwrite.takes_by), and what the line shows for that bind is what a line shows for the asked row's id, or is not.
  A text that holds the id and more, ``" 7"``, may be the id to the database, and a value of another type is not read:
  neither says whose row;
- **the value** it was to give the attribute, as a line shows one; or that it was to leave the attribute as it is.  A
  value the line does not show (another column's, an expression's, the clock's) is not known;
- **the times** it was to give any column, as they were handed (owntime reads them).

It says what the run was handed.  That the statement ran, changed a row and was committed it does not say."""

from __future__ import annotations

import datetime
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

from bamboo.codemap.core.keys import DefKey, SiteKey
from bamboo.codemap.sql.keys import ColumnKey
from bamboo.querier import ownwrite
from bamboo.querier.logrecords import Record
from bamboo.querier.place import Placed, PremisePair, printed_text

if TYPE_CHECKING:
    from bamboo.querier.pinviews import PinViews


@dataclass(frozen=True)
class Said:
    """What an own line says (module docstring): the printed *statement*; whether the *row* is the asked one, None where
    it is not known; whether it *sets* the attribute, None where that is not known; the *value*'s text, None where it
    sets none or the line does not show it; the *times* it sets, by the column; and what whose row it is *rests* on."""

    statement: Any
    row: Optional[bool]
    sets: Optional[bool]
    value: Optional[str]
    times: tuple[tuple[ColumnKey, datetime.datetime], ...] = ()
    rests: tuple[PremisePair, ...] = ()


class OwnLines:
    """The lines of one pin's prints that show binds."""

    def __init__(self, pin: PinViews) -> None:
        self.pin = pin
        self._runs: Optional[dict[DefKey, list[SiteKey]]] = None
        self._shows: dict[DefKey, dict[SiteKey, list[Any]]] = {}

    def _shown_at(self, site: SiteKey) -> Sequence[Any]:
        """The BindPrints that say the print at *site* shows the binds of a run."""
        flow = self.pin.flow
        if self._runs is None:
            self._runs = {}
            for run in dict.fromkeys(key.site for key in self.pin.writes.statements):
                holder = flow.function_of(flow.statement_of(run.span))
                if holder is not None:
                    self._runs.setdefault(holder, []).append(run)
        def_ = flow.function_of(flow.statement_of(site.span))
        if def_ is None:
            return ()
        if def_ not in self._shows:
            found: dict[SiteKey, list[Any]] = {}
            for run in self._runs.get(def_, ()):
                for one in self.pin.bind_prints.of(run):
                    found.setdefault(one.print, []).append(one)
            self._shows[def_] = found
        return self._shows[def_].get(site, ())

    def _shown(self, one: Any, record: Record, placed: Placed) -> Any:
        """What *record* says as a line of *one*, a BindPrint of the print it is *placed* at; None where it does not read
        as one: the text the placement was made of, with the record's continuation lines."""
        site: Any = placed.print
        first = placed.cut[2] if placed.cut is not None else record.head
        return self.pin.bind_prints.read(one, site, "\n".join([first, *record.continuation]))

    def not_of(self, record: Record, placed: Placed) -> bool:
        """Whether *record* is surely no line of the print it is *placed* at, by the text it shows."""
        shows = self._shown_at(placed.print.key.site)
        read = [self._shown(one, record, placed) for one in shows]
        return bool(read) and all(one is not None and one.of == () for one in read)

    def said(self, record: Record, placed: Sequence[Placed], runs: Collection[SiteKey], identity: Collection[ColumnKey],
             laid: Any, columns: Collection[ColumnKey]) -> Optional[Said]:  # fmt: skip
        """What *record*, *placed* at every print it may come from, says as the own line of *runs*, the calls of one
        statement; None where it is not one.  *identity* and *laid*: the asked row's identity columns and their values;
        *columns*: the attribute's."""
        found: set[Said] = set()
        for one in placed:
            shows = self._shown_at(one.print.key.site)
            read = [(each.run, self._shown(each, record, one)) for each in shows]
            if any(shown is None or shown.of is None or (shown.of and run not in runs) for run, shown in read):
                return None
            mine = [shown for _run, shown in read if shown is not None and shown.of]
            if not mine:
                return None
            found |= {self._read(shown, identity, laid, columns) for shown in mine}
        return next(iter(found)) if len(found) == 1 else None

    def _read(self, shown: Any, identity: Collection[ColumnKey], laid: Any, columns: Collection[ColumnKey]) -> Said:
        row: Optional[bool] = None
        picked = ownwrite.takes_by(shown.statement, identity, self.pin.whole_where)
        if picked is not None:
            asked = laid.value(picked.column)
            mine = printed_text(asked.value) if asked is not None else None
            bound = shown.binds.get(picked.bind)
            told = printed_text(bound)
            if mine is not None and told is not None:
                row = True if mine == told else None if isinstance(bound, str) and mine in told else False
        values = {printed_text(value) for column, value in shown.written.items() if column in columns}
        times = tuple((column, value) for column, value in shown.written.items() if isinstance(value, datetime.datetime))
        rests = picked.rests if picked is not None else ()
        if any(column in columns for column in shown.computed) or len(values) > 1:
            return Said(shown.statement, row, True, None, times, rests)
        if values:
            return Said(shown.statement, row, True, next(iter(values)), times, rests)
        return Said(shown.statement, row, None if shown.unread else False, None, times, rests)
