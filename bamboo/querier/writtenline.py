"""BY WHAT WAS WRITTEN (designs "written-value", d3, and "any-column", d3): the statement that made a column say V, by the
lines the cursor's own print left.

The class every statement runs through may print, after a statement that may write a row of the class's tables, where it
was run from, how many rows it changed, the binds it was handed and the transaction it ran in; and at the transaction's
end, how that ended (panda.view.CursorPrints).  Each such line for the asked row is read as one write of the row's
column (laststate.RowWrite), and laststate says which of them may have made it say V.  Where they are all one
statement's, it is named.  This module only reads the lines, and knows of no column by its name.

**Since when** (:class:`Since`): the row surely said another value then, or was not yet made.  What ended before that, by
*skew*, is not looked at.

**What a line says of a write**, and what is not surely said is left open there:

- **Which statement** (:meth:`WrittenLines._statement_at`): the call that stands at the place the line names, or, where
  that is in a class that hands statements on, at the place above it.  One that is put aside runs elsewhere (runs_at).  A
  line for a place at which no statement with known tables stands is not read, and nothing is named.
- **What it set the column to.**  A bind called a status often holds the one the row had.  So the names of the binds shown
  say first which of the statement's texts ran, and the text says what it sets the column to: a bind, a written value, the
  database's clock, or what is not seen.  An INSERT that leaves the column out gives it the value the table gives.  A bind
  that the print leaves out where it is None says so by not being there.  Whether that is V is samevalue's to say.
  Where the code fills the column's name into the text, the map says which columns that may be: such a run may have set
  the column, and to no other value than one that a bind of a filled name had.
- **Which row**: by the bind that names it.  A statement of which no bind does (:attr:`WrittenLines.unsure`) may have
  changed any row.  Its lines are asked for by the place it stands at, and each may be of the asked one.
- **Whether it changed the row**: not where the count is none.  It is known to have only where the count is of one set
  of binds.
- **Whether it was committed**: by the line of the transaction's end, else that is not known.
- **From where a row came** that an INSERT puts in: the one table that the same transaction deleted it from, or that the
  INSERT selects from; or nowhere, where a sequence gives the id, or no line of the row is before it.

**When a missing line says something**: every statement whose text writes such a table surely writes a line.  And
for the case: the print's lines are all held for the time, and so are those it leaves where it
fails, of which there is none (they name no row, and are asked for by their text)."""

from __future__ import annotations

import datetime
import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from functools import cached_property
from typing import Any, Optional, Union

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.keys import SiteKey, StmtKey
from bamboo.codemap.core.view import CENSUS_ASSUMED
from bamboo.codemap.panda.view import CursorEnd, CursorPrint, named_binds
from bamboo.codemap.sql.keys import ColumnKey, TableKey
from bamboo.querier import laststate, ownwrite
from bamboo.querier.assumed import ALL_IS_PRINTED, END_LINES_TELL
from bamboo.querier.callerline import Place
from bamboo.querier.heldlines import Held, HeldLines
from bamboo.querier.laststate import RowWrite
from bamboo.querier.pinviews import PinViews
from bamboo.querier.place import PremisePair, printed_text
from bamboo.querier.samevalue import clock_gave, same
from bamboo.querier.stays import IN_ORDER
from bamboo.querier.targetholds import Wanted

NO_PRINT = "the cursor prints nothing of what it writes"
NOT_LISTED = "the statements that write the column are not every one"
NO_LINE_SURE = "a statement may write the column's row and leave no line"
UNREAD = "a line of the cursor's is not read"
FAILED = "the cursor failed to write a line"
NO_LINE = "no line may have written the value"
TWO = "the lines are more than one statement's"
RULED_OUT = "the one statement can write no such value"
NO_TABLE = "the table of the row is not known"
TOO_MANY = "the lines leave too many orders"
END_NOT_FOUND = "no line held says how the transaction of the write ended"
END_NOT_TOLD = "when and how the transaction of the write ended is not told"
#: that the cursor's class does no more than it is read to
RUNS_ONLY: PremisePair = ("runner-runs-only-sql", CENSUS_ASSUMED)
#: the words by which a transaction's end is told
_ENDED = {"commit": True, "rollback": False}
_BIND = re.compile(r":\w+")
#: an item of a SET whose column the code fills in, and one that sets it to a bind whose name is filled in too
_FILLED = re.compile(r"\w*\{\}[\w{}]*\s*=")
_FILLED_BIND = re.compile(r"\w*\{\}[\w{}]*\s*=\s*:\w*\{\}\w*\s*(?=[,\ue000\ue001]|WHERE\b|$)", re.IGNORECASE)
_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RETURNED = re.compile(r"\bRETURNING\s+(\w+)\s+INTO\s+(:\w+)\s*$", re.IGNORECASE)
_WRITES = frozenset({"insert", "update", "delete", "merge"})


@dataclass(frozen=True)
class Since:
    """A time by which the row said another value, or was not made, and what that *rests* on."""

    at: datetime.datetime
    rests: tuple[PremisePair, ...] = ()


@dataclass(frozen=True)
class Stood:
    """The time from a write's line to its transaction's *end*, during which the row was the transaction's; None where the
    end is not known, and then *open* says why."""

    start: datetime.datetime
    end: Optional[datetime.datetime]
    open: Optional[str] = None


@dataclass(frozen=True)
class Wrote:
    """*statement*: the one that wrote the value, by *lines* lines of its own; *rests*: what that rests on.  *spans*: of each
    line of its that may have written the value, but where it was rolled back."""

    statement: StmtKey
    lines: int
    rests: tuple[PremisePair, ...]
    spans: tuple[Stood, ...] = ()

    def at(self, first: datetime.datetime, last: datetime.datetime, skew: datetime.timedelta) -> Optional[Stood]:
        """The span of a write that a time between *first* and *last* by the database's clock may lie in, one whose end is
        known before others; None for none.  Two spans are never made one: what lies between them lies in none."""
        held = [one for one in self.spans if one.start - skew <= last and (one.end is None or first <= one.end + skew)]
        return min(held, key=lambda one: one.open is not None, default=None)


@dataclass(frozen=True)
class Unnamed:
    """The lines are read, and *why* they name no one statement; *may*: those that may have written the value, which
    whoever wrote it is one of."""

    why: str
    may: frozenset[StmtKey]


@dataclass(frozen=True)
class _Said:
    """What a text sets the column to: the *kind*, one of those below, with the *value* of a written one or the name of a
    bind; *may*: a run may leave the column as it is, as one that lacks the bind does."""

    kind: str
    value: object = None
    may: bool = False

    @property
    def open(self) -> bool:
        """Whether a run whose line is there may have left the column as it was."""
        return self.may and self.kind != BIND


BIND, WRITTEN, CLOCK, SEEN_NOT, SETS_NOT = "a bind", "written", "the database's clock", "not seen", "sets it not"
FILLED = "a bind of a filled name"


@dataclass(frozen=True)
class _Form:
    """One text of a statement by its binds: those it surely has (*needs*), those it names (*named*) and those it may have
    (*may*, None: any), and the bind that names the *row*, with what that *rests* on; what it does (*op*) to which
    *table*, None for one that is not of the column's; *sets*: what the column is set to; *takes*: the tables of the column's that an INSERT selects from; *lacks*:
    whether a bind that is None may be left out of its line."""

    op: str
    table: Optional[TableKey]
    needs: frozenset[str]
    named: frozenset[str]
    may: Optional[frozenset[str]]
    row: Optional[str]
    rests: tuple[PremisePair, ...]
    sets: _Said
    takes: frozenset[TableKey]
    lacks: bool

    def fits(self, shown: Collection[str], shows: Callable[[str], bool]) -> bool:
        """Whether a line with the binds *shown* may be of this text, by a print that *shows* binds so named."""
        needs = {self.row} & self.needs if self.lacks else self.needs
        return {one for one in needs if one and shows(one)} <= set(shown) and (self.may is None or set(shown) <= self.may)


@dataclass(frozen=True)
class _Line:
    """A line that is of a write to the asked row, or may be: when, by which statement, in which transaction (its machine's
    and its own name); what it did to which table, whether it surely changed the row, whether the value is the one
    asked about, and the tables its row was selected from."""

    at: datetime.datetime
    site: SiteKey
    transaction: Optional[tuple[str, str]]
    op: str
    table: TableKey
    sure: bool
    same: Optional[bool]
    takes: frozenset[TableKey]


@dataclass(frozen=True)
class _What:
    """What a line says by its *print* alone: the *binds* it shows, the *count* of rows, the call at the place it names
    (*site*, None where none is found) and the *transaction*'s name."""

    print: CursorPrint
    binds: Mapping[str, object]
    count: Optional[int]
    site: Optional[SiteKey]
    transaction: Optional[str]


class WrittenLines:
    """See the module docstring; one per attribute and pin."""

    def __init__(self, pin: PinViews, attribute: Any) -> None:
        self.pin = pin
        #: the columns the attribute lives in, and their tables
        self.columns = frozenset(pin.columns_of(attribute))
        self.tables = frozenset(column.table for column in self.columns)
        # the names of the columns that alone name a row of the class's tables
        keys = {table.identity[0].lower() for table in pin.tables if len(table.identity) == 1
                and table.rows_of == attribute.owner.qualname.rpartition(".")[2]}  # fmt: skip
        self.identity = frozenset(ColumnKey(TableKey(table.name), key) for table in self.tables for key in keys)
        writers = pin.writes.writers_of(attribute)
        self.listed: tuple[PremisePair, ...] = tuple(writers.statements_assumed)
        self._whole = bool(writers.statements_complete)
        self._written = {one.site for one in writers.writes if one.statement is not None and isinstance(one.site, SiteKey)}
        #: the texts that may write the column
        self._writing = {one.statement for one in writers.writes if one.statement is not None}
        self._texts: dict[SiteKey, list[Any]] = {}
        #: by the call that runs it, the calls whose statement it is: itself, or those put aside to run there
        self._runs: dict[SiteKey, set[SiteKey]] = {}
        if not pin.cursor_prints.prints:
            return
        for key, text in pin.writes.statements.items():
            self._texts.setdefault(key.site, []).append(text)
        ran = {one.site: one.runs_at for one in pin.writes.writes if one.statement is not None and one.runs_at is not None}
        for site in self._texts:
            self._runs.setdefault(ran.get(site) or site, set()).add(site)
        #: the calls that may write a row of the tables
        self._sites = frozenset(site for site, texts in self._texts.items() if any(
            one.op in _WRITES and self._target(one) in (None, *self.tables) for one in texts))  # fmt: skip

    # --- what the pin says ---

    @staticmethod
    def _target(text: Any) -> Optional[TableKey]:
        """The table *text* writes; None where that is not known."""
        found = {one.column.table for one in text.sets} or {one.table for one in text.tables[:1]}
        return next(iter(found)) if len(found) == 1 else None

    @cached_property
    def _forms(self) -> dict[SiteKey, tuple[_Form, ...]]:
        return {site: tuple(dict.fromkeys(self._form(site, one) for one in self._texts[site])) for site in self._sites}

    def _form(self, site: SiteKey, text: Any) -> _Form:
        written, whole = named_binds(text.text)
        named = frozenset(one.name for one in text.binds if f"{one.name}{{" not in text.text) | written  # not the start of a filled one
        optional = {str(said.value) for one in text.sets if one.may and (said := self._said(text, one)).kind == BIND}
        table = self._target(text)
        row, rests = self._row_of(text)
        may = None if not whole or text.unresolved else frozenset(one for one in (*named, *optional, row) if one is not None)
        sets = [one for one in text.sets if one.column in self.columns]
        if sets:
            said = self._said(text, sets[0]) if len(sets) == 1 else _Said(SEEN_NOT)
        elif text.key in self._writing:
            filled = len(_FILLED.findall(text.text))
            said = _Said(FILLED if filled and filled == len(_FILLED_BIND.findall(text.text)) else SEEN_NOT, may=True)
        else:
            said = _Said(SEEN_NOT if text.op in ("insert", "merge") else SETS_NOT)
        prints = self.pin.cursor_prints.of(self._run_at(site))
        return _Form(text.op, table if table in self.tables else None, frozenset(named - optional), frozenset(named), may, row, rests, said,
                     frozenset(one.table for one in text.tables if one.table in self.tables and one.table != table)
                     if text.op == "insert" else frozenset(), any(one.may_lack(text.text) for one in prints))  # fmt: skip

    def _run_at(self, site: SiteKey) -> SiteKey:
        return next(ran for ran, sites in self._runs.items() if site in sites)

    @staticmethod
    def _said(text: Any, item: Any) -> _Said:
        """What *item* of a SET or a VALUES sets its column to."""
        said = str(text.text[item.value.start:item.value.end]) if item.value is not None else ""
        if item.kind == "bind":
            return _Said(BIND, said, item.may) if _BIND.fullmatch(said) else _Said(SEEN_NOT, may=item.may)
        if item.kind == "literal" and text.text[:item.value.start].endswith("'"):  # its quotes are not of the value
            return _Said(WRITTEN, said.replace("''", "'"), item.may)
        if said.upper() == "NULL":
            return _Said(WRITTEN, None, item.may)
        if said.upper() == "CURRENT_DATE":
            return _Said(CLOCK, may=item.may)
        try:
            return _Said(WRITTEN, Decimal(said), item.may)
        except InvalidOperation:
            return _Said(SEEN_NOT, may=item.may)

    def _row_of(self, text: Any) -> tuple[Optional[str], tuple[PremisePair, ...]]:
        """The bind that names the one row *text* writes, and what that rests on."""
        if text.op == "insert":
            for one in text.sets:
                if one.column in self.identity and (said := self._said(text, one)).kind == BIND:
                    return str(said.value), ()
            got = _RETURNED.search(_COMMENT.sub(" ", text.text))
            columns = {column.column for column in self.identity}
            return (got.group(2), ()) if got is not None and got.group(1).lower() in columns else (None, ())
        picked = ownwrite.takes_by(text, self.identity, self.pin.whole_where)
        if picked is not None:
            return picked.bind, picked.rests
        rows = self.pin.asked_rows.of(text.key.site)
        by = [bind for column, bind in rows.columns if column in self.identity] if rows.whole and rows.unique else []
        return (by[0], tuple(rows.premises)) if len(by) == 1 else (None, ())

    @cached_property
    def _prints(self) -> dict[SiteKey, list[CursorPrint]]:
        found: dict[SiteKey, list[CursorPrint]] = {}
        for one in self.pin.cursor_prints.prints:
            found.setdefault(one.site, []).append(one)
        return found

    @cached_property
    def _ends(self) -> dict[SiteKey, CursorEnd]:
        return {one.site: one for one in self.pin.cursor_prints.ends}

    @cached_property
    def why(self) -> Optional[str]:
        """Why a write that left no line is not told from one that was not made; None where every one leaves a line."""
        if not self._prints:
            return NO_PRINT
        if not self._whole or not self._written <= self._sites or not self.columns:
            return NOT_LISTED
        silent = [site for site in self._sites for text in self._texts[site] if text.op in _WRITES
                  and self._target(text) in self.tables
                  and not any(one.surely_of(text.text) for one in self.pin.cursor_prints.of(self._run_at(site)))]  # fmt: skip
        return f"{NO_LINE_SURE}: {self._places(silent)}" if silent else None

    @staticmethod
    def _places(sites: Iterable[SiteKey]) -> str:
        return ", ".join(sorted({f"{one.span.module.path}:{one.span.line}" for one in sites}))

    @cached_property
    def unsure(self) -> frozenset[SiteKey]:
        """The statements that may write the column, or take its row away, and whose line does not name the row."""
        return frozenset(site for site, forms in self._forms.items() for form in forms if form.table is not None and (
            form.sets.kind != SETS_NOT or form.op == "delete") and (form.row is None or not any(
                one.shows(form.row) for one in self.pin.cursor_prints.of(self._run_at(site)))))  # fmt: skip

    @cached_property
    def _failures(self) -> frozenset[SiteKey]:
        return frozenset(site for one in self.pin.cursor_prints.prints for site in one.failed)

    # --- what is asked for ---

    def looked_for(self, cannot: Collection[SiteKey] = ()) -> tuple[Wanted, ...]:
        """The prints whose lines this reads, and the binds that name the row on them, with the places of the statements
        whose lines name none, but those that *cannot* write the value; none where none would be read."""
        if self.why is not None:
            return ()
        binds = tuple(sorted({one.row for forms in self._forms.values() for one in forms if one.row is not None}))
        places = self._place_texts(self.unsure - set(cannot))
        return (Wanted({}, dict.fromkeys(self._prints, binds), plain=self._failures,
                       texts=dict.fromkeys(self._prints, places) if places else {}),)  # fmt: skip

    def _place_texts(self, sites: Iterable[SiteKey]) -> tuple[str, ...]:
        """The texts by which a line names the place of each of *sites*."""
        found = set()
        for site in sites:
            span = self._run_at(site).span
            name = str(getattr(self.pin.flow.function_of(self.pin.flow.statement_of(span)), "qualname", "")).rpartition(".")[2]
            for line in range(span.line, (span.end_line or span.line) + 1):
                place = Place(span.module.path.rpartition("/")[2], line, name)
                found |= {text for print_, each in self._prints.items() for one in self.pin.logs.records.get(print_, ())
                          for hole in one.template.parts if isinstance(hole, E.Hole)
                          if (text := self.pin.caller_lines.as_shown(hole.value, each[0].frames, place)) is not None}  # fmt: skip
        return tuple(sorted(found))

    def ends_looked_for(self, lines: HeldLines, since: datetime.datetime) -> tuple[Wanted, ...]:
        """The lines that say how the transactions of the lines held from *since* on ended: what is asked for once these
        are had."""
        if self.why is not None or not self._ends:
            return ()
        names = {said.transaction for line in self._held(lines, since, self.unsure)
                 if (said := self._what_said(line)) is not None and said.transaction is not None}  # fmt: skip
        texts = {}
        for site, end in self._ends.items():
            (record, *more) = self.pin.logs.records[site]
            parts = list(record.template.parts)
            at = [n for n, one in enumerate(parts) if isinstance(one, E.Hole)][end.transaction]
            before = parts[at - 1].text if at and isinstance(parts[at - 1], E.Literal) else ""
            texts[site] = tuple(sorted(f"{before}{name}" for name in names))
        return (Wanted({}, {}, texts=texts),) if names else ()

    # --- what the lines say ---

    def of(self, value: Any, lines: HeldLines, since: Since, table: Optional[TableKey], until: datetime.datetime,
           skew: datetime.timedelta, cannot: Mapping[SiteKey, Sequence[PremisePair]],
           missing: Callable[[frozenset[SiteKey], datetime.datetime], tuple[Sequence[str], Sequence[PremisePair]]]
           ) -> Union[Wrote, Unnamed, str]:  # fmt: skip
        """Which statement made the asked row of *table* (None: not known which of the column's) say *value*, as it did at
        *until*; or why none is named, as Unnamed where the lines say so and as a text where they are not read.
        *cannot*: the statements that can write no such value, each with what that rests on.  *missing*: why a print's
        line may not be held up to a time, and what it rests on that every one is."""
        if self.why is not None:
            return self.why
        gaps, held = missing(frozenset(self._prints) | self._failures, until)
        if gaps:
            return gaps[0]
        start = since.at - skew
        if any(one.time is not None and one.time >= start for one in lines.standing(self._failures)):
            return FAILED
        rests: list[PremisePair] = [*since.rests, *self.listed, RUNS_ONLY, *held, *IN_ORDER]
        settings = any(one.settings for each in self._prints.values() for one in each)
        rests += [(ALL_IS_PRINTED, CENSUS_ASSUMED)] if settings else []
        open_ = self.unsure - set(cannot)
        rests += [pair for site in self.unsure & set(cannot) for pair in cannot[site]]
        found: list[_Line] = []
        before: dict[tuple[str, str], datetime.datetime] = {}
        for line in self._held(lines, datetime.datetime.min, open_):
            read = self._read(value, line, lines, before, skew, rests)
            if read is None:
                return UNREAD
            found += read
        ends = self._ended(lines)
        rests += [(END_LINES_TELL, CENSUS_ASSUMED)] if ends else []
        writes = [write for write in self._writes(found, ends) if write.end is None or write.end >= start]
        left = [laststate.left(writes, one, until, skew, True) for one in ([table] if table is not None else self.tables)]
        if any(one is None for one in left):
            return TOO_MANY
        sites = {site for one in left for site in one or () if isinstance(site, SiteKey)}
        if len(sites) != 1 or not sites.isdisjoint(cannot):
            return Unnamed(NO_LINE if not sites else TWO if len(sites) > 1 else RULED_OUT, frozenset(
                self.pin.flow.statement_of(one.span) for one in sites - set(cannot)))  # fmt: skip
        (site,) = sites
        its = [one for one in writes if one.by == site and one.same is not False]
        return Wrote(self.pin.flow.statement_of(site.span), len(its), tuple(dict.fromkeys(rests)), tuple(
            self._span(one, ends) for one in its if one.done is not False))  # fmt: skip

    @staticmethod
    def _span(one: RowWrite, ends: Mapping[Any, tuple[Optional[datetime.datetime], Optional[bool]]]) -> Stood:
        if one.transaction not in ends:
            return Stood(one.start, None, END_NOT_FOUND)
        end, done = ends[one.transaction]
        return Stood(one.start, end, END_NOT_TOLD if end is None or done is None else None)

    def _held(self, lines: HeldLines, since: datetime.datetime, open_: Collection[SiteKey]) -> list[Held]:
        """The lines of the cursor's from *since* on, in the order they were written: those that hold the row's id, and
        those without it of the statements *open_*."""
        found = [*lines.at(frozenset(self._prints))]
        for line in lines.beside(frozenset(self._prints)) if open_ else ():
            said = self._what_said(line)
            if said is None or said.site is None or not self._runs.get(said.site, set()).isdisjoint(open_):
                found.append(line)
        return sorted((one for one in found if one.record.time is not None and one.record.time >= since),
                      key=lambda one: (one.record.time, one.record.machine, one.record.file, one.record.offset))  # fmt: skip

    def _what_said(self, line: Held) -> Optional[_What]:
        """What *line* says, by its print alone; None where it cannot be read."""
        if len(line.sites) != 1 or len(line.placed) != 1 or line.sites.isdisjoint(self._prints):
            return None
        (placed,) = line.placed
        one = self._prints[placed.print.key.site][0]
        said = one.said(placed.template, placed.captures, placed.print.key)
        if said is None:
            return None
        site = self._statement_at(self.pin.caller_lines.places_said(replace(
            placed, template=said.template, captures=said.captures, sole=said.sole)), one.frames)
        return _What(one, said.binds, said.count, site, said.transaction)

    def _read(self, value: Any, line: Held, lines: HeldLines, before: dict[tuple[str, str], datetime.datetime],
              skew: datetime.timedelta, rests: list[PremisePair]) -> Optional[list[_Line]]:  # fmt: skip
        """What *line* says was written to the asked row: nothing where it surely was not, else one; None where it cannot be
        read.  What it rests on goes into *rests*, and when its transaction was seen into *before*."""
        said = self._what_said(line)
        if said is None or said.site is None:
            return None
        at = line.record.time
        assert at is not None
        transaction = None if said.transaction is None else (line.record.machine, said.transaction)
        earlier = before.get(transaction) if transaction is not None else None
        if transaction is not None:
            before[transaction] = at
        if said.count == 0:
            return []
        rests += line.removed
        told: list[Optional[_Line]] = []
        for site in sorted(self._runs.get(said.site, ()), key=str):
            for form in self._forms.get(site, ()):
                if form.op not in _WRITES or not form.fits(said.binds, said.print.shows):
                    continue
                row = self._asked(form, said.binds, lines)
                if row is False:
                    told.append(None)
                    continue
                if form.table is None:
                    if self._other_table(site):
                        told.append(None)
                        continue
                    return None
                if form.op == "merge":
                    return None
                rests += form.rests
                if self._leaves(form, said) and form.op != "delete":
                    told.append(None)
                    continue
                got = self._same(value, form, said, at, earlier, skew)
                sure = bool(row) and (form.op == "insert" or not form.sets.open) and said.count is not None and said.count > 0 and (form.op == "insert" or not said.print.many)
                told.append(_Line(at, site, transaction, form.op, form.table, sure, got, form.takes))
        if not told:
            # a statement that writes none of the tables is another row's; any other is none of the texts that are known
            return [] if self._runs.get(said.site) and self._runs[said.site].isdisjoint(self._sites) else None
        return self._one_of(told)

    @staticmethod
    def _leaves(form: _Form, said: _What) -> bool:
        """Whether a run of *form* that left such a line surely left the column as it was."""
        sets = form.sets
        return sets.kind == SETS_NOT or sets.may and sets.kind == BIND and not form.lacks and sets.value not in said.binds \
            and said.print.shows(str(sets.value))  # fmt: skip

    def _other_table(self, site: SiteKey) -> bool:
        """Whether every text of *site* that writes none of the column's tables is known to write another."""
        return all(self._target(one) is not None for one in self._texts[site])

    @staticmethod
    def _one_of(told: Sequence[Optional[_Line]]) -> Optional[list[_Line]]:
        """The one write that a line says, by what each text it may be of says; what they differ in is not known.  Of one
        to several tables it is one that may have been made, in each."""
        lines = [one for one in dict.fromkeys(told) if one is not None]
        if len({(one.site, one.op) for one in lines}) > 1:
            return None
        found = []
        for table in sorted({one.table for one in lines}, key=str):
            each = [one for one in lines if one.table == table]
            found.append(replace(each[0], sure=None not in told and len(each) == len(lines) and all(one.sure for one in each),
                                 same=each[0].same if len({one.same for one in each}) == 1 else None,
                                 takes=each[0].takes if len({one.takes for one in each}) == 1 else frozenset()))  # fmt: skip
        return found

    def _same(self, value: Any, form: _Form, said: _What, at: datetime.datetime, earlier: Optional[datetime.datetime],
              skew: datetime.timedelta) -> Optional[bool]:  # fmt: skip
        """Whether the line's write set the column to *value*."""
        sets = form.sets
        if sets.kind == WRITTEN:
            got = same(value, sets.value)
        elif sets.kind == CLOCK:
            got = clock_gave(value, at, earlier, skew)
        elif sets.kind == BIND and sets.value in said.binds:
            return same(value, said.binds[str(sets.value)])
        elif sets.kind == FILLED and said.print.shows_every:  # which of them is the column's is not told
            open_ = [one for name, one in said.binds.items() if name not in form.named]
            got = None if any(same(value, one) is not False for one in open_) else False
        elif sets.kind == BIND and form.lacks and said.print.shows(str(sets.value)):
            got = same(value, None)
        else:
            return None
        return None if sets.may and form.op == "insert" else got  # it may have left the column out

    def _asked(self, form: _Form, shown: Mapping[str, object], lines: HeldLines) -> Optional[bool]:
        """Whether the row a line of *form* names is the asked one, None where that is not read."""
        said = printed_text(shown.get(form.row)) if form.row is not None else None
        asked = {text for column in lines.identity if (laid := lines.laid.value(column)) is not None
                 and (text := printed_text(laid.value)) is not None}  # fmt: skip
        if said is None or len(asked) != 1 or not said.isdigit():
            return None
        return said in asked

    def _ended(self, lines: HeldLines) -> dict[tuple[str, str], tuple[Optional[datetime.datetime], Optional[bool]]]:
        """By a transaction's machine and name, when it ended and whether it was committed, by the lines that say so."""
        found: dict[tuple[str, str], tuple[Optional[datetime.datetime], Optional[bool]]] = {}
        sites = frozenset(self._ends)
        for line in [*lines.at(sites), *lines.beside(sites)] if sites else ():
            if len(line.placed) != 1:
                continue
            (placed,) = line.placed
            said = self._ends[placed.print.key.site].said(placed.captures, placed.sole, placed.print.key)
            if said is not None:
                at = line.record.machine, said[0]
                # two ends of one name: which is whose is not known
                found[at] = (None, None) if at in found else (line.record.time, _ENDED.get(said[1]))
        return found

    def _writes(self, found: Sequence[_Line],
                ends: Mapping[tuple[str, str], tuple[Optional[datetime.datetime], Optional[bool]]]) -> list[RowWrite]:  # fmt: skip
        """The lines *found*, in their order, as writes of the row (laststate), the DELETEs told by the INSERTs' source."""
        out = []
        nowhere: tuple[None, None] = (None, None)
        for number, one in enumerate(found):
            if one.op == "delete":
                continue
            end, done = ends.get(one.transaction, nowhere) if one.transaction is not None else nowhere
            out.append(RowWrite(one.site, one.table, one.at, end, done if one.sure or done is False else None, one.same,
                                one.transaction, one.op == "insert",
                                self._source(found, number) if one.op == "insert" else None))  # fmt: skip
        return out

    def _source(self, found: Sequence[_Line], number: int) -> Union[TableKey, str, None]:
        """From where the row came that the INSERT at *number* puts in (module docstring); None where that is not known."""
        one = found[number]
        gone = [other for other in found if other.op == "delete" and (
            other.transaction is None or one.transaction is None or other.transaction == one.transaction)]  # fmt: skip
        if one.takes:
            return next(iter(one.takes)) if len(one.takes) == 1 and {other.table for other in gone} <= one.takes else None
        if gone:
            return gone[0].table if len(gone) == 1 and gone[0].sure and gone[0].transaction == one.transaction \
                and one.transaction is not None else None  # fmt: skip
        born = one.table in self.pin.new_ids(one.site) or not any(other.op == "insert" for other in found[:number])
        return laststate.NEW if born else None

    def _statement_at(self, places: dict[int, Place], frames: int) -> Optional[SiteKey]:
        """The call by which the statement was handed to the cursor."""
        for up in range(frames, frames + 2):
            place = places.get(up)
            if place is None:
                return None
            if not self.pin.cursor_prints.hands_on(place.file, place.line):
                found = self._ran.get((place.file, place.line), set())
                return next(iter(found)) if len(found) == 1 else None
        return None

    @cached_property
    def _ran(self) -> dict[tuple[str, int], set[SiteKey]]:
        """The calls that run a statement, by the last name of their file and each line they stand on."""
        found: dict[tuple[str, int], set[SiteKey]] = {}
        for site in {*self.pin.statement_runs, *self._runs}:
            span = site.span
            for line in range(span.line, (span.end_line or span.line) + 1):
                found.setdefault((span.module.path.rpartition("/")[2], line), set()).add(site)
        return found
