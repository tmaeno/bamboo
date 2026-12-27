"""BY WHAT WAS WRITTEN (design "written-value", d3): the statement that wrote V, by the lines the cursor's own print left.

The class every statement runs through may print, after a statement that may write the attribute, where it was run from,
how many rows it changed, and the binds that name the row and hold the value (panda.view.CursorPrints).  Then the write
that made V left such a line, whichever statement it was.  So of all these lines for the asked row since the row last
said another value, those that may have written V are looked at, and where they are all one statement's, it wrote V.
Nothing is asked of the order of the runs or of their commits: the write is among them, and they agree.

**Since when** (:class:`Since`): the row surely said another value then, or was not yet made.  Both ends allow *skew*.

**Which lines may have written V**: all but those that changed no row, and those that surely say another value, another
row, or a statement that does not write the attribute.  A line that cannot be read is none of these, and nothing is named.

- **Which statement** (:meth:`WrittenLines._statement_at`): the call that stands at the place the line names, or, where
  that is in a class that hands statements on, at the place above it.  One that is put aside runs elsewhere (runs_at).
- **What value.**  A bind called a status often holds the one the row had.  So the names of the binds shown say first which of
  the statement's texts ran, and the text says which bind it sets the attribute to.  Where the texts that may have run
  differ in that, or set it to anything but a bind, the value is not seen: the line may have written V.

**Where the lines are two statements' or more**, and the row surely said V when the history's row R that begins the stay
was made (*said_then*), and no line since R says or may say another value, the stay began by R and what came after wrote
V over itself, and only the lines up to R are looked at.  Not where a statement may leave no line, since it may have
written another.  A line within *skew* of R stands on both sides.

**When a missing line says something**: every text of a statement that writes the attribute surely writes such a line, and
shows the bind that names the row, so it is not missed by an ask for the row's id.  Of a statement that has a text of
which that is not known (:attr:`WrittenLines.unsure`) nothing is said by a missing line, and it has to be away for the case
by what else is known: it can write no such value, or its other prints say that it did not (*others*, bringer's).  And
for the case: the print's lines are all held for that time, and so are those it leaves where it
fails, of which there is none (they name no row, and are asked for by their text)."""

from __future__ import annotations

import datetime
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any, Optional, Union

from bamboo.codemap.core.keys import SiteKey, StmtKey
from bamboo.codemap.core.view import CENSUS_ASSUMED
from bamboo.codemap.panda.view import CursorPrint, named_binds
from bamboo.codemap.sql.keys import ColumnKey, TableKey
from bamboo.querier import ownwrite
from bamboo.querier.callerline import Place
from bamboo.querier.heldlines import Held, HeldLines
from bamboo.querier.pinviews import PinViews
from bamboo.querier.place import PremisePair, printed_text
from bamboo.querier.targetholds import Wanted

NO_PRINT = "the cursor prints nothing of what it writes"
NOT_LISTED = "the statements that write the column are not every one"
NO_LINE_SURE = "a statement may write the attribute and leave no line that names the row"
UNREAD = "a line of the cursor's is not read"
FAILED = "the cursor failed to write a line"
NO_LINE = "no line may have written the value"
TWO = "the lines are more than one statement's"
RULED_OUT = "the one statement can write no such value"
#: that the cursor's class does no more than it is read to
RUNS_ONLY: PremisePair = ("runner-runs-only-sql", CENSUS_ASSUMED)
_BIND = re.compile(r":\w+")
_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RETURNED = re.compile(r"\bRETURNING\s+(\w+)\s+INTO\s+(:\w+)\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class Since:
    """A time by which the row said another value, or was not made, and what that *rests* on."""

    at: datetime.datetime
    rests: tuple[PremisePair, ...] = ()


@dataclass(frozen=True)
class Wrote:
    """*statement*: the one that wrote the value, by *lines* lines of its own; *rests*: what that rests on; *at_first*:
    whether only the lines up to the stay's first row were looked at."""

    statement: StmtKey
    lines: int
    rests: tuple[PremisePair, ...]
    at_first: bool = False


@dataclass(frozen=True)
class Unnamed:
    """The lines are read, and *why* they name no one statement; *may*: those whose lines may have written the value, which
    whoever wrote it is one of."""

    why: str
    may: frozenset[StmtKey]


@dataclass(frozen=True)
class _Form:
    """One text of a statement by its binds: those it surely has (*needs*) and may have (*may*, None: any), the bind that
    names the *row* and what that *rests* on, and what it *sets* the attribute to: a bind, SEEN_NOT or SETS_NOT; *if_shown*:
    whether it sets it only where it has the bind."""

    needs: frozenset[str]
    may: Optional[frozenset[str]]
    row: Optional[str]
    rests: tuple[PremisePair, ...]
    sets: str
    if_shown: bool

    def fits(self, shown: Collection[str], shows: Callable[[str], bool]) -> bool:
        """Whether a line with the binds *shown* may be of this text, by a print that *shows* binds so named."""
        return {one for one in self.needs if shows(one)} <= set(shown) and (self.may is None or set(shown) <= self.may)

    def value_of(self, shown: Collection[str]) -> str:
        return SETS_NOT if self.if_shown and self.sets not in shown else self.sets


SEEN_NOT, SETS_NOT = "not seen", "sets it not"


@dataclass(frozen=True)
class _Line:
    """A line that may have written the attribute: when, by which statement, and the value's text (None: not seen)."""

    at: datetime.datetime
    site: SiteKey
    value: Optional[str]


class WrittenLines:
    """See the module docstring; one per attribute and pin."""

    def __init__(self, pin: PinViews, attribute: Any) -> None:
        self.pin = pin
        #: the columns the attribute lives in
        self.columns = frozenset(pin.columns_of(attribute))
        # the names of the columns that alone name a row of the class's tables
        keys = {table.identity[0].lower() for table in pin.tables if len(table.identity) == 1
                and table.rows_of == attribute.owner.qualname.rpartition(".")[2]}  # fmt: skip
        self.identity = frozenset(ColumnKey(TableKey(column.table.name), key) for column in self.columns for key in keys)
        writers = pin.writes.writers_of(attribute)
        self.listed: tuple[PremisePair, ...] = tuple(writers.statements_assumed)
        self._whole = bool(writers.statements_complete)
        #: by the call that runs it, the calls whose statement it is: itself, or those put aside to run there
        self._written: dict[SiteKey, set[SiteKey]] = {}
        for one in writers.writes:
            if one.statement is not None and isinstance(one.site, SiteKey):
                self._written.setdefault(one.runs_at or one.site, set()).add(one.site)
        self._sites = frozenset(site for each in self._written.values() for site in each)
        self._texts: dict[SiteKey, list[Any]] = {}
        for key, text in pin.writes.statements.items() if pin.cursor_prints.prints else ():
            if key.site in self._sites:
                self._texts.setdefault(key.site, []).append(text)
        self._forms = {site: tuple(dict.fromkeys(map(self._form, texts))) for site, texts in self._texts.items()}

    # --- what the pin says ---

    def _form(self, text: Any) -> _Form:
        written, whole = named_binds(text.text)
        named = frozenset(one.name for one in text.binds) | written
        sets = [one for one in text.sets if one.column in self.columns]
        optional = {self._bind(text, one) for one in text.sets if one.may} - {None}
        row, rests = self._row_of(text)
        value = SETS_NOT if not sets else self._bind(text, sets[0]) or SEEN_NOT if len(sets) == 1 else SEEN_NOT
        may = None if not whole or text.unresolved else frozenset(one for one in (*named, *optional, row) if one is not None)
        return _Form(frozenset(named - optional), may, row, rests, str(value), bool(sets) and any(one.may for one in sets))

    @staticmethod
    def _bind(text: Any, item: Any) -> Optional[str]:
        """The bind that *item* of a SET or a VALUES hands as it is."""
        said = str(text.text[item.value.start:item.value.end]) if item.kind == "bind" else ""
        return said if _BIND.fullmatch(said) else None

    def _row_of(self, text: Any) -> tuple[Optional[str], tuple[PremisePair, ...]]:
        """The bind that names the one row *text* writes, and what that rests on."""
        if text.op == "insert":
            for one in text.sets:
                if one.column in self.identity and (bind := self._bind(text, one)) is not None:
                    return bind, ()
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
    def why(self) -> Optional[str]:
        """Why a write that left no line is not told from one that was not made; None where every one leaves a line."""
        if not self._prints:
            return NO_PRINT
        return None if self._whole and set(self._texts) == self._sites else NOT_LISTED

    @cached_property
    def unsure(self) -> frozenset[SiteKey]:
        """The statements that may write the attribute and leave no line that names the row."""
        found = set()
        for ran, sites in self._written.items():
            prints = self.pin.cursor_prints.of(ran)
            for site, text in ((one, text) for one in sites for text in self._texts[one]):
                form = self._form(text)
                if form.sets == SETS_NOT:
                    continue
                if form.row is None or not any(one.shows(form.row) and one.surely_of(text.text) for one in prints):
                    found.add(site)
        return frozenset(found)

    @cached_property
    def _failures(self) -> frozenset[SiteKey]:
        return frozenset(site for one in self.pin.cursor_prints.prints for site in one.failed)

    def looked_for(self) -> tuple[Wanted, ...]:
        """The prints whose lines this reads, and the binds that name the row on them; none where none would be read."""
        if self.why is not None:
            return ()
        binds = tuple(sorted({one.row for forms in self._forms.values() for one in forms if one.row is not None}))
        return (Wanted({}, dict.fromkeys(self._prints, binds), plain=self._failures),)

    # --- what the lines say ---

    def of(self, value: Any, lines: HeldLines, since: Since, stay: tuple[datetime.datetime, Optional[Sequence[PremisePair]]],
           until: datetime.datetime, skew: datetime.timedelta, cannot: Mapping[SiteKey, Sequence[PremisePair]],
           missing: Callable[[frozenset[SiteKey], datetime.datetime], tuple[Sequence[str], Sequence[PremisePair]]],
           others: Optional[tuple[Collection[SiteKey], Sequence[PremisePair]]] = None) -> Union[Wrote, Unnamed, str]:  # fmt: skip
        """Which statement wrote *value*, that the asked row held at *until*; or why none is named, as Unnamed where the
        lines say so and as a text where they are not read.  *stay*: when R was made,
        and what it rests on that the row said the value then, None where it is not known to have.  *cannot*: the
        statements that can write no such value, each with what that rests on.  *others*: the statements that may have written
        it by what else is known, and what it rests on that no other did; None where that is not known.  *missing*: why a
        print's line may not be held up to a time, and what it rests on that every one is."""
        if self.why is not None:
            return self.why
        gaps, held = missing(frozenset(self._prints) | self._failures, until)
        if gaps:
            return gaps[0]
        start = since.at - skew
        if any(one.time is not None and one.time >= start for one in lines.standing(self._failures)):
            return FAILED
        found: list[_Line] = []
        rests: list[PremisePair] = [*since.rests, *self.listed, RUNS_ONLY, *held]
        open_ = self.unsure - set(cannot)
        rests += [pair for site in self.unsure & set(cannot) for pair in cannot[site]]
        if stops := open_ if others is None else open_ & set(others[0]):
            return f"{NO_LINE_SURE}: {', '.join(sorted(f'{one.span.module.path}:{one.span.line}' for one in stops))}"
        rests += others[1] if open_ and others is not None else ()
        for line in lines.at(frozenset(self._prints)):
            if line.record.time is None or line.record.time < start:
                continue
            read = self._read(line, lines, rests)
            if read is None:
                return UNREAD
            found += read
        wanted = printed_text(value)
        may = [one for one in found if one.value in (None, wanted)]
        first, said_then = stay
        at_first = False
        if len({one.site for one in may}) > 1 and said_then is not None and not self.unsure \
                and not any(one.value != wanted and one.at >= first - skew for one in found):  # fmt: skip
            may, at_first = [one for one in may if one.at <= first + skew], True
            rests += said_then
        sites = {one.site for one in may}
        if len(sites) != 1 or not sites.isdisjoint(cannot):
            return Unnamed(NO_LINE if not sites else TWO if len(sites) > 1 else RULED_OUT, frozenset(
                self.pin.flow.statement_of(one.span) for one in sites - set(cannot)))  # fmt: skip
        (site,) = sites
        return Wrote(self.pin.flow.statement_of(site.span), len(may), tuple(dict.fromkeys(rests)), at_first)

    def _read(self, line: Held, lines: HeldLines, rests: list[PremisePair]) -> Optional[list[_Line]]:
        """What *line* says was written to the asked row's attribute: nothing where it surely was not, else one; None where
        it cannot be read.  What it rests on goes into *rests*."""
        if len(line.sites) != 1 or len(line.placed) != 1:
            return None
        (placed,) = line.placed
        prints = self._prints[placed.print.key.site]
        one = prints[0]
        said = one.said(placed.template, placed.captures, placed.print.key)
        if said is None:
            return None
        if said.count == 0:
            return []
        shown = said.binds
        site = self._statement_at(self.pin.caller_lines.places_said(replace(
            placed, template=said.template, captures=said.captures, sole=said.sole)), one.frames)
        if site is None:
            return None
        if site not in self._written:
            return []  # the statements that write the attribute are every one
        rests += line.removed
        told: set[Optional[_Line]] = set()
        assert line.record.time is not None
        for written in self._written[site]:
            for form in self._forms[written]:
                if form.fits(shown, one.shows):
                    sets = form.value_of(shown)
                    if sets == SETS_NOT:
                        told.add(None)
                        continue
                    row = self._asked(form, shown, lines)
                    rests += form.rests
                    if row is None:
                        return None
                    told.add(_Line(line.record.time, written, printed_text(shown[sets]) if sets in shown else None) if row else None)
        if len(told) > 1 and len({one and one.site for one in told}) == 1:
            return [_Line(line.record.time, next(one.site for one in told if one is not None), None)]
        if len(told) != 1:
            return None
        (got,) = told
        return [] if got is None else [got]

    def _asked(self, form: _Form, shown: Mapping[str, object], lines: HeldLines) -> Optional[bool]:
        """Whether the row a line of *form* names is the asked one, None where that is not read."""
        said = printed_text(shown.get(form.row)) if form.row is not None else None
        asked = {text for column in lines.identity if (laid := lines.laid.value(column)) is not None
                 and (text := printed_text(laid.value)) is not None}  # fmt: skip
        if said is None or len(asked) != 1 or not said.isdigit():
            return None
        return said in asked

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
        for site in {*self.pin.statement_runs, *self._written}:
            span = site.span
            for line in range(span.line, (span.end_line or span.line) + 1):
                found.setdefault((span.module.path.rpartition("/")[2], line), set()).add(site)
        return found
