"""A case's held log records, placed at the pin's prints and tied to the asked row (design 3.15.132, (c)).

``HeldLines`` reads the records the asks brought back (logrecords.read_records), cuts each by its file's line form, and
keeps those that hold the asked row's id and a time.  Each is placed once, when it is first asked for: at every print
of the pin whose text it may be.  A reader that looks for the lines of a few prints asks for those (``at``): a line is
then set against these prints alone first, and placed at every print only where one of them takes it.  Whether a print
takes a line is said of each print by itself, so none is lost.

**The id.**  A line is asked about only if what it printed, past its stamp, logger name and level, holds the id as
text.  That drops no line a tie would take: the tie compares what a hole printed with the id's text, whole, so a line
without that text ties to nothing (place.tie).
The converse does not hold.  A line with ``1234`` holds ``123`` and stays here, and the tie refuses it.  This is so
only while the tie compares by text; an id of a type no print's text is known for drops nothing.

A line left out says nothing of the row, and is not "another row's" either: the print it came from may name no row at
all.  So ``for_ran`` hands every such line that lies in time beside the others as one not placed, and no absence can be
read past it.  The same for a line kept that no print matches, or that stands at one of the prints looked for and at
another print besides.

**Until when.**  A round reads each log some minutes past the end of its asks' windows, so a line may be held that was
printed after the row was fetched, and would be of a run that the row does not know.  Where the reader says until when
its lines are to stand (*until*), those stamped later are left out as if no ask had brought them.

One record may be brought back by several asks.  It is read once, by its machine, file and offset; the copy that is not
cut short is taken where there is one.

**The name.**  A line shows the name of the logger it went through.  PLACE drops a print by it where the print's own
names are read whole; the map also says of a print whose names are not that no logger of a given name comes to it
(surely_not).  Such a print is dropped too, on each reading of the line's head by itself, and what that rests on goes
with the other removals.  A print of which that is not said stays: names not read rule nothing out.

**The text.**  A def that prints several statements in one form, each with its binds, has lines that may stand at any of
these prints.  The text in the line tells them apart, and such a line is kept at the prints it may be of alone
(ownline.OwnLines.not_of).

Not here: the passes (stays.passes), which want a line's every site."""

from __future__ import annotations

import datetime
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Optional

from bamboo.codemap.core.keys import SiteKey
from bamboo.codemap.core.view import cuts
from bamboo.codemap.panda import view as PV
from bamboo.querier.logrecords import Record, RecordLine, records
from bamboo.querier.pinviews import PinViews
from bamboo.querier.place import (
    Candidate,
    Placed,
    PremisePair,
    Tie,
    candidates,
    placings,
    printed_text,
    tie,
)
from bamboo.querier.ran import THIS_ROW, Placement, Unplaced

#: whose row a line is, for the prints looked for: THIS_ROW or why not, and the tie that says so
Whose = Callable[["Held"], tuple[str, Tie]]


@dataclass(frozen=True)
class Held:
    """A held *record* and every print it may come from (*placed*); *removed*: what dropping the other prints rests
    on; *unnamed*: how many of those were dropped as no logger of the line's name comes to them (surely_not)."""

    record: Record
    placed: tuple[Placed, ...]
    removed: tuple[PremisePair, ...]
    unnamed: int = 0

    @property
    def sites(self) -> frozenset[SiteKey]:
        return frozenset(one.print.key.site for one in self.placed)


class HeldLines:
    """See the module docstring.  *read*: a case's records by ask; *identity* and *laid*: the asked row's identity
    columns and their values (laidrows.key_values); *until*: the last time of a line read, None for every one."""

    def __init__(self, pin: PinViews, read: Mapping[str, RecordLine], identity: Sequence[Any], laid: Any,
                 until: Optional[datetime.datetime] = None) -> None:  # fmt: skip
        self.pin = pin
        self.identity = tuple(identity)
        self.laid = laid
        values = [value for column in self.identity if (value := laid.value(column)) is not None]
        self._ids = [text for value in values if (text := printed_text(value.value)) is not None]
        found: dict[tuple[str, str, int], Record] = {}
        for line in read.values():
            for one in records(line, pin.line_form, cuts):
                if until is not None and one.time is not None and one.time > until:
                    continue
                at = (one.machine, one.file, one.offset)
                if at not in found or (found[at].cut and not one.cut):
                    found[at] = one
        timed = [one for one in found.values() if one.time is not None]
        #: records with no time: no line form, or a line without it
        self.no_time = len(found) - len(timed)
        #: the records asked about, and those that do not hold the id
        self.lines = tuple(one for one in timed if self._holds_id(one))
        self.without_id = tuple(one for one in timed if not self._holds_id(one))
        self._placed: dict[int, Held] = {}
        self._at: dict[frozenset[SiteKey], tuple[int, ...]] = {}
        self._beside: dict[frozenset[SiteKey], list[Held]] = {}

    def _holds_id(self, record: Record) -> bool:
        printed = "\n".join((*(message for _, _, message in record.cuts), *record.continuation))
        return all(text in printed for text in self._ids)

    @property
    def placed(self) -> tuple[Held, ...]:
        """The lines placed so far."""
        return tuple(self._placed.values())

    def held(self) -> Iterable[Held]:
        """Every line asked about, placed."""
        return (self._line(number) for number in range(len(self.lines)))

    def at(self, sites: Collection[SiteKey]) -> list[Held]:
        """The lines that may stand at one of the prints *sites*, each placed at every print it may come from."""
        asked = frozenset(sites)
        if asked not in self._at:
            prints = [one for site in asked for one in self.pin.logs.records.get(site, ())]
            found = (number for number, record in enumerate(self.lines)
                     if number in self._placed or self._among(record, prints, [])[0])  # fmt: skip
            self._at[asked] = tuple(number for number in found if not self._line(number).sites.isdisjoint(asked))
        return [self._line(number) for number in self._at[asked]]

    def standing(self, sites: Collection[SiteKey]) -> list[Record]:
        """The records that may stand at one of the prints *sites*, whether they hold the id or not."""
        prints = [one for site in sites for one in self.pin.logs.records.get(site, ())]
        return [record for record in (*self.without_id, *self.lines) if self._among(record, prints, [])[0]]

    def beside(self, sites: Collection[SiteKey]) -> list[Held]:
        """The lines without the id that may stand at one of the prints *sites*, each placed at every print it may come
        from."""
        asked = frozenset(sites)
        if asked not in self._beside:
            prints = [one for site in asked for one in self.pin.logs.records.get(site, ())]
            held = (self._hold(record) for record in self.without_id if self._among(record, prints, [])[0])
            self._beside[asked] = [one for one in held if not one.sites.isdisjoint(asked)]
        return self._beside[asked]

    def _line(self, number: int) -> Held:
        one = self._placed.get(number)
        if one is None:
            one = self._placed[number] = self._hold(self.lines[number])
        return one

    def _hold(self, record: Record) -> Held:
        removed: list[PremisePair] = list(self.pin.pool.removed(record))
        placed, unnamed = self._among(record, self.pin.pool.pool(record), removed)
        return Held(record, placed, tuple(dict.fromkeys(removed)), unnamed)

    def _among(self, record: Record, prints: Iterable[Any],
               removed: list[PremisePair]) -> tuple[tuple[Placed, ...], int]:  # fmt: skip
        """Where *record* may stand among *prints*, and how many surely_not drops; what dropping the others rests on
        goes into *removed*."""
        pin = self.pin
        found = candidates(record, prints, pin.files_of, pin.line_names, removed=removed,
                           logger_premises=pin.logger_premises)  # fmt: skip
        kept = self._not_named_otherwise(found, removed)
        placed = placings(record, kept, PV.match, PV.filled, None, handed_of=pin.handed_of,
                          logger_of=pin.logs.loggers.get, sole=PV.sole_holes, removed=removed,
                          names_of_logger=pin.line_names_of_logger, logger_premises=pin.logger_premises)  # fmt: skip
        return self._by_text(record, placed), len(found) - len(kept)

    def _by_text(self, record: Record, placed: tuple[Placed, ...]) -> tuple[Placed, ...]:
        """*placed* less the prints whose statement's text the line does not show (ownline.not_of); all of them where it
        would leave none, since then what the prints are taken to show is wrong."""
        if len(placed) < 2:
            return placed
        left = tuple(one for one in placed if not self.pin.own_lines.not_of(record, one))
        return left or placed

    def _not_named_otherwise(self, found: Iterable[Candidate], removed: list[PremisePair]) -> list[Candidate]:
        """*found* less the readings of the line's head whose logger name surely never comes to the print; what a drop
        rests on goes into *removed*."""
        kept = []
        for one in found:
            said = self.pin.logger_names_of(one.print.key.site) if one.cuts else None
            left = one.cuts if said is None else tuple(cut for cut in one.cuts if not said.surely_not(cut[0]))
            if said is None or len(left) == len(one.cuts):
                kept.append(one)
                continue
            removed += said.premises
            if left:
                kept.append(replace(one, cuts=left))
        return kept

    def by_class(self, key_premises: Sequence[PremisePair]) -> Whose:
        """Whose row a line is by the class of the value it prints (tieholds.TieHolds): THIS_ROW, or the tie's
        refusal.  *key_premises*: what the identity being one row's rests on (place.tie).  Each line is tied once."""
        said: dict[tuple[Any, str, str, int], tuple[str, Tie]] = {}

        def whose(one: Held) -> tuple[str, Tie]:
            at = _token(one.record)
            if at not in said:
                got = tie(one.record, one.placed, self.identity, self.laid, self.pin.tie_holds, narrowed=one.removed,
                          key_premises=key_premises)  # fmt: skip
                said[at] = (THIS_ROW if got.tied else str(got.why), got)
            return said[at]

        return whose

    def for_ran(self, sites: Collection[SiteKey], whose: Whose) -> tuple[list[Placement], list[Unplaced]]:
        """The lines at the prints *sites* as RAN takes them, and those not placed (module docstring), each in time
        order."""
        every = list(self.held())
        loose = [one.record for one in every if not one.sites or len(one.sites) > 1 and one.sites & set(sites)]
        unplaced = [Unplaced(one.time, _token(one)) for one in (*loose, *self.without_id) if one.time is not None]
        return placements(every, sites, whose), sorted(unplaced, key=lambda one: one.at)


def placements(lines: Iterable[Held], sites: Collection[SiteKey], whose: Whose) -> list[Placement]:
    """Those of *lines* that stand at one of the prints *sites* and at no other print, as RAN takes them, in time
    order."""
    out = []
    for one in lines:
        if len(one.sites) == 1 and one.sites <= set(sites):
            assert one.record.time is not None  # HeldLines holds no other
            (site,), at = one.sites, (one.record.file, one.record.offset)
            out.append(Placement(site, one.record.time, whose(one)[0], _token(one.record), at))
    return sorted(out, key=lambda one: one.at)


def _token(record: Record) -> tuple[Any, str, str, int]:
    """Where the record was read: evidence for a step, never printed by a measure."""
    return record.token, record.machine, record.file, record.offset
