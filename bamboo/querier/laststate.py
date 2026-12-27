"""WHO MADE IT SAY SO: which writes may be the one that made a row's column say the value it says now (design "any-column",
d3), from the writes of the row alone.  Nothing here knows of logs, of statements' texts, or of any column's name.

Each :class:`RowWrite` stands on an interval, from when it was written to when its transaction ended.  Over every order the
intervals leave open, and every way that what is not known of them may have been, the states the column may be in are
gone through: that it says another value, or that it says this one, by the write that changed it to it.  A write of the
value over the value changes nothing.  What truly happened is one of the ways gone through, so the write that truly
made the column say the value is always among those left.  Where one is left, it is the one.

What is not known is always the wider case: whether a transaction was committed (*done* None), whether the column was
set to this value (*same* None), what was before the first write (*whole* False: :data:`BEFORE`).

**The row's stay.**  A row moves from table to table, by an INSERT into the one and a DELETE from the other.  The row asked
about is the one that the last INSERT into its table made; what was written there before is of an earlier stay, and bears
on it only as the INSERT's values may come from there.  So back from each such INSERT the table it came from is gone
through (:func:`bearing`).  Where it is not clear which INSERT is the last, or from where it came, every write that
is left may bear on the row, and may not; nor is it clear of a write from about the time of the INSERT, unless the
row was nowhere before."""

from __future__ import annotations

import datetime
from collections.abc import Collection, Hashable, Sequence
from dataclasses import dataclass, replace
from typing import Final, Optional

#: that a row was new, and came from no table
NEW: Final = "new"
#: who made the column say the value, where that was before the first write that is held
BEFORE: Final = "before the first write held"
#: how many sets of writes, each of which may be those that came first, are gone through before it is given up
MOST = 20_000


@dataclass(frozen=True)
class RowWrite:
    """One write of the row's column in *table*, by *by*.  *start*: when it was written, *end*: when its transaction was
    ended, None where no end is held; *done*: whether it was committed; *same*: whether the column was set to the value
    asked about.  *transaction*: its name, None where it has none.  *source*: of an INSERT, the table the row came
    from, NEW, or None where that is not known; *insert* False for any other."""

    by: Hashable
    table: Hashable
    start: datetime.datetime
    end: Optional[datetime.datetime]
    done: Optional[bool]
    same: Optional[bool]
    transaction: Optional[Hashable] = None
    insert: bool = False
    source: Optional[Hashable] = None


def left(writes: Collection[RowWrite], table: Hashable, read: datetime.datetime, skew: datetime.timedelta,
         whole: bool) -> Optional[frozenset[Hashable]]:  # fmt: skip
    """Who may have made the column say the value that the row of *table* said when it was *read*; None where the writes
    leave more ways than are gone through.  *whole*: whether the row was made by a write among *writes*.  *skew*: how far
    the times of two machines may be apart."""
    held = [_open(one) if one.end is None or one.end >= read - skew else one for one in writes if one.start <= read + skew]
    lines = sorted(bearing(held, table, skew), key=lambda one: one.start)
    before = [_before(lines, number, skew) for number in range(len(lines))]
    states: dict[int, frozenset[Optional[Hashable]]] = {0: frozenset({None} if whole else {None, BEFORE})}
    gone = 0
    for _ in lines:
        after: dict[int, set[Optional[Hashable]]] = {}
        for past, held_by in states.items():
            for number, one in enumerate(lines):
                if not past >> number & 1 and before[number] & ~past == 0:
                    after.setdefault(past | 1 << number, set()).update(_written(one, held_by))
        gone += len(after)
        if gone > MOST:
            return None
        states = {past: frozenset(each) for past, each in after.items()}
    (last,) = states.values()
    return frozenset(one for one in last if one is not None)


def _open(one: RowWrite) -> RowWrite:
    """*one* where it is not known whether it was committed; one that surely was not stays so."""
    return replace(one, done=None) if one.done else one


def _before(lines: Sequence[RowWrite], number: int, skew: datetime.timedelta) -> int:
    """The writes that surely came before the one at *number*, as bits: those ended before it was written, and the
    earlier ones of its own transaction."""
    one = lines[number]
    return sum(1 << at for at, other in enumerate(lines) if other.end is not None and other.end < one.start - skew
               or at < number and one.transaction is not None and other.transaction == one.transaction)  # fmt: skip


def _written(one: RowWrite, held: frozenset[Optional[Hashable]]) -> frozenset[Optional[Hashable]]:
    """The states after *one*, each who made the column say the value, None where it says another, from the states *held*."""
    after: set[Optional[Hashable]] = set()
    if one.done is not False:
        if one.same is not False:
            after |= {one.by if by is None else by for by in held}
        if one.same is not True:
            after.add(None)
    return frozenset(after if one.done else after | held)


def bearing(writes: Collection[RowWrite], table: Hashable, skew: datetime.timedelta) -> list[RowWrite]:
    """Those of *writes* that may bear on the row that stands in *table* after them all (module docstring); one of which
    that is not sure is open whether it was committed."""
    left_ = list(writes)
    found: list[RowWrite] = []
    at: Hashable = table
    #: the INSERT that took the row from *at*; None for the table asked about
    taken: Optional[RowWrite] = None

    def past_when(one: RowWrite, other: Optional[RowWrite]) -> bool:
        return other is None or one.end is not None and one.end < other.start - skew

    def of_the_stay(one: RowWrite, made_it: RowWrite) -> bool:
        """Whether *one* surely wrote the row that *made_it* inserted, and not one that stood there before."""
        if one is made_it or made_it.source == NEW or one.start >= made_it.start + skew:
            return True
        return one.transaction is not None and one.transaction == made_it.transaction and one.start > made_it.start

    while True:
        # nothing that began after the row was taken from here bears on it
        left_ = [one for one in left_ if taken is None or taken.end is None or one.start <= taken.end + skew]
        own = [one for one in left_ if one.table == at]
        made = [one for one in own if one.insert and one.done is not False]
        last = max(made, key=lambda one: one.start, default=None)
        if last is None or not last.done or not past_when(last, taken) or any(
                not past_when(one, last) for one in made if one is not last):  # fmt: skip
            # with no INSERT in sight the row of the table asked about was there all the time
            sure = last is None and taken is None
            return found + [one if sure and one.table == at else _open(one) for one in left_]
        stay = [one for one in own if one.start >= last.start - skew]
        found += [one if past_when(one, taken) and of_the_stay(one, last) else _open(one) for one in stay]
        if last.source == NEW:
            return found
        left_ = [one for one in left_ if one not in stay]
        if last.source is None:
            return found + [_open(one) for one in left_ if last.end is None or one.start <= last.end + skew]
        taken, at = last, last.source

