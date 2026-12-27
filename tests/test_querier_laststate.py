"""Which writes may be the one that made a column say its value (laststate): by hand, and against made-up lives, of which what
truly happened is known."""

from __future__ import annotations

import datetime
import random
from typing import Any, Optional

import pytest

from bamboo.querier import laststate as S
from bamboo.querier.laststate import BEFORE, NEW, RowWrite

AT, SKEW = datetime.datetime(2026, 12, 10), datetime.timedelta(seconds=2)


def _at(second: float) -> datetime.datetime:
    return AT + datetime.timedelta(seconds=second)


def _one(by: str, start: float, end: Optional[float], same: Optional[bool] = True, done: Optional[bool] = True, table: str = "t", **more: Any) -> RowWrite:
    return RowWrite(by, table, _at(start), None if end is None else _at(end), done, same, **more)


def _left(*writes: RowWrite, read: float = 1000, whole: bool = True, table: str = "t") -> Any:
    got = S.left(writes, table, _at(read), SKEW, whole)
    return got and set(got)


def test_the_last_change_to_the_value_made_it() -> None:
    a, b = _one("a", 10, 11), _one("b", 20, 21)
    assert _left(a, b) == {"a"}  # b wrote it over itself
    assert _left(a, _one("no", 15, 16, same=False), b) == {"b"}
    assert _left(a, _one("no", 30, 31, same=False)) == frozenset()
    assert _left() == frozenset() and _left(whole=False) == {BEFORE} and _left(a, whole=False) == {"a", BEFORE}
    assert _left(_one("no", 5, 6, same=False), a, whole=False) == {"a"}


@pytest.mark.parametrize("other, found", [
    (_one("c", 20, 21, same=None), {"a"}),  # whatever it wrote, the row says the value, and it was not left if so
    (_one("c", 5, 6, same=None), {"a", "c"}), (_one("c", 5, 6, done=None), {"a", "c"}), (_one("c", 5, None, done=True), {"a", "c"}),
    (_one("c", 5, 6, done=False), {"a"}), (_one("c", 5, None, done=False), {"a"}),
    (_one("c", 5, 11, done=True), {"a", "c"}), (_one("c", 7, 8.5), {"a", "c"}), (_one("c", 7, 7.9), {"c"}),
], ids=["later-not-seen", "earlier-not-seen", "may-be-undone", "no-end", "undone", "undone-no-end", "ends-after", "within-the-skew", "past-the-skew"])
def test_what_is_not_known_is_left_open(other: RowWrite, found: set[str]) -> None:
    assert _left(_one("a", 10, 11), other) == found


def test_what_ended_when_the_row_was_read_may_not_be_in_it() -> None:
    a, b = _one("a", 10, 11, same=False), _one("b", 20, 100)
    assert _left(a, b, read=101) == {"b"} == _left(a, b, read=500) and _left(_one("a", 10, 11), _one("no", 20, 100, same=False), read=101) == {"a"}
    assert _left(a, b, read=17) == frozenset()  # begun after it


def test_the_writes_of_one_transaction_stand_in_their_order() -> None:
    first, then = _one("a", 10, 30, transaction="x"), _one("b", 10.5, 30, same=False, transaction="x")
    assert _left(first, then) == frozenset() and _left(first, _one("b", 10.5, 30, same=False)) == {"a"}


def test_more_orders_than_are_gone_through_are_given_up() -> None:
    assert _left(*(_one(f"w{n}", 10, 11) for n in range(20))) is None


BORN = _one("born", 0, 1, same=False, table="old", insert=True, source=NEW)


def test_a_row_that_was_moved_is_followed_to_where_it_came_from() -> None:
    wrote, copy = _one("a", 10, 11, table="old"), _one("copy", 20, 21, insert=True, source="old")
    assert _left(BORN, wrote, copy) == {"a"}
    assert _left(BORN, wrote, copy, _one("late", 30, 31, same=False, table="old")) == {"a"}  # of what is left there
    assert _left(BORN, wrote, _one("copy", 20, 21, insert=True)) == {"a", "copy"}  # not known from where
    assert _left(BORN, wrote, copy, _one("again", 20.5, 22, insert=True, source="old")) == {"a", "copy", "again"}  # nor which is the last
    # an earlier stay in the same table does not bear on it
    assert _left(_one("early", 2, 3, insert=True, source=NEW), _one("b", 10, 11), _one("new", 20, 21, insert=True, source=NEW)) == {"new"}
    # with no INSERT in sight it was there all the time
    assert _left(_one("a", 10, 11)) == {"a"}


def _life(rnd: random.Random) -> tuple[list[RowWrite], str, bool]:
    """The writes of a row in one table as they are held, who made it say the value (or that it says another), told truly."""
    writes, says, by, at = [], False, "", 0.0
    for number in range(rnd.randint(1, 6)):
        name, same, how = f"w{number}", rnd.random() < 0.6, rnd.choices((True, False, None), (80, 10, 10))[0]
        start, end = at + rnd.uniform(-0.9, 0.9), at + 0.5 + rnd.uniform(-0.4, 0.9)
        done = how if how is not None else rnd.random() < 0.5
        if done:
            says, by = same, by if same and says else name
        writes.append(_one(name, start, max(start, end) if how is not None else None, same if rnd.random() < 0.9 else None, how))
        at += rnd.choice((0.6, 3, 50))
    return writes, by, says


def test_who_truly_made_it_is_always_among_those_left() -> None:
    rnd, named = random.Random(7), 0
    for _ in range(3000):
        writes, by, says = _life(rnd)
        if says:
            got = _left(*writes)
            assert got is not None and by in got
            named += len(got) == 1
    assert named > 600


def _moved(rnd: random.Random) -> tuple[list[RowWrite], str, bool, str]:
    """As _life, of a row that moves between tables, now and then back to one it stood in, and some of whose writes were
    not seen to end; the last is the table it stands in."""
    writes, says, by, at, table = [], False, "born", 0.0, "a"
    for number in range(rnd.randint(2, 7)):
        name, same = f"w{number}", rnd.random() < 0.6
        how = True if number == 0 else rnd.choices((True, False, None), (85, 8, 7))[0]
        start, end = at + rnd.uniform(-0.9, 0.9), at + 0.5 + rnd.uniform(-0.4, 0.9)
        done, moves = how if how is not None else rnd.random() < 0.5, number > 0 and rnd.random() < 0.4
        to = rnd.choice("abc") if moves else table  # now and then it is put back where it was
        source = NEW if number == 0 else table if rnd.random() < 0.85 else None
        if done:
            says, by, table = same, by if same and says else name, to
        writes.append(RowWrite(name, to, _at(start), _at(max(start, end)) if how is not None else None, how, same if rnd.random() < 0.9 else None,
                               insert=moves or number == 0, source=source if moves or number == 0 else None))  # fmt: skip
        at += rnd.choice((0.6, 3, 50))
    return writes, by, says, table


def test_who_truly_made_it_is_among_those_left_when_the_row_was_moved() -> None:
    rnd, named = random.Random(11), 0
    for _ in range(6000):
        writes, by, says, table = _moved(rnd)
        if says:
            got = _left(*writes, table=table)
            assert got is not None and by in got, writes
            named += len(got) == 1
    assert named > 900


def test_a_stay_that_is_known_leaves_what_was_before_it_out() -> None:
    gone = _one("late", 40, 41, table="old")  # began after the row was taken from there
    copy = _one("copy", 20, 21, same=None, insert=True, source="old")
    assert _left(BORN, _one("a", 10, 11, table="old"), copy, gone) == {"a"}
    # an INSERT that may not have been committed, or that another may have come after, begins no stay that is known
    a, new = _one("a", 10, 11), _one("new", 20, 21, same=False, insert=True, source=NEW)
    assert _left(a, new, _one("b", 30, 31)) == {"b"} and _left(a, _one("new", 20, 21, same=False, done=None, insert=True, source=NEW)) == {"a"}
    assert _left(a, _one("new", 20, 21, same=False, done=None, insert=True, source=NEW), _one("no", 30, 31, same=False)) == {"a"}
    # one that may have come after the row was copied says not what was copied
    again = _one("again", 19, 21.5, same=False, table="old", insert=True, source=NEW)
    assert _left(BORN, _one("a", 10, 11, table="old"), again, _one("copy", 20, 21, insert=True, source="old")) == {"a", "copy"}
    # one from about the time of the copy may have written the row that stood there before, and then changed nothing of this one
    copied, no = _one("copy", 20, 21, insert=True, source="old"), _one("no", 19, 19.5, same=False)
    assert _left(BORN, _one("a", 10, 11, table="old"), no, copied) == {"a", "copy"}
    assert _left(BORN, _one("a", 10, 11, table="old"), copied, _one("no", 21.9, 22, same=False)) == {"a", "copy"}
    assert _left(BORN, _one("a", 10, 11, table="old"), copied, _one("no", 22, 23, same=False)) == {"copy"}
    # not so of what the INSERT's own transaction wrote after it
    same_one = [_one("copy", 20, 21, insert=True, source="old", transaction="x"), _one("b", 20.1, 21, same=False, transaction="x")]
    assert _left(BORN, _one("a", 10, 11, table="old"), *same_one) == frozenset()
    assert _left(BORN, _one("a", 10, 11, table="old"), same_one[0], _one("b", 20.1, 21, same=False, transaction="y")) == {"a", "copy"}
    assert _left(BORN, _one("a", 10, 11, table="old"), _one("no", 19.9, 21, same=False, transaction="x"), same_one[0]) == {"a", "copy"}
    # the INSERT itself is sure, and so is what was written about then, where the row was nowhere before
    assert _left(BORN, _one("a", 10, 11, table="old"), _one("copy", 20, 21, same=False, insert=True, source="old")) == frozenset()
    pair = _one("b", 20.5, 21, transaction="y"), _one("no", 20.6, 21, same=False, transaction="y")
    assert _left(new, *pair) == frozenset() and _left(BORN, _one("new", 20, 21, same=False, insert=True, source="old"), *pair) == {"b"}
    # a write to another table is none to this row for sure, where it is not known when it came
    assert _left(a, _one("no", 20, 21, same=False, table="old")) == {"a"}
