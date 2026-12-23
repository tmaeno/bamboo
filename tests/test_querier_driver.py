"""DRIVER's first INTO slice, D1, its core (bamboo.querier.driver; design 3.15.107 - 3.15.113): which statement's write
began V's present stay, from W-a's candidates and RAN's answers handed in."""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from typing import Any, Optional

import pytest

from bamboo.codemap.panda.writes import Write, WriteValue
from bamboo.querier import driver as D
from bamboo.querier import positive
from bamboo.querier import ran as R
from bamboo.querier.writes import INTO, Candidate, WritesAnswer

T = datetime.datetime(2026, 12, 19, 17, 0, 0)
BORN, FETCHED = T, T + datetime.timedelta(hours=10)
WIDE = (BORN, FETCHED)
SECOND, SKEW = datetime.timedelta(seconds=1), datetime.timedelta(seconds=5)
VERDICTS = {"host-clocks-in-step": "assumed"}
VALUES_KEY = (("values-key", "holds"),)
CLOCKS = (("host-clocks-in-step", "assumed"),)
LOOKED = (BORN - SKEW, FETCHED + SKEW)


def _t(minutes: float) -> datetime.datetime:
    return T + datetime.timedelta(minutes=minutes)


def _write(site: Any, statement: Any = "st", kind: str = "update", clock: Optional[str] = None,
           offset: Any = None) -> Write:
    return Write(site=site, scope=None, attribute=None, name=None, kind=kind, role="sql",  # type: ignore[arg-type]
                 value=WriteValue("runtime", clock=clock, offset=offset), statement=statement)


def _answer(fits=(), unknown=(), ruled_out=()) -> WritesAnswer:
    def made(writes, why=(), keys=()):
        return tuple(Candidate(one, why, keys) for one in writes)
    return WritesAnswer(INTO, made(fits), made(unknown, ("an open bind list",)),
                        made(ruled_out, ("another value",), (("values-key", "holds"),)), True, (), (), (), (), (), (),
                        ())


@dataclass(frozen=True)
class Listed:
    statements_complete: bool = True
    statements_open: tuple = ()
    premises: tuple = (("list-key", "holds"),)


def _seen(answer: str, reasons=(), premises=(), span=LOOKED) -> R.SpanAnswer:
    return R.SpanAnswer(span, answer, None, (), premises, reasons)


def _told(statement: D.Statement, looked: Optional[D.Looked] = None, span=WIDE) -> D.Told:
    return D.told(statement, span, looked, born=BORN, skew=SKEW, clocks=("host-clocks-in-step",), verdicts=VERDICTS)


NOT_SEEN = D.Looked(_seen(R.NOT_SEEN, premises=("unknown-key", ("level-key", "holds"))))
UNKNOWN = D.Looked(_seen(R.UNKNOWN, ("not asked: no ask",)), asks=("ask-1",))


def test_the_candidates_are_the_statements_one_per_site():
    """A store on an object is no candidate (R1666); a site that may run one of several texts is one, kept where any of
    its Writes is kept."""
    store = _write("s0", statement=None)
    got = D.statements(_answer(fits=[_write("s1")], unknown=[store, _write("s2")],
                               ruled_out=[_write("s1", "st'"), _write("s3")]), flushed=())
    assert [(one.site, one.fit, len(one.writes)) for one in got] == [("s1", D.FITS, 2), ("s2", D.OPEN, 1),
                                                                     ("s3", D.RULED_OUT, 1)]
    assert got[2].reasons == ("another value",) and got[2].premises == VALUES_KEY
    # a kept site names its kept Writes' reasons, not the ruled-out ones'
    assert got[0].reasons == ()


def test_a_flush_and_a_copy_are_never_ruled_out_by_value():
    """Step 2: a flush writes what its object holds, a loaded value too.  Step 3: a copy carries another row's."""
    flush, copy = _write("s1", "flushed"), _write("s2", "st2", kind="copy")
    got = D.statements(_answer(ruled_out=[flush, copy]), flushed={"flushed"})
    assert [(one.site, one.fit, one.reasons) for one in got] == [("s1", D.OPEN, (D.FLUSH,)), ("s2", D.OPEN, (D.COPY,))]


def test_the_window_is_vs_own_time_only_where_every_write_sets_the_databases_clock():
    def one(*writes):
        return D.statements(_answer(unknown=writes), flushed=())[0]

    v = _t(30)
    def span(statement, at=v):
        return D.window(statement, value_at=at, grain=SECOND, born=BORN, fetched=FETCHED)

    clock = one(_write("s1", clock="db"))
    assert span(clock) == (v, v + SECOND)
    assert span(clock, at=None) == WIDE  # V read as no time
    assert span(one(_write("s1", clock="db", offset="1"))) == WIDE
    assert span(one(_write("s1", clock="local-utc"))) == WIDE
    assert span(one(_write("s1", clock="db"), _write("s1", "st'"))) == WIDE  # the other text writes no clock
    assert span(clock, at=FETCHED) == (FETCHED, FETCHED)


def test_a_run_is_in_the_window_only_with_its_whole_interval_and_the_skew_to_spare():
    """3.15.111: the write lies between the run's last before-print and its reached_by line."""
    statement = D.statements(_answer(fits=[_write("s1")]), flushed=())[0]
    span = (_t(10), _t(20))

    def told(after, by):
        return _told(statement, D.Looked(_seen(R.REACHED), (D.Run(after, by, True),)), span)

    def state(after, by):
        return told(after, by).state

    assert state(_t(12), _t(13)) == D.RAN
    assert state(_t(9), _t(13)) == state(_t(12), _t(21)) == D.MAY  # across an edge
    assert state(_t(10), _t(13)) == state(_t(12), _t(20)) == D.MAY  # inside by less than the clocks may differ
    assert state(_t(10) + SKEW, _t(20) - SKEW) == D.RAN
    assert told(_t(20) + SKEW, _t(21)).reasons == told(_t(9), _t(10) - SKEW).reasons == (D.ACROSS,)
    beyond = told(_t(21), _t(22))
    assert beyond.state == D.UNTOLD and beyond.reasons == (D.ELSEWHERE,)
    with pytest.raises(ValueError):
        D.Looked(_seen(R.REACHED))


def test_a_run_counts_only_where_its_commit_is_shown():
    """3.15.117: record_task_status_change printed "start" and "done" on 2026-10-29 and the history has no such row; the
    transaction never committed.  A line after the statement shows that it ran, not that the write stands."""
    one, out = D.statements(_answer(unknown=[_write("s1")], ruled_out=[_write("s2")]), flushed=())
    lost, kept = D.Run(_t(12), _t(13), False), D.Run(_t(20), _t(21), True)

    def told(*runs):
        return _told(one, D.Looked(_seen(R.REACHED), runs))

    assert told(lost).state == D.MAY and D.NOT_COMMITTED in told(lost).reasons and told(lost).runs == (lost,)
    assert told(lost, kept).state == D.RAN and told(lost, kept).runs == (kept,)
    # a committed run across the edge beside it: neither is known to be the one, and both are carried (R1712 1)
    edge = D.Run(BORN, _t(1), True)
    both = told(lost, edge)
    assert both.state == D.MAY and both.runs == (lost, edge)
    assert both.reasons[-2:] == (D.NOT_COMMITTED, D.ACROSS) and D.NOT_COMMITTED not in told(edge).reasons
    # the claim is the same either way: only what is said of the run moves
    assert _settle(told(lost), _told(out)).way == D.SEEN_UNNAMED
    assert _settle(told(lost), _told(out)).premises == _settle(told(kept), _told(out)).premises


def test_what_is_known_of_a_candidate_after_its_runs():
    kept = D.statements(_answer(unknown=[_write("s1")]), flushed=())[0]
    out = D.statements(_answer(ruled_out=[_write("s2")]), flushed=())[0]
    assert _told(out).state == D.BY_VALUE and _told(out).premises == (("values-key", "holds"),)
    absent = _told(kept, NOT_SEEN)
    assert absent.state == D.BY_ABSENCE and absent.aside
    # a key with no verdict is named with none, for positive.stand to withhold on
    assert absent.premises == (("unknown-key", None), ("level-key", "holds"), *CLOCKS)
    came = _told(kept, D.Looked(_seen(R.CAME)))
    assert came.state == D.MAY and D.CAME_ONLY in came.reasons
    unnamed = _told(kept, D.Looked(_seen(R.UNKNOWN, (R.NO_ID_HOLE,))))
    assert unnamed.state == D.MAY and D.NAMES_NO_ROW in unnamed.reasons
    before = _told(kept, D.Looked(_seen(R.UNKNOWN, (R.RUN_BEFORE_SPAN,))))
    assert before.state == D.MAY and R.RUN_BEFORE_SPAN in before.reasons
    open_ = _told(kept, UNKNOWN)
    assert open_.state == D.UNTOLD and open_.reasons == ("an open bind list", "not asked: no ask")
    assert open_.asks == ("ask-1",) and not open_.aside
    assert _told(kept).reasons == ("an open bind list", D.NOT_LOOKED)


def test_a_not_seen_must_have_looked_from_the_birth_to_the_windows_end_with_the_skew():
    """R1691 3: the statement ran in V's second, and its line is stamped 3 s late."""
    kept = D.statements(_answer(unknown=[_write("s1", clock="db")]), flushed=())[0]
    span = D.window(kept, value_at=_t(30), grain=SECOND, born=BORN, fetched=FETCHED)

    def told(lo, hi):
        return _told(kept, D.Looked(_seen(R.NOT_SEEN, span=(lo, hi))), span)

    for lo, hi in ((BORN - SKEW, span[1]), (BORN, span[1] + SKEW), (span[0] - SKEW, span[1] + SKEW)):
        with pytest.raises(ValueError):
            told(lo, hi)
    assert told(BORN - SKEW, span[1] + SKEW).state == D.BY_ABSENCE


def test_what_rests_on_the_clocks_names_them():
    """R1691 1: every state decided by a log time against the database's."""
    kept = D.statements(_answer(unknown=[_write("s1")]), flushed=())[0]
    run = D.Looked(_seen(R.REACHED), (D.Run(_t(12), _t(13), True),))
    edge = D.Looked(_seen(R.REACHED), (D.Run(BORN, _t(1), True),))
    came, unnamed = D.Looked(_seen(R.CAME)), D.Looked(_seen(R.UNKNOWN, (R.NO_ID_HOLE,)))
    assert [_told(kept, one).state for one in (run, edge, came, unnamed)] == [D.RAN, D.MAY, D.MAY, D.MAY]
    assert all(_told(kept, one).premises == CLOCKS for one in (run, edge, came, unnamed))
    assert _told(kept, UNKNOWN).premises == _told(kept).premises == ()


def _settle(*told: D.Told, listed=Listed()) -> D.Outcome:
    return D.outcome(told, listed, {one.statement.site: WIDE for one in told})


def test_one_candidate_left_settles_and_says_on_what():
    """Step 6: the statement is claimed over its window; a run seen of it is evidence, another may stand unseen."""
    one, out = D.statements(_answer(unknown=[_write("s1")], ruled_out=[_write("s2")]), flushed=())
    run = D.Run(_t(12), _t(13), True, "rec")
    seen = _settle(_told(one, D.Looked(_seen(R.REACHED), (run,))), _told(out))
    assert (seen.kind, seen.way, seen.at) == (D.SETTLED, D.SEEN, WIDE) and seen.left[0].runs == (run,)
    assert seen.premises == (("list-key", "holds"), ("values-key", "holds"))
    assert _settle(_told(one, D.Looked(_seen(R.CAME))), _told(out)).way == D.SEEN_UNNAMED
    assert _settle(_told(one, UNKNOWN), _told(out)).way == D.ELIMINATION
    assert _settle(_told(one), _told(out)).way == D.ELIMINATION


def test_a_run_seen_never_makes_the_claim_weaker():
    """R1691 1 / 2: the claim rests on the list and on what set the others aside.  What was seen of the one left is said
    only where its own premises stand; where they do not, the claim stands by elimination, as with nothing seen."""
    def stands(premises):
        return positive.stand(premises, None, {}, "0.10.9").stands  # which lists no clock key; v0.10.10 does

    fits, out = D.statements(WritesAnswer(INTO, (Candidate(_write("s1"), (), VALUES_KEY),), (),
                                          (Candidate(_write("s2"), ("another value",), VALUES_KEY),), True, (), (), (),
                                          (), (), (), ()), flushed=())
    seen = _settle(_told(fits, D.Looked(_seen(R.REACHED), (D.Run(_t(12), _t(13), True),))), _told(out))
    assert seen.way == D.SEEN and seen.way_premises == (("values-key", "holds"), *CLOCKS)
    assert ("host-clocks-in-step", "assumed") not in seen.premises
    assert seen.said(stands) == D.ELIMINATION  # host-clocks-in-step is not listed
    assert seen.said(lambda premises: positive.stand(premises, None, {}, "0.10.10").stands) == D.SEEN
    # nor where the commit seen rests on a rule with no key (3.15.137): "seen" goes, and the claim stays
    clocked = lambda premises: positive.stand(premises, None, {}, "0.10.10").stands  # noqa: E731
    kept, keyless = ("outside-calls-back-only-handed", "assumed"), ("runner_runs_only_sql", None)
    for rests, said in (((kept,), D.SEEN), ((kept, keyless), D.ELIMINATION)):
        run = D.Run(_t(12), _t(13), True, rests=rests)
        got = _settle(_told(fits, D.Looked(_seen(R.REACHED), (run,))), _told(out))
        assert got.way == D.SEEN and got.way_premises == (("values-key", "holds"), *CLOCKS, *rests)
        assert got.premises == seen.premises and got.said(clocked) == said
    # another candidate set aside by its absence: the claim itself rests on the clocks, and does not stand
    absent = D.statements(_answer(unknown=[_write("s3")]), flushed=())[0]
    told = D.Looked(_seen(R.NOT_SEEN))
    assert _settle(_told(fits), _told(absent, told)).said(stands) is None
    assert _settle(_told(fits), _told(out), listed=Listed(premises=(("rows-key", "assumed"),))).said(stands) is None
    assert _settle(_told(out)).said(stands) is None  # nothing left is never said


def test_a_list_not_whole_settles_nothing_whatever_is_left():
    one, out = D.statements(_answer(unknown=[_write("s1")], ruled_out=[_write("s2")]), flushed=())
    opened = Listed(False, ("written-outside", "open-sql-write"))
    got = _settle(_told(one), _told(out), listed=opened)
    assert got.kind == D.WRITERS_OPEN and got.opened == ("written-outside", "open-sql-write") and got.way is None
    assert _settle(_told(out), listed=opened).kind == D.WRITERS_OPEN


def test_two_left_are_possibilities_even_where_one_is_seen_to_run():
    """5b: the seen run may have written V over V, and the other statement begun the stay."""
    one, two = D.statements(_answer(unknown=[_write("s1"), _write("s2")]), flushed=())
    ran = _told(one, D.Looked(_seen(R.REACHED), (D.Run(_t(12), _t(13), True),)))
    got = _settle(ran, _told(two, UNKNOWN))
    assert got.kind == D.POSSIBILITIES and [each.asks for each in got.left] == [(), ("ask-1",)]
    assert _settle(ran, _told(two, NOT_SEEN)).kind == D.SETTLED


def test_nothing_left_is_named_and_a_copy_left_is_no_answer():
    out = D.statements(_answer(ruled_out=[_write("s2")]), flushed=())[0]
    assert _settle(_told(out)).kind == D.NONE_LEFT
    copy = D.statements(_answer(unknown=[_write("s1", kind="copy")]), flushed=())[0]
    assert _settle(_told(copy), _told(out)).kind == D.CARRIER
