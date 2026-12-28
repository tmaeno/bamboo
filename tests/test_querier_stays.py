"""T-1 and T-2 (bamboo.querier.stays; designs 3.15.118 - 3.15.120): the history row that begins the asked stay, and the
pass that wrote it.

The question, the laid value and the rows are in the shapes INTAKE and laidrows give, from made rows files: no real row
or host.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from bamboo.codemap.core.keys import AttributeKey, Corpus, DefKey, Module
from bamboo.codemap.core.view import CENSUS_ASSUMED
from bamboo.codemap.sql.keys import TableKey
from bamboo.querier import laidrows as R
from bamboo.querier import stays as S
from bamboo.querier.intake import Question
from bamboo.querier.ran import MAY_BE_THIS_ROW, OTHER_ROW, THIS_ROW, Placement

TASK = DefKey(Module(Corpus("panda", "panda-server"), "taskbuffer/JediTaskSpec.py"), "JediTaskSpec")
STATUS, OLD = AttributeKey(TASK, "status"), AttributeKey(TASK, "oldStatus")
KEY = "a-followed-log"
CODE_FROM = datetime.datetime(2026, 11, 12, 20, 20)
BORN = datetime.datetime(2026, 12, 1, 9, 0)
READ, KEPT = "2026-12-05 12:00:00", "2026-09-04 00:00:00"
#: ready, pending, pending again, running, pending
LOG = [("ready", "2026-12-01 10:00:00.100000", "m1"), ("pending", "2026-12-01 11:00:00.200000", "m2"),
       ("pending", "2026-12-01 11:30:00.250000", "m1"), ("running", "2026-12-01 12:00:00.300000", "m1"),
       ("pending", "2026-12-02 09:00:00.400000", "m3")]  # fmt: skip


@dataclass(frozen=True)
class History:
    attribute: AttributeKey
    followed: Optional[str]


def _begins(log: Any = LOG, *, value: Any = "pending", laid: Any = "pending", state: Optional[int] = None,
            row_read: Optional[str] = READ, log_read: Optional[str] = READ, kept: Optional[str] = KEPT,
            born: Optional[datetime.datetime] = BORN, stands_from: Optional[datetime.datetime] = CODE_FROM,
            attribute: AttributeKey = STATUS, followed: Optional[str] = KEY,
            holds: str = CENSUS_ASSUMED) -> Any:  # fmt: skip
    """``beginning``'s answer; *state*: the history row INTAKE read V from, None where it read the laid row."""
    states = [{"status": s, "time_extended": t, "host": h, "oldstatus": s} for s, t, h in log]
    rows = {"classes": {"task": "JediTaskSpec"}, "statuslog": {"states": states, "as_of": log_read,
                                                               "retained_from": kept},
            "rows": {"task": {"status": {"value": laid, "as_of": row_read, "clock": "client"}}}}  # fmt: skip
    history = History(attribute, followed)
    raw = R.raw_value(rows, "JediTaskSpec", "status", 1, "rows.json")
    assert raw is not None
    at = "/rows/task/status/value" if state is None else f"/statuslog/states/{state}/status"
    question = Question("INTO", "FETCH", STATUS, ((AttributeKey(TASK, "jediTaskID"), 7),), (TableKey("jedi_tasks"),),
                        value, R.RowsToken(1, "rows.json", at))
    return S.beginning(question, history, raw, R.history_rows(rows, "JediTaskSpec", history, 1, "rows.json"),
                       holds=holds, born=born, stands_from=stands_from)


def test_the_stay_of_the_laid_value_begins_at_its_first_row_with_its_host_and_premise():
    got = _begins()
    assert (got.row.value, got.row.host, got.n) == ("pending", "m3", 4)
    assert got.row.time == datetime.datetime(2026, 12, 2, 9, 0, 0, 400000)
    assert [one.host for one in got.rows] == ["m1", "m2", "m1", "m1", "m3"]
    assert got.premises == ((KEY, CENSUS_ASSUMED),)
    assert _begins(holds="broken").premises == ((KEY, "broken"),)  # as the views say of the attribute's writes
    again = _begins([*LOG, ("pending", "2026-12-02 10:00:00.500000", "m9")])
    assert (again.n, again.row.host) == (4, "m3")  # a row that repeats the value begins none


def test_a_stay_read_from_the_history_begins_at_the_row_it_was_read_from():
    got = _begins(LOG[:4], laid="running", state=1)
    assert (got.n, got.row.host) == (1, "m2")


def test_the_last_row_is_the_one_at_the_rows_own_read_time():
    """The log is read after the row: a row written between the two reads says nothing against the laid value."""
    log = [*LOG, ("done", "2026-12-05 12:00:07.000000", "m9")]
    assert _begins(log, log_read="2026-12-05 12:00:10").n == 4
    assert _begins(log, log_read="2026-12-05 12:00:10").read_at == datetime.datetime(2026, 12, 5, 12, 0, 10)
    assert _begins(log, laid="done", log_read="2026-12-05 12:00:10") == S.DISAGREES


def test_a_log_that_does_not_end_at_the_laid_value_is_not_read():
    assert _begins(laid="running", value="running") == S.DISAGREES
    assert _begins(laid="done", state=4) == S.DISAGREES  # whatever stay is asked about
    assert _begins(row_read="2026-11-30 00:00:00") == S.DISAGREES  # no row yet at the read


def test_a_log_read_before_the_row_or_at_an_unknown_time_is_not_read():
    assert _begins(log_read="2026-12-05 11:59:59") == S.READ_BEFORE
    assert _begins(log_read=None) == _begins(row_read=None) == S.NO_READ_TIME


def test_a_stay_after_a_row_older_than_the_code_may_have_begun_before_its_own_row():
    between = datetime.datetime(2026, 12, 1, 12, 0, 1)  # after the row before R, before R itself
    assert _begins(stands_from=between) == S.BEFORE_THE_CODE
    assert _begins(stands_from=LOG_TIME[3]).n == 4
    assert _begins(stands_from=None) == S.NO_CODE_TIME


def test_a_stay_at_the_first_row_needs_the_birth_within_the_log_and_the_code():
    first = LOG[4:]
    assert _begins(first).n == 0
    assert _begins(first, born=None) == S.NO_BIRTH
    assert _begins(first, stands_from=BORN + datetime.timedelta(seconds=1)) == S.BEFORE_THE_CODE
    assert _begins(first, kept="2026-12-02 00:00:00") == _begins(first, kept=None) == S.BEFORE_THE_LOG
    assert _begins(kept="2026-12-01 10:00:00", born=None).n == 4  # the row before R shows the change


def test_a_row_with_no_host_an_unfollowed_attribute_and_an_empty_log_are_named():
    for host in (None, ""):
        assert _begins([*LOG[:4], ("pending", LOG[4][1], host)]) == S.NO_HOST
    assert _begins(followed=None) == _begins(attribute=OLD) == S.NOT_FOLLOWED
    assert _begins([]) == R.NO_HISTORY_LAID


def test_a_value_the_stay_does_not_hold_is_refused():
    assert _begins(value="ready") == S.NOT_THE_STAY


LOG_TIME = [datetime.datetime.fromisoformat(t) for _, t, _ in LOG]


# --- T-2: the pass that wrote the row ---

SKEW = datetime.timedelta(seconds=5)
T0 = datetime.datetime(2026, 12, 2, 9, 0, 0, 400000)
BEFORE, REACHED = ("start", "binds"), ("done",)


def _at(seconds: float) -> datetime.datetime:
    return T0 + datetime.timedelta(seconds=seconds)


def _cut(*lines: tuple[str, float], row: str = THIS_ROW, file: str = "f") -> tuple[S.Pass, ...]:
    """The passes of *lines*, which stand in *file* as they are given."""
    placed = [Placement(site, _at(t), row, f"{site}@{t}", (file, n)) for n, (site, t) in enumerate(lines)]
    return S.passes("recorder", placed, BEFORE, REACHED)


def _begun(*others: tuple[float, str], at: datetime.datetime = T0) -> S.Beginning:
    """R at *at* on m3, among *others*' rows (seconds from T0, host)."""
    made = [R.HistoryRow("x", _at(t), R.RowsToken(1, "rows.json", f"/{n}"), host) for n, (t, host) in enumerate(others)]
    own = R.HistoryRow("pending", at, R.RowsToken(1, "rows.json", "/r"), "m3")
    rows = tuple(sorted([*made, own], key=lambda one: one.time))
    return S.Beginning(own, rows.index(own), rows, ())


def _match(begun: S.Beginning, found: Sequence[S.Pass], loose: Sequence[datetime.datetime] = (),
           may_be: Sequence[S.Pass] = ()) -> S.Match:  # fmt: skip
    return S.matched(begun, found, SKEW, may_be=may_be, loose=loose)


def test_a_pass_runs_from_its_last_line_before_the_target_to_its_first_past_it():
    one, two = _cut(("start", 0), ("binds", 1), ("done", 2), ("start", 2), ("done", 3))
    assert (one.after, one.by, one.evidence) == (_at(1), _at(2), ("start@0", "binds@1", "done@2"))
    assert (two.after, two.by) == (_at(2), _at(3))  # two lines of one time, in the file's order
    assert _cut(("done", 0)) == ()  # whose start is not held
    assert _cut(("start", 0), ("done", 1), row=OTHER_ROW) == ()
    assert _cut(("other", 0), ("start", 1), ("other", 2))[0].evidence == ("start@1",)


def test_passes_begun_at_once_have_no_end():
    one, two = _cut(("start", 0), ("start", 1), ("binds", 1.5), ("done", 2))
    assert [(p.after, p.by) for p in (one, two)] == [(_at(0), None), (_at(1), None)]
    one, two = _cut(("start", 0), ("binds", 0.5), ("start", 1), ("binds", 1.5))
    assert (one.after, two.after) == (_at(0), _at(1))  # whose the lines between are is not known
    assert _cut(("start", 0), ("start", 1), ("done", 2), ("start", 3), ("done", 4))[2].by == _at(4)
    alone = _cut(("start", 0), ("binds", 1))
    assert [(p.after, p.by) for p in alone] == [(_at(1), None)]


def test_as_many_passes_as_rows_are_matched_in_order():
    begun = _begun((-3, "m3"), (4, "m3"), (0.1, "m9"))
    found = _cut(("start", -3.1), ("done", -2.9), ("start", -0.1), ("done", 0.1), ("start", 3.9), ("done", 4.1))
    got = _match(begun, found)
    assert got.one == found[1] and got.why is None and got.may == found  # each alone may hold R's time
    # clocks 4 s apart, in order still: the pass whose own time is nearest R is the wrong one
    shifted = _cut(("start", 0.9), ("done", 1.1), ("start", 3.9), ("done", 4.1), ("start", 7.9), ("done", 8.1))
    assert _match(begun, shifted).one == shifted[1]


def test_rows_and_passes_beyond_the_skew_are_joined_through_one_another():
    """The row 9 s before R is out of R's own reach, and the pass between the two may be either's."""
    begun = _begun((-9, "m3"))
    between = _cut(("start", -4.6), ("done", -4.5))
    assert _match(begun, between).why == S.FEWER
    both = _cut(("start", -9.1), ("done", -9), ("start", -4.6), ("done", -4.5))
    assert _match(begun, both).one == both[1]
    apart = _cut(("start", -11), ("done", -10.9), ("start", 0), ("done", 0.1))
    assert _match(begun, apart).one == apart[1]


def test_a_pass_that_wrote_no_row_or_one_not_held_leaves_no_match():
    begun = _begun((-3, "m3"))
    three = _cut(("start", -3.1), ("done", -2.9), ("start", -2), ("done", -1.9), ("start", 0), ("done", 0.1))
    assert (_match(begun, three).one, _match(begun, three).why, len(_match(begun, three).may)) == (None, S.MORE, 3)
    assert _match(begun, three[:1]).why == S.FEWER
    assert _match(begun, ()) == S.Match(None, (), S.NONE_NEAR)


def test_a_pass_stands_where_lines_are_not_missing_though_none_is_matched():
    """A write rolled back and made again within seconds: two passes, one row, and every line held."""
    begun, again = _begun(), _cut(("start", -1.8), ("done", -1.7), ("start", 0), ("done", 0.1))
    crossed = (S.Pass("recorder", _at(-0.5), _at(1.5)), S.Pass("recorder", _at(0), _at(0.5)))
    for got, why in ((_match(begun, again[1:]), None), (_match(begun, again), S.MORE), (_match(_begun((1, "m3")), crossed), S.OVERLAP),
                     (_match(begun, (), [_at(0)]), S.MAY_BE_ONE), (_match(begun, again, [_at(1)]), S.MAY_BE_ONE)):  # fmt: skip
        assert (got.why, got.stands) == (why, True)
    for got, why in ((_match(begun, ()), S.NONE_NEAR), (_match(_begun((-3, "m3")), again[1:]), S.FEWER),
                     (S.Match(None, (), S.NOT_ITS_TIME), S.NOT_ITS_TIME)):  # fmt: skip
        assert (got.why, got.stands) == (why, False)


def test_one_pass_missing_and_one_not_committed_make_a_wrong_match():
    """R1734 1: equal numbers, and the pass matched is not the row's.  Nothing here can see it, so a match rests on
    every pass being held, and says only "may be it" until that is shown."""
    begun = _begun((-3, "m3"))
    held = _cut(("start", -3.1), ("done", -2.9), ("start", -2), ("done", -1.9))  # R's own is missing, -2 not committed
    assert _match(begun, held).one == held[1]


def test_a_second_writing_of_the_row_on_another_host_is_not_counted():
    """2026-10-29: a run printed start and done and never committed; another host wrote the row 52 s later."""
    begun = _begun()
    here = _cut(("start", 0), ("done", 0.1))
    assert _match(begun, here).one == here[0]  # the run of R's own host; the other host's lines are not handed in
    assert _match(_begun((-52, "m9")), here).one == here[0]


def test_two_passes_at_once_are_not_ordered():
    begun = _begun((1, "m3"))
    crossed = (S.Pass("recorder", _at(-0.5), _at(1.5)), S.Pass("recorder", _at(0), _at(0.5)))
    assert _match(begun, crossed).why == S.OVERLAP
    assert _match(begun, _cut(("start", 0), ("start", 1), ("done", 2))).why == S.OVERLAP
    touching = _cut(("start", 0), ("done", 1), ("start", 1), ("done", 2))  # one after the other in one millisecond
    assert _match(begun, touching).one == touching[0]
    last = _cut(("start", 0), ("done", 0.1), ("start", 1))  # the last one unfinished: the order stands
    assert _match(begun, last).one == last[0]


def test_two_passes_of_one_file_stand_by_their_places_and_of_two_files_by_times_far_apart():
    """A stamp is taken before its line is written, so in one file the later line may bear the earlier one."""
    begun = _begun((0.002, "m3"))
    back = _cut(("start", 0.001), ("done", 0.002), ("start", 0), ("done", 0.001))
    assert back[0].after == _at(0) and _match(begun, back).one == back[1]  # by its place the first
    # in two files their stamps would have to lie further apart than passes that hang together do
    begun, first, second = _begun((3, "m3")), (("start", -1), ("done", 0)), (("start", 3), ("done", 4))
    assert _match(begun, _cut(*first, *second)).one is not None
    got = _match(begun, [*_cut(*first), *_cut(*second, file="g")])
    assert (got.one, got.why) == (None, S.OVERLAP)


def test_a_pass_that_cannot_have_written_the_row_in_its_place_is_refused():
    """Three rows and three passes, R's place taken by a pass over the skew later: some pass is missing, some extra."""
    begun = _begun((-3, "m3"), (4, "m3"))
    found = _cut(("start", 0), ("done", 0.1), ("start", 5.1), ("done", 5.2), ("start", 6), ("done", 6.1))
    assert (_match(begun, found).one, _match(begun, found).why, _match(begun, found).may) == (
        None, S.NOT_ITS_TIME, found[:1])  # fmt: skip


def test_a_line_near_the_row_tied_to_none_leaves_no_match():
    begun, found = _begun(), _cut(("start", 0), ("done", 0.1))
    assert _match(begun, found, [_at(4)]).why == S.MAY_BE_ONE
    assert _match(begun, found, [_at(-6), _at(6)]).one == found[0]


def test_a_line_that_may_be_another_prints_only_widens():
    """R1766 3: counted as a pass it could make the numbers equal by accident; it stands among those that may be."""
    begun, clean = _begun(), _cut(("start", 0), ("done", 0.1))
    assert _match(begun, clean).one == clean[0]
    lines = [Placement("start", _at(1), MAY_BE_THIS_ROW, "m"), Placement("done", _at(2), THIS_ROW, "t")]
    assert S.passes("recorder", lines, BEFORE, REACHED) == ()  # no pass of its own from such a line
    unsure = S.passes("recorder", lines, BEFORE, REACHED, (THIS_ROW, MAY_BE_THIS_ROW))
    got = _match(begun, clean, may_be=unsure)
    assert (got.one, got.why, got.may) == (None, S.MAY_BE_ONE, (clean[0], unsure[0]))
    # two rows and one pass, with one more that may be: equal numbers by accident, and still no match
    two = _begun((1.5, "m3"))
    assert _match(two, clean, may_be=unsure).one is None
    far = (S.Pass("recorder", _at(60), _at(61)),)
    assert _match(begun, clean, may_be=far).one == clean[0]


def test_a_time_with_no_fraction_is_any_of_its_second():
    whole = datetime.datetime(2026, 12, 2, 9, 0, 0)
    late = (S.Pass("recorder", whole + SKEW + datetime.timedelta(seconds=0.9), None),)
    assert _match(_begun(at=whole), late).one == late[0]
    assert _match(_begun(at=whole + datetime.timedelta(microseconds=1)), late).why == S.NONE_NEAR


def test_a_match_says_over_which_time_its_rows_and_passes_were_counted():
    """A line missing there makes a wrong one: from the first pass or row to the last, the skew at both ends."""
    before, after = _cut(("start", -4), ("done", -3)), _cut(("start", 3), ("done", 4))
    assert _match(_begun(), before).until == _at(5) and _match(_begun(), after).until == _at(9)
    two = _match(_begun((-2, "m3")), _cut(("start", -4), ("done", -3), ("start", 0), ("done", 1)))
    assert two.until == _at(6)
    assert _match(_begun(), ()).until is None


def test_each_pass_left_a_row_where_as_many_rows_as_passes_hang_together():
    """3.15.142, C: by number, over all that hang together by the clocks, whatever each took from its line to its row."""
    rows = [R.HistoryRow("x", _at(t), R.RowsToken(1, "rows.json", f"/{t}"), "m3") for t in (0, 3, 40)]
    over = (_at(-1), _at(60))

    def each(*found, of=rows, over=over):
        return S.each_left_a_row(of, found, SKEW, over)

    a, b, late = (S.Pass("rec", _at(t), _at(t + 0.5), first=_at(t)) for t in (-0.1, 2.9, 39.9))
    assert each(a, b, late) and each()
    assert not each(a, b, late, S.Pass("rec", _at(1), _at(1.5), first=_at(1)))
    # one row to spare hides none: it hangs together with its own pass, begun long before
    slow = S.Pass("rec", _at(-60), _at(0.1), first=_at(-60))
    assert each(slow, b, late) and not each(slow, b, S.Pass("rec", _at(1), _at(1.5), first=_at(1)), late)
    # one that is not seen to end may have written any row from its line on
    assert not each(S.Pass("rec", _at(-60), None, first=_at(-60)), a, b, late)
    # what does not hang together with a pass begun in the time asked about is of no matter
    alone = S.Pass("rec", _at(-60), _at(-59), first=_at(-60))
    assert each(alone, a, b, late) and not each(alone, a, b, late, over=(_at(-60), _at(60)))
    assert each(a, b, over=(_at(50), _at(60))) and not each(alone, over=(_at(-90), _at(-60)))


def test_the_candidates_own_passes_are_every_one_that_may_hold_the_time():
    found = (S.Pass("a", _at(-1), _at(1)), S.Pass("b", _at(-9), _at(-6)), S.Pass("c", _at(4), None))
    assert S.holding(_begun(), found, SKEW) == (found[0], found[2])


# --- T-3: the calls that may have recorded the row ---


def _in(file: str, *lines: tuple[str, float, int], by_def: str = "mover") -> tuple[S.Pass, ...]:
    placed = [Placement(site, _at(t), THIS_ROW, None, (file, offset)) for site, t, offset in lines]
    return S.passes(by_def, placed, BEFORE, REACHED)


OWN = _in("f", ("start", 0, 100), ("done", 0, 101), by_def="recorder")[0]


def test_a_defs_pass_holds_the_recorders_by_the_files_order():
    """All four lines bear one time: in one file the order says which pass is within which."""
    around, before, after = (
        _in("f", ("start", 0, 90), ("done", 0, 110))[0], _in("f", ("start", 0, 90), ("done", 0, 95))[0],
        _in("f", ("start", 0, 105), ("done", 0, 110))[0])  # fmt: skip
    assert [one.may_hold(OWN, SKEW) for one in (around, before, after)] == [True, False, False]
    # it goes on past its target before the recorder's last line
    assert not _in("f", ("start", 0, 90), ("done", 0, 100))[0].may_hold(OWN, SKEW)
    # the last line before the target counts, not the first
    assert not _in("f", ("start", 0, 90), ("binds", 0, 102), ("done", 0, 110))[0].may_hold(OWN, SKEW)


def test_in_two_files_the_times_decide_only_where_they_lie_far_apart():
    def holds(first: float, last: float) -> bool:
        return _in("g", ("start", first, 1), ("done", last, 2))[0].may_hold(OWN, SKEW)

    assert holds(0, 0) and holds(-1, 1)
    assert holds(9.9, 11) and holds(-11, -9.9)  # one host's clock, which may have moved
    assert not holds(10.1, 11) and not holds(-11, -10.1)
    placeless = S.Pass("mover", _at(0), _at(0))
    assert placeless.may_hold(OWN, SKEW)


def test_a_pass_with_no_line_past_its_call_may_hold_any_later_one():
    unfinished = _in("f", ("start", -60, 5))[0]
    assert unfinished.by is None and unfinished.may_hold(OWN, SKEW)
    own = _in("f", ("start", 0, 100), by_def="recorder")[0]  # the recorder's pass itself not seen to end
    assert _in("f", ("start", -1, 90), ("done", 1, 110))[0].may_hold(own, SKEW)
    assert not _in("f", ("start", -1, 90), ("done", 0, 99))[0].may_hold(own, SKEW)


def test_a_pass_surely_holds_one_it_is_seen_around():
    around = _in("f", ("start", 0, 90), ("done", 0, 110))[0]
    assert around.holds(OWN, SKEW) and around.may_hold(OWN, SKEW)
    # it may hold one where an end is not seen, or where the times of two files lie near, and does not surely
    for one, inner in ((_in("f", ("start", 0, 90))[0], OWN), (around, _in("f", ("start", 0, 100), by_def="recorder")[0]),
                       (_in("g", ("start", -9.9, 1), ("done", 11, 2))[0], OWN),
                       (_in("g", ("start", -11, 1), ("done", 9.9, 2))[0], OWN)):  # fmt: skip
        assert one.may_hold(inner, SKEW) and not one.holds(inner, SKEW)
    assert _in("g", ("start", -10.1, 1), ("done", 10.1, 2))[0].holds(OWN, SKEW)
    assert not _in("f", ("start", 0, 105), ("done", 0, 110))[0].holds(OWN, SKEW)
    assert not _in("f", ("start", 0, 90), ("done", 0, 95))[0].holds(OWN, SKEW)


def _call(site: str, statements: Sequence[str], *found: S.Pass) -> S.Call:
    return S.Call(site, tuple(statements), found)


def test_a_call_keeps_its_passes_that_may_hold_the_recorders_and_stays_where_it_has_none():
    """R1775 2: a def that prints nothing of the row, or whose passes seen are other ones, may have made the call."""
    around = _in("f", ("start", -1, 90), ("done", 1, 110))[0]
    over = _in("f", ("start", -2, 1), ("done", -1, 2))[0]  # within the skew of R's time, and past before the recorder
    kept = S.recorded(_begun(), [_call("h1", ["s1"], over, around), _call("h2", ["s2"], over)], SKEW, OWN)
    assert [(call.site, call.passes) for call in kept] == [("h1", (around,)), ("h2", ())]
    assert S.Recorded(kept, True, S.NOT_RUN, ()).seen == ("s1",)
    # without a pass of the recorder's the calls are tried against the row's time
    near, far = S.Pass("a", _at(4), None), S.Pass("b", _at(6), None)
    kept = S.recorded(_begun(), [_call("h1", ["s1"], near), _call("h2", ["s2"], far)], SKEW, None)
    assert [call.passes for call in kept] == [(near,), ()]


AROUND = _in("f", ("start", -1, 90), ("done", 1, 110))[0]


def _who(*calls: S.Call, own: Optional[S.Pass] = OWN, others: Sequence[S.Pass] = (), ran: Sequence[str] = ("h1",)) -> Any:
    return S.made(calls, own, others, SKEW, lambda call, one: call.site in ran)


def test_the_pass_that_made_the_row_is_the_one_that_ran_its_call_around_the_recorders_alone():
    """3.15.142: no other call is asked about, seen or not."""
    mine, other = _call("h1", ["s1"], AROUND), _call("h2", ["s2"], AROUND)
    for calls in ((mine,), (mine, other), (other, mine), (mine, _call("h2", ["s2"]))):
        assert _who(*calls) == (mine, AROUND)
    assert _who(mine, own=None) == S.NO_MATCH and _who(mine, ran=()) == S.NOT_RUN
    for calls in ((), (_call("h1", ["s1"]),), (_call("h1", ["s1"], _in("f", ("start", -1, 90))[0]),)):
        assert _who(*calls) == S.HELD_BY_NONE  # not seen, or not seen to go on past the recorder's last line
    assert _who(mine, other, ran=("h1", "h2")) == S.TWO_RAN  # each made one, and there is only one


def test_a_pass_that_may_hold_another_of_the_recorders_is_not_the_one():
    """The one it made may be the other, whose row was undone or is not of the asked time."""
    mine = _call("h1", ["s1"], AROUND)
    inside = _in("f", ("start", 0, 102), ("done", 0, 103), by_def="recorder")[0]
    open_ = _in("f", ("start", 0, 102), by_def="recorder")[0]
    line = S.Pass(None, _at(0.5), _at(0.5))  # one that names the id and is not surely the row's
    for other in (inside, open_, line):
        assert _who(mine, others=[other]) == S.HELD_BY_NONE
    far = _in("f", ("start", 2, 120), ("done", 2, 121), by_def="recorder")[0]
    assert _who(mine, others=[far]) == (mine, AROUND)


RULE = (("a rule with no key", None), ("a-key", "assumed"))


def _made(**parts: Any) -> S.Made:
    return S.Made(**{"site": "h1", "by": AROUND, "statements": ("s1",), "alone": (), "matched": "the row count", "row": (),
                     **parts})  # fmt: skip


def test_one_statement_is_named_where_the_call_that_made_the_row_is_shown_whole():
    """R1781: another def's write may be the last (alone); R1783: a statement that matched no row wrote nothing; 3.15.141:
    it may have taken another row; and a call that records what its def did not write leaves it open."""
    assert S.Recorded((), True, _made(), ()).one == "s1"
    for parts in ({"alone": None}, {"matched": None}, {"row": None}, {"statements": ()}, {"statements": ("s1", "s2")}):
        assert S.Recorded((), True, _made(**parts), ()).one is None
    assert S.Recorded((), False, _made(), ()).one is None  # a statement or a recorder may be missing
    assert S.Recorded((), True, _made(), ("a file not asked",)).one is None  # or a line of the two defs
    assert S.Recorded((_call("h1", ["s1"], AROUND),), True, S.NOT_RUN, ()).one is None
    on = {"alone": RULE, "row": (("same", "assumed"),), "rests": (("whole", "holds"), RULE[1])}
    rests = S.Recorded((), True, _made(**on), ()).rests
    assert rests == (*RULE, ("whole", "holds"), ("same", "assumed"))
    assert S.Recorded((), True, _made(alone=None, row=None), ()).rests == ()
    assert S.Recorded((), True, S.NO_MATCH, ()).rests == ()


def test_a_pass_keeps_where_each_of_its_lines_stands():
    (one,) = _in("f", ("start", 0, 100), ("binds", 0, 104), ("done", 1, 110))
    assert one.places == (("f", 100), ("f", 104), ("f", 110)) and (one.after_place, one.by_place) == one.places[1:]
    assert one.sites == ("start", "binds", "done")
    (open_,) = _in("f", ("start", 0, 100))
    assert open_.places == (("f", 100),)
    assert S.passes("mover", [Placement("start", _at(0), THIS_ROW)], ["start"], ["done"])[0].places == ()
