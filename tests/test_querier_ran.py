"""RAN (bamboo.querier.ran), increment RAN-a: came / reached / not-seen per span for the asked row (design 3.15.101;
R1573 - R1576).  Fakes of RECORDS' Coverage; the placements' rows as PLACE's tie gives them."""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from typing import Any

import pytest

from bamboo.codemap.panda.logfiles import LogFile
from bamboo.querier import logrecords as L
from bamboo.querier import place as P
from bamboo.querier import ran as R

T = datetime.datetime(2026, 12, 19, 17, 0, 0)
W = (T, T + datetime.timedelta(hours=1))


def _t(minutes: int) -> datetime.datetime:
    return T + datetime.timedelta(minutes=minutes)


@dataclass(frozen=True)
class Cov:
    machine: str
    searched: tuple = ((W[0] - datetime.timedelta(hours=1), W[1] + datetime.timedelta(hours=1)),)
    unsearched: tuple = ()
    premises: tuple = ("host-clocks-in-step",)
    nothing_to_search: bool = False


LEVEL = ("log-level-debug", "assumed")
WHOLE = (Cov("m1"), Cov("m2"), Cov("m3", nothing_to_search=True))
FULL = R.FileAsked("panda-x.log", (LEVEL,), WHOLE)
BORN = R.Since(W[0], W[0])
EXPECTED = (R.Expected({"b1": {"x": (FULL,)}}, (("handler-settings-read", "holds"),)),)


def _file(coverage, *landing: tuple[str, str], file: str = "panda-x.log") -> R.FileAsked:
    return R.FileAsked(file, landing, coverage)


def _asked(*files: R.FileAsked, **more) -> tuple[R.Expected, ...]:
    """What was searched for the one print that tells, in *files* of its one logger's name."""
    return (R.Expected({"b1": {"x": files}}, **more),)


def _ran(placed=(), expected=EXPECTED, before=("b1",), reached_by=("r1",), unplaced=(), since=W[0],
         may_create=False, free=()) -> R.SpanAnswer:
    if not isinstance(since, R.Since):
        since = R.Since(since, since)
    return R.ran(W, since=since, may_create=may_create, before=before, reached_by=reached_by, placed=placed,
                 unplaced=unplaced, expected=expected, free=free)


def test_reached_and_came_count_only_records_tied_to_the_asked_row():
    """R1575: another row's run of the same def says nothing about this row."""
    assert _ran([R.Placement("r1", _t(5), R.THIS_ROW, "rec1")]).answer == R.REACHED
    assert _ran([R.Placement("b1", _t(5), R.THIS_ROW, "rec2")]).answer == R.CAME
    other = _ran([R.Placement("r1", _t(5), R.OTHER_ROW, "rec3")])
    assert other.answer == R.NOT_SEEN  # another row's reached_by record gives no reached; nothing of this row placed
    outside = _ran([R.Placement("r1", _t(90), R.THIS_ROW, "rec4")])
    assert outside.answer == R.NOT_SEEN


def test_came_and_reached_hold_over_w_only_and_not_seen_carries_to_a_sub_span():
    """R1573 2: a sub-span reading of came / reached is refused; not-seen carries over."""
    reached = _ran([R.Placement("r1", _t(5), R.THIS_ROW, "rec1")])
    assert reached.scope == R.SCOPE_W
    sub = (_t(10), _t(20))
    assert reached.in_sub_span(sub).answer == R.UNKNOWN and R.ONLY_IN_W in reached.in_sub_span(sub).reasons
    assert reached.in_sub_span(W).answer == R.REACHED
    assert _ran().in_sub_span(sub).answer == R.NOT_SEEN
    with pytest.raises(ValueError):
        reached.in_sub_span((_t(-5), _t(5)))


def test_a_refused_tie_or_a_print_with_no_identity_hole_is_unknown_never_not_seen():
    """R1575 / R1576: it may be this row's run."""
    refused = _ran([R.Placement("b1", _t(5), P.NOT_COVERED, "rec1")])
    assert refused.answer == R.UNKNOWN and refused.reasons == (P.NOT_COVERED,)
    no_hole = _ran([R.Placement("r1", _t(5), R.NO_ID_HOLE, "rec2")])
    assert no_hole.answer == R.UNKNOWN and no_hole.reasons == (R.NO_ID_HOLE,)
    # a line another print may have written says neither that the run came nor that it did not (3.15.123)
    for site in ("r1", "b1"):
        may = _ran([R.Placement(site, _t(5), R.MAY_BE_THIS_ROW, "rec3")])
        assert may.answer == R.UNKNOWN and may.reasons == (R.MAY_BE_THIS_ROW,)


def test_not_seen_names_what_it_rests_on():
    got = _ran()
    assert got.answer == R.NOT_SEEN and got.scope is None
    assert got.premises == (("handler-settings-read", "holds"), LEVEL, ("host-clocks-in-step", "assumed"))


def test_not_seen_is_refused_naming_each_gap():
    """R1573 3, in record.py's words: a file not asked, a machine's list cut, a truncated read in the span, a part no
    stretch covers; a print A1 did not ask, and one with no file."""
    def one(coverage) -> R.SpanAnswer:
        return _ran(expected=_asked(_file(coverage)))

    assert one(None).reasons == (f"{R.NOT_ASKED}: panda-x.log",)
    cut = Cov("m1", searched=(), unsearched=((W[0], W[1], "machine-status list cut"),))
    assert one((cut,)).reasons == ("panda-x.log: m1: machine-status list cut", f"panda-x.log: m1: {R.NOT_SEARCHED}")
    truncated = Cov("m1", unsearched=((_t(10), _t(12), "truncated"),))
    assert one((truncated,)).reasons == ("panda-x.log: m1: truncated",)
    assert one((Cov("m0"), truncated)).answer == R.UNKNOWN  # one machine searched whole does not stand for another
    half = Cov("m1", searched=((W[0], _t(30)),))
    assert one((half,)).reasons == (f"panda-x.log: m1: {R.NOT_SEARCHED}",)
    assert _ran(expected=_asked(_file(WHOLE), not_asked="no literal")).reasons == (f"{R.NOT_ASKED}: no literal",)
    for names in ({}, {"x": ()}, {"x": (FULL,), "y": ()}):
        assert _ran(expected=(R.Expected({"b1": names}),)).reasons == (f"{R.FILES_HOW}: none",)
    # an unsearched part outside the span is no gap
    before_w = Cov("m1", unsearched=((W[0] - datetime.timedelta(hours=2), W[0] - datetime.timedelta(hours=1),
                                      "truncated"),))
    assert one((before_w,)).answer == R.NOT_SEEN


def _in_record_form(*files: dict) -> R.SpanAnswer:
    """RAN over what coverage() reads of a record of record.py's, whose times are whole seconds, each cut down."""
    ask = {"name": "panda-x.log", "service": "unsettled", "machine": None, "strings": ["id=1"],
           "window": [f"{W[0]}", f"{W[1]}"], "whole_records": True}  # fmt: skip
    machines = {"m1": {"status": "listed", "files": [
        {"file": f"panda-x.log-{n}", "status": "answered", "records": [], "covers_from": "mtime", "covers_to": "rotation",
         **one} for n, one in enumerate(files)]}}  # fmt: skip
    line = L.RecordLine(L.Token("q0", 1, "records-r1.jsonl", 1), {"ask": ask, "round": 1, "machines": machines})
    return _ran(expected=_asked(_file(L.coverage(line, {"m1": "log-times-utc"}))))


BEFORE, AFTER_W = f"{W[0] - datetime.timedelta(hours=5)}", f"{W[1] + datetime.timedelta(hours=1)}"


def test_the_files_of_a_machine_that_meet_at_a_rotation_leave_no_gap():
    """The next file starts at the very second the last one ends, its margin off.  A day's rotation stands in nearly
    every span."""
    met = _t(30)
    old = {"covers": [BEFORE, f"{met + datetime.timedelta(seconds=600)}"], "margin_s": 600}
    live = {"covers": [f"{met}", AFTER_W], "covers_to": "asked", "covers_from": "rotation"}
    assert _in_record_form(old, live).answer == R.NOT_SEEN
    assert _in_record_form(live, old).answer == R.NOT_SEEN  # in whichever order they stand
    gap = ("panda-x.log: m1: not-covered", f"panda-x.log: m1: {R.NOT_SEARCHED}")
    for later in (1, 2, 60):  # a second that neither file is known to hold
        late = {**live, "covers": [f"{met + datetime.timedelta(seconds=later)}", AFTER_W]}
        assert _in_record_form(old, late).reasons == gap
    cut = {**live, "truncated": True, "searched": [[f"{met}", f"{_t(40)}"]]}
    assert _in_record_form(old, cut).reasons == gap


def test_the_second_of_the_line_a_read_began_at_is_searched_only_where_another_file_holds_it():
    began = _t(30)
    live = {"covers": [f"{began}", AFTER_W], "covers_from": "first_stamp", "covers_to": "asked"}
    for ended, answer in ((began, R.UNKNOWN), (began + R.SECOND, R.NOT_SEEN), (_t(31), R.NOT_SEEN)):
        old = {"covers": [BEFORE, f"{ended + datetime.timedelta(seconds=600)}"], "margin_s": 600}
        assert _in_record_form(old, live).answer == answer
    early = {**live, "covers": [f"{W[0] - R.SECOND}", AFTER_W]}  # begun before the window, as record.py asks for it
    assert _in_record_form(early).answer == R.NOT_SEEN == _in_record_form({**early, "covers_from": "rotation"}).answer
    assert _in_record_form({**live, "covers": [f"{W[0]}", AFTER_W]}).answer == R.UNKNOWN


@pytest.mark.parametrize("last", ["rotation", "asked", "end_stamp"])
def test_the_second_in_which_the_last_file_ends_is_not_searched(last: str):
    """A rotation's second may have lines in a file that is not there; of the second of a line not read some lines were
    read and some not; that in which the live file was asked for went on."""
    def ending(at: datetime.datetime) -> R.SpanAnswer:
        return _in_record_form({"covers": [BEFORE, f"{at}"], "covers_to": last, "covers_from": "mtime"})

    assert ending(W[1] + R.SECOND).answer == R.NOT_SEEN
    assert ending(W[1]).reasons == ("panda-x.log: m1: not-covered", f"panda-x.log: m1: {R.NOT_SEARCHED}")


@pytest.mark.parametrize(("span", "seen"), [
    ((0, 0), True), ((0, 0.9), True), ((-0.1, 0), False), ((59.4, 60.9), True), ((59.4, 61), False), ((61, 61), False),
    ((60.5, 60.9), True), ((30.5, 30.5), True)])  # fmt: skip
def test_a_stretch_holds_each_whole_second_to_its_last(span: tuple[float, float], seen: bool):
    """Of a stretch from the first second to the sixtieth: the times of a span have parts of a second."""
    at = (T + datetime.timedelta(seconds=span[0]), T + datetime.timedelta(seconds=span[1]))
    whole = (T, T + datetime.timedelta(seconds=60))
    gaps, _premises = R._gaps(at, (Cov("m1", searched=(whole,)),))
    assert gaps == ([] if seen else [f"m1: {R.NOT_SEARCHED}"])
    assert bool(R._gaps(at, (Cov("m1", unsearched=((*whole, "not-covered"),)),))[0]) == (span[1] >= 0 and span[0] < 61)


def test_stretches_that_lie_in_one_another_or_in_no_order_are_read_as_one():
    def part(*minutes: tuple[int, int]) -> list[str]:
        return R._gaps(W, (Cov("m1", searched=tuple((_t(a), _t(b)) for a, b in minutes)),))[0]

    assert part((0, 60), (10, 20)) == part((30, 60), (0, 40)) == [] != part((0, 20), (30, 60))


def test_an_absence_is_read_over_a_file_of_every_name_the_logger_may_have():
    """3.15.139: a line is in the files of one of the names, and which one is the run's."""
    def over(**names) -> R.SpanAnswer:
        return _ran(expected=(R.Expected({"b1": names}),))

    other, missed = _file(WHOLE, file="panda-y.log"), _file(None, file="panda-z.log")
    assert over(x=(FULL,), y=(other,)).answer == R.NOT_SEEN
    assert over(x=(FULL,), y=(missed,)).reasons == (f"{R.NOT_ASKED}: panda-z.log",)
    # one file of a name is enough, each of them holds the line; what an answer rests on is that file's
    either = over(x=(missed, _file(WHOLE, ("of y", "assumed"), file="panda-y.log")))
    assert either.answer == R.NOT_SEEN and ("of y", "assumed") in either.premises
    assert over(x=(missed, _file(None))).reasons == (f"{R.NOT_ASKED}: panda-z.log", f"{R.NOT_ASKED}: panda-x.log")


def test_one_print_that_tells_is_enough_and_one_that_does_not_keeps_nothing_back():
    both, asked = ("b0", "b1"), _asked(FULL)
    assert _ran(before=both, expected=asked).answer == R.NOT_SEEN  # b0 names no row, or lands nowhere for sure
    assert _ran(before=both, expected=(R.Expected({"b0": {"x": (_file(None),)}}), *asked)).answer == R.NOT_SEEN
    assert _ran(before=("b0",), expected=asked).reasons == (R.NOT_TELLING,)
    none = _ran(before=both, expected=_asked(_file(None)))
    assert none.reasons == (f"{R.NOT_ASKED}: panda-x.log",)  # what is missing is said of the one that would tell
    # a line of this row at the print that does not tell says that a run came all the same, or may have
    came = _ran([R.Placement("b0", _t(5), R.THIS_ROW, "rec")], before=both, expected=asked)
    assert came.answer == R.CAME
    assert _ran([R.Placement("b0", _t(5), R.NO_ID_HOLE, "rec")], before=both, expected=asked).answer == R.UNKNOWN


def test_not_seen_looks_for_a_run_that_started_before_the_span():
    """3.15.111 (M1b's walk: ten runs a machine stood across the left edge): a before-print before the span with the
    write inside it.  Not-seen is read from the earliest time a run on this row could have started."""
    birth = _t(-30)
    assert _ran(since=birth).answer == R.NOT_SEEN
    before = _ran([R.Placement("b1", _t(-1), R.THIS_ROW, "rec1")], since=birth)
    assert before.answer == R.UNKNOWN and before.reasons == (R.RUN_BEFORE_SPAN,) and before.evidence == ("rec1",)
    # its reached_by print before the span does not lift it: two runs' lines do not pair up
    ended = [R.Placement("b1", _t(-2), R.THIS_ROW, "rec1"), R.Placement("r1", _t(-1), R.THIS_ROW, "rec2")]
    assert _ran(ended, since=birth).reasons == (R.RUN_BEFORE_SPAN,)
    # another row's run, and one before the row's birth, say nothing of this row's
    assert _ran([R.Placement("b1", _t(-1), R.OTHER_ROW, "rec1")], since=birth).answer == R.NOT_SEEN
    # what is not known before the span blocks it as inside: a refused tie, an unplaced record, a part not searched
    assert _ran([R.Placement("b1", _t(-1), P.NOT_COVERED, "rec1")], since=birth).reasons == (P.NOT_COVERED,)
    assert _ran(unplaced=[R.Unplaced(_t(-1), "rec9")], since=birth).reasons == (R.UNPLACED_IN_SPAN,)
    asked = _asked(_file((Cov("m1", searched=(W,)),)))
    assert _ran(expected=asked).answer == R.NOT_SEEN
    assert _ran(expected=asked, since=birth).reasons == (f"panda-x.log: m1: {R.NOT_SEARCHED}",)
    # a run seen in the span is still seen
    seen = [R.Placement("b1", _t(-1), R.THIS_ROW, "rec1"), R.Placement("r1", _t(5), R.THIS_ROW, "rec2")]
    assert _ran(seen, since=birth).answer == R.REACHED
    with pytest.raises(ValueError):
        _ran(since=_t(1))


def test_a_run_is_looked_for_from_the_identitys_first_birth_not_the_present_tables_insert():
    """R1681: a job created at -30 stands in jobsDefined4 and moves to jobsActive4 at -5.  A run that printed at -10 may
    write in the span.  Looked for from the move on it would be not-seen, so that is refused; from the birth it is
    found."""
    created, moved = _t(-30), _t(-5)
    printed = [R.Placement("b1", _t(-10), R.THIS_ROW, "rec1")]
    with pytest.raises(ValueError):
        R.Since(moved, created)
    assert _ran(printed, since=R.Since(created, created)).reasons == (R.RUN_BEFORE_SPAN,)
    # a later start stands only with what shows it, and the answer names that
    restart = R.Since(moved, created, shown="restart-rec")
    got = _ran(printed, since=restart)
    assert got.answer == R.NOT_SEEN and "restart-rec" in got.premises
    # earlier than the birth is allowed: the clocks' skew widens it
    assert _ran(since=R.Since(_t(-31), created)).answer == R.NOT_SEEN


def test_a_target_whose_def_may_create_the_row_gives_no_not_seen():
    """3.15.112: the run that creates the row prints before the row's birth, where nothing is looked for."""
    assert _ran(may_create=True).reasons == (R.RUN_MAY_CREATE,)
    assert _ran([R.Placement("r1", _t(5), R.THIS_ROW, "rec1")], may_create=True).answer == R.REACHED


def test_not_seen_needs_the_prints_level_known_to_be_logged():
    """3.15.108 (R1672 4): a DEBUG print on a host that logs INFO is absent though its run came.  Not-seen rests on the
    file's landing: a key that holds or is assumed goes with the answer, and positive.stand judges it (R1677 2); on a
    broken one, or one with no verdict, there is no absence.  A run that was seen needs no level."""
    def level(verdict, placed=()) -> R.SpanAnswer:
        return _ran(placed, expected=_asked(_file(WHOLE, ("level-logged", verdict))))

    for verdict in ("assumed", "holds"):
        assert level(verdict).answer == R.NOT_SEEN and ("level-logged", verdict) in level(verdict).premises
    for verdict in ("broken", None):
        got = level(verdict)
        assert got.answer == R.UNKNOWN and got.reasons == (f"{R.LEVEL_UNKNOWN}: level-logged {verdict}",)
    assert level(None, [R.Placement("r1", _t(5), R.THIS_ROW, "rec1")]).answer == R.REACHED


@dataclass(frozen=True)
class Tells:
    """aims.Telling, as far as RAN reads it."""

    names: dict
    rests: tuple = (("a key", "assumed"),)
    side: str = R.BEFORE

    @property
    def files(self) -> dict:
        return {"b1": self.names}


def test_what_was_asked_of_a_print_that_tells_is_read_off_its_files_and_their_coverage():
    file = LogFile("panda-x.log", "followed", ("x",), (LEVEL,))
    one = R.Expected.of(Tells({"x": (file,)}), {"b1": {"panda-x.log": WHOLE}})
    assert one == R.Expected({"b1": {"x": (FULL,)}}, (("a key", "assumed"),))
    assert R.Expected.of_print("b1", {"x": (file,)}, {"b1": {"panda-x.log": WHOLE}}, (("a key", "assumed"),)) == one
    # of that print, and not of another whose line may stand in the same file
    other = _ran(expected=(R.Expected.of(Tells({"x": (file,)}), {"b2": {"panda-x.log": WHOLE}}),))
    assert other.reasons == (f"{R.NOT_ASKED}: panda-x.log",)
    # nor by an answer in which no machine speaks
    silent = _ran(expected=(R.Expected.of(Tells({"x": (file,)}), {"b1": {"panda-x.log": ()}}),))
    assert silent.answer != R.NOT_SEEN and silent.reasons == (f"panda-x.log: {R.NO_MACHINE}",)
    after = R.Expected.of(Tells({"x": (file,)}, side=R.AFTER), {})
    assert after.side == R.AFTER
    assert ("a key", "assumed") in _ran(expected=(one,)).premises
    unasked = _ran(expected=(R.Expected.of(Tells({"x": (file,)}), {}),))
    assert unasked.reasons == (f"{R.NOT_ASKED}: panda-x.log",)
    # a file whose landing the map does not know is none a telling print names (LogFiles.surely_in)
    with pytest.raises(TypeError):
        R.Expected.of(Tells({"x": (LogFile("panda-x.log", "followed", ("x",)),)}), {})


SIDES = pytest.mark.parametrize("side", [R.LOCKED, R.AFTER])


def _held(side: str, *files: Any, prints: tuple[str, ...] = ("a1",), **more: Any) -> tuple[R.Expected, ...]:
    """What was asked of the prints a run writes past while it holds the row."""
    return (R.Expected({one: {"x": files or (FULL,)} for one in prints}, (("a key", "assumed"),), side=side, **more),)


@SIDES
def test_a_line_printed_while_the_run_holds_the_row_is_missed_in_the_span_alone(side):
    """3.15.142: a run that wrote in the span printed it there.  Not-seen is then that none changed the row."""
    birth = R.Since(_t(-30), _t(-30))
    asked = _held(side, _file((Cov("m1", searched=(W,)),)))  # searched over the span, and not from the birth on
    got = _ran(expected=asked, since=birth, may_create=True, before=(), free=(("why free", "assumed"),))
    assert got.answer == R.NOT_SEEN and set(got.premises) == {
        ("a key", "assumed"), ("host-clocks-in-step", "assumed"), ("why free", "assumed")}  # fmt: skip
    # a run may have taken the row, and printed, before a span that begins at any time
    held = _ran(expected=asked, since=birth, before=(), free=None)
    assert held.answer == R.UNKNOWN and held.reasons == (R.MAY_BE_HELD, R.NO_BEFORE_PRINT)
    created = _ran(expected=asked, since=birth, may_create=True, free=None)
    assert created.reasons == (R.MAY_BE_HELD, R.RUN_MAY_CREATE)
    assert _ran(expected=(*asked, *EXPECTED), free=None).answer == R.NOT_SEEN
    # a run came before the span, or in it, and printed the line before the write alone: it wrote nothing in the span
    for at in (-1, 5):
        assert _ran([R.Placement("b1", _t(at), R.THIS_ROW, "rec1")], since=birth, expected=asked).answer == R.NOT_SEEN
    # one that reached the statement is seen, whatever it changed
    assert _ran([R.Placement("r1", _t(5), R.THIS_ROW, "rec1")], since=birth, expected=asked).answer == R.REACHED


@SIDES
def test_a_line_of_such_a_print_or_one_not_placed_leaves_no_absence(side):
    asked = _held(side)
    for row in (R.THIS_ROW, R.NO_ID_HOLE, P.NOT_COVERED):
        assert _ran([R.Placement("a1", _t(5), row, "rec1")], expected=asked, before=()).answer == R.UNKNOWN
        assert _ran([R.Placement("a1", _t(-5), row, "rec1")], since=R.Since(_t(-30), _t(-30)),
                    expected=asked, before=()).answer == R.NOT_SEEN  # fmt: skip
    assert _ran([R.Placement("a1", _t(5), R.OTHER_ROW, "rec1")], expected=asked, before=()).answer == R.NOT_SEEN
    assert _ran(unplaced=[R.Unplaced(_t(5), "rec9")], expected=asked, before=()).answer == R.UNKNOWN
    gap = _held(side, _file((Cov("m1", searched=((_t(3), W[1]),)),)))
    assert _ran(expected=gap, before=()).answer == R.UNKNOWN


@SIDES
def test_of_several_prints_one_of_which_each_run_passes_every_ones_line_is_missed(side):
    both = _held(side, prints=("a1", "a2"))
    assert _ran(expected=both, before=()).answer == R.NOT_SEEN
    for site in ("a1", "a2"):
        assert _ran([R.Placement(site, _t(5), R.THIS_ROW, "rec1")], expected=both, before=()).answer == R.UNKNOWN
    half = (R.Expected({"a1": {"x": (FULL,)}, "a2": {"x": (_file(None, file="panda-y.log"),)}}, side=side),)
    assert _ran(expected=half, before=()).answer == R.UNKNOWN
    # any side that tells is enough, and what holds the others back is told where none does
    assert _ran(expected=(*half, *EXPECTED)).answer == R.NOT_SEEN == _ran(expected=(*_asked(_file(None)), *both)).answer
    none = _ran(expected=(*half, *_asked(_file(None))))
    assert none.answer == R.UNKNOWN
    assert none.reasons == (f"{R.NOT_ASKED}: panda-y.log", f"{R.NOT_ASKED}: panda-x.log")


def test_a_record_of_the_asked_strings_not_placed_in_the_span_blocks_not_seen():
    """R1578: full coverage and no placed record, but one record in the span PLACE placed nowhere: it may be this
    row's print, so the answer is unknown, never not-seen; one outside the span blocks nothing."""
    got = _ran(unplaced=[R.Unplaced(_t(5), "rec9")])
    assert got.answer == R.UNKNOWN and got.reasons == (R.UNPLACED_IN_SPAN,) and got.evidence == ("rec9",)
    assert _ran(unplaced=[R.Unplaced(_t(90), "rec9")]).answer == R.NOT_SEEN
    # it does not touch a tied presence
    assert _ran([R.Placement("r1", _t(5), R.THIS_ROW, "rec1")], unplaced=[R.Unplaced(_t(6))]).answer == R.REACHED
    with pytest.raises(TypeError):
        R.ran(W, since=BORN, may_create=False, before=("b1",), reached_by=(), placed=(),  # type: ignore[call-arg]
              expected=EXPECTED, free=())
    with pytest.raises(TypeError):
        R.ran(W, may_create=False, before=("b1",), reached_by=(), placed=(), unplaced=(),  # type: ignore[call-arg]
              expected=EXPECTED, free=())
    with pytest.raises(TypeError):
        R.ran(W, since=BORN, before=("b1",), reached_by=(), placed=(), unplaced=(),  # type: ignore[call-arg]
              expected=EXPECTED, free=())
    with pytest.raises(TypeError):
        R.ran(W, since=BORN, may_create=False, before=("b1",), reached_by=(), placed=(),  # type: ignore[call-arg]
              unplaced=(), expected=EXPECTED)


def test_no_before_print_gives_unknown():
    assert _ran(before=()).reasons == (R.NO_BEFORE_PRINT,)


def test_a_reached_runs_write_is_persisted_only_by_a_committed_print_tied_to_the_row():
    """3.15.103 / R1596 2 / R1599: persisted means the transaction committed -- "rows matched unknown" -- and only a
    committed print tied to this row says so; anything else is unknown, naming why."""
    reached = R.Placement("r1", _t(5), R.THIS_ROW, "rec1")

    def write(*more: R.Placement, committed=("c1",)) -> R.SpanAnswer:
        return R.ran(W, since=BORN, may_create=False, before=("b1",), reached_by=("r1",), placed=[reached, *more],
                     unplaced=(), expected=EXPECTED, free=(), committed=committed)

    got = write(R.Placement("c1", _t(6), R.THIS_ROW, "rec2"))
    assert (got.answer, got.write, got.write_reasons, got.write_evidence) == (
        R.REACHED, R.PERSISTED, (R.ROWS_MATCHED_UNKNOWN,), ("rec2",))
    # a 0-row run: its "Not found" print tied in the same run changes nothing -- still rows matched unknown
    zero = write(R.Placement("c1", _t(6), R.THIS_ROW, "rec2"), R.Placement("n0", _t(5), R.THIS_ROW, "rec3"))
    assert (zero.write, zero.write_reasons) == (R.PERSISTED, (R.ROWS_MATCHED_UNKNOWN,))
    assert write(R.Placement("c1", _t(6), R.OTHER_ROW, "rec4")).write_reasons == (R.OTHER_ROW,)
    assert write(R.Placement("c1", _t(6), P.NOT_COVERED, "rec5")).write_reasons == (P.NOT_COVERED,)
    assert write(R.Placement("c1", _t(6), R.NO_ID_HOLE, "rec6")).write_reasons == (R.NO_ID_HOLE,)
    assert write(R.Placement("c1", _t(90), R.THIS_ROW, "rec7")).write_reasons == (R.COMMITTED_NOT_PLACED,)
    assert write(committed=()).write_reasons == (R.NO_COMMITTED,)
    assert all(one.write == R.WRITE_UNKNOWN for one in (write(), write(committed=())))
    # came and not-seen carry no write
    assert _ran([R.Placement("b1", _t(5), R.THIS_ROW, "rec8")]).write is None and _ran().write is None

