"""RAN (bamboo.querier.ran), increment RAN-a: came / reached / not-seen per span for the asked row (design 3.15.101;
R1573 - R1576).  Fakes of RECORDS' Coverage; the placements' rows as PLACE's tie gives them."""

from __future__ import annotations

import datetime
from dataclasses import dataclass

import pytest

from bamboo.codemap.panda.logfiles import LogFile, LogFiles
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


FULL = R.FileAsked("panda-x.log", R.FOLLOWED, (Cov("m1"), Cov("m2"), Cov("m3", nothing_to_search=True)))
EXPECTED = {"b1": R.Expected("b1", (FULL,), (("handlers-read", "assumed"),), landing=())}


def _ran(placed=(), expected=EXPECTED, before=("b1",), reached_by=("r1",), unplaced=()) -> R.SpanAnswer:
    return R.ran(W, before=before, reached_by=reached_by, placed=placed, unplaced=unplaced, expected=expected)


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


def test_not_seen_rests_on_every_file_searched_over_the_span_and_names_its_premises():
    got = _ran()
    assert got.answer == R.NOT_SEEN and got.scope is None
    assert set(got.premises) == {("handlers-read", "assumed"), "host-clocks-in-step"}


def test_not_seen_is_refused_naming_each_gap():
    """R1573 3, in record.py's words: a file not asked, a machine's list cut, a truncated read in the span, a part no
    stretch covers; a files answer neither followed nor stream; a print A1 did not ask."""
    def one(file: R.FileAsked) -> R.SpanAnswer:
        return _ran(expected={"b1": R.Expected("b1", (file,), landing=())})

    assert one(R.FileAsked("panda-x.log", R.FOLLOWED, None)).reasons == (f"{R.NOT_ASKED}: panda-x.log",)
    cut = Cov("m1", searched=(), unsearched=((W[0], W[1], "machine-status list cut"),))
    assert one(R.FileAsked("panda-x.log", R.FOLLOWED, (cut,))).reasons == (
        "panda-x.log: m1: machine-status list cut", f"panda-x.log: m1: {R.NOT_SEARCHED}")
    truncated = Cov("m1", unsearched=((_t(10), _t(12), "truncated"),))
    assert one(R.FileAsked("panda-x.log", R.FOLLOWED, (truncated,))).reasons == ("panda-x.log: m1: truncated",)
    half = Cov("m1", searched=((W[0], _t(30)),))
    assert one(R.FileAsked("panda-x.log", R.FOLLOWED, (half,))).reasons == (f"panda-x.log: m1: {R.NOT_SEARCHED}",)
    assert one(R.FileAsked("panda-x.log", "partly", (Cov("m1"),))).answer == R.UNKNOWN
    unasked = _ran(expected={"b1": R.Expected("b1", (), not_asked="no literal", landing=())})
    assert unasked.reasons == (f"{R.NOT_ASKED}: no literal",)
    # an unsearched part outside the span is no gap
    before_w = Cov("m1", unsearched=((W[0] - datetime.timedelta(hours=2), W[0] - datetime.timedelta(hours=1),
                                      "truncated"),))
    assert one(R.FileAsked("panda-x.log", R.FOLLOWED, (before_w,))).answer == R.NOT_SEEN


def test_not_seen_needs_the_prints_level_known_to_be_logged():
    """3.15.108 (R1672 4): a DEBUG print on a host that logs INFO is absent though its run came.  Not-seen rests on the
    files answer's landing: not said (a dump before the field) or resting on a key that does not hold, it is unknown;
    on nothing more, or on keys that hold, it stands and names them.  A run that was seen needs no level."""
    def level(landing, placed=()) -> R.SpanAnswer:
        return _ran(placed, expected={"b1": R.Expected("b1", (FULL,), landing=landing)})

    assert level(None).answer == R.UNKNOWN and level(None).reasons == (R.LEVEL_UNKNOWN,)
    for verdict in ("assumed", "broken"):
        got = level((("level-logged", verdict),))
        assert got.answer == R.UNKNOWN and got.reasons == (f"{R.LEVEL_UNKNOWN}: level-logged {verdict}",)
    assert level(()).answer == R.NOT_SEEN
    held = level((("host-log-level", "holds"),))
    assert held.answer == R.NOT_SEEN and ("host-log-level", "holds") in held.premises
    # one print's level known does not stand for another's
    two = _ran(before=("b1", "b2"), expected={"b1": R.Expected("b1", (FULL,), landing=()),
                                              "b2": R.Expected("b2", (FULL,), landing=None)})
    assert two.answer == R.UNKNOWN and two.reasons == (R.LEVEL_UNKNOWN,)
    assert level(None, [R.Placement("r1", _t(5), R.THIS_ROW, "rec1")]).answer == R.REACHED
    with pytest.raises(TypeError):
        R.Expected("b1", (FULL,))  # type: ignore[call-arg]


def test_a_files_answer_without_landing_gives_no_not_seen():
    """R1675 2: the map's answer today has no landing field, so whole coverage still gives no not-seen.  If this fails
    because the map now fills the field, read what it says of a dump before the field: that must stay None here."""
    today = LogFiles((LogFile("panda-x.log", R.FOLLOWED),), (("handlers-read", "assumed"),))
    one = R.Expected.of("b1", today, {"panda-x.log": FULL.coverage})
    assert one.files == (FULL,) and one.premises == (("handlers-read", "assumed"),) and one.landing is None
    got = _ran(expected={"b1": one})
    assert got.answer == R.UNKNOWN and got.reasons == (R.LEVEL_UNKNOWN,)

    @dataclass(frozen=True)
    class WithLanding:
        files: tuple = (LogFile("panda-x.log", R.FOLLOWED),)
        premises: tuple = ()
        reasons: tuple = ()
        landing: tuple = (("host-log-level", "holds"),)

    held = R.Expected.of("b1", WithLanding(), {"panda-x.log": FULL.coverage})
    assert _ran(expected={"b1": held}).answer == R.NOT_SEEN
    unasked = _ran(expected={"b1": R.Expected.of("b1", WithLanding(), {})})
    assert unasked.reasons == (f"{R.NOT_ASKED}: panda-x.log",)


def test_a_record_of_the_asked_strings_not_placed_in_the_span_blocks_not_seen():
    """R1578: full coverage and no placed record, but one record in the span PLACE placed nowhere: it may be this
    row's print, so the answer is unknown, never not-seen; one outside the span blocks nothing."""
    got = _ran(unplaced=[R.Unplaced(_t(5), "rec9")])
    assert got.answer == R.UNKNOWN and got.reasons == (R.UNPLACED_IN_SPAN,) and got.evidence == ("rec9",)
    assert _ran(unplaced=[R.Unplaced(_t(90), "rec9")]).answer == R.NOT_SEEN
    # it does not touch a tied presence
    assert _ran([R.Placement("r1", _t(5), R.THIS_ROW, "rec1")], unplaced=[R.Unplaced(_t(6))]).answer == R.REACHED
    with pytest.raises(TypeError):
        R.ran(W, before=("b1",), reached_by=(), placed=(), expected=EXPECTED)  # type: ignore[call-arg]


def test_no_before_print_gives_unknown():
    assert _ran(before=()).reasons == (R.NO_BEFORE_PRINT,)


def test_a_reached_runs_write_is_persisted_only_by_a_committed_print_tied_to_the_row():
    """3.15.103 / R1596 2 / R1599: persisted means the transaction committed -- "rows matched unknown" -- and only a
    committed print tied to this row says so; anything else is unknown, naming why."""
    reached = R.Placement("r1", _t(5), R.THIS_ROW, "rec1")

    def write(*more: R.Placement, committed=("c1",)) -> R.SpanAnswer:
        return R.ran(W, before=("b1",), reached_by=("r1",), placed=[reached, *more], unplaced=(),
                     expected=EXPECTED, committed=committed)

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

