"""PATH, increment (i) (bamboo.querier.path): the fall-off ways and must_show's ``before``, composed from the map's views
(querier-inc1-design.draft3-1.md).  The fixture's Sites come from the resolver through Builder, as
test_codemap_view.py builds them; the FlowView reads the same index."""

from __future__ import annotations

import textwrap
from collections.abc import Sequence
from pathlib import Path as FsPath
from typing import Optional

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import closing, view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.keys import DefKey, Module, SiteKey, Span, StmtKey
from bamboo.codemap.core.view import FlowView, ViewError
from bamboo.codemap.panda.view import StandIn
from bamboo.querier import path as path_mod
from bamboo.querier.path import FALL_OFF, Path, Shown, Way
from tests.codemap_roots import FIXTURE, fixture_roots

PACKAGE = "pkg"
FILE = f"{PACKAGE}/m.py"
M = Module(FIXTURE, FILE)

_SOURCE = """\
import logging

log = logging.getLogger(__name__)


def write():
    pass


def via():
    write()


def plain():
    pass


def g(c):
    log.info("g start")
    via()
    if c:
        write()
        log.info("g in")


def h(c):
    if via():
        log.info("h in")


def lp(items):
    for one in items:
        via()


def wt():
    while True:
        log.info("wt turn")
        if done():
            break


def we():
    while True:
        break
    else:
        log.info("we never")


def turns(items):
    log.info("turns before")
    for one in items:
        log.info("turns start")
        if one:
            via()
            continue
        plain()


def r(c):
    if c:
        return 1
    log.info("r x")
    return 2


def u():
    return 1
    log.info("u dead")


def mt(v):
    match v:
        case 1:
            log.info("mt one")
        case _:
            pass


def both(c):
    if c:
        via()
    else:
        write()
        via()
    log.info("both end")

def tr(c):
    try:
        log.info("tr ok")
    except ValueError:
        log.info("tr failed")


def tf():
    try:
        via()
    finally:
        log.info("tf done")


def te():
    try:
        via()
    except ValueError:
        pass
    else:
        log.info("te else")


def wi(f):
    with f:
        log.info("wi in")


def ww(items, c):
    for one in items:
        while c:
            via()


def wwt(items):
    for one in items:
        while True:
            if done():
                break


def dm(c):
    while True:
        while c:
            via()


def nb(items):
    for one in items:
        log.info("nb turn")
        while True:
            via()


def wo(items, c):
    for one in items:
        while c:
            via()
    return 1


def wn(items, c):
    while True:
        for one in items:
            while c:
                via()


def w1(c):
    for one in range(1):
        while c:
            via()
    return 1


def one():
    while 1:
        via()


def zero():
    while 0:
        via()


def false():
    while False:
        via()


def unread(s):
    while not s.stop:
        via()


def attempt(cur):
    log.info("attempt start")
    try:
        cur.execute("UPDATE attempt")
        log.info("attempt done")
    except Exception:
        log.info("attempt failed")
    finally:
        log.info("attempt finally")
    log.info("attempt after")


def straight(cur):
    log.info("straight start")
    cur.execute("UPDATE straight")
    log.info("straight done")
    if cur:
        log.info("straight maybe")


def committed(cur):
    log.info("committed start")
    commits()
    log.info("committed early")
    sql("UPDATE committed")
    commits()
    log.info("committed done")


def swallowed(cur):
    try:
        sql("UPDATE swallowed")
    except Exception:
        pass
    commits()
    log.info("swallowed done")


def recorded(cur, c, rows):
    cur.execute("UPDATE overwritten")
    cur.execute("UPDATE base")
    if c:
        cur.execute("UPDATE arm")
        if c > 1:
            cur.commit()
    record("two")
    cur.commit()
    record("none")
    for row in rows:
        record("turn start")
        if row:
            cur.execute("UPDATE turn")
            cur.rollback()
        else:
            cur.execute("UPDATE row")
        record("turn")
    cur.execute("UPDATE after")


def skipping(cur, rows):
    log.info("skip before")
    for row in rows:
        log.info("skip top")
        if row:
            cur.execute("UPDATE skipped")
            if row > 1:
                log.info("skip left")
                continue
            cur.execute("UPDATE over")
        record("skip")
        log.info("skip done")
    log.info("skip after")
    return
    log.info("skip never")


def bulk(cur, rows):
    cur.execute("UPDATE all")
    for row in rows:
        record("each")


def looped(cur, rows):
    for row in rows:
        sql("UPDATE looped")
        log.info("looped turn")
    commits()
    log.info("looped after")


def sql(text):
    pass


def commits(value=None):
    pass


def undoes():
    pass


def cb_arm(c):
    sql("UPDATE arm of it")
    if c:
        undoes()
    commits()
    log.info("arm done")


def cb_around():
    undoes()
    sql("UPDATE around")
    commits()
    undoes()
    log.info("around done")


def cb_own_line():
    sql("UPDATE own line")
    commits(undoes())
    log.info("own line done")


def cb_beside():
    sql("UPDATE beside"), undoes()
    commits()
    log.info("beside done")


def cb_twice():
    sql("UPDATE twice")
    commits()
    undoes()
    commits()
    log.info("twice done")


def cb_turns(rows):
    for row in rows:
        sql("UPDATE in turns")
        commits()
        log.info("turns done")
        undoes()


def cb_open(thing):
    sql("UPDATE open")
    len(thing)
    commits()
    log.info("open done")


def cb_assumed(thing):
    thing.no_def_has_this_name()
    sql("UPDATE assumed")
    thing.no_def_has_this_name()
    commits()
    log.info("assumed done")
    thing.no_def_has_this_name()


def note(text, value=None):
    len(text)


def writes_too():
    sql("ANOTHER")


def reaches():
    writes_too()


def asks(things):
    len(things)


class Sized:
    def __len__(self):
        return 0


def asks_by_name(thing):
    thing.no_def_has_this_name()


def al_straight(cur):
    reaches()
    sql("OWN straight")
    plain()
    note("straight")
    reaches()


def al_called(cur):
    sql("OWN called")
    reaches()
    note("called")


def al_argument(cur):
    sql("OWN argument")
    note("argument", reaches())


def al_maybe(cur, c):
    if c:
        sql("OWN maybe")
    note("maybe")


def al_beside(cur):
    sql("OWN beside"), reaches()
    note("beside")


def al_unknown(cur, things):
    sql("OWN unknown")
    len(things)
    note("unknown")


def al_deeper(cur, things):
    sql("OWN deeper")
    asks(things)
    note("deeper")


def al_assumed(cur, thing):
    sql("OWN assumed")
    isinstance(thing, str)
    thing.no_def_has_this_name()
    note("assumed")


def al_assumed_deeper(cur, thing):
    sql("OWN assumed_deeper")
    asks_by_name(thing)
    note("assumed_deeper")


def al_late(cur):
    sql("OWN late first")
    note("late")
    plain()
    sql("OWN late second")


def al_skips(cur, rows):
    for row in rows:
        if row:
            sql("OWN skips")
            note("skips")
            if row > 1:
                continue
            plain()
        sql("OWN skips rest")


def record_like(cur, now):
    plain()
    if now:
        sql("ROW")
    elif cur:
        reaches()
        sql("QUEUED")
    else:
        sql("ROW beside"), reaches()


def al_ended(cur, c):
    sql("OWN ended")
    if c:
        reaches()
        plain()
    note("ended")


def al_arm(cur, c):
    sql("OWN arm")
    if c:
        plain()
    note("arm")


def al_closed(cur):
    sql("OWN closed")
    plain()
    note("closed")


def al_reopened(cur, c):
    sql("OWN reopened")
    if c:
        plain()
        reaches()
    note("reopened")


def al_bulk(cur, rows):
    sql("OWN bulk")
    for row in rows:
        note("bulk")
        reaches()


def al_turns(cur, rows):
    for row in rows:
        sql("OWN turns")
        note("turns")
        reaches()


def al_two(cur, c):
    sql("OWN two first")
    reaches()
    sql("OWN two second")
    if c:
        reaches()
        sql("OWN two arm")
    note("two")


def al_over(cur):
    sql("OWN over first")
    plain()
    sql("OWN over second")
    note("over")


def al_between(cur):
    sql("OWN between first")
    reaches()
    sql("OWN between second")
    note("between")


def stretch(c):
    via()
    plain()
    if c:
        plain()
        via()
        return
    plain()
    plain()


def arms(c):
    if c:
        plain()
    else:
        via()
    plain()


def rounds(them, c):
    for each in them:
        plain()
        if c():
            plain()
        plain()
        plain()


def raising(c):
    plain()
    try:
        write()
        return
    except ValueError:
        plain()
    plain()
"""


def _line(marker: str) -> int:
    """The line of the first source line holding *marker*."""
    for number, text in enumerate(_SOURCE.splitlines(), 1):
        if marker in text:
            return number
    raise AssertionError(f"no line holds {marker!r}")


def _key(qualname: str) -> DefKey:
    return DefKey(M, qualname, 0)


@pytest.fixture(scope="module")
def path(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("fixture") / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(textwrap.dedent(_SOURCE))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: FsPath(root)}), {}))
    index = calls.index
    sites = view.Sites(Builder(calls, index).build(), index, unheld={})
    flow = FlowView(index)
    prints = []
    for _key, record in index.records.items():
        if record.kind != "function":
            continue
        lines = [
            number
            for number, text in enumerate(_SOURCE.splitlines(), 1)
            if "log.info(" in text
            and record.span.line <= number <= record.span.end_line
        ]
        if lines:
            prints.append((FILE, record.span.line, lines))
    stand_in = StandIn(flow, prints, arm_holders=[], table_writers=[f"{FILE}::write"])
    return Path(flow, stand_in, sites)


def _ats(ways: list[Way]) -> list[int]:
    return [way.at.line for way in ways]


def _lines(sites) -> list[int]:
    return [site.span.line for site in sites]


def _calls(found) -> dict[str, list[int]]:
    return {callee.qualname: _lines(sites) for callee, sites in found.items()}


def _way(ways: list[Way], line: int) -> Way:
    return next(way for way in ways if way.at.line == line)


def _stmt(path: Path, line: int) -> Span:
    """The outermost statement starting at *line*."""
    for key in path.view.index.records:
        if key.module != M:
            continue
        for ref in (
            path.view.stmts_of(key)
            if path.view.index.records[key].kind == "function"
            else ()
        ):
            if ref.key.line == line:
                return ref.key
    raise AssertionError(f"no statement at {line}")


# --- which statements a run falls off after ------------------------------------------------------------------------


def test_an_if_with_no_else_is_itself_a_way_and_its_body_s_last_statement_another(path):
    ways = path.ways_out(_key("g"))
    assert _ats(ways) == [_line("    if c:"), _line('"g in"')]
    assert {way.kind for way in ways} == {FALL_OFF}


def test_every_way_s_prints_and_the_at_s_own_print_count(path):
    ways = path.ways_out(_key("g"))
    off_if = _way(ways, _line("    if c:"))
    off_body = _way(ways, _line('"g in"'))
    assert _lines(off_if.before) == [_line('"g start"')]
    assert _lines(off_body.before) == [_line('"g start"'), _line('"g in"')]


def test_callees_into_a_write_must_and_may_and_a_callee_reaching_none_is_left_out(path):
    ways = path.ways_out(_key("g"))
    off_if = _way(ways, _line("    if c:"))
    off_body = _way(ways, _line('"g in"'))
    start = _line("def g(")
    # write() in the if's body runs after its header: on no way to the header
    assert _calls(off_if.must_calls) == {"via": [start + 2]}
    assert off_if.may_calls == {}
    assert _calls(off_body.must_calls) == {"via": [start + 2], "write": [start + 4]}
    assert off_body.may_calls == {}
    assert "plain" not in _calls(off_body.must_calls) and "plain" not in _calls(
        off_body.may_calls
    )


def test_a_call_in_the_if_s_test_counts_for_the_if_s_own_way_by_its_header(path):
    ways = path.ways_out(_key("h"))
    assert _ats(ways) == [_line("    if via():"), _line('"h in"')]
    for way in ways:
        assert _calls(way.must_calls) == {"via": [_line("    if via():")]}


def test_a_loop_s_header_at_the_def_s_end_is_a_way_and_its_body_s_calls_are_may_only(
    path,
):
    ways = path.ways_out(_key("lp"))
    assert _ats(ways) == [_line("def lp(") + 1]
    (way,) = ways
    assert way.must_calls == {}
    assert _calls(way.may_calls) == {"via": [_line("def lp(") + 2]}


def test_while_true_falls_off_only_by_its_breaks(path):
    ways = path.ways_out(_key("wt"))
    assert _ats(ways) == [_line("            break")]
    assert _lines(ways[0].before) == [_line('"wt turn"')]


def test_while_true_s_else_runs_on_no_way(path):
    assert _ats(path.ways_out(_key("we"))) == [_line("def we(") + 2]


def test_a_turn_of_a_loop_its_prints_from_the_turn_s_start_and_a_call_that_continues_is_on_no_way(
    path,
):
    loop = _stmt(path, _line("def turns(") + 2)
    ways = path.ways_out(loop)
    assert _ats(ways) == [_line("        plain()")]
    (way,) = ways
    assert _lines(way.before) == [_line('"turns start"')]
    assert way.must_calls == {} and way.may_calls == {}
    (whole,) = path.ways_out(_key("turns"))
    assert whole.at == loop
    assert _lines(whole.before) == [_line('"turns before"')]
    assert _calls(whole.may_calls) == {"via": [_line("            via()")]}
    assert whole.must_calls == {}


def test_a_body_ending_in_return_has_no_fall_off_way(path):
    assert path.ways_out(_key("r")) == []


def test_an_unreached_last_statement_is_no_way(path):
    assert path.ways_out(_key("u")) == []


def test_match_each_case_and_the_match_itself(path):
    start = _line("def mt(")
    assert _ats(path.ways_out(_key("mt"))) == [start + 1, start + 3, start + 5]


def test_a_callee_on_both_sides_is_must_with_the_sites_of_both(path):
    (way,) = path.ways_out(_key("both"))
    start = _line("def both(")
    assert _calls(way.must_calls) == {"via": [start + 2, start + 5]}
    assert _calls(way.may_calls) == {"write": [start + 4]}


def test_a_try_s_body_and_each_handler(path):
    assert _ats(path.ways_out(_key("tr"))) == [_line('"tr ok"'), _line('"tr failed"')]


def test_a_try_s_finally_alone_when_it_has_one(path):
    (way,) = path.ways_out(_key("tf"))
    assert way.at.line == _line('"tf done"')
    assert _lines(way.before) == [_line('"tf done"')]


def test_a_try_s_else_in_place_of_its_body(path):
    start = _line("def te(")
    assert _ats(path.ways_out(_key("te"))) == [start + 4, start + 6]


def test_a_with_s_body(path):
    assert _ats(path.ways_out(_key("wi"))) == [_line('"wi in"')]


def test_a_while_at_a_turn_s_end_falls_through_to_the_next_turn_unless_it_is_while_true(
    path,
):
    start = _line("def ww(")
    assert _ats(path.ways_out(_key("ww"))) == [start + 1]
    loop = _stmt(path, start + 1)
    (way,) = path.ways_out(loop)
    assert way.at.line == start + 2
    assert _calls(way.may_calls) == {"via": [start + 3]}
    start = _line("def wwt(")
    loop = _stmt(path, start + 1)
    assert _ats(path.ways_out(loop)) == [start + 4]


def test_a_while_alone_in_a_while_true_turn_falls_to_the_next_turn_by_the_outer_header(
    path,
):
    start = _line("def dm(")
    assert path.ways_out(_key("dm")) == []
    (way,) = path.ways_out(_stmt(path, start + 1))
    assert way.at.line == start + 2


def test_a_while_true_with_no_break_at_a_turn_s_end_is_no_way(path):
    start = _line("def nb(")
    assert path.ways_out(_stmt(path, start + 1)) == []


def test_a_while_alone_in_a_turn_falls_to_the_next_turn_with_no_way_to_the_def_s_end(
    path,
):
    for name in ("wo", "wn"):
        start = _line(f"def {name}(")
        loop = _stmt(path, start + 1 + (name == "wn"))
        (way,) = path.ways_out(loop)
        assert way.at.line == loop.line + 1


def test_named_limit_a_turn_of_a_for_run_exactly_once_holding_only_a_while(path):
    # FallOff counts the while's header here; the view has no turn's end to ask in increment (i)
    start = _line("def w1(")
    assert path.ways_out(_stmt(path, start + 1)) == []


def test_the_while_shapes_tmaeno_s_answer_rests_on_answer_as_fall_off_does(path):
    # FallOff's predicate (a truthy Constant test leaves by breaks only), as core.reaching carries it: ``while 1``
    # has no header way; ``while 0``, ``while False`` and a test the views cannot read count the header
    assert path.ways_out(_key("one")) == []
    for name in ("zero", "false", "unread"):
        assert _ats(path.ways_out(_key(name))) == [_line(f"def {name}(") + 1]


# --- what increment (i) does not build ------------------------------------------------------------------------------


def test_ways_out_returns_fall_off_ways_only(path):
    for name in (
        "g",
        "h",
        "lp",
        "wt",
        "we",
        "turns",
        "r",
        "u",
        "mt",
        "both",
        "tr",
        "tf",
        "te",
        "wi",
        "ww",
        "wwt",
        "dm",
        "nb",
        "wo",
        "wn",
        "w1",
        "one",
        "zero",
        "false",
        "unread",
    ):
        assert {way.kind for way in path.ways_out(_key(name))} <= {FALL_OFF}


def test_the_fields_not_composed_in_increment_i_are_absent_not_empty(path):
    way = path.ways_out(_key("g"))[0]
    for name in ("under", "target_holes"):
        assert not hasattr(way, name)
    shown = path.must_show(way.at)
    assert isinstance(shown, Shown)
    for name in ("after", "cannot", "cut_at"):
        assert not hasattr(shown, name)


def test_must_show_s_before_is_the_way_s_before(path):
    for name in ("g", "h", "wt", "both"):
        for way in path.ways_out(_key(name)):
            assert path.must_show(way.at).before == way.before
    loop = _stmt(path, _line("def turns(") + 2)
    for way in path.ways_out(loop):
        assert path.must_show(way.at, loop).before == way.before


def test_a_body_that_is_not_a_loop_is_refused(path):
    with pytest.raises(ViewError):
        path.ways_out(_stmt(path, _line('"g start"')))


def test_reached_by_holds_the_prints_only_a_completed_target_reaches(path):
    """3.15.101 / R1574: dominance, and in a try body only the prints in that same body -- a raise from the target
    reaches the handler, the finally and the code after the try, so those prints do not show it completed."""
    target = _stmt(path, _line('cur.execute("UPDATE attempt")'))
    assert [site.span.line for site in path.reached_by(target)] == [_line('"attempt done"')]
    # no enclosing try: a raise leaves the def, so every dominated print counts; one before the target never does
    straight = _stmt(path, _line('cur.execute("UPDATE straight")'))
    assert [site.span.line for site in path.reached_by(straight)] == [_line('"straight done"'),
                                                                     _line('"straight maybe"')]


def _committed(path: Path, name: str, ends: Optional[Sequence[str]] = ("undoes()",)
               ) -> tuple[list[str], tuple[str, ...]]:  # fmt: skip
    """committed_by of the def's one UPDATE: what the prints it gives say, and the assumptions; *ends*: the texts in the
    lines of the def's statements that are an end beside its commits."""
    lines, record = _SOURCE.splitlines(), path.view.index.records[_key(name)].span
    of = {n: lines[n - 1] for n in range(record.line, record.end_line + 1)}
    (target,) = [_stmt(path, n) for n, text in of.items() if "UPDATE" in text]
    prints, names = path.committed_by(target, [_stmt(path, n) for n, text in of.items() if "commits(" in text],
                                      None if ends is None else [_stmt(path, n) for n, text in of.items()
                                                                 if any(one in text for one in ends)])  # fmt: skip
    return [lines[site.span.line - 1].split('"')[1] for site in prints], names


def test_committed_by_holds_the_prints_after_a_commit_the_completed_target_reaches(path):
    """3.15.103 / R1599: a commit counts where every way to it passes the target, from the target's completed edge and
    within its loop turn; its prints are those every way to which passes that commit."""
    # the commit before the target is not dominated by it
    assert _committed(path, "committed") == (["committed done"], ())
    # a target inside a try whose handler swallows the raise: the commit after the try is reached by a raised target
    # too, so it is not taken (R1599 2)
    assert _committed(path, "swallowed") == ([], ())
    # a commit after the loop is outside the target's turn
    assert _committed(path, "looped") == ([], ())


def test_a_commit_shows_nothing_where_another_end_may_stand_before_it(path):
    """3.15.137: what was written may be undone there, and the commit and its print follow all the same."""
    assert _committed(path, "cb_arm") == ([], ())  # on one way alone
    assert _committed(path, "cb_arm", ()) == (["arm done"], ())
    assert _committed(path, "cb_around") == (["around done"], ())  # before the target, or after the commit
    for name in ("cb_own_line", "cb_beside"):  # on the commit's or the target's own line: which runs first is not read
        assert _committed(path, name) == ([], ()) and _committed(path, name, ())[0]
    assert _committed(path, "cb_twice") == (["twice done"], ())  # what the first of two commits ended stands
    assert _committed(path, "cb_turns") == (["turns done"], ())  # the end of the turn before
    assert _committed(path, "committed", None) == ([], ())  # which calls may end it is not known
    assert _committed(path, "cb_open") == ([], ())  # nor what this call runs


def test_committed_by_names_the_assumptions_that_closed_a_call_up_to_the_commit(path):
    assert _committed(path, "cb_assumed") == (["assumed done"], ("no_runtime_methods",))
    assert _committed(path, "cb_assumed", ["thing."]) == ([], ())


def test_an_assumption_with_no_key_is_told_by_its_own_name_and_withheld() -> None:
    assert path_mod.premises_of({"outside_calls_back_only_handed", "no_runtime_methods"}) == (
        ("no_runtime_methods", None), ("outside-calls-back-only-handed", "assumed"))
    assert path_mod.premises_of(["object_init_runs_nothing"]) == ()  # Python's own: no assumption


def test_last_before_holds_the_statements_whose_write_a_call_may_record(path):
    """3.15.121: some way from the statement to the call passes no other of them, no commit and no rollback, in the same
    turn of a loop that holds both."""
    first, last = _line("def recorded("), _line('"UPDATE after"')
    lines = _SOURCE.splitlines()
    statements = [_stmt(path, n) for n in range(first, last + 1) if "UPDATE" in lines[n - 1]]
    ends = [_stmt(path, n) for n in range(first, last) if "commit()" in lines[n - 1] or "rollback()" in lines[n - 1]]
    assert (len(statements), len(ends)) == (6, 3)

    def of(call: str) -> list[str]:
        got = path.last_before(_stmt(path, _line(f'record("{call}")')), statements, ends, sure=statements)
        return [lines[one.line - 1].split("UPDATE ")[1].split('"')[0] for one in got]

    assert of("two") == ["base", "arm"]  # the arm's own commit is not on every way from it
    assert of("none") == [] == of("turn start")  # nor does a turn record the write of the one before it
    assert of("turn") == ["row"]  # what is rolled back is not recorded
    # UPDATE skipped reaches the call of the next turn alone without UPDATE over between: that is another row's
    both = [_stmt(path, _line(f'"UPDATE {name}"')) for name in ("skipped", "over")]
    assert path.last_before(_stmt(path, _line('record("skip")')), both, [], sure=both) == (both[1],)
    whole = _stmt(path, _line('"UPDATE all"'))
    assert path.last_before(_stmt(path, _line('record("each")')), [whole], [], sure=[whole]) == (whole,)
    alone = _stmt(path, _line('"UPDATE base"'))
    assert path.last_before(alone, [alone], [], sure=[alone]) == ()


def _note(path: Path, name: str) -> SiteKey:
    line = next(n for n, text in enumerate(_SOURCE.splitlines(), 1) if text.strip().startswith(f'note("{name}"'))
    return next(one.site for one in path.sites.calls_from(_key(f"al_{name}")) if one.site.span.line == line
                and one.callee is not None and one.callee.get("id") == "note")  # fmt: skip


def _own(path: Path, name: str, word: str = "") -> list[StmtKey]:
    """The statements of al_<name> that write the attribute; those with *word* in their text."""
    lines, first = _SOURCE.splitlines(), _line(f"def al_{name}(")
    last = path.view.index.records[_key(f"al_{name}")].span.end_line
    return [_stmt(path, n) for n in range(first, last + 1) if 'sql("OWN' in lines[n - 1] and word in lines[n - 1]]


def _alone(path: Path, name: str, ends: Sequence[str] = (), handed: bool = False, sure: Optional[str] = "",
           may_end: Optional[Sequence[str]] = ()) -> Optional[tuple[str, ...]]:  # fmt: skip
    """*ends* and *may_end*: the def's statements of these texts."""
    lines, first = _SOURCE.splitlines(), _line(f"def al_{name}(")
    last = path.view.index.records[_key(f"al_{name}")].span.end_line

    def of(texts: Sequence[str]) -> list[StmtKey]:
        return [_stmt(path, n) for n in range(first, last + 1) if lines[n - 1].strip() in texts]

    return path.alone(_note(path, name), _own(path, name), of(ends), {_key("writes_too")},
                      may_end=None if may_end is None else of(may_end),
                      sure=[] if sure is None else _own(path, name, sure), handed=handed)  # fmt: skip


def test_alone_only_where_no_other_def_may_write_last(path):
    """3.15.128 / R1781: a call past none of its def's statements may record a caller's write; a call in between may
    reach another def that writes, or nobody knows what."""
    assert _alone(path, "straight") == ()  # a write before its own statement, or after the call, does not count
    assert _alone(path, "called") is None  # a called function's write, two calls deep
    assert _alone(path, "argument") is None  # one that runs for the call's own argument
    assert _alone(path, "beside") is None  # or beside the statement itself: which runs first is not read
    assert _alone(path, "maybe") is None  # a way that passes no statement of its own: a caller's write
    assert _alone(path, "unknown") is None
    assert _alone(path, "deeper") is None
    assert _alone(path, "ended") is None
    # nothing of its own in the call's transaction: a caller's, or that of a call after the last commit
    assert _alone(path, "closed", ["plain()"]) is None and _alone(path, "closed") == ()
    assert _alone(path, "reopened", ["plain()"]) is None
    assert _alone(path, "turns") == ()  # the next turn has a statement of its own again
    assert _alone(path, "bulk") is None  # and here it has none
    assert _alone(path, "two") == ()  # overwritten by a statement of its own
    assert path.alone(_note(path, "straight"), [], [], set(), may_end=[], sure=[], handed=False) is None


def test_an_end_from_the_last_statement_to_the_call_leaves_none_alone_whether_it_is_sure_or_not(path):
    """3.15.135: past it another run may write the row before the call records it."""
    for sure in (True, False):
        def told(name: str, *texts: str, sure: bool = sure) -> Optional[tuple[str, ...]]:
            return _alone(path, name, texts if sure else (), may_end=() if sure else texts)

        assert told("straight", "reaches()") == ()  # before its own statement, and after the call
        for at in ("plain()", 'sql("OWN straight")', 'note("straight")'):  # which runs first in a statement is not read
            assert told("straight", at) is None
        assert told("arm", "plain()") is None and _alone(path, "arm") == ()  # on one way alone
        assert told("two", "reaches()") == () == told("turns", "reaches()")  # a statement of its own after each
    assert _alone(path, "straight", may_end=None) is None  # not known where
    # a sure end is where what follows the call is another transaction's; one that may be none is not
    assert _alone(path, "late", ["plain()"], handed=True) == ()
    assert _alone(path, "late", handed=True, may_end=["plain()"]) is None


def test_a_statement_that_may_leave_the_attribute_out_hides_nothing_before_it(path):
    """3.15.130: its SET list is built from what the object changed.  What was written before it may be what the call
    recorded, so it stops no way and does not make the call the def's own; it stays one that may be the last."""
    at = _stmt(path, _line('note("over")'))
    both, first, second = _own(path, "over"), _own(path, "over", "first"), _own(path, "over", "second")
    assert path.last_before(at, both, [], sure=both) == tuple(second) == path.last_before(at, both, [], sure=second)
    assert path.last_before(at, both, [], sure=first) == tuple(both) == path.last_before(at, both, [], sure=[])
    assert _alone(path, "over") == () == _alone(path, "over", sure="first") == _alone(path, "over", sure="second")
    assert _alone(path, "over", sure=None) is None and _alone(path, "straight", sure=None) is None
    # another def's write before the second: hidden by it where it surely writes, by the first never
    assert _alone(path, "between") == () == _alone(path, "between", sure="second")
    assert _alone(path, "between", sure="first") is None
    # what may be written after the call counts though it may write nothing
    assert _alone(path, "late", handed=True, sure="first") is None


def test_alone_names_the_assumptions_that_closed_a_call(path):
    """No def of the corpus has the name, so the call runs none: an assumption, there or deeper."""
    assert _alone(path, "assumed") == ("no_runtime_methods",)
    assert _alone(path, "assumed_deeper") == ("no_runtime_methods",)
    assert closing.PREMISE == path_mod._PREMISE


def test_a_value_handed_over_may_be_written_after_the_call(path):
    """The row a recorder copies holds what was written before; a value handed to it may be written next."""
    assert _alone(path, "late") == () and _alone(path, "late", handed=True) is None
    assert _alone(path, "late", ["plain()"], handed=True) == ()  # the next transaction's
    assert _alone(path, "turns", handed=True) == ()  # the next turn's
    # in this turn after the commit alone, and with no commit in the next turn alone
    assert _alone(path, "skips", ["plain()"], handed=True) == () and _alone(path, "skips", handed=True) is None


def test_quiet_reads_what_runs_before_a_statement_and_no_other_arm(path):
    writers = {_key("writes_too")}
    row, queued = _stmt(path, _line('sql("ROW")')), _stmt(path, _line('sql("QUEUED")'))
    assert path.quiet(row, writers) == ()
    assert path.quiet(queued, writers) is None  # reaches() stands before it
    assert path.quiet(_stmt(path, _line('sql("ROW beside")')), writers) is None  # and here in its own statement
    assert path.quiet(_stmt(path, _line('sql("OWN called")')), writers) == ()  # what runs after it does not count


def test_past_holds_the_prints_after_which_the_target_cannot_run(path):
    """3.15.123: a pass ends there whether the target ran in it or not."""
    target = _stmt(path, _line('record("skip")'))
    lines = _SOURCE.splitlines()
    got = [lines[site.span.line - 1].split('"')[1] for site in path.past(target)]
    assert got == ["skip left", "skip done", "skip after"]
    assert [lines[site.span.line - 1].split('"')[1] for site in path.reached_by(target)] == ["skip done"]
    straight = _stmt(path, _line('sql("UPDATE committed")'))
    assert _lines(path.past(straight)) == [_line('"committed done"')]


def test_committed_by_reads_its_commits_through_the_maps_transactions_reader(path):
    """3.15.103 / R1607 (the strict xfail turned wiring test): the commits come from panda.view.transactions_of, by
    called name, their lines placed by the flow view, then committed_by as above; an owner with no record is None."""
    from bamboo.codemap.core.models import MapFragment
    from bamboo.codemap.panda import view as PV

    lines = [n for n in range(_line("def committed("), _line('"committed done"'))
             if "commits()" in _SOURCE.splitlines()[n - 1]]
    owner = f"{FILE}::committed"
    fragment = MapFragment(map_id="panda", derived_from="source-root:/pin", transactions=[
        {"owner": owner, "begins": [], "commits": lines, "rollbacks": [], "runs": []}])
    got = PV.transactions_of(fragment, owner)
    assert got is not None and list(got.commits) == lines
    target = _stmt(path, _line('sql("UPDATE committed")'))
    commits = [_stmt(path, n) for n in got.commits]
    assert [site.span.line for site in path.committed_by(target, commits, ())[0]] == [_line('"committed done"')]
    assert PV.transactions_of(fragment, f"{FILE}::straight") is None


def _numbered(path, name: str, first: int, then: int) -> list[int]:
    """The lines of PATH.between, from the first of the def *name*, 0, its two ends given so."""
    start = _line(f"def {name}(")
    return sorted(one.line - start for one in path.between(_stmt(path, start + first), _stmt(path, start + then)))


def test_between_holds_what_may_run_on_a_way_that_does_not_begin_again(path):
    """3.15.150: a statement before the first, past the second or on another arm is on no such way."""
    assert _numbered(path, "stretch", 2, 7) == [2, 3, 7]
    assert _numbered(path, "stretch", 7, 8) == [7, 8]
    assert _numbered(path, "arms", 2, 5) == [2, 5]


def test_between_goes_round_a_loop_by_its_header_where_the_next_turn_may_leave_the_first_out(path):
    assert _numbered(path, "rounds", 4, 6) == [1, 2, 3, 4, 5, 6]  # the turn that ran 4 may be an earlier one
    assert _numbered(path, "rounds", 2, 6) == [2, 3, 4, 5, 6]  # every turn runs 2 again
    assert _numbered(path, "rounds", 5, 6) == [5, 6]


def test_between_holds_a_statement_that_may_raise_on_the_way(path):
    assert _numbered(path, "raising", 1, 7) == [1, 2, 3, 4, 6, 7]


def test_reached_from_reads_the_calls_of_the_statements_alone_and_those_of_the_defs(path):
    start = _line("def stretch(")
    at = {n: _stmt(path, start + n) for n in (4, 5, 7)}

    def reached(*lines: int) -> tuple[set[str], list[int]]:
        defs, calls = path.reached_from([at[n] for n in lines])
        return {one.qualname for one in defs}, sorted(one.site.span.line for one in calls)

    assert reached(4, 7) == ({"plain"}, [start + 4, start + 7])
    assert reached(5) == ({"via", "write"}, [_line("def via(") + 1, start + 5])  # write's by the def called
