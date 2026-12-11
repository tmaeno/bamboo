"""ENTRY's routes and ORIGIN's handed values, increment (ii) (bamboo.querier.entry / origin): RunCall / RunHanded
composed from the map's views (querier-inc2-design.md draft 3.2, section 7's form lists).  The expected
records are today's builder's rules (codemap/panda/runs.py _routes_handing / _written, core/calls.py routes /
route_constant / bound_again / bound_on_route) read on the fixture, except value_of's two forms (`name: T = e`,
`a = b = e`), where the fixture pins value_of's answer (tmaeno's Q-D) and today's builder says UNSET (a level-1
(a)), and a binding on another arm than the statement (draft 3.1).  A := binding is UNSET, as today (draft 3.2)."""

from __future__ import annotations

import textwrap
from dataclasses import replace
from pathlib import Path as FsPath

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.keys import DefKey, Module
from bamboo.codemap.core.view import UNSET, FlowView
from bamboo.codemap.panda.view import ValueStandIns, route_hops
from bamboo.querier.entry import Entry
from bamboo.querier.origin import (
    BOUND,
    DEFAULT,
    EXPRESSION,
    LITERAL,
    UNKNOWN,
    Handed,
    Origin,
)
from tests.codemap_roots import FIXTURE, fixture_roots

PACKAGE = "pkg"
FILE = f"{PACKAGE}/h.py"
M = Module(FIXTURE, FILE)

_SOURCE = """\
import logging
import threading

log = logging.getLogger(__name__)


def target(flag, mode="fast"):
    if flag:
        log.info("target flag")  # @S_FLAG
    if mode == "slow":
        log.info("target slow")  # @S_SLOW


def plain():
    target(True, "slow")  # @PLAIN


def expr(x):
    target(x + 1)  # @EXPR


def forward(flag):
    target(flag)  # @FORWARD


def outer():
    forward(False)  # @OUTER


def rebinding(flag):
    flag = not flag
    target(flag)  # @REBINDING


def keep(fn):
    return fn


def hands_it():
    keep(target)  # @HANDED


def nobody(flag):
    target(flag)  # @NOBODY


class K:
    def run(self, flag):
        target(flag)  # @RUN


def via_method():
    K().run(True)  # @VIA


target(True, "slow")  # @MODULE


def target2(flag, sim=None):
    if sim is not None:
        flag = True
    if flag:
        log.info("target2 flag")  # @S2


def calls2():
    target2(False, sim=[1])  # @C2_SIM
    target2(False, sim=(1,))  # @C2_TUPLE
    target2(False)  # @C2_NONE


def target3(flag, sim=None):
    if sim is not None:
        flag: bool = True
    if flag:
        log.info("target3 flag")  # @S3


def target4(flag, sim=None):
    if sim is not None:
        flag = other = True
    if flag:
        log.info("target4 flag")  # @S4


def target5(flag, sim=None):
    if sim is not None:
        held = (flag := True)
    if flag:
        log.info("target5 flag")  # @S5


def target6(flag, sim=None):
    for one in sim:
        flag = True
    if flag:
        log.info("target6 flag")  # @S6


def target7(flag, sim=None):
    if sim is not None:
        flag = True
    else:
        log.info("target7 else")  # @S7


def target8(flag, sim=None):
    try:
        sim.check()
    except ValueError as flag:
        log.info("target8 caught")
    if flag:
        log.info("target8 flag")  # @S8


def calls3():
    target3(False, sim=(1,))  # @C3
    target4(False, sim=(1,))  # @C4
    target5(False, sim=[1])  # @C5
    target6(False, sim=[1])  # @C6
    target7(False, sim=[1])  # @C7
    target8(False, sim=[1])  # @C8


def rtarget(flag):
    if flag:
        log.info("rtarget flag")  # @SR


def rec_a(flag):
    rec_b(flag)  # @RA


def rec_b(flag):
    rtarget(flag)  # @RT
    rec_a(flag)  # @RB


def ltarget(flag):
    if flag:
        log.info("ltarget flag")  # @SL


def starter(flag):
    worker = threading.Thread(target=ltarget, args=(flag,))  # @LAUNCH
    worker.start()


def starts():
    starter(True)  # @STARTS


def starter2():
    workers = []
    workers.append(
        threading.Thread(  # @LAUNCH2
            target=ltarget,
            args=(True,),
        )
    )


def btarget(x, flag):
    if x is None:
        return 0
    if flag:
        x = None
    read = 1  # @SB
    return read


def bcall():
    return btarget("abc", True)  # @CB


def twice(x, mode):
    if mode == "m":
        x = None
    if x is None:
        x = "b"
    place = 1  # @TW_P
    return place


def tinner(y, m):
    if y is None:
        return 0
    log.info("tinner runs")  # @TW_IN
    return 1


def touter(x, mode):
    if mode == "m":
        x = None
    if x is None:
        x = "b"
    return tinner(x, mode)  # @TW_FW


def tcalls():
    twice("a", "m")  # @TW_C1
    touter("a", "m")  # @TW_C2
"""


def _line(mark: str) -> int:
    return next(
        n
        for n, text in enumerate(_SOURCE.splitlines(), 1)
        if text.rstrip().endswith(f"# @{mark}")
    )


def _at(mark: str) -> str:
    return f"{FILE}:{_line(mark)}"


@pytest.fixture(scope="module")
def origin(tmp_path_factory) -> Origin:
    root = tmp_path_factory.mktemp("fixture") / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "h.py").write_text(textwrap.dedent(_SOURCE))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: FsPath(root)}), {}))
    index = calls.index
    sites = view.Sites(Builder(calls, index).build(), index)
    flow = FlowView(index)
    return Origin(Entry(flow, sites, ValueStandIns(flow)))


def _def(name: str) -> DefKey:
    return DefKey(M, name)


def _statement(origin: Origin, def_: DefKey, mark: str):
    line = _line(mark)
    return next(ref.key for ref in origin.view.stmts_of(def_) if ref.key.line == line)


def _by_chain(found) -> dict[tuple[str, ...], tuple]:
    return {one.chain: (one.handed, one.ruled_out) for one in found}


# --- ENTRY.routes ---------------------------------------------------------------------------------------------


def test_routes_into_a_def_end_at_the_first_caller_not_forwarding(
    origin: Origin,
) -> None:
    chains = {chain.spelled for chain in origin.entry.routes(_def("target"))}
    assert chains == {
        (_at("PLAIN"),),
        (_at("EXPR"),),
        (_at("FORWARD"), _at("OUTER")),  # forward hands its own flag on: out to outer
        (_at("REBINDING"),),  # flag bound again: no forwarder
        (_at("NOBODY"),),  # a forwarder no call reaches ends the route itself
        (_at("RUN"), _at("VIA")),  # a method call, self bound
        (_at("MODULE"),),  # the module's own body: no parameters
    }


def test_a_def_handed_as_a_value_is_no_call_into_it(origin: Origin) -> None:
    # keep(target) hands target as a value: Sites places a "handed" site at it, which a route does not take: it is no
    # launch (today's Calls.callers holds calls and launches only).  arguments_at would raise there.
    def_ = _def("target")
    line = _line("HANDED")
    handed = [
        site
        for site, _outcome, _target in origin.entry.sites.callers(def_)
        if site.site.span.line == line
    ]
    assert handed and {site.site.kind for site in handed} == {"handed"}
    assert all(
        _at("HANDED") not in chain.spelled for chain in origin.entry.routes(def_)
    )


def test_a_launch_is_a_call_into_its_target(origin: Origin) -> None:
    # Thread(target=ltarget, args=(flag,)) runs ltarget(flag) on another thread (today's Calls.launched): the handed
    # site's target has rule python:launched, and a route takes it as a call, on out through starter's own flag.
    def_ = _def("ltarget")
    chains = origin.entry.routes(def_)
    assert {chain.spelled for chain in chains} == {
        (_at("LAUNCH"), _at("STARTS")),
        (_at("LAUNCH2"),),
    }
    caller = next(c for c in chains if c.spelled[0] == _at("LAUNCH")).calls[0]
    assert caller.launched
    launch = caller.site
    assert launch.site.kind == "handed"
    assert {
        (target.mode, target.rule)
        for outcome in launch.outcomes
        for target in outcome.targets
        if target.def_ == def_
    } == {("thread", "python:launched")}
    flag = _by_chain(origin.run_calls(def_, _statement(origin, def_, "SL")))
    assert flag[(_at("LAUNCH"), _at("STARTS"))] == (
        (Handed("flag", "True", LITERAL, _at("STARTS")),),
        False,
    )


def test_a_launch_step_is_spelled_by_its_construction(origin: Origin) -> None:
    # target= on another line than Thread(, and Thread( inside append(: the step is the innermost call-kind site
    # holding the handed site, spelled by Thread('s first line, where today's Calls.launched places the call (v0.23)
    # -- JediMaster 154, not its target= at 155.  The value written at the launch is said there too.
    def_ = _def("ltarget")
    flag = _by_chain(origin.run_calls(def_, _statement(origin, def_, "SL")))
    assert flag[(_at("LAUNCH2"),)] == (
        (Handed("flag", "True", LITERAL, _at("LAUNCH2")),),
        False,
    )


def _with_send(sites, to: DefKey, send) -> view.Sites:
    """Sites with one more target at *to* on *send*'s site, a call into another def: the same call read as a send
    (mode request) to *to*.  Built as real Sites, since 2.1's callers_of reads the records whole."""
    site, outcome, target = send
    sent = replace(target, def_=to, mode="request", rule="test:sent")
    found = [
        replace(
            one,
            outcomes=tuple(
                replace(o, targets=(*o.targets, sent)) if o is outcome else o
                for o in one.outcomes
            ),
        )
        if one is site
        else one
        for one in sites.found
    ]
    return view.Sites(found, sites.index)


def test_a_send_is_no_call_into_its_handler(origin: Origin) -> None:
    # A send hands its handler a request, not the call's arguments; today's routes follow calls, not sends.  So a
    # target of mode request at the def is no route, and the def's routes are as without it.
    def_ = _def("target")
    send = next(
        one
        for one in origin.entry.sites.callers(_def("target2"))
        if one[0].site.span.line == _line("C2_SIM")
    )
    sites = _with_send(origin.entry.sites, def_, send)
    assert "request" in sites.callers_of(def_).stops
    entry = Entry(origin.view, sites, origin.stand_in)
    assert {c.spelled for c in entry.routes(def_)} == {
        c.spelled for c in origin.entry.routes(def_)
    }


def test_a_recursion_of_forwarders_goes_round_to_the_cap(origin: Origin) -> None:
    # No cycle cut while route_hops() stands (design section 3): today's routes go round to the cap.
    assert route_hops() == 4
    chains = {chain.spelled for chain in origin.entry.routes(_def("rtarget"))}
    assert chains == {(_at("RT"), _at("RA"), _at("RB"), _at("RA"))}


# --- written / constant / ruled_out ----------------------------------------------------------------------------


def test_each_how_and_the_route_constants_ruling_a_run_out(origin: Origin) -> None:
    def_ = _def("target")
    slow = _by_chain(origin.run_calls(def_, _statement(origin, def_, "S_SLOW")))
    assert slow[(_at("PLAIN"),)] == (
        (Handed("mode", "'slow'", LITERAL, _at("PLAIN")),),
        False,
    )
    assert slow[(_at("EXPR"),)] == (
        (Handed("mode", "'fast'", DEFAULT, _at("EXPR")),),
        True,
    )
    assert slow[(_at("FORWARD"), _at("OUTER"))] == (
        (Handed("mode", "'fast'", DEFAULT, _at("FORWARD")),),
        True,
    )
    flag = _by_chain(origin.run_calls(def_, _statement(origin, def_, "S_FLAG")))
    assert flag[(_at("PLAIN"),)] == (
        (Handed("flag", "True", LITERAL, _at("PLAIN")),),
        False,
    )
    assert flag[(_at("EXPR"),)] == (
        (Handed("flag", "x + 1", EXPRESSION, _at("EXPR")),),
        False,
    )
    # read on out through the forwarder to where it is written; its constant rules the run out
    assert flag[(_at("FORWARD"), _at("OUTER"))] == (
        (Handed("flag", "False", LITERAL, _at("OUTER")),),
        True,
    )
    assert flag[(_at("REBINDING"),)] == (
        (Handed("flag", "flag", EXPRESSION, _at("REBINDING")),),
        False,
    )
    assert flag[(_at("RUN"), _at("VIA"))] == (
        (Handed("flag", "True", LITERAL, _at("VIA")),),
        False,
    )


def test_the_list_is_sorted_by_chain(origin: Origin) -> None:
    def_ = _def("target")
    found = origin.run_calls(def_, _statement(origin, def_, "S_FLAG"))
    assert [one.chain for one in found] == sorted(
        (one.chain for one in found),
        key=lambda chain: [
            (a.rpartition(":")[0], int(a.rpartition(":")[2])) for a in chain
        ],
    )


# --- bound again ---------------------------------------------------------------------------------------------


def test_a_binding_the_route_constants_leave_running_gives_its_value(
    origin: Origin,
) -> None:
    def_ = _def("target2")
    found = _by_chain(origin.run_calls(def_, _statement(origin, def_, "S2")))
    # sim=(1,): a tuple display is settled and not None, so `flag = True` runs: bound again, and the run is not
    # ruled out
    assert found[(_at("C2_TUPLE"),)] == ((Handed("flag", "True", BOUND),), False)
    # sim=[1]: a list display may change in place, so it decides nothing (the map's 2.2 rule, the auditor's
    # Q397-Q401): `if sim is not None:` is undecided and flag unknown.  A correct reading given up to the sound rule
    # (the auditor's R152, label (b)): a list is never None, whatever is done to it.
    assert found[(_at("C2_SIM"),)] == ((Handed("flag", how=UNKNOWN),), False)
    # sim left to None: the binding is ruled out, flag holds the literal handed, which rules the run out
    assert found[(_at("C2_NONE"),)] == (
        (Handed("flag", "False", LITERAL, _at("C2_NONE")),),
        True,
    )


@pytest.mark.parametrize(
    "name, mark, statement",
    [
        ("target3", "C3", "S3"),  # flag: bool = True
        ("target4", "C4", "S4"),  # flag = other = True
    ],
)
def test_value_of_reads_the_binding_as_python_binds_it(
    origin: Origin, name, mark, statement
) -> None:
    # tmaeno's Q-D: value_of gives e; today's bound_on_route says UNSET here (a level-1 (a), design section 4).
    # sim=(1,), a settled display, decides `if sim is not None:` (a list display would not: the map's 2.2 rule).
    def_ = _def(name)
    found = _by_chain(origin.run_calls(def_, _statement(origin, def_, statement)))
    assert found[(_at(mark),)] == ((Handed("flag", "True", BOUND),), False)


def test_a_walrus_binding_is_not_held_by_ifs_alone(origin: Origin) -> None:
    # held = (flag := True): the binding's key is the :=, none of the def's statements.  A := may sit in a
    # comprehension, an `or` or an IfExp arm, where Python may bind nothing, and the views do not say: UNSET, as
    # today (tmaeno 2026-12-09, "unknown"; design draft 3.2, section 4).  The stand-ins read the := key
    # (df265b0e), so nothing raises.
    def_ = _def("target5")
    statement = _statement(origin, def_, "S5")
    (chain,) = [one for one in origin.entry.routes(def_) if one.spelled == (_at("C5"),)]
    # The gathering is the map's 2.2 since the shared-parts switch, read through ORIGIN.
    assert origin.handed.bound_again("flag", def_, chain.calls)
    assert origin.handed.bound("flag", def_, chain.calls, statement) is UNSET
    found = _by_chain(origin.run_calls(def_, statement))
    assert found[(_at("C5"),)] == ((Handed("flag", how=UNKNOWN),), False)


def test_a_handler_binding_gives_no_value(origin: Origin) -> None:
    # except ValueError as flag: the binding's key is the handler (value_of: except-name).  Bound again (no test
    # rules it out), and no value: how "unknown", as today.
    def_ = _def("target8")
    found = _by_chain(origin.run_calls(def_, _statement(origin, def_, "S8")))
    assert found[(_at("C8"),)] == ((Handed("flag", how=UNKNOWN),), False)


def test_a_binding_in_a_loop_gives_no_value(origin: Origin) -> None:
    def_ = _def("target6")
    found = _by_chain(origin.run_calls(def_, _statement(origin, def_, "S6")))
    assert found[(_at("C6"),)] == ((Handed("flag", how=UNKNOWN),), False)


def test_a_binding_on_another_arm_than_the_statement_is_unset(
    origin: Origin,
) -> None:
    # values_along finds no way from the body's binding to the else's statement on the arms the constants take
    # (ArmsInconsistent, 11.3 rule 4): bound() answers UNSET, and the record says how "unknown", as today's records
    # do for an UNSET bound.  Today's bound_on_route does not ask whether the binding reaches the statement and
    # gives the binding's value (True) where Python gives the route's: a level-1 (a), today's builder short of
    # Python (design draft 3.1, section 4).
    def_ = _def("target7")
    statement = _statement(origin, def_, "S7")
    (chain,) = [one for one in origin.entry.routes(def_) if one.spelled == (_at("C7"),)]
    assert origin.handed.bound("flag", def_, chain.calls, statement) is UNSET
    found = _by_chain(origin.run_calls(def_, statement, ["flag"]))
    assert found[(_at("C7"),)] == ((Handed("flag", how=UNKNOWN),), False)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="7.6a 1.6: run_calls rules on one value per parameter name (ruled_out_by), so a test above a binding "
    "again reads the bound value: `if x is None` reads x = None and rules out a run Python makes; fixed when "
    "run_calls moves to rules_out(..., names=...) with 7.6a2's first commit",
)
def test_a_test_above_a_binding_again_reads_the_parameter_handed(
    origin: Origin,
) -> None:
    # btarget("abc", True): SB runs, as x is "abc" at the early exit; x holds None only from the binding below it.
    def_ = _def("btarget")
    found = _by_chain(origin.run_calls(def_, _statement(origin, def_, "SB"), ["x"]))
    assert found[(_at("CB"),)] == ((Handed("x", "None", BOUND),), False)


# A parameter bound again twice, the second binding's guard reading the name below the first: twice("a", "m") binds
# x to None, then `if x is None` binds it to "b", so x is "b" at TW_P and tinner runs TW_IN.  Handed.bound and
# bound_again rule a binding again out on the route's entry constants by the bare name, so the guard reads x = "a"
# and the second binding is ruled out (the auditor's Q431q, cause (x)).  The fix reads them by binding (7.6a2's
# first commit): the sound answer is UNSET (both bindings run) or, with a wider bound rule, "b".
_BOUND_TWICE = (
    "7.6a (x): Handed.bound / bound_again rule a binding again out by the bare name on the entry constants, so a "
    "guard below another binding again reads the handed value; fixed when they read by binding with 7.6a2's first "
    "commit"
)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_BOUND_TWICE)
def test_a_guard_below_another_binding_again_does_not_take_the_entry_value(
    origin: Origin,
) -> None:
    # lock (iv), c1: today x is BOUND None at TW_P (the first binding, the second ruled out on x = "a").
    def_ = _def("twice")
    found = _by_chain(origin.run_calls(def_, _statement(origin, def_, "TW_P"), ["x"]))
    assert found[(_at("TW_C1"),)][0] in (
        (Handed("x", how=UNKNOWN),),
        (Handed("x", "'b'", BOUND),),
    )


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_BOUND_TWICE)
def test_a_forwarded_parameter_bound_again_twice_does_not_rule_the_callee_out(
    origin: Origin,
) -> None:
    # lock (iv), c2: touter forwards x, bound again twice, to tinner; today constant(y) is None at the forwarder and
    # `if y is None: return` rules TW_IN out, a run Python makes (y is "b").
    def_ = _def("tinner")
    found = _by_chain(origin.run_calls(def_, _statement(origin, def_, "TW_IN")))
    assert found[(_at("TW_FW"), _at("TW_C2"))][1] is False


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="7.6a (xii): Origin.written follows a forwarder whose outer parameter the route binds again and reports "
    "the outer call's argument; fixed by the querier's commit right after 7.6a2's first commit's pair",
)
def test_a_forwarder_binding_its_parameter_again_is_where_the_handing_is_read(
    origin: Origin,
) -> None:
    # lock (v): today the route (TW_FW, TW_C2) reports x handed the literal "a" at TW_C2, though touter binds x again
    # before TW_FW.  The handing is read at the forwarder: x unknown there, or bound again to "b".
    def_ = _def("tinner")
    found = _by_chain(origin.run_calls(def_, _statement(origin, def_, "TW_IN")))
    assert found[(_at("TW_FW"), _at("TW_C2"))][0] in (
        (Handed("x", how=UNKNOWN, at=_at("TW_FW")),),
        (Handed("x", "'b'", BOUND, at=_at("TW_FW")),),
    )


# --- the print filter ----------------------------------------------------------------------------------------


def test_print_routes_are_kept_where_a_literal_default_or_bound_value_is_handed(
    origin: Origin,
) -> None:
    def_ = _def("target")
    kept = {
        one.chain
        for one in origin.print_calls(
            def_, _statement(origin, def_, "S_FLAG"), ["flag"]
        )
    }
    assert (_at("PLAIN"),) in kept and (_at("FORWARD"), _at("OUTER")) in kept
    assert (
        (_at("EXPR"),) not in kept
        and (_at("REBINDING"),) not in kept
        and (_at("NOBODY"),) not in kept
    )
