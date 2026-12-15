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
from bamboo.codemap.core.flowview import Arg
from bamboo.codemap.core.keys import DefKey, Module
from bamboo.codemap.core.view import UNSET, FlowView
from bamboo.codemap.panda.view import route_hops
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


def limited(tasks, n=None):
    log.info(f"start {n}")  # @AT_TOP
    for task in tasks:
        if n is not None and task:
            n -= 1
    return n


def lcall():
    limited([1, 2])  # @AT_C


def fsingle(y, m):
    log.info("fsingle runs")  # @FS_P
    return y


def fouter(x, mode):
    if mode == "m":
        x = "b"
    return fsingle(x, mode)  # @FS_FW


def fcall():
    fouter("a", "m")  # @FS_C


def missing(a, b=4):
    log.info("missing runs")  # @MS_P
    return a


def mcall():
    missing(1)  # @MS_C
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
    sites = view.Sites(Builder(calls, index).build(), index, unheld={})
    flow = FlowView(index)
    return Origin(Entry(flow, sites))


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
    return view.Sites(found, sites.index, unheld=sites.unheld)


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
    entry = Entry(origin.view, sites)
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
    # sim=[1]: a list display may change in place, so its value decides nothing (the map's 2.2 rule, the auditor's
    # Q397-Q401), yet it reaches Point as its Shape, read for identity and type alone (7.6a2's commit 3, cause (iii)
    # "a list / set display handed as its Shape", class (b), the auditor's R215): a list is never None, whatever is
    # done to it, so `if sim is not None:` holds and `flag = True` runs, bound again as for the tuple, and the run is
    # not ruled out (until commit 3: flag unknown, the correct reading given up to the sound rule, R152 label (b))
    assert found[(_at("C2_SIM"),)] == ((Handed("flag", "True", BOUND),), False)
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
    # sim=(1,), a settled display, decides `if sim is not None:` (a list display does too from 7.6a2's commit 3, as
    # its Shape: cause (iii), C2_SIM).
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
    assert origin.handed.bound_again("flag", def_, chain.calls, at=statement)
    assert origin.handed.bound("flag", def_, chain.calls, statement) is UNSET
    found = _by_chain(origin.run_calls(def_, statement))
    assert found[(_at("C5"),)] == ((Handed("flag", how=UNKNOWN),), False)


def test_a_handler_binding_gives_no_value(origin: Origin) -> None:
    # except ValueError as flag: the binding's key is the handler (value_of: except-name).  Python deletes the
    # handler's name at the handler's end, so the binding reaches S8 on no way: not bound again at S8 (bound_again's
    # `at`, cause (xv); before it, bound again with no value, how "unknown").  So S8 reads the parameter: the
    # literal False C8 hands.  The run is ruled out: on this route `if flag:` raises (unbound) or reads False, and
    # S8 never runs (rules_out by binding reads only the parameter reaching the test).
    def_ = _def("target8")
    found = _by_chain(origin.run_calls(def_, _statement(origin, def_, "S8")))
    assert found[(_at("C8"),)] == ((Handed("flag", "False", LITERAL, _at("C8")),), True)


def test_a_binding_in_a_loop_gives_no_value(origin: Origin) -> None:
    def_ = _def("target6")
    found = _by_chain(origin.run_calls(def_, _statement(origin, def_, "S6")))
    assert found[(_at("C6"),)] == ((Handed("flag", how=UNKNOWN),), False)


def test_a_binding_on_another_arm_than_the_statement_is_unset(
    origin: Origin,
) -> None:
    # values_along finds no way from the body's binding to the else's statement on the arms the constants take
    # (ArmsInconsistent, 11.3 rule 4): bound() answers UNSET.  The binding reaches S7 on no way, so the parameter
    # is not bound again at S7 (bound_again's `at`, cause (xv)), and the record says what the route hands: the
    # literal False, Python's value there.  Before `at` it said how "unknown"; today's bound_on_route gives the
    # binding's value (True), a level-1 (a), today's builder short of Python (design draft 3.1, section 4).  The
    # run is ruled out from 7.6a2's commit 3 (cause (iii) "a list / set display handed as its Shape", class (b), the
    # auditor's R215): sim=[1] reaches Point as a list Shape, never None, so `if sim is not None:` holds and the
    # else holding S7 does not run on this route (until commit 3 undecided, so not ruled out).
    def_ = _def("target7")
    statement = _statement(origin, def_, "S7")
    (chain,) = [one for one in origin.entry.routes(def_) if one.spelled == (_at("C7"),)]
    assert origin.handed.bound("flag", def_, chain.calls, statement) is UNSET
    found = _by_chain(origin.run_calls(def_, statement, ["flag"]))
    assert found[(_at("C7"),)] == (
        (Handed("flag", "False", LITERAL, _at("C7")),),
        True,
    )


def test_a_test_above_a_binding_again_reads_the_parameter_handed(
    origin: Origin,
) -> None:
    # btarget("abc", True): SB runs, as x is "abc" at the early exit; x holds None only from the binding below it.
    # run_calls rules by binding (7.6a 1.6, 7.6a2's first commit): the test above the binding reads the parameter
    # handed; one value per name read it as the bound None and ruled out a run Python makes.
    def_ = _def("btarget")
    found = _by_chain(origin.run_calls(def_, _statement(origin, def_, "SB"), ["x"]))
    assert found[(_at("CB"),)] == ((Handed("x", "None", BOUND),), False)


# A parameter bound again twice, the second binding's guard reading the name below the first: twice("a", "m") binds
# x to None, then `if x is None` binds it to "b", so x is "b" at TW_P and tinner runs TW_IN.  Handed.bound and
# bound_again read by binding (7.6a2's first commit): ruling a binding again out on the route's entry constants
# by the bare name read the guard as x = "a" and ruled the second binding out (the auditor's Q431q, cause (x)).
# The sound answer is UNSET (both bindings run) or, with a wider bound rule, "b".


def test_a_guard_below_another_binding_again_does_not_take_the_entry_value(
    origin: Origin,
) -> None:
    # c1: by the bare name, x was BOUND None at TW_P (the first binding, the second ruled out on x = "a").
    def_ = _def("twice")
    found = _by_chain(origin.run_calls(def_, _statement(origin, def_, "TW_P"), ["x"]))
    assert found[(_at("TW_C1"),)][0] in (
        (Handed("x", how=UNKNOWN),),
        (Handed("x", "'b'", BOUND),),
    )


def test_a_forwarded_parameter_bound_again_twice_does_not_rule_the_callee_out(
    origin: Origin,
) -> None:
    # c2: touter forwards x, bound again twice, to tinner; by the bare name constant(y) was None at the forwarder
    # and `if y is None: return` ruled TW_IN out, a run Python makes (y is "b").
    def_ = _def("tinner")
    found = _by_chain(origin.run_calls(def_, _statement(origin, def_, "TW_IN")))
    assert found[(_at("TW_FW"), _at("TW_C2"))][1] is False


def test_a_forwarder_binding_its_parameter_again_is_where_the_handing_is_read(
    origin: Origin,
) -> None:
    # lock (v), cause (xii): touter binds x again before TW_FW, so the handing is read at the forwarder, not at
    # TW_C2's literal "a" (before (xii) written crossed the forwarder).  2.2's handed_step stops there, bound-again;
    # its two bindings again both run on this route, so 2.2's bound gives no value: x unknown at TW_FW.
    def_ = _def("tinner")
    found = _by_chain(origin.run_calls(def_, _statement(origin, def_, "TW_IN")))
    assert found[(_at("TW_FW"), _at("TW_C2"))][0] == (
        Handed("x", how=UNKNOWN, at=_at("TW_FW")),
    )


def test_a_forwarder_binding_its_parameter_once_hands_the_bound_value(
    origin: Origin,
) -> None:
    # (xii): fouter binds x again to "b" under `if mode == "m"`, which the route's "m" runs, and forwards x and mode.
    # The handing of y is read at FS_FW: x bound again to "b", 2.2's bound value there.  m is forwarded unchanged and
    # read on out to FS_C's literal.
    def_ = _def("fsingle")
    found = _by_chain(
        origin.run_calls(def_, _statement(origin, def_, "FS_P"), ["y", "m"])
    )
    assert found[(_at("FS_FW"), _at("FS_C"))] == (
        (
            Handed("x", "'b'", BOUND, _at("FS_FW")),
            Handed("mode", "'m'", LITERAL, _at("FS_C")),
        ),
        False,
    )


@pytest.mark.parametrize(
    "planted",
    [
        pytest.param({"b": Arg(None, "unknown")}, id="xiii-unknown"),
        pytest.param({}, id="xiv-no-argument"),
    ],
)
def test_an_argument_the_views_do_not_give_is_unknown_not_the_default(
    origin: Origin, monkeypatch: pytest.MonkeyPatch, planted: dict
) -> None:
    # (xiii) / (xiv): where the views give b no argument at MS_C -- an argument a spread may fill (unknown), or no
    # argument at all (they cannot bind the call, it does not reach the def) -- the handing is unknown there.  Before
    # (xii) written read both as b's default 4, a value the call may not leave.  Neither shape is met on the pins
    # (0 / 0 / 0, census_twice tw2), so the views' answer is planted.
    def_ = _def("missing")
    monkeypatch.setattr(
        origin.handed, "arguments", lambda caller, callee: dict(planted)
    )
    found = _by_chain(origin.run_calls(def_, _statement(origin, def_, "MS_P"), ["b"]))
    assert found[(_at("MS_C"),)][0] == (Handed("b", how=UNKNOWN, at=_at("MS_C")),)


# --- the print filter ----------------------------------------------------------------------------------------


def test_a_binding_again_below_the_print_leaves_the_parameter_its_default(
    origin: Origin,
) -> None:
    # fixture_at (2.2's bound_again `at`, cause (xv)): `n -= 1` sits in a loop below AT_TOP, under
    # `if n is not None`, and reaches AT_TOP on no way.  So the print reads n's own value, the default None, and the
    # route stays among the print's.  Without `at` the loop's binding counted (by binding its guard is not ruled
    # out: the back edge reaches it), and the print got n unknown and lost the route (7.6a2 commit 1's 6 / 6 / 6,
    # getTasksToBeProcessed_JEDI's maxNumJobs).
    def_ = _def("limited")
    top = _statement(origin, def_, "AT_TOP")
    (chain,) = origin.entry.routes(def_)
    assert origin.handed.bound_again("n", def_, chain.calls, at=top) is False
    found = _by_chain(origin.run_calls(def_, top, ["n"]))
    assert found[(_at("AT_C"),)] == (
        (Handed("n", "None", DEFAULT, _at("AT_C")),),
        False,
    )
    assert [one.chain for one in origin.print_calls(def_, top, ["n"])] == [
        (_at("AT_C"),)
    ]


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


def test_origin_reads_the_point_stand_ins_its_handed_reads(origin: Origin) -> None:
    # 7.6a2's commit 4 (the auditor's R221): ORIGIN's own expr_facts / display_element / params_tested are core's
    # PointStandIns, the one its Handed reads -- one per view, so the guards are read once and a raised Reason is
    # counted where the harnesses print it (Handed.raised)
    assert origin.stand_in is origin.handed.points
    assert origin.handed.raised is origin.stand_in.raised
