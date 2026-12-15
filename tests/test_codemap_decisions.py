"""FlowView.guards_of (8.3, v0.35), PointStandIns and Handed's rule by binding (7.6a's design 1.6, 3.4, 4;
x13_cx/p226/design_76a.md draft 3 and amendments)."""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import handed as handed_mod
from bamboo.codemap.core import pathcond, view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.decisions import PointStandIns
from bamboo.codemap.core.evaluator import NOT_KNOWN, Env, Known, Shape
from bamboo.codemap.core.flowview import ArmsInconsistent
from bamboo.codemap.core.keys import Binding, DefKey, Module
from tests.codemap_roots import FIXTURE, fixture_roots

PACKAGE = "pkg"
MODULE = Module(FIXTURE, f"{PACKAGE}/m.py")

_SOURCE = """\
def guarded(mode, flag, items):
    if mode is None:
        return 0
    if flag:
        pass
    else:
        raise ValueError(mode)
    while flag:
        if mode == "w":
            continue
        x = 1
    if mode in ("a", "b"):
        if not flag:
            y = 2
        else:
            y = [n for n in items]
    try:
        z = 3
    except KeyError as error:
        z = error
    f = lambda: mode == "l"
    shape = ("t", 1)
    listed = [1, *items]
    keyed = {"k": mode, "j": 2}
    return x, y, z, f, shape, listed, keyed, -1

def outer():
    return guarded("a", True, [1])

TOP = 1
"""

_REBOUND = """\
def btarget(x, flag):
    if x is None:
        return 0
    if flag:
        x = None
    read = 1
    return read

def bcall():
    return btarget("abc", True)

def ntarget(newStatus, check):
    if newStatus in ["cancelled", "closed"]:
        newStatus = "failed"
    if check and newStatus == "queued":
        here = 1
    return here

def ncall_queued():
    return ntarget("queued", True)

def ncall_cancelled():
    return ntarget("cancelled", True)

def ltarget(sim):
    if sim is None:
        return 0
    there = 1
    return there

def lcall():
    return ltarget([1])
"""


def _setup(tmp_path: Path, source: str):
    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(textwrap.dedent(source))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    sites = view.Sites(Builder(calls, calls.index).build(), calls.index, unheld={})
    flow = view.FlowView(calls.index)
    return flow, sites, handed_mod.Handed(flow)


def _key(qualname: str) -> DefKey:
    return DefKey(MODULE, qualname, 0)


class _ByName(Env):
    """Today's reading, for comparison: every binding of a name holds the constant handed by that name."""

    def __init__(self, constants: dict[str, object]) -> None:
        self.constants = constants

    def value(self, key: Binding) -> object:
        return Known(self.constants[key.name]) if key.name in self.constants else NOT_KNOWN


def test_guards_of_is_pathconds_guards_at_every_statement(tmp_path):
    """8.3 guards_of ports pathcond.guards as is (the differential check's (vi), expected 0): early exits by body and
    by else, the enclosing ifs, no while or try, nothing above a lambda; none outside a function."""
    flow, _, _ = _setup(tmp_path, _SOURCE)
    tree = flow.index.trees[MODULE]
    func = next(one for one in ast.walk(tree) if isinstance(one, ast.FunctionDef) and one.name == "guarded")
    seen = 0
    for node in ast.walk(func):
        if not isinstance(node, (ast.stmt, ast.ExceptHandler)) or node is func:
            continue
        today = [
            (flow._span(one.test), one.runs_on, flow._span(one.at), one.exit) for one in pathcond.guards(node, func)
        ]
        ported = [(one.test, one.runs_on, one.at, one.exit) for one in flow.guards_of(flow._span(node))]
        assert ported == today, ast.unparse(node)[:40]
        seen += bool(today)
    assert seen >= 8
    (top,) = [one for one in tree.body if isinstance(one, ast.Assign)]
    assert flow.guards_of(flow._span(top)) == [] and flow.function_of(flow._span(top)) is None
    (y2,) = [one for one in ast.walk(func) if isinstance(one, ast.Assign) and one.lineno == 14]
    assert [(g.at.line, g.runs_on, g.exit) for g in flow.guards_of(flow._span(y2))] == [
        (13, True, False), (12, True, False), (2, False, True), (4, True, True)
    ]


#: ValueStandIns' answers over _SOURCE, written down at 7f6b3e07 before panda.standin_values went (7.6a2's commit 5;
#: the auditor's R220): the comparison PointStandIns was built against, kept executable.  Per constants set: the
#: statement lines ruled out, and the ``if`` arms taken -- arms_taken at a place is the arms of the tests on lines
#: above it (today's rule, any nesting).
_CONSTANTS = ({"mode": None}, {"mode": "a", "flag": False}, {"mode": "w", "flag": True}, {"flag": 0}, {})
_RULED_OUT = (
    [4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23, 24, 25],
    [3, 5, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23, 24, 25],
    [3, 7, 11, 13, 14, 16],
    [5, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23, 24, 25],
    [],
)
_ARMS = (
    {2: "body", 9: "orelse", 12: "orelse"},
    {2: "orelse", 4: "orelse", 9: "orelse", 12: "body", 13: "body"},
    {2: "orelse", 4: "body", 9: "body", 12: "orelse", 13: "orelse"},
    {4: "orelse", 13: "body"},
    {},
)
#: params_tested by statement line: ["mode"] at 3 / 4, none at these, ["flag", "mode"] at every other statement
_TESTS_MODE, _TESTS_NONE = {3, 4}, {1, 2, 27, 28, 30}
#: display_shape where it finds one (None at every other expression), and display_element where it finds one
_SHAPES = {"('t', 1)": ("tuple", 2), "(x, y, z, f, shape, listed, keyed, -1)": ("tuple", 8),
           "('a', 'b')": ("tuple", 2), "[1]": ("list", 1)}  # fmt: skip
_ELEMENTS = {
    ("('t', 1)", (0,)): "'t'", ("('t', 1)", (1,)): "1", ("[1, *items]", (0,)): "1",
    ("{'k': mode, 'j': 2}", ("k",)): "mode", ("{'k': mode, 'j': 2}", ("j",)): "2",
    ("(x, y, z, f, shape, listed, keyed, -1)", (0,)): "x", ("(x, y, z, f, shape, listed, keyed, -1)", (1,)): "y",
    ("(x, y, z, f, shape, listed, keyed, -1)", (2,)): "z", ("('a', 'b')", (0,)): "'a'", ("('a', 'b')", (1,)): "'b'",
    ("[1]", (0,)): "1",
}  # fmt: skip
#: expr_facts' kind by text (its text is ast.unparse; its name the text for a name, else None)
_KINDS = {
    "name": {"KeyError", "TOP", "ValueError", "error", "f", "flag", "guarded", "items", "keyed", "listed", "mode", "n",
             "shape", "x", "y", "z"},
    "constant": {"'a'", "'b'", "'j'", "'k'", "'l'", "'t'", "'w'", "0", "1", "2", "3", "None", "True"},
    "display": {"('a', 'b')", "('t', 1)", "(x, y, z, f, shape, listed, keyed, -1)", "[1, *items]", "[1]"},
}  # fmt: skip


def test_point_stand_ins_answer_as_the_value_stand_ins_did(tmp_path):
    """PointStandIns against the value stand-ins' answers written down above (their comparison, the auditor's R214 /
    R220): with constants read by name, the places ruled out and the arms taken, the parameters tested, and over
    every expression the display shape, the display element at six step shapes, and the expression's facts."""
    flow, _, _ = _setup(tmp_path, _SOURCE)
    new = PointStandIns(flow)
    guarded = _key("guarded")
    tree = flow.index.trees[MODULE]
    statements = [flow._span(one) for one in ast.walk(tree) if isinstance(one, ast.stmt)]
    for constants, ruled, arms in zip(_CONSTANTS, _RULED_OUT, _ARMS, strict=True):
        env = _ByName(constants)
        assert sorted(place.line for place in statements if new.ruled_out(place, guarded, env)) == ruled
        for place in statements:
            taken = sorted((arm.stmt.line, arm.part) for arm in new.arms_taken(guarded, place, env))
            assert taken == sorted((line, part) for line, part in arms.items() if line < place.line), place.line
    for place in statements:
        tests = [] if place.line in _TESTS_NONE else ["mode"] if place.line in _TESTS_MODE else ["flag", "mode"]
        assert new.params_tested(place, guarded) == tests, place.line
    for node in ast.walk(tree):
        if not isinstance(node, ast.expr):
            continue
        span = flow._span(node)
        if flow._expr(span) is not node:
            continue
        text = ast.unparse(node)
        shape = new.display_shape(span)
        assert (shape.kind, shape.length) == _SHAPES[text] if shape is not None else text not in _SHAPES, text
        for steps in ((0,), (1,), (2,), ("k",), ("j",), (0, 0)):
            element = new.display_element(span, steps)
            want = _ELEMENTS.get((text, steps))
            assert (ast.unparse(flow._expr(element)) if element is not None else None) == want, (text, steps)
        facts = new.expr_facts(span)
        kind = next((one for one, texts in _KINDS.items() if text in texts), "other")
        assert (facts.text, facts.kind, facts.name) == (text, kind, text if kind == "name" else None), text
    assert not new.raised  # decision 9's count: none expected here


def test_the_rule_by_binding_reads_a_test_above_a_binding_again_by_the_parameters_own_value(tmp_path):
    """7.6a's design 1.6: on bcall's route, line 2's ``x`` is reached by the parameter alone and reads "abc", so line
    6 is not ruled out -- today's rule (lock (i), 5d83de83) says it is."""
    flow, sites, handed = _setup(tmp_path, _REBOUND)
    target = _key("btarget")
    place = next(ref.key for ref in flow.stmts_of(target) if ref.key.line == 6)
    (route,) = [one.calls for one in view.routes(flow, sites, target) if len(one.calls) == 1]
    assert not handed.rules_out(place, target, route)  # today's rule said True (lock (i), flipped here)
    assert not handed.raised


def test_a_read_both_bindings_reach_is_narrowed_by_the_arms_the_route_takes(tmp_path):
    """1.5's class (updateInputStatusJedi's ``newStatus``): with "queued" the binding again does not run, so the read
    holds the parameter's "queued" and the place runs; with "cancelled" it runs, the read holds "failed", and the
    place is ruled out -- as today's rule reads both."""
    flow, sites, handed = _setup(tmp_path, _REBOUND)
    target = _key("ntarget")
    place = next(ref.key for ref in flow.stmts_of(target) if ref.key.line == 16)
    routes = {one.calls[0].site.scope.qualname: one.calls for one in view.routes(flow, sites, target)
              if len(one.calls) == 1}
    for caller, ruled in (("ncall_queued", False), ("ncall_cancelled", True)):
        route = routes[caller]
        assert handed.rules_out(place, target, route) is ruled
    assert not handed.raised


def test_a_list_display_handed_is_its_shape(tmp_path):
    """R179i's lock, flipped at 7.6a2's commit 3 (cause (iii) "a list / set display handed as its Shape", the
    auditor's R215): ``ltarget([1])``'s ``sim`` reaches Point as a list Shape, so ``sim is None`` is False -- the
    ``return 0`` under it is ruled out (23f921e5: NOT_KNOWN, not ruled out), the read after it is not."""
    flow, sites, handed = _setup(tmp_path, _REBOUND)
    target = _key("ltarget")
    early, place = (next(ref.key for ref in flow.stmts_of(target) if ref.key.line == line) for line in (27, 28))
    (route,) = [one.calls for one in view.routes(flow, sites, target) if len(one.calls) == 1]
    env = handed.binding_env(target, route)
    own = Binding(flow._span(flow.node_of(target)), "sim")
    assert env.value(own) == Known(Shape("list", 1), "handed")
    assert handed.rules_out(early, target, route)
    assert not handed.rules_out(place, target, route)


def test_the_env_is_one_per_route_and_shows_shapes(tmp_path):
    flow, sites, handed = _setup(tmp_path, _REBOUND)
    target = _key("ntarget")
    (route,) = [one.calls for one in view.routes(flow, sites, target)
                if one.calls[0].site.scope.qualname == "ncall_queued"]
    own = Binding(flow._span(flow.node_of(target)), "newStatus")
    assert handed.binding_env(target, route).value(own) == Known("queued", "handed")
    assert handed.binding_env(target, route) is handed.binding_env(target, route)  # one per (def, route)
    assert handed_mod._point(calls_mod.Displayed(2, tuple)) == Shape("tuple", 2)


_TWICE = """\
def inner(y, m):
    if y is None:
        return 0
    there = 1
    return there

def outer(x, mode):
    if mode == "m":
        x = None
    if x is None:
        x = "b"
    return inner(x, mode)

def caller():
    return outer("a", "m")

def t(x, mode):
    if mode == "m":
        x = None
    if x is None:
        x = "b"
    place = 1
    return place

def c():
    return t("a", "m")
"""


def test_a_second_binding_again_is_ruled_on_by_the_value_the_first_leaves(tmp_path):
    """Cause (x): bound / bound_again rule a binding again out by the parameters' entry constants read by bare name.
    In ``t("a", "m")`` x is None after line 19, so line 20's ``x is None`` holds and line 21 binds "b" -- but read
    with the entry "a" it is ruled out, and bound takes line 19's None as the one binding left.  Through outer as
    a forwarder, constant() hands inner's y None, so the rule by binding too rules line 4 out where Python runs it;
    and handed_constants hands t's x None at line 22, where Python's is "b".  Lock (iii), flipped at 7.6a2's commit 1:
    bound / bound_again read by binding leave both bindings running, so x is unknown (UNSET), sound."""
    flow, sites, handed = _setup(tmp_path, _TWICE)
    inner, t = _key("inner"), _key("t")
    there = next(ref.key for ref in flow.stmts_of(inner) if ref.key.line == 4)
    (through,) = [one.calls for one in view.routes(flow, sites, inner) if len(one.calls) == 2]
    assert not handed.rules_out(there, inner, through)
    place = next(ref.key for ref in flow.stmts_of(t) if ref.key.line == 22)
    (route,) = [one.calls for one in view.routes(flow, sites, t) if len(one.calls) == 1]
    held = handed.handed_constants(t, ["x"], route, at=place)
    assert "x" not in held or held["x"] == "b"
    assert not handed.raised  # the by-name variant's crash would show here (the auditor's R191)


_LONE = """\
def gtarget(flag, x):
    if flag:
        if x is None:
            return 0
        inner = 1
    after = 2
    return after

def gcall():
    return gtarget(False, None)
"""


def test_a_read_one_binding_reaches_is_not_narrowed_and_rules_soundly(tmp_path):
    """The auditor's R188: a read one binding reaches is left as is (reaching None) -- here ``x`` at line 3, whose
    statement does not run on gcall's route (flag False).  Line 5 is ruled out (Python does not run it: ``if flag``
    is false), line 6 is not (Python runs it)."""
    flow, sites, handed = _setup(tmp_path, _LONE)
    target = _key("gtarget")
    (route,) = [one.calls for one in view.routes(flow, sites, target) if len(one.calls) == 1]
    tree = flow.index.trees[MODULE]
    (read,) = [one for one in ast.walk(tree) if isinstance(one, ast.Name) and one.id == "x" and one.lineno == 3]
    name = flow.expr_of(flow._span(read))
    assert len(name.bindings) == 1 and handed.binding_env(target, route).reaching(name) is None
    inner = next(ref.key for ref in flow.stmts_of(target) if ref.key.line == 5)
    after = next(ref.key for ref in flow.stmts_of(target) if ref.key.line == 6)
    assert handed.rules_out(inner, target, route) and not handed.rules_out(after, target, route)


def test_a_raised_env_error_is_counted_not_swallowed(tmp_path):
    """The auditor's R191: an Env that raises makes the guard unknown (7.6's promise) and is counted by its source in
    PointStandIns.raised -- a reader's bug is never a silent unknown."""
    flow, _, _ = _setup(tmp_path, _SOURCE)
    points = PointStandIns(flow)

    class Broken(Env):
        def value(self, key):  # type: ignore[no-untyped-def]
            raise TypeError("'dict' object is not callable")

    place = next(ref.key for ref in flow.stmts_of(_key("guarded")) if ref.key.line == 14)
    assert not points.ruled_out(place, _key("guarded"), Broken())
    assert points.raised["env.value: TypeError"] >= 1 and set(points.raised) == {"env.value: TypeError"}


def test_values_along_for_one_local_is_that_local_of_the_full_answer(tmp_path):
    """The perf commit after 7.6a2's commit 1: values_along(..., local=name) gives the list the full answer holds for
    that name (none where it holds none), and no other key -- at every statement of the fixtures, with no arms and
    with the arms a route's constants take."""
    for source in (_REBOUND, _TWICE, _LONE):
        flow, sites, handed = _setup(tmp_path / str(abs(hash(source))), source)
        tree = flow.index.trees[MODULE]
        for func in (one for one in tree.body if isinstance(one, ast.FunctionDef)):
            def_ = _key(func.name)
            names = {one.binding.name for one in flow.bindings_of(def_)}
            routes = [one.calls for one in view.routes(flow, sites, def_)] or [()]
            for ref in flow.stmts_of(def_):
                for route in routes:
                    arms = handed.points.arms_taken(def_, ref.key, handed.binding_env(def_, route)) if route else []
                    try:
                        full = flow.values_along(arms, ref.key)
                    except ArmsInconsistent:
                        for name in names:  # no way takes the arms: the same for one local
                            with pytest.raises(ArmsInconsistent):
                                flow.values_along(arms, ref.key, local=name)
                        continue
                    for name in names:
                        one = flow.values_along(arms, ref.key, local=name)
                        assert one == ({name: full[name]} if name in full else {}), (func.name, ref.key.line, name)
