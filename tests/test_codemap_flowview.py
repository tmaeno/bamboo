"""The 8.3 views and 11.3's must_pass / cannot_pass (bamboo.codemap.core.flowview; step 9, increment (i))."""

import ast
import textwrap

import pytest

from bamboo.codemap.core.corpus import read_modules, span_of
from bamboo.codemap.core.evaluator import NOT_KNOWN, Env, Known, Shape
from bamboo.codemap.core.flowview import END, ArmsInconsistent, FlowView, ViewError
from bamboo.codemap.core.keys import (
    ArmKey,
    Binding,
    DefKey,
    Module,
    ModuleBody,
    SiteKey,
    Span,
)
from bamboo.codemap.core.reaching import reaching
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")


def _view(source: str) -> tuple[FlowView, str]:
    text = textwrap.dedent(source)
    return FlowView(read_modules([(M, text.encode())])), text


def _at(view: FlowView, line: int) -> Span:
    """The key of the statement starting at *line* (the outermost one there)."""
    for node in ast.walk(view.index.trees[M]):
        if isinstance(node, ast.stmt) and node.lineno == line:
            return Span(M, node.lineno, node.col_offset, node.end_lineno or node.lineno, node.end_col_offset or 0)
    raise AssertionError(f"no statement at {line}")


def _def(qualname: str) -> DefKey:
    return DefKey(M, qualname)


# --- stmts_of, parent ------------------------------------------------------------------------------------------


def test_stmts_of_gives_the_scope_s_own_statements_in_order_a_nested_def_but_not_its_body():
    view, _ = _view(
        """\
        def f(c):
            a = 1
            if c:
                b = 2
            def g():
                inner = 3
            return a
        """
    )
    found = [(one.key.line, one.stmt_type) for one in view.stmts_of(_def("f"))]
    assert found == [(2, "Assign"), (3, "If"), (4, "Assign"), (5, "FunctionDef"), (7, "Return")]


def test_parent_is_the_holding_statement_or_the_scope():
    view, _ = _view(
        """\
        def f(c):
            if c:
                b = 2
            return 1
        """
    )
    assert view.parent(_at(view, 3)) == _at(view, 2)
    assert view.parent(_at(view, 4)) == _def("f")
    assert view.parent(_def("f")) == ModuleBody(M)


# --- arms_of, exits_of, path_conditions ---------------------------------------------------------------------------


def test_arms_of_runs_outer_to_inner_with_kinds_parts_and_test_spans():
    view, _ = _view(
        """\
        def f(xs, c):
            for x in xs:
                try:
                    if c:
                        pass
                    else:
                        y = 1
                except ValueError:
                    z = 2
            with open(c) as fh:
                w = 3
        """
    )
    arms = view.arms_of(_at(view, 7))
    assert [(arm.key.stmt.line, arm.key.part, arm.kind) for arm in arms] == [
        (2, "body", "for-body"),
        (3, "body", "try-body"),
        (4, "orelse", "if-else"),
    ]
    assert arms[2].test is not None and (arms[2].test.line, arms[2].test.col) == (4, 15)
    handler = view.arms_of(_at(view, 9))
    found = [(arm.key.part, arm.key.index, arm.kind) for arm in handler]
    assert found == [("body", 0, "for-body"), ("handler", 0, "except")]
    assert handler[1].test is not None and handler[1].test.line == 8
    assert [arm.kind for arm in view.arms_of(_at(view, 11))] == ["with-body"]


def test_exits_of_lists_returns_and_raises_with_arms_and_a_fall_off_only_where_a_way_runs_off():
    view, _ = _view(
        """\
        def f(c):
            if c:
                return 1
            raise ValueError(c)

        def g(c):
            if c:
                return 1
        """
    )
    exits = view.exits_of(_def("f"))
    assert [(one.exit.kind, one.exit.stmt.line if one.exit.stmt else None) for one in exits] == [
        ("return", 3),
        ("raise", 4),
    ]
    assert [arm.kind for arm in exits[0].arms] == ["if-body"]
    kinds = [one.exit.kind for one in view.exits_of(_def("g"))]
    assert kinds == ["return", "fall_off"]


def test_path_conditions_are_the_arms_of_the_site_s_statement():
    view, text = _view(
        """\
        def f(c):
            if c:
                g(c)
        """
    )
    call = next(node for node in ast.walk(view.index.trees[M]) if isinstance(node, ast.Call))
    site = SiteKey(Span(M, call.lineno, call.col_offset, call.end_lineno, call.end_col_offset), "call")
    assert [arm.kind for arm in view.path_conditions(site)] == ["if-body"]


# --- must_pass / cannot_pass --------------------------------------------------------------------------------------


SOURCE = """\
def f(c, xs):
    log("a")
    if c:
        log("b")
    else:
        log("c")
    x = 1
    for y in xs:
        log("d")
        if y:
            continue
        log("e")
    z = 2
    try:
        g()
        log("f")
    except ValueError:
        pass
    w = 3
"""


def test_must_pass_one_statement_and_one_of_several():
    view, _ = _view(SOURCE)
    assert view.must_pass([_at(view, 2)], _at(view, 7))
    assert not view.must_pass([_at(view, 4)], _at(view, 7))
    assert view.must_pass([_at(view, 4), _at(view, 6)], _at(view, 7))


def test_must_pass_reads_a_loop_that_may_not_run_and_a_try_body_that_may_raise():
    view, _ = _view(SOURCE)
    assert not view.must_pass([_at(view, 9)], _at(view, 13))
    assert not view.must_pass([_at(view, 16)], _at(view, 19))


def test_must_pass_over_one_turn_of_a_loop_region():
    view, _ = _view(SOURCE)
    loop = _at(view, 8)
    assert view.must_pass([_at(view, 9)], _at(view, 12), region=loop)
    assert not view.must_pass([_at(view, 12)], _at(view, 9), region=loop)


def test_to_does_not_count_unless_to_ran():
    view, _ = _view(SOURCE)
    assert not view.must_pass([_at(view, 7)], _at(view, 7))
    assert view.must_pass([_at(view, 7)], _at(view, 7), to_ran=True)


def test_to_ran_counts_a_compound_statement_by_its_header():
    view, _ = _view(
        """\
        def f():
            if lock():
                log("in")
            done = 1
        """
    )
    header = _at(view, 2)
    assert view.must_pass([header], header, to_ran=True)
    assert not view.must_pass([_at(view, 3)], header, to_ran=True)


def test_must_pass_is_false_where_no_way_reaches_to_and_reads_the_end():
    view, _ = _view(
        """\
        def f():
            log("a")
            return 1
            log("never")

        def g():
            log("a")
        """
    )
    assert not view.must_pass([_at(view, 2)], _at(view, 4))
    assert view.must_pass([_at(view, 7)], END, region=_def("g"))


def test_the_ways_along_given_arms():
    view, _ = _view(
        """\
        def f(c, xs):
            if c:
                log("a")
            else:
                log("b")
            for x in xs:
                if x:
                    log("c")
                    continue
                log("d")
            log("e")
            if c > 1:
                return
            log("f")

        def g(c):
            if c:
                if c > 1:
                    log("g")
        """
    )
    first, inner, last = _at(view, 2), _at(view, 7), _at(view, 12)
    body, orelse = ArmKey(first, "body"), ArmKey(first, "orelse")
    assert not view.must_pass([_at(view, 3)], _at(view, 11))
    assert view.must_pass([_at(view, 3)], _at(view, 11), taken=[body])
    assert not view.must_pass([_at(view, 3)], _at(view, 11), taken=[orelse])
    assert not view.cannot_pass([_at(view, 3)], _at(view, 11))
    assert view.cannot_pass([_at(view, 3)], _at(view, 11), taken=[orelse])
    # every turn alike; and a turn along the arm that goes on, from the arm's own statement too
    again = ArmKey(inner, "orelse")
    assert view.cannot_pass([_at(view, 8)], _at(view, 11), taken=[again])
    assert view.must_pass([_at(view, 10)], END, region=_def("f"), start=inner, taken=[again]) is True
    # to the def's end, and the arms no way takes there
    assert view.must_pass([_at(view, 5)], END, region=_def("f"), taken=[orelse, ArmKey(last, "orelse")])
    for arms, to in (([body, orelse], _at(view, 11)), ([orelse], _at(view, 3)),
                     ([body, ArmKey(last, "body")], _at(view, 14))):  # fmt: skip
        with pytest.raises(ArmsInconsistent):
            view.must_pass([_at(view, 11)], to, taken=arms)
        with pytest.raises(ArmsInconsistent):
            view.cannot_pass([_at(view, 11)], to, taken=arms)
    with pytest.raises(ArmsInconsistent, match="to the end"):  # an arm in a branch the others shut
        view.must_pass([_at(view, 19)], END, region=_def("g"),
                       taken=[ArmKey(_at(view, 17), "orelse"), ArmKey(_at(view, 18), "body")])  # fmt: skip


def test_must_pass_counts_a_statement_as_it_is_entered_where_asked():
    """updateTask_JEDI's "updated N rows" below its commit: the one way past the arm without it is its own raise."""
    view, _ = _view(
        """\
        def f(c, xs):
            try:
                work()
                if not commit():
                    raise E
                log("updated")
                return 1
            except Exception:
                undo()
            for x in xs:
                use(x)
            log("end")

        def g(c):
            try:
                if c:
                    first()
                log("one")
            except Exception:
                pass
        """
    )
    commit, log, went = _at(view, 4), _at(view, 6), [ArmKey(_at(view, 4), "orelse")]
    assert view.must_pass([log], _at(view, 7), start=commit, taken=went)
    assert not view.must_pass([log], _at(view, 9), start=commit, taken=went)
    assert view.must_pass([log], _at(view, 9), start=commit, taken=went, entered=True)
    # to the end, and one of two; a way that comes to neither is one still
    assert view.must_pass([log], END, region=_def("f"), start=commit, taken=went, entered=True)
    assert not view.must_pass([log], _at(view, 9), start=commit, entered=True)
    assert view.must_pass([log, _at(view, 5)], _at(view, 9), start=commit, entered=True)
    assert not view.must_pass([log], _at(view, 9), start=_at(view, 3), taken=went, entered=True)  # commit() may raise
    assert not view.must_pass([_at(view, 18)], END, region=_def("g"), entered=True)  # as first() may
    # a loop is entered before its first pass; and what no way reaches is not passed on every way
    loop = _at(view, 10)
    assert view.must_pass([loop], _at(view, 12), start=_at(view, 9), entered=True)
    assert not view.must_pass([loop], _at(view, 12), start=_at(view, 9))
    assert not view.must_pass([log], _at(view, 7), start=_at(view, 9), entered=True)


def test_cannot_pass_reads_ways_through_and_one_turn():
    view, _ = _view(
        """\
        def f(c, xs):
            if c:
                log("a")
                return 1
            x = 1
            for y in xs:
                first = y
                log("end of turn")
        """
    )
    assert view.cannot_pass([_at(view, 3)], _at(view, 5))
    assert not view.cannot_pass([_at(view, 5)], _at(view, 7))
    loop = _at(view, 6)
    assert view.cannot_pass([_at(view, 8)], _at(view, 7), region=loop)
    assert not view.cannot_pass([_at(view, 8)], _at(view, 7))


def test_a_to_outside_the_region_is_refused():
    view, _ = _view(SOURCE)
    with pytest.raises(ViewError):
        view.must_pass([_at(view, 9)], _at(view, 13), region=_at(view, 8))


def test_core_reaching_takes_statements_that_write_nothing_as_killers():
    view, _ = _view(
        """\
        def f(c):
            notify()
            if c:
                log("x")
            done = 1
        """
    )
    func = view.index.trees[M].body[0]
    call, branch, done = func.body
    assert reaching(done, [func.args], [call]) == []
    assert reaching(done, [func.args], [branch.body[0]]) == [func.args]


# --- bindings_of, uses_of -----------------------------------------------------------------------------------------


def test_bindings_of_follows_plain_locals_parameters_handlers_and_loop_targets():
    view, _ = _view(
        """\
        def f(c, xs):
            x = 1
            if c:
                x = 2
            use(x, c)
            for y in xs:
                use(y)
            try:
                risky()
            except ValueError as e:
                use(e)
            squares = [k * k for k in xs]
            def g():
                return x
        """
    )
    found = {
        (one.binding.name, one.binding.stmt.line): sorted(span.line for span in one.reads)
        for one in view.bindings_of(_def("f"))
    }
    assert found[("x", 2)] == [5]
    assert found[("x", 4)] == [5]
    assert found[("c", 1)] == [3, 5]
    assert found[("xs", 1)] == [6, 12]
    assert found[("y", 6)] == [7]
    assert found[("e", 10)] == [11]
    assert found[("g", 13)] == []
    assert ("k", 12) not in found


def test_uses_of_gives_a_binding_s_reads_for_a_parameter_and_a_local():
    view, _ = _view(
        """\
        def f(c):
            x = c
            return x
        """
    )
    assert [span.line for span in view.uses_of(Binding(_at(view, 1), "c"))] == [2]
    assert [span.line for span in view.uses_of(Binding(_at(view, 2), "x"))] == [3]


# --- the panda-side stand-ins (map_design.md 2b) ------------------------------------------------------------------


def test_stand_in_prints_of_gives_each_print_row_s_call_and_write_holders_the_writers():
    from bamboo.codemap.panda.standin import StandIn

    view, _ = _view(
        """\
        def f(c):
            log.debug("a")
            if c:
                x = log.info("b")
            update(c)

        def h():
            pass

        def k():
            pass
        """
    )
    stand_in = StandIn(
        view, prints=[("pkg/m.py", 1, [2, 4])], arm_holders=["pkg/m.py::f"], table_writers=["pkg/m.py::h"]
    )
    sites = stand_in.prints_of(_def("f"))
    assert [(site.span.line, site.span.col, site.kind) for site in sites] == [(2, 4, "call"), (4, 12, "call")]
    assert [view.statement_of(site.span).line for site in sites] == [2, 4]
    assert stand_in.write_holders() == {_def("f"), _def("h")}
    assert stand_in.prints_of(_def("k")) == []


_ARM_HOLDERS_SOURCE = """\
def caller(job):
    write_status(job)

def write_status(job):
    job.cur.execute("UPDATE jobs SET status=:s", {})

def branchy(job):
    if job.ok:
        job.status = 1

def calls_only(job):
    write_status(job)
"""


def _arm_holders_fragment(keys_schema: str):  # type: ignore[no-untyped-def]
    """A fragment of _ARM_HOLDERS_SOURCE: write_status holds an arm (FunctionArms), calls_only only a call into it,
    and branchy only an old junction branch line -- no arm under the home."""
    from bamboo.codemap.core.models import (
        ArmEntry,
        Branch,
        CallEntry,
        FunctionArms,
        JunctionNode,
        MapFragment,
    )

    fragment = MapFragment(map_id="m", derived_from="v", keys_schema=keys_schema)
    fragment.junctions = [
        JunctionNode(name="m:branchy", map_id="m", derived_from="v", subject="Job.status", owner="pkg/m.py::branchy",
                     branches=[Branch(outcome="1", line=9)])  # fmt: skip
    ]
    fragment.function_arms = [
        FunctionArms(owner="pkg/m.py::write_status", arms=[ArmEntry(line=5, keys=["jobs.status"])]),
        FunctionArms(owner="pkg/m.py::calls_only", calls=[CallEntry(line=12, callees=["pkg/m.py::write_status"],
                                                                    keys=["jobs.status"])]),  # fmt: skip
    ]
    return fragment


def test_write_holders_are_the_build_s_arm_holders_not_junction_lines():
    """v0.45.18 (R1297): write_holders reads the build's FunctionArms -- a callee holding only a home arm, no branch
    line, is a holder (caller's callee write_status); a function with only an old branch line (branchy) or only a call
    into an arm (calls_only) is none.  One rule with exitkeeps' callees (R1256 1)."""
    from bamboo.codemap.core import models
    from bamboo.codemap.panda.standin import ARM_HOLDERS_KEYS, StandIn

    view, _ = _view(_ARM_HOLDERS_SOURCE)
    stand_in = StandIn.of_fragment(view, _arm_holders_fragment(models.KEYS_SCHEMA))
    assert stand_in.write_holders() == {_def("write_status")}
    assert models.KEYS_SCHEMA in ARM_HOLDERS_KEYS  # a KEYS move decides whether its dumps carry the arm holders


def test_write_holders_refuse_a_fragment_of_another_keys_schema():
    """An older (or unstamped) dump carries no FunctionArms in v0.45.18's meaning: write_holders raises, never
    answering from junction branch lines or with an empty set (R1297 2); prints_of still answers."""
    from bamboo.codemap.panda.standin import StandIn

    view, _ = _view(_ARM_HOLDERS_SOURCE)
    for keys_schema in ("0.45.15", ""):
        stand_in = StandIn.of_fragment(view, _arm_holders_fragment(keys_schema))
        with pytest.raises(ViewError, match="arm holders are not known"):
            stand_in.write_holders()
        assert stand_in.prints_of(_def("caller")) == []


def test_a_loop_region_s_to_must_be_in_its_body_not_its_else():
    view, _ = _view(
        """\
        def f(xs):
            for x in xs:
                log("turn")
            else:
                log("no break")
        """
    )
    with pytest.raises(ViewError):
        view.must_pass([_at(view, 3)], _at(view, 5), region=_at(view, 2))


def test_stand_in_prints_of_takes_the_expression_call_on_a_shared_line_and_says_so():
    from bamboo.codemap.panda.standin import StandIn

    view, _ = _view(
        """\
        def f(c):
            x = g(); log.info("a")
            if c: log.debug("b")
        """
    )
    stand_in = StandIn(view, prints=[("pkg/m.py", 1, [2, 3])], arm_holders=[], table_writers=[])
    sites = stand_in.prints_of(_def("f"))
    assert [(site.span.line, site.span.col) for site in sites] == [(2, 13), (3, 10)]
    assert [view.statement_of(site.span).col for site in sites] == [13, 10]
    assert stand_in.ambiguous == {("pkg/m.py", 2)}


# --- the dump read (core.view.sites_from_dump) --------------------------------------------------------------------


def test_call_sites_and_defs_read_back_from_a_dump_equal_the_build_s(tmp_path):
    from bamboo.codemap.core import calls as calls_mod
    from bamboo.codemap.core import view
    from bamboo.codemap.core.callsites import (
        Builder,
        def_json,
        defs_in_order,
        site_json,
    )
    from tests.codemap_roots import fixture_roots

    root = tmp_path / "pkg"
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(
        textwrap.dedent(
            """\
            class Base:
                def run(self):
                    self.step()

                def step(self):
                    pass

            class Child(Base):
                def step(self):
                    helper()

            def helper():
                pass

            def start():
                Child().run()
                unknown.step()
            """
        )
    )
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": root}), {}))
    index = calls.index
    built = Builder(calls, index).build()
    rows = [site_json(one) for one in built]
    defs = [def_json(one) for one in defs_in_order(index)]
    read = view.sites_from_dump(rows, defs, index, unheld=None)
    assert read.found == built
    assert [site_json(one) for one in read.found] == rows
    assert [def_json(view.def_record_from_json(one)) for one in defs] == defs
    assert {one.scope for one in read.found} == {one.scope for one in built}


def test_a_dump_made_view_holds_no_build_hand_ins_so_no_list_reads_complete(tmp_path):
    """A build hands its own view stops no call site records (Sites.unnamed: R860's dispatch), relay marks and premise
    status.  A dump holds none of them, so a view made from it would read complete a list the build knew was not.
    sites_from_dump's view stops every list on hand-ins:not-in-dump instead (R1033, design hand-ins d1 step A)."""
    from bamboo.codemap.core import calls as calls_mod
    from bamboo.codemap.core import view
    from bamboo.codemap.core.callsites import (
        Builder,
        def_json,
        defs_in_order,
        site_json,
    )
    from tests.codemap_roots import fixture_roots

    root = tmp_path / "pkg"
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(
        textwrap.dedent(
            """\
            def helper():
                pass

            def caller():
                helper()

            def outer():
                caller()
            """
        )
    )
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": root}), {}))
    index = calls.index
    built = Builder(calls, index).build()
    keys = {key.qualname: key for key in index.records}
    dispatch = "request:dispatched by name at pkg/m.py:1"
    in_build = view.Sites(built, index, unheld={})
    in_build.unnamed = {keys["helper"]: (dispatch,)}
    assert in_build.callers_of(keys["caller"]).complete
    assert in_build.callers_of(keys["helper"]).stops == (dispatch,)
    rows = [site_json(one) for one in built]
    defs = [def_json(one) for one in defs_in_order(index)]
    read = view.sites_from_dump(rows, defs, index, unheld={})
    for name in ("helper", "caller"):
        said = read.callers_of(keys[name])
        assert not said.complete and said.premises == ()
        assert "hand-ins:not-in-dump" in said.stops
    assert dispatch not in read.callers_of(keys["helper"]).stops  # the hand-in the guard stands in for


def test_a_dump_s_hand_ins_read_back_give_the_build_s_callers_of(tmp_path):
    """The dump's hand_ins part (KEYS_SCHEMA 0.45.10, design hand-ins d2): the unnamed stops (a dispatch stop, a by-name
    stop), the relay marks by rule and by site and the premise status, read back by sites_from_dump, give callers_of as
    the build's view does -- calls, complete, stops, premises, relayed -- with no premise held, and no guard; a part
    of another form is refused."""
    import json

    from bamboo.codemap.core import calls as calls_mod
    from bamboo.codemap.core import keys as K
    from bamboo.codemap.core import view
    from bamboo.codemap.core.callsites import (
        Builder,
        def_json,
        defs_in_order,
        site_json,
    )
    from tests.codemap_roots import fixture_roots

    root = tmp_path / "pkg"
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(
        textwrap.dedent(
            """\
            def helper():
                pass

            def caller():
                helper()

            def outer():
                caller()
            """
        )
    )
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": root}), {}))
    index = calls.index
    built = Builder(calls, index).build()
    keys = {key.qualname: key for key in index.records}
    in_build = view.Sites(built, index, unheld={})
    in_build.unnamed = {keys["helper"]: ("request:dispatched by name at pkg/m.py:1",),
                        keys["outer"]: ("implicit:called by name at pkg/m.py:7",)}  # fmt: skip
    into_helper = in_build.callers_of(keys["helper"]).calls[0]
    in_build.relayed_sites = {into_helper.site.site: "relay:by-site"}
    in_build.relays = {"python:some-rule": "relay:by-rule"}  # the fixture's targets carry no rule: read back as is
    hand_ins = json.loads(json.dumps(view.hand_ins_json(in_build, {"some-premise": "not given"})))
    rows = [site_json(one) for one in built]
    defs = [def_json(one) for one in defs_in_order(index)]
    read = view.sites_from_dump(rows, defs, index, unheld={}, hand_ins=hand_ins)
    assert read.hand_ins_missing is None and read.premise_status == {"some-premise": "not given"}
    for key in index.records:
        assert read.callers_of(key) == in_build.callers_of(key)
    assert read.callers_of(keys["helper"]).calls[0].relayed == "relay:by-site"
    held = (in_build.unnamed, in_build.relays, in_build.relayed_sites)
    assert (read.unnamed, read.relays, read.relayed_sites) == held
    for bad in ({**hand_ins, "extra": []}, {**hand_ins, "relays": [{"rule": 1, "mark": "m"}]},
                {**hand_ins, "unnamed": [{"def": {}, "stops": []}]}):  # fmt: skip
        with pytest.raises((ValueError, K.KeyFormError)):
            view.sites_from_dump(rows, defs, index, unheld={}, hand_ins=bad)


def test_a_reader_s_public_path_loads_a_dump_and_gives_the_build_s_callers_of(tmp_path):
    """Spec 0.5's public read path (R1042 5, R1043 1, R1044): a fixture build written as a dump (store.factored_json),
    loaded by core.dump.load_dump, made into views by core.view.sites_of_dump, gives callers_of as the build's view
    does on every definition: the index from read_pin on the loaded fragment's distributions -- DistributionStamp
    models, the form a first reader crashed on, one index with the JSON dicts' --, unheld from the stamp's census, the
    hand-ins read back.  A dump with no hand_ins gets the guard; one with no census stops every list on it; one that
    names no distributions is refused."""
    from pathlib import Path

    from bamboo.codemap.core import calls as calls_mod
    from bamboo.codemap.core import census as C
    from bamboo.codemap.core import dump, store, view
    from bamboo.codemap.core import keys as K
    from bamboo.codemap.core import unheld as U
    from bamboo.codemap.core.callsites import (
        Builder,
        def_json,
        defs_in_order,
        site_json,
    )
    from bamboo.codemap.core.models import DistributionStamp, MapFragment
    from tests.codemap_roots import fixture_roots

    root = tmp_path / "pin"
    package = root / "pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "m.py").write_text(
        textwrap.dedent(
            """\
            def helper():
                pass

            def caller():
                helper()

            def outer():
                caller()
            """
        )
    )
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": package}), {}))
    index = calls.index
    built = Builder(calls, index).build()
    keys = {key.qualname: key for key in index.records}
    unheld = {keys["outer"]: ("store",)}
    in_build = view.Sites(built, index, unheld=unheld)
    in_build.unnamed = {keys["helper"]: ("request:dispatched by name at pkg/m.py:1",)}
    hit = {"module": "pkg/m.py", "line": 7, "form": "store", "def": K.to_json(keys["outer"])}
    census = C.CensusStamp(C.UNHELD_REFERENCES, C.OVER[C.UNHELD_REFERENCES], U.FORMS,
                           C.BOUNDARIES[C.UNHELD_REFERENCES], 1, (hit,))  # fmt: skip

    def written(name: str, **parts) -> Path:  # type: ignore[no-untyped-def]
        fields = {"map_id": "panda", "derived_from": f"source-root:{root}",
                  "distributions": [DistributionStamp(system="test", distribution="fixture", packages=["pkg"])],
                  "call_sites": [site_json(one) for one in built],
                  "defs": [def_json(one) for one in defs_in_order(index)],
                  "censuses": [C.census_json(census)], "hand_ins": view.hand_ins_json(in_build, {})}  # fmt: skip
        path = tmp_path / name
        path.write_text(store.factored_json(MapFragment(**{**fields, **parts})))
        return path

    assert dump.load_dump is store.load_dump
    loaded = dump.load_dump(written("map.json"), root)
    assert isinstance(loaded.distributions[0], DistributionStamp)
    as_json = [one.model_dump() for one in loaded.distributions]
    assert view.read_pin(root, loaded.distributions).records == view.read_pin(root, as_json).records == index.records
    read = view.sites_of_dump(loaded, root)
    for key in index.records:
        assert read.callers_of(key) == in_build.callers_of(key)
    assert "reference:store" in read.callers_of(keys["outer"]).stops
    older = view.sites_of_dump(dump.load_dump(written("older.json", hand_ins=None), root), root)
    no_census = view.sites_of_dump(dump.load_dump(written("no_census.json", censuses=None), root), root)
    for key in index.records:
        assert view.HAND_INS_MISSING in older.callers_of(key).stops and not older.callers_of(key).complete
        assert "reference:no-census" in no_census.callers_of(key).stops
    with pytest.raises(ValueError, match="no distributions"):
        view.sites_of_dump(dump.load_dump(written("bare.json", distributions=None), root), root)


def test_a_dump_s_definition_the_tree_does_not_hold_is_refused():
    from bamboo.codemap.core import view
    from bamboo.codemap.core.callsites import def_json

    view_, _ = _view(
        """\
        def f():
            pass
        """
    )
    record = view_.index.records[_def("f")]
    row = def_json(record)
    row["name"] = "g"
    with pytest.raises(view.SourceMismatch):
        view.sites_from_dump([], [row], view_.index, unheld=None)


def test_the_views_are_published_through_core_view_and_panda_view():
    from bamboo.codemap.core import view
    from bamboo.codemap.panda import view as panda_view
    from bamboo.codemap.panda.standin import StandIn

    assert view.FlowView is FlowView
    assert panda_view.StandIn is StandIn


def test_a_tree_s_definition_the_dump_lacks_is_refused_and_an_index_needs_the_defs():
    from bamboo.codemap.core import view
    from bamboo.codemap.core.callsites import def_json

    view_, _ = _view(
        """\
        def f():
            pass

        def g():
            pass
        """
    )
    only_f = [def_json(view_.index.records[_def("f")])]
    with pytest.raises(view.SourceMismatch):
        view.sites_from_dump([], only_f, view_.index, unheld=None)
    with pytest.raises(ValueError):
        view.sites_from_dump([], None, view_.index, unheld=None)


def test_an_unregistered_closing_rule_names_panda_view():
    from bamboo.codemap.core import view

    row = {
        "site": {"span": {"module": {"corpus": {"system": "test", "distribution": "fixture"}, "path": "pkg/m.py"},
                          "line": 1, "col": 0, "end_line": 1, "end_col": 3}, "kind": "call"},
        "scope": {"module_body": {"corpus": {"system": "test", "distribution": "fixture"}, "path": "pkg/m.py"}},
        "callee": None,
        "outcomes": [{"for_classes": [], "targets": [], "placing": None, "open": None, "raised": None,
                      "closed": {"by": "assumption", "name": "no_such_rule_anywhere", "rule": "x"}}],
    }
    with pytest.raises(LookupError, match="panda.view"):
        view.sites_from_dump([row], unheld=None)


def test_a_dump_read_refuses_a_malformed_close_and_defs_without_an_index():
    """The auditor's Q200 nits: a closed outcome lacking a field is a malformed row, not reported as an unregistered
    rule; a dump's defs without an index to check them against are refused, not silently ignored."""
    from bamboo.codemap.core import view

    row = {
        "site": {"span": {"module": {"corpus": {"system": "test", "distribution": "fixture"}, "path": "pkg/m.py"},
                          "line": 1, "col": 0, "end_line": 1, "end_col": 3}, "kind": "call"},
        "scope": {"module_body": {"corpus": {"system": "test", "distribution": "fixture"}, "path": "pkg/m.py"}},
        "callee": None,
        "outcomes": [{"for_classes": [], "targets": [], "placing": None, "open": None, "raised": None,
                      "closed": {"by": "assumption", "name": "no_such_rule_anywhere"}}],
    }
    with pytest.raises(KeyError, match="rule") as raised:
        view.sites_from_dump([row], unheld=None)
    assert type(raised.value) is KeyError  # not the LookupError naming panda.view
    with pytest.raises(ValueError, match="pass the index"):
        view.sites_from_dump([], [], unheld=None)


# --- increment (ii): params_of, constant_value, value_of, values_along (spec 11.3, v0.20-v0.21) -------------------


def _span_of_expr(view: FlowView, text: str, line: int, source: str) -> Span:
    """The Span of the expression *source* (its unparse) on *line*."""
    for node in ast.walk(view.index.trees[M]):
        if isinstance(node, ast.expr) and node.lineno == line and ast.unparse(node) == source:
            return Span(M, node.lineno, node.col_offset, node.end_lineno or node.lineno, node.end_col_offset or 0)
    raise AssertionError(f"no expression {source!r} at {line}")


def test_params_of_gives_each_parameter_its_kind_and_its_default():
    view, text = _view(
        """\
        def f(a, /, b, c=1, *args, d, e=(2, 3), **kw):
            pass
        """
    )
    found = [(one.name, one.kind, one.default is not None) for one in view.params_of(_def("f"))]
    assert found == [
        ("a", "positional-only", False),
        ("b", "positional", False),
        ("c", "positional", True),
        ("args", "var-positional", False),
        ("d", "keyword-only", False),
        ("e", "keyword-only", True),
        ("kw", "var-keyword", False),
    ]
    (e,) = [one for one in view.params_of(_def("f")) if one.name == "e"]
    assert view.constant_value(e.default) == (2, 3)


def test_constant_value_reads_literals_and_constant_displays_only():
    """Spec v0.20: a literal, a star-less display of constants as its value; no name, no unary minus, no display
    holding a name (its shape is display_shape's, a panda stand-in until Expr)."""
    from bamboo.codemap.core.view import UNSET

    view, text = _view(
        """\
        def f(x):
            g(1, "s", None, [1, 2], (3,), {4}, [x], [*x], -1, x, {"k": 1})
        """
    )
    asked = ("1", "'s'", "None", "[1, 2]", "(3,)", "{4}", "[x]", "[*x]", "-1", "x", "{'k': 1}")
    values = [view.constant_value(_span_of_expr(view, text, 2, one)) for one in asked]
    assert values == [1, "s", None, [1, 2], (3,), {4}, UNSET, UNSET, UNSET, UNSET, UNSET]


def test_value_of_gives_a_plain_binding_s_value_and_names_why_any_other_has_none():
    """Spec v0.21: as Python binds -- ``name = e``, each target of ``a = b = e``, ``name: T = e``, ``name := e``; in
    ``x = (y := e)`` y gives e and x the ``:=`` --; every other binding a named stop (the eleven)."""
    from bamboo.codemap.core.view import ValueStop

    view, text = _view(
        """\
        import os
        from os import path as p
        def f(param):
            plain = 1
            a = b = 2
            noted: int = 3
            bare: int
            x = (y := 4)
            t, u = 5, 6
            for loop in []:
                pass
            with open() as held:
                pass
            plain += 1
            del plain
            try:
                pass
            except E as caught:
                pass
            match plain:
                case [captured]:
                    pass
            def inner():
                pass
            class Inner:
                pass
        """
    )
    by_name: dict[str, list] = {}
    for one in view.bindings_of(_def("f")):
        by_name.setdefault(one.binding.name, []).append(view.value_of(one.binding))
    for module_one in view.bindings_of(ModuleBody(M)):
        by_name.setdefault(module_one.binding.name, []).append(view.value_of(module_one.binding))

    def text_of(answer):
        return ast.unparse(view._expr(answer)) if isinstance(answer, Span) else answer

    # Spec v0.31: the augmented stop carries the operand added.
    assert [text_of(one) if isinstance(one, Span) else (one.kind, text_of(one.value), one.steps)
            for one in by_name["plain"]] == ["1", ("augmented", "1", None), ("deleted", None, None)]  # fmt: skip
    assert [text_of(one) for one in by_name["a"]] == ["2"]
    assert [text_of(one) for one in by_name["b"]] == ["2"]
    assert [text_of(one) for one in by_name["noted"]] == ["3"]
    assert by_name["bare"] == [ValueStop("annotated-only")]
    assert [text_of(one) for one in by_name["x"]] == ["(y := 4)"]
    assert [text_of(one) for one in by_name["y"]] == ["4"]
    # Spec v0.27: the unpacked stop carries the expression unpacked and the target's place in it.
    assert [(one.kind, text_of(one.value), one.steps) for one in by_name["t"]] == [("unpacked", "(5, 6)", (0,))]
    assert [(one.kind, text_of(one.value), one.steps) for one in by_name["u"]] == [("unpacked", "(5, 6)", (1,))]
    assert by_name["param"] == [ValueStop("parameter")]
    # Spec v0.31: the loop-target stop carries the iterable and the target's place (here the bare name's ``()``).
    assert [(one.kind, text_of(one.value), one.steps) for one in by_name["loop"]] == [("loop-target", "[]", ())]
    assert by_name["held"] == [ValueStop("with-target")]
    assert by_name["caught"] == [ValueStop("except-name")]
    assert by_name["captured"] == [ValueStop("match-capture")]
    assert by_name["inner"] == by_name["Inner"] == by_name["f"] == [ValueStop("defined")]
    assert by_name["os"] == by_name["p"] == [ValueStop("imported")]


_BOUND = """\
def get(simTasks=None, is_dry_run=False):
    if simTasks is not None:
        target = simTasks
        is_dry_run = True
    log(is_dry_run)
"""


def test_values_along_takes_the_binding_the_arm_taken_runs():
    """getTasksToBeProcessed_JEDI's ``is_dry_run = True`` under ``if simTasks is not None``: along the body the
    rebinding is all that reaches; along the else, the parameter; along no arm, both, the rebinding needing the body
    (rule 1)."""
    from bamboo.codemap.core.keys import ArmKey

    view, text = _view(_BOUND)
    test, read, rebind = _at(view, 2), _at(view, 5), _at(view, 4)
    body, orelse = ArmKey(test, "body"), ArmKey(test, "orelse")

    def held(arms):
        return [(one.write.stmt, one.stop, one.needs,
                 ast.unparse(view._expr(one.value)) if one.value is not None else None)
                for one in view.values_along(arms, read)["is_dry_run"]]  # fmt: skip

    assert held([body]) == [(rebind, "", (), "True")]
    assert held([orelse]) == [(_at(view, 1), "parameter", (), None)]
    assert held([]) == [(_at(view, 1), "parameter", (), None), (rebind, "", (body,), "True")]
    target = view.values_along([body], read)["target"]
    assert [(one.binding.name, one.binding.stmt) for one in target] == [("simTasks", _at(view, 1))]


def test_values_along_reads_a_chain_key_from_a_display_and_stops_at_a_call_that_may_change_the_root():
    """A dict display's constant key is a chain key its binding writes; a call handing the root (``log(var_map)``)
    may change it (rule 6): the stop ``call-may-change`` until may_change is built."""
    from bamboo.codemap.core.keys import ArmKey

    view, text = _view(
        """\
        def run(task_id, cur):
            var_map = {":id": task_id}
            cur.execute("q", var_map)
            log(var_map)
            cur.execute("r", var_map)
        """
    )
    root = Binding(_at(view, 2), "var_map")
    first = view.values_along([], _at(view, 3))[(root, (":id",))]
    assert [(one.binding, one.stop) for one in first] == [(Binding(_at(view, 1), "task_id"), "")]
    second = view.values_along([], _at(view, 5))[(root, (":id",))]
    assert [one.stop for one in second] == ["", "call-may-change", "call-may-change"]
    del ArmKey


def test_values_along_gives_a_handler_s_arm_every_write_of_the_try_body():
    """Rule 5: the arm of an ``except`` does not say which statement raised, so every write of the body that a raise
    can follow reaches it (core.reaching reads where a raise can be: a call may raise, a constant's binding not); the
    else arm takes the body's end."""
    from bamboo.codemap.core.keys import ArmKey

    view, text = _view(
        """\
        def f():
            state = "start"
            try:
                state = one()
                state = two()
                done()
            except E:
                use(state)
            else:
                use(state)
        """
    )
    holder = _at(view, 3)
    in_handler = view.values_along([ArmKey(holder, "handler", 0)], _at(view, 8))["state"]
    in_else = view.values_along([ArmKey(holder, "orelse")], _at(view, 10))["state"]
    assert sorted(ast.unparse(view._expr(one.value)) for one in in_handler) == ["'start'", "one()", "two()"]
    assert [ast.unparse(view._expr(one.value)) for one in in_else] == ["two()"]


def test_values_along_takes_a_loop_s_body_as_run_at_least_once():
    """A loop's body arm: the run went round at least once, so the value before the loop does not reach past it."""
    from bamboo.codemap.core.keys import ArmKey

    view, text = _view(
        """\
        def f(items):
            last = None
            for one in items:
                last = one
            use(last)
        """
    )
    loop = _at(view, 3)
    ran = view.values_along([ArmKey(loop, "body")], _at(view, 5))["last"]
    either = view.values_along([], _at(view, 5))["last"]
    assert [one.write.stmt for one in ran] == [_at(view, 4)]
    assert sorted(one.write.stmt.line for one in either) == [2, 4]


def test_arguments_at_binds_as_python_does_by_via_and_the_def_s_kind():
    """Spec v0.22's table: instance + plain method binds self; class + plain method binds nothing implicitly;
    classmethod binds cls either way; staticmethod binds nothing.  A default left, a spread nothing spells, the
    keywords a ``**kwargs`` parameter is left."""
    from bamboo.codemap.core.keys import SiteKey

    view, text = _view(
        """\
        class Base:
            def m(self, a, b=2):
                pass
            @classmethod
            def c(cls, a):
                pass
            @staticmethod
            def s(a):
                pass
        class Sub(Base):
            def go(self, x, rest):
                self.m(x)
                Base.m(self, x, 3)
                Base.c(x)
                self.c(x)
                Base.s(x)
                self.m(*rest)
        def f(a, **kw):
            pass
        f(1, z=2)
        """
    )

    def bound(line: int, call: str, def_: str, via: str = "instance") -> dict:
        span = _span_of_expr(view, text, line, call)
        answer = view.arguments_at(SiteKey(span, "call"), _def(def_), via)
        return {name: (arg.how, ast.unparse(view._expr(arg.expr)) if arg.expr is not None else None)
                for name, arg in answer.items()}  # fmt: skip

    assert bound(12, "self.m(x)", "Base.m") == {"a": ("filled", "x"), "b": ("default", "2")}
    assert bound(13, "Base.m(self, x, 3)", "Base.m", "class") == {
        "self": ("filled", "self"), "a": ("filled", "x"), "b": ("filled", "3")
    }
    assert bound(14, "Base.c(x)", "Base.c", "class") == {"a": ("filled", "x")}
    assert bound(15, "self.c(x)", "Base.c") == {"a": ("filled", "x")}
    assert bound(16, "Base.s(x)", "Base.s", "class") == {"a": ("filled", "x")}
    assert bound(17, "self.m(*rest)", "Base.m") == {"a": ("spread", None), "b": ("spread", None)}
    assert bound(20, "f(1, z=2)", "f") == {"a": ("filled", "1"), "kw": ("keywords-left", None)}


class _ByName(Env):
    """Constants read by name: every binding of a name holds the constant given for that name."""

    def __init__(self, constants: dict) -> None:
        self.constants = constants

    def value(self, key: Binding) -> object:
        return Known(self.constants[key.name]) if key.name in self.constants else NOT_KNOWN


def test_point_stand_ins_decide_the_increment_ii_fixture_and_route_hops_stays():
    """Increment (ii)'s stand-in fixture (spec v0.20), read by core's PointStandIns since the value stand-ins went
    (7.6a2's commit 5; the auditor's R220): arms_taken and ruled_out under constants read by name, a list handed as
    its Shape (commit 3); params_tested; display_shape as a Shape; expr_facts' text, kind and name.  route_hops, the
    tuning constant kept to match Waker.routes, stays in panda.view."""
    from bamboo.codemap.core.decisions import PointStandIns
    from bamboo.codemap.core.keys import ArmKey
    from bamboo.codemap.panda.view import route_hops

    view, text = _view(
        """\
        def get(simTasks=None, is_dry_run=False):
            if simTasks is not None:
                target = simTasks
                is_dry_run = True
            if is_dry_run:
                log([target, 1])
        """
    )
    stand = PointStandIns(view)
    test, read = _at(view, 2), _at(view, 6)

    assert stand.arms_taken(_def("get"), read, _ByName({"simTasks": Shape("list", 1)})) == [ArmKey(test, "body")]
    assert stand.arms_taken(_def("get"), read, _ByName({"simTasks": None})) == [ArmKey(test, "orelse")]
    assert stand.ruled_out(read, _def("get"), _ByName({"is_dry_run": False})) is True
    assert stand.ruled_out(read, _def("get"), _ByName({"is_dry_run": True})) is False
    assert stand.params_tested(read, _def("get")) == ["is_dry_run"]
    assert stand.display_shape(_span_of_expr(view, text, 6, "[target, 1]")) == Shape("list", 2)
    assert stand.display_shape(_span_of_expr(view, text, 6, "target")) is None
    facts = [stand.expr_facts(_span_of_expr(view, text, 6, one)) for one in ("[target, 1]", "target", "1")]
    assert [(one.text, one.kind, one.name) for one in facts] == [
        ("[target, 1]", "display", None), ("target", "name", "target"), ("1", "constant", None)
    ]
    assert route_hops() == 4
    assert not stand.raised


def test_values_along_raises_arms_inconsistent_where_no_way_takes_the_arms():
    """Rule 4: an arm set no way takes is the stop ``arms-inconsistent`` (the querier's ``(PATH,
    arms-inconsistent)``), raised, never an empty answer a reader could take for "nothing holds a value": an if's body
    and its else; an inner arm under the outer if's body with the outer else; the statement asked about inside an arm
    the others rule out.  One arm alone, or arms one way takes, answers as before."""
    from bamboo.codemap.core.keys import ArmKey
    from bamboo.codemap.core.view import ArmsInconsistent

    view, text = _view(
        """\
        def f(a, b):
            x = 0
            if a:
                if b:
                    x = 1
            else:
                x = 2
            use(x)
        """
    )
    outer, inner, read, under = _at(view, 3), _at(view, 4), _at(view, 8), _at(view, 5)
    for arms, at in (
        ([ArmKey(outer, "body"), ArmKey(outer, "orelse")], read),
        ([ArmKey(outer, "orelse"), ArmKey(inner, "body")], read),
        ([ArmKey(outer, "orelse")], under),
    ):
        with pytest.raises(ArmsInconsistent) as raised:
            view.values_along(arms, at)
        assert raised.value.stop == "arms-inconsistent"
    taken = view.values_along([ArmKey(outer, "body"), ArmKey(inner, "body")], read)
    assert [one.write.stmt for one in taken["x"]] == [_at(view, 5)]


def test_point_stand_ins_take_a_binding_s_key_a_walrus_or_a_handler_too():
    """The querier's P-W: a Binding's ``stmt`` may be a ``:=`` or an ``except ... as`` handler; ruled_out and
    params_tested read it as value_of does (PointStandIns since 7.6a2's commit 5, the value stand-ins' test kept)."""
    from bamboo.codemap.core.decisions import PointStandIns

    view, text = _view(
        """\
        def f(flag=False, sim=None):
            if sim is not None:
                held = (flag := True)
            try:
                go()
            except E as flag:
                pass
        """
    )
    stand = PointStandIns(view)
    bindings = [one.binding for one in view.bindings_of(_def("f")) if one.binding.name == "flag"]
    walrus = next(one for one in bindings if one.stmt.line == 3)
    handler = next(one for one in bindings if one.stmt.line == 6)
    assert stand.params_tested(walrus.stmt, _def("f")) == ["sim"]
    assert stand.ruled_out(walrus.stmt, _def("f"), _ByName({"sim": None})) is True
    assert stand.params_tested(handler.stmt, _def("f")) == []
    assert stand.ruled_out(handler.stmt, _def("f"), _ByName({"sim": None})) is False
    assert not stand.raised


_LAUNCHES = """\
import multiprocessing
import threading
from concurrent.futures import ThreadPoolExecutor

def work(a, b=1):
    pass

class K:
    def launcher(self, module):
        pass

    def start(self):
        multiprocessing.Process(target=self.launcher, args=("mod",))

def go(argv, opts):
    multiprocessing.Process(target=work, args=(1, "x"))
    multiprocessing.Process(target=work, args=argv)
    threading.Thread(target=work, kwargs={"a": 2})
    threading.Thread(target=work, kwargs=opts)
    threading.Timer(5, work, args=(5,))
    ThreadPoolExecutor().submit(work, 6)
    multiprocessing.Process(None, target=work)
"""


def test_arguments_at_a_launch_binds_as_if_the_target_were_called_at_the_construction():
    """Spec v0.23, 11.3 "arguments_at at a launch" (tmaeno 2026-12-09, the launch's (A)): at a handed site whose
    target's rule is python:launched, ``target(*args, **kwargs)`` as Process.run calls it -- args= a display by
    position, any other value a ``*`` spread; kwargs= a string-key display by name, any other value a ``**`` spread;
    the handed target's via (``self.launcher``: self bound).  At a handed site of another shape there is no call."""
    view, text = _view(_LAUNCHES)

    def bound(line: int, value: str, def_: str) -> dict:
        span = _span_of_expr(view, text, line, value)
        answer = view.arguments_at(SiteKey(span, "handed"), _def(def_), "instance", launched=True)
        return {name: (arg.how, ast.unparse(view._expr(arg.expr)) if arg.expr is not None else None)
                for name, arg in answer.items()}  # fmt: skip

    assert bound(13, "self.launcher", "K.launcher") == {"module": ("filled", "'mod'")}
    assert bound(16, "work", "work") == {"a": ("filled", "1"), "b": ("filled", "'x'")}
    assert bound(17, "work", "work") == {"a": ("spread", None), "b": ("spread", None)}
    assert bound(18, "work", "work") == {"a": ("filled", "2"), "b": ("default", "1")}
    assert bound(19, "work", "work") == {"a": ("spread", None), "b": ("spread", None)}
    # Timer's positional, an executor's submit, a construction with a positional argument (no launch by the rule, even
    # said launched): no call at the site
    for line in (20, 21, 22):
        with pytest.raises(ViewError, match="no call at"):
            bound(line, "work", "work")
    with pytest.raises(ViewError, match="no call at"):  # not said to be a launch: as before v0.23
        view.arguments_at(SiteKey(_span_of_expr(view, text, 16, "work"), "handed"), _def("work"))


def test_values_along_takes_a_computed_key_store_as_a_selection_of_the_constant_keys():
    """11.3 rule 2: a computed key is a selection (``selected_by``), not a stop and never dropped -- ``d[k] = 2`` may
    write ``(d, [':a'])``, so it reaches beside the key's own writes, killing none of them, carrying the key's Span; a
    later write of the key itself kills it; a computed store on another root does nothing (the auditor's Q275)."""
    view, text = _view(
        """\
        def f(k, other, items):
            d = {}
            d[':a'] = 1
            d[k] = 2
            use(d)
            e = {}
            e[k] = 3
            e[':a'] = 4
            use(e)
            g = {}
            g[':a'] = 5
            for one in items:
                g[one] = 6
            use(g)
            h = {}
            h[':a'] = 7
            other[k] = 8
            use(h)
        """
    )

    def held(line: int, root: str) -> list[tuple[int, object]]:
        answer = view.values_along([], _at(view, line))
        (found,) = [writes for key, writes in answer.items() if isinstance(key, tuple) and key[0].name == root]
        return sorted(
            (one.write.line, ast.unparse(view._expr(one.selected_by)) if one.selected_by is not None else None)
            for one in found
            if not one.stop
        )

    assert held(5, "d") == [(3, None), (4, "k")]
    assert held(9, "e") == [(8, None)]
    assert held(14, "g") == [(11, None), (13, "one")]
    assert held(18, "h") == [(16, None)]


def test_values_along_reads_a_store_above_a_chain_key_as_alias_unread():
    """11.3 rule 2 (the auditor's Q276): a write of a proper prefix of a chain key replaced the container the key is
    read through -- a constant one kills the key's earlier writes and reaches with no value, stop alias-unread (a
    ``del`` of it: deleted); a computed one shorter than the key kills none and reaches the same way, with
    selected_by; a prefix store before the key's own write is killed by it."""
    view, text = _view(
        """\
        def f(k, make):
            d = {}
            d[':a'] = {}
            d[':a'][':x'] = 1
            d[':a'] = {}
            use(d[':a'][':x'])
            o = make()
            o.cfg = {}
            o.cfg[':x'] = 2
            o.cfg = {}
            use(o.cfg[':x'])
            e = {}
            e[':a'] = {}
            e[':a'][':x'] = 3
            e[k] = {}
            use(e[':a'][':x'])
            g = {}
            g[':a'] = {}
            g[':a'][':x'] = 4
            del g[':a']
            use(g)
            h = {}
            h[':a'] = {}
            h[':a'][':x'] = 5
            use(h[':a'][':x'])
        """
    )

    def held(line: int, root: str, depth: int) -> list[tuple[int, str, object, object]]:
        answer = view.values_along([], _at(view, line))
        (found,) = [
            writes
            for key, writes in answer.items()
            if isinstance(key, tuple) and key[0].name == root and len(key[1]) == depth
        ]
        return sorted(
            (
                one.write.line,
                one.stop,
                ast.unparse(view._expr(one.value)) if one.value is not None else None,
                ast.unparse(view._expr(one.selected_by)) if one.selected_by is not None else None,
            )
            for one in found
            if one.stop != "call-may-change"
        )

    assert held(6, "d", 2) == [(5, "alias-unread", None, None)]
    assert held(11, "o", 2) == [(10, "alias-unread", None, None)]
    assert held(16, "e", 2) == [(14, "", "3", None), (15, "alias-unread", None, "k")]
    assert held(21, "g", 2) == [(20, "deleted", None, None)]
    assert held(25, "h", 2) == [(24, "", "5", None)]


# --- 11.3 returns_of; the display_shape stand-in's display_element (the 7.5 increment) --------------------------


def test_returns_of_gives_each_return_of_the_def_s_own_body_with_what_it_returns():
    """A bare ``return`` hands back None (value ``None``, as calls.returns reads it); a nested def's and a lambda's
    returns are their own; a fall-off is no return statement (exits_of has it)."""
    from bamboo.codemap.core.flowview import Returned

    view, text = _view(
        """\
        def f(c):
            if c:
                return (0, "done")
            def inner():
                return 1
            if c is None:
                return
            key = lambda x: x
            return status
        """
    )
    assert view.returns_of(_def("f")) == [
        Returned(_at(view, 3), _span_of_expr(view, text, 3, "(0, 'done')")),
        Returned(_at(view, 7), None),
        Returned(_at(view, 9), _span_of_expr(view, text, 9, "status")),
    ]
    assert view.returns_of(_def("f.<locals>.inner")) == [Returned(_at(view, 5), _span_of_expr(view, text, 5, "1"))]
    assert view.returns_of(_def("f.<locals>.<lambda>")) == []


def test_display_element_takes_an_element_of_a_display_by_its_steps():
    """Core's display element (PointStandIns over Expr's Container, spec v0.20; the auditor's Q295 7; 7.6a2's commit 2):
    an index of a list or tuple display with no starred item up to it, a key of a dict display whose keys are all
    constants."""
    from bamboo.codemap.core.decisions import PointStandIns

    view, text = _view(
        """\
        def f(a, b, rest, more, k):
            x = (0, (a, "done"))
            y = {":status": a, ":id": b}
            z = (*rest, a)
            w = {**more, ":status": b}
            v = {":status": a, k: b}
        """
    )
    stand = PointStandIns(view)
    pair = _span_of_expr(view, text, 2, "(0, (a, 'done'))")
    assert stand.display_element(pair, (0,)) == _span_of_expr(view, text, 2, "0")
    assert stand.display_element(pair, (1, 1)) == _span_of_expr(view, text, 2, "'done'")
    assert stand.display_element(pair, (2,)) is None
    assert stand.display_element(pair, (0, 0)) is None
    mapping = _span_of_expr(view, text, 3, "{':status': a, ':id': b}")
    assert stand.display_element(mapping, (":id",)) == _span_of_expr(view, text, 3, "b")
    assert stand.display_element(mapping, (":other",)) is None
    assert stand.display_element(_span_of_expr(view, text, 4, "(*rest, a)"), (1,)) is None
    assert stand.display_element(_span_of_expr(view, text, 5, "{**more, ':status': b}"), (":status",)) is None
    # A computed key may be the one asked for at run time, and the later one wins (the auditor's Q312 4).
    assert stand.display_element(_span_of_expr(view, text, 6, "{':status': a, k: b}"), (":status",)) is None


# --- values_along rule 6 and spec v0.28: d.update(x) whose keys are known (may_change's update slice) ----------


def _chain_at(view: FlowView, text: str, run_line: int, name: str, key: str):
    """What the chain key (*name*, *key*) holds at the statement on *run_line*, along no arm forced."""
    held = view.values_along([], _at(view, run_line))
    found = [ones for chain, ones in held.items() if not isinstance(chain, str) and chain[0].name == name
             and chain[1] == (key,)]  # fmt: skip
    assert len(found) == 1, found
    return found[0]


_UPDATES = """\
def f(a, b, extra, names_map):
    var_map = {":status": a}
    var_map.update({":other": b})
    point = 1
    var_map.update({":status": "done"})
    point = 2
    var_map.update(extra)
    point = 3
"""


def test_an_update_by_a_display_without_the_key_passes_it():
    view, text = _view(_UPDATES)
    (reached,) = _chain_at(view, text, 4, "var_map", ":status")
    assert reached.stop == "" and reached.value == _span_of_expr(view, text, 2, "a")


def test_an_update_by_a_display_holding_the_key_writes_its_value():
    view, text = _view(_UPDATES)
    (reached,) = _chain_at(view, text, 6, "var_map", ":status")
    assert reached.stop == "" and reached.value == _span_of_expr(view, text, 5, "'done'")


def test_an_update_writes_a_key_no_store_wrote_before_it():
    """Spec v0.28: a key an update with known keys writes is a chain key where no store or display wrote it --
    ``var_map.update(status_var_map)`` alone fills ``:status__in``, and its line is the write today's seed names."""
    view, text = _view(_UPDATES)
    (reached,) = _chain_at(view, text, 4, "var_map", ":other")
    assert reached.stop == "" and reached.value == _span_of_expr(view, text, 3, "b")


def test_an_update_by_the_helpers_map_writes_the_placeholder_it_holds():
    text = textwrap.dedent(_HELPER)
    index = read_modules([(M, text.encode())])

    def keys(statement: Span, mapping: Span):
        return {":stat__in": None} if statement.line == 4 else None

    view = FlowView(index, mapping_keys=keys)
    (reached,) = _chain_at(view, text, 5, "var_map", ":stat__in")
    assert (reached.stop, reached.value, reached.write.line) == ("source-unread", None, 4)


def test_an_update_by_an_unknown_mapping_keeps_rule_6s_stop():
    """Rule 6: the update may change the key, so it reaches as a stop beside the write it does not kill."""
    view, text = _view(_UPDATES)
    found = _chain_at(view, text, 8, "var_map", ":status")
    assert sorted(one.stop for one in found) == ["", "call-may-change"]


_HELPER = """\
def f(a, statuses):
    var_map = {":status": a}
    names, names_map = get_sql_IN_bind_variables(statuses, prefix=":stat")
    var_map.update(names_map)
    point = 1
"""


def test_an_update_by_the_helpers_map_passes_the_keys_the_hand_in_says_it_lacks():
    """The reader's hand-in (panda's in-list placeholders) says which keys the helper's map holds."""
    text = textwrap.dedent(_HELPER)
    index = read_modules([(M, text.encode())])

    def keys(statement: Span, mapping: Span):
        return {":stat__in": None} if statement.line == 4 else None

    view = FlowView(index, mapping_keys=keys)
    (reached,) = _chain_at(view, text, 5, "var_map", ":status")
    assert reached.stop == "" and reached.value == _span_of_expr(view, text, 2, "a")
    # Without the hand-in the same update may change any key.
    plain, _ = _view(_HELPER)
    assert sorted(one.stop for one in _chain_at(plain, text, 5, "var_map", ":status")) == ["", "call-may-change"]


def test_an_unpacked_binding_says_what_it_unpacks_and_where_it_sits():
    """Spec v0.27 (tmaeno 2026-12-09): the unpacked stop's value and steps, nested; None where a starred item sits at
    or before the target's place, so no index names it."""
    view, text = _view(
        """\
        def f(pair, items):
            a, (x, y) = pair()
            first, *rest = items
            p, *q, r = items
            [m, n] = pair()
        """
    )
    stops = {one.binding.name: view.value_of(one.binding) for one in view.bindings_of(_def("f"))
             if one.binding.name not in ("pair", "items")}  # fmt: skip
    placed = {name: (ast.unparse(view._expr(stop.value)), stop.steps) for name, stop in stops.items()}
    assert placed == {
        "a": ("pair()", (0,)),
        "x": ("pair()", (1, 0)),
        "y": ("pair()", (1, 1)),
        "first": ("items", (0,)),
        "rest": ("items", None),
        "p": ("items", (0,)),
        "q": ("items", None),
        "r": ("items", None),
        "m": ("pair()", (0,)),
        "n": ("pair()", (1,)),
    }
    assert all(stop.kind == "unpacked" for stop in stops.values())


def test_a_loop_target_says_what_it_iterates_and_where_it_sits_in_an_element():
    """Spec v0.31 (tmaeno 2026-12-10): the loop-target stop carries the iterable and the target's place in
    one of its elements, as v0.27's unpacked -- ``()`` for a bare name, None where a starred item sits at or before
    it; ``async for`` alike; a call as the iterable (``d.items()``); a target that is no name binds none."""
    view, text = _view(
        """\
        async def f(xs, d, arg_list, ys):
            for one in xs:
                pass
            for a, b in xs:
                pass
            for g, (h, c) in xs:
                pass
            for first, *rest in xs:
                pass
            for k, v in d.items():
                pass
            for args, kwargs, extra_params in arg_list:
                pass
            async for z in ys:
                pass
            for self.x in xs:
                pass
        """
    )
    stops = {one.binding.name: view.value_of(one.binding) for one in view.bindings_of(_def("f"))
             if one.binding.name not in ("xs", "d", "arg_list", "ys")}  # fmt: skip
    placed = {name: (ast.unparse(view._expr(stop.value)), stop.steps) for name, stop in stops.items()}
    assert placed == {
        "one": ("xs", ()),
        "a": ("xs", (0,)),
        "b": ("xs", (1,)),
        "g": ("xs", (0,)),
        "h": ("xs", (1, 0)),
        "c": ("xs", (1, 1)),
        "first": ("xs", (0,)),
        "rest": ("xs", None),
        "k": ("d.items()", (0,)),
        "v": ("d.items()", (1,)),
        "args": ("arg_list", (0,)),
        "kwargs": ("arg_list", (1,)),
        "extra_params": ("arg_list", (2,)),
        "z": ("ys", ()),
    }
    assert all(stop.kind == "loop-target" for stop in stops.values())


def test_a_walrus_is_read_later_in_its_own_statement():
    """8.3: a read later in a ``:=``'s own statement, in evaluation order, reads the walrus -- after it in an ``and``
    or ``or`` (pin s: ``(rule_expiration_time := ...) and (rule_expiration_time - now) < ...``), in an IfExp's branch
    when it is in the test --; no earlier binding reaches such a read where the walrus certainly runs before it, and
    one still does where the walrus may not run (an ``or``'s later operand, a comprehension).  A walrus that is the
    whole test has no read in its test; values_along at the statement holds none of them (it answers the statement's
    start)."""
    view, text = _view(
        """\
        def f(g, h):
            n = 0
            if (n := g()) and n > 1:
                pass
            m = 0
            if (h or (m := g())) and m:
                pass
            k = 0
            v = k if (k := g()) else 0
            if t := g():
                use(t)
            w = 0
            if [(w := x) for x in g] and w:
                pass
        """
    )
    reads = {(one.binding.name, one.binding.stmt.line): sorted((span.line, span.col) for span in one.reads)
             for one in view.bindings_of(_def("f"))}  # fmt: skip
    assert reads[("n", 3)] == [(3, 22)]
    assert reads[("n", 2)] == []
    assert reads[("m", 6)] == [(6, 29)]
    assert reads[("m", 5)] == [(6, 29)]
    assert reads[("k", 9)] == [(9, 8)]
    assert reads[("k", 8)] == []
    assert reads[("t", 10)] == [(11, 12)]
    # A walrus in a comprehension binds in the enclosing scope but may run no time: not certain, so ``w = 0`` reaches.
    assert reads[("w", 13)] == [(13, 33)]
    assert reads[("w", 12)] == [(13, 33)]
    assert [one.write.stmt.line for one in view.values_along([], _at(view, 3))["n"]] == [2]


def test_an_assignment_runs_its_value_before_its_targets():
    """An ``Assign`` evaluates its value before its targets' subscripts, so ``a[n] = (n := g())`` reads the walrus at
    the target's ``n`` and the earlier ``n = 0`` does not reach it; an ``AugAssign`` loads its target first, so in
    ``a[j] += (j := g())`` the target's ``j`` is the earlier ``j = 0``'s read, not the walrus's."""
    view, text = _view(
        """\
        def f(a, g):
            n = 0
            a[n] = (n := g())
            j = 0
            a[j] += (j := g())
        """
    )
    reads = {(one.binding.name, one.binding.stmt.line): sorted((span.line, span.col) for span in one.reads)
             for one in view.bindings_of(_def("f"))}  # fmt: skip
    assert reads[("n", 3)] == [(3, 6)]
    assert reads[("n", 2)] == []
    assert reads[("j", 5)] == []
    assert reads[("j", 4)] == [(5, 6)]


def test_a_comprehension_runs_its_generators_before_its_element():
    """In one iteration a comprehension runs its generators before its element (a DictComp's key before its value):
    in ``[q for x in xs if (q := g(x))]`` the element's ``q`` reads the walrus only (the ``if`` passed first); in
    ``[(r := g(x)) for x in xs if r]`` the ``if``'s ``r`` reads ``r = 0`` on the first iteration and the walrus on the
    next ones, so both reach it (the querier's probe on 1ba38ff3; 0 such statements on pins s, d and j)."""
    view, text = _view(
        """\
        def f(g, xs):
            q = 0
            ys = [q for x in xs if (q := g(x))]
            r = 0
            zs = [(r := g(x)) for x in xs if r]
            k = 0
            d = {k: v for v in xs if (k := g(v))}
        """
    )
    reads = {(one.binding.name, one.binding.stmt.line): sorted((span.line, span.col) for span in one.reads)
             for one in view.bindings_of(_def("f"))}  # fmt: skip
    assert reads[("q", 3)] == [(3, 10)]
    assert reads[("q", 2)] == []
    assert reads[("r", 5)] == [(5, 37)]
    assert reads[("r", 4)] == [(5, 37)]
    assert reads[("k", 7)] == [(7, 9)]
    assert reads[("k", 6)] == []


def test_an_augmented_binding_carries_the_operand_it_adds():
    """Spec v0.31 (tmaeno 2026-12-10): the augmented stop carries the operand added -- ``x`` for ``n += x``, ``[y]``
    for ``acc += [y]`` --, steps None.  Whether a grown container is E1 is the reader's, from the binding statement
    and the value's kind, not the view's."""
    view, text = _view(
        """\
        def f(x, y):
            n = 0
            n += x
            acc = []
            acc += [y]
        """
    )
    stops = [view.value_of(one.binding) for one in view.bindings_of(_def("f"))
             if one.binding.name in ("n", "acc") and one.binding.stmt.line in (3, 5)]  # fmt: skip
    assert [(stop.kind, ast.unparse(view._expr(stop.value)), stop.steps) for stop in stops] == [
        ("augmented", "x", None),
        ("augmented", "[y]", None),
    ]


_HANDED_ROOT = """\
def f(cur, log):
    var_map = {":status": "running", ":newID": 0}
    log.debug("run " + str(var_map))
    cur.execute("INSERT INTO t (id, status) VALUES (1, :status) RETURNING id INTO :newID", var_map)
    point = 1
    fill(var_map)
    point = 2
"""


def test_a_root_handed_to_a_call_changes_only_the_keys_the_hand_in_says():
    """Spec v0.29, under rule 6: a root handed to a call keeps every key the reader's hand-in says the call does not
    change -- dict's ``str()`` none, a runner the binds its ``RETURNING ... INTO`` writes (the auditor's Q324) --;
    those keys, and every key handed to any other call, stay the stop."""
    text = textwrap.dedent(_HANDED_ROOT)
    index = read_modules([(M, text.encode())])

    def changed(call: Span):
        node = view._expr(call)
        assert isinstance(node, ast.Call)
        if isinstance(node.func, ast.Name) and node.func.id == "str":
            return frozenset()
        if isinstance(node.func, ast.Attribute) and node.func.attr == "execute":
            return frozenset({":newID"})
        return None

    view = FlowView(index, keys_changed=changed)
    (reached,) = _chain_at(view, text, 5, "var_map", ":status")
    assert reached.stop == "" and reached.value == _span_of_expr(view, text, 2, "'running'")
    assert sorted(one.stop for one in _chain_at(view, text, 5, "var_map", ":newID")) == ["", "call-may-change"]
    assert sorted(one.stop for one in _chain_at(view, text, 7, "var_map", ":status")) == ["", "call-may-change"]
    # Without the hand-in each call it is handed to may change it.
    plain, _ = _view(_HANDED_ROOT)
    assert sorted(one.stop for one in _chain_at(plain, text, 5, "var_map", ":status")) == [
        "",
        "call-may-change",
        "call-may-change",
    ]


_SHAPED = """\
def f(a, b, flows, other):
    var_map = {":status": a, ":w_x": b}
    for flow in flows:
        tmp_key = f":w_{flow}"
        var_map[tmp_key] = flow
    point = 1
    either = ":status" if other else ":x"
    var_map[either] = 2
    point = 2
    exact = ":w_x"
    var_map[exact] = 3
    point = 3
"""


def test_a_computed_key_bound_to_an_f_string_cannot_select_a_key_outside_its_prefix():
    """Rule 2's precision (the auditor's Q326 2): ``tmp_key = f":w_{flow}"`` selects only keys starting ``:w_`` --
    ``:status`` keeps its one write, ``:w_x`` meets the selection."""
    view, text = _view(_SHAPED)
    (status,) = _chain_at(view, text, 6, "var_map", ":status")
    assert status.stop == "" and status.selected_by is None
    assert sorted(one.selected_by is not None for one in _chain_at(view, text, 6, "var_map", ":w_x")) == [False, True]


def test_a_computed_key_bound_to_a_conditional_value_may_select_any_key():
    """``either = ":status" if other else ":x"``: one binding whose value is no constant and no f-string."""
    view, text = _view(_SHAPED)
    assert sum(one.selected_by is not None for one in _chain_at(view, text, 9, "var_map", ":status")) == 1


_SHAPED_MORE = """\
def f(a, b, c, d, e, g, x, flows):
    var_map = {":status": a, ":w_a": b, ":neg_a": c, ":a_b": d, ":a__b": e}
    k = ":w_a"
    if g:
        k = f":w_{x}"
    var_map[k] = 1
    point = 1
    for flow in flows:
        var_map[f":neg_{flow}"] = 2
    point = 2
    for flow in flows:
        var_map[f":a_{flow}_b"] = 3
    point = 3
"""


def _selected_lines(view, text, line, key):
    return sorted(one.write.line for one in _chain_at(view, text, line, "var_map", key) if one.selected_by)


def test_a_computed_key_two_writes_reach_may_select_any_key():
    """``k`` is reached by two writes (a constant and an f-string): any key, ``:status`` among them."""
    view, text = _view(_SHAPED_MORE)
    assert _selected_lines(view, text, 7, ":status") == [6]
    assert _selected_lines(view, text, 7, ":w_a") == [6]


def test_an_f_string_written_in_the_store_selects_only_its_prefix():
    view, text = _view(_SHAPED_MORE)
    assert 9 not in _selected_lines(view, text, 10, ":status")
    assert 9 in _selected_lines(view, text, 10, ":neg_a")


def test_a_key_shape_needs_room_for_its_prefix_and_suffix():
    """``f":a_{flow}_b"`` starts ``:a_`` and ends ``_b``: ``:a_b`` (4 characters against the shape's 5) is not one of
    its values, ``:a__b`` is."""
    view, text = _view(_SHAPED_MORE)
    assert 12 not in _selected_lines(view, text, 13, ":a_b")
    assert 12 in _selected_lines(view, text, 13, ":a__b")


def test_a_computed_key_bound_to_a_constant_selects_that_key_only():
    """At the end, ``:w_x`` may be written by the constant ``exact`` (11), by ``either`` (8: a conditional value, so
    any key) and by the loop's ``:w_`` keys (5); ``:status`` only by ``either``."""
    view, text = _view(_SHAPED)
    lines = sorted(one.write.line for one in _chain_at(view, text, 12, "var_map", ":w_x") if one.selected_by)
    assert lines == [5, 8, 11]
    assert [one.write.line for one in _chain_at(view, text, 12, "var_map", ":status") if one.selected_by] == [8]


def test_an_update_by_a_mapping_holding_the_key_with_no_value_said_writes_it_unread():
    """The hand-in says the helper's map holds the key read, not what with: the update writes the key -- the earlier
    write is dead -- with no value, stop source-unread (spec 11.3's value stops; the auditor's Q320)."""
    text = textwrap.dedent(_HELPER)
    index = read_modules([(M, text.encode())])

    def keys(statement: Span, mapping: Span):
        return {":status": None} if statement.line == 4 else None

    view = FlowView(index, mapping_keys=keys)
    (reached,) = _chain_at(view, text, 5, "var_map", ":status")
    assert (reached.stop, reached.value, reached.write.line) == ("source-unread", None, 4)


def test_a_name_the_scope_declares_global_or_nonlocal_has_no_binding_here():
    """``global k`` / ``nonlocal n``: the scope's stores of the name write the outer one, so none is a binding of
    this scope and a read here reaches none of them -- the outside value is not this scope's to say (bindings_of's
    own docstring; today's reaching makes the declaration a binder)."""
    view, text = _view(
        """\
        def f(c):
            global k
            if c:
                k = 1
            got = k
            return got


        def outer():
            n = 0

            def inner():
                nonlocal n
                n = 2
                return n

            return inner
        """
    )
    assert "k" not in {one.binding.name for one in view.bindings_of(_def("f"))}
    assert "n" not in {one.binding.name for one in view.bindings_of(_def("outer.<locals>.inner"))}
    assert "k" not in view.values_along([], _at(view, 5))
    # At module scope ``global`` does nothing: the module's store is its binding.
    module, _ = _view(
        """\
        global k
        k = 1
        got = k
        """
    )
    assert [one.write.stmt.line for one in module.values_along([], _at(module, 3))["k"]] == [2]


_DECORATED = """\
@dec(1)
def top():
    @wraps(top)
    def inner():
        pass
    return inner


class C:
    @dec(2)
    def m(self):
        pass
"""


def test_a_decorators_call_is_held_by_the_statement_it_decorates():
    """The auditor's Q385 (spec v0.34): a decorator runs when the statement it decorates runs, so 8.3 statement_of
    gives that def's statement for a call in its decorator list -- at module level (no statement held it before),
    in a def body (the outer def held it) and in a class body (the class held it); the def's own StmtKey still starts
    at its ``def`` line."""
    view, _text = _view(_DECORATED)
    calls = {one.lineno: one for one in ast.walk(view.index.trees[M]) if isinstance(one, ast.Call)}
    defs = {one.name: one for one in ast.walk(view.index.trees[M]) if isinstance(one, ast.FunctionDef)}
    for line, name in ((1, "top"), (3, "inner"), (10, "m")):
        held = view.statement_of(span_of(M, calls[line]))
        assert held == span_of(M, defs[name]) and held.line == defs[name].lineno == line + 1


_ONE_LINE = """\
def run():
    a = f(); b = g()
    return [h(x) for x in (
        a, b)]
"""


def test_each_call_is_held_by_its_own_statement_on_a_shared_line_and_asked_again():
    """The auditor's Q396: statement_of through its per-module index -- two statements on one line (``a = f(); b =
    g()``) each hold their own call, a comprehension spanning lines is held by its return, and asking again gives the
    same statement."""
    view, _text = _view(_ONE_LINE)
    calls = {one.func.id: one for one in ast.walk(view.index.trees[M])
             if isinstance(one, ast.Call) and isinstance(one.func, ast.Name)}  # fmt: skip
    statements = {type(one).__name__ + str(one.col_offset): one for one in ast.walk(view.index.trees[M])
                  if isinstance(one, (ast.Assign, ast.Return))}  # fmt: skip
    assigns = [one for one in statements.values() if isinstance(one, ast.Assign)]
    first, second = sorted(assigns, key=lambda one: one.col_offset)
    assert view.statement_of(span_of(M, calls["f"])) == span_of(M, first)
    assert view.statement_of(span_of(M, calls["g"])) == span_of(M, second)
    (returned,) = [one for one in statements.values() if isinstance(one, ast.Return)]
    assert view.statement_of(span_of(M, calls["h"])) == span_of(M, returned)
    assert view.statement_of(span_of(M, calls["g"])) == span_of(M, second)


# --- the view fix: a dunder run on an operand (R912 / R913 3 / R920 / R921) ---------------------------------------

_DUNDERS = """\
import pickle
from dataclasses import dataclass


class C:
    def __getattribute__(self, name):
        return 1
    def __setattr__(self, name, value):
        pass
    def __iter__(self):
        return iter(())
    def __rdivmod__(self, other):
        return 0
    def __instancecheck__(self, instance):
        return True
    def __str__(self):
        return ""
    def __len__(self):
        return 0
    def __getstate__(self):
        return {}
    def __lt__(self, other):
        return True
    def __gt__(self, other):
        return True


@dataclass
class D:
    a: int = 0
    def __post_init__(self):
        pass


def f(o, n, d, v, xs, a, b, x, s, fh, A, B):
    getattr(o, n, d)
    setattr(o, n, v)
    map(f, xs)
    zip(a, b)
    iter(x, s)
    divmod(a, b)
    print(a, file=fh)
    isinstance(x, (A, B))
    len(x)
    pickle.dumps(x)
    D(1)
    o.a = v
"""


def _dunder_bound(view: FlowView, text: str, call: str, def_: str, kind: str = "call") -> dict:
    """arguments_at at the line spelling *call* (its first), at a site of *kind*."""
    from bamboo.codemap.core.keys import SiteKey

    line = next(n for n, one in enumerate(text.splitlines(), 1) if one.strip() == call or one.strip().endswith(call))
    answer = view.arguments_at(SiteKey(_span_of_expr(view, text, line, call), kind), _def(def_), "instance")
    return {name: (arg.how, ast.unparse(view._expr(arg.expr)) if arg.expr is not None else None)
            for name, arg in answer.items()}  # fmt: skip


def test_a_builtin_s_dunder_binds_self_to_its_operand_by_the_table():
    """R921 (A2): getattr(o, n, d) binds self <- o, name <- n (d fills nothing); setattr names value too; map(f, xs)
    runs xs's __iter__; zip(a, b) / iter(x, s) / isinstance(x, (A, B)): no one argument is self; divmod's __rdivmod__
    runs on b with other a; print's keyword fills nothing.  Before, each was read as ``receiver.m(args)``: setattr's
    o went to __setattr__'s name."""
    view, text = _view(_DUNDERS)
    assert _dunder_bound(view, text, "getattr(o, n, d)", "C.__getattribute__") == {
        "self": ("filled", "o"), "name": ("filled", "n")}
    assert _dunder_bound(view, text, "setattr(o, n, v)", "C.__setattr__") == {
        "self": ("filled", "o"), "name": ("filled", "n"), "value": ("filled", "v")}
    assert _dunder_bound(view, text, "map(f, xs)", "C.__iter__") == {"self": ("filled", "xs")}
    assert _dunder_bound(view, text, "zip(a, b)", "C.__iter__") == {"self": ("unknown", None)}
    assert _dunder_bound(view, text, "iter(x, s)", "C.__iter__") == {"self": ("unknown", None)}
    assert _dunder_bound(view, text, "divmod(a, b)", "C.__rdivmod__") == {
        "self": ("filled", "b"), "other": ("filled", "a")}
    assert _dunder_bound(view, text, "print(a, file=fh)", "C.__str__") == {"self": ("filled", "a")}
    assert _dunder_bound(view, text, "isinstance(x, (A, B))", "C.__instancecheck__") == {
        "self": ("unknown", None), "instance": ("filled", "x")}
    assert _dunder_bound(view, text, "len(x)", "C.__len__") == {"self": ("filled", "x")}


_ROW_RUNS = """\
class C:
    def __len__(self):
        return 0
    def __getitem__(self, key):
        return key
    def write(self, text):
        pass


def f(x, m, fh, kw):
    list(x)
    dict(m)
    print(x, file=fh)
    print(x, **kw)
"""


def test_a_fixed_row_s_further_lookups_and_keyword_runs_bind_self_by_the_table():
    """R1336 B's row fix (A2): list's length hint and dict's m[k] run on the argument, so self is it; print's file=
    runs write on the keyword's value, so self is that value and what is written is no argument named; a ``**``
    spread may hold file=, so self is unknown."""
    view, text = _view(_ROW_RUNS)
    assert _dunder_bound(view, text, "list(x)", "C.__len__") == {"self": ("filled", "x")}
    assert _dunder_bound(view, text, "dict(m)", "C.__getitem__") == {
        "self": ("filled", "m"), "key": ("unknown", None)}
    assert _dunder_bound(view, text, "print(x, file=fh)", "C.write") == {
        "self": ("filled", "fh"), "text": ("unknown", None)}
    assert _dunder_bound(view, text, "print(x, **kw)", "C.write") == {
        "self": ("unknown", None), "text": ("unknown", None)}


def test_an_implicit_site_on_a_call_binds_its_recorded_operand():
    """R921 (A1): the implicit setattr site of a builtin setattr call, a pickling call, a dataclass construction's
    __post_init__ (its recorded operand is the class, not the new instance: self unknown); an attribute store is no
    Call and raises, as today (R920 (B), carried)."""
    import pytest

    from bamboo.codemap.core.flowview import ViewError
    from bamboo.codemap.core.keys import SiteKey

    view, text = _view(_DUNDERS)
    assert _dunder_bound(view, text, "setattr(o, n, v)", "C.__setattr__", "setattr") == {
        "self": ("filled", "o"), "name": ("filled", "n"), "value": ("filled", "v")}
    assert _dunder_bound(view, text, "pickle.dumps(x)", "C.__getstate__", "pickle") == {"self": ("filled", "x")}
    assert _dunder_bound(view, text, "D(1)", "D.__post_init__", "post_init") == {"self": ("unknown", None)}
    store = next(n for n, one in enumerate(text.splitlines(), 1) if one.strip() == "o.a = v")
    with pytest.raises(ViewError):
        view.arguments_at(SiteKey(_span_of_expr(view, text, store, "o.a"), "setattr"), _def("C.__setattr__"))


def test_a_builtin_the_module_rebinds_and_an_ordinary_call_keep_today_s_reading():
    """R921: a module binding ``getattr`` itself is not the builtin -- today's ``receiver.m(args)`` reading (no self
    key); ``o.m(a)`` and ``o.__str__()`` are ordinary method calls, bound as before."""
    view, text = _view(
        """\
        class C:
            def __getattribute__(self, name):
                return 1
            def __str__(self):
                return ""
            def m(self, a):
                pass
        def getattr(o, n):
            return None
        def g(o, n, a):
            getattr(o, n)
            o.m(a)
            o.__str__()
        """
    )
    assert "self" not in _dunder_bound(view, text, "getattr(o, n)", "C.__getattribute__")
    assert _dunder_bound(view, text, "o.m(a)", "C.m") == {"a": ("filled", "a")}
    assert _dunder_bound(view, text, "o.__str__()", "C.__str__") == {}


def test_an_implicit_site_s_operand_is_picked_by_the_target_s_name():
    """R920 / R921 (A1), on callsites' own records: a comparison's reflected dunder runs on its right operand, with the
    left as other; a truth test's __len__ is a link of __bool__'s chain, on the tested operand."""
    from bamboo.codemap.core import callsites

    view, _text = _view(
        """\
        class C:
            def __lt__(self, other):
                return True
            def __gt__(self, other):
                return True
            def __len__(self):
                return 0
        def g(a, b, x):
            if a < b:
                pass
            if x:
                pass
        """
    )
    sites = callsites.sites(view.index, M, callsites.defined_methods(view.index))
    compare = next(one for one in sites if one.key.kind.startswith("compare:"))
    truth = next(one for one in sites if one.key.kind == "truth" and getattr(one.operand, "id", "") == "x")
    picked = {dunder: (ast.unparse(operand), [ast.unparse(one) for one in given])
              for operand, given, dunders in callsites.operand_runs(compare) for dunder in dunders}  # fmt: skip
    assert picked == {"__lt__": ("a", ["b"]), "__gt__": ("b", ["a"])}
    runs = callsites.operand_runs(truth)
    assert [(ast.unparse(operand), dunders) for operand, _given, dunders in runs] == [("x", ("__bool__", "__len__"))]


def test_values_along_counts_a_store_for_every_binding_that_reaches_it():
    """A store below two bindings of its root's name writes the key of the object the run came by: it stands under each,
    and what was stored before the name was bound again does not reach past it (the auditor's R1828, R1854)."""
    view, text = _view(
        """\
        def f(given, a, b, keys):
            d = {}
            d[':x'] = a
            if given:
                d = {':y': b}
            use(d)
            d[':x'] = b
            use(d)
            d[given] = a
            use(d)
            del d[':x']
            use(d)
            e = {}
            for k in keys:
                e = copy.copy(e)
                e[':x'] = k
                use(e)
            for k in keys:
                if given:
                    e = copy.copy(e)
                    use(e)
                    e[':x'] = k
        """
    )

    def held(line: int, root: str) -> dict[int, list[tuple[int, str, bool]]]:
        """By the line that binds *root*: each write of ':x' that reaches, its stop, whether its key is computed."""
        return {
            key[0].stmt.line: sorted((one.write.line, one.stop, one.selected_by is not None) for one in found)
            for key, found in view.values_along([], _at(view, line)).items()
            if isinstance(key, tuple) and key[0].name == root and key[1] == (":x",)
        }

    # the second dict has no ':x' yet: no answer for it, which a reader has to look for
    assert held(6, "d") == {2: [(3, "", False)]}
    assert held(8, "d") == {2: [(7, "", False)], 5: [(7, "", False)]}
    assert held(10, "d")[5] == held(10, "d")[2]
    assert [one for one in held(10, "d")[5] if one[1] != "call-may-change"] == [(7, "", False), (9, "", True)]
    assert [one for one in held(12, "d")[5] if one[1] != "call-may-change"] == [(11, "deleted", False)]
    # what the binding does itself is done to the object the name held before
    assert held(17, "e") == {15: [(16, "", False)]}
    assert held(21, "e") == {20: [(22, "", False)]}  # of the turn before: the copy may hold it


@pytest.mark.parametrize(
    "made, stands",
    [
        ("{}", False),
        ("{':y': base}", False),
        ("dict()", False),
        ("[]", False),
        # a copy may hold what the turn before stored; an object bound again holds it
        ("dict(base)", True),
        ("dict(a=base)", True),
        ("{**base}", True),
        ("{other: base}", True),
        ("[base]", True),
        ("base", True),
        ("make()", True),
    ],
)
def test_a_store_of_the_turn_before_does_not_pass_the_binding_that_makes_a_new_object(made, stands):
    """``for ..: d = {}; run(d); d[k] = v``: the run is handed the dict of its own turn, where no ':x' is yet, and no
    call of the turn before can have changed it."""
    view, _text = _view(
        f"""\
        def f(rows, base, other):
            for one in rows:
                d = {made}
                use(d)
                d[':x'] = one
                use(d)
        """
    )
    held = [one for key, found in view.values_along([], _at(view, 4)).items() if key[1:] == ((":x",),) for one in found]
    assert sorted((one.write.line, one.stop) for one in held) == (
        [(5, ""), (6, "call-may-change")] if stands else []
    )
    after = view.values_along([], _at(view, 6))
    assert [(one.write.line, one.stop) for key, found in after.items() if key[1:] == ((":x",),) for one in found] == [
        (5, "")
    ]


def test_a_store_of_the_turn_before_in_another_arm_does_not_reach_the_run_and_one_below_a_kept_object_does():
    """The store stands before the run in the text, in the arm the run is not in (getJobStatisticsPerProcessingType's
    ``:modificationTime``); below a key of the display stands the object put there, a new one or one that stands."""
    view, _text = _view(
        """\
        def f(rows, base):
            for one in rows:
                d = {'new': base, 'new': {}, 'kept': base, 'set': {'k': base}}
                if one:
                    d[':x'] = one
                else:
                    use(d)
                d['new']['k'] = one
                d['kept']['k'] = one
                d['set']['k'] = one
        """
    )
    held = {
        key[1]: {(one.write.line, one.stop) for one in found}
        for key, found in view.values_along([], _at(view, 7)).items()
        if isinstance(key, tuple) and key[0].name == "d" and len(key[1]) == 2 or key[1:] == ((":x",),)
    }
    assert (":x",) not in held
    assert ("new", "k") not in held
    assert (9, "") in held["kept", "k"]
    # a limit: what the display puts there itself is not read, and the store before stands in its place
    assert (10, "") in held["set", "k"]


def test_a_dict_the_file_binds_itself_is_not_taken_for_a_new_object():
    view, _text = _view(
        """\
        def f(rows, dict):
            for one in rows:
                d = dict()
                use(d)
                d[':x'] = one
        """
    )
    held = [one for key, found in view.values_along([], _at(view, 4)).items() if key[1:] == ((":x",),) for one in found]
    assert (5, "") in [(one.write.line, one.stop) for one in held]
