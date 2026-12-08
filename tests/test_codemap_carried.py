"""Locks on what increment (i)'s unseen-question check carried (step 9; tmaeno 2026-12-06: a carried item is written
into the later step that builds it and held by a strict xfail test -- the auditor's Q210 / Q211 / Q214, the
querier's Q209 fixtures, the carried rows of the auditor's increments/i_unseen_check_result.md).

Each test holds a fixture and the answer a reader needs from a view not built yet.  Today it fails because the view
is missing, at a probe that raises only while it is absent (``AttributeError`` / ``ImportError``, the only failures
``raises`` accepts).  The probes look where a reader would find the view -- core.view, the reader's one door (spec
0.7), beside FlowView; the sql.view module itself, then the name in it; the dump part as a reader reads it back --
so a view landing under another name or place trips the lock instead of leaving it silently xfailed.  Once the view
exists, a wrong answer, or a helper still calling a name the build did not give, fails as a real failure (an
``AssertionError``, ``AttributeError`` or ``TypeError`` past the probe), and a right one passes, which
``strict=True`` reports; the marker comes off in the change that builds the view.

Where the spec names the view (11.3 ``values_along``, ``may_change``; 8.5's dump part ``resolved``) the probe uses
that name.  Each helper's call and answer-form line (``_values_along`` / ``_held``, ``_runs_fed_by``,
``_changes_chain``, ``_resolved``) follows the spec's words where the spec gives no form.  The build that lands a
view may rewrite its helper's call and answer-form line; it may not change the fixtures or the expected answers.  A
change to either is the auditor's to review and is named in its commit message (the auditor's Q214 3).

Where each is placed: ``values_along`` -- increment (ii) (x13_cx/p223/inc1/map_design.md section 6: its gate reruns
the unseen check); the other three -- carried, unassigned: placed at tmaeno's order choice after (i) and (ii) (his
2026-12-08 decision).
"""

import ast
import json
import textwrap
from pathlib import Path

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import keys
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.corpus import read_modules
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import (
    ArmKey,
    AttributeKey,
    Binding,
    DefKey,
    Module,
    SiteKey,
    Span,
)
from tests.codemap_roots import FIXTURE, fixture_roots, write_pin_pyproject

M = Module(FIXTURE, "pkg/m.py")
PACKAGE = "pkg"


def _view(source: str) -> tuple[FlowView, str]:
    text = textwrap.dedent(source)
    return FlowView(read_modules([(M, text.encode())])), text


def _line(text: str, needle: str) -> int:
    (found,) = [number for number, line in enumerate(text.splitlines(), 1) if line.strip() == needle]
    return found


def _at(view: FlowView, module: Module, line: int) -> Span:
    """The key of the outermost statement starting at *line*."""
    for node in ast.walk(view.index.trees[module]):
        if isinstance(node, ast.stmt) and node.lineno == line:
            return Span(module, node.lineno, node.col_offset, node.end_lineno or node.lineno, node.end_col_offset or 0)
    raise AssertionError(f"no statement at {line}")


def _built(tmp_path: Path, text: str):
    """The fixture built as a corpus (the CallSite records: a site's targets), with the views over its index."""
    root = tmp_path / PACKAGE
    root.mkdir(parents=True, exist_ok=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(text)
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    builder = Builder(calls, calls.index)
    return builder, builder.build(), FlowView(calls.index)


# --- values_along: chain keys (increment (ii)) ---------------------------------------------------------------------

# The 25 carried names: an SQL arm's row is the key filling its WHERE bind (the querier's Q209 fixture 1).
_RETRY = """\
class Proxy:
    def retry_task(self, jedi_task_id, parent_id):
        var_map = {}
        var_map[":jediTaskID"] = jedi_task_id
        if parent_id is not None:
            var_map[":jediTaskID"] = parent_id
        sql = "UPDATE ATLAS_PANDA.JEDI_Tasks SET status='ready' WHERE jediTaskID=:jediTaskID "
        self.cur.execute(sql, var_map)
"""


def _values_along(view: FlowView, arms: list[ArmKey], at: Span):
    """values_along(arms, at) where a reader finds it: FlowView's method or core.view's function (spec 0.7's door).
    The AttributeError is raised only where both are absent."""
    from bamboo.codemap.core import view as door

    if hasattr(view, "values_along"):
        return view.values_along(arms, at)
    if hasattr(door, "values_along"):
        return door.values_along(view, arms, at)
    raise AttributeError("values_along: neither FlowView nor core.view has it")


def _held(answer, chain) -> list:
    """The bindings *answer*'s value for *chain* reads.  Spec 11.3 says what values_along gives -- per chain key
    (root Binding, constant steps), the bindings and expressions reaching *at* -- not its form; this line follows the
    form (ii) builds."""
    return [value.binding for value in answer[chain]]


@pytest.mark.xfail(strict=True, raises=AttributeError, reason="carried to increment (ii): values_along (spec 11.3)")
def test_values_along_gives_what_a_chain_key_holds_along_the_arms_taken():
    view, text = _view(_RETRY)
    run = _at(view, M, _line(text, "self.cur.execute(sql, var_map)"))
    test = _at(view, M, _line(text, "if parent_id is not None:"))
    method = _at(view, M, _line(text, "def retry_task(self, jedi_task_id, parent_id):"))
    chain = (Binding(_at(view, M, _line(text, "var_map = {}")), "var_map"), (":jediTaskID",))

    taken = _values_along(view, [ArmKey(test, "body")], run)
    not_taken = _values_along(view, [ArmKey(test, "orelse")], run)

    assert _held(taken, chain) == [Binding(method, "parent_id")]
    assert _held(not_taken, chain) == [Binding(method, "jedi_task_id")]


# --- the sql layer: a statement's runs (carried, unassigned) ------------------------------------------------------

# Part 1's 9 after-the-arm prints (the auditor's Q211 1): an arm feeds a statement built by concatenation, which is
# printed and then run.  The arm is a piece of its text (task_complex_module.py 4469) or fills its bind through a
# local (4434-4460); both then print (4486, 1380) and run (4487, 1381).
_TEXT_PIECE = """\
class Proxy:
    def set_status(self, task_id, keep_old):
        tmp_log = MsgWrapper(logger, f"<jediTaskID={task_id}>")
        var_map = {":jediTaskID": task_id}
        sql = "UPDATE ATLAS_PANDA.JEDI_Tasks SET status='paused',"
        if keep_old:
            sql += "oldStatus=status,"
        sql += "modificationTime=CURRENT_DATE WHERE jediTaskID=:jediTaskID "
        tmp_log.debug(sql + str(var_map))
        self.cur.execute(sql, var_map)
"""

_BIND_FILL = """\
class Proxy:
    def finish(self, task_id, broken):
        tmp_log = MsgWrapper(logger, f"<jediTaskID={task_id}>")
        new_status = "dummy"
        if broken:
            new_status = "broken"
        var_map = {":jediTaskID": task_id}
        sql = "UPDATE ATLAS_PANDA.JEDI_Tasks SET modificationTime=CURRENT_DATE"
        if new_status != "dummy":
            sql += ",status=:status"
            var_map[":status"] = new_status
        sql += " WHERE jediTaskID=:jediTaskID "
        tmp_log.debug(sql + str(var_map))
        self.cur.execute(sql, var_map)
"""


def _runs_fed_by(view: FlowView, arm: ArmKey) -> list[SiteKey]:
    """The calls that run a statement *arm* feeds (a piece of its text, or a value filling its bind).  Spec 7.5 puts
    the match of a statement to its runs in ``sql.view``, unnamed.  The module is imported first: the ImportError
    holds only while sql.view is absent; once any increment builds it, the name below fails as a real failure until
    whoever builds the match places it and rewrites this line."""
    import bamboo.codemap.sql.view as sql_view  # type: ignore[import-not-found]

    return sql_view.runs_fed_by(view, arm)


@pytest.mark.xfail(strict=True, raises=ImportError, reason="carried, unassigned: the sql layer's statement runs")
@pytest.mark.parametrize(
    ("source", "arm_test", "arm_stmt"),
    [
        (_TEXT_PIECE, "if keep_old:", 'sql += "oldStatus=status,"'),
        (_BIND_FILL, "if broken:", 'new_status = "broken"'),
    ],
    ids=["text-piece", "bind-fill"],
)
def test_an_arm_feeding_a_statement_names_its_run_and_the_print_lies_after_the_arm(source, arm_test, arm_stmt):
    view, text = _view(source)
    test = _at(view, M, _line(text, arm_test))
    fed = _at(view, M, _line(text, arm_stmt))
    printed = _at(view, M, _line(text, "tmp_log.debug(sql + str(var_map))"))
    run = _at(view, M, _line(text, "self.cur.execute(sql, var_map)"))
    (call,) = [one for one in ast.walk(view.index.trees[M]) if isinstance(one, ast.Call) and one.lineno == run.line]
    run_site = SiteKey(Span(M, call.lineno, call.col_offset, call.end_lineno or 0, call.end_col_offset or 0), "call")

    # Built in (i): the print is on every way to the run, and on none to the arm's statement (the check's "before(A)
    # is a subset; the extra print lies after A").
    assert view.must_pass([printed], to=run)
    assert not view.must_pass([printed], to=fed, to_ran=True)
    # Not built: the run is the statement's the arm feeds.
    assert _runs_fed_by(view, ArmKey(test, "body")) == [run_site]


# --- may_change over a call's targets (carried, unassigned) -------------------------------------------------------

# The 1 carried name (165: a for-bound object, a mark reading its attribute, the object handed to a call between the
# mark and an attribute arm on it).  The real call (PostProcessor.py:156, impl.doPostProcess) is closed with four
# targets, so the multi-target sites are fixtures, not options (the auditor's Q211 2).  A site may change the chain
# where any of its targets may: today's panda/changes._call_changes adds each target's changes
# (``for target in targets: ... found += ...``, 9cb4b8e7 changes.py:1373 onward), and spec 11.3's may_change is
# that code's Python part moved to core.
_MAY_CHANGE = """\
class Spec:
    jediTaskID: int
    status: str


def touch(spec: Spec) -> None:
    spec.status = "running"


def reset(spec: Spec) -> None:
    spec.jediTaskID = 0


class Base:
    def run(self, spec: Spec) -> None:
        spec.status = "running"


class Override(Base):
    def run(self, spec: Spec) -> None:
        spec.jediTaskID = 0


class Calm:
    def run(self, spec: Spec) -> None:
        spec.status = "running"


class CalmToo(Calm):
    def run(self, spec: Spec) -> None:
        spec.status = "done"


def post_process(tasks: list[Spec], impl: Base, calm: Calm) -> None:
    for spec in tasks:
        tmp_log = MsgWrapper(logger, f"<jediTaskID={spec.jediTaskID}>")
        tmp_log.info("start")
        touch(spec)
        reset(spec)
        impl.run(spec)
        calm.run(spec)
        spec.status = "broken"
"""


def _changes_chain(built, site, root, steps) -> bool:
    """Whether ``may_change(site, root)`` (spec 11.3: the changed chains as step sequences, none, or unknown) says
    *steps* may change.  Where may_change lives and how it spells a step is its build's; this helper follows it."""
    from bamboo.codemap.core.view import may_change  # type: ignore[attr-defined]

    return steps in may_change(built, site, root)


@pytest.mark.xfail(strict=True, raises=ImportError, reason="carried, unassigned: may_change (spec 11.3)")
@pytest.mark.parametrize(
    ("call", "changes"),
    [
        ("touch(spec)", False),  # writes another attribute: "this chain", not "any write"
        ("reset(spec)", True),  # assigns the chain's attribute
        ("impl.run(spec)", True),  # the base does not write it, an override does
        ("calm.run(spec)", False),  # two targets, neither writes it
    ],
)
def test_may_change_says_a_call_may_change_the_chain_where_any_of_its_targets_may(tmp_path, call, changes):
    text = textwrap.dedent(_MAY_CHANGE)
    builder, found, view = _built(tmp_path, text)
    module = M  # the fixture built as a corpus: its "pkg" names the fixture corpus
    line = _line(text, call)
    (site,) = [
        one for one in found if (one.site.span.module, one.site.span.line, one.site.kind) == (module, line, "call")
    ]
    if "." in call:  # the multi-target sites: the base's method and its override, as at 156
        assert len({target.def_ for outcome in site.outcomes for target in outcome.targets}) == 2
    root = Binding(_at(view, module, _line(text, "for spec in tasks:")), "spec")

    assert _changes_chain(found, site.site, root, ("jediTaskID",)) is changes


# --- the attribute an expression reads (carried, unassigned) ------------------------------------------------------

# 165's column: the mark's hole ``spec.jediTaskID`` reads Spec.jediTaskID, ``spec`` typed by the for over a
# ``list[Spec]`` (PostProcessor.py:132, 142; the querier's Q209 correction).  The column it maps to is the class
# mapping's step, not this one.  Spec 8.5: the build writes the dump part ``resolved: [{span, key}]`` -- an attribute
# read's owner by mypy and the callee's resolution -- and the reader's Expr takes Attribute.key from it (7.2).  The
# probe is the reader's path: the map built on a pin, the dump written and read back (store.factored_json, then
# MapFragment), as test_the_dump_holds_the_call_sites_and_the_rows_lose_their_call_parts reads call_sites.
_TYPED_HOLE = """\
class Spec:
    jediTaskID: int


def post_process(tasks: list[Spec]) -> None:
    for spec in tasks:
        tmp_log = MsgWrapper(logger, f"<jediTaskID={spec.jediTaskID}>")
        tmp_log.info("start")
"""


def _resolved(read) -> dict:
    """8.5's ``resolved`` part of the dump as read back (the span's JSON -> the key's JSON); this line follows its
    form.  The AttributeError holds while MapFragment has no such part."""
    return {json.dumps(one["span"], sort_keys=True): one["key"] for one in read.resolved}


@pytest.mark.xfail(strict=True, raises=AttributeError, reason="carried, unassigned: 8.5's resolved / 7.2's typing")
def test_a_hole_s_attribute_read_is_keyed_by_the_class_its_root_is_typed(tmp_path):
    from bamboo.codemap.core import store
    from bamboo.codemap.core.models import MapFragment
    from bamboo.codemap.panda.plugin import PandaCodeMapPlugin

    text = textwrap.dedent(_TYPED_HOLE)
    for rel, body in {"pandaserver/__init__.py": "", "pandaserver/hole.py": text}.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    plugin = PandaCodeMapPlugin()
    write_pin_pyproject(tmp_path)  # the build checks its distribution table against the pin
    plugin.prepare(tmp_path)
    read = MapFragment.model_validate_json(store.factored_json(plugin.run()))
    (spec,) = [one for one in read.defs if one["name"] == "Spec"]
    owner = keys.from_json(spec["key"], "DefKey")
    assert isinstance(owner, DefKey)
    (node,) = [
        one
        for one in ast.walk(ast.parse(text))
        if isinstance(one, ast.Attribute) and one.attr == "jediTaskID" and isinstance(one.value, ast.Name)
    ]
    span = Span(owner.module, node.lineno, node.col_offset, node.end_lineno or 0, node.end_col_offset or 0)

    assert _resolved(read)[json.dumps(keys.to_json(span), sort_keys=True)] == keys.to_json(
        AttributeKey(owner, "jediTaskID")
    )
