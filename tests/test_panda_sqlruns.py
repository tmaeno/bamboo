"""The statements each call runs (built) and what fills their binds (read): bamboo.codemap.panda.sqlruns, the 7.5
increment's build side and its bind reader, over fixtures."""

from __future__ import annotations

import ast
import json
import textwrap

import pytest

import bamboo.codemap.panda  # noqa: F401  -- sets the SQL dialect, as the build does
from bamboo.codemap.core.callsites import CallSite, Outcome, Target
from bamboo.codemap.core.corpus import read_modules, span_of
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.handed import Handed
from bamboo.codemap.core.keys import DefKey, Module, SiteKey, Span
from bamboo.codemap.core.view import Callers, Sites
from bamboo.codemap.panda.inlists import Listed
from bamboo.codemap.panda.renderedtexts import Built
from bamboo.codemap.panda.settle import point_settle
from bamboo.codemap.panda.sqlruns import (
    BindReader,
    StatementRun,
    one_literal,
    placed_callees,
    run_from_json,
    run_json,
    run_statements,
    statement_records,
)
from bamboo.codemap.sql import keys as sql_keys
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")


def _view(source: str) -> tuple[FlowView, str]:
    text = textwrap.dedent(source)
    return FlowView(read_modules([(M, text.encode())])), text


def _calls(view: FlowView) -> list[tuple[ast.AST, ast.Call]]:
    found = []
    for node in ast.walk(view.index.trees[M]):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for call in ast.walk(node):
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "execute":
                    found.append((node, call))
    return sorted(found, key=lambda one: one[1].lineno)


_LITERALS = """\
def run(cur, flag, text):
    cur.execute("SELECT 1 FROM dual")
    sql = "SELECT PandaID FROM jobsActive4 WHERE jobStatus=:st"
    cur.execute(sql, {":st": "running"})
    other = "SELECT 2 FROM dual"
    if flag:
        other = "SELECT 3 FROM dual"
    cur.execute(other)
    built = "SELECT a FROM t" + " WHERE b=1"
    cur.execute(built)
    cur.execute(text)
"""


def test_one_literal_reads_a_text_that_is_one_string_and_nothing_more():
    view, _text = _view(_LITERALS)
    texts = [one_literal(view, SiteKey(span_of(M, call), "call"), call) for _func, call in _calls(view)]
    assert [None if one is None else sorted(text for text, _at, _via in one) for one in texts] == [
        ["SELECT 1 FROM dual"],
        ["SELECT PandaID FROM jobsActive4 WHERE jobStatus=:st"],
        ["SELECT 2 FROM dual", "SELECT 3 FROM dual"],
        None,  # assembled: the rebuilt renderings'
        None,  # a parameter: the rebuilt renderings'
    ]


def test_the_records_name_each_text_once_and_say_how_the_call_was_read():
    view, _text = _view(_LITERALS)
    runs = [(func, call, M) for func, call in _calls(view)]
    pieces = ((0, 15, "literal", None), (15, 22, "literal", None), (22, 24, "hole", None))
    built = Built("SELECT a FROM t WHERE {}", pieces, ())

    def texts_at(func, call, module):
        return ([built], True, "rendered") if call.lineno == 10 else ([], False, "rendered incomplete")

    statements, records, counts = statement_records(view, runs, texts_at, lambda column: None, lambda column: None)
    assert counts == {"literal": 3, "rendered": 1, "rendered covering": 0, "rendered incomplete": 1}
    assert [len(one.statements) for one in records] == [1, 1, 2, 1, 0]
    assert len(statements) == 5
    assert [one.source for one in records] == ["literal", "literal", "literal", "rendered", "rendered incomplete"]
    # a rendered text's stretches keep the kind the rendering gives: its hole is written as a hole (spec v0.43)
    (rendered,) = [one for one in statements if one.text.endswith("WHERE {}")]
    assert [piece.kind for piece in rendered.text_spans] == ["literal", "literal", "hole"]
    # Each run reads back from its JSON.
    for one in records:
        back = run_from_json(json.loads(json.dumps(run_json(one))))
        assert (back.site, back.statements, back.via, back.complete, back.source) == (
            one.site, one.statements, one.via, one.complete, one.source
        )  # fmt: skip


_BINDS = """\
STATUSES = ("done", "failed")


def query(cur, task_id, broken):
    var_map = {":jediTaskID": task_id}
    status = "running"
    if broken:
        status = "broken"
    var_map[":status"] = status
    cur.execute("SELECT 1 FROM t WHERE status=:status AND jediTaskID=:jediTaskID", var_map)


def caller(cur):
    query(cur, 7, False)
    query(cur, 9, True)
"""


def _into(view: FlowView, listed, target_of=None):
    """``Sites.callers_of`` over CallSite records made for a test: each site *listed* for a definition is placed at
    it by the target *target_of* names (a plain call where it names none)."""

    def callers(def_: DefKey) -> Callers:
        records = []
        for site in listed(def_):
            scope = view._scope_key(view._enclosing_scope(view._stmt(view.statement_of(site.span))))
            target = (target_of(site, def_) if target_of is not None else None) or Target(def_)
            records.append(CallSite(site, scope, (Outcome(targets=(target,)),)))
        return Sites(records, unheld={}).callers_of(def_)

    return callers


def _reader(view: FlowView, callers=None, in_lists=None) -> BindReader:
    # the switch's settle (switch (2)): Point over the settle Env; these views carry no keys, so no supply is read
    return BindReader(
        view,
        point_settle(view, None, None),
        _into(view, callers or (lambda def_: [])),
        in_lists or (lambda at: {}),
    )


def _run(view: FlowView) -> StatementRun:
    ((_func, call),) = _calls(view)
    site = SiteKey(span_of(M, call), "call")
    key = sql_keys.StatementKey(site, sql_keys.digest("SELECT 1"))
    return StatementRun(site, [key], {key: ()}, True, "literal")


def test_a_bind_is_what_its_reaching_writes_hold_and_a_parameter_what_each_call_hands():
    view, text = _view(_BINDS)
    run = _run(view)
    statement = _Statement(run.statements[0])
    calls = [
        one
        for one in ast.walk(view.index.trees[M])
        if isinstance(one, ast.Call) and isinstance(one.func, ast.Name) and one.func.id == "query"
    ]
    sites = [SiteKey(span_of(M, one), "call") for one in sorted(calls, key=lambda one: one.lineno)]
    reader = _reader(view, lambda def_: sites if def_ == DefKey(M, "query") else [])
    assert sorted(reader.bound(run, statement, ":status").values) == ["broken", "running"]
    assert sorted(reader.bound(run, statement, ":jediTaskID").values) == ["7", "9"]
    assert reader.counts["parameter"] == 2
    assert reader.lines(run, statement, ":status") == [9]


class _Statement:
    """The part of a Statement the reader reads: its key."""

    def __init__(self, key: sql_keys.StatementKey) -> None:
        self.key = key


_IN_LIST = """\
def query(cur, given):
    names, var_map = get_sql_IN_bind_variables(("done", "failed"), prefix=":stat")
    cur.execute(f"SELECT 1 FROM t WHERE status NOT IN ({names})", var_map)
    more_names, more_map = get_sql_IN_bind_variables(given, prefix=":given")


def caller(cur):
    query(cur, ("a", "b"))
"""


def test_an_in_list_placeholder_is_filled_by_its_list_and_a_stated_list_is_marked():
    view, text = _view(_IN_LIST)
    run = _run(view)
    statement = _Statement(run.statements[0])
    (stated,) = [one for one in ast.walk(view.index.trees[M]) if isinstance(one, ast.Tuple) and len(one.elts) == 2
                 and getattr(one.elts[0], "value", None) == "done"]  # fmt: skip
    (given,) = [
        one for one in ast.walk(view.index.trees[M])
        if isinstance(one, ast.Name) and one.id == "given" and isinstance(one.ctx, ast.Load)
    ]  # fmt: skip
    (call,) = [
        one for one in ast.walk(view.index.trees[M])
        if isinstance(one, ast.Call) and isinstance(one.func, ast.Name) and one.func.id == "query"
    ]  # fmt: skip
    made = view.statement_of(span_of(M, stated))
    lists = {":stat__in": Listed(span_of(M, stated), made), ":given__in": Listed(span_of(M, given), made)}
    reader = _reader(view, lambda def_: [SiteKey(span_of(M, call), "call")], lambda at: lists)
    bound = reader.bound(run, statement, ":stat__in")
    assert bound is not None and sorted(bound.values) == ["done", "failed"] and bound.stated
    # A list a caller hands is no list the function states: its members are values, not passed over all at once.
    handed = reader.bound(run, statement, ":given__in")
    assert handed is not None and sorted(handed.values) == ["a", "b"] and not handed.stated
    assert reader.counts["in-list"] == 2
    # No write of the map fills the placeholder: its line is the statement making it (today's bound_values).
    assert reader.lines(run, statement, ":stat__in") == [made.line]


_HELPER_MAP = """\
def query(cur, statuses):
    var_map = {":status": "running"}
    names, names_map = get_sql_IN_bind_variables(statuses, prefix=":stat")
    var_map.update(names_map)
    cur.execute(f"SELECT 1 FROM t WHERE status=:status AND x IN ({names})", var_map)
"""


def test_the_in_list_hand_in_says_the_helpers_map_holds_its_placeholder(tmp_path):
    """InLists.maps, FlowView's mapping_keys hook (spec v0.28): the helper's map holds the placeholder
    in_lists reads, filled by the list; any other mapping, nothing said -- the same answer when asked again, and
    the function's placeholders (InLists.spans) name the same list."""
    from bamboo.codemap.core import calls as calls_mod
    from bamboo.codemap.panda.inlists import InLists
    from tests.codemap_roots import fixture_roots

    root = tmp_path / "pkg"
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(_HELPER_MAP)
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": root}), {}))
    view = FlowView(calls.index)
    (update,) = [
        one for one in ast.walk(view.index.trees[M])
        if isinstance(one, ast.Call) and isinstance(one.func, ast.Attribute) and one.func.attr == "update"
    ]  # fmt: skip
    statement = view.statement_of(span_of(M, update))
    in_lists = InLists(calls.types, calls.index)
    said = in_lists.maps(statement, span_of(M, update.args[0]))
    other = in_lists.maps(statement, span_of(M, update.func.value))
    again = in_lists.maps(statement, span_of(M, update.args[0]))
    spans = in_lists.spans(statement)
    assert said is not None and list(said) == [":stat__in"]
    assert view._expr(said[":stat__in"]).id == "statuses"
    assert other is None
    assert again == said and list(spans) == [":stat__in"] and spans[":stat__in"].values == said[":stat__in"]
    assert spans[":stat__in"].site.line == 3
    assert spans[":stat__in"].site == span_of(M, view.index.trees[M].body[0].body[1])  # the call's statement


_SPEC_LISTS = """\
IN_str, IN_map = get_sql_IN_bind_variables(["input", "pseudo_input"], prefix=":type_", value_as_suffix=True)
MG_str, MG_map = get_sql_IN_bind_variables(["trn_log", "trn_output"], prefix=":type_", value_as_suffix=True)
"""

_READS_ONE = """\
from pkg.spec import IN_map, IN_str, MG_map, MG_str


def query(cur, task):
    var_map = {":task": task}
    var_map.update(IN_map)
    cur.execute(f"SELECT 1 FROM t WHERE task=:task AND type IN ({IN_str})", var_map)
"""


def test_the_in_list_hand_in_names_only_the_lists_its_function_reads(tmp_path):
    """Two imported lists one prefix spells alike keep one spelling (``:type___in``) in a function that reads only one
    of them (told_apart respells them only where both are read): the hand-in names the list read, not the
    other one the module also imports."""
    from bamboo.codemap.core import calls as calls_mod
    from bamboo.codemap.panda.inlists import InLists
    from tests.codemap_roots import fixture_roots

    root = tmp_path / "pkg"
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "spec.py").write_text(_SPEC_LISTS)
    (root / "m.py").write_text(_READS_ONE)
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": root}), {}))
    view = FlowView(calls.index)
    (run,) = [
        one for one in ast.walk(view.index.trees[M])
        if isinstance(one, ast.Call) and isinstance(one.func, ast.Attribute) and one.func.attr == "execute"
    ]  # fmt: skip
    in_lists = InLists(calls.types, calls.index)  # its own types: no build's calls are in force (sql.across_calls)
    spans = in_lists.spans(view.statement_of(span_of(M, run)))
    assert list(spans) == [":type___in"]
    listed = spans[":type___in"]
    assert [one.value for one in view._expr(listed.values).elts] == ["input", "pseudo_input"]


class _OneImport:
    """A ``Types`` of one module, whose ``IN_str`` and ``IN_map`` come from a module listing *values*."""

    def __init__(self, values: str) -> None:
        self.spec = ast.parse(f"IN_str, IN_map = get_sql_IN_bind_variables([{values!r}], prefix=':type_')")

    def file_of(self, node: ast.AST) -> str:
        return "m.py"

    def imports(self, file: str) -> dict[str, tuple[str, str]]:
        return {"IN_str": ("spec", "IN_str"), "IN_map": ("spec", "IN_map")}

    def module_file(self, module: str) -> str:
        return "spec.py"

    def tree(self, file: str) -> ast.Module:
        return self.spec


def test_the_lists_read_for_one_types_are_not_handed_to_another_at_its_address():
    """A function's imported lists are kept on its node for the Types they were read with, which is held weakly and
    compared as an object: a second Types made where the first one lay reads its own modules."""
    from bamboo.codemap.panda.inlists import in_lists

    text = "def query(cur):\n    cur.execute(IN_str, IN_map)\n"
    for _ in range(200):  # what else takes the place first is the allocator's to say: tried until none does
        func = ast.parse(text).body[0]
        first = _OneImport("input")
        assert in_lists(func, first)["IN_str"].values.elts[0].value == "input"
        address = id(first)
        del first
        held = [_OneImport("output") for _ in range(20)]
        second = next((one for one in held if id(one) == address), None)
        if second is not None:
            break
    else:
        pytest.fail("no object came to lie at the first one's address: nothing is tried")
    assert in_lists(func, second)["IN_str"].values.elts[0].value == "output"
    assert in_lists(func, None) == {}


def test_what_was_read_for_a_types_is_kept_for_it_alone():
    """told_apart's answer is kept for the same Types, and is not the answer without one, also once that Types is
    gone: the two imported lists, spelled alike, are apart only where the imports are read."""
    from bamboo.codemap.panda.inlists import told_apart

    func = ast.parse("def query(cur):\n    cur.execute(IN_str + MG_str, IN_map, MG_map)\n").body[0]
    types = _OneImport("input")
    types.spec = ast.parse(_SPEC_LISTS)
    both = ("IN_str", "IN_map", "MG_str", "MG_map")
    types.imports = lambda file: {name: ("spec", name) for name in both}
    apart = told_apart(func, types)
    assert sorted(apart.values()) == [":type_IN_str__in", ":type_MG_str__in"]
    assert told_apart(func, types) is apart
    del types
    assert told_apart(func, None) == {}


def test_a_deep_copy_of_a_function_tells_its_own_lists_apart():
    """told_apart names each list by its statement: a deep copy of the function carries the answer read for the
    first tree, whose statements are not the copy's, and reads its own.  The Types is not copied with it."""
    import copy

    from bamboo.codemap.panda.inlists import in_lists

    func = ast.parse(textwrap.dedent("""\
        def query(cur, var_map, one, two):
            IN_str, IN_map = get_sql_IN_bind_variables(one, prefix=":type_", value_as_suffix=True)
            MG_str, MG_map = get_sql_IN_bind_variables(two, prefix=":type_", value_as_suffix=True)
            cur.execute(IN_str + MG_str, var_map)
    """)).body[0]
    apart = [":type_IN_str__in", ":type_MG_str__in"]
    types = _OneImport("input")
    assert [one.bind for one in in_lists(func, types).values()] == apart
    other = copy.deepcopy(func)
    assert [one.bind for one in in_lists(other, types).values()] == apart
    assert all(one.site in other.body for one in in_lists(other, types).values())
    assert [one.bind for one in in_lists(func, types).values()] == apart


def _named_calls(view: FlowView, name: str) -> list[ast.Call]:
    found = [
        one for one in ast.walk(view.index.trees[M])
        if isinstance(one, ast.Call) and isinstance(one.func, ast.Name) and one.func.id == name
    ]  # fmt: skip
    return sorted(found, key=lambda one: one.lineno)


_TWO_WRITES = """\
def query(cur, given, broken):
    status = given
    if broken:
        status = "broken"
    var_map = {}
    var_map[":status"] = status
    cur.execute("SELECT 1 FROM t WHERE status=:status", var_map)


def caller(cur):
    query(cur, "running", False)
"""


def test_a_name_two_writes_reach_is_each_write_followed_and_joined():
    """Q304's union, read by the rebuilt views (the auditor's Q322): each binding reaching the name is followed --
    here one through a parameter to its caller -- and the values joined; the stand-in alone could not follow it."""
    view, _text = _view(_TWO_WRITES)
    run = _run(view)
    statement = _Statement(run.statements[0])
    sites = [SiteKey(span_of(M, one), "call") for one in _named_calls(view, "query")]
    reader = _reader(view, lambda def_: sites if def_ == DefKey(M, "query") else [])
    bound = reader.bound(run, statement, ":status")
    assert bound is not None and sorted(bound.values) == ["broken", "running"]


_RETURNS = """\
def kind(flag):
    if flag:
        return "input"
    return "output"


def kinds():
    return ["input", "pseudo_input"]


def query(cur, flag):
    var_map = {}
    var_map[":type"] = kind(flag)
    names, more = get_sql_IN_bind_variables(kinds(), prefix=":t")
    cur.execute(f"SELECT 1 FROM t WHERE type=:type AND x IN ({names})", var_map)
"""


def test_a_call_the_records_place_is_valued_by_its_callees_returns():
    """(B) of the auditor's Q322: where the stand-in does not settle a call, each return of the callee the CallSite
    records place it at is valued in the callee and joined -- two returns, and a list an IN list is filled from."""
    view, _text = _view(_RETURNS)
    run = _run(view)
    statement = _Statement(run.statements[0])
    (kind_call,) = _named_calls(view, "kind")
    (kinds_call,) = _named_calls(view, "kinds")
    placed = {span_of(M, kind_call): [DefKey(M, "kind")], span_of(M, kinds_call): [DefKey(M, "kinds")]}
    made = view.statement_of(span_of(M, kinds_call))
    reader = BindReader(
        view,
        _reader(view).settle,
        _into(view, lambda def_: []),
        lambda at: {":t__in": Listed(span_of(M, kinds_call), made)},
        callees=lambda site: placed.get(site.span),
    )
    one = reader.bound(run, statement, ":type")
    listed = reader.bound(run, statement, ":t__in")
    assert one is not None and sorted(one.values) == ["input", "output"]
    assert listed is not None and sorted(listed.values) == ["input", "pseudo_input"]
    assert reader.counts["returned"] == 2
    # Not placed: the stand-in's unknown stands.
    plain = _reader(view)
    assert plain.bound(run, statement, ":type") is None


_UNPACKED = """\
def query(cur, given):
    status, kind = (given, "input")
    var_map = {":status": status}
    cur.execute("SELECT 1 FROM t WHERE status=:status", var_map)


def caller(cur):
    query(cur, "running")
"""


def test_an_unpacked_target_is_the_element_its_steps_name():
    """Spec v0.27 composed in the reader (the auditor's Q322 5): the unpacked stop's value and steps name the element
    of the display, which is followed as any other expression -- here to a parameter and its caller."""
    from bamboo.codemap.core.decisions import PointStandIns

    view, _text = _view(_UNPACKED)
    run = _run(view)
    statement = _Statement(run.statements[0])
    sites = [SiteKey(span_of(M, one), "call") for one in _named_calls(view, "query")]
    plain = _reader(view, lambda def_: sites)
    reader = BindReader(
        view, plain.settle, _into(view, lambda def_: sites), lambda at: {}, element=PointStandIns(view).display_element
    )
    bound = reader.bound(run, statement, ":status")
    assert bound is not None and bound.values == ("running",)
    assert reader.counts["unpacked"] == 1


_STOP_LINE = """\
def query(cur):
    var_map = {}
    var_map[":status"] = "running"
    fill(var_map)
    cur.execute("SELECT 1 FROM t WHERE status=:status", var_map)
"""


def test_a_call_that_may_change_the_map_is_no_seed():
    """The auditor's Q322 3: a call rule 6 stops at is no seed of the bind -- today's seeds name the known fills
    only."""
    view, _text = _view(_STOP_LINE)
    run = _run(view)
    statement = _Statement(run.statements[0])
    assert _reader(view).lines(run, statement, ":status") == [3]


def test_placed_callees_name_a_call_only_where_every_way_is_placed():
    from bamboo.codemap.core.callsites import CallSite, Closed, Outcome, Target
    from bamboo.codemap.core.keys import Span

    def site(line: int, *outcomes: Outcome) -> CallSite:
        return CallSite(SiteKey(Span(M, line, 0, line, 9), "call"), DefKey(M, "f"), tuple(outcomes))

    one, other = Target(DefKey(M, "a")), Target(DefKey(M, "b"))
    outside = Outcome(closed=Closed("assumption", "outside_returns_outside", "python:outside-value"))
    sites = [site(1, Outcome(targets=(one,))), site(2, Outcome(targets=(one,)), Outcome(targets=(other, one))),
             site(3, Outcome(targets=(one,)), outside)]  # fmt: skip
    callees = placed_callees(sites)
    assert [callees(one.site) for one in sites] == [[DefKey(M, "a")], [DefKey(M, "a"), DefKey(M, "b")], None]


_COMPREHENSION = """\
def query(cur):
    var_map = {":status": "running", ":flag": "x"}
    copy = {key: var_map[key] for key in [":status"]}
    cur.execute("SELECT 1 FROM t WHERE status=:status", copy)
"""


def test_a_bind_no_write_of_its_map_reaches_is_not_known():
    """A map made by a comprehension (a copy, a call's result) holds its keys through its own binding, which the views
    do not read: no write of the key reaches the call, and the bind is not known -- not an empty set of values."""
    view, _text = _view(_COMPREHENSION)
    run = _run(view)
    reader = _reader(view)
    assert reader.bound(run, _Statement(run.statements[0]), ":status") is None
    assert reader.counts["no write"] == 1


def test_run_statements_names_a_calls_statements_only_where_its_run_is_read_whole():
    view, _text = _view(_BINDS)
    run = _run(view)
    (key,) = run.statements
    record = _Statement(key)
    partial = StatementRun(run.site, run.statements, run.via, False, "rendered covering")
    assert run_statements([run], {key: record})(run.site) == [record]
    assert run_statements([partial], {key: record})(run.site) is None
    assert run_statements([run], {})(run.site) is None


_PAIR = """\
def pair(flag):
    if flag:
        return ("running", 1)
    return ("done", 2)


def query(cur, flag):
    status, count = pair(flag)
    var_map = {":status": status}
    cur.execute("SELECT 1 FROM t WHERE status=:status", var_map)
"""


def test_a_target_unpacking_a_calls_result_is_the_element_of_each_return():
    """The auditor's Q324 3: a target unpacking a call's result is, through the callee the CallSite records place
    the call at, the element its steps name in each return (``return (status, value)`` read at (0,)), joined."""
    from bamboo.codemap.core.decisions import PointStandIns

    view, _text = _view(_PAIR)
    run = _run(view)
    (call,) = _named_calls(view, "pair")
    placed = {span_of(M, call): [DefKey(M, "pair")]}
    reader = BindReader(
        view,
        _reader(view).settle,
        _into(view, lambda def_: []),
        lambda at: {},
        element=PointStandIns(view).display_element,
        callees=lambda site: placed.get(site.span),
    )
    bound = reader.bound(run, _Statement(run.statements[0]), ":status")
    assert bound is not None and sorted(bound.values) == ["done", "running"]
    assert reader.counts["unpacked returned"] == 1


_GUARDED = """\
def query(cur, label=None):
    var_map = {":x": 1}
    if label is not None:
        var_map[":label"] = label
        cur.execute("SELECT 1 FROM t WHERE x=:x AND label=:label", var_map)


def caller(cur):
    query(cur, label="user")
    query(cur)
"""


def test_a_call_leaving_a_parameter_to_a_default_that_rules_the_read_out_is_passed_over():
    """``if label is not None:`` under a call leaving ``label=None``: that call never runs the statement, so it hands
    the bind nothing -- as a call handing the constant itself (today's never_reaching); without the rule, the default
    is not known."""

    view, _text = _view(_GUARDED)
    run = _run(view)
    sites = [SiteKey(span_of(M, one), "call") for one in _named_calls(view, "query")]
    plain = _reader(view, lambda def_: sites)
    reader = BindReader(
        view, plain.settle, _into(view, lambda def_: sites), lambda at: {}, Handed(view)
    )
    bound = reader.bound(run, _Statement(run.statements[0]), ":label")
    assert bound is not None and bound.values == ("user",)
    assert reader.counts["ruled-out default"] == 1
    assert plain.bound(run, _Statement(run.statements[0]), ":label") is None


_FORWARDED = """\
def query(cur, label=None):
    var_map = {":x": 1}
    if label is not None:
        var_map[":label"] = label
        cur.execute("SELECT 1 FROM t WHERE x=:x AND label=:label", var_map)


def forward(cur, label=None):
    return query(cur, label)


def caller(cur):
    forward(cur, label="user")
    forward(cur)
"""


def test_a_guard_read_further_in_rules_out_a_call_into_the_forwarding_function():
    """TaskBuffer's methods hand their parameters on to the proxy's as they are: a call into the forwarding function
    leaving ``label=None`` never runs the proxy's guarded statement, so it is passed over (today's handed_constants
    reads a forwarding method through)."""

    view, _text = _view(_FORWARDED)
    run = _run(view)
    (inner,) = _named_calls(view, "query")
    outer = _named_calls(view, "forward")
    sites = {
        DefKey(M, "query"): [SiteKey(span_of(M, inner), "call")],
        DefKey(M, "forward"): [SiteKey(span_of(M, one), "call") for one in outer],
    }
    reader = BindReader(view, _reader(view).settle, _into(view, lambda def_: sites.get(def_, [])), lambda at: {},
                        Handed(view))  # fmt: skip
    bound = reader.bound(run, _Statement(run.statements[0]), ":label")
    assert bound is not None and bound.values == ("user",)
    assert reader.counts["ruled-out default"] == 1


_DISPLAY_IN_CALL = """\
def query(cur):
    cur.execute("SELECT 1 FROM t WHERE status IN (:a, :b)", {":a": "done", ":b": "failed"})
"""


def test_a_bind_map_written_into_the_call_names_no_seed():
    """Today's seeds name no line for a bind a display written into the call fills; its value is read as ever."""
    view, _text = _view(_DISPLAY_IN_CALL)
    run = _run(view)
    reader = _reader(view)
    statement = _Statement(run.statements[0])
    assert reader.lines(run, statement, ":a") == []
    bound = reader.bound(run, statement, ":a")
    assert bound is not None and bound.values == ("done",)


_ALIASED_LIST = """\
def query(cur, flag, statuses, others):
    names, names_map = get_sql_IN_bind_variables(statuses, prefix=":stat")
    var_map = {":x": 1}
    chosen = names_map if flag else others
    var_map.update(chosen)
    cur.execute(f"SELECT 1 FROM t WHERE x=:x AND status IN ({names})", var_map)
"""


def test_an_in_list_placeholder_a_call_that_may_change_the_map_reaches_names_no_seed():
    """The update by an alias of the helper's map has keys the hand-in cannot say, so it is rule 6's stop on the map:
    the placeholder may be among what it writes, and the list's site is no seed there (the auditor's Q327 4)."""
    view, _text = _view(_ALIASED_LIST)
    run = _run(view)
    (helper,) = _named_calls(view, "get_sql_IN_bind_variables")
    made = view.statement_of(span_of(M, helper))
    lists = {":stat__in": Listed(span_of(M, helper.args[0]), made)}
    reader = _reader(view, in_lists=lambda at: lists)
    assert reader.lines(run, _Statement(run.statements[0]), ":stat__in") == []


_NO_CALLER = """\
def query(cur, command):
    var_map = {":command": command}
    cur.execute("SELECT 1 FROM t WHERE command=:command", var_map)
"""


def test_a_parameter_of_a_function_no_placed_call_reaches_is_not_known():
    """No call the records place reaches the function (called through a receiver of no known type): its parameter
    is not known -- an empty set would let another way's value stand for all (worker_module 164's KILL_WORKERS)."""
    view, _text = _view(_NO_CALLER)
    run = _run(view)
    reader = _reader(view, lambda def_: [])
    assert reader.bound(run, _Statement(run.statements[0]), ":command") is None
    assert reader.counts["no caller"] == 1


_LAUNCHED = """\
def work(cur, status):
    var_map = {":status": status}
    cur.execute("SELECT 1 FROM t WHERE status=:status", var_map)


def start(cur):
    work(cur, "A")
    Process(target=work, args=(cur, "B")).start()
"""


def test_a_launch_is_a_caller_and_another_handed_site_makes_the_parameter_not_known():
    """The auditor's Q331 4: a function reached by a call handing "A" and by ``Process(target=f, args=(cur, "B"))``
    holds both -- the launch bound as arguments_at reads one (spec v0.23); a handed site of another rule (a callback
    the receiver calls with what it likes) leaves the parameter not known."""
    from bamboo.codemap.core.callsites import Target

    view, _text = _view(_LAUNCHED)
    run = _run(view)
    (call,) = _named_calls(view, "work")
    (handed,) = [one for one in ast.walk(view.index.trees[M]) if isinstance(one, ast.keyword) and one.arg == "target"]
    sites = [SiteKey(span_of(M, call), "call"), SiteKey(span_of(M, handed.value), "handed")]
    statement = _Statement(run.statements[0])

    def reader_with(rule):
        targets = {sites[1]: Target(DefKey(M, "work"), rule=rule)}
        callers = _into(view, lambda def_: sites, lambda site, def_: targets.get(site))
        return BindReader(view, _reader(view).settle, callers, lambda at: {})

    launched = reader_with("python:launched").bound(run, statement, ":status")
    assert launched is not None and sorted(launched.values) == ["A", "B"]
    callback = reader_with("assume:outside-handed-callback")
    assert callback.bound(run, statement, ":status") is None and callback.counts["not a call"] == 1


def test_a_call_by_the_name_placed_nowhere_may_reach_the_function():
    """The auditor's Q331 3, today's Calls.missed: one placed call hands "A", and ``other.work(...)`` on a receiver
    of no known type is placed nowhere -- it may be a call to ``work``, so the parameter is not known.  A call placed
    outside the corpus is none."""
    from bamboo.codemap.core.callsites import CallSite, Closed, Outcome, Target

    view, _text = _view(_LAUNCHED)
    run = _run(view)
    (call,) = _named_calls(view, "work")
    placed = CallSite(SiteKey(span_of(M, call), "call"), DefKey(M, "start"),
                      (Outcome(targets=(Target(DefKey(M, "work")),)),), {"node": "Name", "id": "work"})  # fmt: skip

    def site(placing: str) -> CallSite:
        return CallSite(SiteKey(Span(M, 9, 4, 9, 20), "call"), DefKey(M, "start"), (Outcome(placing=placing),),
                        {"node": "Attribute", "attr": "work"})  # fmt: skip

    def missed(*records: CallSite) -> bool:
        return any(stop.startswith("missed:") for stop in Sites(records, unheld={}).callers_of(DefKey(M, "work")).stops)

    assert not missed(placed)
    assert not missed(placed, site("outside"))
    closed = CallSite(SiteKey(Span(M, 9, 4, 9, 20), "call"), DefKey(M, "start"),
                      (Outcome(closed=Closed("premise", "builtin_runs_no_corpus_code", "python:no-corpus-dunder")),),
                      {"node": "Attribute", "attr": "work"})  # fmt: skip
    assert not missed(placed, closed)  # a way a rule closes is no open way
    assert missed(placed, site("receiver-undeclared"))
    held = Sites([placed, site("receiver-undeclared")], unheld={})
    reader = BindReader(view, _reader(view).settle, held.callers_of, lambda at: {})
    assert reader.bound(run, _Statement(run.statements[0]), ":status") is None and reader.counts["missed"] == 1


def test_a_send_into_the_function_makes_the_parameter_not_known():
    """The shared parts' 2.1 (a (c1) of the switch): a call whose target's mode is ``request`` reaches the function
    over a send -- its values come from outside the process --, so it is no caller and the calls are not every one:
    the parameter is not known (today's bind reader bound it as a call)."""
    view, _text = _view(_LAUNCHED)
    run = _run(view)
    (call,) = _named_calls(view, "work")
    site = SiteKey(span_of(M, call), "call")
    sent = _into(view, lambda def_: [site], lambda one, def_: Target(def_, mode="request"))
    reader = BindReader(view, _reader(view).settle, sent, lambda at: {})
    assert reader.bound(run, _Statement(run.statements[0]), ":status") is None and reader.counts["request"] == 1
    assert _reader(view, lambda def_: [site]).bound(run, _Statement(run.statements[0]), ":status") is not None


def test_a_list_a_stop_calls_incomplete_makes_the_parameter_not_known():
    """The auditor's Q381 2: a stop the reader does not name (one 2.1 may add) still calls the list incomplete, so
    the parameter is not known though the list holds a call -- the reader fails closed on what 2.1 answers."""
    view, _text = _view(_LAUNCHED)
    run = _run(view)
    (call,) = _named_calls(view, "work")
    (caller,) = _into(view, lambda def_: [SiteKey(span_of(M, call), "call")])(DefKey(M, "work")).calls
    reader = BindReader(view, _reader(view).settle, lambda def_: Callers((caller,), False, ("other",)), lambda at: {})
    assert reader.bound(run, _Statement(run.statements[0]), ":status") is None and reader.counts["incomplete"] == 1
    whole = BindReader(view, _reader(view).settle, lambda def_: Callers((caller,), True, ()), lambda at: {})
    bound = whole.bound(run, _Statement(run.statements[0]), ":status")
    assert bound is not None and bound.values == ("A",)


_VIA_CLASS = """\
class Base:
    def m(self, label, status="d"):
        var_map = {":status": status}
        self.cur.execute("SELECT 1 FROM t WHERE status=:status", var_map)


class Child(Base):
    def go(self):
        Base.m(self, "X", "A")
"""


def test_a_call_read_off_its_class_binds_by_the_targets_via():
    """``Base.m(self, "X", "A")``: the target is read off its class (via ``class``), so the call's first argument goes
    to ``self``, "X" to ``label`` and "A" to ``status``.  Bound as an instance call it is one off -- ``label`` takes
    ``self`` and ``status`` takes "X" -- a wrong value, which the via closes (the auditor's Q332 2, Q333 1)."""
    from bamboo.codemap.core.callsites import Target

    view, _text = _view(_VIA_CLASS)
    run = _run(view)
    (call,) = [one for one in ast.walk(view.index.trees[M]) if isinstance(one, ast.Call)
               and isinstance(one.func, ast.Attribute) and one.func.attr == "m"]  # fmt: skip
    sites = [SiteKey(span_of(M, call), "call")]
    statement = _Statement(run.statements[0])

    def reader_via(via):
        target = Target(DefKey(M, "Base.m"), via=via)
        callers = _into(view, lambda def_: sites, lambda site, def_: target)
        return BindReader(view, _reader(view).settle, callers, lambda at: {})

    by_class = reader_via("class").bound(run, statement, ":status")
    by_instance = reader_via("instance").bound(run, statement, ":status")
    assert by_class is not None and by_class.values == ("A",)
    assert by_instance is not None and by_instance.values == ("X",)


_RETURNED_PARAMETER = """\
def pick(v):
    w = v
    return w


def pair(v):
    return v


def chosen(v="d"):
    return v


def spread(v):
    return v


def query(cur, many):
    first, other = pair(("done", 1))
    var_map = {":a": pick("x"), ":s": first, ":d": chosen(), ":p": spread(*many)}
    var_map[":b"] = pick("y")
    second, other = pair(("failed", 2))
    cur.execute("SELECT 1 FROM t WHERE a=:a AND b=:b AND s=:s AND d=:d AND p=:p", var_map)
"""


def _placed_reader(view: FlowView, names, shared: bool, target_of=None) -> BindReader:
    """A reader whose callees and callers are the calls by each of *names*, each placed at the definition of that
    name (by the target *target_of* names), with the shared parts (*shared*) or without them (today's reader)."""
    from bamboo.codemap.core.decisions import PointStandIns

    placed: dict[Span, list[DefKey]] = {}
    listed: dict[DefKey, list[SiteKey]] = {}
    for name in names:
        for one in _named_calls(view, name):
            site = SiteKey(span_of(M, one), "call")
            placed[site.span] = [DefKey(M, name)]
            listed.setdefault(DefKey(M, name), []).append(site)
    callers = _into(view, lambda def_: listed.get(def_, []), target_of)
    handed = Handed(view) if shared else None
    stand_ins = handed.points if handed is not None else PointStandIns(view)
    return BindReader(view, _reader(view).settle, callers, lambda at: {}, handed,
                      element=stand_ins.display_element, callees=lambda site: placed.get(site.span))  # fmt: skip


def _values(reader: BindReader, run: StatementRun, name: str):
    bound = reader.bound(run, _Statement(run.statements[0]), name)
    return None if bound is None else sorted(bound.values)


def test_a_callees_parameter_end_is_read_at_the_call():
    """The shared parts' 2.5 in the reader (R94's r4): where valuing a callee's return reaches one of its parameters
    -- directly or not (``w = v; return w``), or through the steps a target unpacking the call names --, that
    parameter is what this call hands it, not what every caller does: "x" at one call and "y" at the other, "done"
    of the first pair; a default that is a constant; a spread not known.  Without the shared parts the reader reads
    every caller's (today's), and takes no steps through a returned parameter."""
    view, _text = _view(_RETURNED_PARAMETER)
    run = _run(view)
    names = ("pick", "pair", "chosen", "spread")
    at_call = _placed_reader(view, names, shared=True)
    assert _values(at_call, run, ":a") == ["x"] and _values(at_call, run, ":b") == ["y"]
    assert _values(at_call, run, ":s") == ["done"]
    assert _values(at_call, run, ":d") == ["d"]
    assert _values(at_call, run, ":p") is None
    assert at_call.counts["at the call"] == 4
    union = _placed_reader(view, names, shared=False)
    assert _values(union, run, ":a") == ["x", "y"] and _values(union, run, ":b") == ["x", "y"]
    assert _values(union, run, ":s") is None


_GUARDED_RETURN = """\
def guarded(v):
    if v is None:
        return "none"
    return v


def query(cur):
    var_map = {":a": guarded(None), ":b": guarded("v")}
    cur.execute("SELECT 1 FROM t WHERE a=:a AND b=:b", var_map)
"""


def test_a_call_whose_constant_rules_the_read_out_hands_nothing_at_the_call():
    """The auditor's Q383: r1's rule at the read holds at the call -- ``guarded(None)`` never reaches ``return v``,
    so that return adds nothing and the call gets "none" only, not None; ``guarded("v")`` gets both returns.  The
    reader without the shared parts reads every caller's at each, with no rule either (no handed): None among them."""
    view, _text = _view(_GUARDED_RETURN)
    run = _run(view)
    at_call = _placed_reader(view, ["guarded"], shared=True)
    assert _values(at_call, run, ":a") == ["none"]
    assert _values(at_call, run, ":b") == ["none", "v"]
    assert at_call.counts["ruled-out at the call"] == 1 and at_call.counts["at the call"] == 1
    union = _placed_reader(view, ["guarded"], shared=False)
    assert _values(union, run, ":a") == _values(union, run, ":b") == ["None", "none", "v"]


_NESTED_RETURN = """\
def pick(v):
    return v


def outer(v):
    return pick(v)


def query(cur, own):
    var_map = {":a": outer("x"), ":b": outer("y"), ":c": pick(own)}
    cur.execute("SELECT 1 FROM t WHERE a=:a AND b=:b AND c=:c", var_map)


def caller(cur):
    query(cur, "z")
"""


def test_a_parameter_end_handed_on_is_read_at_each_call_out():
    """The auditor's Q383 1: ``outer(v)`` returns ``pick(v)`` -- a bind reads pick's parameter at the call in outer,
    then outer's at its own call (``call.outer``): "x" and "y", two reads at the call each; ``pick(own)`` reads the
    reader's own function's parameter after one read at the call, by r1 over its caller: "z"."""
    view, _text = _view(_NESTED_RETURN)
    run = _run(view)
    reader = _placed_reader(view, ["pick", "outer", "query"], shared=True)
    assert _values(reader, run, ":a") == ["x"] and _values(reader, run, ":b") == ["y"]
    assert reader.counts["at the call"] == 4
    assert _values(reader, run, ":c") == ["z"]
    assert reader.counts["at the call"] == 5 and reader.counts["parameter"] == 1


def test_a_call_that_is_none_of_the_callees_callers_reads_no_parameter_end():
    """The auditor's Q383 2: the call is placed at the callee, but its target's mode is request (a send), so
    Sites.callers_of holds no Caller for it: the parameter end is not known, counted "no caller at the call"."""
    view, _text = _view(_RETURNED_PARAMETER)
    run = _run(view)
    sent = _placed_reader(view, ["pick"], shared=True, target_of=lambda site, def_: Target(def_, mode="request"))
    assert _values(sent, run, ":a") is None
    assert sent.counts["no caller at the call"] == 1


_NESTED_GUARDED = """\
def pick(v):
    if v is None:
        return "none"
    return v


def outer(v):
    return pick(v)


def query(cur):
    var_map = {":a": outer(None), ":b": outer("v")}
    cur.execute("SELECT 1 FROM t WHERE a=:a AND b=:b", var_map)
"""


def test_a_guard_read_further_in_rules_out_the_outer_call_at_the_call():
    """The guards go on with a bare name at the call, as in _parameter: pick's ``return v`` is read at the call in
    outer, which hands outer's own ``v`` on -- no constant there --, and outer's call ``outer(None)`` then rules that
    read out along the chain (pick's call, outer's call): that return adds nothing, so the bind is "none" only, not
    None; ``outer("v")`` keeps both returns."""
    view, _text = _view(_NESTED_GUARDED)
    run = _run(view)
    reader = _placed_reader(view, ["pick", "outer"], shared=True)
    assert _values(reader, run, ":a") == ["none"]
    assert _values(reader, run, ":b") == ["none", "v"]
    assert reader.counts["ruled-out at the call"] == 1


_OTHER_TESTED = """\
def query(cur, flag, site):
    var_map = {":x": 1}
    if flag:
        var_map[":site"] = site
        cur.execute("SELECT 1 FROM t WHERE x=:x AND site=:site", var_map)


def caller(cur):
    query(cur, False, "a")
    query(cur, True, "b")
"""


def test_a_call_whose_constant_for_another_tested_parameter_rules_the_read_out_is_passed_over():
    """The measure step (the auditor's Q407): the rule-out asks with the parameters the read's place tests, not the
    read's own alone -- ``query(cur, False, "a")`` never runs ``var_map[":site"] = site`` under ``if flag:``, so its
    "a" is not among the bind's values (today's values.handed, asking with ``site`` alone, kept it)."""

    view, _text = _view(_OTHER_TESTED)
    run = _run(view)
    sites = [SiteKey(span_of(M, one), "call") for one in _named_calls(view, "query")]
    reader = BindReader(
        view, _reader(view).settle, _into(view, lambda def_: sites), lambda at: {}, Handed(view)
    )
    bound = reader.bound(run, _Statement(run.statements[0]), ":site")
    assert bound is not None and bound.values == ("b",)
    assert reader.counts["ruled-out call"] == 1


_NONLOCAL_MAP = """\
def query(cur):
    var_map = {}
    var_map[":status"] = "running"
    def reset():
        nonlocal var_map
        var_map = {":status": "x"}
    reset()
    cur.execute("SELECT 1 FROM t WHERE status=:status", var_map)
"""


def test_the_scope_stop_is_no_seed_and_may_change_the_map():
    """Step 5a-3 (R620): a chain key under a local a nested scope rebinds by nonlocal holds its writes beside the scope
    stop; the stop is read as rule 6's call-may-change -- no write line of its own, and the map may change."""
    view, _text = _view(_NONLOCAL_MAP)
    run = _run(view)
    statement = _Statement(run.statements[0])
    reader = _reader(view)
    assert reader.lines(run, statement, ":status") == [3]
    assert reader._map_may_change(run, statement)


# --- R699: a runner call the reading cannot read is still a run (corpus_runs), marked, not dropped ---------------

_SPEC_COLUMNS = '''\
from typing import Any


class FileSpec:
    _attributes = ("taskID", "datasetID", "fileID", "lfn", "status", "PandaID", "attemptNr")
    _seqAttrMap = {"fileID": "SEQ.nextval"}

    @classmethod
    def columnNames(cls, useSeq: bool = False, defaultVales: dict[str, Any] | None = None,
                    skipDefaultAttr: bool = False) -> str:
        if defaultVales is None:
            defaultVales = {}
        ret = ""
        for attr in cls._attributes:
            if skipDefaultAttr and (attr in cls._seqAttrMap or attr in defaultVales):
                continue
            if ret != "":
                ret += ","
            if useSeq and attr in cls._seqAttrMap:
                ret += f"{cls._seqAttrMap[attr]}"
                continue
            if attr in defaultVales:
                arg = defaultVales[attr]
                if arg is None:
                    ret += "NULL"
                elif isinstance(arg, str):
                    ret += f"'{arg}'"
                else:
                    ret += f"{arg}"
                continue
            ret += attr
        return ret
'''

_COPIES = '''\
import json
from typing import Any
from pkg.spec import FileSpec

SCHEMA = "S"


def joined(cur, random):
    defaults: dict[str, Any] = {}
    defaults["status"] = "ready"
    defaults["PandaID"] = None
    defaults["attemptNr"] = 0
    sql = (
        f"INSERT INTO {SCHEMA}.CONTENTS ({FileSpec.columnNames()}) "
        f"SELECT {FileSpec.columnNames(useSeq=True, defaultVales=defaults)} FROM ( "
        f"SELECT {FileSpec.columnNames(defaultVales=defaults, skipDefaultAttr=True)} "
        f"FROM {SCHEMA}.CONTENTS WHERE taskID=:taskID "
    )
    if not random:
        sql += "ORDER BY fileID) t "
    else:
        sql += "ORDER BY DBMS_RANDOM.value) t "
    cur.execute(sql, {":taskID": 1})


def one_of_two(cur, flag):
    defaults: dict[str, Any] = {}
    defaults["status"] = "ready"
    if flag:
        sql = (
            f"INSERT INTO {SCHEMA}.CONTENTS ({FileSpec.columnNames()}) "
            f"SELECT {FileSpec.columnNames(useSeq=True, defaultVales=defaults)} FROM {SCHEMA}.OTHER "
        )
    else:
        sql = "UPDATE S.DATASETS SET nFiles=:n WHERE taskID=:taskID"
    cur.execute(sql, {":taskID": 1})


def renderable(cur):
    sql = (
        f"INSERT INTO {SCHEMA}.CONTENTS (taskID,lfn) "
        f"SELECT taskID,lfn FROM {SCHEMA}.OTHER WHERE taskID=:taskID "
    )
    cur.execute(sql, {":taskID": 1})


def dead(cur):
    dry_run = False
    if dry_run:
        cur.execute("SELECT 1 FROM dual")


def inline(cur):
    defaults: dict[str, Any] = {}
    defaults["status"] = "ready"
    defaults["PandaID"] = None
    defaults["attemptNr"] = 0
    cur.execute(
        f"INSERT INTO {SCHEMA}.CONTENTS ({FileSpec.columnNames()}) "
        f"SELECT {FileSpec.columnNames(useSeq=True, defaultVales=defaults)} FROM ( "
        f"SELECT {FileSpec.columnNames(defaultVales=defaults, skipDefaultAttr=True)} "
        f"FROM {SCHEMA}.CONTENTS WHERE taskID=:taskID) t",
        {":taskID": 1},
    )


def looped(cur, items):
    defaults: dict[str, Any] = {}
    defaults["status"] = "ready"
    defaults["PandaID"] = None
    defaults["attemptNr"] = 0
    sql = "UPDATE S.DATASETS SET nFiles=:n WHERE taskID=:taskID"
    for item in items:
        cur.execute(sql, {":taskID": item})
        sql = (
            f"INSERT INTO {SCHEMA}.CONTENTS ({FileSpec.columnNames()}) "
            f"SELECT {FileSpec.columnNames(useSeq=True, defaultVales=defaults)} FROM ( "
            f"SELECT {FileSpec.columnNames(defaultVales=defaults, skipDefaultAttr=True)} "
            f"FROM {SCHEMA}.CONTENTS WHERE taskID=:taskID) t"
        )


def part5(flag):
    if flag == 0:
        return "c0"
    if flag == 1:
        return "c1"
    if flag == 2:
        return "c2"
    if flag == 3:
        return "c3"
    if flag == 4:
        return "c4"
    return "cz"


def part8(flag):
    if flag == 0:
        return "c0"
    if flag == 1:
        return "c1"
    if flag == 2:
        return "c2"
    if flag == 3:
        return "c3"
    if flag == 4:
        return "c4"
    if flag == 5:
        return "c5"
    if flag == 6:
        return "c6"
    if flag == 7:
        return "c7"
    return "cz"


def cheap_every(cur, x, y, z):
    sql = f"INSERT INTO S.T (a,b,c) SELECT {part5(x)},{part5(y)},{part5(z)} FROM S.U"
    cur.execute(sql)


def cheap_cover(cur, x, y, z):
    sql = f"INSERT INTO S.T (a,b,c) SELECT {part8(x)},{part8(y)},{part8(z)} FROM S.U"
    cur.execute(sql)


def answer(cur, statement):
    cur.execute(statement.sql, {})


def bulk(cur, extracted_sqls):
    for target_key in extracted_sqls:
        sql = extracted_sqls[target_key]["sql"]
        cur.executemany(sql, extracted_sqls[target_key]["vars"])


def queued(cur, tmp_data):
    comment = " /* queued */"
    sql, var_map = json.loads(tmp_data)
    cur.execute(sql + comment, var_map)


class WrappedCursor:
    def execute(self, sql, varDict=None):
        return self.cur.execute(sql, varDict)
'''


def _copies(tmp_path):
    from types import SimpleNamespace

    from bamboo.codemap.core import calls as calls_mod
    from tests.codemap_roots import fixture_roots

    root = tmp_path / "pkg"
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "spec.py").write_text(_SPEC_COLUMNS)
    (root / "copies.py").write_text(_COPIES)
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": root}), {}))
    modules = [SimpleNamespace(rel_path=module.path, tree=tree) for module, tree in calls.index.trees.items()]
    return calls, modules


def _run_lines(calls, modules) -> dict[str, list[int]]:
    from bamboo.codemap.panda import sql
    from bamboo.codemap.panda.sqlruns import corpus_runs

    found: dict[str, list[int]] = {}
    with sql.across_calls(calls):
        for func, call, _module in corpus_runs(modules, calls.index, sql.executions):
            found.setdefault(func.name, []).append(call.lineno)
    return found


def test_a_call_whose_reading_overflows_is_still_a_run_and_says_why(tmp_path):
    """R699 (ii) + (i): read across calls, the one-JoinedStr copy (three columnNames parts) overflows the reading's
    product cap.  The call's Skip says so (SKIP_OVERFLOW, not "no statement reaches"), and corpus_runs still yields
    it, so the statement records have a run there (the texts reader reads it, or marks it incomplete) -- before the
    fix it was dropped with no run and no mark (j's duplicateFilesForReuse_JEDI copy)."""
    from bamboo.codemap.panda import sql

    calls, modules = _copies(tmp_path)
    tree = next(module.tree for module in modules if module.rel_path.endswith("copies.py"))
    joined = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "joined")
    skipped: list = []
    with sql.across_calls(calls):
        assert sql.executions(joined, skipped) == []
    assert [(one.reason, one.detail.startswith("sql:")) for one in skipped] == [(sql.SKIP_OVERFLOW, True)]
    lines = _run_lines(calls, modules)
    assert lines.get("joined") == [joined.body[-1].lineno]


def test_a_text_written_into_the_call_that_overflows_says_so_and_is_a_run(tmp_path):
    """Written into the call, the text overflows at the call itself, the line reached: it read as "does not render"
    (SKIP_UNRENDERED) and was no run; now the Skip says the cap, and the call is a run."""
    from bamboo.codemap.panda import sql

    calls, modules = _copies(tmp_path)
    tree = next(module.tree for module in modules if module.rel_path.endswith("copies.py"))
    inline = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "inline")
    skipped: list = []
    with sql.across_calls(calls):
        assert sql.executions(inline, skipped) == []
    assert [one.reason for one in skipped] == [sql.SKIP_OVERFLOW]
    assert _run_lines(calls, modules).get("inline") == [inline.body[-1].lineno]


def test_a_text_drawn_before_the_cap_says_the_call_may_run_others(tmp_path):
    """R703 3: in a loop, the first pass runs the plain UPDATE and a later one rebinds the name to the copy's text,
    past the cap.  The UPDATE is drawn -- before, as every text the call runs, with no stop -- and now carries
    DRAWN_PAST_CAP, which the stops list and a read site's ``unresolved`` (gates: partial) read."""
    from bamboo.codemap.panda import sql

    calls, modules = _copies(tmp_path)
    tree = next(module.tree for module in modules if module.rel_path.endswith("copies.py"))
    looped = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "looped")
    skipped: list = []
    with sql.across_calls(calls):
        runs = sql.executions(looped, skipped)
    assert skipped == []
    assert [run.sql.split()[0] for run in runs] == ["UPDATE"]
    assert [(stop.source, stop.reason) for stop in runs[0].unresolved] == [("sql", sql.DRAWN_PAST_CAP)]


def _records_of(tmp_path, name: str) -> tuple[list, list]:
    """The statement records of *name*'s calls as the build makes them: corpus_runs, then statement_records over the
    texts reader (renderedtexts.TextsReader on the fixture's call sites), read across calls."""
    from bamboo.codemap.core import view
    from bamboo.codemap.core.callsites import Builder
    from bamboo.codemap.panda import renderedtexts, sql
    from bamboo.codemap.panda.sqlruns import corpus_runs, statement_records

    calls, modules = _copies(tmp_path)
    sites = view.Sites(Builder(calls, calls.index).build(), calls.index, unheld={})
    flow = FlowView(calls.index)
    reader = renderedtexts.TextsReader(flow, sites)
    tree = next(module.tree for module in modules if module.rel_path.endswith("copies.py"))
    func = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    skipped: list = []
    with sql.across_calls(calls):
        sql.executions(func, skipped)
        picked = [one for one in corpus_runs(modules, calls.index, sql.executions) if one[0] is func]
        _statements, records, _counts = statement_records(flow, iter(picked), reader.records_texts, lambda col: None,
                                                           lambda col: None)  # fmt: skip
    return skipped, records


def test_an_overflowed_call_the_texts_reader_reads_whole_is_a_complete_run(tmp_path):
    """R703 1: what statement_records makes of a call skipped past the cap is the texts reader's answer.  Three parts
    of six texts each: past sqleval's cap (a Skip, SKIP_OVERFLOW), within the renderings' (EVERY_CAP): every text,
    complete -- no "incomplete" label where the reader has them all.  Before the fix: no record."""
    from bamboo.codemap.panda import sql

    skipped, records = _records_of(tmp_path, "cheap_every")
    assert [one.reason for one in skipped] == [sql.SKIP_OVERFLOW]
    assert [(run.complete, run.source, len(run.statements)) for run in records] == [(True, "rendered", 216)]


def test_an_overflowed_call_past_set_bound_is_a_covering_run(tmp_path):
    """R703 1: nine texts a part is past the renderings' cap too: the cover's texts, never complete.  Before the fix:
    no record.  (The copy took this road until M2 step 1: the column-method census now answers its columnNames parts,
    see test_the_copy_reads_whole_once_the_census_answers_its_column_lists.)"""
    from bamboo.codemap.panda import sql

    skipped, records = _records_of(tmp_path, "cheap_cover")
    assert [one.reason for one in skipped] == [sql.SKIP_OVERFLOW]
    assert [(run.complete, run.source, len(run.statements)) for run in records] == [(False, "rendered covering", 9)]


@pytest.mark.parametrize(
    "name, reason",
    [
        ("answer", "SKIP_UNRENDERED"),  # db_read_handlers.answer 289: the queued statement's object
        ("bulk", "SKIP_UNREAD_NAME"),  # bulk_insert_new_jobs 3732 / j 3739: a mapping's item
        ("queued", "SKIP_UNREAD_NAME"),  # async_update_datasets 3483 / j 3329: a loaded JSON's
    ],
)
def test_a_call_running_a_text_held_in_data_is_an_incomplete_run_with_no_statement(tmp_path, name, reason):
    """R703: the texts reader draws such a text as holes only (``{}``); statement_records keeps the run, short of every
    text, with no statement -- not a statement of no table in a run said complete."""
    from bamboo.codemap.panda import sql

    skipped, records = _records_of(tmp_path, name)
    assert [one.reason for one in skipped] == [getattr(sql, reason)]
    assert [(run.complete, run.source, len(run.statements)) for run in records] == [(False, "rendered incomplete", 0)]


def test_the_copy_reads_whole_once_the_census_answers_its_column_lists(tmp_path):
    """M2 step 1 (step 0 folded in): the fixture's columnNames body is JediFileSpec's, which the census knows, so its
    three parts come from the class's constants rather than a walk of the body: the copy is every text (its `if
    random` gives two), at once.  Before: past set-bound, a cover of 33 texts in 78-200 s (225-250 s a build on the
    pins).  The INSERT's columns are the class's; the SELECT's places are holes, defaultVales being a name."""
    import time

    from bamboo.codemap.panda import sql

    start = time.monotonic()
    skipped, records = _records_of(tmp_path, "joined")
    assert time.monotonic() - start < 30
    assert [one.reason for one in skipped] == [sql.SKIP_OVERFLOW]
    assert [(run.complete, run.source, len(run.statements)) for run in records] == [(True, "rendered", 2)]


def test_a_call_lost_with_its_other_text_is_still_a_run(tmp_path):
    """The overflow takes the call's whole reading, the plain UPDATE of the other branch too: the call is a run."""
    calls, modules = _copies(tmp_path)
    tree = next(module.tree for module in modules if module.rel_path.endswith("copies.py"))
    one_of_two = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "one_of_two")
    assert _run_lines(calls, modules).get("one_of_two") == [one_of_two.body[-1].lineno]


def test_a_readable_call_and_a_dead_one_are_as_before(tmp_path):
    """Controls: a JoinedStr whose parts are all readable is one run, read as before; a call under `if dry_run` with
    dry_run False is reached by no statement (SKIP_UNREACHED) and is no run -- not a call the reading could not read."""
    calls, modules = _copies(tmp_path)
    lines = _run_lines(calls, modules)
    assert len(lines.get("renderable", [])) == 1
    assert "dead" not in lines


def test_a_forwarder_is_no_run_here_as_before(tmp_path):
    """A runner handing on its callers' statement (SKIP_CALLERS) runs no text of its own: corpus_runs yields nothing
    there, before the fix and after."""
    from bamboo.codemap.panda import sql

    calls, modules = _copies(tmp_path)
    tree = next(module.tree for module in modules if module.rel_path.endswith("copies.py"))
    execute = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "execute")
    skipped: list = []
    with sql.across_calls(calls):
        assert sql.executions(execute, skipped) == []
    assert [(one.reason, one.detail) for one in skipped] == [(sql.SKIP_CALLERS, "sql")]
    assert "execute" not in _run_lines(calls, modules)


def test_unread_reasons_are_the_ones_whose_text_no_reading_has():
    """The reasons corpus_runs turns into runs: the text runs here and no reading has it.  A forwarder's (the text is
    its callers') and a statement handed in are read where the callers run them; an unreached call runs nothing."""
    from bamboo.codemap.panda import sql

    assert sql.SKIP_UNREAD == frozenset({sql.SKIP_OVERFLOW, sql.SKIP_UNREAD_NAME, sql.SKIP_UNRENDERED, sql.SKIP_UNBOUND})
    assert not {sql.SKIP_CALLERS, sql.SKIP_HANDED_IN, sql.SKIP_UNREACHED} & sql.SKIP_UNREAD
    assert sql.SKIP_OVERFLOW in sql.SKIP_REASONS
