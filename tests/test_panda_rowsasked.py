"""The columns by which every run of a statement asks for its rows (panda.rowsasked; the querier's 3.15.142)."""

import ast
import textwrap
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Optional

import pytest

import bamboo.codemap.panda  # noqa: F401  -- sets the SQL dialect, as the build does
from bamboo.codemap.core import census
from bamboo.codemap.core.callsites import CallSite, Closed, Outcome, Target
from bamboo.codemap.core.corpus import read_modules, span_of
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import Module, SiteKey
from bamboo.codemap.core.view import Sites
from bamboo.codemap.panda import rowsasked as RA
from bamboo.codemap.panda.dispatch import MCP_STOP
from bamboo.codemap.panda.renderedtexts import TextsReader
from bamboo.codemap.panda.sqlruns import run_json, statement_records
from bamboo.codemap.panda.tagvalues import Origins
from bamboo.codemap.panda.view import AskedRows, RowsAsked
from bamboo.codemap.sql.statement import Deferred, statement_json
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")
STAYS, STAMPED = (("filled-part-stays-in-place", "assumed"), ("schema-is-stamped-ddl", "assumed"))
SEEN = ("callers-seen", None)  # what a list of callers rests on; no census is recorded here
TABLES = [SimpleNamespace(name="tasks", key=["taskid"], identity=["taskid"], family=""),
          SimpleNamespace(name="files", key=["fileid", "taskid"], identity=["fileid", "taskid"], family=""),
          SimpleNamespace(name="jobs", key=["jobid", "modified"], identity=["jobid"], family="jobs"),
          SimpleNamespace(name="loose", key=[], identity=["looseid"], family="")]  # fmt: skip


def _read(source: str, stops: Optional[dict[str, tuple[str, ...]]] = None, complete: bool = True,
          closed: tuple[str, ...] = (), status: Optional[dict[str, str]] = None, seen: Optional[str] = None,
          tagged: bool = False          ) -> tuple[AskedRows, list[SiteKey]]:  # fmt: skip
    """The answers over *source* as the build renders its statements, and the ``cur.execute`` calls by place.  A call
    ``x.name(..)`` or ``name(..)`` of a def of the source runs it; *stops*, by a def's name, leave its callers' list
    open, less those that a premise of *status* drops; a call ``other.name(..)`` of one spelled so is *closed* by those
    rules, and ``either.name(..)`` may run P's or the Buffer's.  *seen*: the census's verdict of callers-seen.
    *tagged*: a value handed into a def is asked whether it can only be a comment."""
    text = textwrap.dedent(source)
    view = FlowView(read_modules([(M, text.encode())]))
    known = {key.qualname.rsplit(".", 1)[-1]: key for key, one in view.index.records.items() if one.kind == "function"}
    sites, runs = [], []
    for scope, record in view.index.records.items():
        for node in ast.walk(view.node_of(scope)) if record.kind == "function" else ():
            if not isinstance(node, ast.Call):
                continue
            said, name = ast.unparse(node.func), ast.unparse(node.func).rsplit(".", 1)[-1]
            callee = {"node": "Attribute", "attr": name} if isinstance(node.func, ast.Attribute) else {
                "node": "Name", "id": name}  # fmt: skip
            ways = (Outcome(targets=(Target(known[name]),)),) if name in known else tuple(
                Outcome(closed=Closed("premise", "builtin_runs_no_corpus_code", "x")) for _one in (1,))  # fmt: skip
            if said.startswith("either."):
                ways = tuple(Outcome(targets=(Target(known[one]),)) for one in ("update", "update_on"))
            if said.startswith("other."):
                ways = tuple(Outcome(closed=Closed("assumption", one, "x")) for one in closed)
            sites.append(CallSite(SiteKey(span_of(M, node), "call"), scope, ways, callee))
            if said == "cur.execute":
                runs.append((view.node_of(scope), node, M))
    held = Sites(sites, view.index, unheld={})
    held.premise_status = status or {}
    held.unnamed = {known[name]: why for name, why in (stops or {}).items()}
    reader = TextsReader(view, held, origins=Origins(view, held, lambda cls: (cls,)) if tagged else None)

    def texts_at(func: Any, call: Any, module: Module) -> tuple[list[Any], bool, str]:
        built, whole, _why = reader.texts_at(func, call, module)
        return built, whole and complete, "rendered"

    statements, records, _counts = statement_records(view, runs, texts_at, lambda column: None, lambda column: None)
    fragment = SimpleNamespace(statements=[statement_json(one) for one in statements],
                               statement_runs=[run_json(one) for one in records], tables=TABLES)  # fmt: skip
    if seen is not None:
        name = census.UNHELD_REFERENCES
        stamp = census.CensusStamp(name, census.OVER[name], (), census.BOUNDARIES[name], 0, (),
                                   premises=(census.Verdict(census.CALLERS_SEEN, seen),))  # fmt: skip
        fragment.censuses = [census.census_json(stamp)]
    return AskedRows.of_fragment(fragment, held), sorted((one.site for one in records), key=lambda one: one.span.line)


LOOP = """\
for key, value in criteria.items():
    name = f":cr_{key}"
    sql += f"{key}={name} AND "
    binds[name] = value
"""
FLAGGED = """\
more = False
for key, value in criteria.items():
    name = f":cr_{key}"
    if more:
        sql += " AND"
    else:
        more = True
    sql += f" {key}={name}"
    binds[name] = value
"""
ONE = 'p.update(spec, {"taskID": 1})'


def _asked(loop: str = LOOP, calls: str = ONE, before: str = "", after: str = "sql = sql[:-4]", where: str = "WHERE ",
           table: str = "tasks", last: str = "", more: str = "", **given: Any) -> RowsAsked:  # fmt: skip
    """What ``update`` asks: updateTask_JEDI's shape, its loop, what stands before and after it, and its callers."""
    body = "\n".join((f'sql = "{where}"', before, "binds = {}", loop, after))
    source = "\n".join((
        "class P:", "    def update(self, spec, criteria, old=None):", textwrap.indent(body, " " * 8),
        f'        head = f"UPDATE {{schema}}.{table} SET {{spec.changes()}} "',
        "        cur.execute(head + sql, binds)", textwrap.indent(textwrap.dedent(last), " " * 8),
        "def callers(p, spec, given, other, **named):", textwrap.indent(textwrap.dedent(calls), "    "),
        textwrap.dedent(more)))  # fmt: skip
    answers, runs = _read(source, **given)
    return answers.of(runs[-1])


def _said(asked: RowsAsked) -> tuple[list[tuple[str, str]], bool, Optional[bool], str]:
    return [(column.column, bind) for column, bind in asked.columns], asked.identity, asked.unique, asked.why


ID = ("taskid", ":cr_taskID")


@pytest.mark.parametrize(("calls", "columns"), [
    (ONE, [ID]), ('p.update(spec, criteria={"taskID": given}, old=[1])', [ID]),
    ('p.update(spec, {"taskID": 1, "status": "x"})', [("status", ":cr_status"), ID]),
    # what every call asks
    ('p.update(spec, {"taskID": 1, "status": "x"})\np.update(spec, {"lockedBy": 1, "taskID": 1})', [ID]),
])  # fmt: skip
@pytest.mark.parametrize(("loop", "after"), [
    (LOOP, "sql = sql[:-4]"), (FLAGGED, ""),
    ('for key in criteria:\n    sql += key + "=:cr_" + key + " AND "\n    binds[key] = criteria[key]\n',
     "sql = sql[:-4]"),
    ('for key in criteria.keys():\n    sql += f"{key}=:cr_{key} AND "\n', 'sql += "x=:x"'),
])  # fmt: skip
def test_a_where_made_of_a_dict_s_keys(loop: str, after: str, calls: str, columns: list) -> None:
    asked = _asked(loop, calls, after=after)
    if after.startswith("sql +="):
        columns = sorted([*columns, ("x", ":x")])
    assert _said(asked) == (columns, True, True, "") and asked.whole
    assert asked.premises == (SEEN, STAYS, STAMPED) and len(asked.calls) == calls.count("p.update(")


@pytest.mark.parametrize("calls", [
    'p.update(spec, {"status": "x"})', ONE + '\np.update(spec, {"status": "x"})', ONE + "\np.update(spec, {})",
])  # fmt: skip
def test_a_call_without_the_id_leaves_it_out(calls: str) -> None:
    columns, identity, unique, why = _said(_asked(calls=calls))
    assert ID not in columns and (identity, unique, why) == (False, None, "")


@pytest.mark.parametrize(("given", "why"), [
    # a call hands something else
    ({"calls": ONE + "\np.update(spec, given)"}, RA.CALLERS), ({"calls": "p.update(spec, dict(taskID=1))"}, RA.KEYS),
    ({"calls": 'p.update(spec, {given: 1})'}, RA.KEYS), ({"calls": 'p.update(spec, {"taskID": 1, given: 2})'}, RA.KEYS),
    ({"calls": 'p.update(spec, {"taskID": 1, **given})'}, RA.KEYS), ({"calls": "p.update(spec, {1: 1})"}, RA.KEYS),
    ({"calls": "p.update(spec, *given)"}, RA.KEYS), ({"calls": "p.update(spec, **named)"}, RA.KEYS),
    ({"calls": 'held = {"taskID": 1}\nheld["status"] = 2\np.update(spec, held)'}, RA.KEYS),
    ({"calls": 'p.update(spec, given or {"taskID": 1})'}, RA.KEYS),
    # a caller may be missing
    ({"stops": {"update": ("implicit:called by name at a.py:1",)}}, RA.CALLERS), ({"calls": "pass"}, RA.CALLERS),
    # the def changes the dict, hands it on, or binds its name again
    *(({"before": before}, RA.CHANGED) for before in (
        'criteria["status"] = 1', "criteria.update(old)", "criteria.pop(old)", "del criteria[old]", "keep(criteria)",
        "criteria = dict(criteria)", "held = criteria", "held = criteria or old", "held = [criteria]", "locals()",
        "criteria |= old", "old.append(criteria)", "spec.criteria = criteria", "old = lambda: criteria",
        "criteria == old", "def g():\n    return criteria", "with old as criteria:\n    pass",
        "def criteria():\n    pass", "match old:\n    case criteria:\n        pass", "import criteria")),
    ({"last": "criteria.clear()"}, RA.CHANGED), ({"last": "return criteria"}, RA.CHANGED),
    # the rest of the text
    ({"before": 'sql = f"WHERE {old} AND "'}, RA.FILLED), ({"after": "sql += old"}, RA.FILLED),
    ({"before": "global key"}, RA.LOOP), ({"loop": "for key in criteria:\n    sql += key\n", "after": ""}, RA.FILLED),
    ({"before": 'pre = ":cr_"', "loop": LOOP.replace('f":cr_{key}"', "pre + key")}, RA.FILLED),
    ({"before": 'held = {"taskID": 1}', "loop": LOOP.replace("criteria", "held")}, RA.FILLED),
    ({"complete": False}, RA.TEXTS),
])  # fmt: skip
def test_what_leaves_it_open(given: dict, why: str) -> None:
    asked = _asked(**given)
    assert asked == RowsAsked(why=why, place=asked.place) and asked.place and not asked.whole
    assert (asked.columns, asked.identity, asked.unique) == ((), False, None)  # to a reader who does not ask whole


@pytest.mark.parametrize(("change", "why"), [
    # what the loop writes is no list of terms joined by AND, or not that of every key
    ((" AND ", " OR "), RA.FILLED), (("{key}={name}", "{key}<>{name}"), RA.LOOP), ((" AND ", ", "), RA.FILLED),
    (("{key}={name}", "{key}={name} OR {key} IS NULL"), RA.LOOP),
    (('f"{key}={name} AND "', 'key + spec.sign + name + " AND "'), RA.LOOP),
    (("{key}={name} AND", "({key}={name}) AND"), RA.LOOP), (("{key}=", "{value}="), RA.LOOP),
    (('f":cr_{key}"', 'f":cr_{key!r}"'), RA.LOOP), (("{key}=", "{key.lower()}="), RA.LOOP),
    (("    sql +=", "    if value is not None:\n        sql +="), RA.LOOP),
    (("    sql +=", "    if spec.has(key):\n        sql +="), RA.LOOP),
    (("    sql +=", "    if spec.has(key):\n        break\n    sql +="), RA.LOOP),
    (("    sql +=", "    key = spec.name(key)\n    sql +="), RA.LOOP),
    (("    sql +=", "    if (seen := spec.name(key)):\n        pass\n    sql +="), RA.LOOP),
    (("    sql +=", "    if seen(yielded := key):\n        pass\n    sql +="), RA.LOOP),
    (("    sql +=", "    for one in spec:\n        key = one\n    sql +="), RA.LOOP),
    (("    sql +=", "    with spec as key:\n        pass\n    sql +="), RA.LOOP),
    (("    sql +=", "    def g():\n        nonlocal key\n    sql +="), RA.LOOP),
    (("    binds", "    sql = sql.strip()\n    binds"), RA.FILLED), (("    binds", "    sql *= 2\n    binds"), RA.LOOP),
    # not over the dict's keys
    ((".items()", ".items(1)"), RA.FILLED), (("key, value in criteria.items()", "key in criteria.values()"), RA.FILLED),
    (("criteria.items()", "sorted(criteria.items())"), RA.FILLED), (("criteria.items()", "spec.items()"), RA.CHANGED),
    (("key, value in criteria.items()", "(key, one), value in criteria.items()"), RA.FILLED),
    (("key, value in criteria.items()", "key in criteria.items()"), RA.FILLED),
])  # fmt: skip
def test_a_loop_that_writes_something_else(change: tuple[str, str], why: str) -> None:
    assert LOOP.count(change[0]) == 1
    assert _asked(LOOP.replace(*change)).why == why


@pytest.mark.parametrize(("where", "after", "columns"), [
    ("WHERE ", "x=:x", [ID, ("x", ":x")]), ("WHERE x=:x AND ", "y>:y", [ID, ("x", ":x")]),
    ("WHERE ", "(x=:x OR y=:y)", [ID]),
    ("WHERE (x=:x OR y=:y) AND ", "NOT x=:x", [ID]), ("WHERE (", "x=:x) AND y=:y", [ID, ("x", ":x"), ("y", ":y")]),
    ("WHERE ", "n IN (SELECT n FROM ATLAS.files WHERE status=:s)", [ID]),
    # AND binds tighter than OR, and a NOT takes the first term or all
    ("WHERE ", "x=:x OR y=:y", []), ("WHERE x=:x OR ", "y=:y", []), ("WHERE (x=:x OR ", "y=:y)", []),
    ("WHERE NOT ", "x=:x", [("x", ":x")]), ("WHERE NOT (", "x=:x)", []), ("WHERE ", "NOT x=:x OR y=:y", []),
    ("WHERE x IN (SELECT x FROM ATLAS.files WHERE ", "y=:y)", []), ("WHERE x BETWEEN :a AND ", "x=:x", [("x", ":x")]),
])  # fmt: skip
def test_the_loop_s_terms_stand_where_the_text_puts_them(where: str, after: str, columns: list) -> None:
    asked = _asked(where=where, after=f'sql += "{after}"')
    assert _said(asked)[0] == columns and asked.whole and asked.identity is (ID in columns)


def test_a_part_repeated_before_the_where_is_no_term() -> None:
    """bindUpdateChangesExpression's columns, one a turn."""
    asked = _asked(before="sets = ''\nfor one in spec:\n    sets += f'{one}=:{one},'", last="""
        cur.execute(f"UPDATE tasks SET {sets} a=:a " + sql, binds)""")
    assert _said(asked) == ([ID], True, True, "") and asked.premises == (SEEN, STAYS, STAMPED)


def test_what_else_the_loop_does_changes_nothing() -> None:
    more = "    count += 1\n    self.count += 1\n    spec.note(key, value)\n    shown[key]: int = value\n    pass\n"
    assert _said(_asked(LOOP + more, before="count, shown = 0, {}")) == ([ID], True, True, "")


def test_what_a_loop_asks_is_read_off_what_it_writes() -> None:
    """One column for every key, and a key the loop may leave out: a text without it asks for nothing."""
    assert _said(_asked(LOOP.replace("{key}=", "x="))) == ([("x", ":cr_taskID")], False, None, "")
    for ended in ("continue", "break"):
        left = LOOP.replace("    sql", f'    if key == "status":\n        {ended}\n    sql')
        assert not _asked(left, 'p.update(spec, {"taskID": 1, "status": "x"})').columns


def test_a_text_cut_into_its_terms_says_nothing() -> None:
    assert _asked(after="sql = sql[:-6]").why and _asked(after="sql = sql[:-5]").identity


@pytest.mark.parametrize(("body", "why"), [
    ("try:\n{loop}\n{run}\nexcept Exception:\n    return", ""), ("with old:\n{loop}\n{run}", ""),
    ("try:\n{loop}\nexcept Exception:\n    return\nelse:\n{run}", ""),
    # a raise out of the loop may lead to the run, with half of the text
    ("try:\n{loop}\nexcept Exception:\n    pass\n{run0}", RA.LOOP), ("with old:\n{loop}\n{run0}", RA.LOOP),
    ("try:\n{loop}\nfinally:\n{run}", RA.LOOP),
])  # fmt: skip
def test_the_run_stands_where_the_loop_is_done(body: str, why: str) -> None:
    loop, run = LOOP.rstrip("\n"), 'cur.execute(f"UPDATE tasks SET a=:a {sql}", binds)'
    said = body.format(loop=textwrap.indent(loop, "    "), run=textwrap.indent(f"sql = sql[:-4]\n{run}", "    "),
                       run0=f"sql = sql[:-4]\n{run}")  # fmt: skip
    source = "class P:\n    def update(self, spec, criteria, old=None):\n        sql = 'WHERE '\n        binds = {}\n" \
        + textwrap.indent(said, " " * 8) + f"\ndef callers(p, spec):\n    {ONE}\n"  # fmt: skip
    answers, runs = _read(source)
    assert answers.of(runs[-1]).why == why


def _loop(answers: AskedRows) -> RA._Loop:
    """The loop over ``d`` of the first def, writing ``sql`` by ``k``."""
    assert answers.sites.index is not None
    func = answers.sites.index.trees[M].body[0]
    assert isinstance(func, ast.FunctionDef)
    return RA._Loop(func, [one for one in ast.walk(func) if isinstance(one, ast.For)][-1], "d", "k", "sql")


@pytest.mark.parametrize(("given", "said"), [
    ("False", " a=:cr_a AND b=:cr_b"), ("0", " a=:cr_a AND b=:cr_b"), ("True", " AND a=:cr_a AND b=:cr_b"),
])  # fmt: skip
def test_a_loop_is_run_with_the_constants_it_begins_with(given: str, said: str) -> None:
    flagged = FLAGGED.replace("more = False", f"more = {given}").replace("key", "k").replace("criteria", "d")
    answers, _runs = _read("def f(d, old):\n    sql = ''\n    binds = {}\n" + textwrap.indent(flagged, "    "))
    assert answers._written(_loop(answers), ["a", "b"]) == said


@pytest.mark.parametrize(("again", "known"), [(True, True), (False, False)])
def test_a_constant_of_the_loop_around_it(again: bool, known: bool) -> None:
    """Set once for all turns, it is by the second one what the first left."""
    first, turn = "    more = False\n", "        more = False\n" if again else ""
    answers, _runs = _read(f"def f(d, xs):\n{first}    for x in xs:\n        sql = ''\n{turn}        for k in d:\n"
                           "            if more:\n                sql += ' AND '\n            more = True\n"
                           "            sql += f'{k}=:{k}'\n")  # fmt: skip
    if known:
        assert answers._written(_loop(answers), ["a", "b"]) == "a=:a AND b=:b"
    else:
        with pytest.raises(RA._Open):
            answers._written(_loop(answers), ["a", "b"])


@pytest.mark.parametrize(("more", "runs"), [
    ("", True), ("seen = d[k]", True),
    # what stood in the text before it is not known: ``if sql != "WHERE ":`` would go the other way
    ("seen = sql", False), ("d[sql]", False),
    # a name bound inside an expression, and another's turn
    ("d[(k := 'z')]", False), ("yield", False), ("seen = lambda: k", False),
])  # fmt: skip
def test_a_loop_that_is_not_run(more: str, runs: bool) -> None:
    line = f"        {more}\n" if more else ""
    source = f'def f(d):\n    sql = "WHERE "\n    for k in d:\n{line}        sql += f"{{k}}=:{{k}} AND "\n'
    answers, _runs = _read(source)
    if runs:
        assert answers._written(_loop(answers), ["a", "b"]) == "a=:a AND b=:b AND "
    else:
        with pytest.raises(RA._Open):
            answers._written(_loop(answers), ["a", "b"])


def test_a_run_inside_the_loop_has_not_seen_every_key() -> None:
    view = FlowView(read_modules([(M, b"def f(d):\n    for k in d:\n        run()\n    run()\n")]))
    func = view.index.trees[M].body[0]
    assert isinstance(func, ast.FunctionDef) and isinstance(loop := func.body[0], ast.For)
    assert not RA._comes_whole(loop, loop.body[0], func) and RA._comes_whole(loop, func.body[1], func)


# --- the calls --------------------------------------------------------------------------------------------------------

PASSED = """
class Buffer:
    def update_on(self, p, spec, criteria, old=None):
        {before}
        return p.update(spec, criteria, old)
def outer(b, spec):
    b.update_on(b, spec, {{"taskID": 1}})
"""


def test_a_def_that_hands_its_own_on_is_followed_to_its_callers() -> None:
    asked = _asked(calls="pass", more=PASSED.format(before="print(len(criteria))"))
    assert _said(asked) == ([ID], True, True, "") and len(asked.calls) == 2
    both = _asked(calls='p.update(spec, {"status": 1})', more=PASSED.format(before="pass"))
    assert _said(both)[:2] == ([], False) and len(both.calls) == 3


@pytest.mark.parametrize("before", [
    'criteria["status"] = 1', "criteria = {**criteria, 'status': 1}", "criteria = criteria.copy()",
    "spec.held = criteria",
    "criteria.setdefault('status', 1)",
])  # fmt: skip
def test_a_def_that_changes_what_it_hands_on(before: str) -> None:
    assert _asked(calls="pass", more=PASSED.format(before=before)).why == RA.CHANGED


@pytest.mark.parametrize(("body", "why"), [
    ("for one in spec:\n    p.update(one, criteria)", ""), ("[p.update(one, criteria) for one in spec]", ""),
    ("either.update(spec, criteria=criteria)", ""),
    # handed again, maybe by then changed by another def the call may run
    ("for one in spec:\n    either.update(one, criteria=criteria)", RA.CHANGED),
    ("while spec:\n    either.update(spec, criteria=criteria)", RA.CHANGED),
    ("[either.update(one, criteria=criteria) for one in spec]", RA.CHANGED),
    ("p.update(spec, criteria)\np.update(spec, criteria)", RA.CHANGED),
])  # fmt: skip
def test_a_dict_is_handed_on_once(body: str, why: str) -> None:
    more = "class Buffer:\n    def update_on(self, p, spec, criteria):\n" + textwrap.indent(body, " " * 8)
    more += "\ndef outer(b, spec):\n    b.update_on(b, spec, {'taskID': 1})\n"
    assert _asked(calls="pass", more=more).why == why


def test_a_default_is_no_display_of_the_call() -> None:
    more = PASSED.format(before="pass").replace("criteria, old=None", "criteria={'taskID': 1}")
    assert _asked(calls="pass", more=more.replace("criteria, old)", "criteria)")).identity
    left = more.replace("criteria, old)", "criteria)").replace(', {"taskID": 1})', ")")
    assert _asked(calls="pass", more=left).why == RA.KEYS


@pytest.mark.parametrize("use", [
    "x = d == {}", "x = {} != d", "x = d is None", "x = d is not x", "x = x in d", "x = x not in d", "x = d['a']",
    "for k in d:\n    pass", "x = [k for k in d]", "x = f'{d}'", "if d:\n    pass", "while d:\n    break", "x = not d",
    "if x and d:\n    pass", "if not (d or x):\n    pass", "len(d)", "x = sorted(d)", "d.get(x)", "x = d.keys()",
])  # fmt: skip
def test_a_use_that_reads_a_dict(use: str) -> None:
    assert _reads(use)


@pytest.mark.parametrize("use", [
    "x = d == x", "x = x != d", "x = d in x", "x = d not in x", "x = x in d in x", "x = d < x", "x = d or x",
    "x = d if x else 1", "d['a'] = 1", "del d['a']", "x = [d]", "x = {'a': d}", "keep(d)", "x.len(d)", "x = d.items",
    "d.update(x)", "x = d", "return d", "yield d", "x = [d for k in x]", "x = (d)", "x = -d", "x = x[d]",
    "for k in x(d):\n    pass",
    "with d:\n    pass", "d += x", "x = d | x", "raise d", "x = d.keys", "x = len(x=d)[d.a.keys()]",
])  # fmt: skip
def test_a_use_that_may_change_a_dict_or_hand_it_on(use: str) -> None:
    assert not _reads(use)


def _reads(use: str) -> bool:
    view = FlowView(read_modules([(M, ("def f(d, x):\n" + textwrap.indent(use, "    ") + "\n").encode())]))
    names = [one for one in ast.walk(view.index.trees[M]) if isinstance(one, ast.Name) and one.id == "d"]
    return all(RA._reads(one) for one in names)


def test_every_list_of_callers_has_to_be_whole() -> None:
    asked = _asked(calls="pass", more=PASSED.format(before="pass"), stops={"update_on": ("missed:update_on",)})
    assert (asked.why, asked.place) == (RA.CALLERS, "Buffer.update_on: missed:update_on")
    assert _asked(calls="pass", more="class Buffer:\n    def update_on(self, p, spec, criteria):\n"
                  "        p.update(spec, criteria)").why == RA.CALLERS  # fmt: skip


def test_a_call_that_may_run_its_own_def_hands_on_what_that_was_handed() -> None:
    """``either.update(..)`` may run P's or the Buffer's own: the Buffer's callers are the one call and itself."""
    asked = _asked(calls="pass", more="""
class Buffer:
    def update_on(self, spec, criteria):
        either.update(spec, criteria=criteria)
def outer(b, spec):
    b.update_on(spec, {"taskID": 1})
""")
    assert _said(asked) == ([ID], True, True, "") and len(asked.calls) == 2
    alone = "class Buffer:\n    def update_on(self, spec, criteria):\n        either.update(spec, criteria=criteria)\n"
    assert _asked(calls="pass", more=alone).why == RA.CALLERS


@pytest.mark.parametrize("seen", ["holds", "broken"])
def test_every_list_of_callers_rests_on_the_census_of_the_calls(seen: str) -> None:
    passed = _asked(calls="pass", more=PASSED.format(before="pass"), seen=seen)
    assert passed.identity and passed.premises == (("callers-seen", seen), STAYS, STAMPED)
    answers, runs = _read("def f(cur):\n    cur.execute('DELETE FROM ATLAS.tasks WHERE taskID=:t')\n", seen=seen)
    assert answers.of(runs[0]).premises == (STAMPED,)  # no caller is asked


def test_what_the_lists_of_callers_rest_on_is_named_at_every_hop() -> None:
    rule, key = "outside_returns_outside", ("outside-returns-outside", "assumed")
    near = _asked(calls=ONE + '\nother.update(spec, {"status": 1})', closed=(rule,))
    assert _said(near) == ([ID], True, True, "") and near.premises == (SEEN, STAYS, key, STAMPED)
    far = _asked(calls='other.update_on(p, spec, {"status": 1})', more=PASSED.format(before="pass"), closed=(rule,))
    assert _said(far) == ([ID], True, True, "") and key in far.premises
    dated = _asked(stops={"update": (f"{MCP_STOP}a.py:1",)}, status={"mcp-dated": "held"})
    assert _said(dated) == ([ID], True, True, "") and ("mcp-dated", "held") in dated.premises


# --- a text of its own ----------------------------------------------------------------------------------------------


def _of(*texts: str, table: str = "tasks", head: str = "UPDATE {}.{} SET a=:a ") -> RowsAsked:
    lines = [f"    {'if' if at == 0 else 'elif'} given == {at}:\n        sql = {one!r}" for at, one in enumerate(texts)]
    last = "\n    else:\n        return\n    cur.execute(sql, binds)\n"
    source = "def f(cur, given, binds):\n" + "\n".join(lines) + last
    answers, runs = _read(source.replace("HEAD ", head.format("ATLAS", table)))
    return answers.of(runs[-1])


@pytest.mark.parametrize(("texts", "columns"), [
    (("HEAD WHERE taskID=:taskID",), [("taskid", ":taskID")]),
    (("HEAD WHERE status=:old AND taskID = :taskID AND n IS NULL",), [("status", ":old"), ("taskid", ":taskID")]),
    (("HEAD WHERE taskID=:taskID AND status=:old", "HEAD WHERE taskID=:taskID"), [("taskid", ":taskID")]),
    (("HEAD WHERE taskID=:taskID AND n IN (SELECT n FROM ATLAS.other WHERE status=:s)",), [("taskid", ":taskID")]),
    # another bind, an OR, another comparison, no bind, no WHERE
    (("HEAD WHERE taskID=:taskID", "HEAD WHERE taskID=:other"), []),
    (("HEAD WHERE taskID=:taskID OR status=:old",), []), (("HEAD WHERE taskID IN (:taskID)",), []),
    (("HEAD WHERE taskID>=:taskID",), []), (("HEAD WHERE taskID=5",), []), (("HEAD WHERE NOT taskID=:taskID",), []),
    (("HEAD WHERE taskID=:taskID+1",), []), (("HEAD WHERE taskID=:taskID", "HEAD "), []),
])  # fmt: skip
def test_a_text_that_the_code_does_not_fill(texts: tuple[str, ...], columns: list) -> None:
    asked = _of(*texts)
    assert _said(asked)[0] == columns and asked.whole and not asked.calls
    assert asked.identity is any(column == "taskid" for column, _bind in columns)
    assert asked.premises == ((STAMPED,) if asked.identity else ())


def test_a_part_filled_in_one_text_is_a_premise_of_all() -> None:
    asked = _of("UPDATE {}.tasks SET a=:a WHERE taskID=:t", "HEAD WHERE taskID=:t")
    assert asked.identity and asked.premises == (STAYS, STAMPED)


@pytest.mark.parametrize("text", [
    "DELETE FROM ATLAS.tasks WHERE taskID=:t", "update {}.TASKS t set t.a=:a where t.TaskID=:t",
    "UPDATE /*+ INDEX(files F_IDX) NO_INDEX(files) */ ATLAS.tasks SET a=:a WHERE taskID=:t",
    "DELETE /*+ INDEX(files F_IDX) */ FROM ATLAS.tasks WHERE taskID=:t",
    "UPDATE ATLAS.tasks SET n=(SELECT COUNT(*) FROM ATLAS.files WHERE taskID=:other) WHERE taskID=:t",
    "DELETE FROM ATLAS.tasks WHERE taskID=:t AND NOT EXISTS (SELECT 1 FROM ATLAS.files f WHERE f.taskID=:other)",
])  # fmt: skip
def test_the_table_is_the_one_whose_rows_change(text: str) -> None:
    asked = _of(text)
    assert asked.table is not None and asked.table.name == "tasks" and asked.unique
    assert [(column.column, bind) for column, bind in asked.columns] == [("taskid", ":t")]


def test_what_names_a_row_is_the_table_s_identity() -> None:
    assert _said(_of("HEAD WHERE fileID=:f", table="files"))[1:3] == (False, None)
    assert _said(_of("HEAD WHERE fileID=:f AND taskID=:t", table="files"))[1:3] == (True, True)
    moved = _of("HEAD WHERE jobID=:j", table="jobs")  # the archive's key holds a time: a second row may have the id
    assert (moved.identity, moved.unique) == (True, False)
    assert ("identity-names-one-object", "assumed") in moved.premises
    loose, unknown = _of("HEAD WHERE looseID=:l", table="loose"), _of("HEAD WHERE taskID=:l", table="unheard")
    assert (loose.identity, loose.unique) == (True, None) and (unknown.identity, unknown.unique) == (False, None)


@pytest.mark.parametrize(("texts", "why"), [
    (("INSERT INTO ATLAS.tasks (taskID) VALUES(:taskID)",), RA.NO_WHERE),
    (("HEAD WHERE taskID=:t", "BEGIN f(); END;"), RA.NO_WHERE),
    (("SELECT a FROM ATLAS.tasks WHERE taskID=:taskID",), RA.NO_WHERE),
    (("HEAD WHERE taskID=:t", "UPDATE ATLAS.files SET a=:a WHERE taskID=:t"), RA.TABLE),
    (("UPDATE (SELECT a, taskID FROM ATLAS.tasks) SET a=:a WHERE taskID=:t",), RA.NO_WHERE),
    (("UPDATE {}.{} SET a=:a WHERE taskID=:t",), RA.TABLE),
])  # fmt: skip
def test_what_is_no_question_of_one_table_s_rows(texts: tuple[str, ...], why: str) -> None:
    assert _of(*texts).why == why


def test_a_statement_put_aside_is_another_s_question() -> None:
    answers, runs = _read("def f(cur):\n    cur.execute('DELETE FROM ATLAS.tasks WHERE taskID=:t')\n")
    (held,) = answers._statements[runs[0]]
    for later in (replace(held, deferred=Deferred("held", "job")), replace(held, queued="topic")):
        answers._statements = {runs[0]: [held, later]}
        assert answers.of(runs[0]).why == RA.LATER


def test_a_repeated_part_in_another_is_not_read() -> None:
    source = "class P:\n    def update(self, spec, criteria, old=None):\n        sql = 'WHERE '\n        binds = {}\n" \
        + textwrap.indent(LOOP, " " * 8) + "        cur.execute('DELETE FROM tasks ' + sql[:-4], binds)\n" \
        + f"def callers(p, spec):\n    {ONE}\n"  # fmt: skip
    answers, runs = _read(source)
    (held,) = answers._statements[runs[0]]
    assert answers.of(runs[0]).identity
    answers._statements = {runs[0]: [replace(held, text=held.text + "\ue000 OR x=:x")]}
    assert answers.of(runs[0]).why == RA.FILLED


def test_a_run_the_build_holds_no_text_of() -> None:
    answers, runs = _read("def f(cur):\n    cur.execute('DELETE FROM ATLAS.tasks WHERE taskID=:t')\n")
    assert answers.of(runs[0]).identity and answers.of(SiteKey(runs[0].span, "handed")).why == RA.TEXTS


def test_what_reading_a_text_s_comments_stands_on_is_a_premise_too() -> None:
    """A tag that every caller hands as a comment is read so on callers-seen, by the verdict the build recorded."""
    source = """\
        class P:
            def run(self, cur, binds, comment):
                given = "UPDATE tasks SET a=:a WHERE taskID=:t AND b=:b" + comment
                cur.execute(given, binds)

        def g(p, cur):
            p.run(cur, {}, " /* a */")
    """
    answers, runs = _read(source, seen="holds", tagged=True)
    asked = answers.of(runs[0])
    assert asked.identity and asked.premises == (("callers-seen", "holds"), STAMPED)
    bare, runs = _read(source, seen="holds")
    assert bare.of(runs[0]).why == RA.FILLED
