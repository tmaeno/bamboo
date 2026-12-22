"""The SQL queue tie (panda/sqlqueue.py; M2b step 8, design_c2 d1, the auditor's R1469 / R1471 / R1474): a call of
the queue writer is a run of the statement it hands over, at the call, with its topic; its Writes run at the topic's
runner; every shape not read whole opens the call; and a run with no statement, or read in part, that no tie reads and
the reviewed list does not hold, stops the build."""

from __future__ import annotations

import ast
import dataclasses
import textwrap
from types import SimpleNamespace
from typing import Any, cast

import pytest

import bamboo.codemap.panda  # noqa: F401  -- sets the SQL dialect, as the build does
from bamboo.codemap.core.keys import Corpus, DefKey, Module, SiteKey, Span
from bamboo.codemap.panda import sql as panda_sql
from bamboo.codemap.panda import sqleval, sqlruns, transactions
from bamboo.codemap.panda import sqlqueue as Q
from bamboo.codemap.panda import writes as W
from bamboo.codemap.panda.recognizers import sqlwrite
from bamboo.codemap.sql import keys as K
from bamboo.codemap.sql.statement import (
    read_statement,
    statement_from_json,
    statement_json,
)

_M = Module(Corpus("panda", "panda-server"), "pkg/m.py")

_QUEUE = """\
import json

TOPIC = "async_dataset_update"


class Base:
    def insert_to_query_pool(self, topic, panda_id, task_id, sql, var_map, exec_order):
        sqlI = "INSERT INTO {}.SQL_QUEUE (topic,PandaID,jediTaskID,data,execution_order) ".format(schema)
        varMap = {":topic": topic, ":PandaID": panda_id, ":taskID": task_id, ":execution_order": exec_order,
                  ":data": json.dumps((sql, var_map))}
        self.cur.execute(sqlI, varMap)


class Job(Base):
    def propagate(self, async_params, task_id):
        sqlL = "SELECT nFilesUsed FROM ATLAS_PANDA.JEDI_Datasets WHERE jediTaskID=:jediTaskID FOR UPDATE"
        varMap = {":jediTaskID": task_id}
        if async_params is not None:
            self.insert_to_query_pool(TOPIC, 1, task_id, sqlL, varMap, 0)
        sqlU = "UPDATE ATLAS_PANDA.JEDI_Datasets SET nFilesUsed=nFilesUsed+1 WHERE jediTaskID=:jediTaskID"
        if async_params is not None:
            self.insert_to_query_pool(TOPIC, 1, task_id, sqlU, varMap, 1)
        else:
            self.cur.execute(sqlU, varMap)


class Misc:
    def async_update(self, panda_id):
        sqlL = "SELECT data FROM {0}.SQL_QUEUE WHERE topic=:topic AND PandaID=:PandaID ORDER BY execution_order"
        var_map = {":topic": TOPIC, ":PandaID": panda_id}
        self.cur.execute(sqlL, var_map)
        for (tmp_data,) in self.cur.fetchall():
            sql, var_map = json.loads(tmp_data)
            self.cur.execute(sql + comment, var_map)
"""


def _span_of(module: Module, node: Any) -> Span:
    return Span(module, node.lineno, node.col_offset, getattr(node, "end_lineno", node.lineno),
                getattr(node, "end_col_offset", node.col_offset))  # fmt: skip


def _line(source: str, needle: str) -> int:
    (found,) = [number for number, line in enumerate(source.splitlines(), 1) if needle in line]
    return found


def _qualnames(tree: ast.Module) -> dict[int, str]:
    found: dict[int, str] = {}

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                found[id(child)] = f"{prefix}{child.name}"
                visit(child, f"{prefix}{child.name}.")

    visit(tree, "")
    return found


def _spelled(node: ast.expr) -> str:
    return node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ""


def _read(source: str = _QUEUE, *, complete: bool = True, extra_target: bool = False, open_outcome: bool = False,
          also: tuple[str, ...] = ()) -> tuple[ast.Module, Q.Census, Any]:  # fmt: skip
    """The fixture read as the build reads it: the writers by shape, every run of the corpus as the build lists it
    (sqlruns.corpus_runs over sql.executions, under the registry -- not queued_calls alone: the reading once skipped
    every enqueue call, and only the build's refusal showed it), and the census over stand-in records --
    callers_of(writer) lists every call of the source spelling the writer's name, and the call on each line holding a
    needle of *also* (a call the resolver would find and the reading may not: an alias), from the source itself, not
    from what the reading took (R1490 1); each targets the writer alone unless *extra_target* / *open_outcome*;
    complete unless not *complete*."""
    tree = ast.parse(textwrap.dedent(source))
    module = SimpleNamespace(rel_path=_M.path, tree=tree)
    found = Q.find([module])
    names = _qualnames(tree)
    index = SimpleNamespace(
        trees={_M: tree},
        record_of=lambda node: SimpleNamespace(key=DefKey(_M, names[id(node)])) if id(node) in names else None,
        module_at=lambda path: _M if path == _M.path else None,
    )
    with sqleval.queue_writers(Q.registry(found[0])):
        runs: list[tuple[Any, Any, Any]] = list(sqlruns.corpus_runs([module], index, panda_sql.executions))
    queued = [one for one in runs if isinstance(one[1], sqleval.QueuedCall)]
    writer_key = DefKey(_M, names[id(found[0][0].node)]) if found[0] else None

    lines = {_line(source, needle) for needle in also}
    sites = sorted(
        (node for node in ast.walk(tree) if isinstance(node, ast.Call)
         and (_spelled(node.func) == "insert_to_query_pool" or node.lineno in lines)),
        key=lambda node: (node.lineno, node.col_offset),
    )  # fmt: skip

    def callers_of(key: DefKey) -> Any:
        calls = []
        for call in sites:
            other = [SimpleNamespace(def_=DefKey(_M, "Other.x"))] if extra_target else []
            targets = [SimpleNamespace(def_=key), *other]
            outcome = SimpleNamespace(targets=tuple(targets), open="unread" if open_outcome else None)
            calls.append(SimpleNamespace(site=SimpleNamespace(site=SiteKey(_span_of(_M, call), "call"),
                                                              outcomes=(outcome,))))  # fmt: skip
        return SimpleNamespace(complete=complete, stops=() if complete else ("missed:insert_to_query_pool",),
                               calls=tuple(calls))  # fmt: skip

    assert writer_key is None or callers_of(writer_key) is not None
    return tree, Q.census(found, runs, index, callers_of, _span_of), queued


def test_the_writer_and_the_runner_are_found_by_their_shape():
    writers, runners, constants, others = Q.find([SimpleNamespace(rel_path=_M.path, tree=ast.parse(_QUEUE))])
    assert [(getattr(one.node, "name", ""), one.text, one.binds, one.topic, one.method) for one in writers] == [
        ("insert_to_query_pool", "sql", "var_map", "topic", True)
    ]
    assert [(getattr(one.node, "name", ""), one.topic, one.call.lineno) for one in runners] == [
        ("async_update", "TOPIC", _line(_QUEUE, "self.cur.execute(sql + comment"))
    ]
    assert constants["TOPIC"] == ["async_dataset_update"] and others == []


def test_each_writer_call_is_a_queued_run_of_the_statement_it_hands_over():
    _tree, found, runs = _read()
    assert [(call.lineno, ast.unparse(call.args[0]), ast.unparse(call.topic)) for _f, call, _m in runs] == [
        (_line(_QUEUE, "sqlL, varMap, 0"), "sqlL", "TOPIC"),
        (_line(_QUEUE, "sqlU, varMap, 1"), "sqlU", "TOPIC"),
    ]
    run_site = SiteKey(_span_of(_M, found.runners[0].call), "call")
    assert sorted(site.span.line for site in found.queued) == [_line(_QUEUE, "sqlL, varMap, 0"),
                                                              _line(_QUEUE, "sqlU, varMap, 1")]  # fmt: skip
    assert set(found.queued.values()) == {"async_dataset_update"} and set(found.runs_at.values()) == {run_site}
    assert found.runs_queued == {run_site: ("async_dataset_update",)} and found.opened == {}


def test_the_build_s_reading_takes_each_enqueue_call_as_a_later_run_with_no_lock_where_it_is_queued():
    """design_c2 d2 1 / 2a: sql.executions reads each enqueue call as a run of the text it hands over (the reading once
    skipped them all; the build's refusal showed it).  Each is stored to run later (Execution.later), so
    transactions records no run of it at the enqueue call; the direct twin's UPDATE stays."""
    tree = ast.parse(_QUEUE)
    found = Q.find([SimpleNamespace(rel_path=_M.path, tree=tree)])
    (propagate,) = [one for one in ast.walk(tree) if isinstance(one, ast.FunctionDef) and one.name == "propagate"]
    skipped: list[Any] = []
    with sqleval.queue_writers(Q.registry(found[0])):
        runs = panda_sql.executions(propagate, skipped)
        held = transactions._function(propagate)
        read = sqlwrite._read_runs(propagate)
    direct = _line(_QUEUE, "self.cur.execute(sqlU, varMap)")
    assert sorted((run.call.lineno, run.queued, run.later, run.stored_at, run.sql.split()[0]) for run in runs) == [
        (_line(_QUEUE, "sqlL, varMap, 0"), "TOPIC", True, "SQL_QUEUE[TOPIC]", "SELECT"),
        (_line(_QUEUE, "sqlU, varMap, 1"), "TOPIC", True, "SQL_QUEUE[TOPIC]", "UPDATE"),
        (direct, "", False, "", "UPDATE"),
    ]
    assert skipped == []
    assert held is not None and [run.line for run in held.runs] == [direct]
    # d2 (c): the queued UPDATE hands over the text and map its direct twin runs; sqlwrite counts them as two runs
    assert len({sqlwrite._run_key(run) for run in runs}) == 3
    # the read side takes no stored or queued run: the queued lock is no read site at its enqueue call (run 3's move)
    assert [run.call.lineno for run in read] == [direct]


def test_the_enqueuing_function_s_reach_row_names_the_runner_s_execute():
    """design_c2 d2 (d): the census's tie gives the enqueuing function's reach row the runner's execute in
    stored_run_by, spelled as objects.close_deferred spells the bulk run's, so a queued save names its run."""
    _tree, found, _runs = _read()
    runner = f"{_M.path}::Misc.async_update:{_line(_QUEUE, 'self.cur.execute(sql + comment')}"
    assert found.stored_by == {f"{_M.path}::Job.propagate": {runner}}
    rows = [SimpleNamespace(owner=f"{_M.path}::Job.propagate", stored_run_by=["other.py::X.y:1"]),
            SimpleNamespace(owner=f"{_M.path}::Misc.async_update", stored_run_by=[])]  # fmt: skip
    assert Q.with_stored_run_by(rows, found) == 1
    assert [row.stored_run_by for row in rows] == [sorted(["other.py::X.y:1", runner]), []]
    _tree, opened, _runs = _read(complete=False)
    assert opened.stored_by == {}


def test_no_registry_reads_no_call_as_queued():
    tree = ast.parse(_QUEUE)
    func = next(one for one in ast.walk(tree) if isinstance(one, ast.FunctionDef) and one.name == "propagate")
    assert sqleval.queued_calls(func) == []


_OTHER_READER = _QUEUE + """

def peek(cur):
    cur.execute("SELECT data FROM ATLAS_PANDA.SQL_QUEUE WHERE PandaID=1")
"""
_SECOND_RUNNER = _QUEUE + """

class Again:
    def run_them(self):
        var_map = {":topic": TOPIC}
        self.cur.execute("SELECT data FROM X.SQL_QUEUE WHERE topic=:topic", var_map)
        for (one,) in self.cur.fetchall():
            text, binds = json.loads(one)
            self.cur.execute(text, binds)
"""


@pytest.mark.parametrize(
    ("source", "kwargs", "why"),
    [
        (_QUEUE, {"complete": False}, "the writer's callers are not every one"),
        (_QUEUE, {"extra_target": True}, "the call may reach more than the writer"),
        (_QUEUE, {"open_outcome": True}, "the call may reach more than the writer"),
        (_OTHER_READER, {}, "another SQL text names SQL_QUEUE"),
        (_SECOND_RUNNER, {}, "has no runner, or more than one"),
    ],
)
def test_a_shape_not_read_whole_opens_the_enqueue_call(source, kwargs, why):
    """R1471 1 and d1's stops: each opens every enqueue call, with its reason -- never a call dropped."""
    _tree, found, runs = _read(source, **kwargs)
    assert len(runs) == 2 and found.queued == {} and found.runs_at == {}
    assert len(found.opened) == 2 and all(why in one for one in found.opened.values()), found.opened


_BOUND = "the topic's name TOPIC is bound in the function"
_BOTH = ("sqlL, varMap, 0", "sqlU, varMap, 1")


@pytest.mark.parametrize(
    ("old", "new", "opened", "why"),
    [
        # a call's answer, and an attribute read as its bare name before: no bare name
        ("self.insert_to_query_pool(TOPIC, 1, task_id, sqlU", "self.insert_to_query_pool(topic_of(), 1, task_id, sqlU",
         ("sqlU, varMap, 1",), "the topic is not a bare name"),
        ("self.insert_to_query_pool(TOPIC, 1, task_id, sqlU", "self.insert_to_query_pool(self.TOPIC, 1, task_id, sqlU",
         ("sqlU, varMap, 1",), "the topic is not a bare name"),
        # R1490 2's probe: a local and a parameter named as the constant were read as the constant
        ("        varMap = {\":jediTaskID\": task_id}\n", "        varMap = {\":jediTaskID\": task_id}\n"
         "        TOPIC = \"other_topic\"\n", _BOTH, _BOUND),
        ("def propagate(self, async_params, task_id):", "def propagate(self, async_params, task_id, TOPIC=None):",
         _BOTH, _BOUND),
        # a global store anywhere, or another module-level binding, may give the name another value
        ("class Misc:", "def reset():\n    global TOPIC\n    TOPIC = \"x\"\n\n\nclass Misc:", _BOTH,
         "the topic's name TOPIC has a global store in the corpus"),
        ("import json\n", "import json\nfrom os import sep as TOPIC\n", _BOTH,
         "the topic's name TOPIC has another module-level binding"),
        # R1491 2: a second value under a module-level if is another binding, not a second constant
        ('TOPIC = "async_dataset_update"\n', 'TOPIC = "async_dataset_update"\nif FLAG:\n    TOPIC = "other_topic"\n',
         _BOTH, "the topic's name TOPIC has another module-level binding"),
    ],
)
def test_a_topic_the_census_does_not_read_as_a_module_constant_opens_the_call(old, new, opened, why):
    """R1490 2, a positive list: only a bare name the enqueuing function does not bind, whose module binds it only to
    the constant or its plain import, with no global store, is the constant; anything else opens that call."""
    source = _QUEUE.replace(old, new, 1)
    assert source != _QUEUE
    _tree, found, _runs = _read(source)
    assert {site.span.line: one for site, one in found.opened.items()} == {_line(source, one): why for one in opened}
    assert sorted(site.span.line for site in found.queued) == sorted(
        _line(source, one) for one in _BOTH if one not in opened
    )


@pytest.mark.parametrize(
    ("added", "needle"),
    [
        ("    def spread(self, args):\n        self.insert_to_query_pool(*args)\n", "insert_to_query_pool(*args)"),
        ("    def alias(self, task_id):\n        put = self.insert_to_query_pool\n"
         "        put(TOPIC, 1, task_id, \"UPDATE X SET a=1\", {}, 0)\n", "put(TOPIC"),
    ],
)
def test_a_call_of_the_writer_the_reading_did_not_take_opens_every_enqueue_call(added, needle):
    """R1490 1: callers_of(writer) lists a call the reading did not take as a queued run (spread arguments, an alias):
    that call runs the writer too, so every enqueue call of the writer opens, naming it -- never a write unseen."""
    source = _QUEUE.replace("\n\nclass Misc:", "\n" + added + "\n\nclass Misc:", 1)
    assert source != _QUEUE
    _tree, found, _runs = _read(source, also=(needle,))
    why = f"a call of the writer is not read as a queued run: {_M.path}:{_line(source, needle)}"
    assert {site.span.line: one for site, one in found.opened.items()} == {_line(source, one): why for one in _BOTH}
    assert found.queued == {} and found.runs_queued == {}
    with pytest.raises(Q.UnreadWriterCallRefused) as refused:
        Q.refuse_unread_writer_calls(found)
    assert refused.value.sites == [f"{_M.path}:{_line(source, needle)}"]


def test_an_unread_writer_call_with_no_runner_and_no_other_call_still_stops_the_build():
    """R1491 1: the writer's only call is an alias and no runner reads the queue: no enqueue call is read, none is
    opened, and no runner's run is left for refuse_unread_runs -- the refusal on the unread call itself stops it."""
    head = _QUEUE.split("class Job(Base):")[0]
    source = head + '''class Only(Base):
    def alias(self, task_id):
        put = self.insert_to_query_pool
        put(TOPIC, 1, task_id, "UPDATE X SET a=1", {}, 0)
'''
    _tree, found, _runs = _read(source, also=("put(TOPIC",))
    assert (found.queued, found.opened, found.runners) == ({}, {}, [])
    with pytest.raises(Q.UnreadWriterCallRefused):
        Q.refuse_unread_writer_calls(found)
    assert Q.refuse_unread_writer_calls(_read()[1]) is None


def test_runs_at_goes_to_the_tied_calls_writes_and_an_opened_call_gets_an_open_write():
    _tree, found, runs = _read()
    tied = SiteKey(_span_of(_M, runs[1][1]), "call")
    write = W.Write(site=tied, scope=DefKey(_M, "Job.propagate"), attribute=None, name=None, kind="update",
                    value=W.WriteValue("runtime"), statement="stmt", columns=("c",), table="jedi_datasets")  # fmt: skip
    (out,) = Q.with_runs_at([write], found)
    assert out.runs_at == found.runs_at[tied]
    found.opened[tied] = "planted"
    del found.runs_at[tied]
    written = Q.with_runs_at([write], found)
    assert [(one.runs_at, one.role, one.table) for one in written] == [
        (None, None, "jedi_datasets"), (None, "open", None)]


def test_the_statement_s_queued_and_the_run_s_runs_queued_read_back():
    site = SiteKey(Span(_M, 3, 0, 3, 10), "call")
    text = "UPDATE t SET a=:a WHERE b=:b"
    statement = read_statement(K.StatementKey(site, K.digest(text)), text, (), lambda _column: None)
    marked = dataclasses.replace(statement, queued="async_dataset_update")
    assert statement_from_json(statement_json(marked)).queued == "async_dataset_update"
    assert "queued" not in statement_json(statement)  # additive: a statement with none writes none
    run = sqlruns.StatementRun(site, [], {}, False, "rendered incomplete")
    run.runs_queued = ("async_dataset_update",)
    assert sqlruns.run_from_json(sqlruns.run_json(run)).runs_queued == ("async_dataset_update",)
    assert "runs_queued" not in sqlruns.run_json(sqlruns.StatementRun(site, [], {}, False, "rendered incomplete"))


_UNREAD = """\
class Stats:
    def statistics(self, pairs):
        for sql_tmp, var_map in pairs:
            self.cur.execute(sql_tmp, var_map)

    def counted(self, sql, var_map):
        self.cur.execute(sql.format(1) + comment, var_map)
"""


def _unread_runs(source: str, *, partly: bool = False, queued: bool = False) -> tuple[list[Any], list[Any], Any]:
    tree = ast.parse(source)
    names = _qualnames(tree)
    index = SimpleNamespace(record_of=lambda node: SimpleNamespace(key=DefKey(_M, names[id(node)])))
    run_list = [(func, node, _M) for func in ast.walk(tree) if isinstance(func, ast.FunctionDef)
                for node in ast.walk(func)
                if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "execute"]
    runs = []
    for _func, call, _module in run_list:
        run = sqlruns.StatementRun(SiteKey(_span_of(_M, call), "call"), [cast(Any, "s")] if partly else [], {}, False,
                                   "rendered incomplete")  # fmt: skip
        if queued:
            run.runs_queued = ("t",)
        runs.append(run)
    return runs, run_list, index


@pytest.mark.parametrize("partly", [False, True])
def test_a_run_with_no_statement_or_read_in_part_off_the_reviewed_list_stops_the_build(partly):
    """R1471 2 / R1474: one of each kind planted; the refusal names the site, the function and the call."""
    runs, run_list, index = _unread_runs(_UNREAD, partly=partly)
    with pytest.raises(Q.UnreadRunRefused) as raised:
        Q.refuse_unread_runs(runs, run_list, index, _span_of)
    kind = "read in part" if partly else "no statement"
    assert len(raised.value.sites) == 2 and all(kind in one for one in raised.value.sites)
    assert any("Stats.statistics" in one and "self.cur.execute(sql_tmp, var_map)" in one for one in raised.value.sites)


def test_a_run_a_tie_reads_or_the_reviewed_list_holds_passes(monkeypatch):
    runs, run_list, index = _unread_runs(_UNREAD, queued=True)
    assert Q.refuse_unread_runs(runs, run_list, index, _span_of) == []
    runs, run_list, index = _unread_runs(_UNREAD)
    monkeypatch.setattr(Q, "REVIEWED", {
        (_M.path, "Stats.statistics", "self.cur.execute(sql_tmp, var_map)"): "planted reason",
        (_M.path, "Stats.counted", "self.cur.execute(sql.format(1) + comment, var_map)"): "planted reason",
    })  # fmt: skip
    assert len(Q.refuse_unread_runs(runs, run_list, index, _span_of)) == 2
    monkeypatch.setattr(Q, "REVIEWED", {(_M.path, "Stats.statistics", "self.cur.execute(sql_tmp, other)"): "x"})
    with pytest.raises(Q.UnreadRunRefused):  # a changed call text is read again (R1474)
        Q.refuse_unread_runs(runs, run_list, index, _span_of)


def test_the_reviewed_list_holds_today_s_five_runs_with_their_reasons():
    assert len(Q.REVIEWED) == 5 and all(reason for reason in Q.REVIEWED.values())
    assert {qualname for _path, qualname, _call in Q.REVIEWED} == {
        "_Batch.answer", "JobComplexModule.get_job_statistics_per_site_label_resource",
        "TaskComplexModule._read_unprocessed_inputs"}  # fmt: skip


def _records(tmp_path: Any, source: str) -> tuple[list[Any], dict[int, Any], Q.Census]:
    """*source* as a fixture package read through the build's own door (R1480 2): corpus_runs, statement_records over
    renderedtexts' TextsReader.records_texts, the census on the real callers_of, under the registry; the statements
    with ``queued``, the run records by line (each runner's with its topics), and the census."""
    from bamboo.codemap.core import calls as calls_mod
    from bamboo.codemap.core.callsites import Builder
    from bamboo.codemap.core.corpus import span_of
    from bamboo.codemap.core.flowview import FlowView
    from bamboo.codemap.core.view import Sites
    from bamboo.codemap.panda import renderedtexts
    from tests.codemap_roots import fixture_roots

    root = tmp_path / "pkg"
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(source)
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": root}), {}))
    modules = [SimpleNamespace(rel_path=module.path, tree=tree) for module, tree in calls.index.trees.items()]
    found = Q.find(modules)
    sites = Sites(Builder(calls, calls.index).build(), calls.index, unheld={})
    flow = FlowView(calls.index)
    reader = renderedtexts.TextsReader(flow, sites)
    with sqleval.queue_writers(Q.registry(found[0])), panda_sql.across_calls(calls):
        runs = list(sqlruns.corpus_runs(modules, calls.index, panda_sql.executions))
        statements, records, _counts = sqlruns.statement_records(flow, iter(runs), reader.records_texts,
                                                                 lambda column: None, lambda column: None)  # fmt: skip
        census = Q.census(found, runs, calls.index, sites.callers_of, span_of)
    Q.with_runs_queued(records, census)
    return Q.with_queued(statements, census), {run.site.span.line: run for run in records}, census


def test_the_build_s_records_read_each_queued_statement_at_its_enqueue_call(tmp_path):
    """R1480 2: the build's statement records go through renderedtexts (texts_at), which has its own DeferredCall
    branches; a QueuedCall takes the other, statement_of at the span it copies from the enqueue call.  Read through the
    build's own door: the lock and the UPDATE at their enqueue calls carry their texts and ``queued``, their run
    records are complete ("literal": each text is a name bound to one string), and the runner's run names the
    topic."""
    statements, by_line, census = _records(tmp_path, _QUEUE)
    assert census.opened == {}
    queued = sorted((one.key.site.span.line, one.text.split()[0], one.queued) for one in statements if one.queued)
    assert queued == [(_line(_QUEUE, "sqlL, varMap, 0"), "SELECT", "async_dataset_update"),
                      (_line(_QUEUE, "sqlU, varMap, 1"), "UPDATE", "async_dataset_update")]  # fmt: skip
    for line, _verb, _topic in queued:
        assert (by_line[line].complete, by_line[line].source, len(by_line[line].statements)) == (True, "literal", 1)
    runner = by_line[_line(_QUEUE, "self.cur.execute(sql + comment")]
    assert (runner.runs_queued, runner.statements) == (("async_dataset_update",), [])
    runner_at = f"pkg/m.py::Misc.async_update:{_line(_QUEUE, 'self.cur.execute(sql + comment')}"
    assert census.stored_by == {"pkg/m.py::Job.propagate": {runner_at}}


_RENDERED = _QUEUE.replace(
    """        else:
            self.cur.execute(sqlU, varMap)
""",
    """        else:
            self.cur.execute(sqlU, varMap)
        sqlT = "UPDATE ATLAS_PANDA.JEDI_Tasks SET queuedTime=CURRENT_DATE " + "WHERE jediTaskID=:jediTaskID"
        if async_params is not None:
            self.insert_to_query_pool(TOPIC, 1, task_id, sqlT, varMap, 2)
""",
)


def _queued_lines(census: Q.Census) -> list[int]:
    return sorted(site.span.line for site in census.queued)


def test_a_queued_text_the_renderings_draw_is_read_rendered_at_its_enqueue_call(tmp_path):
    """R1482: a queued text that is no name bound to one string (here a concatenation) is not one_literal's, so
    texts_at takes the QueuedCall -- renderedtexts' other branch than DeferredCall's.  Its statement carries its whole
    text and ``queued``, its run record is complete and "rendered"; a future pin's assembled text is read so."""
    assert _RENDERED != _QUEUE
    statements, by_line, census = _records(tmp_path, _RENDERED)
    at = _line(_RENDERED, "sqlT, varMap, 2")
    assert census.opened == {} and at in _queued_lines(census)
    (statement,) = [one for one in statements if one.key.site.span.line == at]
    assert (statement.text, statement.queued) == (
        "UPDATE ATLAS_PANDA.JEDI_Tasks SET queuedTime=CURRENT_DATE WHERE jediTaskID=:jediTaskID",
        "async_dataset_update",
    )
    assert (by_line[at].complete, by_line[at].source, len(by_line[at].statements)) == (True, "rendered", 1)



_FETCHED = _QUEUE.replace(
    "            self.insert_to_query_pool(TOPIC, 1, task_id, sqlL, varMap, 0)\n",
    "            self.insert_to_query_pool(TOPIC, 1, task_id, sqlL, varMap, 0)\n"
    "            row = self.cur.fetchone()\n",
)


def _later_runs(source: str) -> list[tuple[Any, Any, Any]]:
    tree = ast.parse(source)
    module = SimpleNamespace(rel_path=_M.path, tree=tree)
    found = Q.find([module])
    index = SimpleNamespace(module_at=lambda path: _M if path == _M.path else None)
    with sqleval.queue_writers(Q.registry(found[0])):
        return list(sqlruns.corpus_runs([module], index, panda_sql.executions))


def test_no_fetch_in_a_later_run_s_region_passes():
    """R1488 1: the fixture's queued calls hold no fetch in their regions; the one function is read."""
    assert Q.refuse_fetch_in_later_regions(_later_runs(_QUEUE)) == 1


def test_a_fetch_in_a_queued_call_s_region_stops_the_build():
    """R1488 1: a fetch after the queued lock lies in its region, so fills and objects would read the lock's rows
    there; the build stops, naming the call and the fetch."""
    assert _FETCHED != _QUEUE
    with pytest.raises(Q.LaterRegionFetchRefused) as refused:
        Q.refuse_fetch_in_later_regions(_later_runs(_FETCHED))
    at = _line(_FETCHED, "sqlL, varMap, 0")
    assert refused.value.sites == [f"{_M.path}:{at} propagate (fetch at {at + 1})"]


_TAILED = _QUEUE + '''

class Lock(Base):
    def take(self, async_params, task_id):
        sqlW = "SELECT nFilesUsed FROM ATLAS_PANDA.JEDI_Datasets WHERE jediTaskID=:jediTaskID FOR UPDATE"
        sqlR = "SELECT nFilesUsed FROM ATLAS_PANDA.JEDI_Datasets WHERE jediTaskID=:jediTaskID"
        sqlU = "UPDATE ATLAS_PANDA.JEDI_Datasets SET nFilesUsed=1 WHERE jediTaskID=:jediTaskID"
        varMap = {":jediTaskID": task_id}
        if async_params is None:
            self.cur.execute(sqlW, varMap)
        else:
            self.cur.execute(sqlR, varMap)
        res = self.cur.fetchone()
        if async_params is not None:
            self.insert_to_query_pool(TOPIC, 1, task_id, sqlU, varMap, 0)
        done = res
        return done
'''


def test_a_queued_call_cuts_no_tail():
    """Run 5's move: the tail of the SELECT in the if's first arm (rows landing after the if) ran to where the other
    arm's region ends, and the queued call ended that region.  sql.tail_of lays the runs that run here, so the tail
    runs past the queued call to the function's end (propagateResultToJEDI's 4234, cut at 4253 before)."""
    tree = ast.parse(_TAILED)
    found = Q.find([SimpleNamespace(rel_path=_M.path, tree=tree)])
    (take,) = [one for one in ast.walk(tree) if isinstance(one, ast.FunctionDef) and one.name == "take"]
    with sqleval.queue_writers(Q.registry(found[0])):
        assert [run.later for run in panda_sql.executions(take)] == [False, False, True]
        tail = panda_sql.tail_of(take, _line(_TAILED, "self.cur.execute(sqlW, varMap)"))
    assert tail == (_line(_TAILED, "res = self.cur.fetchone()"), _line(_TAILED, "return done"))


def test_a_topic_bound_another_way_in_its_defining_module_or_unbound_where_read_opens():
    """R1491 3: every module binding the name is put through the list, the defining one too; and the reading module
    must bind it (a plain import here).  The control: the defining module as written gives the constant."""
    defs_at = Module(Corpus("panda", "panda-server"), "pkg/defs.py")
    user_at = Module(Corpus("panda", "panda-server"), "pkg/user.py")
    user = ast.parse("from pkg.defs import TOPIC\n\n\ndef go(self):\n    self.insert_to_query_pool(TOPIC, 1)\n")
    func = user.body[1]
    assert isinstance(func, ast.FunctionDef)
    call = func.body[0]
    assert isinstance(call, ast.Expr) and isinstance(call.value, ast.Call)
    node = call.value.args[0]
    constants = {"TOPIC": ["async_dataset_update"]}
    plain = ast.parse('TOPIC = "async_dataset_update"\n')
    looped = ast.parse('TOPIC = "async_dataset_update"\nfor TOPIC in ["other_topic"]:\n    pass\n')
    assert Q._topic_why(node, func, user, {defs_at: plain, user_at: user}, constants, set(), {}) == (
        "async_dataset_update", None)
    assert Q._topic_why(node, func, user, {defs_at: looped, user_at: user}, constants, set(), {}) == (
        None, "the topic's name TOPIC has another module-level binding in pkg/defs.py")
    bare = ast.parse("def go(self):\n    self.insert_to_query_pool(TOPIC, 1)\n")
    bare_func = bare.body[0]
    assert isinstance(bare_func, ast.FunctionDef)
    assert Q._topic_why(node, bare_func, bare, {defs_at: plain, user_at: bare}, constants, set(), {}) == (
        None, "the topic's name TOPIC is not bound in its module")


def test_a_writer_whose_callers_are_not_every_one_stops_the_build():
    """R1492: where callers_of(writer) is not complete, its unknown callers are unread calls: the census opens the
    calls it read and the refusal stops the build, naming the stops -- here with no call read and no runner too."""
    with pytest.raises(Q.UnreadWriterCallRefused) as refused:
        Q.refuse_unread_writer_calls(_read(complete=False)[1])
    assert refused.value.sites == ["insert_to_query_pool's callers are not every one: missed:insert_to_query_pool"]
    head = _QUEUE.split("class Job(Base):")[0]
    _tree, found, _runs = _read(head, complete=False)
    assert (found.queued, found.opened, found.runners) == ({}, {}, [])
    with pytest.raises(Q.UnreadWriterCallRefused):
        Q.refuse_unread_writer_calls(found)
