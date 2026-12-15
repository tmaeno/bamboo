"""PATH, increment 7.5 (bamboo.querier.path ``Path.must_prints``): an SQL arm's prints on every way to the runs of the
statements it feeds, today's ``panda/mustprints.py`` ``_on_the_way`` over the sql layer's ``runs_fed_by``
(querier-inc75-design.draft3.md section 2).  The fixture is built as test_querier_path.py builds its own; the prints
are the ``log.info(`` lines, as there."""

from __future__ import annotations

import textwrap
from pathlib import Path as FsPath

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.keys import Module, Span
from bamboo.codemap.core.view import FlowView
from bamboo.codemap.panda.view import StandIn
from bamboo.codemap.sql.view import DB_API_RUNNERS
from bamboo.querier.path import Path
from tests.codemap_roots import FIXTURE, fixture_roots

PACKAGE = "pkg"
FILE = f"{PACKAGE}/m.py"
M = Module(FIXTURE, FILE)

_SOURCE = """\
import logging

log = logging.getLogger(__name__)


class Proxy:
    def run_query(self, sql, var_map):
        self.cur.execute(sql, var_map)
        return self.cur.fetchall()

    def set_status(self, task_id, keep_old):
        var_map = {":jediTaskID": task_id}
        sql = "UPDATE T SET status='paused',"
        if keep_old:
            sql += "oldStatus=status,"
        sql += "modificationTime=CURRENT_DATE WHERE jediTaskID=:jediTaskID "
        log.info("set_status " + sql + str(var_map))
        self.cur.execute(sql, var_map)

    def finish(self, task_id, broken):
        log.info("finish start")
        new_status = "dummy"
        if broken:
            new_status = "broken"
        var_map = {":jediTaskID": task_id}
        sql = "UPDATE T SET modificationTime=CURRENT_DATE"
        if new_status != "dummy":
            sql += ",status=:status"
            var_map[":status"] = new_status
        sql += " WHERE jediTaskID=:jediTaskID "
        log.info("finish " + sql + str(var_map))
        self.cur.execute(sql, var_map)

    def inside(self, c):
        sql = "UPDATE T SET a=1"
        if c:
            sql += ",b=2"
            log.info("inside arm")
        self.cur.execute(sql)

    def nofeed(self, c):
        log.info("nofeed start")
        x = 0
        if c:
            x = 1
            log.info("nofeed arm")
        sql = "SELECT a FROM T"
        log.info("nofeed after")
        self.cur.execute(sql)
        return x

    def unreached(self, c):
        log.info("unreached start")
        sql = "UPDATE T SET a=1"
        if c:
            sql += ",b=2"
            self.cur.execute(sql)
            sql = "UPDATE T SET a=3"
        log.info("unreached after")

    def itself(self, c):
        log.info("itself start")
        sql = "UPDATE T SET a=1"
        if c:
            sql += ",b=2"
            log.info("itself arm")
            self.cur.execute(sql)

    def own_runner(self, c):
        sql = "UPDATE T SET a=1"
        if c:
            sql += ",b=2"
        log.info("own_runner print")
        self.run_query(sql, {})

    def two_runs(self, c, d):
        sql = "UPDATE T SET a=1"
        if c:
            sql += ",b=2"
        if d:
            log.info("two_runs print")
            self.cur.execute(sql)
        else:
            self.run_query(sql, {})
"""


def _line(marker: str) -> int:
    """The line of the first source line holding *marker*."""
    for number, text in enumerate(_SOURCE.splitlines(), 1):
        if marker in text:
            return number
    raise AssertionError(f"no line holds {marker!r}")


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
    stand_in = StandIn(flow, prints, branch_lines=[], table_writers=[])
    return Path(flow, stand_in, sites)


def _stmt(path: Path, marker: str) -> Span:
    """The statement starting at the line holding *marker* (the innermost, as statement_of reads a span)."""
    line = _line(marker)
    text = _SOURCE.splitlines()[line - 1]
    col = len(text) - len(text.lstrip())
    return path.view.statement_of(Span(M, line, col, line, len(text)))


def _lines(sites) -> list[int]:
    return [site.span.line for site in sites]


# --- the carried lock's two shapes (test_codemap_carried.py): the print after the arm joins before -------------------


def test_a_text_piece_s_print_after_the_arm_is_on_every_way_to_its_run(path):
    fed = _stmt(path, 'sql += "oldStatus=status,"')
    assert _lines(path.must_show(fed).before) == []
    assert _lines(path.must_prints(fed)) == [_line('log.info("set_status "')]


def test_a_bind_fill_through_a_local_keeps_the_print_before_and_the_one_after(path):
    fed = _stmt(path, 'new_status = "broken"')
    assert _lines(path.must_prints(fed)) == [
        _line('log.info("finish start")'),
        _line('log.info("finish "'),
    ]


# --- the rule's edges (today's _on_the_way) ----------------------------------------------------------------------


def test_a_print_inside_the_arm_after_the_write_is_kept_where_the_run_s_own_before_would_drop_it(
    path,
):
    fed = path.view.statement_of(_span_after(path, "def inside", 'sql += ",b=2"'))
    run = path.view.statement_of(
        _span_after(path, "def inside", "self.cur.execute(sql)")
    )
    assert _lines(path.must_show(run).before) == []
    assert _lines(path.must_prints(fed)) == [_line('log.info("inside arm")')]


def test_an_arm_feeding_no_statement_has_its_before_alone(path):
    fed = path.view.statement_of(_span_after(path, "def nofeed", "x = 1"))
    assert _lines(path.must_prints(fed)) == [_line('log.info("nofeed start")')]


def test_a_run_the_write_does_not_reach_is_dropped_and_before_stays_alone(path):
    # The arm feeds the run (its first write reaches it); the arm's last write runs after it, so no way from that
    # write reaches the run: no run kept, and the print after the if is not added.
    fed = path.view.statement_of(
        _span_after(path, "def unreached", 'sql = "UPDATE T SET a=3"')
    )
    assert _lines(path.must_prints(fed)) == [_line('log.info("unreached start")')]


def test_a_run_that_is_the_arm_s_statement_itself_is_dropped(path):
    fed = path.view.statement_of(
        _span_after(path, "def itself", "self.cur.execute(sql)")
    )
    assert _lines(path.must_prints(fed)) == [
        _line('log.info("itself start")'),
        _line('log.info("itself arm")'),
    ]


def test_a_run_through_the_corpus_s_own_runner_is_found_by_the_panda_layer_s_names(
    path,
):
    # run_query runs its parameter as its statement: runner_names holds it, so the default finds the run.  The
    # DB-API names alone do not: no run, before alone.
    fed = path.view.statement_of(_span_after(path, "def own_runner", 'sql += ",b=2"'))
    assert _lines(path.must_prints(fed)) == [_line('log.info("own_runner print")')]
    assert _lines(path.must_prints(fed, runners=DB_API_RUNNERS)) == []


def test_a_print_on_the_way_to_one_run_of_two_is_no_must_print(path):
    # The auditor's R89 1 and Q319: the arm feeds a run by execute, after the print, and a run by the corpus's own
    # runner run_query, on the other arm.  The default, the panda layer's runner_names, finds both, and the print
    # is not on every way.  The DB-API names alone find only the first and would keep the print -- why the
    # default is the panda layer's names.
    fed = path.view.statement_of(_span_after(path, "def two_runs", 'sql += ",b=2"'))
    assert _lines(path.must_prints(fed)) == []
    assert _lines(path.must_prints(fed, runners=DB_API_RUNNERS)) == [
        _line('log.info("two_runs print")')
    ]


def _span_after(path: Path, anchor: str, marker: str) -> Span:
    """The span of the first line holding *marker* after the line holding *anchor* (one statement's text)."""
    lines = _SOURCE.splitlines()
    start = _line(anchor)
    for number in range(start, len(lines) + 1):
        text = lines[number - 1]
        if marker in text:
            col = len(text) - len(text.lstrip())
            return Span(M, number, col, number, len(text))
    raise AssertionError(f"no {marker!r} after {anchor!r}")
