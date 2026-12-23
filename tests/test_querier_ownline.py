"""Which print a line that shows binds is of, and what it says (bamboo.querier.ownline, design 3.15.141), over the map's
own reading of small defs (panda.view.BindPrints)."""

from __future__ import annotations

import ast
import datetime
import textwrap
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.corpus import read_modules, span_of
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import DefKey, Module, SiteKey, to_json
from bamboo.codemap.core.prints import PrintKey, PrintSite, print_site_json
from bamboo.codemap.core.view import Sites
from bamboo.codemap.panda.view import BindPrints
from bamboo.codemap.sql import keys as K
from bamboo.codemap.sql.statement import read_statement, statement_json
from bamboo.querier.ownline import OwnLines, Said
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")
SET = "UPDATE s.tasks SET status=:status WHERE id=:id"
FAR = "UPDATE s.far SET status=:status WHERE far_id=:id"
RUN = 'log.debug({0} + " " + varMap)\nself.cur.execute({0}, varMap)\n'
STATUS, ID = K.ColumnKey(K.TableKey("tasks"), "status"), K.ColumnKey(K.TableKey("tasks"), "id")
LAID = SimpleNamespace(value=lambda column: SimpleNamespace(value=7) if column == ID else None)


class Fixture:
    """One method that prints and runs a statement for each name of *texts*, whose *incomplete* runs may run others."""

    def __init__(self, incomplete: tuple[str, ...] = (), more: str = "", **texts: tuple[str, ...]) -> None:
        body = "".join(RUN.format(name) for name in texts).replace("+ varMap", "+ str(varMap)") + more
        head = "class P:\n    def f(self, varMap, log, x, " + ", ".join(texts) + "):\n"
        source = head + textwrap.indent(body, " " * 8)
        index = read_modules([(M, source.encode())])
        self.flow, def_ = FlowView(index), DefKey(M, "P.f")
        self.runs: dict[str, SiteKey] = {}
        self.prints: dict[str, PrintSite] = {}
        statements, runs, prints = [], [], []
        calls = [one for one in ast.walk(index.trees[M]) if isinstance(one, ast.Call)]
        for node in sorted(calls, key=lambda one: (one.lineno, one.col_offset)):
            key, said = SiteKey(span_of(M, node), "call"), ast.unparse(node.func)
            name = ast.unparse(node.args[0]).split(" ")[0]
            if said == "self.cur.execute":
                self.runs[name] = key
                statements += [read_statement(K.StatementKey(key, K.digest(one)), one, (), lambda column: None)
                               for one in texts[name]]  # fmt: skip
                runs.append({"site": to_json(key), "complete": name not in incomplete})
            elif said == "log.debug":
                parts = [E.Literal(" ") if isinstance(one, E.Constant) else E.Hole(one)
                         for one in _operands(self.flow.expr_of(span_of(M, node.args[0])))]
                self.prints[name] = PrintSite(PrintKey(key, None, 0), def_, "DEBUG", E.Template("concat", tuple(parts)))
                prints.append(self.prints[name])
        fragment = SimpleNamespace(statements=[statement_json(one) for one in statements], statement_runs=runs,
                                   print_sites=[print_site_json(one) for one in prints])  # fmt: skip
        sites: Any = Sites([], index, unheld={})
        pin: Any = SimpleNamespace(
            flow=self.flow, bind_prints=BindPrints.of_fragment(fragment, sites), whole_where=lambda statement: (),
            writes=SimpleNamespace(statements={one.key: one for one in statements}))  # fmt: skip
        self.lines = OwnLines(pin)

    def placed(self, line: str, *names: str) -> list[Any]:
        return [SimpleNamespace(print=self.prints[name], cut=("a", "DEBUG", line)) for name in names]

    def not_of(self, line: str) -> list[str]:
        """The prints the line is surely not of."""
        return [name for name in self.prints if self.lines.not_of(RECORD, self.placed(line, name)[0])]

    def said(self, line: str, *names: str, run: str = "own", record: Optional[Any] = None) -> Optional[Said]:
        return self.lines.said(record or RECORD, self.placed(line, *names), {self.runs[run]}, {ID}, LAID, {STATUS})


RECORD: Any = SimpleNamespace(head="", continuation=())


def _operands(value: Any) -> list[Any]:
    return [*_operands(value.left), *_operands(value.right)] if isinstance(value, E.BinOp) else [value]


def _line(text: str, **binds: Any) -> str:
    return text + " " + str({":" + name: value for name, value in binds.items()})


OURS, OTHERS = _line(SET, status="done", id=7), _line(FAR, status="done", id=7)


@pytest.mark.parametrize("texts", [{"own": (SET,), "far": (FAR,)}, {"far": (FAR,), "own": (SET,)}])
def test_the_text_tells_the_lines_of_one_form_apart(texts: Any) -> None:
    """updateTask_JEDI prints four statements in one form: a line of one may stand at every such print by its shape."""
    pin = Fixture(**texts)
    assert pin.not_of(OURS) == ["far"] and pin.not_of(OTHERS) == ["own"]
    assert set(pin.not_of(_line("UPDATE s.third SET a=:a WHERE b=:b", a=1, b=2))) == {"own", "far"}


def test_a_print_is_dropped_only_where_every_text_of_its_run_is_read() -> None:
    pin = Fixture(incomplete=("far",), own=(SET,), far=(FAR,))
    assert pin.not_of(OURS) == [] and pin.not_of(OTHERS) == ["own"]
    assert Fixture(own=(SET, FAR), far=(FAR,)).not_of(OTHERS) == []  # one of its texts is enough


def test_a_print_that_shows_no_runs_binds_is_never_dropped() -> None:
    pin = Fixture(own=(SET,), far=(FAR,), more='log.debug(x + " " + str(varMap))\n')
    assert "x" in pin.prints and pin.not_of(OURS) == ["far"]
    assert pin.said(OURS, "own") is not None and pin.said(OURS, "own", "x") is None  # any text may stand there


@pytest.mark.parametrize("line", ["no statement at all", SET, SET + " {':status': 'do", "{':id': 7}"])
def test_a_line_that_does_not_read_as_a_statement_with_its_binds_says_nothing(line: str) -> None:
    pin = Fixture(own=(SET,), far=(FAR,))
    assert pin.not_of(line) == [] and pin.said(line, "own") is None


@pytest.mark.parametrize(("text", "line", "row", "sets", "value"), [
    (SET, OURS, True, True, "done"),
    (SET, _line(SET, status="done", id="7"), True, True, "done"),  # by what a line shows, not by its type
    (SET, _line(SET, status="done", id=8), False, True, "done"), (SET, _line(SET, status="done", id=17), False, True, "done"),
    (SET, _line(SET, status="done", id="8"), False, True, "done"),
    (SET, _line(SET, status="done", id="07"), None, True, "done"), (SET, _line(SET, status="done", id=7.0), None, True, "done"),
    (SET, _line(SET, status=None, id=7), True, True, None),
    ("UPDATE s.tasks SET lockedby=:l WHERE id=:id", None, True, False, None),
    ("UPDATE s.tasks SET status=oldstatus WHERE id=:id", None, True, True, None),
    ("UPDATE s.tasks SET (status,a)=(SELECT b,c FROM s.x) WHERE id=:id", None, True, None, None),
    ("UPDATE s.tasks SET status='ready' WHERE id=:id AND status=:old", None, True, True, "ready"),
    ("UPDATE s.tasks SET status=:status WHERE id=:id OR id=:two", None, None, True, "done"),
    ("UPDATE s.tasks SET status=:status WHERE name=:id", None, None, True, "done"),
])  # fmt: skip
def test_an_own_line_says_whose_row_the_run_was_to_take_and_what_to_give(
        text: str, line: Optional[str], row: Optional[bool], sets: Optional[bool], value: Optional[str]) -> None:
    binds = {"status": "done", "id": 7, "l": "x", "old": "running", "two": 8}
    given = {name: held for name, held in binds.items() if ":" + name in text}
    got = Fixture(own=(text,)).said(line or _line(text, **given), "own")
    assert got is not None and (got.row, got.sets, got.value) == (row, sets, value)


def test_an_own_line_gives_the_times_it_sets_by_their_columns() -> None:
    """As they were handed, for owntime; a text that looks like one is none."""
    text = "UPDATE s.tasks SET status=:status,at=:at,made=:t,x=:x WHERE id=:id"
    when = datetime.datetime(2026, 12, 2, 9, 0, 0, 5)
    for more in ({"status": "done"}, {"status": None}):
        got = Fixture(own=(text,)).said(_line(text, **more, at=when, t=when, x="2026-12-02", id=7), "own")
        columns = tuple(K.ColumnKey(K.TableKey("tasks"), name) for name in ("at", "made"))
        assert got is not None and got.times == tuple((column, when) for column in columns)
    plain = Fixture(own=(SET,)).said(OURS, "own")
    assert plain is not None and plain.times == ()


def test_a_line_that_may_be_another_runs_is_no_own_line() -> None:
    twice = Fixture(own=(SET,), again=(SET,))
    assert twice.said(OURS, "own") is not None
    assert twice.said(OURS, "own", "again") is None and twice.said(OURS, "again") is None
    # nor is one where a print's run may run a text that is not read
    assert Fixture(incomplete=("far",), own=(SET,), far=(FAR,)).said(OURS, "own", "far") is None


def test_the_lines_that_go_on_with_a_record_are_read_with_it() -> None:
    first, _, rest = OURS.partition(" WHERE")
    record = SimpleNamespace(head="", continuation=("WHERE" + rest,))
    got = Fixture(own=(SET,)).said(first, "own", record=record)
    assert got is not None and (got.row, got.value) == (True, "done")


def test_a_print_that_shows_the_binds_of_two_runs_speaks_for_both() -> None:
    """One print before an ``if`` whose two sides run a statement each: the map's answers stand in for its reading."""
    pin = Fixture(own=(SET,), far=(FAR,))
    own, far = pin.runs["own"], pin.runs["far"]
    shown = {name: SimpleNamespace(of=of, statement=read_statement(K.StatementKey(own, K.digest(text)), text, (), lambda _: None),
                                   binds={":id": 7}, written={STATUS: value}, computed=frozenset(), unread=())
             for name, of, text, value in (("ours", ("k",), SET, "done"), ("theirs", ("k",), SET, "ready"),
                                           ("no", (), SET, "done"), ("not known", None, SET, "done"))}  # fmt: skip
    shown["unread"] = None  # type: ignore[assignment]

    def asked(first: str, second: str, runs: tuple[Any, ...]) -> tuple[bool, Optional[str]]:
        read = {own: shown[first], far: shown[second]}
        site = pin.prints["own"].key.site
        pin.lines.pin.bind_prints = SimpleNamespace(  # type: ignore[assignment, misc]
            of=lambda run: (SimpleNamespace(print=site, run=run),), read=lambda one, print_, line: read[one.run])
        pin.lines._shows.clear()
        got = pin.lines.said(RECORD, pin.placed(OURS, "own"), set(runs), {ID}, LAID, {STATUS})
        return pin.lines.not_of(RECORD, pin.placed(OURS, "own")[0]), got.value if got else None

    both = (own, far)
    assert asked("no", "no", both) == (True, None) and asked("ours", "no", (own,)) == (False, "done")
    for other in ("ours", "not known", "unread"):
        assert asked("no", other, (own,)) == (False, None) == asked("ours", other, (own,))
    assert asked("ours", "ours", both) == (False, "done") and asked("ours", "theirs", both) == (False, None)


LOCKS, NAMED = "UPDATE s.tasks SET lockedby=:l WHERE id=:id", "UPDATE s.tasks SET status=:status WHERE name=:id"


@pytest.mark.parametrize(("text", "given", "rests"), [
    (SET, {"status": "done", "id": 7}, (("whole", "assumed"),)), (LOCKS, {"l": "x", "id": 7}, (("whole", "assumed"),)),
    ("UPDATE s.tasks SET status=oldstatus WHERE id=:id", {"id": 7}, (("whole", "assumed"),)),
    (NAMED, {"status": "done", "id": 7}, ())])  # fmt: skip
def test_whose_row_it_is_goes_with_what_the_reading_of_the_text_rests_on(text: str, given: Any, rests: Any) -> None:
    fixture = Fixture(own=(text,))
    pin: Any = fixture.lines.pin
    pin.whole_where = lambda statement: (("whole", "assumed"),)
    got = fixture.said(_line(text, **given), "own")
    assert got is not None and got.rests == rests


def test_a_row_is_told_only_where_both_the_line_and_the_laid_row_have_its_id() -> None:
    pin, bare = Fixture(own=(SET,)), SimpleNamespace(value=lambda column: None)
    line = _line(SET, status="done")
    for laid, text in ((bare, line), (LAID, line), (bare, OURS)):
        got = pin.lines.said(RECORD, pin.placed(text, "own"), {pin.runs["own"]}, {ID}, laid, {STATUS})
        assert got is not None and got.row is None and got.value == "done"
