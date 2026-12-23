"""T-1 to T-3 joined on (design 3.15.132, (d)), over small pins whose dumps hold the map's real Write, Statement, print
and transactions records: what the pin says of a recorder and its calls, and what the held lines leave of them."""

from __future__ import annotations

import datetime
import textwrap
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import census as C
from bamboo.codemap.core import expr as E
from bamboo.codemap.core import store, view
from bamboo.codemap.core import unheld as U
from bamboo.codemap.core.callsites import Builder, def_json, defs_in_order, site_json
from bamboo.codemap.core.keys import (
    AttributeKey,
    DefKey,
    Module,
    ModuleBody,
    SiteKey,
    Span,
)
from bamboo.codemap.core.models import (
    KEYS_SCHEMA,
    Anchor,
    DistributionStamp,
    EndWay,
    FunctionPrintsNode,
    FunctionTransactions,
    MapFragment,
    PrintStatement,
    TableRecord,
    ThroughEnd,
)
from bamboo.codemap.panda import archive
from bamboo.codemap.panda import histories as HM
from bamboo.codemap.panda import premises as MP
from bamboo.codemap.panda import recorded as RD
from bamboo.codemap.panda import speccolumns as SC
from bamboo.codemap.panda import view as PV
from bamboo.codemap.panda import writes as MW
from bamboo.codemap.panda import writesreader as WR
from bamboo.codemap.sql import keys as SK
from bamboo.codemap.sql.statement import Deferred, read_statement, statement_json
from bamboo.querier import contract as CT
from bamboo.querier import ownwrite, pinviews, positive, stayed, stays
from bamboo.querier.laidrows import HistoryRow, RowsToken
from bamboo.querier.ran import MAY_BE_THIS_ROW, THIS_ROW
from tests.codemap_roots import FIXTURE, fixture_roots

M = Module(FIXTURE, "pkg/m.py")
STATUS = AttributeKey(DefKey(M, "Spec"), "status")
TASKS, LOG = SK.TableKey("tasks"), SK.TableKey("tasks_log")
UPDATE = "UPDATE tasks SET status=:s WHERE id=:id"
GUARDED = UPDATE + " AND status=:o"
COPY = "INSERT INTO tasks_log (id,status) SELECT id,status FROM tasks WHERE id=:id"
VALUES = "INSERT INTO tasks_log (id,status) VALUES (:id,:s)"
#: the tables the DDL creates: a Write on any other leaves every list of writers open
DECLARED = [TableRecord(name=table.name, key=["id"], schema_names=["S"]) for table in (TASKS, LOG)]
#: the text each marked run executes, and the table it writes
TEXTS = {"COPY": (COPY, LOG), "COPY2": (COPY, LOG), "STRAIGHT": (UPDATE, TASKS), "MAYBE": (GUARDED, TASKS),
         "OUTER": (UPDATE, TASKS), "COUNTED": (GUARDED, TASKS), "FIRST": (UPDATE, TASKS), "SECOND": (UPDATE, TASKS),
         "ENDED": (UPDATE, TASKS), "NESTED": (UPDATE, TASKS), "AFTER": (UPDATE, TASKS),
         "BORN": ("INSERT INTO tasks (id,status) VALUES (:id,:s)", TASKS)}  # fmt: skip
RECORD = """\
        def record(self, key):
            log.info("R1")
            given = {":id": key}
            self.cur.execute("COPY", given)
            log.info("R2")
"""
CALLERS = """\
        def straight(self, task):
            log.info("S1")
            self.cur.execute("STRAIGHT", {":id": task})
            self.record(task)
            log.info("S2")

        def maybe(self, task):
            log.info("M1")
            self.cur.execute("MAYBE", {":id": task})
            self.record(task)
            log.info("M2")

        def outer(self, task):
            self.cur.execute("OUTER", {":id": task})
            self.maybe(task)

        def counted(self, task):
            log.info("C1")
            self.cur.execute("COUNTED", {":id": task})
            if self.cur.rowcount > 0:
                self.record(task)
            log.info("C2")

        def twice(self, task):
            self.cur.execute("FIRST", {":id": task})
            self.cur.execute("SECOND", {":id": task})
            self.record(task)

        def ended(self, task):
            log.info("E1")
            self.cur.execute("ENDED", {":id": task})
            self.conn.commit()
            self.record(task)
            log.info("E2")

        def nested(self, task):
            self.cur.execute("NESTED", {":id": task})
            self.straight(task)
            self.record(task)

        def after(self, task):
            self.cur.execute("AFTER", {":id": task})
            self.record(task)
            self.cur.execute("AFTER", {":id": task})

        def bare(self, task):
            self.record(task.id)
"""
HEAD = """\
    import logging

    log = logging.getLogger("m")

    class Spec:
        status = None

    class Proxy:
        def born(self, task):
            self.cur.execute("BORN", {":id": task})

"""


class Pin:
    """A small pin: its tree, and the views over a dump of it whose records *views* may be asked to change."""

    def __init__(self, at: Path, record: str = RECORD, callers: str = CALLERS) -> None:
        self.root, self.at = at / "pin", at
        package = self.root / "pkg"
        package.mkdir(parents=True)
        source = textwrap.dedent(HEAD + record + "\n" + callers)
        (package / "__init__.py").write_text("")
        (package / "m.py").write_text(source)
        self.lines = source.splitlines()
        self.calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": package}), {}))
        self.built = Builder(self.calls, self.calls.index).build()
        self.runs = {word: [one for one in self.built if (one.callee or {}).get("attr") == "execute"
                            and f'"{word}"' in self.lines[one.site.span.line - 1]] for word in TEXTS}  # fmt: skip

    def line(self, text: str) -> int:
        return next(number for number, line in enumerate(self.lines, 1) if text in line)

    def _prints(self) -> list[FunctionPrintsNode]:
        held = []
        for key, record in self.calls.index.records.items():
            end = record.span.end_line
            lines = [number for number in range(record.span.line, end + 1) if "log.info" in self.lines[number - 1]]
            if record.kind != "class" and lines:
                owner = f"pkg/m.py::{key.qualname}"
                held.append(FunctionPrintsNode(
                    name=FunctionPrintsNode.make_name("panda", owner), map_id="panda", derived_from="x", owner=owner,
                    function=key.qualname.split(".")[-1], count=len(lines),
                    statements=[PrintStatement(line=one, level="info") for one in lines],
                    anchor=Anchor(package="pkg", file="pkg/m.py", line_start=record.span.line,
                                  line_end=end)))  # fmt: skip
        return held

    def views(self, *, aside: str = "", if_changed: str = "", copy: str = COPY, born: str = TEXTS["BORN"][0],
              runs_at: str = "", queued: str = "", filled: str = "", scope: Any = None, more: Sequence[str] = (),
              values: Optional[dict[str, MW.WriteValue]] = None, through: Sequence[FunctionTransactions] = (),
              status: Optional[dict[str, str]] = None, **parts: Any) -> pinviews.PinViews:  # fmt: skip
        """*aside*, *runs_at*, *queued*: the word of the text put aside, each way the map says so; *if_changed*: of one
        that may leave the status out; *filled*: of one whose schema's name the code fills in; *copy*: the history
        INSERT's text; *born*: the text that makes a row of the tasks; *scope*: where its Writes stand; *more*: texts
        beside it at the recorder's one call; *values*: what a word's statement sets the status to, where the map reads
        it; *through*: transactions records beside that of the one def with a commit; *status*: the premise keys the
        build checked, with what it found; *parts*: records of the dump beside these."""
        statements, writes = [], []
        for word, (text, table) in TEXTS.items():
            for run in self.runs[word]:
                text = text.replace("UPDATE ", "UPDATE {}.") if word == filled else text
                for number, each in enumerate(
                        (copy, *more) if word == "COPY" else (born,) if word == "BORN" else (text,)):  # fmt: skip
                    read = read_statement(SK.StatementKey(run.site, SK.digest(f"{word}{number}")), each, (),
                                          lambda column: None)  # fmt: skip
                    read = replace(read, deferred=Deferred("sqls", "log") if word == aside else None,
                                   queued="a topic" if word == queued else None)  # fmt: skip
                    statements.append(statement_json(read))
                    copied = " SELECT " in each
                    kind = "copy" if copied else "insert" if each.startswith("INSERT") else "update"
                    set_to = {"status": MW.WriteValue("runtime", bind=None if copied else ":s")}
                    if values and word in values:
                        set_to["status"] = values[word]
                    if kind != "update":
                        set_to["id"] = MW.WriteValue("runtime", E.Other("SQL", "ID") if copied else None,
                                                     bind=None if copied else ":id")  # fmt: skip
                    at: Any = scope if scope is not None and table == LOG else run.scope
                    writes += [MW.write_json(MW.Write(
                        run.site, at, None, None, kind, value,
                        columns=(SK.ColumnKey(table, column),), table=table, statement=read.key,
                        if_changed=word == if_changed, persisted_open=(),
                        runs_at=run.site if word == runs_at and column == "status" else None))
                        for column, value in set_to.items()]  # fmt: skip
        census = C.CensusStamp(C.UNHELD_REFERENCES, C.OVER[C.UNHELD_REFERENCES], U.FORMS,
                               C.BOUNDARIES[C.UNHELD_REFERENCES], 0, ())  # fmt: skip
        index = self.calls.index
        commits = [number for number, line in enumerate(self.lines, 1) if "commit()" in line]
        path = self.at / "map.json"
        path.write_text(store.factored_json(MapFragment(
            map_id="panda", derived_from=f"source-root:{self.root}", keys_schema=KEYS_SCHEMA,
            distributions=[DistributionStamp(system="test", distribution="fixture", packages=["pkg"])],
            call_sites=[site_json(one) for one in self.built], defs=[def_json(one) for one in defs_in_order(index)],
            censuses=[C.census_json(census)], statements=statements, writes=writes, function_prints=self._prints(),
            hand_ins=view.hand_ins_json(view.Sites(self.built, index, unheld={}), status or {}),
            transactions=[FunctionTransactions(owner="pkg/m.py::Proxy.ended", commits=commits, through=[]), *through],
            write_premises=[MP.premise_json(MP.Premise(key, "holds", 1)) for key in (
                MP.NO_WALKED_PAST_STORES, MP.NO_WALKED_PAST_SQL, MP.PLUGIN_INTERFACE)],
            archive=archive.facts(),  # read, and naming no table of this pin
            spec_columns=[SC.spec_column_json(SC.SpecColumn(STATUS, SK.ColumnKey(TASKS, "status"), SC.ROW))],
            class_families=[WR.family_json(WR.ClassFamily(DefKey(M, "Spec"), (DefKey(M, "Spec"),),
                                                          (DefKey(M, "Spec"),)))],
            **{"tables": DECLARED, **parts})))  # fmt: skip
        return pinviews.opened([path], self.root, keys=frozenset({KEYS_SCHEMA}))


@pytest.fixture(scope="module")
def pin(tmp_path_factory: pytest.TempPathFactory) -> Pin:
    return Pin(tmp_path_factory.mktemp("stayed"))


HISTORY = SimpleNamespace(table=LOG, row_key=(SK.ColumnKey(LOG, "id"),))


def _recorders(views: pinviews.PinViews, history: Any = HISTORY) -> stayed.Recorders:
    return stayed.Recorders(views, STATUS, history)


def _name(one: Any) -> str:
    target = one.target if isinstance(one, stayed.Recording) else one
    return str(target.def_.qualname.split(".")[-1])


def _said(got: stayed.Recorders) -> dict[str, tuple[int, bool, Optional[str]]]:
    """Per calling def: how many statements its call may record, whether it is alone, and how a row is shown."""
    return {_name(one): (len(one.statements), one.alone is not None, one.matched.how if one.matched else None)
            for one in got.recordings}  # fmt: skip


def _value(target: stayed.Target) -> Optional[tuple[str, Optional[str]]]:
    return None if target.holds is None else (target.holds.value.name, target.holds.value.attribute)


# --- the recorders, and what names their rows -------------------------------------------------------------------------


def test_a_recorder_and_the_parameter_that_names_its_row_are_found_by_form(pin: Pin) -> None:
    """By the table it writes, and by what fills the row key's bind: no name of a def or a parameter is known here."""
    got = _recorders(pin.views())
    (target,) = got.own_targets
    assert _name(target) == "record" and _value(target) == ("key", None) and got.whole and got.unread == ()
    values = {_name(one): _value(one.target) for one in got.recordings}
    assert values["straight"] == ("task", None) and values["bare"] == ("task", "id") and len(values) == 8
    # no def writes the table: no recorder, and no call
    other = SimpleNamespace(table=SK.TableKey("elsewhere"), row_key=HISTORY.row_key)
    assert _recorders(pin.views(), other).recordings == []


def test_a_target_has_the_prints_before_it_and_those_past_it(pin: Pin) -> None:
    got = _recorders(pin.views())
    for one, before, past in ((got.own_targets[0], "R1", "R2"),
                              (next(one.target for one in got.recordings if _name(one) == "counted"), "C1", "C2")):
        assert {key.span.line for key in one.before} == {pin.line(before)}
        assert {key.span.line for key in one.past} == {pin.line(past)}


def _of_body(at: Path, *body: str, head: str = "self, key, other=None", callers: str = CALLERS) -> stayed.Recorders:
    record = "".join(f"            {line}\n" for line in body)
    return _recorders(Pin(at, f"        def record({head}):\n{record}", callers).views())


RUN = 'self.cur.execute("COPY", given)'


@pytest.mark.parametrize(("body", "value", "sure"), [
    (['given = {":id": None}', "if other:", '    given[":id"] = key', RUN], "key", False),  # beside it a constant
    (['given = {":id": key}', "if other:", '    given[":id"] = other', RUN], None, None),  # two names
    (['given = {":id": key}', "if other:", '    given[":id"] = int(other)', RUN], None, None),  # and a form not read
    (['given = {":id": 3}', RUN], None, None),  # no name
    (['given = {":id": key}', "self.born(given)", RUN], None, None),  # another def may fill it: not whole
    (['self.cur.execute("COPY2", {":id": key})', 'self.cur.execute("COPY", {":id": key})'], "key", True),
    (['self.cur.execute("COPY2", {":id": other})', 'self.cur.execute("COPY", {":id": key})'], None, None),  # two rows
    (['given = {":id": None}', "if other:", '    given[":id"] = key', 'self.cur.execute("COPY2", given)',
      'self.cur.execute("COPY", {":id": key})'], "key", False),  # one of two may store the constant
    (['given = {":id": None}', "if other:", '    given[":id"] = key', 'self.cur.execute("COPY", given)',
      'self.cur.execute("COPY2", {":id": key})'], "key", False),
], ids=["constant", "two-names", "form", "no-name", "not-whole", "two-inserts", "two-rows", "one-of-two",
        "the-other"])  # fmt: skip
def test_the_row_is_named_where_one_expression_fills_the_bind(
        tmp_path: Path, body: list[str], value: Optional[str], sure: Optional[bool]) -> None:  # fmt: skip
    """R1851 2: a run that stored the constant wrote another row, and its lines name this one all the same."""
    got = _of_body(tmp_path, *body)
    assert {_value(one) for one in got.own_targets} == {None if value is None else (value, None)}
    assert {one.holds.sure if one.holds else None for one in got.own_targets} == {sure}
    assert _value(next(one.target for one in got.recordings if _name(one) == "straight")) == (
        None if value is None else ("task", None))  # fmt: skip


def test_an_insert_put_aside_has_no_say_in_what_names_the_row_of_the_others(tmp_path: Path) -> None:
    made = Pin(tmp_path, RECORD.replace('            log.info("R2")\n', """\
            self.cur.execute("COPY2", {":id": 3})
            log.info("R2")
"""))
    assert _value(_recorders(made.views(aside="COPY2")).own_targets[0]) == ("key", None)
    assert {_value(one) for one in _recorders(made.views()).own_targets} == {None}


def test_a_constant_stored_under_a_key_that_is_computed_may_stand_as_the_row_key(tmp_path: Path) -> None:
    """R1851 2: record_job_status_change turns "NULL" into None under every key of its dict."""
    lines = ['log.info("R1")', 'given = {":id": key}', "for one in given:", '    if given[one] == "NULL":',
             "        given[one] = None", 'self.cur.execute("COPY", given)', 'log.info("R2")']  # fmt: skip
    got = _of_body(tmp_path, *lines)
    (own,) = got.own_targets
    assert _value(own) == ("key", None) and own.holds is not None and not own.holds.sure
    assert _value(next(one.target for one in got.recordings if _name(one) == "straight")) == ("task", None)


@pytest.mark.parametrize("body", [
    ["if other:", "    key = int(other)"], ["key = int(key)"], ["for key in other:", "    log.info(key)"],
], ids=["on-one-arm", "on-every-way", "in-a-loop"])  # fmt: skip
def test_a_parameter_bound_again_is_not_what_the_call_handed(tmp_path: Path, body: list[str]) -> None:
    """R1851 3: the INSERT takes the name as it then stands, and the recorder's own lines are read by that."""
    got = _of_body(tmp_path, *body, 'self.cur.execute("COPY", {":id": key})')
    assert _value(got.own_targets[0]) == ("key", None)
    assert {_value(one.target) for one in got.recordings} == {None}


def test_a_name_of_the_recorder_that_is_no_parameter_is_not_looked_for_in_the_call(tmp_path: Path) -> None:
    got = _of_body(tmp_path, "one = int(key)", 'self.cur.execute("COPY", {":id": one})')
    assert _value(got.own_targets[0]) == ("one", None) and {_value(one.target) for one in got.recordings} == {None}


def test_a_row_named_by_an_attribute_of_the_parameter_is_not_named_at_the_calls(tmp_path: Path) -> None:
    """What the call hands is the object, and the row is its attribute's: the call's own lines name it by neither."""
    got = _of_body(tmp_path, 'self.cur.execute("COPY", {":id": key.id})')
    assert _value(got.own_targets[0]) == ("key", "id")
    assert {_value(one.target) for one in got.recordings} == {None}


@pytest.mark.parametrize("copy", [
    "INSERT INTO tasks_log (id,status) SELECT id,status FROM tasks WHERE id>:id",
    "INSERT INTO tasks_log (id,status) SELECT id,status FROM tasks WHERE id=:id AND status=:s",
    "INSERT INTO tasks_log (id,status) SELECT id,status FROM tasks WHERE name=:id",  # another column than the key's
])
def test_a_row_key_not_read_names_no_line(pin: Pin, copy: str) -> None:
    got = _recorders(pin.views(copy=copy))
    assert {_value(one) for one in got.own_targets} == {_value(one.target) for one in got.recordings} == {None}


def test_every_text_the_insert_may_run_has_its_say(pin: Pin) -> None:
    """One call, two texts: the row is named where both name it, by the same column or by the value handed over."""
    unread = "INSERT INTO tasks_log (id,status) SELECT id,status FROM tasks WHERE id>:id"
    for texts in ((COPY, unread), (unread, COPY)):
        assert _value(_recorders(pin.views(copy=texts[0], more=texts[1:])).own_targets[0]) is None
    both = _recorders(pin.views(more=[VALUES]))
    assert len(both.own_targets) == 1 and _value(both.own_targets[0]) == ("key", None)
    # a row named by two columns is not named by the bind of one
    two = SimpleNamespace(table=LOG, row_key=(*HISTORY.row_key, SK.ColumnKey(LOG, "status")))
    views = pin.views(copy=VALUES)
    filled: Any = views.writes
    filled.writes = [replace(one, value=replace(one.value, bind=":id")) if one.value.bind == ":s" else one
                     for one in filled.writes]  # fmt: skip
    assert _value(_recorders(views, two).own_targets[0]) is None is not _value(_recorders(views).own_targets[0])
    # an UPDATE by the row's key took the copied row, and nothing says so of a value handed over
    assert _said(both)["straight"] == (1, True, None) == _said(_recorders(pin.views(copy=VALUES)))["straight"]


# --- the calls --------------------------------------------------------------------------------------------------------


def test_each_call_says_what_it_may_record_and_how_that_is_shown(pin: Pin) -> None:
    assert _said(_recorders(pin.views())) == {
        "straight": (1, True, ownwrite.BY_IDENTITY), "maybe": (1, True, None), "counted": (1, True, ownwrite.COUNTED),
        "twice": (1, True, ownwrite.BY_IDENTITY), "bare": (0, False, None),
        "ended": (0, False, None),  # its commit stands between
        "nested": (1, False, ownwrite.BY_IDENTITY),  # a def it calls writes the row after its own statement
        "after": (1, True, ownwrite.BY_IDENTITY)}  # fmt: skip
    # one that may leave the status out hides nothing before it
    assert _said(_recorders(pin.views(if_changed="SECOND")))["twice"] == (2, True, None)
    assert _said(_recorders(pin.views(if_changed="STRAIGHT")))["straight"] == (1, False, ownwrite.BY_IDENTITY)


def test_a_value_handed_over_may_be_written_after_the_call(pin: Pin) -> None:
    assert _said(_recorders(pin.views(copy=VALUES)))["after"] == (1, False, None)


def test_a_recorder_that_may_write_the_row_itself_leaves_no_call_alone(tmp_path: Path) -> None:
    got = _of_body(tmp_path, "self.born(key)", 'self.cur.execute("COPY", {":id": key})')
    assert {alone for _, alone, _ in _said(got).values()} == {False}


@pytest.mark.parametrize("how", ["aside", "runs_at", "queued"])
def test_an_insert_put_aside_leaves_no_call_alone(pin: Pin, how: str) -> None:
    """R1792 3: the row is written when the runner comes to it, whatever stands before the call."""
    got = _recorders(pin.views(**{how: "COPY"}))  # type: ignore[arg-type]
    assert {alone for _, alone, _ in _said(got).values()} == {False} and got.own_targets == []


def _through(def_: str, line: int, **more: Any) -> FunctionTransactions:
    end = ThroughEnd(line=line, ends=(EndWay(kind="commit", way=("f:1",)),), **more)
    return FunctionTransactions(owner=f"pkg/m.py::Proxy.{def_}", through=[end])


def test_a_call_that_may_end_the_transaction_opens_who_wrote_last_and_drops_no_statement(pin: Pin) -> None:
    """3.15.135: it may have ended nothing, so the statement before it may still be the one recorded."""
    at = pin.line('"STRAIGHT"')
    before, own, call, after = at - 1, at, at + 1, at + 2
    for line, alone in ((before, True), (own, False), (call, False), (after, True)):
        got = _said(_recorders(pin.views(through=[_through("straight", line)])))
        assert got["straight"] == (1, alone, ownwrite.BY_IDENTITY) and got["counted"][1]
    # on every way from the statement to the call
    got = _said(_recorders(pin.views(through=[_through("counted", pin.line('"COUNTED"') + 1)])))
    assert got["counted"] == (1, False, ownwrite.COUNTED) and got["straight"][1]
    # where the end comes at no one statement, anywhere in the def; and where a record was made with no call read, in
    # every def
    assert not _said(_recorders(pin.views(through=[_through("straight", after, leaves=True)])))["straight"][1]
    unread = pin.views(through=[FunctionTransactions(owner="pkg/m.py::elsewhere")])
    assert {alone for _, alone, _ in _said(_recorders(unread)).values()} == {False}


def test_an_assumption_is_told_by_its_premise_key_where_it_has_one(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    """The map ties a closing rule to its key (core.closing); one with none keeps its own name and has no verdict."""
    views = pin.views()
    monkeypatch.setattr(type(views.path), "alone", lambda *_, **__: ("select_reads_only",
                                                                    "outside_calls_back_only_handed"))  # fmt: skip
    rests = {one.alone for one in _recorders(views).recordings}
    assert rests == {(("no_runtime_methods", None), ("outside-calls-back-only-handed", "assumed"),
                      ("select_reads_only", None))}  # fmt: skip


def test_the_calls_are_whole_only_where_every_list_is(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    assert not _recorders(pin.views(born=UPDATE)).whole  # no INSERT into the tasks is known
    assert not _recorders(pin.views(scope=ModuleBody(M))).whole  # an INSERT outside every def, which no call list holds
    views = pin.views()
    real = views.sites.callers_of
    monkeypatch.setattr(views.sites, "callers_of", lambda def_: SimpleNamespace(
        calls=real(def_).calls, premises=("a list",), complete=False, closed_by=()))  # fmt: skip
    got = _recorders(views)
    assert not got.whole and ("a list", None) in got.premises and len(got.recordings) == 8


def test_what_a_recorders_caller_list_rests_on_is_told(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    """3.15.138: a call of the recorder's name that a closing rule closed is no call of it, by that rule."""
    views = pin.views()
    before, real = _recorders(views), views.sites.callers_of
    rules = ("no_runtime_methods", "object_init_runs_nothing", "outside_calls_back_only_handed")
    monkeypatch.setattr(views.sites, "callers_of", lambda def_: replace(real(def_), closed_by=rules))
    got = _recorders(views)
    assert got.whole and set(got.premises) - set(before.premises) == {
        ("no_runtime_methods", None), ("outside-calls-back-only-handed", "assumed")}  # fmt: skip


@pytest.mark.parametrize("op", ["insert", "merge"])
def test_an_insert_whose_table_is_not_read_may_be_one_more_recorders(pin: Pin, op: str) -> None:
    """R1833: that nothing says it writes the history is no sign that it does not.  A table the text leaves out and the
    map reads all the same (a parameter's default) is read."""
    for how in ("read", "a Write with no table", "no Write"):
        views: Any = pin.views()
        key, text = next((key, one) for key, one in views.writes.statements.items() if one.op == "insert"
                         and one.tables[0].table == TASKS)  # fmt: skip
        views.writes.statements[key] = replace(text, op=op, tables=())
        views.writes.writes = [replace(one, table=None, columns=()) if one.statement == key and how != "read" else one
                               for one in views.writes.writes if one.statement != key or how != "no Write"]  # fmt: skip
        got = _recorders(views)
        assert (got.unread, got.whole) == (((), True) if how == "read" else ((key,), False))


def test_the_premises_name_what_the_lists_and_the_value_rest_on(pin: Pin) -> None:
    views: Any = pin.views()
    writers, real = views.writes.writers_of(STATUS), views.fills_of
    views.fills_of = lambda text, bind: replace(real(text, bind), premises=(("a fill", "holds"),))
    got = _recorders(views)
    assert writers.statements_assumed and set(writers.statements_assumed) <= set(got.premises)
    # R1853 1: that no other client put the row in is a key of its own, which the contract lists from v0.10.13 on
    ours = (stayed.HISTORY_ROWS, "assumed")
    assert ours in got.premises and positive.stand([ours], None, {}).stands
    assert ("a fill", "holds") in got.premises and (PV.FILLED_STAYS, "assumed") not in got.premises
    # that the copied row's WHERE is read whole is one more where the code fills a part of the text
    filled = _recorders(pin.views(copy=COPY.replace("FROM tasks", "FROM {}.tasks")))
    assert (PV.FILLED_STAYS, "assumed") in filled.premises and _value(filled.own_targets[0]) == ("key", None)


def test_what_the_calls_kept_rest_on_is_in_the_answers_premises(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    """R1856: a claim that names one statement rests on every call kept, and reads the answer's list alone."""
    stays_put = (PV.FILLED_STAYS, "assumed")
    for filled in ("", "STRAIGHT"):
        got = _only(pin, "straight", filled=filled)
        assert [one.matched and one.matched.how for one in got.recordings] == [ownwrite.BY_IDENTITY]
        answer = _of_row(got, _Lines(pin, monkeypatch, *S))
        assert answer.recorded.one is not None and stays_put not in got.premises
        assert (stays_put in answer.premises) == bool(filled) and ("no_runtime_methods", None) in answer.premises
        # a rule's name is no premise's key: a claim on it is withheld
        assert ("no_runtime_methods", positive.NO_VERDICT) in positive.stand(answer.premises, None, {}).withheld


COPIED, HANDED = (HM.Derivation(HM.COPIED),), (HM.Derivation(HM.PARAMETER),)


def _record(views: pinviews.PinViews, derived: tuple[HM.Derivation, ...] = COPIED, **parts: Any) -> Any:
    """A followed history of the status whose record names every write of it, but for *parts*; one ``between`` entry is
    its kinds."""
    writes = tuple({one.site for one in views.writes.writers_of(STATUS).writes})
    between = tuple(SimpleNamespace(write=writes[0], kinds=kinds) for kinds in parts.pop("between", ()))
    said = {"writes": writes, "between": between, "unrecorded": (), "not_read": (), "row_not_shown": (), **parts}
    return SimpleNamespace(attribute=STATUS, derivations=derived, recorded=SimpleNamespace(**said))


def test_a_history_is_taken_at_its_word_only_where_no_write_is_excepted(pin: Pin) -> None:
    """3.15.136: one write whose row may be missing or false is enough, whichever row is asked about."""
    views = pin.views()
    assert views.record_holds(_record(views)) == "assumed" == views.record_holds(_record(views, HANDED))
    for more in ({"unrecorded": ("a write",)}, {"not_read": ("a write",)}, {"row_not_shown": ("a write",)},
                 {"between": [("commit",)]},
                 {"between": [("commit", "rollback")]}, {"between": [("rollback",), ("commit",)]}):
        assert views.record_holds(_record(views, **more)) == "broken"
    # undone and then copied from the row, the history says what the row holds; handed over, it says what was undone
    undone: dict[str, Any] = {"between": [("rollback",)]}
    assert views.record_holds(_record(views, **undone)) == "assumed"
    assert views.record_holds(_record(views, HANDED, **undone)) == "broken"
    assert views.record_holds(_record(views, COPIED + HANDED, **undone)) == "broken"


@pytest.mark.parametrize("why", RD.WHYS)
def test_a_write_whose_ways_are_not_read_is_excepted_whatever_the_reason(pin: Pin, why: str) -> None:
    """One on a table the DDL does not create among them (keys 0.45.41): its rows may be the class's."""
    views = pin.views()
    unread = RD.NotRead(pin.runs["STRAIGHT"][0].site, None, why)
    assert views.record_holds(_record(views, not_read=(unread,))) == "broken"


def test_a_history_whose_writes_are_not_all_read_is_not_taken_at_its_word(pin: Pin) -> None:
    views = pin.views()
    named = _record(views).recorded.writes
    assert len(named) > 1 and views.record_holds(_record(views, writes=named[1:])) == "broken"
    unread = SimpleNamespace(attribute=STATUS, derivations=COPIED, recorded=None)
    assert views.record_holds(unread) == "broken"
    # a store into the object is no statement: the one that flushes it is, and stands in the list
    history, more, writers = _record(views), pin.views(), views.writes.writers_of(STATUS)
    store = replace(writers.writes[0], site=SiteKey(Span(M, 1, 0, 1, 1), "call"), statement=None)
    held = SimpleNamespace(writes=(*writers.writes, store), statements_complete=True)
    more.writes = SimpleNamespace(writers_of=lambda attribute: held)  # type: ignore[assignment]
    assert more.record_holds(history) == "assumed"
    views = pin.views(born=UPDATE)  # no INSERT into the tasks is known: the list of statements is open
    assert not views.writes.writers_of(STATUS).statements_complete
    assert views.record_holds(_record(views)) == "broken"


def test_a_broken_history_withholds_the_whole_answer(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    """What names the call and the statement rests on the row that begins the stay, so the one pair withholds both."""
    begins = replace(_begins(), premises=(("status-log-records-commits", "broken"),))
    lines: Any = _Lines(pin, monkeypatch, *S)
    answer = _only(pin, "straight").of_row(begins, lines, datetime.timedelta(seconds=1), ())
    assert answer.recorded.one is not None
    withheld = positive.stand(answer.premises, None, {}).withheld
    assert ("status-log-records-commits", positive.BROKEN) in withheld
    stop = positive.stop("TIMELINE", (), [("status-log-records-commits", positive.BROKEN)])
    assert stop is not None and stop["stop"]["form"] == CT.PREMISE_NOT_HELD


def test_what_a_calls_match_rests_on_goes_with_the_call(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    got = _only(pin, "straight", "counted")
    rests = (("a premise", "assumed"),)
    got.recordings = [replace(one, matched=ownwrite.Matched(one.matched.how, rests)) if one.matched else one
                      for one in got.recordings]  # fmt: skip
    answer = _of_row(got, _Lines(pin, monkeypatch, *S))
    assert [(call.matched, call.rests) for call in answer.recorded.calls] == [
        (ownwrite.BY_IDENTITY, rests), (ownwrite.COUNTED, rests)]  # fmt: skip


# --- what the lines leave ---------------------------------------------------------------------------------------------

AT = datetime.datetime(2026, 12, 1, 12)
ASIDE = "it names another"


def _begins() -> stays.Beginning:
    row = HistoryRow("done", AT, RowsToken(1, "rows.json", "/x"), "host")
    before = HistoryRow("running", AT - datetime.timedelta(hours=1), RowsToken(1, "rows.json", "/w"), "host")
    return stays.Beginning(row, 1, (before, row), (("log", "assumed"),))


class _Lines:
    """HeldLines' face over (print or prints, second, whose row it is said to be), with what row_said was asked."""

    identity, laid = ("the id",), "the laid rows"

    def __init__(self, pin: Pin, monkeypatch: pytest.MonkeyPatch, *lines: tuple[str, float, str], host: str = "host",
                 files: Sequence[str] = ()) -> None:  # fmt: skip
        self.asked: list[tuple[Any, ...]] = []
        self._held, said = [], {}
        for number, (where, second, row) in enumerate(lines):
            sites = frozenset(self._site(pin, word) for word in where.split("+"))
            record = SimpleNamespace(machine=host, file=files[number] if files else "f", offset=number, token=number,
                                     time=AT + datetime.timedelta(seconds=second))  # fmt: skip
            self._held.append(SimpleNamespace(sites=sites, placed=(f"placed {number}",), removed=(f"less {number}",),
                                              record=record))  # fmt: skip
            said[id(record)] = row

        def row_said(record: Any, *args: Any, **more: Any) -> tuple[str, Any]:
            self.asked.append((*args, more))
            return said[id(record)], SimpleNamespace(premises=("tied", "by"), verdicts=(("by", "assumed"),))

        monkeypatch.setattr(stayed, "row_said", row_said)

    @staticmethod
    def _site(pin: Pin, word: str) -> SiteKey:
        line = pin.line(f'"{word}"')
        found: SiteKey = next(one.site for one in pin.built if one.site.span.line == line)
        return found

    def at(self, sites: Any) -> Any:
        self.wanted = sites
        return self._held


def _of_row(got: stayed.Recorders, lines: Any) -> stayed.Stayed:
    return got.of_row(_begins(), lines, datetime.timedelta(seconds=1), (("key", "assumed"),))


def _only(pin: Pin, *names: str, **more: Any) -> stayed.Recorders:
    got = _recorders(pin.views(**more))
    got.recordings = [one for one in got.recordings if _name(one) in names]
    return got


def _kept(got: stayed.Recorders, answer: stayed.Stayed) -> dict[str, int]:
    """Per calling def the passes left to its call."""
    names = {one.site: _name(one) for one in got.recordings}
    return {names[call.site]: len(call.passes) for call in answer.recorded.calls}


S, C_ = [("S1", 0, THIS_ROW), ("S2", 2, THIS_ROW)], [("C1", 0, THIS_ROW), ("C2", 2, THIS_ROW)]
OWN = [("R1", 0, THIS_ROW), ("R2", 1, THIS_ROW)]


def test_a_callers_write_before_a_statement_that_may_match_no_row_is_not_named(
        pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """R1792 4, from the code to ``one``: outer() writes the row and calls maybe(), whose UPDATE may match none.  What
    the call records is then outer's write, so maybe's statement is not the answer though its call alone was seen."""
    lines = _Lines(pin, monkeypatch, ("M1", -1, THIS_ROW), ("M2", 1, THIS_ROW))
    seen = _of_row(_only(pin, "maybe"), lines)
    (statement,) = seen.recorded.seen
    assert statement.line == pin.runs["MAYBE"][0].site.span.line and seen.recorded.one is None
    # the same with a statement whose count is tested is named: only what it took is still open (3.15.129 B)
    seen = _of_row(_only(pin, "counted"), _Lines(pin, monkeypatch, *C_))
    assert seen.recorded.one is not None and seen.recorded.one.line == pin.runs["COUNTED"][0].site.span.line
    # and is not where a list is open
    seen = _of_row(_only(pin, "counted", born=UPDATE), _Lines(pin, monkeypatch, *C_))
    assert len(seen.recorded.seen) == 1 and seen.recorded.one is None and not seen.recorded.whole


def test_a_calls_pass_must_hold_the_recorders_own_pass(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    """counted()'s began after the recorder's, by the file's order, though the row's time alone would keep it."""
    got = _only(pin, "straight", "counted", "maybe")
    lines = [("S1", 0, THIS_ROW), ("R1", 0, THIS_ROW), ("C1", 0, THIS_ROW), ("R2", 1, THIS_ROW), ("S2", 2, THIS_ROW),
             ("C2", 2, THIS_ROW)]  # fmt: skip
    answer = _of_row(got, _Lines(pin, monkeypatch, *lines))
    assert answer.match is not None and answer.match.one is not None
    assert _kept(got, answer) == {"straight": 1, "counted": 0, "maybe": 0}  # one not seen stays
    # with none of the recorder's lines, both may have made the row
    answer = _of_row(got, _Lines(pin, monkeypatch, *S, *C_))
    assert answer.match is None and _kept(got, answer) == {"straight": 1, "counted": 1, "maybe": 0}


def test_a_recorders_pass_that_is_not_matched_sets_no_call_aside(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    """The pass that wrote the row may be missing from the files: that counted()'s holds none of those there says
    nothing."""
    got = _only(pin, "straight", "counted")
    answer = _of_row(got, _Lines(pin, monkeypatch, S[0], *OWN, S[1], C_[0], ("R1", 1, ASIDE), C_[1]))
    assert answer.match is not None and answer.match.one is None and len(answer.match.may) == 1
    assert _kept(got, answer) == {"straight": 1, "counted": 1}


@pytest.mark.parametrize("said", [MAY_BE_THIS_ROW, ASIDE])
def test_a_line_of_the_recorder_that_is_not_surely_the_rows_leaves_no_match(
        pin: Pin, monkeypatch: pytest.MonkeyPatch, said: str) -> None:  # fmt: skip
    got = _only(pin, "straight")
    answer = _of_row(got, _Lines(pin, monkeypatch, *OWN, ("R1", 1, said)))
    assert answer.match is not None and (answer.match.one, answer.match.why) == (None, stays.MAY_BE_ONE)
    assert len(answer.match.may) == (2 if said == MAY_BE_THIS_ROW else 1)
    # nor does it alone, and it is told
    alone = _of_row(got, _Lines(pin, monkeypatch, ("R1", 0, said))).match
    assert alone is not None and (alone.one, alone.why) == (None, stays.MAY_BE_ONE)


def test_a_call_is_seen_by_a_line_that_may_be_the_rows(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    got = _only(pin, "straight")
    for said, passes in ((MAY_BE_THIS_ROW, 1), (ASIDE, 0)):
        lines = _Lines(pin, monkeypatch, ("S1", 0, said), ("S2", 1, THIS_ROW))
        assert _kept(got, _of_row(got, lines)) == {"straight": passes}


def test_a_line_at_a_print_before_and_at_one_past_the_target_cuts_no_pass(
        pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    got = _only(pin, "straight")
    answer = _of_row(got, _Lines(pin, monkeypatch, ("S1+S2", 0, THIS_ROW), ("R1+R2", 0, THIS_ROW)))
    assert answer.match is not None and answer.match.may == () and _kept(got, answer) == {"straight": 0}
    answer = _of_row(got, _Lines(pin, monkeypatch, *OWN, ("R1+R2", 1, THIS_ROW)))
    assert answer.match is not None and answer.match.why == stays.MAY_BE_ONE


def test_passes_are_cut_file_by_file_in_the_files_order(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    got = _only(pin, "straight")
    # the last line of one file does not end a pass of another
    two = _of_row(got, _Lines(pin, monkeypatch, *S, files=("f", "g")))
    assert two.recorded.calls[0].passes[0].by is None
    # lines handed out of the file's order, two of one second
    lines = _Lines(pin, monkeypatch, ("S1", 0, THIS_ROW), ("S2", 0, THIS_ROW))
    lines._held.reverse()
    (one,) = _of_row(got, lines).recorded.calls[0].passes
    assert one.by == AT and one.after_place == ("f", 0) and one.by_place == ("f", 1)


def test_a_line_is_said_to_be_the_targets_with_all_it_rests_on(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    got = _only(pin, "straight")
    lines = _Lines(pin, monkeypatch, S[0])
    answer = _of_row(got, lines)
    target = got.recordings[0].target
    assert {site.span.line for site in lines.wanted} == {pin.line(f'"{word}"') for word in (
        "S1", "S2", "M1", "M2", "C1", "C2", "E1", "E2", "R1", "R2")}  # fmt: skip
    assert lines.asked == [(("placed 0",), target.before | target.past, lines.identity, lines.laid, target.holds,
                            {"narrowed": ("less 0",), "key_premises": (("key", "assumed"),)})]  # fmt: skip
    alone = got.recordings[0].alone or ()
    assert answer.premises == (("log", "assumed"), *got.premises, *alone, ("tied", None), ("by", "assumed"))
    assert ("no_runtime_methods", None) in alone
    assert got.premises != ()


def test_a_target_whose_row_is_not_named_reads_no_line(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    got = _only(pin, "straight", copy="INSERT INTO tasks_log (id,status) SELECT id,status FROM tasks WHERE id>:id")
    lines = _Lines(pin, monkeypatch, *S, *OWN)
    answer = _of_row(got, lines)
    assert lines.asked == [] and answer.match is None and _kept(got, answer) == {"straight": 0}
    assert lines.wanted == set()


def test_another_hosts_lines_are_not_read(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    lines = _Lines(pin, monkeypatch, *S, *OWN, host="other")
    answer = _of_row(_recorders(pin.views()), lines)
    assert lines.asked == [] and answer.match is None and answer.recorded.seen == ()
    assert len(answer.recorded.calls) == 8
