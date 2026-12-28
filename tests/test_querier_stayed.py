"""T-1 to T-3 joined on (design 3.15.132, (d)), over small pins whose dumps hold the map's real Write, Statement, print
and transactions records: what the pin says of a recorder and its calls, and what the held lines leave of them."""

from __future__ import annotations

import ast
import datetime
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass, replace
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
from bamboo.codemap.core.corpus import span_of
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
    DistributionStamp,
    MapFragment,
    TableRecord,
)
from bamboo.codemap.core.prints import PrintKey, PrintSite, print_site_json
from bamboo.codemap.core.texts import HoleKey
from bamboo.codemap.panda import archive, defends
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
from bamboo.querier.assumed import LINES_KEPT, ONE_RUN
from bamboo.querier.laidrows import HistoryRow, RowsToken
from bamboo.querier.ownline import Said
from bamboo.querier.owntime import OwnTime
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


@dataclass(frozen=True)
class Ends:
    """Where the def *name* of Proxy ends its transactions, by lines; *below*: (line, kinds, leaves), None where no call was
    read."""

    name: str
    commits: Sequence[int] = ()
    rollbacks: Sequence[int] = ()
    below: Optional[Sequence[tuple[int, tuple[str, ...], bool]]] = ()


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

    def _ends(self, one: Ends) -> dict[str, Any]:
        """The map's record of *one*, each line's statement by its key."""
        def at(line: int) -> Span:
            found = [node for node in ast.walk(tree) if isinstance(node, ast.stmt) and node.lineno == line]
            return span_of(M, found[0])

        tree = ast.parse("\n".join(self.lines))
        return defends.def_ends_json(defends.DefEnds(
            DefKey(M, f"Proxy.{one.name}"), (), tuple(map(at, one.commits)), tuple(map(at, one.rollbacks)),
            None if one.below is None else tuple(defends.EndBelow(at(line), kinds, leaves) for line, kinds, leaves in one.below)))

    def _prints(self) -> list[dict[str, Any]]:
        return [print_site_json(PrintSite(PrintKey(one.site, None, 0), one.scope, "INFO", E.Template("concat", (E.Literal("a line"),))))
                for one in self.built if (one.callee or {}).get("attr") == "info"]  # fmt: skip

    def views(self, *, aside: str = "", if_changed: str = "", copy: str = COPY, born: str = TEXTS["BORN"][0],
              runs_at: str = "", queued: str = "", filled: str = "", scope: Any = None, more: Sequence[str] = (),
              values: Optional[dict[str, MW.WriteValue]] = None, through: Sequence[Ends] = (),
              status: Optional[dict[str, str]] = None, **parts: Any) -> pinviews.PinViews:  # fmt: skip
        """*aside*, *runs_at*, *queued*: the word of the text put aside, each way the map says so; *if_changed*: of one
        that may leave the status out; *filled*: of one whose schema's name the code fills in; *copy*: the history
        INSERT's text; *born*: the text that makes a row of the tasks; *scope*: where its Writes stand; *more*: texts
        beside it at the recorder's one call; *values*: what a word's statement sets the status to, where the map reads
        it; *through*: where other defs end their transactions, beside the one def with a commit; *status*: the premise keys the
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
            censuses=[C.census_json(census)], statements=statements, writes=writes, print_sites=self._prints(),
            hand_ins=view.hand_ins_json(view.Sites(self.built, index, unheld={}), status or {}),
            def_ends=[self._ends(one) for one in (Ends("ended", commits), *through)
                      if f"def {one.name}(" in "\n".join(self.lines)],  # fmt: skip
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


@pytest.fixture(autouse=True)
def _named(monkeypatch: pytest.MonkeyPatch) -> None:
    """The small pins' prints hold constants alone: each is taken to show the id, but one whose records say it does not."""
    monkeypatch.setattr(stayed, "shows_the_value", lambda prints, holds, column: "no row" not in prints)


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
    assert _name(target) == "record" and _value(target) == ("key", None) and got.listed and got.unread == ()
    values = {_name(one): _value(one.target) for one in got.recordings}
    assert values["straight"] == ("task", None) and values["bare"] == ("task", "id") and len(values) == 8
    # no def writes the table: no recorder, and no call
    other = SimpleNamespace(table=SK.TableKey("elsewhere"), row_key=HISTORY.row_key)
    assert _recorders(pin.views(), other).recordings == []
    # a pass surely prints where each target has a named print before it, and there is one
    assert got.surely_prints and not _recorders(pin.views(), other).surely_prints
    got.own_targets.append(replace(target, named=target.past))
    assert not got.surely_prints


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
    got = _recorders(made.views(aside="COPY2"))
    assert _value(got.own_targets[0]) == ("key", None)
    # but where it runs nothing is known of a print, though the other's is sure
    assert got.own_targets[0].named & got.own_targets[0].before and not got.surely_prints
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


def _through(def_: str, line: int, leaves: bool = False) -> Ends:
    return Ends(def_, below=[(line, ("commit",), leaves)])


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
    # where the end comes at no one statement, anywhere in the def; and where no call was read, in every
    # def
    assert not _said(_recorders(pin.views(through=[_through("straight", after, leaves=True)])))["straight"][1]
    callers = [key.qualname.partition(".")[2] for key in pin.calls.index.records if key.qualname.startswith("Proxy.")]
    unread = pin.views(through=[Ends(name, below=None) for name in callers if name != "ended"])
    assert {alone for _, alone, _ in _said(_recorders(unread)).values()} == {False}


def test_an_assumption_is_told_by_its_premise_key_where_it_has_one(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    """The map ties a closing rule to its key (core.closing); one with none keeps its own name and has no verdict."""
    views = pin.views()
    monkeypatch.setattr(type(views.path), "alone", lambda *_, **__: ("select_reads_only",
                                                                    "outside_calls_back_only_handed"))  # fmt: skip
    rests = {one.alone for one in _recorders(views).recordings}
    assert rests == {(("no_runtime_methods", None), ("outside-calls-back-only-handed", "assumed"),
                      ("select_reads_only", None))}  # fmt: skip


def test_the_statements_are_every_one_only_where_both_lists_are(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    assert not _recorders(pin.views(born=UPDATE)).listed  # no INSERT into the tasks is known
    assert not _recorders(pin.views(scope=ModuleBody(M))).listed  # an INSERT outside every def, which no call list holds
    # whether the recorder's callers are every one is not asked: the pass that made the row is shown (3.15.142)
    views = pin.views()
    before, real = _recorders(views), views.sites.callers_of
    monkeypatch.setattr(views.sites, "callers_of", lambda def_: SimpleNamespace(
        calls=real(def_).calls, premises=("a list",), complete=False, closed_by=("no_runtime_methods",)))  # fmt: skip
    got = _recorders(views)
    assert got.listed and got.premises == before.premises and len(got.recordings) == 8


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
        assert (got.unread, got.listed) == (((), True) if how == "read" else ((key,), False))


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


def test_what_the_call_that_made_the_row_rests_on_is_in_the_answers_premises(
        pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """R1856: a claim that names one statement rests on it, and reads the answer's list alone."""
    stays_put, rule = (PV.FILLED_STAYS, "assumed"), ("no_runtime_methods", None)
    for filled in ("", "STRAIGHT"):
        got = _only(pin, "straight", filled=filled)
        assert [one.matched and one.matched.how for one in got.recordings] == [ownwrite.BY_IDENTITY]
        answer = _of_row(got, _Lines(pin, monkeypatch, *WITHIN))
        assert answer.recorded.one is not None and stays_put not in got.premises
        assert (stays_put in answer.premises) == bool(filled) and rule in answer.premises
        # a rule's name is no premise's key: a claim on it is withheld
        assert ("no_runtime_methods", positive.NO_VERDICT) in positive.stand(answer.premises, None, {}).withheld
        # the text a line shows has no part to fill
        shown = _of_row(got, _Lines(pin, monkeypatch, *WITHIN), said={0: _shown()})
        assert shown.recorded.one is not None and stays_put not in shown.premises and rule in shown.premises
        # where no pass is shown to have made it, nothing rests on the call
        assert rule not in _of_row(got, _Lines(pin, monkeypatch, *S)).premises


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
    one = (SimpleNamespace(write="a write"),)
    for more in ({"unrecorded": one}, {"not_read": one}, {"row_not_shown": one}, {"between": [("commit",)]},
                 {"between": [("commit", "rollback")]}, {"between": [("rollback",), ("commit",)]}):
        assert views.record_holds(_record(views, **more)) == "broken"
    # undone and then copied from the row, the history says what the row holds; handed over, it says what was undone
    undone: dict[str, Any] = {"between": [("rollback",)]}
    assert views.record_holds(_record(views, **undone)) == "assumed"
    assert views.record_holds(_record(views, HANDED, **undone)) == "broken"
    assert views.record_holds(_record(views, COPIED + HANDED, **undone)) == "broken"


def test_a_history_is_taken_at_its_word_for_one_question_where_every_excepted_write_is_aside(pin: Pin) -> None:
    """3.15.142, C."""
    views = pin.views()
    history = _record(views, unrecorded=(SimpleNamespace(write="one"),), row_not_shown=(
        SimpleNamespace(write="one"), SimpleNamespace(write="two")))  # fmt: skip
    assert views.excepted(history) == {"one", "two"}
    for aside, holds in (((), "broken"), (("one",), "broken"), (("one", "two", "three"), "assumed")):
        assert views.record_holds(history, aside) == holds  # type: ignore[arg-type]
    # a list that is not whole names no write to set aside
    short = _record(views, writes=())
    assert views.excepted(short) is None and views.record_holds(short, ("one",)) == "broken"  # type: ignore[arg-type]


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
    lines: Any = _Lines(pin, monkeypatch, *WITHIN)
    got = _only(pin, "straight")
    got.pin.own_lines = SimpleNamespace(said=lambda record, *rest: None)  # type: ignore[assignment]
    answer = got.of_row(begins, lines, datetime.timedelta(seconds=1), (), ruled_out={}, missing=lambda *_asked: ())
    assert answer.recorded.one is not None
    withheld = positive.stand(answer.premises, None, {}).withheld
    assert ("status-log-records-commits", positive.BROKEN) in withheld
    stop = positive.stop("TIMELINE", (), [("status-log-records-commits", positive.BROKEN)])
    assert stop is not None and stop["stop"]["form"] == CT.PREMISE_NOT_HELD


def test_what_the_calls_match_and_its_row_rest_on_go_with_it(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    got = _only(pin, "straight", "counted")
    match, row = (("a premise", "assumed"),), (("another", "assumed"),)
    got.recordings = [replace(one, matched=ownwrite.Matched(one.matched.how, match), same_row=row) if one.matched else one
                      for one in got.recordings]  # fmt: skip
    made: Any = _of_row(got, _Lines(pin, monkeypatch, *WITHIN)).recorded.made
    assert (made.matched, made.rests, made.row) == (ownwrite.BY_IDENTITY, match, row)


# --- what the lines leave ---------------------------------------------------------------------------------------------

AT = datetime.datetime(2026, 12, 1, 12)
ASIDE = "it names another"


def _begins() -> stays.Beginning:
    row = HistoryRow("done", AT, RowsToken(1, "rows.json", "/x"), "host")
    before = HistoryRow("running", AT - datetime.timedelta(hours=1), RowsToken(1, "rows.json", "/w"), "host")
    return stays.Beginning(row, 1, (before, row), (("log", "assumed"),))


class _Record(SimpleNamespace):
    """A held record, one by its place."""

    __hash__ = object.__hash__  # type: ignore[assignment]


class _Lines:
    """HeldLines' face over (print or prints, second, whose row it is said to be), with what row_said was asked."""

    identity, laid = ("the id",), "the laid rows"

    def __init__(self, pin: Pin, monkeypatch: pytest.MonkeyPatch, *lines: tuple[str, float, str], host: str = "host",
                 files: Sequence[str] = ()) -> None:  # fmt: skip
        self.asked: list[tuple[Any, ...]] = []
        self._held, said = [], {}
        for number, (where, second, row) in enumerate(lines):
            sites = frozenset(self._site(pin, word) for word in where.split("+"))
            record = _Record(machine=host, file=files[number] if files else "f", offset=number, token=number,
                                     time=AT + datetime.timedelta(seconds=second))  # fmt: skip
            self._held.append(SimpleNamespace(sites=sites, placed=(f"placed {number}",), removed=(f"less {number}",),
                                              record=record))  # fmt: skip
            said[id(record)] = row

        def row_said(record: Any, *args: Any, **more: Any) -> tuple[str, Any]:
            self.asked.append((*args, more))
            return said[id(record)], SimpleNamespace(premises=("tied", "by"), verdicts=(("by", "assumed"),))

        monkeypatch.setattr(stayed, "row_said", row_said)
        #: what was asked of each of the lines as an own line, and the prints and times asked whether each line is held
        self.own: list[tuple[Any, ...]] = []
        self.gaps: list[tuple[Any, Any]] = []

    @staticmethod
    def _site(pin: Pin, word: str) -> SiteKey:
        line = next(number for number, text in enumerate(pin.lines, 1) if f'"{word}"' in text or f'"{word} ' in text)
        found: SiteKey = next(one.site for one in pin.built if one.site.span.line == line)
        return found

    def at(self, sites: Any) -> Any:
        self.wanted = sites
        return self._held


def _of_row(got: stayed.Recorders, lines: Any, ruled_out: Any = None, said: Any = None,
            gaps: Sequence[str] = ()) -> stayed.Stayed:  # fmt: skip
    """*said*: what the line of each number says as an own line, by default none anything; *gaps*: why a line of the
    prints asked about may be missing (what was asked stands in ``lines.gaps``)."""
    held = {lines._held[number].record: one for number, one in (said or {}).items()}
    asked: list[Any] = []

    def own(record: Any, placed: Any, runs: Any, *rest: Any) -> Any:
        asked.append((placed, runs, *rest))
        return next((one for at, one in held.items() if at is record), None)

    got.pin.own_lines = SimpleNamespace(said=own)  # type: ignore[assignment]
    lines.gaps = []

    def missing(prints: Any, span: Any) -> Sequence[str]:
        lines.gaps.append((prints, span))
        return gaps

    answer = got.of_row(_begins(), lines, datetime.timedelta(seconds=1), (("key", "assumed"),),
                        ruled_out=ruled_out or {}, missing=missing)  # fmt: skip
    lines.own = asked
    return answer


def _shown(text: str = UPDATE, row: Optional[bool] = True, sets: Optional[bool] = True,
           value: Optional[str] = "done") -> Said:  # fmt: skip
    """What an own line says that shows *text*."""
    site = SiteKey(Span(M, 1, 0, 1, 1), "call")
    return Said(read_statement(SK.StatementKey(site, SK.digest(text)), text, (), lambda column: None), row, sets, value)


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
#: a pass of straight() around the recorder's own
WITHIN = [S[0], *OWN, S[1]]


def test_a_callers_write_before_a_statement_that_may_match_no_row_is_not_named(
        pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """R1792 4, from the code to ``one``: outer() writes the row and calls maybe(), whose UPDATE may match none.  What
    the call records is then outer's write, so maybe's statement is not the answer though its call made the row."""
    lines = _Lines(pin, monkeypatch, ("M1", -1, THIS_ROW), *OWN, ("M2", 2, THIS_ROW))
    # nor does its own line help: it says what the run was handed, and not that a row was there
    for said in ({}, {0: _shown(GUARDED)}):
        made: Any = _of_row(_only(pin, "maybe"), lines, said=said).recorded
        assert made.made.statements[0].line == pin.runs["MAYBE"][0].site.span.line and made.made.matched is None
        assert made.one is None
    # with a statement whose count is tested, the call it stands under is not on every way to the pass's end
    counted = _Lines(pin, monkeypatch, C_[0], *OWN, C_[1])
    assert _of_row(_only(pin, "counted"), counted).recorded.made == stays.NOT_RUN
    # the other's is named, and is not where a list is open
    seen = _of_row(_only(pin, "straight"), _Lines(pin, monkeypatch, *WITHIN)).recorded
    assert seen.one is not None and seen.one.line == pin.runs["STRAIGHT"][0].site.span.line
    seen = _of_row(_only(pin, "straight", born=UPDATE), _Lines(pin, monkeypatch, *WITHIN)).recorded
    assert not isinstance(seen.made, str) and seen.one is None and not seen.listed


def test_the_pass_that_made_the_row_is_shown_by_its_own_lines_and_the_recorders(
        pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """3.15.142: whatever is seen or not of the other calls."""
    everyone = _recorders(pin.views())
    made: Any = _of_row(everyone, _Lines(pin, monkeypatch, *WITHIN)).recorded
    assert made.made.site.span.line == pin.line('"STRAIGHT"') + 1 and made.one is not None and len(made.calls) == 8
    # not by a line that may be another print's, nor by a pass that is not seen to end, nor with no line of the recorder's
    maybe = [("S1", 0, MAY_BE_THIS_ROW), *OWN, S[1]]
    for lines, why in ((maybe, stays.NOT_RUN), (WITHIN[:3], stays.HELD_BY_NONE), (S, stays.NO_MATCH)):
        assert _of_row(everyone, _Lines(pin, monkeypatch, *lines)).recorded.made == why
    # nor where a second pass of the recorder's may lie within it, its row not among those near: they are not matched
    twice = _Lines(pin, monkeypatch, S[0], *OWN, ("R1", 1.2, THIS_ROW), ("R2", 1.4, THIS_ROW), S[1])
    answer = _of_row(everyone, twice)
    assert answer.match is not None and answer.match.why == stays.MORE and answer.recorded.made == stays.NO_MATCH


def test_the_maker_rests_on_every_line_of_the_two_defs_being_held(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    """A pass of the recorder that is not held may be the one the call led to, or make a wrong match."""
    got = _only(pin, "straight", "counted")
    kept = {(LINES_KEPT, "assumed"), (ONE_RUN, "assumed"), (stayed.UNCALLED, None)}
    assert stayed.UNCALLED == C.UNCALLED_WRITES_NOT  # its verdict is the stamp's (PinViews.judged)
    lines = _Lines(pin, monkeypatch, ("S1", -9, THIS_ROW), *OWN, S[1])
    whole = _of_row(got, lines)
    assert whole.recorded.one is not None and whole.recorded.gaps == () and kept <= set(whole.premises)
    # of the prints of both, to the last line or row counted, the clocks' second allowed at the match's
    ((prints, until),) = lines.gaps
    assert {site.span.line for site in prints} == {pin.line(f'"{word}"') for word in ("S1", "S2", "R1", "R2")}
    assert until == AT + datetime.timedelta(seconds=2)
    answer = _of_row(got, lines, gaps=["a file not asked"])
    assert answer.recorded.one is None and answer.recorded.gaps == ("a file not asked",)
    for second, last in ((9, 9), (1.5, 2)):
        near = _Lines(pin, monkeypatch, S[0], *OWN, ("S2", second, THIS_ROW))
        _of_row(got, near)
        assert near.gaps[0][1] == AT + datetime.timedelta(seconds=last)
    # with no maker shown nothing is asked, and nothing rests on it
    none = _Lines(pin, monkeypatch, *S)
    assert kept.isdisjoint(_of_row(got, none).premises) and none.gaps == []


def test_the_recorders_pass_that_made_the_row_is_handed_where_no_line_of_it_may_be_missing(
        pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """3.15.148 (4): whether a caller's pass is shown or not."""
    got, asked = _only(pin, "straight"), list[Any]()

    def missing(prints: Any, until: Any) -> Sequence[str]:
        asked.append(({site.span.line for site in prints}, until))
        return gaps

    gaps: Sequence[str] = ()
    answer = _of_row(got, _Lines(pin, monkeypatch, *OWN))
    assert answer.recorded.one is None and answer.match is not None
    made = got.made_after(answer, missing)
    assert made is not None and made[0] == answer.match.one and made[0].after == AT
    kept = {(LINES_KEPT, "assumed"), (ONE_RUN, "assumed"), (stayed.UNCALLED, None)}
    assert {*answer.premises, *kept} == set(made[1]) and not kept <= set(answer.premises)
    # of the recorder's prints alone, to the last line or row counted, the clocks' second allowed
    assert asked == [({pin.line(f'"{word}"') for word in ("R1", "R2")}, AT + datetime.timedelta(seconds=2))]
    gaps = ["a file not asked"]
    assert got.made_after(answer, missing) is None
    gaps = ()
    twice = _of_row(got, _Lines(pin, monkeypatch, S[0], *OWN, ("R1", 1.2, THIS_ROW), ("R2", 1.4, THIS_ROW), S[1]))
    assert twice.match is not None and got.made_after(twice, missing) is None
    none = _of_row(got, _Lines(pin, monkeypatch, *S))
    assert got.made_after(none, missing) is None and got.made_after(replace(none, match=None), missing) is None
    # no print of it before the INSERT names the row, be it at one of its calls alone
    ours = tuple(got.own_targets)
    for more in ((), ours):
        got.own_targets = (*more, *(replace(one, before=frozenset()) for one in ours))
        assert got.made_after(answer, missing) is None


def test_a_statement_surely_writes_the_attribute_where_each_of_its_texts_does(pin: Pin) -> None:
    got = _recorders(pin.views())
    at = {word: got.pin.flow.statement_of(pin.runs[word][0].site.span) for word in ("STRAIGHT", "MAYBE")}
    assert got.surely_writes(at["STRAIGHT"])
    got._sure = {at["MAYBE"]}
    assert not got.surely_writes(at["STRAIGHT"]) and got.surely_writes(at["MAYBE"])


def _unnamed(pin: Pin, *words: str) -> Any:
    """The small pin's views, the prints with *words* showing no id."""
    views: Any = pin.views()
    sites = {next(one.site for one in pin.built if one.site.span.line == pin.line(f'"{word}"')) for word in words}
    views.logs = SimpleNamespace(records={site: ["no row"] for site in sites})
    return views


def test_the_maker_is_read_off_the_prints_that_show_the_rows_id(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    """An ask by the row's id brings no line of the others (3.15.143).  One before the call is enough: each pass that
    comes to it prints it."""
    for words, gaps in ((["S2"], ()), (["R2"], ()), (["S1"], (stayed.NAMES_NO_ROW,)), (["R1"], (stayed.NAMES_NO_ROW,))):
        got = _recorders(_unnamed(pin, *words))
        got.recordings = [one for one in got.recordings if _name(one) == "straight"]
        lines = _Lines(pin, monkeypatch, S[0], *OWN, S[1])
        answer = _of_row(got, lines)
        assert answer.recorded.gaps == gaps and (answer.recorded.one is None) == bool(gaps)
        ((prints, _until),) = lines.gaps
        assert {site.span.line for site in prints} == {pin.line(f'"{one}"') for one in ("S1", "S2", "R1", "R2")
                                                       if one not in words}  # fmt: skip


def test_the_prints_looked_for_are_the_recorders_and_those_that_can_show_a_maker(pin: Pin) -> None:
    def words(got: stayed.Recorders) -> set[str]:
        found: set[str] = set()
        for one in got.looked_for():
            assert not one.binds and all(len(held) == 1 and held[0] is not None for held in one.holds.values())
            mine = {pin.lines[site.span.line - 1].split('"')[1] for site in one.holds}
            assert one.needed == ("R1" in mine) and len({word[0] for word in mine}) == 1  # a def's stand or fall together
            found |= mine
        return found

    every = _recorders(pin.views())
    # two lines with the call on every way between them; not of counted, whose call stands under a test, nor of ended,
    # which commits its statement before the call: that records no statement of its own
    assert words(every) == {"R1", "R2", "S1", "S2", "M1", "M2"}
    assert words(_recorders(_unnamed(pin, "S2", "R2"))) == {"R1", "M1", "M2"}
    assert words(_recorders(_unnamed(pin, "S1"))) == {"R1", "R2", "M1", "M2"}
    several = _recorders(pin.views())
    several.recordings = [replace(one, statements=one.statements * 2) for one in several.recordings if _name(one) == "straight"]
    assert words(several) == {"R1", "R2"}
    # by its own line, where it has the mark that leads to the call
    call = next(one for one in every.recordings if _name(one) == "counted")
    test = next(one.key for one in every.pin.flow.stmts_of(call.target.def_) if one.key.line == call.target.statement.line)
    every.pin.own_times = SimpleNamespace(of=lambda run: (OwnTime(test, CHANGED, BESIDE, ()),))  # type: ignore[assignment]
    every._leads_to_the_call = lambda mark, statement, call_: call_ == call.target.statement  # type: ignore[method-assign,assignment]
    assert words(every) == {"R1", "R2", "S1", "S2", "M1", "M2", "C1", "C2"}


@pytest.mark.parametrize("said", [THIS_ROW, MAY_BE_THIS_ROW, ASIDE])
def test_a_pass_of_the_recorder_far_from_the_rows_time_and_within_the_calls_leaves_its_maker_open(
        pin: Pin, monkeypatch: pytest.MonkeyPatch, said: str) -> None:  # fmt: skip
    """The call may have led to either: the match goes by the rows near R, and so does not see it."""
    lines = [("S1", -60, THIS_ROW), ("R1", -50, said), ("R2", -49, said), *OWN, S[1]]
    answer = _of_row(_only(pin, "straight"), _Lines(pin, monkeypatch, *lines))
    assert answer.match is not None and answer.match.one is not None
    assert answer.recorded.made == stays.HELD_BY_NONE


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
    # whose each line is, and that a file's lines stand as they were written: a pass is cut by their places
    assert answer.premises == (("log", "assumed"), *got.premises, ("tied", None), ("by", "assumed"), *stays.IN_ORDER)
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
    assert len(answer.recorded.calls) == 8 and not set(stays.IN_ORDER) & set(answer.premises)


# --- what a pass's own line says (design 3.15.141) --------------------------------------------------------------------


def _told(got: stayed.Stayed) -> tuple[int, bool, int]:
    """Of the one call kept: its passes, whether one is shown to have made the row by a statement; the passes gone."""
    (call,) = got.recorded.calls
    return len(call.passes), got.recorded.one is not None, got.by_line


def test_a_passs_own_line_is_asked_with_the_runs_the_row_and_the_columns(
        pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    got, lines = _only(pin, "straight"), _Lines(pin, monkeypatch, *WITHIN)
    answer = _of_row(got, lines, said={0: _shown()})
    assert _told(answer) == (1, True, 0)
    runs = {one.site for one in pin.runs["STRAIGHT"]}
    wanted = (runs, lines.identity, lines.laid, frozenset({SK.ColumnKey(TASKS, "status")}))
    assert all(one[1:] == wanted for one in lines.own)
    assert {placed for placed, *_rest in lines.own} == {("placed 0",), ("placed 3",)}


@pytest.mark.parametrize("said", [
    None, _shown(row=False), _shown(row=None), _shown(sets=False, value=None), _shown(sets=None, value=None),
    _shown(value=None)])  # fmt: skip
def test_a_line_that_does_not_say_both_the_row_and_the_value_leaves_what_the_code_says(
        pin: Pin, monkeypatch: pytest.MonkeyPatch, said: Optional[Said]) -> None:  # fmt: skip
    for left_out, named in (("", True), ("STRAIGHT", False)):  # by the code its statement may leave the status out
        got = _only(pin, "straight", if_changed=left_out)
        answer = _of_row(got, _Lines(pin, monkeypatch, *WITHIN), said={0: said} if said else {})
        assert _told(answer) == (1, named, 0)


def test_a_pass_whose_line_gives_another_value_did_not_make_the_row(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    """The recorder copies the row, so it would hold that value.  The call stays, not seen; and a line lost could make
    one pass of two, which no contract lists yet."""
    got = _only(pin, "straight")
    answer = _of_row(got, _Lines(pin, monkeypatch, *WITHIN), said={0: _shown(value="ready")})
    assert _told(answer) == (0, False, 1) and {(LINES_KEPT, "assumed"), (ONE_RUN, "assumed"),
                                               (stayed.UNCALLED, None)} <= set(answer.premises)  # fmt: skip
    assert answer.recorded.made == stays.HELD_BY_NONE
    assert any(key == LINES_KEPT for key, _why in positive.stand(answer.premises, None, {}).withheld)
    # not where the statement may have matched no row: the recorder copied what stood there
    guarded = _of_row(_only(pin, "maybe"), _Lines(pin, monkeypatch, ("M1", 0, THIS_ROW), ("M2", 2, THIS_ROW)),
                      said={0: _shown(GUARDED, value="ready")})  # fmt: skip
    assert _told(guarded) == (1, False, 0)


def test_only_a_pass_that_holds_the_recorders_makes_the_row_and_the_others_go_by_their_lines(
        pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    lines = _Lines(pin, monkeypatch, *WITHIN, ("S1", 0, THIS_ROW), files=["f"] * 4 + ["g"])  # one not seen to end
    assert _told(_of_row(_only(pin, "straight"), lines, said={0: _shown()})) == (2, True, 0)
    # of two that hold it, in two files, nothing says which
    lines = _Lines(pin, monkeypatch, *WITHIN, ("S1", -1, THIS_ROW), ("S2", 3, THIS_ROW), files=["f"] * 4 + ["g"] * 2)
    both = _of_row(_only(pin, "straight"), lines, said={0: _shown()})
    assert _told(both) == (2, False, 0) and both.recorded.made == stays.TWO_RAN
    one = _of_row(_only(pin, "straight"), lines, said={0: _shown(), 4: _shown(value="ready")})
    assert _told(one) == (1, True, 1)


def test_two_own_lines_in_a_pass_or_a_pass_not_seen_to_end_say_nothing(
        pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    got = _only(pin, "straight", if_changed="STRAIGHT")  # what names it is its line alone
    assert _told(_of_row(got, _Lines(pin, monkeypatch, *WITHIN), said={0: _shown()})) == (1, True, 0)
    both = _of_row(got, _Lines(pin, monkeypatch, *WITHIN), said={0: _shown(), 3: _shown()})
    assert _told(both) == (1, False, 0)
    open_ = _of_row(got, _Lines(pin, monkeypatch, *WITHIN[:3]), said={0: _shown()})
    assert _told(open_) == (1, False, 0)
    # two passes at once in one file: whose a line between is is not known, so neither has a word, nor is one dropped
    lines = _Lines(pin, monkeypatch, S[0], S[0], *[("S2", 2, THIS_ROW)] * 2)
    for value in ("done", "ready"):
        assert _told(_of_row(_only(pin, "straight"), lines, said={1: _shown(value=value)})) == (2, False, 0)


def test_a_line_shows_that_a_statement_that_may_leave_the_attribute_out_did_set_it(
        pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """updateTask_JEDI: its SET list holds the columns that changed, so by the code its call is not alone."""
    got = _only(pin, "straight", if_changed="STRAIGHT")
    assert [one.alone for one in got.recordings] == [None]
    answer = _of_row(got, _Lines(pin, monkeypatch, *WITHIN), said={0: _shown()})
    made: Any = answer.recorded.made
    assert _told(answer) == (1, True, 0) and made.alone is not None and made.row == ()
    # whose row it took is known by the line's own text, with what that rests on
    rests = (("the text", "assumed"),)
    answer = _of_row(got, _Lines(pin, monkeypatch, *WITHIN), said={0: replace(_shown(), rests=rests)})
    assert answer.recorded.one is not None and set(rests) <= set(answer.premises)
    # what makes it the last write is known by the line alone, and a pass set aside rests on it as well
    gone = _of_row(got, _Lines(pin, monkeypatch, *WITHIN), said={0: _shown(value="ready")})
    assert _told(gone) == (0, False, 1) and ("no_runtime_methods", None) in gone.premises
    assert ("no_runtime_methods", None) not in _of_row(got, _Lines(pin, monkeypatch, *WITHIN)).premises


ARMED = """\
        def armed(self, task):
            log.info("A0")
            self.cur.execute("COUNTED", {":id": task})
            if self.cur.rowcount > 0:
                log.info("A1")
                self.record(task)
            log.info("A2")
"""


def test_a_recorder_that_is_handed_the_value_says_nothing_of_what_the_row_held(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """The call under a count test is on every way from the pass's last line before it, and its statement is shown by the
    count."""
    made = Pin(tmp_path, callers=ARMED)
    lines = [("A0", 0, THIS_ROW), ("A1", 0, THIS_ROW), *OWN, ("A2", 2, THIS_ROW)]
    for copy, value, told in ((COPY, "done", (1, True, 0)), (COPY, "ready", (0, False, 1)), (VALUES, "done", (1, False, 0)),
                              (VALUES, "ready", (1, False, 0))):  # fmt: skip
        answer = _of_row(_only(made, "armed", copy=copy), _Lines(made, monkeypatch, *lines),
                         said={0: _shown(GUARDED, value=value)})  # fmt: skip
        assert _told(answer) == told and (isinstance(answer.recorded.made, str) == (told[0] == 0))


RAISING = """\
        def swallowed(self, task):
            log.info("W1")
            try:
                self.cur.execute("STRAIGHT", {":id": task})
            except Exception:
                pass
            self.record(task)
            log.info("W2")

        def later(self, task):
            log.info("L1")
            self.cur.execute("FIRST", {":id": task})
            try:
                len(task)
            except Exception:
                pass
            self.record(task)
            log.info("L2")

        def other(self, task, parent):
            self.cur.execute("SECOND", {":id": parent})
            self.record(task)

        def calling(self, task):
            log.info("G1")
            self.cur.execute("STRAIGHT", {":id": task})
            self.other(task, task)
            self.record(task)
            log.info("G2")

        def again(self, tasks):
            for task in tasks:
                if task:
                    self.cur.execute("AFTER", {":id": task})
            self.record(task)

        def held(self, task):
            self.cur.execute("OUTER", {":id": task.id})
            self.record(task.id)

        def zero(self, task):
            given = {":id": task}
            if not task:
                given[":id"] = 0
            self.cur.execute("NESTED", given)
            self.record(task)
"""


def test_a_statement_that_raised_and_was_let_go_by_did_not_write(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """R2011, R2012: on such a way the recorder copies what stood there; one that raises later leaves the write."""
    made = Pin(tmp_path, callers=RAISING)
    got = {_name(one): one for one in _recorders(made.views()).recordings}
    assert {name: one.alone is not None for name, one in got.items()} == {
        "swallowed": False, "later": True, "other": True, "calling": False, "again": False, "held": True,
        "zero": True}  # fmt: skip
    assert {len(got[name].statements) for name in ("swallowed", "later", "calling")} == {1}
    # with its own line the statement is sure to set the attribute, and no surer to have run, or to be the last
    for name, first, last in (("swallowed", "W1", "W2"), ("calling", "G1", "G2"), ("later", "L1", "L2")):
        for value in ("done", "ready"):
            lines = _Lines(made, monkeypatch, (first, 0, THIS_ROW), *OWN, (last, 2, THIS_ROW))
            answer = _of_row(_only(made, name), lines, said={0: _shown(value=value)})
            assert _told(answer) == ((1, False, 0) if name != "later" else (1, True, 0) if value == "done"
                                     else (0, False, 1))  # fmt: skip


def test_a_call_whose_statement_can_write_no_such_value_did_not_make_the_row(
        pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    runs = {word: [one.site for one in pin.runs[word]] for word in TEXTS}
    lines, never = _Lines(pin, monkeypatch, *S), {site: [("why", None)] for site in runs["STRAIGHT"]}
    answer = _of_row(_only(pin, "straight"), lines, ruled_out=never)
    assert answer.recorded.calls == () and len(answer.by_value) == 1 and ("why", None) in answer.premises
    assert ("no_runtime_methods", None) in answer.premises  # and on what makes it the last write
    # no row matched for sure; another def writes past it; either of two statements may be the last
    for name, words, more in (("maybe", ["MAYBE"], ""), ("nested", ["NESTED"], ""),
                              ("twice", ["FIRST", "SECOND"], "SECOND")):  # fmt: skip
        ruled = {site: [("why", None)] for word in words for site in runs[word]}
        held = _of_row(_only(pin, name, if_changed=more), lines, ruled_out=ruled)
        assert len(held.recorded.calls) == 1 and held.by_value == () and ("why", None) not in held.premises
    assert _of_row(_only(pin, "straight"), lines, ruled_out={runs["MAYBE"][0]: []}).by_value == ()
    # every run of the statement, and each thing it rests on
    got = _only(pin, "straight")
    (one,), on = got.recordings, ownwrite.Matched(ownwrite.BY_IDENTITY, (("matched", "assumed"),))
    got.recordings = [replace(one, same_row=(("same", "assumed"),), matched=on)]
    assert {("matched", "assumed"), ("same", "assumed")} <= set(_of_row(got, lines, ruled_out=never).premises)
    got._runs[one.statements[0]] = {*runs["STRAIGHT"], *runs["MAYBE"]}
    assert _of_row(got, lines, ruled_out=never).by_value == ()


def test_the_row_a_statement_took_is_the_one_its_call_records_only_by_the_same_name(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """The def updates one row and records another (3.15.129 B), or the name holds another row by then: another turn's, or
    what was stored in the object between; or a constant may stand under the bind."""
    made = Pin(tmp_path, callers=RAISING)
    got = {_name(one): one for one in _recorders(made.views()).recordings}
    assert {name: one.same_row is not None for name, one in got.items()} == {
        "swallowed": True, "later": True, "other": False, "calling": True, "again": False, "held": False,
        "zero": False}  # fmt: skip
    assert got["again"].statements and got["held"].target.holds is not None and got["zero"].statements
    answer = _recorders(made.views())
    answer.recordings = [got["other"]]
    never: dict[Any, Any] = {one.site: [] for one in made.runs["SECOND"]}
    assert _of_row(answer, _Lines(made, monkeypatch), ruled_out=never).by_value == ()
    assert [one.same_row for one in _only(made, "later", copy=VALUES).recordings] == [None]  # it copies no row


# --- the newest row whose maker is shown (design 3.15.142, C) ---------------------------------------------------------


def test_the_newest_row_before_whose_maker_changed_the_row_is_where_the_stretch_begins(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    made = Pin(tmp_path, callers=ARMED)
    minutes = [("queued", -30, "host"), ("sent", -20, "host"), ("running", -10, "host"), ("done", 0, "host")]

    def begins(rows: Sequence[tuple[str, float, Optional[str]]]) -> stays.Beginning:
        laid = tuple(HistoryRow(value, AT + datetime.timedelta(minutes=at), RowsToken(1, "rows.json", f"/{at}"), host)
                     for value, at, host in rows)  # fmt: skip
        return stays.Beginning(laid[-1], len(laid) - 1, laid, (("the history's", "broken"),))

    def around(*at: float) -> list[tuple[str, float, str]]:
        return [(word, minute * 60 + second, THIS_ROW) for minute in at
                for word, second in (("A0", 0), ("A1", 0), ("R1", 0), ("R2", 1), ("A2", 2))]  # fmt: skip

    def shown(rows: Any, lines: Any, gaps: Sequence[str] = (), but: Any = None) -> Any:
        got = _only(made, "armed")
        held: Any = _Lines(made, monkeypatch, *lines)
        got.pin.own_lines = SimpleNamespace(said=lambda *_asked: None)  # type: ignore[assignment]
        return got.newest_shown(begins(rows), held, datetime.timedelta(seconds=1), (), lambda *_asked: gaps, but)

    row, rests = shown(minutes, around(-20, -10))
    assert row.value == "running" and (LINES_KEPT, "assumed") in rests
    assert ("the history's", "broken") not in rests  # it is what the history's premise is to rest on
    assert shown(minutes, around(-30, -20))[0].value == "sent"  # further back where the newest has no maker
    # past one that says a value the caller does not want
    assert shown(minutes, around(-20, -10), but="running")[0].value == "sent"
    # never the row the stay begins with, nor one whose host is not said, nor one that says again what the last did
    assert shown(minutes, around(0)) is None and shown(minutes, []) is None
    assert shown([*minutes[:2], ("running", -10, None), minutes[3]], around(-10)) is None
    assert shown([*minutes[:2], ("sent", -10, "host"), minutes[3]], around(-10)) is None
    assert shown(minutes, around(-10), gaps=["a file not asked"]) is None


def test_a_row_made_by_a_statement_matched_by_its_identity_alone_begins_no_stretch(
        pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """That one matched a row rests on the history's premise itself."""
    got = _only(pin, "straight")
    rows = (HistoryRow("sent", AT, RowsToken(1, "rows.json", "/a"), "host"),
            HistoryRow("done", AT + datetime.timedelta(minutes=9), RowsToken(1, "rows.json", "/b"), "host"))  # fmt: skip
    lines: Any = _Lines(pin, monkeypatch, *WITHIN)
    got.pin.own_lines = SimpleNamespace(said=lambda *_asked: None)  # type: ignore[assignment]
    begins, skew = stays.Beginning(rows[1], 1, rows, ()), datetime.timedelta(seconds=1)
    made = got.of_row(stays.Beginning(rows[0], 0, rows, ()), lines, skew, (), ruled_out={}, missing=lambda *_asked: ())
    assert made.recorded.one is not None
    assert got.newest_shown(begins, lines, skew, (), lambda *_asked: ()) is None


# --- a pass shown to have run its call by the time it took for itself (design 3.15.142, draft 6) ------------------------

FLAGGED = """\
        def flagged(self, task, old):
            log.info("F1")
            told = False
            if old:
                told = True
            log.info("F2")
            self.cur.execute("COUNTED", {":id": task})
            n = self.cur.rowcount
            if n > 0:
                if told:
                    self.record(task)
            self.conn.commit()
            log.info(f"F3 {n}")
            log.info(f"F4 {old}")
"""
CHANGED, BESIDE = SK.ColumnKey(TASKS, "changed"), SK.ColumnKey(TASKS, "at")
MARK_RESTS = (("the stores", "assumed"),)
#: a pass of flagged() around the recorder's own: its own line is the second
MARKED = [("F1", -3, THIS_ROW), ("F2", -1, THIS_ROW), *OWN, ("F3", 2, THIS_ROW)]


BESIDE_IT = """
        def none(self, task):
            log.info("N1")

        def beside(self, task):
            log.info("B1")
            self.cur.execute("STRAIGHT", {":id": task})
            self.record(task)
            log.info("B2")
"""


class Flagged:
    """The small pin with flagged(), whose write has the mark on the line *mark*."""

    def __init__(self, at: Path, monkeypatch: pytest.MonkeyPatch, source: str = FLAGGED, mark: str = "told = True") -> None:
        self.monkeypatch, self.pin = monkeypatch, Pin(at, callers=source)
        commits = [number for number, text in enumerate(self.pin.lines, 1) if "commit()" in text]
        ends = Ends("flagged", commits)
        self.got = _only(self.pin, "flagged", "beside", through=[ends])
        flow = self.got.pin.flow
        def_ = next(one.target.def_ for one in self.got.recordings if _name(one) == "flagged")
        at_line = next(one.key for one in flow.stmts_of(def_) if one.key.line == self.pin.line(mark))
        times = SimpleNamespace(of=lambda run: (OwnTime(at_line, CHANGED, BESIDE, MARK_RESTS),))
        self.got.pin.own_times = times  # type: ignore[assignment]

    def of(self, lines: Sequence[tuple[str, float, str]] = MARKED, taken: float = -2, own: int = 1, count: str = "1",
           files: Sequence[str] = (), beside: float = 0, print_: str = "F3", sole: bool = True) -> stayed.Stayed:  # fmt: skip
        """*taken*: the time the line numbered *own* shows the pass to have taken, and *beside* it another column's, so
        many seconds off; *count*: what the hole of the print *print_* holds."""
        held: Any = _Lines(self.pin, self.monkeypatch, *lines, files=files)
        for number, (word, _second, _row) in enumerate(lines):
            if word == print_:
                held._held[number].placed = (self._placed(word, count, sole),)
        time = AT + datetime.timedelta(seconds=taken, microseconds=7)
        said = replace(_shown(GUARDED), times=((CHANGED, time), (BESIDE, time + datetime.timedelta(seconds=beside))))
        return _of_row(self.got, held, said={own: said})

    def _placed(self, word: str, text: str, sole: bool) -> Any:
        """The line of ``log.info(f"F3 {n}")`` as PLACE gives it, its one hole at ``n``."""
        line = self.pin.line(f'f"{word} ')
        source = self.pin.lines[line - 1]
        start = source.index("{") + 1
        span = Span(M, line, start, line, source.index("}"))
        hole = HoleKey(None, False, 0)
        return SimpleNamespace(template=E.Template("fstring", (E.Literal(word + " "), E.Hole(self.got.pin.flow.expr_of(span)))),
                               captures={hole: text}, sole=frozenset({hole} if sole else ()))  # fmt: skip


def test_the_time_a_pass_took_for_itself_shows_that_it_ran_the_call_under_its_flag(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """updateTask_JEDI: the recorder's call stands under a flag set beside the store of its time."""
    pin = Flagged(tmp_path / "a", monkeypatch)
    answer = pin.of()
    made: Any = answer.recorded.made
    assert answer.recorded.one is not None and made.matched == ownwrite.COUNTED and set(MARK_RESTS) <= set(answer.premises)
    # with no such time in its line, or an hour between the two (setOldModTime), its lines alone do not show it
    assert pin.of(own=0).recorded.made == stays.NOT_RUN == pin.of(beside=-3600).recorded.made
    # nor by a mark that does not lead to the call: the flag's other value
    assert Flagged(tmp_path / "b", monkeypatch, mark="told = False").of().recorded.made == stays.NOT_RUN
    # one that is bound again between says nothing, and neither does a def that commits nothing
    again = FLAGGED.replace('log.info("F2")\n', 'log.info("F2")\n            told = old\n')
    none = FLAGGED.replace("            self.conn.commit()\n", "")
    # nor in a loop, whose last turn's count the line past it gives
    head, _, turn = FLAGGED.partition('            log.info("F1")\n')
    turn, _, tail = ('            log.info("F1")\n' + turn).partition("            self.conn.commit()\n")
    loop = head + "            while True:\n" + textwrap.indent(turn, "    ") + "                if old:\n" + " " * 20 + "break\n"
    for number, source in enumerate((again, none, loop + "            self.conn.commit()\n" + tail)):
        assert Flagged(tmp_path / f"c{number}", monkeypatch, source).of().recorded.made == stays.NOT_RUN
    # a commit that comes before is none of those it leads to
    early = FLAGGED.replace('            log.info("F1")\n', '            self.conn.commit()\n            log.info("F1")\n')
    assert Flagged(tmp_path / "d", monkeypatch, early).of().recorded.one is not None


@pytest.mark.parametrize(("count", "print_", "sole", "shown"), [
    ("1", "F3", True, True), ("0", "F3", True, False), ("", "F3", True, False), ("1", "F3", False, False)])
def test_the_line_past_the_commit_gives_the_count_of_the_rows_the_write_changed(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: str, print_: str, sole: bool, shown: bool) -> None:
    """A pass whose write changed no row did not come to the call, and the recorder's pass within it is another's."""
    got = Flagged(tmp_path, monkeypatch).of(count=count, print_=print_, sole=sole)
    assert (got.recorded.made != stays.NOT_RUN) == shown


def test_a_line_that_gives_another_number_than_the_count_shows_none(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    other = FLAGGED.replace('            log.info(f"F3 {n}")\n', "")
    lines = [*MARKED[:-1], ("F4", 2, THIS_ROW)]
    assert Flagged(tmp_path, monkeypatch, other).of(lines, print_="F4").recorded.made == stays.NOT_RUN
    before = FLAGGED.replace("            self.conn.commit()\n", "").replace(
        '            log.info(f"F4 {old}")\n', "            self.conn.commit()\n")  # fmt: skip
    assert Flagged(tmp_path / "b", monkeypatch, before).of().recorded.made == stays.NOT_RUN  # the count before the commit


@pytest.mark.parametrize(("taken", "shown"), [(-3, True), (-1, True), (-3.1, False), (-0.99, False), (-3600, False)])
def test_the_time_stands_between_the_passs_first_line_and_its_own_line(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, taken: float, shown: bool) -> None:  # fmt: skip
    """An older one came with the object: a copy's, or an earlier pass's of the same object (R2050, R2052)."""
    got = Flagged(tmp_path, monkeypatch).of(taken=taken)
    assert (got.recorded.made != stays.NOT_RUN) == shown


def test_another_pass_of_the_def_on_the_row_near_it_or_open_leaves_the_time_its_own_or_not(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """R2052: another thread that stores into the object prints the def's first line before it takes the time.  Its lines
    may stand in another file of the host: two proxies of one process may write to two."""
    pin = Flagged(tmp_path, monkeypatch)
    first = ("F1", -9, THIS_ROW)

    def made(*others: tuple[str, float, str], file: str = "g", last: Sequence[tuple[str, float, str]] = ()) -> Any:
        lines = [*others, *MARKED, *last]
        files = [file] * len(others) + ["f"] * len(MARKED) + [file] * len(last)
        return pin.of(lines, own=len(others) + 1, files=files).recorded.made

    assert not isinstance(made(), str)
    # (a) begun more than a second before and ended past it, in the same file: neither pass is told from the other
    assert made(first, file="f", last=[("F3", 5, THIS_ROW)]) == stays.HELD_BY_NONE
    # (b) the same in another file of the host; and one that printed its first line and nothing more
    assert made(first, last=[("F3", 5, THIS_ROW)]) == stays.NOT_RUN == made(first)
    assert made(("F1", -9, MAY_BE_THIS_ROW)) == stays.NOT_RUN
    # one that ended before is none: in the same file by its place, but where a line of it is stamped within a second
    # before the pass's first; in another where the stamps lie more than twice the skew apart
    assert not isinstance(made(first, ("F3", -4.1, THIS_ROW), file="f"), str)
    assert made(first, ("F3", -3.9, THIS_ROW), file="f") == stays.NOT_RUN
    long_ago = ("F1", -19, THIS_ROW)
    assert not isinstance(made(long_ago, ("F3", -5.1, THIS_ROW)), str)
    assert made(long_ago, ("F3", -4.9, THIS_ROW)) == stays.NOT_RUN
    # one begun past its own line, by the same
    assert made(last=[("F1", 0.9, THIS_ROW)]) == stays.NOT_RUN and not isinstance(made(last=[("F1", 1.1, THIS_ROW)]), str)
    assert not isinstance(made(last=[("F1", 3, THIS_ROW)], file="f"), str)
    # another def's line on the row is none of it
    beside = Flagged(tmp_path / "b", monkeypatch, FLAGGED + BESIDE_IT)
    lines = [("B1", -9, THIS_ROW), ("B1", -2, THIS_ROW), *MARKED]
    assert not isinstance(beside.of(lines, own=3, files=["g"] * 2 + ["f"] * 5).recorded.made, str)
    # one of two at once in its file has ended, and nothing says which: the other may be open still
    assert made(("F1", -99, THIS_ROW), long_ago, ("F3", -18, THIS_ROW)) == stays.NOT_RUN
    # a line that names the id and may be no pass of the row's: it may be one's, whatever its time before it
    assert made(("F1", -99, ASIDE)) == stays.NOT_RUN and not isinstance(made(last=[("F1", 99, ASIDE)]), str)


def test_every_run_of_a_write_is_read_by_its_own_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """3.15.142, C: whether it called the recorder, and how many rows it changed."""
    pin = Flagged(tmp_path, monkeypatch)
    (one,), flagged = pin.got.recordings, pin.got
    prints = next(site for site in one.target.before if site.span.line == pin.pin.line('"F2"'))
    flagged.pin.bind_prints = SimpleNamespace(of=lambda run: [SimpleNamespace(print=prints)])  # type: ignore[assignment]

    rests: list[Any] = []

    def runs(*lines: tuple[str, float, str], counts: Sequence[str] = ("1",), files: Sequence[str] = (),
             taken: Optional[float] = None) -> list[tuple[Any, ...]]:  # fmt: skip
        held: Any = _Lines(pin.pin, monkeypatch, *lines, files=files)
        ends = [number for number, (word, *_rest) in enumerate(lines) if word.startswith("F3")]
        for number, count in zip(ends, counts, strict=False):
            held._held[number].placed = tuple(pin._placed("F3", one, True) for one in count.split("|"))
        times = () if taken is None else tuple((column, AT + datetime.timedelta(seconds=taken, microseconds=7))
                                               for column in (CHANGED, BESIDE))  # fmt: skip
        own = [held._held[number].record for number, (word, *_rest) in enumerate(lines) if word == "F2"]
        flagged.pin.own_lines = SimpleNamespace(  # type: ignore[assignment]
            said=lambda record, *_asked: replace(_shown(GUARDED), times=times, rests=(("the text", "assumed"),))
            if record in own else None)  # fmt: skip
        shown, rests[:] = flagged.own_runs(one, held, (("key", "assumed"),), datetime.timedelta(seconds=5))
        assert all(asked[-1]["key_premises"] == (("key", "assumed"),) for asked in held.asked)
        found = [((each.at - AT).total_seconds(), each.by and (each.by - AT).total_seconds(), each.called, each.rows)
                 for each in shown]  # fmt: skip
        assert {each.host for each in shown} <= {"host"}
        assert held.wanted == {prints} | one.target.before | one.target.past
        return found

    # with all that it rests on (R2062): whose the lines are and how they stand, whose row the text takes, and the mark
    ties = [("tied", None), ("by", "assumed"), *stays.IN_ORDER, ("the text", "assumed")]
    assert runs(*MARKED, taken=-2) == [(-1, 2, True, 1)] and rests == [*ties, *MARK_RESTS]
    assert runs(*MARKED) == [(-1, 2, False, 1)] and rests == ties
    assert runs(*MARKED, taken=-3600) == [(-1, 2, False, 1)]
    assert runs(*MARKED, counts=["0"], taken=-2) == [(-1, 2, False, 0)]
    assert runs(*MARKED, counts=["many"], taken=-2) == [(-1, 2, False, None)]
    # one with no line past the call, and two at once, of which a line past it may be either's
    assert runs(*MARKED[:2]) == [(-1, None, False, None)]
    two = [("F1", -5, THIS_ROW), ("F2", -4, THIS_ROW), *MARKED[:2], ("F3", 2, THIS_ROW)]
    assert runs(*two) == [(-4, None, False, None), (-1, None, False, None)]
    # the same in two files, where each is told apart
    assert runs(*two, files=["g", "g", "f", "f", "f"]) == [(-4, None, False, None), (-1, 2, False, 1)]
    # where a line may give two counts, or be another print's, it gives none
    assert runs(*MARKED, counts=["1|2"], taken=-2) == [(-1, 2, False, None)]
    assert runs(*MARKED[:-1], ("F3+F4", 2, THIS_ROW)) == [(-1, 2, False, None)]
    # a pass open when it begins, or a line that may be one's: then the time may be another's
    for early in (("F1", -99, THIS_ROW), ("F1", -99, ASIDE)):
        assert runs(early, *MARKED, files=["g", *"fffff"], taken=-2) == [(-1, 2, False, 1)]
    # a line past the call that stands before it is none of its
    past, own = ("F3", -9, THIS_ROW), ("F2", -1, THIS_ROW)
    assert runs(past, own) == [(-1, None, False, None)] == runs(own, ("F1", 5, THIS_ROW))
    # a mark that rests on nothing shows the call all the same
    marks = flagged.pin.own_times
    flagged.pin.own_times = SimpleNamespace(of=lambda run: tuple(replace(one, rests=()) for one in marks.of(run)))  # type: ignore
    assert runs(*MARKED, taken=-2) == [(-1, 2, True, 1)] and rests == ties
    # nor of a run whose own line shows another id for its def's own value: its other lines are looked for by that one
    assert runs(("F1", -3, ASIDE), ("F2", -1, ASIDE)) == [(-1, None, False, None)]
    # an own line alone is a run as well
    assert runs(("F2", -1, THIS_ROW)) == [(-1, None, False, None)]


def test_a_line_that_may_come_from_another_print_leaves_the_marked_pass_open(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    pin = Flagged(tmp_path, monkeypatch, FLAGGED + BESIDE_IT)
    for word in ("F1+N1", "F1+B1"):  # a def that calls no recorder, and one that calls this
        assert pin.of([(word, -3, THIS_ROW), *MARKED[1:]]).recorded.made == stays.NOT_RUN
    # its lines need not surely be the row's: the text of its own line says whose it is
    maybe = [(word, second, MAY_BE_THIS_ROW if word[0] == "F" else row) for word, second, row in MARKED]
    assert not isinstance(pin.of(maybe).recorded.made, str)


# --- every pass of the recorder (design 3.15.142, C) ------------------------------------------------------------------


def test_every_pass_of_the_recorder_is_cut_host_by_host_and_none_may_be_unsure(
        pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    got = _recorders(pin.views())
    keys = (("key", "assumed"),)

    def _lines(among: Sequence[tuple[str, float, str]], files: Sequence[str]) -> Any:
        return _Lines(pin, monkeypatch, *among, files=files)

    lines: Any = _Lines(pin, monkeypatch, *OWN, ("R1", 5, THIS_ROW), ("R1", 7, THIS_ROW), ("R2", 8, THIS_ROW))
    lines._held[2].record.machine = "other"
    said = got.own_passes(lines, keys)
    assert said is not None and {host: [(one.first, one.by) for one in found] for host, found in said[0].items()} == {
        "host": [(AT, AT + datetime.timedelta(seconds=1)), (AT + datetime.timedelta(seconds=7), AT + datetime.timedelta(
            seconds=8))], "other": [(AT + datetime.timedelta(seconds=5), None)]}  # fmt: skip
    assert said[1] == (("tied", None), ("by", "assumed"), *stays.IN_ORDER)
    assert all(asked[-1]["key_premises"] == keys for asked in lines.asked)
    assert {site.span.line for site in lines.wanted} == {pin.line('"R1"'), pin.line('"R2"')}
    for row in (MAY_BE_THIS_ROW, ASIDE):
        lines = _Lines(pin, monkeypatch, *OWN, ("R1", 5, row))
        assert got.own_passes(lines, keys) is None
    # a line past the INSERT whose first line is not there: the pass is missing, and the count one short
    done = ("R2", 3, THIS_ROW)
    for among, files in (([*OWN, done], ()), ([done, *OWN], ()), ([*OWN, done], ("f", "f", "g"))):
        assert got.own_passes(_lines(among, files), keys) is None
    assert got.own_passes(_lines([*OWN, *OWN], ("g", "g", "f", "f")), keys) is not None


def test_the_one_recorder_puts_every_row_of_the_history_there(tmp_path: Path, pin: Pin) -> None:
    """Else a row may be there without a pass of its own, and stand in for one that a run did not leave."""
    assert _recorders(pin.views()).one_recorder
    assert not _recorders(pin.views(aside="COPY")).one_recorder
    assert not _recorders(pin.views(scope=ModuleBody(M))).one_recorder
    assert not _recorders(pin.views(born=UPDATE)).one_recorder
    note = "\n        def note(self, key):\n            self.cur.execute(\"COPY2\", {\":id\": key})\n"
    assert not _recorders(Pin(tmp_path, RECORD + note).views()).one_recorder


def test_the_row_said_the_value_where_every_row_of_the_history_copies_it(tmp_path: Path) -> None:
    """What the cursor's own lines are read by (byhistory): one handed its value may be told what the row never said."""
    got = _recorders(Pin(tmp_path / "copy").views())
    assert got.copies is not None and (stayed.HISTORY_ROWS, "assumed") in got.copies
    assert _recorders(Pin(tmp_path / "handed").views(copy=VALUES)).copies is None
    assert _recorders(Pin(tmp_path / "none").views(), SimpleNamespace(table=SK.TableKey("elsewhere"), row_key=HISTORY.row_key)
                      ).copies is None  # fmt: skip
