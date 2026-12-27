"""One pin's views and what to look for of a candidate (design 3.15.131), over a small dump written and read as a real
one is: the map's own loader, tree reader, flow view and call sites."""

from __future__ import annotations

import ast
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
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.keys import ArmKey, DefKey, Module, SiteKey, Span, to_json
from bamboo.codemap.core.models import (
    KEYS_SCHEMA,
    DistributionStamp,
    MapFragment,
)
from bamboo.codemap.core.prints import PrintKey, PrintSite, print_site_json
from bamboo.codemap.panda import newrows
from bamboo.codemap.panda import writes as MW
from bamboo.codemap.panda.logfiles import LogFile, LogFiles
from bamboo.codemap.sql import keys as SK
from bamboo.codemap.sql.statement import Deferred, read_statement, statement_json
from bamboo.querier import aims, assumed, driver, laidrows
from bamboo.querier import pinviews as V
from bamboo.querier import ran as R
from bamboo.querier.path import premises_of
from tests.codemap_roots import FIXTURE, fixture_roots

HERE = frozenset({KEYS_SCHEMA})
M = Module(FIXTURE, "pkg/m.py")
_SOURCE = textwrap.dedent('''\
    class Cursor:
        def execute(self, sql, v):
            pass

    class Proxy:
        cur: Cursor

        def _commit(self) -> bool:
            return True

        def _rollback(self) -> bool:
            return True

        def straight(self, log, v):
            log.info("start")
            self.cur.execute("UPDATE straight", v)
            log.info("ran")
            if not self._commit():
                raise RuntimeError
            log.info("done")

        def silent(self, v):
            self.cur.execute("UPDATE silent", v)

        def later(self, log, v):
            log.info("queued")
            self.cur.execute("UPDATE later", v)

        def locked(self, log, v, x):
            try:
                self.cur.execute("SELECT locked", v)
                log.info("held")
                self.cur.execute("UPDATE locked", v)
                if x:
                    log.info("one")
                else:
                    log.info("other")
            except Exception:
                self._rollback()
    ''')
OWNER = "pkg/m.py::Proxy."


def _lines(marker: str) -> list[int]:
    return [number for number, text in enumerate(_SOURCE.splitlines(), 1) if marker in text]


def _statement(line: int) -> Any:
    """The key of the statement that begins on *line* of the source; of a word there where none does."""
    found = next((one for one in ast.walk(ast.parse(_SOURCE)) if isinstance(one, ast.stmt) and one.lineno == line), None)
    return to_json(span_of(M, found) if found is not None else Span(M, line, 0, line, 1))


def _ends(name: str, commits: Sequence[int] = (), rollbacks: Sequence[int] = (), below: Any = (), ordinal: int = 0
          ) -> dict[str, Any]:  # fmt: skip
    """Where the def *name* ends its transactions, by the lines; *below*: (line, kinds, leaves), None where not read."""
    return {"def": to_json(DefKey(M, f"Proxy.{name}", ordinal)), "begins": [],
            "commits": [_statement(line) for line in commits], "rollbacks": [_statement(line) for line in rollbacks],
            "below": None if below is None else [{"at": _statement(line), "kinds": list(kinds), "leaves": leaves}
                                                 for line, kinds, leaves in below]}  # fmt: skip


class Pin:
    """The small pin's tree, its dump, and the calls of it that run a statement, by the statement's word."""

    def __init__(self, at: Path) -> None:
        self.root = at / "pin"
        package = self.root / "pkg"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("")
        (package / "m.py").write_text(_SOURCE)
        self.at = at
        calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": package}), {}))
        built = Builder(calls, calls.index).build()
        census = C.CensusStamp(C.UNHELD_REFERENCES, C.OVER[C.UNHELD_REFERENCES], U.FORMS,
                               C.BOUNDARIES[C.UNHELD_REFERENCES], 0, ())  # fmt: skip
        self.runs = {word: next(one.site for one in built if one.site.span.line == _lines(f"UPDATE {word}")[0]
                                and (one.callee or {}).get("attr") == "execute")
                     for word in ("straight", "silent", "later")}  # fmt: skip
        self.locked = [one.site for one in built if (one.callee or {}).get("attr") == "execute"
                       and one.site.span.line in (_lines("SELECT locked")[0], _lines("UPDATE locked")[0])]  # fmt: skip
        self.texts = {word: read_statement(SK.StatementKey(site, SK.digest(word)), f"UPDATE {word} SET a=:a", (),
                                           lambda column: None) for word, site in self.runs.items()}  # fmt: skip
        self.texts["later"] = replace(self.texts["later"], deferred=Deferred("sqls", "job"))
        prints = [print_site_json(PrintSite(PrintKey(one.site, None, 0), one.scope, "INFO", E.Template("concat", (E.Literal("a line"),))))
                  for one in built if (one.callee or {}).get("attr") == "info"]  # fmt: skip
        self.fields: dict[str, Any] = {
            "map_id": "panda", "derived_from": f"source-root:{self.root}", "keys_schema": KEYS_SCHEMA,
            "distributions": [DistributionStamp(system="test", distribution="fixture", packages=["pkg"])],
            "call_sites": [site_json(one) for one in built],
            "defs": [def_json(one) for one in defs_in_order(calls.index)], "censuses": [C.census_json(census)],
            "hand_ins": view.hand_ins_json(view.Sites(built, calls.index, unheld={}), {}), "print_sites": prints,
            "statements": [statement_json(one) for one in self.texts.values()],
            "def_ends": [_ends("straight", _lines("not self._commit()")),
                         _ends("locked", [], _lines("self._rollback()"))]}  # fmt: skip

    def dump(self, name: str = "map.json", **parts: Any) -> Path:
        path = self.at / name
        path.write_text(store.factored_json(MapFragment(**{**self.fields, **parts})))
        return path

    def candidate(self, word: str, **write: Any) -> driver.Statement:
        site = self.runs[word]
        made = MW.Write(site, MW.ModuleBody(site.span.module), None, None, "update", MW.WriteValue("runtime"),
                        statement=self.texts[word].key, **write)  # fmt: skip
        return driver.Statement(site, (made,), driver.OPEN)


@pytest.fixture(scope="module")
def pin(tmp_path_factory: pytest.TempPathFactory) -> Pin:
    return Pin(tmp_path_factory.mktemp("pinviews"))


# --- the five stops ---------------------------------------------------------------------------------------------------


def _why(*args: Any, **more: Any) -> str:
    with pytest.raises(V.PinStop) as stopped:
        V.opened(*args, **more)
    return stopped.value.why


def test_a_dump_is_refused_before_a_question_is_read(pin: Pin, tmp_path: Path) -> None:
    good = pin.dump()
    assert _why([], pin.root) == V.NO_DUMP
    assert _why([good, good], pin.root, keys=HERE) == V.SECOND_DUMP
    for name in ("", "source-root:", "elsewhere"):
        assert _why([pin.dump("unnamed.json", derived_from=name)], pin.root, keys=HERE) == V.NO_PIN
    assert _why([good], tmp_path, keys=HERE) == V.ANOTHER_PIN
    for version in ("", "0.45.1", "9.9.9"):
        assert _why([pin.dump("other.json", keys_schema=version)], pin.root, keys=HERE) == V.ANOTHER_KEYS
    assert V.opened([good], pin.root, keys=HERE).root == pin.root


def test_the_declared_set_is_one_version() -> None:
    """It moves with the builds the first run reads, by a commit here: a dump of any other is refused."""
    assert len(V.KEYS) == 1


# --- what is made when, and what is kept ------------------------------------------------------------------------------


def test_the_tree_is_read_only_when_it_is_asked_for(pin: Pin, tmp_path: Path) -> None:
    """A question that stops at INTAKE needs the dump's records alone."""
    gone = tmp_path / "gone"
    views = V.opened([pin.dump("gone.json", derived_from=f"source-root:{gone}")], gone, keys=HERE)
    assert views.attribute_named("Nobody.status").attribute is None and list(views.tables) == []
    with pytest.raises(view.SourceMismatch):
        _ = views.flow


def test_an_answer_of_the_map_is_read_once(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[tuple[str, Any]] = []

    def counted(name: str, key: int) -> None:
        def ask(*args: Any) -> str:
            asked.append((name, args[key]))
            return name

        monkeypatch.setattr(V.PV, name, ask)

    for name in ("line_form_of", "life_of"):
        counted(name, 1)
    counted("line_names", 0)
    views = V.opened([pin.dump()], pin.root, keys=HERE)
    for _ in range(3):
        views.line_form("panda-a.log")
        views.life_of("JobSpec")
        views.line_names("key")
    assert sorted(asked) == [("life_of", "JobSpec"), ("line_form_of", "panda-a.log"), ("line_names", "key")]


def test_the_prints_keep_the_dumps_order(pin: Pin) -> None:
    views: Any = V.opened([pin.dump()], pin.root, keys=HERE)
    views.logs = SimpleNamespace(records={"b": ["b1", "b2"], "a": ["a1"]})
    assert views.prints == ["b1", "b2", "a1"]


# --- the archive's rule per class -------------------------------------------------------------------------------------


def _copy(**more: Any) -> SimpleNamespace:
    return SimpleNamespace(**{"source": "ATLAS_PANDA.jobsArchived4", "partition_key": "modificationtime",
                              "partition_key_updated": False, "updates_unread": 0, "copy_age_days_at_least": 1,
                              "drop_days_at_least": 2, **more})  # fmt: skip


def _rule(pin: Pin, *copies: SimpleNamespace, read: bool = True, complete: bool = True, open_writes: tuple = (),
          attribute: Optional[str] = "JobSpec.modificationTime") -> str:  # fmt: skip
    views: Any = V.opened([pin.dump()], pin.root, keys=HERE)
    key = SK.ColumnKey(SK.TableKey("jobsarchived4"), "modificationtime")
    views.life_of = lambda spec: SimpleNamespace(archive=copies, archive_read=read, tables=())
    views.columns = SimpleNamespace(attribute_of={key: attribute}.__getitem__)
    views.writes = SimpleNamespace(writers_of=lambda a: SimpleNamespace(statements_complete=complete,
                                                                       open_writes=open_writes))  # fmt: skip
    return str(views.rule_of("JobSpec"))


def test_the_archives_rule_is_read_from_the_partition_key_and_its_writers(pin: Pin) -> None:
    assert _rule(pin) == laidrows.FREE and _rule(pin, _copy()) == laidrows.TIME_RULE
    assert _rule(pin, _copy(partition_key_updated=True)) == laidrows.WITHHOLD
    assert _rule(pin, _copy(), _copy(partition_key_updated=True)) == laidrows.WITHHOLD  # one table is enough
    # not read is never "nothing archived"
    assert _rule(pin, read=False) == laidrows.WITHHOLD == _rule(pin, _copy(), read=False)


def test_a_writer_not_read_withholds(pin: Pin) -> None:
    """R1813 2: a list that may lack a statement does not say that none updates the key."""
    assert _rule(pin, _copy(updates_unread=1)) == laidrows.WITHHOLD
    assert _rule(pin, _copy(), complete=False) == laidrows.WITHHOLD
    assert _rule(pin, _copy(), open_writes=("a write",)) == laidrows.WITHHOLD
    assert _rule(pin, _copy(), attribute=None) == laidrows.WITHHOLD
    assert _rule(pin, _copy(partition_key="")) == laidrows.WITHHOLD


def test_the_archives_days_are_the_least_of_any_table(pin: Pin) -> None:
    views: Any = V.opened([pin.dump()], pin.root, keys=HERE)
    assert (views.copy_days, views.drop_days) == (0, 0)
    views = V.opened([pin.dump()], pin.root, keys=HERE)
    views.tables = [SimpleNamespace(rows_of=name) for name in ("JobSpec", None, "FileSpec", "JobSpec")]
    held = {"JobSpec": (_copy(),), "FileSpec": (_copy(copy_age_days_at_least=3, drop_days_at_least=30),)}
    views.life_of = lambda spec: SimpleNamespace(archive=held[spec])
    assert (views.copy_days, views.drop_days) == (1, 2)


# --- what to look for -------------------------------------------------------------------------------------------------


def _at(sites: tuple[SiteKey, ...]) -> list[int]:
    return [site.span.line for site in sites]


def test_an_aim_holds_the_prints_that_say_a_run_came_reached_and_committed(pin: Pin) -> None:
    views = V.opened([pin.dump()], pin.root, keys=HERE)
    got = aims.aim(views, pin.candidate("straight"))
    assert isinstance(got, aims.Aim) and got.def_.qualname == "Proxy.straight"
    assert (_at(got.before), _at(got.reached_by), _at(got.committed)) == (
        _lines('"start"'), _lines('"ran"') + _lines('"done"'), _lines('"done"'))  # fmt: skip
    # no print at all: an Aim, and RAN says that nothing can be looked for
    silent = aims.aim(views, pin.candidate("silent"))
    assert isinstance(silent, aims.Aim) and (silent.before, silent.reached_by, silent.committed) == ((), (), ())


def test_an_aim_takes_no_print_after_a_commit_that_another_end_may_come_before(pin: Pin) -> None:
    """3.15.137: the def's own rollbacks, and its calls that may end the transaction, known or not."""
    (ran, *_), (commit,) = _lines('"ran"'), _lines("_commit()")

    def got(**more: Any) -> list[int]:
        views = V.opened([pin.dump("ends.json", def_ends=[_ends("straight", [commit], **more)])], pin.root, keys=HERE)
        found = aims.aim(views, pin.candidate("straight"))
        assert isinstance(found, aims.Aim) and _at(found.reached_by) == _lines('"ran"') + _lines('"done"')
        return _at(found.committed)

    assert got() == _lines('"done"')
    assert got(rollbacks=[ran]) == got(below=[(ran, ["rollback"], False)]) == got(below=None) == []
    assert got(below=[(_lines('"done"')[0], ["rollback"], False)]) == _lines('"done"')  # after the commit


def test_an_aim_carries_what_its_commit_prints_rest_on(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    views = V.opened([pin.dump()], pin.root, keys=HERE)
    names = ("no_runtime_methods", "outside_calls_back_only_handed")
    monkeypatch.setattr(type(views.path), "committed_by", lambda *_: (("a print",), names))
    got = aims.aim(views, pin.candidate("straight"))
    assert isinstance(got, aims.Aim) and got.committed == ("a print",)
    assert got.committed_rests == (("no_runtime_methods", None), ("outside-calls-back-only-handed", "assumed"))


# --- the prints that tell (3.15.139) ----------------------------------------------------------------------------------

ROW = SK.ColumnKey(SK.TableKey("things"), "id")
FILES = LogFiles((LogFile("panda-x.log", "followed", ("x", "y"), (("log-level-debug", "assumed"),)),
                  LogFile("panda-y.log", "followed", ("y",), ())), (("handler-settings-read", "holds"),))  # fmt: skip


def _telling(pin: Pin, text: str = "UPDATE things SET a=:a WHERE id=:id AND a=:b", **more: Any) -> tuple[aims.Telling, ...]:
    return _aim(pin, text, **more).telling


def _aim(pin: Pin, text: str = "UPDATE things SET a=:a WHERE id=:id AND a=:b", *, files: Any = FILES,
         printed: str = "v", kind: str = "update", identity: Any = frozenset({ROW}),
         columns: tuple[SK.ColumnKey, ...] = (), beside: tuple[str, ...] = ()) -> aims.Aim:  # fmt: skip
    """What to look for of the statement *text* at ``straight``, whose identity bind the code fills with ``v``, or on
    some way with one of *beside*; its print "start" writes ``v``, or another name, to *files*."""
    site = pin.runs["straight"]
    read = read_statement(SK.StatementKey(site, SK.digest(text)), text, (), lambda column: None)
    views: Any = V.opened([pin.dump("tells.json", statements=[statement_json(read)])], pin.root, keys=HERE)
    views.whole_where = lambda one: () if one.key == read.key else None
    value = _name(views, site)
    views.fills_of = lambda _text, bind: SimpleNamespace(
        whole=bind == ":id", premises=(("a fill", "holds"),),
        fills=[SimpleNamespace(value=one) for one in (value[0], *(_place(site, one) for one in beside))])  # fmt: skip
    (start,) = views.path.must_show(views.flow.statement_of(site.span)).before
    hole = value[1] if printed == "v" else E.Name(printed, value[1].bindings)
    views.files_of = lambda _site: files
    views.logs = SimpleNamespace(records={start: [SimpleNamespace(
        key=SimpleNamespace(site=start, logger=None), template=E.Template("fstring", (E.Hole(hole),)))]})  # fmt: skip
    made = MW.Write(site, MW.ModuleBody(site.span.module), None, None, kind, MW.WriteValue("runtime", bind=":id"),
                    statement=read.key, columns=columns)  # fmt: skip
    views.writes = SimpleNamespace(statements={read.key: read}, writes=[made])
    got = aims.aim(views, driver.Statement(site, (made,), driver.OPEN), identity)
    assert isinstance(got, aims.Aim) and got.before == (start,)
    return got


def _place(site: SiteKey, text: str) -> Span:
    """Where *text*, an argument, stands in the call at *site*."""
    at = _SOURCE.splitlines()[site.span.line - 1].index(text)
    return Span(site.span.module, site.span.line, at, site.span.line, at + len(text))


def _name(views: Any, site: SiteKey) -> tuple[Any, Any]:
    """The place of ``v`` in the call at *site*, and what the view reads there."""
    after = _place(site, ", v)")
    span = replace(after, col=after.col + 2, end_col=after.col + 3)
    return span, views.flow.expr_of(span)


def test_a_print_tells_where_its_line_surely_lands_and_names_the_row_taken(pin: Pin) -> None:
    (one,) = _telling(pin)
    assert _at(tuple(one.sites)) == _lines('"start"') and one.holds.sure and one.side == R.BEFORE
    assert list(one.files.values()) == [{"x": (FILES.files[0],), "y": FILES.files}]
    assert one.rests == (("a fill", "holds"), ("handler-settings-read", "holds"), ("rows-written-by-corpus", "assumed"),
                         ("mcp-dated", None), ("log-lines-not-lost", "assumed"), ("log-machines-listed", "assumed"))
    # an INSERT that gives the row its identity takes it by that
    insert = "INSERT INTO things (id,a) VALUES (:id,:a)"
    assert len(_telling(pin, insert, kind="insert", columns=(ROW,))) == 1
    assert _telling(pin, insert, kind="insert") == ()


def test_a_print_does_not_tell_where_a_run_could_pass_and_leave_no_line_of_the_row(pin: Pin) -> None:
    assert _telling(pin, printed="other") == ()  # it names another value
    assert _telling(pin, beside=('"UPDATE straight"',)) == ()  # on some way it takes its row by a constant
    for where in ("id=:id OR a=:b", "a=:b", "id<:id"):
        assert _telling(pin, "UPDATE things SET a=:a WHERE " + where) == ()  # a row of another id may be taken
    assert _telling(pin, identity=frozenset()) == ()  # by which column a row is named is not known
    # a file of one name is a "may", or is not known: a line by that name may be nowhere it is looked for
    for files in (None, LogFiles((), (), ("unknown record",)), replace(FILES, unfiled=("z",)),
                  replace(FILES, files=(FILES.files[0], replace(FILES.files[1], names=("z",), landing=None)))):
        assert _telling(pin, files=files) == ()


def test_an_aim_names_the_bind_that_a_run_takes_its_row_by(pin: Pin) -> None:
    """3.15.149, B2: whatever else the text asks, and whether or not a print of the def names the row."""
    assert _aim(pin).binds == (":id",) == _aim(pin, printed="other").binds
    assert _aim(pin, "INSERT INTO things (id,a) VALUES (:id,:a)", kind="insert", columns=(ROW,)).binds == (":id",)
    for where in ("id=:id OR a=:b", "a=:b", "id<:id"):
        assert _aim(pin, "UPDATE things SET a=:a WHERE " + where).binds == ()
    assert _aim(pin, identity=frozenset()).binds == ()


def test_an_aim_carries_what_taking_its_row_by_the_value_rests_on(pin: Pin) -> None:
    """3.15.151, A: apart from what a print's not being there rests on, which holds it too."""
    got = _aim(pin)
    (one, *_) = got.telling
    assert got.taken_rests and set(got.taken_rests) < set(one.rests)
    assert not set(got.taken_rests) & {*aims.EVERY_LINE, *aims.NO_OTHER_PROCESS}
    assert _aim(pin, printed="other").taken_rests == got.taken_rests  # a print that names the row or none
    assert _aim(pin, identity=frozenset()).taken_rests == () == _aim(pin, "UPDATE things SET a=:a WHERE a=:b").taken_rests


def test_an_aim_names_the_bind_of_each_text_that_may_run(monkeypatch: pytest.MonkeyPatch) -> None:
    binds = {"a": ":id", "b": ":key", "c": ":id"}
    monkeypatch.setattr(aims, "takes_by", lambda text, identity, whole: SimpleNamespace(bind=binds[text.name], rests=()))
    monkeypatch.setattr(aims, "filled_by", lambda flow, held: tuple(fill for _rests, fill in held))
    views: Any = SimpleNamespace(writes=SimpleNamespace(statements={one: SimpleNamespace(op="update", name=one) for one in binds}),
                                 whole_where=None, fills_of=lambda text, bind: f"{text.name}{bind}", flow=None)  # fmt: skip
    candidate: Any = SimpleNamespace(writes=[SimpleNamespace(statement=one) for one in "abca"])
    assert aims._taken(views, candidate, {ROW}) == (("a:id", "b:key", "c:id"), (":id", ":key"))


HOLDS = "SELECT a FROM things WHERE id=:id FOR UPDATE NOWAIT"


def _sides(pin: Pin, *named: str, lock: Any = HOLDS, other: bool = False, known: Any = (), own: str = "",
           aside: bool = False, beside: bool = False, table: str = "jedi_tasks", keyed: bool = True,
           files: Any = None) -> dict[str, list[list[int]]]:  # fmt: skip
    """On which sides which prints of ``locked`` tell of its UPDATE: *named*, those that name the row.  *lock*: the text
    or texts of the SELECT before; *other*: another name stands under its bind; *known*: what stands in the statements
    with a call that may end the transaction, None where they are not known; *own*: a print of the UPDATE's own binds;
    *files*: by a print's word, else each has its files; *aside*: the SELECT is put aside to run later; *beside*: on
    some way a constant stands under its bind; *keyed*: the UPDATE's table has an identity."""
    at, target = pin.locked
    text = "UPDATE things SET a=:a WHERE id=:id"
    read = [read_statement(SK.StatementKey(site, SK.digest(one)), one, (), lambda column: None)
            for site, one in [*((at, one) for one in ([lock] if isinstance(lock, str) else lock)), (target, text)]]
    if aside:
        read[0] = replace(read[0], deferred=Deferred("sqls", "job"))
    views: Any = V.opened([pin.dump("sides.json", statements=[statement_json(one) for one in read])], pin.root,
                          keys=HERE)  # fmt: skip
    views.tables = [SimpleNamespace(name=table.upper(), identity=["ID"] if keyed else []),
                    SimpleNamespace(name="OTHERS", identity=[] if keyed else ["ID"])]  # fmt: skip
    views.whole_where = lambda one: ()

    def fills(statement: Any, bind: str) -> Any:
        place = _name(views, statement.key.site)[0]
        if other and statement.op != "update":
            (line,) = _lines("if x:")
            col = _SOURCE.splitlines()[line - 1].index("x:")
            place = Span(target.span.module, line, col, line, col + 1)
        constant = [_place(statement.key.site, '"SELECT locked"')] if beside and statement.op != "update" else []
        held = [SimpleNamespace(value=one) for one in (place, *constant)]
        return SimpleNamespace(whole=True, premises=(), fills=held)

    views.fills_of = fills
    where = {word: next(one for one in views.path.stand_in.prints_of(views.flow.function_of(
        views.flow.statement_of(target.span))) if one.span.line == _lines(f'"{word}"')[0])
             for word in ("held", "one", "other")}  # fmt: skip
    v = _name(views, target)[1]
    views.files_of = lambda site: (files or {}).get(next(word for word, one in where.items() if one == site), FILES)
    views.logs = SimpleNamespace(records={where[word]: [SimpleNamespace(
        key=SimpleNamespace(site=where[word], logger=None), template=E.Template("fstring", (E.Hole(v),)))]
        for word in named})  # fmt: skip
    shown = [SimpleNamespace(print=where[own.strip("?")], text=None if "?" in own else "its text")] if own else []
    views.bind_prints = SimpleNamespace(of=lambda run: shown)
    lines = _SOURCE.splitlines()
    views.may_end_of = lambda def_: None if known is None else [
        one.key for one in views.flow.stmts_of(def_) if any(word in lines[one.key.line - 1] for word in known)]
    made = MW.Write(target, MW.ModuleBody(target.span.module), None, None, "update",
                    MW.WriteValue("runtime", bind=":a"), statement=read[-1].key, table=SK.TableKey(table))  # fmt: skip
    views.writes = SimpleNamespace(statements={one.key: one for one in read}, writes=[made])
    got = aims.aim(views, driver.Statement(target, (made,), driver.OPEN), frozenset({ROW}))
    assert isinstance(got, aims.Aim) and all(one.sites <= got.prints for one in got.telling)
    found: dict[str, list[list[int]]] = {}
    for one in got.telling:
        found.setdefault(one.side, []).append(_at(tuple(sorted(one.sites, key=lambda site: site.span.line))))
    return found


HELD, ONE, OTHER = (_lines(f'"{word}"') for word in ("held", "one", "other"))


def test_a_print_tells_past_the_rows_lock_and_after_the_write(pin: Pin) -> None:
    """3.15.142: before the write, past a SELECT .. FOR UPDATE of the row, and on every way after it."""
    assert _sides(pin, "held", "one", "other") == {
        R.BEFORE: [HELD], R.LOCKED: [HELD], R.AFTER: [[*ONE, *OTHER]]}  # fmt: skip
    assert _sides(pin, "held") == {R.BEFORE: [HELD], R.LOCKED: [HELD]} and _sides(pin) == {}
    assert _sides(pin, "one") == {} == _sides(pin, "other", files={"other": None})
    # where it is not known which calls may end the transaction, a line before the write alone tells
    assert _sides(pin, "held", "one", "other", known=None) == {R.BEFORE: [HELD]}
    # nor past one of them, between the lock and the write or between the write and the line
    assert _sides(pin, "held", "one", "other", known=('"held"',)) == {R.BEFORE: [HELD], R.AFTER: [[*ONE, *OTHER]]}
    assert _sides(pin, "held", "one", "other", known=("if x:",)) == {R.BEFORE: [HELD], R.LOCKED: [HELD]}


def test_a_line_past_a_write_that_may_stand_though_it_raised_rests_on_its_having_done_nothing(
        pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """3.15.147: a run whose write raised printed no line after it; one before it, it did."""
    asked: list[Any] = []
    made: list[aims.Telling] = []
    real = aims.Telling

    def raised(path: Any, target: Any, commits: Any, rollbacks: Any) -> bool:
        asked.append(([one.line for one in commits], [one.line for one in rollbacks]))
        return True

    def telling(*args: Any) -> aims.Telling:
        made.append(real(*args))
        return made[-1]

    monkeypatch.setattr(aims.Path, "may_stand_raised", raised)
    monkeypatch.setattr(aims, "Telling", telling)
    assert _sides(pin, "held", "one", "other")[R.AFTER] and _sides(pin, "held", "one", "other", known=('"held"',))
    assert {(one.side, set(aims.RAISED) <= set(one.rests)) for one in made} == {
        (R.BEFORE, False), (R.LOCKED, False), (R.AFTER, True)}  # fmt: skip
    (rollback,) = _lines("            self._rollback()")
    assert asked == [([], [rollback]), (_lines('"held"'), [rollback])]  # a call that may end it counts as a commit
    # a write that the premise does not speak of has no line that tells after it
    assert _sides(pin, "held", "one", "other", table="things") == {R.BEFORE: [HELD], R.LOCKED: [HELD]}


@pytest.mark.parametrize("said", [None, ("outside_calls_back_only_handed",)])
def test_no_other_sql_runs_past_a_line_that_tells_past_the_lock(
        pin: Pin, monkeypatch: pytest.MonkeyPatch, said: Any) -> None:  # fmt: skip
    """PATH.past_lock is asked with every statement of the def that runs SQL and every def with one, and what the calls
    it read rest on goes with the absence; and that no other run commits on the connection meanwhile (R2069)."""
    asked: list[Any] = []

    def past_lock(path: Any, target: Any, stmt: Any, locks: Any, ends: Any, runs: Any, runners: Any) -> Any:
        asked.append((sorted(one.line for one in runs), sorted(one.qualname for one in runners)))
        return said

    made: list[aims.Telling] = []
    real = aims.Telling

    def telling(*args: Any) -> aims.Telling:
        made.append(real(*args))
        return made[-1]

    monkeypatch.setattr(aims.Path, "past_lock", past_lock)
    monkeypatch.setattr(aims, "Telling", telling)
    assert _sides(pin, "held").get(R.LOCKED) == (None if said is None else [HELD])
    before, *locked = made
    assert [set(one.rests) - set(before.rests) for one in locked] == (
        [] if said is None else [{*premises_of(said), (assumed.ONE_RUN, "assumed")}])  # fmt: skip
    # the same on the side after the write, and not before it
    made.clear()
    _sides(pin, "one", "other")
    assert [(one.side, (assumed.ONE_RUN, "assumed") in one.rests) for one in made] == [(R.AFTER, True)]
    assert (assumed.ONE_RUN, "assumed") not in before.rests
    assert aims.RAISED == ((assumed.RAISED_DID_NOTHING, "assumed"), ("runner-runs-only-sql", "assumed"))
    assert not any(aims.RAISED[0] in one.rests for one in (before, *locked, *made))  # its handler rolls back
    assert asked == [(_lines('"SELECT locked"') + _lines('"UPDATE locked"'), ["Proxy.locked"])]


def test_the_ways_of_a_run_that_changed_the_row_are_the_maps(pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:
    """With the arm that a count test leaves such a run, one of the two prints is enough, and no other is asked for."""
    asked: list[Any] = []

    def arms(flow: Any, run: Any, one_row: bool = False) -> Any:
        asked.append((run, one_row))
        (test,) = [one.key for one in flow.stmts_of(flow.function_of(run)) if one.key.line == _lines("if x:")[0]]
        return (ArmKey(test, "body", 0),)

    monkeypatch.setattr(aims, "arms_where_changed", arms)
    assert _sides(pin, "held", "one", "other")[R.AFTER] == [ONE] and _sides(pin, "one") == {R.AFTER: [ONE]}
    assert _sides(pin, "other") == {} and {one_row for _run, one_row in asked} == {True}
    # a table with no identity may hold the object in several rows
    asked.clear()
    assert _sides(pin, "one", keyed=False) == {R.AFTER: [ONE]} and {one_row for _run, one_row in asked} == {False}
    monkeypatch.setattr(aims, "arms_where_changed", lambda *args, **more: None)  # a count that is of many runs
    assert _sides(pin, "one", "other") == {}


def test_an_aim_looks_for_every_print_that_tells() -> None:
    tells: Any = aims.Telling({"after": {}}, None, ())  # type: ignore[dict-item, arg-type]
    made: Any = aims.Aim("site", "statement", "def", (), (), (), (), (tells,))  # type: ignore[arg-type]
    assert made.prints == {"after"}


@pytest.mark.parametrize("lock", [
    "SELECT a FROM things WHERE id=:id", "SELECT a FROM things WHERE a=:id FOR UPDATE",
    "SELECT a FROM things WHERE id=:id OR a=:a FOR UPDATE", "SELECT a FROM things WHERE id=:id FOR UPDATE SKIP LOCKED",
    "UPDATE things SET a=:a WHERE id=:id", (HOLDS, "SELECT a FROM things WHERE id=:id")])  # fmt: skip
def test_a_statement_that_may_leave_the_row_to_another_run_is_no_lock_of_it(pin: Pin, lock: Any) -> None:
    assert _sides(pin, "held", lock=lock) == {R.BEFORE: [HELD]}


def test_a_lock_of_another_row_is_none(pin: Pin) -> None:
    """By the value: the very name, with the same bindings, that the write takes its row by."""
    assert _sides(pin, "held", other=True) == {R.BEFORE: [HELD]}
    assert _sides(pin, "held", beside=True) == {R.BEFORE: [HELD]} == _sides(pin, "held", aside=True)
    assert _sides(pin, "held", lock=(HOLDS, HOLDS.replace(" NOWAIT", ""))) == {R.BEFORE: [HELD], R.LOCKED: [HELD]}


def test_a_print_of_the_writes_own_binds_names_the_row_by_the_text_it_shows(pin: Pin) -> None:
    assert _sides(pin, own="held") == {R.BEFORE: [HELD], R.LOCKED: [HELD]}
    assert _sides(pin, own="held?") == {}  # the message holds no text of the run's


def test_an_absence_rests_on_the_two_keys_of_the_log_files() -> None:
    assert aims.EVERY_LINE == ((assumed.LINES_KEPT, "assumed"), (assumed.MACHINES_LISTED, "assumed"))


def test_a_statement_put_aside_is_not_looked_for_where_it_stands(pin: Pin) -> None:
    views = V.opened([pin.dump()], pin.root, keys=HERE)
    site = pin.runs["later"]
    assert aims.aim(views, pin.candidate("later")) == aims.NoAim(site, aims.ELSEWHERE)
    moved = pin.candidate("straight", runs_at=site)
    assert aims.aim(views, moved) == aims.NoAim(pin.runs["straight"], aims.ELSEWHERE)
    queued = replace(pin.texts["silent"], queued="a topic")
    views = V.opened([pin.dump("queued.json", statements=[statement_json(queued)])], pin.root, keys=HERE)
    assert aims.aim(views, pin.candidate("silent")) == aims.NoAim(pin.runs["silent"], aims.ELSEWHERE)


def test_a_def_with_no_record_of_its_ends_gives_no_committed_print(pin: Pin) -> None:
    views = V.opened([pin.dump("bare.json", def_ends=[])], pin.root, keys=HERE)
    got = aims.aim(views, pin.candidate("straight"))
    assert isinstance(got, aims.Aim) and got.committed == () and _at(got.reached_by) != []


def test_a_commit_at_no_statement_raises(pin: Pin) -> None:
    """An end left out would join two transactions."""
    views = V.opened([pin.dump("wrong.json", def_ends=[_ends("straight", [1])])], pin.root, keys=HERE)
    with pytest.raises(KeyError):
        aims.aim(views, pin.candidate("straight"))


def test_two_defs_of_one_name_have_each_its_own_ends(pin: Pin) -> None:
    views = V.opened([pin.dump()], pin.root, keys=HERE)
    first = views.flow.function_of(views.flow.statement_of(pin.runs["straight"].span))
    assert first is not None and [len(ends) for ends in views.ends_of(first)] == [1, 0]
    (line,) = _lines("_commit()")
    undone = V.opened([pin.dump("undone.json", def_ends=[_ends("straight", [], [line])])], pin.root, keys=HERE)
    commits, rollbacks = undone.ends_of(first)
    assert commits == [] and [key.line for key in rollbacks] == [line]
    twice: Any = V.opened([pin.dump("twice.json", def_ends=[_ends("straight", [line]), _ends("straight", [], [line], None, 1)])],
                          pin.root, keys=HERE)  # fmt: skip
    second = replace(first, ordinal=1)
    twice.flow = SimpleNamespace(index=SimpleNamespace(records=[*views.flow.index.records, second]),
                                 stmts_of=lambda _def: views.flow.stmts_of(first))  # fmt: skip
    assert [[key.line for key in ends] for ends in (*twice.ends_of(first), *twice.ends_of(second))] == [[line], [], [], [line]]
    assert (twice.may_end_of(first), twice.may_end_of(second)) == ([], None)


def test_a_def_with_no_record_ends_none_and_one_that_the_corpus_does_not_hold_is_refused(pin: Pin) -> None:
    views = V.opened([pin.dump()], pin.root, keys=HERE)
    silent = DefKey(M, "Proxy.silent")
    assert (views.ends_of(silent), views.may_end_of(silent), views.ends_none(silent)) == (([], []), [], True)
    for ask in (views.ends_of, views.may_end_of, views.ends_none):
        with pytest.raises(KeyError):
            ask(DefKey(M, "Proxy.gone"))


def test_a_def_ends_none_only_where_neither_it_nor_a_call_of_it_may(pin: Pin) -> None:
    line, *_ = _lines('"ran"')

    def got(**ends: Any) -> bool:
        views = V.opened([pin.dump("none.json", def_ends=[_ends("straight", **ends)])], pin.root, keys=HERE)
        return views.ends_none(DefKey(M, "Proxy.straight"))

    assert got()  # one that begins a transaction alone
    assert not any(got(**ends) for ends in (
        {"commits": [line]}, {"rollbacks": [line]}, {"below": [(line, ["rollback"], False)]}, {"below": None}))  # fmt: skip


def test_the_statements_that_may_end_a_transaction_below_them_are_known_or_not(pin: Pin) -> None:
    """3.15.135: [] says that no call may; None that it is not known which, and never that there is none."""
    line, *_ = _lines('"ran"')

    def got(below: Any = ()) -> Optional[list[int]]:
        views = V.opened([pin.dump("below.json", def_ends=[_ends("straight", _lines("_commit()"), below=below)])],
                         pin.root, keys=HERE)  # fmt: skip
        found = views.may_end_of(DefKey(M, "Proxy.straight"))
        return None if found is None else [key.line for key in found]

    assert got() == []
    assert got([(line, ["commit", "rollback"], False)]) == [line]
    assert got([(line, ["commit"], True)]) is None  # where a with is left: at no statement of its own
    assert got(None) is None  # a build with no call read
    with pytest.raises(KeyError):
        got([(1, ["commit"], False)])


def test_a_statement_in_no_def_has_no_aim(pin: Pin) -> None:
    views: Any = V.opened([pin.dump()], pin.root, keys=HERE)
    views.flow = SimpleNamespace(statement_of=lambda span: span, function_of=lambda statement: None)
    assert aims.aim(views, pin.candidate("straight")) == aims.NoAim(pin.runs["straight"], aims.NO_DEF)


def test_a_census_key_is_judged_by_its_census_and_a_write_premise_by_its_attributes(
        pin: Pin, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """The output contract v0.10.9, (4): the census speaks of every attribute at once, its writers' answer of one."""
    views = V.opened([pin.dump()], pin.root, keys=HERE)
    monkeypatch.setattr(V.PV, "census_premise_of", lambda fragment, key: f"{key}'s census" if fragment is views.fragment else None)
    given = [("callers-seen", None), ("callers-seen", "holds"), ("no-walked-past-stores", "holds"), ("no-walked-past-sql", None),
             ("host-clocks-in-step", "assumed"), ("a rule", None)]  # fmt: skip
    assert views.judged(given) == (("callers-seen", "callers-seen's census"), *given[2:])
    # what a producer found broken for the case is not made whole by the head's word
    assert views.judged([("callers-seen", "broken"), ("callers-seen", None)]) == (
        ("callers-seen", "broken"), ("callers-seen", "callers-seen's census"))  # fmt: skip


def test_the_tables_a_run_puts_a_row_of_a_new_id_into() -> None:
    """ppEventServiceJob: into jobsDefined4 or jobsActive4, its id the sequence's."""
    def at(line: int, col: int = 0) -> SiteKey:
        return SiteKey(Span(Module(FIXTURE, "pkg/m.py"), line, col, line, col + 1), "call")

    def row(site: SiteKey, table: Optional[str], why: Optional[str] = None) -> dict[str, Any]:
        held = SK.TableKey(table) if table else None
        by = (SK.ColumnKey(held, "id"),) if held is not None and why is None else ()
        return newrows.new_row_json(newrows.NewRow(SK.StatementKey(site, SK.digest(f"{table}{why}")), held, by, why))

    def said(*rows: Any, ops: Sequence[str] = ("insert", "insert"), whole: bool = True, beside: Sequence[Any] = ()) -> Any:
        rows = rows or (("t",), ("u",))
        held = [row(at(7), *one) for one in rows] + [row(at(7, 9), "v"), row(at(8), "v"), *beside]
        texts = {SK.StatementKey(at(7), SK.digest(str(n))): SimpleNamespace(op=op) for n, op in enumerate(ops)}
        views = object.__new__(V.PinViews)
        views.writes = SimpleNamespace(statements=texts)  # type: ignore[assignment]
        views.fragment = SimpleNamespace(keys_schema=KEYS_SCHEMA, new_rows=held, statement_runs=[
            {"site": to_json(at(7)), "complete": whole}, {"site": to_json(at(7, 9)), "complete": True}])  # fmt: skip
        return views.new_ids(at(7))

    both = {SK.TableKey("t"), SK.TableKey("u")}
    assert said() == both  # and not of another run on its line
    assert said(("t",), ("u", newrows.BY_BIND)) == {SK.TableKey("t")}
    assert said(("u", newrows.BY_BIND), ("u",)) == frozenset()  # one of the table's texts is not by a sequence
    assert said(("t",), (None, newrows.NO_TABLE)) == frozenset()  # it may be any table
    assert said(ops=("insert", "update")) == said(whole=False) == frozenset()  # a text that is none, or not known


def test_a_where_read_whole_rests_on_what_its_comments_are_read_on(pin: Pin) -> None:
    """Statement.rests and a part the code fills, each with its verdict: a census's is the one the build recorded."""
    stamp = C.CensusStamp(C.UNHELD_REFERENCES, C.OVER[C.UNHELD_REFERENCES], U.FORMS, C.BOUNDARIES[C.UNHELD_REFERENCES],
                          0, (), premises=(C.Verdict(C.CALLERS_SEEN, C.HOLDS),))  # fmt: skip
    views = V.opened([pin.dump("rests.json", censuses=[C.census_json(stamp)])], pin.root, keys=HERE)
    site = pin.runs["straight"]

    def rests(text: str, *held: str) -> Any:
        read = read_statement(SK.StatementKey(site, SK.digest(text)), text, (), lambda column: None)
        return views.whole_where(replace(read, rests=held))

    stays = (V.PV.FILLED_STAYS, "assumed")
    assert rests("UPDATE t SET a=:a WHERE id=:id") == ()
    assert rests("UPDATE {}.t SET a=:a WHERE id=:id") == (stays,)
    assert rests("UPDATE t SET a=:a WHERE id=:id /*...*/", C.CALLERS_SEEN) == ((C.CALLERS_SEEN, "holds"),)
    assert rests("UPDATE {}.t SET a=:a WHERE id=:id /* ... */", C.CALLERS_SEEN, V.PV.FILLED_STAYS) == (
        stays, (C.CALLERS_SEEN, "holds"))  # fmt: skip
    assert rests("UPDATE t SET a=:a WHERE id=:id {}", C.CALLERS_SEEN) is None
