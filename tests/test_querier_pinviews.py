"""One pin's views and what to look for of a candidate (design 3.15.131), over a small dump written and read as a real
one is: the map's own loader, tree reader, flow view and call sites."""

from __future__ import annotations

import textwrap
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
from bamboo.codemap.core.keys import SiteKey, Span
from bamboo.codemap.core.models import (
    KEYS_SCHEMA,
    Anchor,
    DistributionStamp,
    FunctionPrintsNode,
    MapFragment,
    PrintStatement,
)
from bamboo.codemap.panda import writes as MW
from bamboo.codemap.panda.logfiles import LogFile, LogFiles
from bamboo.codemap.sql import keys as SK
from bamboo.codemap.sql.statement import Deferred, read_statement, statement_json
from bamboo.querier import aims, driver, laidrows, positive
from bamboo.querier import pinviews as V
from tests.codemap_roots import fixture_roots

HERE = frozenset({KEYS_SCHEMA})
_SOURCE = textwrap.dedent('''\
    class Cursor:
        def execute(self, sql, v):
            pass

    class Proxy:
        cur: Cursor

        def _commit(self) -> bool:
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
    ''')
OWNER = "pkg/m.py::Proxy."


def _lines(marker: str) -> list[int]:
    return [number for number, text in enumerate(_SOURCE.splitlines(), 1) if marker in text]


def _ends(name: str, commits: list[int]) -> dict[str, Any]:
    return {"owner": OWNER + name, "begins": [], "commits": commits, "rollbacks": [], "runs": [], "through": []}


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
        self.texts = {word: read_statement(SK.StatementKey(site, SK.digest(word)), f"UPDATE {word} SET a=:a", (),
                                           lambda column: None) for word, site in self.runs.items()}  # fmt: skip
        self.texts["later"] = replace(self.texts["later"], deferred=Deferred("sqls", "job"))
        prints = [FunctionPrintsNode(name=f"panda:{OWNER}{name}", description="", map_id="panda", derived_from="x",
                                     owner=OWNER + name, function=name, count=len(at),
                                     statements=[PrintStatement(line=line, level="info") for line in at],
                                     anchor=Anchor(package="pkg", file="pkg/m.py",
                                                   line_start=_lines(f"def {name}(")[0]))
                  for name, at in (("straight", _lines("log.info(")[:3]), ("later", _lines('"queued"')))]  # fmt: skip
        self.fields: dict[str, Any] = {
            "map_id": "panda", "derived_from": f"source-root:{self.root}", "keys_schema": KEYS_SCHEMA,
            "distributions": [DistributionStamp(system="test", distribution="fixture", packages=["pkg"])],
            "call_sites": [site_json(one) for one in built],
            "defs": [def_json(one) for one in defs_in_order(calls.index)], "censuses": [C.census_json(census)],
            "hand_ins": view.hand_ins_json(view.Sites(built, calls.index, unheld={}), {}), "function_prints": prints,
            "statements": [statement_json(one) for one in self.texts.values()],
            "transactions": [_ends("straight", _lines("_commit()"))]}  # fmt: skip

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

    for name in ("line_form_of", "transactions_of", "life_of"):
        counted(name, 1)
    counted("line_names", 0)
    views = V.opened([pin.dump()], pin.root, keys=HERE)
    for _ in range(3):
        views.line_form("panda-a.log")
        views.transactions_of("x::f")
        views.life_of("JobSpec")
        views.line_names("key")
    assert sorted(asked) == [("life_of", "JobSpec"), ("line_form_of", "panda-a.log"), ("line_names", "key"),
                             ("transactions_of", "x::f")]  # fmt: skip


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
        record = {**_ends("straight", [commit]), **more}
        views = V.opened([pin.dump("ends.json", transactions=[record])], pin.root, keys=HERE)
        found = aims.aim(views, pin.candidate("straight"))
        assert isinstance(found, aims.Aim) and _at(found.reached_by) == _lines('"ran"') + _lines('"done"')
        return _at(found.committed)

    may = {"line": ran, "ends": [{"kind": "rollback", "way": ["f:1"]}]}
    assert got() == _lines('"done"')
    assert got(rollbacks=[ran]) == got(through=[may]) == got(through=None) == []
    assert got(through=[{**may, "line": _lines('"done"')[0]}]) == _lines('"done"')  # after the commit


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


def _telling(pin: Pin, text: str = "UPDATE things SET a=:a WHERE id=:id AND a=:b", *, files: Any = FILES,
             printed: str = "v", kind: str = "update", identity: Any = frozenset({ROW}),
             columns: tuple[SK.ColumnKey, ...] = (),
             beside: tuple[str, ...] = ()) -> tuple[aims.Telling, ...]:  # fmt: skip
    """The telling prints of the statement *text* at ``straight``, whose identity bind the code fills with ``v``, or on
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
    return got.telling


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
    assert _at((one.site,)) == _lines('"start"') and one.holds.sure
    assert one.files == {"x": (FILES.files[0],), "y": FILES.files}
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


def test_the_two_keys_an_absence_rests_on_are_listed_by_no_contract_yet() -> None:
    """tmaeno has not been asked for them: until then a claim on an absence is withheld."""
    for key in (aims.LINES_KEPT, aims.MACHINES_LISTED):
        assert not any(key in one.assumed | one.facts for one in positive.LISTED.values())
    held = positive.stand(aims.EVERY_LINE, None, {}).withheld
    assert held == tuple((key, positive.UNLISTED_ASSUMED) for key in (aims.LINES_KEPT, aims.MACHINES_LISTED))


def test_a_statement_put_aside_is_not_looked_for_where_it_stands(pin: Pin) -> None:
    views = V.opened([pin.dump()], pin.root, keys=HERE)
    site = pin.runs["later"]
    assert aims.aim(views, pin.candidate("later")) == aims.NoAim(site, aims.ELSEWHERE)
    moved = pin.candidate("straight", runs_at=site)
    assert aims.aim(views, moved) == aims.NoAim(pin.runs["straight"], aims.ELSEWHERE)
    queued = replace(pin.texts["silent"], queued="a topic")
    views = V.opened([pin.dump("queued.json", statements=[statement_json(queued)])], pin.root, keys=HERE)
    assert aims.aim(views, pin.candidate("silent")) == aims.NoAim(pin.runs["silent"], aims.ELSEWHERE)


def test_a_def_with_no_transactions_record_gives_no_committed_print(pin: Pin) -> None:
    views = V.opened([pin.dump("bare.json", transactions=[])], pin.root, keys=HERE)
    got = aims.aim(views, pin.candidate("straight"))
    assert isinstance(got, aims.Aim) and got.committed == () and _at(got.reached_by) != []


def test_a_commit_at_no_statement_raises(pin: Pin) -> None:
    """An end left out would join two transactions."""
    views = V.opened([pin.dump("wrong.json", transactions=[_ends("straight", [1])])], pin.root, keys=HERE)
    with pytest.raises(KeyError):
        aims.aim(views, pin.candidate("straight"))


def test_two_defs_of_one_name_have_no_known_ends(pin: Pin) -> None:
    """The record names a def by its path and qualified name, so it is not said whose it is: neither's (R1821 1)."""
    views = V.opened([pin.dump()], pin.root, keys=HERE)
    first = views.flow.function_of(views.flow.statement_of(pin.runs["straight"].span))
    assert first is not None and [len(ends or ()) for ends in views.ends_of(first)] == [1, 0]
    (line,) = _lines("_commit()")
    undone = V.opened([pin.dump("undone.json", transactions=[{**_ends("straight", []), "rollbacks": [line]}])],
                      pin.root, keys=HERE)  # fmt: skip
    commits, rollbacks = undone.ends_of(first)
    assert commits == [] and [key.line for key in rollbacks] == [line]
    twice: Any = V.opened([pin.dump()], pin.root, keys=HERE)
    second = replace(first, ordinal=1)
    twice.flow = SimpleNamespace(index=SimpleNamespace(records=[*views.flow.index.records, second]))
    assert twice.ends_of(first) == (None, []) == twice.ends_of(second)
    assert twice.may_end_of(first) is None is twice.may_end_of(second)


def test_the_statements_that_may_end_a_transaction_below_them_are_known_or_not(pin: Pin) -> None:
    """3.15.135: [] says that no call may; None that it is not known which, and never that there is none."""
    line, *_ = _lines('"ran"')

    def got(*through: Any, **more: Any) -> Optional[list[int]]:
        record = {**_ends("straight", _lines("_commit()")), "through": list(through), **more}
        views = V.opened([pin.dump("through.json", transactions=[record])], pin.root, keys=HERE)
        def_ = views.flow.function_of(views.flow.statement_of(pin.runs["straight"].span))
        assert def_ is not None
        found = views.may_end_of(def_)
        return None if found is None else [key.line for key in found]

    end = {"line": line, "ends": [{"kind": "commit", "way": ["f:1"]}]}
    assert got() == [] == got(owner=OWNER + "silent")  # the record says so, or there is none for the def
    assert got(end, {**end, "ends": [{"kind": "rollback", "way": ["f:1"]}]}) == [line]
    assert got({**end, "leaves": True}) is None  # where a with is left: at no statement of its own
    assert got(through=None) is None is got(owner=OWNER + "silent", through=None)  # a build with no call read
    with pytest.raises(KeyError):
        got({**end, "line": 1})


def test_a_statement_in_no_def_has_no_aim(pin: Pin) -> None:
    views: Any = V.opened([pin.dump()], pin.root, keys=HERE)
    views.flow = SimpleNamespace(statement_of=lambda span: span, function_of=lambda statement: None)
    assert aims.aim(views, pin.candidate("straight")) == aims.NoAim(pin.runs["straight"], aims.NO_DEF)
