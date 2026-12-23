"""The calls that may end the transaction of the function making them (bamboo.codemap.panda.hiddenends; R1867)."""

from __future__ import annotations

import ast
import textwrap
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import rebound, view
from bamboo.codemap.core.bases import ClassBases
from bamboo.codemap.core.callsites import Builder, Closed, Outcome, Target
from bamboo.codemap.core.keys import DefKey, Module, Span, to_json
from bamboo.codemap.core.models import EndWay, ThroughEnd
from bamboo.codemap.panda import transactions
from bamboo.codemap.panda.closing import DATABASE
from bamboo.codemap.panda.hiddenends import HiddenEnds, texts_that_end
from bamboo.codemap.sql.text import REPEAT_CLOSE, REPEAT_OPEN
from tests.codemap_roots import FIXTURE, fixture_roots

_M = """\
from contextlib import contextmanager
from typing import Any


def memo(f: Any) -> Any:
    def helper(self: Any, *args: Any) -> Any:
        return f(self, *args)

    return helper


use_commit = bool(memo)


class Base:
    conn: Any
    cur: Any

    def _commit(self) -> bool:
        self.conn.commit()
        return True

    def _rollback(self) -> bool:
        self.conn.rollback()
        return True


class WrappedCursor:
    conn: Any
    cur: Any

    def __init__(self, conn: Any) -> None:
        self.conn = conn
        self.alt = None
        if conn:
            from psycopg2.extras import execute_batch
            self.alt = execute_batch

    def initialize(self) -> None:
        self.cur.execute("SET timezone=0")
        self.conn.commit()

    def execute(self, sql: str) -> None:
        self.cur.execute(sql)

    def executemany(self, sql: str) -> None:
        self.alt(self.cur, sql)

    def fetchall(self) -> Any:
        return self.cur.fetchall()

    def __iter__(self) -> Any:
        return iter(self.cur)

    def __next__(self) -> Any:
        self.conn.commit()
        return next(self.cur)


class Types(Base):
    def load(self, how: str = "spec", use_commit: bool = True) -> list[Any]:
        try:
            self.cur.execute("SELECT 1 FROM t")
            if use_commit:
                if not self._commit():  # commit
                    raise RuntimeError
            return []
        except Exception:
            if use_commit:
                self._rollback()
            return []

    @memo
    def kept(self) -> None:
        self.load()

    def of_job(self) -> str:
        self.load()  # by default
        return ""

    def hands_on(self, use_commit: bool = True) -> None:
        self.load("dict", use_commit)

    def closes(self) -> None:
        self._rollback()

    def first(self) -> None:
        self.second()
        self.load()

    def second(self) -> None:
        self.first()

    @staticmethod
    def closes_it(conn: Any, keep: bool = False) -> None:
        if not keep:
            conn.commit()

    def otherwise(self, use_commit: bool = True, busy: bool = False) -> None:
        if use_commit and busy:
            self.reads()
        else:
            self._commit()

    def named(self, commit: bool = use_commit) -> None:
        self.load(use_commit=commit)

    def hands_none(self, use_commit: bool = True) -> None:
        self.named()

    def rebinds(self, use_commit: bool = True) -> None:
        use_commit = bool(self.conn)
        self.load(use_commit=use_commit)

    def settles(self) -> None:
        self.undoes()
        self._commit()

    def rounds(self) -> None:
        self.hands_on()
        self.load()

    def undoes(self) -> bool:
        try:
            self.cur.execute("SELECT 1 FROM t")
            return True
        except Exception:
            self._rollback()  # undone
            return False

    def either(self) -> None:
        self.undoes()
        self.load()

    def twice(self, n: int) -> None:
        if n:
            self.twice(n - 1)
        else:
            self.of_job()

    def tested(self, use_commit: bool = True, busy: bool = False) -> None:
        if use_commit and busy:
            self._commit()

    def turned(self, keep: bool = False) -> None:
        if not keep:
            self._commit()

    @contextmanager
    def transaction(self) -> Any:
        self.conn.begin()
        yield self.cur
        self._commit()

    @contextmanager
    def fresh(self) -> Any:
        self.load()
        yield self.cur

    def each(self) -> Any:
        for one in self.cur.fetchall():
            yield one
            self._commit()

    def reads(self) -> None:
        self.cur.execute("SELECT 1 FROM t")

    def itself(self, name: str) -> "Types":
        return self

    def takes(self, cur: Any) -> None:
        cur.execute("SELECT 1 FROM t")

    def takes_other(self, given: Any) -> None:
        given.execute("SELECT 1 FROM t")


class Jobs(Base):
    unset: Any

    def closes(self) -> None:
        self._commit()

    def sets(self) -> None:
        self.unset = None

    def f(self, types: Types, other: "Outside", given: Any, use_commit: bool) -> None:
{body}


class Proxy(Types, Jobs):
    pass


def module_of(types: Any) -> Any:
    return types.itself("types")


def loads(types: Any) -> Any:
    types.load()


def odd(types: Any) -> Any:
    return types.nothing_of_the_kind()


def keeps(types: Any) -> Any:
    kept = types
    return kept


def uses(cursor: Any) -> None:
    cursor.execute("SELECT 1 FROM t")


class Plain:
    cur: Any

    def itself(self, name: str) -> Any:
        self.cur.close()
        return uses(self)


class Outside:
    conn: Any

    def ends(self) -> None:
        self.conn.commit()

    def load(self) -> None:
        self.conn.commit()


def free(types: Types) -> None:
    types.load()
"""
_HEAD = '    def f(self, types: Types, other: "Outside", given: Any, use_commit: bool) -> None:'


def _reader(root: Path, body: str, text: str = _M, head: str = _HEAD) -> tuple[HiddenEnds, DefKey, int]:
    """The reading over the module *text* with *body* in Jobs.f, that def, and the line the body begins after."""
    package = root / "pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    source = text.replace("{body}", textwrap.indent(textwrap.dedent(body), " " * 8).rstrip())
    (package / "m.py").write_text(source)
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": package}), {}))
    builder = Builder(calls, calls.index)
    sites = view.Sites(builder.build(), calls.index, unheld={})
    trees = list(calls.index.trees.items())
    stores = rebound.module_stores(trees, [m.path for m, _ in trees], [m for m, _ in trees])
    bases = ClassBases(calls.index, [], stores)
    module = next(one for one in calls.index.trees if one.path.endswith("m.py"))
    at = Span(module, 1, 0, 1, 1)
    texts = {replace(at, line=n, col=line.index("self"), end_line=n, end_col=len(line)): "TRUNCATE TABLE"
             for n, line in enumerate(source.splitlines(), 1) if "TRUNCATE" in line}  # fmt: skip
    reader = HiddenEnds(sites, lambda cls: [one for some in bases.below(cls) for one in some], texts)
    return reader, DefKey(module, "Jobs.f"), source.splitlines().index(head) + 1


def _reader_module() -> Module:
    return Module(FIXTURE, "pkg/m.py")


def _end(line: int, kind: str, way: tuple[str, ...], leaves: bool = False) -> ThroughEnd:
    """An end of one *kind*, or of "either" by the same way."""
    kinds: tuple[Literal["commit", "rollback"], ...] = ("commit", "rollback")
    return ThroughEnd(line=line, leaves=leaves,
                      ends=tuple(EndWay(kind=one, way=way) for one in kinds if kind in (one, "either")))  # fmt: skip


def _ends(root: Path, body: str, text: str = _M, head: str = _HEAD) -> list[ThroughEnd]:
    """Each end, its line counted from the body's first, its ways by the names alone."""
    reader, def_, first = _reader(root, body, text, head)
    return [ThroughEnd(line=one.line - first, leaves=one.leaves, ends=tuple(
        EndWay(kind=two.kind, way=tuple(step.split(":")[0] for step in two.way)) for two in one.ends))
        for one in reader.of(def_)]  # fmt: skip


@pytest.mark.parametrize(("body", "ends"), [
    # by a default, by what is handed, and on into the callee's own calls
    ("types.of_job()\n", ("either", ("of_job", "load"))), ("types.load()\n", ("either", ("load",))),
    ("types.load(use_commit=True)\n", ("either", ("load",))), ("types.load('spec', True)\n", ("either", ("load",))),
    ("types.load(use_commit=use_commit)\n", ("either", ("load",))), ("types.load(*given)\n", ("either", ("load",))),
    ("types.hands_on()\n", ("either", ("hands_on", "load"))),
    ("types.rebinds(False)\n", ("either", ("rebinds", "load"))),
    # made on the class, which hands the object first: nothing is told by the places
    ("Types.load(types, False)\n", ("either", ("load",))),
    # past a spread no place is told; a default is the def's own, not a name of the caller's
    ("types.tested(*given)\n", ("commit", ("tested",))), ("types.load(*given, False)\n", ("either", ("load",))),
    ("types.hands_none(False)\n", ("either", ("hands_none", "named", "load"))),
    ("types.otherwise(True, given)\n", ("commit", ("otherwise",))),
    # one of two methods of the name commits, the other rolls back
    ("given.closes()\n", ("either", ("closes",))), ("types.closes_it(self.conn)\n", ("commit", ("closes_it",))),
    # behind a wrapper
    ("types.kept()\n", ("either", ("kept", "load"))),
    ("types.twice(3)\n", ("either", ("twice", "twice", "of_job", "load"))),
    ("types.tested(busy=True)\n", ("commit", ("tested",))), ("types.turned()\n", ("commit", ("turned",))),
    # by a rollback alone
    ("types.undoes()\n", ("rollback", ("undoes",))),
    # a call the record leaves open, by its name
    ("given.of_job()\n", ("either", ("of_job", "load"))),
])  # fmt: skip
def test_a_call_that_may_end_the_transaction(
        tmp_path: Path, body: str, ends: tuple[str, tuple[str, ...]]) -> None:  # fmt: skip
    assert _ends(tmp_path, body) == [_end(1, *ends)]


def test_each_kind_is_told_by_its_own_way_and_the_calls_of_one_line_together(tmp_path: Path) -> None:
    """``setScoreSiteToEs`` comes to a commit, and to a rollback that tells nobody (R1901)."""
    assert _ends(tmp_path, "types.either()\ngiven.append((types.undoes(), types.turned()))\n") == [
        ThroughEnd(line=1, ends=(EndWay(kind="commit", way=("either", "load")),
                                 EndWay(kind="rollback", way=("either", "undoes")))),
        ThroughEnd(line=2, ends=(EndWay(kind="commit", way=("turned",)), EndWay(kind="rollback", way=("undoes",)))),
    ]  # fmt: skip
    # its own commit does not hide what a call of it may do; the shortest way of a kind
    assert _ends(tmp_path / "b", "types.settles()\ntypes.rounds()\n") == [
        ThroughEnd(line=1, ends=(EndWay(kind="commit", way=("settles",)),
                                 EndWay(kind="rollback", way=("settles", "undoes")))),
        _end(2, "either", ("rounds", "load"))]  # fmt: skip


@pytest.mark.parametrize(("body", "way"), [
    ("uses(self.cur)\n", ("handed to uses",)), ("keeps(self)\n", ("handed to keeps",)),
    ("print(self.conn)\n", ("handed to print",)), ("given.append((1, self.cur))\n", ("handed to append",)),
    ("held = self.cur\nuses(held)\n", ("handed to uses",)),
    ("a = self.conn\nb = a\nuses(cursor=b)\n", ("handed to uses",)),
    ("types.takes_other(self.cur)\n", ("handed to takes_other",)), ("odd(self)\n", ("handed to odd",)),
    # an attribute never given a function; the object itself, which is no cursor, to a driver's
    ("self.unset(self.cur)\n", ("handed to unset",)),
    ("from psycopg2.extras import execute_batch\nexecute_batch(self, [])\n", ("handed to execute_batch",)),
    # by a method's name on what may be another object; what is no object of the class; what a call gives back
    ("given.takes(self.cur)\n", ("handed to takes",)), ("module_of(self.cur)\n", ("handed to module_of",)),
    ("uses(module_of(self))\n", ("handed to uses",)),
    # a function that ends it by a method it calls
    ("loads(self)\n", ("loads", "load")),
])  # fmt: skip
def test_a_call_that_hands_the_object_to_what_is_not_read_may_end_the_transaction(
        tmp_path: Path, body: str, way: tuple[str, ...]) -> None:  # fmt: skip
    assert _ends(tmp_path, body) == [_end(body.count("\n"), "either", way)]


@pytest.mark.parametrize("body", [
    "module_of(self).reads()\n", "types.takes(self.cur)\n", "types.takes(cur=self.cur)\n",
    "uses(self.cur.fetchall())\n", "uses(self.name)\n", "uses(given[self.cur])\n",
    "uses(self.cur is given)\n", "Types.reads(self)\n",
])  # fmt: skip
def test_a_call_that_hands_the_object_to_what_is_read_ends_nothing(tmp_path: Path, body: str) -> None:
    assert _ends(tmp_path, body) == []


@pytest.mark.parametrize(("body", "way"), [
    # the files' wrapper of the cursor, a class of its own (R1881 1)
    ("self.cur.initialize()\n", ("initialize",)), ("cur = self.cur\ncur.initialize()\n", ("initialize",)),
    ("held = self.cur\nheld.initialize()\n", ("initialize",)),
    # the driver's own, by the DB-API and beside it
    ("self.conn.close()\n", ("self.conn.close, not read",)),
    ("self.cur.callproc('p')\n", ("self.cur.callproc, not read",)),
    ("self.cur.ends()\n", ("self.cur.ends, not read",)),  # Outside.ends is no wrapper's
    ("for row in self.cur:\n    pass\n", ("__next__",)), ("rows = [row for row in self.cur]\n", ("__next__",)),
    ("row = next(self.cur)\n", ("__next__",)),
    # a text of no listed kind (R1881 2)
    ("self.cur.execute('TRUNCATE TABLE t')\n", ("TRUNCATE TABLE",)),
])  # fmt: skip
def test_a_call_on_a_cursor_or_a_connection_may_end_the_transaction(tmp_path: Path, body: str,
                                                                    way: tuple[str, ...]) -> None:  # fmt: skip
    line = len([one for one in body.splitlines() if one != "    pass"])
    kind = "either" if way[0].endswith("not read") or "TRUNCATE" in way[0] else "commit"
    assert _ends(tmp_path, body) == [_end(line, kind, way)]


@pytest.mark.parametrize("body", [
    "self.conn.begin()\n", "self.cur.execute('SELECT 1 FROM t')\n", "self.cur.executemany('INSERT INTO t')\n",
    "rows = self.cur.fetchall()\n",
    "rows = iter(self.cur)\n", "with self.cur:\n    pass\n", "given.close()\n", "given.initialize()\n",
    "from psycopg2.extras import execute_batch\nexecute_batch(self.cur, 'INSERT INTO t', [])\n",
])  # fmt: skip
def test_a_use_of_a_cursor_or_a_connection_that_ends_nothing(tmp_path: Path, body: str) -> None:
    assert _ends(tmp_path, body) == []


def test_a_with_on_the_connection_ends_it_as_it_is_left(tmp_path: Path) -> None:
    """get_cloud_list's ``with self.conn:``."""
    assert _ends(tmp_path, "with self.conn:\n    self.cur.execute('SELECT 1 FROM t')\n") == [
        _end(1, "either", ("with self.conn",), True)]  # fmt: skip


@pytest.mark.parametrize("body", [
    "from other import execute_batch\nexecute_batch(self.cur, [])\n",
    "from psycopg2.extras import execute_batch\nexecute_batch = given\nexecute_batch(self.cur, [])\n",
    "from psycopg2.extras import execute_batch\nif given:\n    from other import execute_batch\n"
    "execute_batch(self.cur, [])\n",
])  # fmt: skip
def test_a_function_handed_a_cursor_is_a_driver_s_only_by_its_imports(tmp_path: Path, body: str) -> None:
    assert _ends(tmp_path, body) == [_end(body.count("\n"), "either", ("handed to execute_batch",))]


@pytest.mark.parametrize(("text", "said"), [
    ("TRUNCATE TABLE t", "TRUNCATE TABLE"), (" /* x */ create table t (a int)", "CREATE TABLE"),
    ("BEGIN p; END;", "BEGIN P;"), ("CALL p()", "CALL P()"), ("ALTER TABLE t ADD a int", "ALTER TABLE"),
    ("{} INTO t", "{} INTO"), ("", "a text with no word"),
    ("COMMIT", "COMMIT"), ("SET autocommit=1", "SET AUTOCOMMIT=1"), ("SET SESSION autocommit = 1", "SET SESSION"),
    ("SELECTED", "SELECTED"),
    *((text, "") for text in ("SELECT 1 FROM t", "/* DBProxy.f */ update t set a=1",
                              "WITH a AS (SELECT 1 FROM t) SELECT * FROM a",
                              "INSERT INTO t", "DELETE FROM t", "MERGE INTO t", "LOCK TABLE t IN EXCLUSIVE MODE",
                              "ALTER SESSION SET TIME_ZONE='UTC'", "SET TRANSACTION READ ONLY", "SET timezone=0",
                              "SET autocommit=0", "SET @@SESSION.TIME_ZONE = '+00:00'", "SELECT(1) FROM t",
                              f"{REPEAT_OPEN}SELECT a FROM t {REPEAT_CLOSE}", "(SELECT a FROM t) UNION SELECT 1")),
    (f"{REPEAT_OPEN}DROP TABLE t {REPEAT_CLOSE}", "DROP TABLE"),
])  # fmt: skip
def test_a_text_ends_the_transaction_unless_it_is_of_a_listed_kind(text: str, said: str) -> None:
    assert transactions.text_ends(text) == said


def test_a_run_of_stored_statements_may_run_the_one_that_ends_it() -> None:
    module = _reader_module()
    one, two, three = (Span(module, line, 0, line, 9) for line in (1, 2, 3))

    def statement(at: Span, text: str) -> dict[str, Any]:
        return {"key": {"site": {"span": to_json(at)}}, "text": text}

    runs: list[dict[str, Any]] = [{"site": {"span": to_json(two)}, "runs_deferred": ["job"]},
                                  {"site": {"span": to_json(three)}}]  # fmt: skip
    assert texts_that_end([statement(one, "SELECT 1 FROM t")], runs) == {}
    assert texts_that_end([statement(one, "TRUNCATE TABLE t")], runs) == {
        one: "TRUNCATE TABLE", two: "TRUNCATE TABLE, stored"}  # fmt: skip


def test_a_class_whose_object_ends_no_transaction_hands_none(tmp_path: Path) -> None:
    reader, def_, _first = _reader(tmp_path, "pass\n")
    assert reader.of(DefKey(def_.module, "Plain.itself")) == ()


def test_a_def_inside_and_a_lambda_end_it_where_the_function_names_them(tmp_path: Path) -> None:
    body = """\
def inner() -> None:
    types.load()

inner()
given.append(inner)
given.sort(key=lambda one: types.load())
given.sort(key=lambda one: inner())
"""
    assert _ends(tmp_path, body) == [_end(line, "either", way) for line, way in (
        (4, ("inner", "load")), (5, ("inner", "load")), (6, ("load",)), (7, ("inner", "load")))]  # fmt: skip


def test_a_method_that_calls_back_is_read_whole_whichever_is_asked_first(tmp_path: Path) -> None:
    assert _ends(tmp_path, "types.first()\ntypes.second()\n") == [
        _end(1, "either", ("first", "load")), _end(2, "either", ("second", "first", "load"))]  # fmt: skip


def test_a_call_closed_at_the_database_is_read_by_its_name(tmp_path: Path) -> None:
    reader, def_, first = _reader(tmp_path, "given.load()\n")
    call = next(one for one in ast.walk(reader._nodes[def_]) if isinstance(one, ast.Call))
    for name, found in (*((one, ["Types.load"]) for one in DATABASE), ("outside_calls_back_only_handed", [])):
        closed = SimpleNamespace(outcomes=(SimpleNamespace(open=None, targets=(), closed=SimpleNamespace(name=name)),))
        assert [one.qualname for one in reader._callees(def_, call, closed)] == found, name  # type: ignore[arg-type]


def test_a_with_on_what_is_not_read_may_end_it_at_both_places(tmp_path: Path) -> None:
    assert _ends(tmp_path, "with keeps(self) as held:\n    pass\n") == [
        _end(1, "either", ("handed to keeps",), leaves) for leaves in (False, True)]  # fmt: skip


@pytest.mark.parametrize("body", [
    "types.load(use_commit=False)\n", "types.load('spec', False)\n", "types.hands_on(False)\n",
    "types.hands_on(use_commit=False)\n", "types.tested(False)\n", "types.tested()\n", "types.turned(keep=True)\n",
    "types.reads()\n", "self.cur.execute('SELECT 1 FROM t')\n", "types.closes_it(self.conn, True)\n",
    # its own ends, which the record has; an object that is of no class together with this one
    "self._commit()\nself.conn.rollback()\n", "other.ends()\n", "other.load()\n",
])  # fmt: skip
def test_a_call_that_ends_no_transaction_of_the_caller(tmp_path: Path, body: str) -> None:
    assert _ends(tmp_path, body) == []


def test_a_context_manager_ends_it_where_the_with_is_left(tmp_path: Path) -> None:
    body = "with types.transaction() as cur:\n    cur.execute('SELECT 1 FROM t')\ngot = types.transaction()\n"
    # line 3 has no with: nothing says where it is left
    assert _ends(tmp_path, body) == [_end(1, "commit", ("transaction",), True),
                                     _end(3, "commit", ("transaction",), True)]  # fmt: skip


def test_a_context_manager_that_ends_it_before_its_yield_does_where_it_stands_too(tmp_path: Path) -> None:
    assert _ends(tmp_path, "with types.fresh():\n    pass\n") == [
        _end(1, "either", ("fresh", "load"), leaves) for leaves in (False, True)]  # fmt: skip


def test_a_generator_may_end_it_at_any_statement(tmp_path: Path) -> None:
    assert _ends(tmp_path, "for one in types.each():\n    self.cur.execute(one)\n") == [
        _end(1, "commit", ("each",), True)]  # fmt: skip


def test_a_method_read_as_a_value_and_an_end_in_a_lambda_do_where_they_stand(tmp_path: Path) -> None:
    body = "given.append(types.load)\n" + "".join(
        f"given.sort(key=lambda one: self.{end}())\n" for end in ("_commit", "_rollback"))  # fmt: skip
    assert _ends(tmp_path, body) == [_end(1, "either", ("load",)), _end(2, "commit", ("f",)),
                                     _end(3, "rollback", ("f",))]  # fmt: skip
    assert _ends(tmp_path / "b", "given.append(types.reads)\nself._commit()\n") == []


def test_a_def_of_no_class_has_none(tmp_path: Path) -> None:
    reader, def_, _first = _reader(tmp_path, "pass\n")
    assert reader.of(DefKey(def_.module, "free")) == ()


def test_the_line_is_the_statement_s_first_as_a_commit_s_is(tmp_path: Path) -> None:
    assert [one.line for one in _ends(tmp_path, "given = (\n    types.load(),\n)\n")] == [1]


def test_the_marks_and_the_calls_of_a_module(tmp_path: Path) -> None:
    body = "types.of_job()\ntypes.undoes()\nwith types.transaction():\n    pass\nwith types.fresh():\n    pass\n"
    reader, def_, first = _reader(tmp_path, body)
    node = reader._nodes[def_]
    reader.mark()
    marks = {call.lineno - first: getattr(call, transactions.MAY_COMMIT) for call in ast.walk(node)
             if isinstance(call, ast.Call) and hasattr(call, transactions.MAY_COMMIT)}  # fmt: skip
    assert marks == {1: True, 3: transactions.WHERE_LEFT, 5: transactions.WHERE_LEFT}  # not where it only rolls back
    both, commit, rollback = ["commit", "rollback"], ["commit"], ["rollback"]
    mine = [(call.lineno - first, [two.kind for two in one.ends])
            for call, one in reader.in_module(def_.module.path) if call.lineno > first]  # fmt: skip
    assert mine[:5] == [(1, both), (2, rollback), (3, commit), (5, both), (5, both)]
    assert reader.in_module("pkg/other.py") == []
    held = reader.through(node)
    assert [(one.line - first, [two.kind for two in one.ends], one.leaves) for one in held] == [
        (1, both, False), (2, rollback, False), (3, commit, True), (5, both, False), (5, both, True)]  # fmt: skip


_UNWRITTEN = """\
from typing import Any


class Base:
    conn: Any
    cur: Any

    def _commit(self) -> bool:
        self.conn.commit()
        return True


class WrappedCursor:
    conn: Any
    cur: Any
#wrapper


class Proxy(Base):
    count: int

    def ends(self) -> None:
        self._commit()

    def __enter__(self) -> "Proxy":
        self._commit()
        return self

    def __exit__(self, *how: Any) -> None:
        self.ends()

    @property
    def settled(self) -> bool:
        return self._commit()

    @property
    def quiet(self) -> bool:
        return True

    def plain(self) -> None:
        return None

    def __str__(self) -> str:
        return "a proxy"
#special


class Own:
    conn: Any

    def __enter__(self) -> "Own":
        self.conn.commit()
        return self

    def __exit__(self, *how: Any) -> None:
        self.conn.commit()

    def __mul__(self, other: Any) -> Any:
        self.conn.commit()

    def closes(self) -> None:
        self.conn.commit()
#other


class Quiet:
    def __del__(self) -> None:
        self.tells()

    def tells(self) -> None:
        print("gone")

    def __get__(self, obj: Any, cls: Any = None) -> Any:
        return obj.count


class Jobs(Proxy):
    def f(self, proxy: Proxy, own: Own, given: Any, use_commit: bool) -> None:
{body}
"""
_UNWRITTEN_HEAD = "    def f(self, proxy: Proxy, own: Own, given: Any, use_commit: bool) -> None:"


def _with(**what: str) -> str:
    """:data:`_UNWRITTEN` with a method more in Proxy (*special*), WrappedCursor (*wrapper*) or Own (*other*)."""
    text = _UNWRITTEN
    for where in ("special", "wrapper", "other"):
        text = text.replace(f"#{where}\n", "\n" + textwrap.indent(what.get(where, ""), "    ") + "\n")
    return text


@pytest.mark.parametrize(("body", "ends"), [
    ("if proxy.settled:\n    pass\n", [(1, "commit", ("settled",), False)]),
    ("with proxy:\n    x = 1\n", [(1, "commit", ("__enter__",), False), (1, "commit", ("__exit__", "ends"), True)]),
    # left open: any method of the name, on one object with this one
    ("with given:\n    x = 1\n", [(1, "commit", ("__enter__",), False), (1, "commit", ("__exit__", "ends"), True)]),
    # another object's own, a property that ends nothing, a method read and not run, and a test that shuts the way
    ("with own:\n    x = 1\n", []), ("x = proxy.quiet\n", []), ("x = proxy.plain\n", []), ("x = proxy.count\n", []),
    ("if not True:\n    x = proxy.settled\n", []),
    # a special method that ends nothing, and another object's own
    ("x = str(proxy.count) + f'{proxy.count}'\n", []), ("x = own * 2\n", []), ("x = 1 * 2\n", []),
])  # fmt: skip
def test_code_that_runs_with_no_call_written_may_end_the_transaction(tmp_path: Path, body: str, ends: list) -> None:
    """R2008: the open ``nEvents * nFilesToBeUsed`` below setCloudToTasks_JEDI was passed over without a word."""
    assert _ends(tmp_path, body, _with(), _UNWRITTEN_HEAD) == [_end(*one) for one in ends]


@pytest.mark.parametrize("special", [
    "def __mul__(self, other: Any) -> Any:", "def __eq__(self, other: object) -> bool:", "def __hash__(self) -> int:",
    "def __iter__(self) -> Any:", "def __next__(self) -> Any:", "def __getitem__(self, key: Any) -> Any:",
    "def __setitem__(self, key: Any, value: Any) -> None:", "def __delattr__(self, name: str) -> None:",
    "def __bool__(self) -> bool:", "def __repr__(self) -> str:", "def __neg__(self) -> Any:",
    "def __contains__(self, one: Any) -> bool:", "def __iadd__(self, other: Any) -> Any:",
])  # fmt: skip
def test_any_other_special_method_of_the_object_may_run_at_any_statement(tmp_path: Path, special: str) -> None:
    """R2022 B1: a subscript, a loop, a key, ``del x.a``: where Python runs them nothing in the source always says."""
    text = _with(special=f"{special}\n    self.ends()\n    return 1\n")
    for number, body in enumerate(("x = 1\ny = proxy[1]\n", "'doc'\nfor one in proxy:\n    pass\n",
                                   "with own:\n    x = given.a\n")):  # fmt: skip
        name = special.partition("def ")[2].partition("(")[0]
        line = 2 if number == 2 else 1  # not the line of a ``with``, where an end comes as it is left
        got = _ends(tmp_path / str(number), body, text, _UNWRITTEN_HEAD)
        assert got == [_end(line, "commit", (name, "ends"), True)]


def test_a_special_method_of_the_wrapper_may_run_at_any_statement(tmp_path: Path) -> None:
    text = _with(wrapper="def __getitem__(self, key: Any) -> Any:\n    self.conn.commit()\n")
    assert _ends(tmp_path / "1", "x = 1\n", text, _UNWRITTEN_HEAD) == [_end(1, "commit", ("__getitem__",), True)]
    loops = _with(wrapper="def __next__(self) -> Any:\n    self.conn.commit()\n")
    assert _ends(tmp_path / "2", "x = 1\n", loops, _UNWRITTEN_HEAD) == []


@pytest.mark.parametrize(("body", "ends"), [
    ("for one in self.cur:\n    pass\n", True), ("x = [one for one in self.cur]\n", True), ("a, b = self.cur\n", True),
    ("x = [*self.cur]\n", True), ("yield from self.cur\n", True), ("x = given in self.cur\n", True),
    ("x = 1 < 2 not in self.cur\n", True), ("[a, b] = x = self.cur\n", True),
    ("x = self.cur\n", False), ("x = self.cur in given\n", False), ("x = given == self.cur\n", False),
    ("a, b = given, self.cur\n", False), ("for one in given:\n    x = self.cur\n", False),
])  # fmt: skip
def test_a_run_over_a_cursor_ends_it_where_it_stands(tmp_path: Path, body: str, ends: bool) -> None:
    text = _with(wrapper="def __next__(self) -> Any:\n    self.conn.commit()\n")
    assert _ends(tmp_path, body, text, _UNWRITTEN_HEAD) == ([_end(1, "commit", ("__next__",))] if ends else [])


@pytest.mark.parametrize(("other", "ends"), [
    ("def __del__(self) -> None:\n    self.closes()\n", "Own.__del__"),
    ("def __del__(self) -> None:\n    self.conn.commit()\n", "Own.__del__"),
    ("def __set__(self, obj: Any, value: Any) -> None:\n    obj.ends()\n", "Own.__set__"),
    ("def __get__(self, obj: Any, cls: Any = None) -> Any:\n    return Own().closes()\n", "Own.__get__"),
    ("def __delete__(self, obj: Any) -> None:\n    given = obj\n    given()\n", "Own.__delete__"),
    ("def __del__(self) -> None:\n    self.again()\n\ndef again(self) -> None:\n    self.again()\n", ""),
    ("def __get__(self, obj: Any, cls: Any = None) -> Any:\n    return obj.plain()\n", ""),  # open: by its name
    ("def __del__(self) -> None:\n    self.conn.nothing()\n", ""), ("def __del__(self) -> None:\n    print(1)\n", ""),
    ("def __hash__(self) -> int:\n    return self.closes()\n", ""),  # its own object's
])  # fmt: skip
def test_a_finalizer_and_a_descriptor_of_any_class_may_end_it(tmp_path: Path, other: str, ends: str) -> None:
    """R2022 B2: a finalizer may run wherever a last name goes, and what it ends may be anyone's."""
    want = [_end(1, "either", (f"{ends}, at any time",), True)] if ends else []
    assert _ends(tmp_path, "x = 1\n", _with(other=other), _UNWRITTEN_HEAD) == want


def test_a_def_whose_object_holds_no_transaction_is_ended_by_none(tmp_path: Path) -> None:
    text = _with(other="def __del__(self) -> None:\n    self.conn.commit()\n")
    reader, def_, _first = _reader(tmp_path, "x = 1\n", text, _UNWRITTEN_HEAD)
    assert reader.of(replace(def_, qualname="Quiet.tells")) == ()
    assert reader.of(replace(def_, qualname="Proxy.plain")) != ()


def test_an_end_with_no_call_written_is_laid_into_the_parse(tmp_path: Path) -> None:
    from bamboo.codemap.panda import moves

    body = "self.cur.execute('DELETE FROM t')\nx = proxy.settled\nwith proxy:\n    x = 1\n"
    for number, (text, more) in enumerate((
            (_with(), 3), (_with(special="def __iter__(self) -> Any:\n    self.ends()\n"), 3 + 4))):  # fmt: skip
        reader, def_, _first = _reader(tmp_path / str(number), body, text, _UNWRITTEN_HEAD)
        tree = ast.parse((tmp_path / str(number) / "pkg" / "m.py").read_text())
        moves.pathcond.attach_parents(tree)
        through = [moves.Through((call.lineno, call.col_offset, call.end_lineno or 0, call.end_col_offset or 0),
                                 end.kind == "commit", one.leaves)
                   for call, one in reader.at(def_) for end in one.ends]  # fmt: skip
        assert len(through) == 3 + number
        before = ast.unparse(tree).count("_commit()")
        moves.lay_through(tree, through)
        assert ast.unparse(tree).count("_commit()") == before + more  # before every statement of the def


def test_a_site_open_beside_a_placed_method_runs_any_of_its_name(tmp_path: Path) -> None:
    reader, def_, _first = _reader(tmp_path, "if proxy.settled:\n    pass\n", _with(), _UNWRITTEN_HEAD)
    site = next(one for one in reader.sites.calls_from(def_) if one.site.kind == "getattr")
    quiet = next(one for one in reader._named["quiet"])
    placed = Outcome(targets=(Target(quiet),))
    assert reader._run_by(def_, replace(site, outcomes=(placed,))) == [quiet]
    for outcomes in ((placed, Outcome(open="receiver-undeclared")), ()):
        found = reader._run_by(def_, replace(site, outcomes=outcomes))
        assert [one.qualname for one in found] == ["Proxy.quiet"] * len(outcomes[:1]) + ["Proxy.settled"]


def test_a_finalizer_s_site_is_read_by_each_of_its_outcomes(tmp_path: Path) -> None:
    """What one outcome closes at the database, or leaves open with no name, is an end whatever another says."""
    text = _with(other="def __del__(self) -> None:\n    self.quiet()\n\ndef quiet(self) -> None:\n    print(1)\n")
    for number, (outcomes, callee, ends) in enumerate((
            ((), None, False), ((Outcome(closed=Closed("assumption", DATABASE[0], "x")),), None, True),
            ((Outcome(open="receiver-undeclared"),), None, True), (None, None, True),
            ((Outcome(open="receiver-undeclared"),), {"attr": "plain"}, False))):  # fmt: skip
        reader, _def, _first = _reader(tmp_path / str(number), "x = 1\n", text, _UNWRITTEN_HEAD)
        start = next(one for one in reader._named["__del__"] if one.qualname == "Own.__del__")
        site = next(one for one in reader.sites.calls_from(start) if one.site.kind == "call")
        given = replace(site, outcomes=() if outcomes is None else (*site.outcomes, *outcomes), callee=callee)
        held = {one: reader.sites.calls_from(one) for one in reader._functions}
        reader.sites = cast(Any, SimpleNamespace(calls_from={**held, start: [given]}.get))
        assert reader._comes_to_an_end(start) is ends
