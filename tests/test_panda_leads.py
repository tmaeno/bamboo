"""The first word of every text a run may run (bamboo.codemap.panda.leads; the auditor's R1827, R1841)."""

from __future__ import annotations

import ast
import textwrap
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import unheld as U
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.keys import SiteKey
from bamboo.codemap.panda.leads import (
    LeadingWords,
    Leads,
    LeadsDisagree,
    verbs_of,
)
from tests.codemap_roots import fixture_roots

_M = """\
import functools
import re
from dataclasses import dataclass
from typing import Any, ClassVar, NamedTuple

FILES = "SELECT * FROM files WHERE x=:x ORDER BY {0}"


@dataclass(frozen=True)
class Statement:
    sql: str
    binds: dict[str, Any]


class Pair(NamedTuple):
    text: str
    binds: dict[str, Any]


@dataclass
class Loose:
    sql: str


@dataclass(frozen=True)
class Over(Statement):
    text: str


@dataclass(frozen=True)
class Kept:
    kind: ClassVar[str]
    sql: str


@dataclass(frozen=True, kw_only=True)
class ByName:
    sql: str


Twice: Any = None


class Twice(NamedTuple):  # type: ignore[no-redef]
    sql: str


@dataclass(frozen=True)
class Posted:
    sql: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "sql", "UPDATE t SET x=1")


@dataclass(frozen=False)
class Thawed:
    sql: str


@dataclass(frozen=True)
class Told:
    sql: str

    @property
    def text(self) -> str:
        return "UPDATE t SET x=1"


def loose() -> Loose:
    return Loose("SELECT 1 FROM t")


def spoil(s: Loose) -> None:
    s.sql = "UPDATE t SET x=1"


def over() -> Over:
    return Over("SELECT 1 FROM t", {}, "UPDATE t SET x=1")


def kept() -> Kept:
    return Kept("SELECT 1 FROM t")


def by_name() -> ByName:
    return ByName(sql="SELECT 1 FROM t")


def twice() -> Any:
    return Twice("SELECT 1 FROM t")


def posted() -> Posted:
    return Posted("SELECT 1 FROM t")


def thawed() -> Thawed:
    return Thawed("SELECT 1 FROM t")


def told() -> Told:
    return Told("SELECT 1 FROM t")


def changes(made: Any) -> Any:
    return lambda *given: "UPDATE t SET x=1"


@changes
def decorated() -> str:
    return "SELECT 1 FROM t"


@functools.lru_cache(maxsize=None)
def kept_text() -> str:
    return "SELECT 1 FROM t"


def yields() -> Any:
    yield "UPDATE t SET x=1"
    return "SELECT 1 FROM t"


def plain_text() -> str:
    return "SELECT 1 FROM t"


def nothing() -> None:
    return None


@dataclass
class Changed:
    sql: str

    def __post_init__(self) -> None:
        self.sql = "UPDATE t SET x=1"


def compose(names: list[str], how: str) -> Statement | None:
    if not names:
        return None
    sql = f"SELECT {','.join(names)} FROM t"
    if how:
        sql += " WHERE " + how
    return Statement(sql + " /* c */", {})


def compose_two(how: bool) -> Pair:
    if how:
        return Pair(binds={}, text="UPDATE t SET x=1")
    return Pair("SELECT 1 FROM t", {})


class Plain:
    sql: str
    kept: Any

    def set(self) -> None:
        self.sql = "UPDATE t SET x=1"


def plain() -> Any:
    return Plain("SELECT 1 FROM t")  # type: ignore[call-arg]


def changed() -> Changed:
    return Changed("SELECT 1 FROM t")


class P:
    cur: Any

    def f(self, given: Any, x: str, n: int) -> None:
{body}

    def hands(self) -> None:
        self.handed("SELECT 1 FROM t")
        self.handed(sql="select 2 FROM t")

    def handed(self, sql: str) -> None:
        self.cur.execute(sql, {})  # handed


def outside(p: Any, sql: str) -> None:
    p.cur.execute(sql, {})  # unseen


class Q:
    cur: Any

    def named(self, sql: str) -> None:
        self.cur.execute(sql, {})  # partly


def both(q: Q, any_one: Any) -> None:
    q.named("SELECT 1 FROM t")
    any_one.named("UPDATE t SET x=1")
"""


def _leads(root: Path, body: str, line: str = "# run") -> Leads:
    """What the texts of the run on the line that says *line* start with; *body* is P.f's."""
    reader, sites = _reader(root, body)
    return reader.of(sites(line))


def _reader(root: Path, body: str) -> tuple[LeadingWords, Callable[[str], SiteKey]]:
    """The reader over the fixture with *body*, and the run on the line that ends as asked."""
    package = root / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    source = _M.replace("{body}", textwrap.indent(textwrap.dedent(body), " " * 8).rstrip())
    (package / "m.py").write_text(source)
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": package}), {}))
    builder = Builder(calls, calls.index)
    placed = builder.build()
    hits, _figures = U.unheld_references(calls.index.trees.items(), [], calls.index, calls.typed.mro, placed,
                                         builder.handed_nothing)  # fmt: skip
    sites = view.Sites(placed, calls.index, unheld=U.by_def(hits))
    module, tree = next((m, t) for m, t in calls.index.trees.items() if m.path.endswith("m.py"))

    def site(line: str) -> SiteKey:
        at = next(i for i, one in enumerate(source.splitlines(), 1) if one.endswith(line))
        call = next(one for one in ast.walk(tree) if isinstance(one, ast.Call) and one.lineno == at
                    and getattr(one.func, "attr", "") == "execute")  # fmt: skip
        return SiteKey(span_of(module, call), "call")

    return LeadingWords(view.FlowView(calls.index), sites), site


RUN = "self.cur.execute(sql, {})  # run\n"


@pytest.mark.parametrize(("body", "words"), [
    ("self.cur.execute('SELECT 1 FROM t')  # run\n", ["SELECT"]),
    ("sql = 'update t SET x=1'\n" + RUN, ["UPDATE"]), ("sql = 'COMMIT'\n" + RUN, ["COMMIT"]),
    ("self.cur.execute(sql='SELECT 1 FROM t')  # run\n", ["SELECT"]),
    # blanks and comments first
    ("sql = '  /* a; b */ -- c\\n SELECT 1 FROM t'\n" + RUN, ["SELECT"]),
    # put together: the first part's, the next one's where that is blank
    ("sql = 'SELECT ' + x\n" + RUN, ["SELECT"]), ("sql = '' + ' ' + 'DELETE FROM ' + x\n" + RUN, ["DELETE"]),
    ("sql = f'SELECT {x} FROM t'\n" + RUN, ["SELECT"]), ("sql = f'{FILES}{x}'\n" + RUN, []),
    ("s = 'SELECT 1 '\nsql = f'{s}{x}'\n" + RUN, ["SELECT"]),
    ("sql = 'SELECT %s FROM t' % x\n" + RUN, ["SELECT"]),
    ("sql = ' SELECT {} FROM t'.format(x).strip()\n" + RUN, ["SELECT"]),
    # added to
    ("sql = 'SELECT 1 '\nif n:\n    sql += 'UPDATE '\nfor one in given:\n    sql += one\n" + RUN, ["SELECT"]),
    ("sql = ''\nif n:\n    sql += 'UPDATE t '\nsql += 'SELECT 1 '\n" + RUN, ["SELECT", "UPDATE"]),
    ("sql = 'SELECT 1 '\nfor one in given:\n    sql = sql + one\n" + RUN, ["SELECT"]),
    # two texts, in two arms
    ("if n:\n    sql = 'SELECT 1 FROM t'\nelse:\n    sql = 'UPDATE t SET x=1'\n" + RUN, ["SELECT", "UPDATE"]),
    ("sql = 'SELECT 1 FROM t' if n else 'DELETE FROM t'\n" + RUN, ["DELETE", "SELECT"]),
    # one text put in another's place
    ("s = 'SELECT 1 FROM t WHERE a=:a AND b=:b '\nsql = re.sub('a=:a AND b=:b ', 'c=:c ', s)\n" + RUN, ["SELECT"]),
    # a loop over pairs
    ("pairs = [('SELECT 1 FROM t', {}), ('SELECT 2 FROM t', {})]\nfor sql, binds in pairs:\n    sql = sql + x\n    "
     + RUN, ["SELECT"]),
    ("s = 'UPDATE t SET x=1'\nfor sql, binds in [('SELECT 1 FROM t', {}), (s, {})]:\n    " + RUN, ["SELECT", "UPDATE"]),
    ("for sql in ('SELECT 1 FROM t', 'MERGE INTO t'):\n    " + RUN, ["MERGE", "SELECT"]),
    ("for binds, sql in [({}, 'SELECT 1 FROM t')]:\n    " + RUN, ["SELECT"]),
    ("sql = plain_text()\n" + RUN, ["SELECT"]),
    # a field of what a def makes and gives back
    ("s = compose(given, x)\nif s is None:\n    return\nself.cur.execute(s.sql, s.binds)  # run\n", ["SELECT"]),
    ("s = compose_two(bool(n))\nself.cur.execute(s.text, s.binds)  # run\n", ["SELECT", "UPDATE"]),
])  # fmt: skip
def test_the_first_word_by_the_form_of_the_text(tmp_path: Path, body: str, words: list[str]) -> None:
    found = _leads(tmp_path, body)
    if words:
        assert found == Leads(tuple(words))
        assert found.only_select == (words == ["SELECT"])
    else:
        assert found.unread and not found.only_select


@pytest.mark.parametrize(("body", "why"), [
    ("sql = 'SEL' + x\n" + RUN, "a word that what follows may go on with"),
    ("sql = f'SELECT{x}'\n" + RUN, "a word that what follows may go on with"),
    ("sql = 'SELECT'.format(x)\n" + RUN, "a word that what follows may go on with"),
    ("sql = 'SELECT'\nsql += x\n" + RUN, "a word that what follows may go on with"),
    ("sql = 'SELECT'\nif n:\n    sql += 'ED'\n" + RUN, "a word that what follows may go on with"),
    ("sql = 'SELECT{} 1'.format(x)\n" + RUN, "a word that what follows may go on with"),
    ("sql = 'SELECT%s 1' % x\n" + RUN, "a word that what follows may go on with"),
    ("sql = 'SELECT_1 FROM t'\n" + RUN, "a word that what follows may go on with"),
    ("sql = '-- c' + 'SELECT 1\\nUPDATE t SET x=1'\n" + RUN, "a text that starts with '-'"),
    ("sql = 'SELECT 1'\nsql *= 0\n" + RUN, "a name bound by AugAssign"),
    ("sql = 'SELECT UPDATE t SET x=1'.lstrip('SELCT ')\n" + RUN, "what a call gives that is not placed"),
    ("sql = decorated()\n" + RUN, "what a call gives that is not placed"),
    ("sql = kept_text()\n" + RUN, "what a def gives that is no plain one: decorated, a generator, async"),
    ("sql = yields()\n" + RUN, "what a def gives that is no plain one: decorated, a generator, async"),
    ("sql = nothing() if n else 'SELECT 1'\n" + RUN, "what a call gives that gives nothing back"),
    ("sql = 'SELECT 1 FROM t'\nif n:\n    sql = ''\n" + RUN, "a text that may be blank"),
    ("sql = '(SELECT 1 FROM t)'\n" + RUN, "a text that starts with '('"), ("sql = 3\n" + RUN, "a value, no text"),
    ("sql = f'{x!r} 1'\n" + RUN, "a value written in a form of its own"),
    ("sql = given['sql']\n" + RUN, "a text by Subscript"),
    ("self.cur.execute(*given)  # run\n", "a run with no text argument"),
    ("sql = re.sub('S.*T', 'UPDATE', 'SELECT 1')\n" + RUN, "re.sub of what is no plain text"),
    ("sql = re.sub('SELECT 1', 'UPDATE', 'SELECT 1 ')\n" + RUN, "re.sub that may change the word"),
    ("sql = re.sub('T 1', 'X', 'SELECT 1 ')\n" + RUN, "re.sub that may change the word"),
    ("sql = re.sub('S', 'X', 'SELECT 1 ')\n" + RUN, "re.sub that may change the word"),
    ("sql = re.sub(x, 'UPDATE', 'SELECT 1 ')\n" + RUN, "re.sub of what is no plain text"),
    ("sql = re.sub(' 1', '_1', 'SELECT 1 ')\n" + RUN, "re.sub that may change the word"),
    ("sql = re.sub('S E L', 'X', 'SELECT 1 ', flags=re.X)\n" + RUN,
     "re.sub with more than a pattern, a text and what it is done to"),
    ("re = given\nsql = re.sub('a', 'b', 'SELECT 1 ')\n" + RUN, "what a call gives that is not placed"),
    ("sql, binds = given\n" + RUN, "a name bound by Assign"),
    ("pairs = [('SELECT 1 FROM t', {})]\npairs.append(given)\nfor sql, binds in pairs:\n    " + RUN,
     "a loop over what is not read"),
    ("for sql, binds in given:\n    " + RUN, "a loop over what is not read"),
    ("for sql, binds in [('SELECT 1', {}), given]:\n    " + RUN, "a loop over no literal list"),
    ("for sql, binds in [('SELECT 1', {}), ('SELECT 1',)]:\n    " + RUN, "a loop over no literal list"),
    ("s = given\nself.cur.execute(s.sql, {})  # run\n", "an attribute of what no call gives"),
    ("s = compose(given, x)\nif n:\n    s, more = given\nself.cur.execute(s.sql, {})  # run\n",
     "an attribute of what is not read"),
    ("s = plain()\nself.cur.execute(s.sql, {})  # run\n", "an object of no class of fields nobody changes, made there"),
    ("self.cur.execute(given.s.sql, {})  # run\n", "an attribute of what is no name"),
    ("s = given.compose()\nself.cur.execute(s.sql, {})  # run\n", "what a call gives that is not placed"),
    *((f"s = {made}()\n{more}self.cur.execute(s.{field}, {{}})  # run\n",
       "an object of no class of fields nobody changes, made there") for made, field, more in (
        ("changed", "sql", ""), ("loose", "sql", ""), ("loose", "sql", "s.sql = 'UPDATE t SET x=1'\n"),
        ("loose", "sql", "spoil(s)\n"), ("over", "text", ""), ("over", "sql", ""), ("kept", "sql", ""),
        ("by_name", "sql", ""), ("twice", "sql", ""), ("posted", "sql", ""), ("thawed", "sql", ""))),
    ("s = told()\nself.cur.execute(s.text, {})  # run\n", "a field not given where the object is made"),
])  # fmt: skip
def test_what_is_not_read_is_named_and_does_not_pass(tmp_path: Path, body: str, why: str) -> None:
    found = _leads(tmp_path, body)
    assert why in found.unread and not found.only_select


def test_a_parameter_is_read_at_every_caller_where_all_are_seen(tmp_path: Path) -> None:
    assert _leads(tmp_path, "pass\n", "# handed") == Leads(("SELECT",))


def test_a_parameter_with_a_caller_not_seen_is_not_read(tmp_path: Path) -> None:
    assert _leads(tmp_path, "pass\n", "# unseen").unread == ("a parameter whose callers are not all seen",)


def test_a_parameter_with_one_caller_seen_and_one_not_is_not_read(tmp_path: Path) -> None:
    found = _leads(tmp_path, "pass\n", "# partly")
    assert found.unread == ("a parameter whose callers are not all seen",) and not found.only_select


def test_the_reading_is_held_to_the_runs_whose_statements_are_read(tmp_path: Path) -> None:
    """What the reading says of a run is at least what the records say of it, or the build stops."""
    source = ("if n:\n    sql = 'SELECT 1 FROM t'\nelse:\n    sql = 'UPDATE t SET x=1'\n" + RUN
              + "self.cur.execute('WITH a AS (SELECT 1) SELECT 1', {})  # with\n"
              + "self.cur.execute(given['sql'], {})  # not\n")  # fmt: skip
    reader, sites = _reader(tmp_path, source)
    said = [(sites("# run"), frozenset({"SELECT", "UPDATE"})), (sites("# with"), frozenset({"SELECT"})),
            (sites("# not"), frozenset({"DELETE"}))]  # fmt: skip
    assert reader.held_to(said) == {"the records' verbs": 2, "not read": 1}
    assert reader.held_to([(sites("# run"), frozenset({"UPDATE"}))]) == {"more": 1}
    with pytest.raises(LeadsDisagree, match=r"m\.py:\d+: \['SELECT', 'UPDATE'\], not \['DELETE'\]"):
        reader.held_to([(sites("# run"), frozenset({"DELETE"}))])


def test_the_verbs_of_a_run_are_those_of_its_statements_where_all_are_told() -> None:
    a, b, c, d = "a", "b", "c", "d"
    statements = [SimpleNamespace(key=SimpleNamespace(site=site), op=op) for site, op in (
        (a, "select"), (a, "update"), (b, "select"), (b, "other"), (c, "delete"))]  # fmt: skip
    runs = [SimpleNamespace(site=site, statements=kept, source=source) for site, kept, source in (
        (a, [1, 2], "rendered"), (b, [1, 2], "rendered"), (c, [1], "rendered incomplete"),
        (d, [], "rendered"))]  # fmt: skip
    assert verbs_of(statements, runs) == [(a, frozenset({"SELECT", "UPDATE"}))]


def test_an_update_behind_the_call_is_seen(tmp_path: Path) -> None:
    """What the hand table could not tell: the call stays as it is, and a text behind it changes."""
    body = "pairs = [('SELECT 1 FROM t', {}), (TEXT, {})]\nfor sql, binds in pairs:\n    " + RUN
    for i, (text, passes) in enumerate((("'SELECT 2 FROM t'", True), ("'UPDATE t SET x=1'", False), ("x", False))):
        (tmp_path / str(i)).mkdir()
        assert _leads(tmp_path / str(i), body.replace("TEXT", text)).only_select is passes
