"""A def that adds to the statement it is handed (handedruns.AddsMore, runnerargs.lay): its callers' statements are read as
going on with what is not known, and a build stops where a statement may begin at such a part (sql.holes.begins_at)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from bamboo.codemap.core import astwalk
from bamboo.codemap.core.evaluator.renderings import SET_BOUND
from bamboo.codemap.panda import sql
from bamboo.codemap.panda.handedruns import AddsMore
from bamboo.codemap.panda.movers import FILLED_STAYS
from bamboo.codemap.panda.runnerargs import ADDED, UnreadRunnerCalls, lay
from bamboo.codemap.panda.sqlqueue import UnreadRunRefused
from bamboo.codemap.sql.statement import statement_from_json
from bamboo.codemap.sql.view import whole_where
from tests.test_panda_lastpart import TEXT, _build, _source, _statements, _through
from tests.test_panda_tagvalues import _reader

#: What a def may do to go on with the statement it is handed: the run, what stands before it.
ADDING = {
    "in the call": ('sql + " AND a=1"', ""),
    "before a comment": ('sql + " AND a=1" + " /* a */"', ""),
    "behind a comment": ('"/* a */ " + sql + " AND a=1"', ""),
    "another part it is handed": ("sql + x", ""),
    "for update": ('sql + " FOR UPDATE NOWAIT"', ""),
    "to its own name": ("sql", '        sql += " AND a=1"\n'),
    "on one way": ("sql", '        if held:\n            sql = sql + " AND a=1"\n'),
    "on one way of the call": ('sql if held else sql + " AND a=1"', ""),
    "on the first way of the call": ('sql + " AND a=1" if held else sql', ""),
    "by another name": ("given", '        given = sql + " AND a=1"\n'),
    "to another name": ("given", '        given = sql\n        given += " AND a=1"\n'),
    "to another name, given again": ("given", '        given = sql\n        given = given + " AND a=1"\n'),
    "in a loop": ("given", '        given = sql\n        for k in held:\n            given += " AND a=1"\n'),
    "by an f-string": ('f"{sql} AND a=1"', ""),
    "stripped": ('sql.strip() + " AND a=1"', ""),
}


@pytest.mark.parametrize("name", ADDING)
def test_what_a_def_adds_is_a_hole_behind_each_statement_handed_to_it(tmp_path: Path, name: str) -> None:
    run, before = ADDING[name]
    fragment, _times = _build(tmp_path, _through(run, before, handed='" AND b=1"'))
    assert _statements(fragment) == [(TEXT + "{}", ())]
    (one,) = fragment.statements
    assert not whole_where(fragment, statement_from_json(one))


#: What leaves the statement as it is: blanks and comments, wherever they stand.
SAME = {
    "a comment before it": ('"/* a */ " + sql', "", '""'),
    "a comment before it, by an f-string": ('f"/* a */ {sql}"', "", '""'),
    "by another name": ("given", '        given = sql + " /* a */"\n', '""'),
    "on one way": ("sql", '        if held:\n            sql = sql + " /* a */"\n', '""'),
    "to its own name": ("sql", '        sql += " /* a */"\n', '""'),
    "stripped in the call": ("sql.strip()", "", '""'),
}


@pytest.mark.parametrize("name", SAME)
def test_a_comment_added_in_any_way_leaves_the_statement_as_it_is(tmp_path: Path, name: str) -> None:
    run, before, handed = SAME[name]
    fragment, _times = _build(tmp_path, _through(run, before, handed=handed))
    assert _statements(fragment) == [(TEXT.strip(), ())]


@pytest.mark.parametrize("run", ('f"{sql!r}"', 'f"{sql!s}"', 'f"{sql:>9}"', 'f" {sql!r}"'))
def test_a_statement_written_in_a_form_of_its_own_stops_the_build(tmp_path: Path, run: str) -> None:
    """It ran, and was read nowhere: the def was no runner and its run was said to be handed in."""
    with pytest.raises(UnreadRunnerCalls, match="go changes the statement"):
        _build(tmp_path, _through(run))


@pytest.mark.parametrize("run", ('" ".join([sql, x])', "(sql, x)[0]", "sql[:9]", "sql if held else x", "self.pre + sql"))
def test_a_run_that_only_may_be_what_is_handed_stops_the_build(tmp_path: Path, run: str) -> None:
    with pytest.raises((UnreadRunnerCalls, UnreadRunRefused)):
        _build(tmp_path, _through(run))


@pytest.mark.parametrize("text, said", [
    ("sql", ((), False)), ('"/* a */ " + sql + " /* b */"', ((), False)), ('"/* %s */ " % held + sql', None), ('sql + " /* %s */" % held', ((FILLED_STAYS,), False)),
    ("sql + x", ((), True)), ('" a " + sql', None), ('" a "', None),
], ids=str)  # fmt: skip
def test_what_stands_before_and_behind_the_statement_handed_in(tmp_path: Path, text: str, said: tuple | None) -> None:
    source = f"class D:\n    def go(self, sql, held, x):\n        self.cur.execute({text}, held)\n"
    reader, trees = _reader(tmp_path, {"m": source})
    module = next(one for one in trees if one.path == "pkg/m.py")
    func = next(one for one in ast.walk(trees[module]) if isinstance(one, ast.FunctionDef))
    (call,) = (one for one in ast.walk(func) if isinstance(one, ast.Call))
    assert reader.added(func, call.args[0], module) == said


def test_a_statement_that_may_begin_in_a_covering_text_is_told_too(tmp_path: Path, monkeypatch) -> None:
    source = _source("sql", "        sql = ' AND a=1 ' + held['w']\n")
    reader, trees = _reader(tmp_path, {"m": source})
    module = next(one for one in trees if one.path == "pkg/m.py")
    func = next(one for one in ast.walk(trees[module]) if isinstance(one, ast.FunctionDef))
    call = next(one for one in ast.walk(func) if isinstance(one, ast.Call))
    built, _complete, _why = reader.texts_at(func, call, module)
    monkeypatch.setattr(reader, "texts_at", lambda *_at: ([], False, (SET_BOUND,)))
    monkeypatch.setattr(reader, "cover_at", lambda *_at: (built, False, ()))
    reader.records_texts(func, call, module)
    assert list(reader.beginning) == ["pkg/m.py:5"]


@pytest.mark.parametrize("first", (False, True))
def test_a_def_that_hands_on_to_one_that_adds_adds_too(tmp_path: Path, first: bool) -> None:
    source = _through('sql + " AND a=1"', handed="1", rest=(
        "    def on(self, sql, held):\n        self.go(sql, held, 1)\n    def further(self, sql, held):\n        self.on(sql, held)\n"
        f'    def g(self, held):\n        self.further("{TEXT}", held)\n    def h(self, held):\n        self.cur.execute("{TEXT}", held)\n'
    ))  # fmt: skip
    if first:  # read before the def it hands on to, as a def of an earlier module is
        chain = "    def further(self, sql, held):\n        self.on(sql, held)\n"
        source = source.replace(chain, "").replace("class D:\n", f"class D:\n{chain}")
    fragment, times = _build(tmp_path, source)
    assert _statements(fragment) == [(TEXT.strip(), ()), *[(TEXT + "{}", ())] * 2] and len(times) == 3


def test_only_a_statement_handed_to_a_def_that_adds_goes_on(tmp_path: Path) -> None:
    source = _through('sql + " AND a=1"', handed="1", rest=(
        f'    def plain(self, sql, held):\n        self.cur.execute(sql, held)\n    def g(self, held):\n        self.plain("{TEXT}", held)\n'
    ))  # fmt: skip
    fragment, _times = _build(tmp_path, source)
    assert _statements(fragment) == [(TEXT.strip(), ()), (TEXT + "{}", ())]


def test_reading_told_of_the_defs_from_the_start_is_the_same(tmp_path: Path, monkeypatch) -> None:
    from bamboo.codemap.panda import plugin

    source, dumped = _through('sql + " AND a=1"', handed="1"), []
    for name in ("found", "told"):
        fragment, times = _build(tmp_path / name, source)
        dumped.append(fragment.model_dump_json().replace(str(tmp_path / name), ""))
        whole = plugin.PandaCodeMapPlugin._parse
        monkeypatch.setattr(plugin.PandaCodeMapPlugin, "_parse", lambda self, adding=frozenset({"go"}), whole=whole: whole(self, adding))
    assert dumped[0] == dumped[1]


def test_a_def_found_to_add_though_the_trees_were_told_stops_the_build(monkeypatch) -> None:
    from bamboo.codemap.panda.plugin import PandaCodeMapPlugin

    plugin, told = PandaCodeMapPlugin(), []
    plugin._modules = [object()]  # type: ignore[list-item]

    def parse(adding: frozenset[str]) -> None:
        told.append(adding)
        plugin._adding = adding

    def read() -> None:
        raise AddsMore(frozenset({("go", "on", "go")[len(told)]}))

    monkeypatch.setattr(plugin, "_parse", parse)
    monkeypatch.setattr(plugin, "_read", read)
    with pytest.raises(RuntimeError, match="adding nothing all the same"):
        plugin.run()
    assert told == [{"go"}, {"go", "on"}]


# --- the open end itself ------------------------------------------------------------------------------------------------


def _laid(source: str, adding: tuple[str, ...] = ("go",)) -> ast.Module:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            child.parent = node  # type: ignore[attr-defined]
    lay({"m.py": tree}, adding)
    return tree


def test_an_open_end_stands_once_behind_a_statement_and_nowhere_else() -> None:
    source = _through('sql + " AND a=1"', handed="1")
    tree = _laid(source)
    once = ast.dump(tree, include_attributes=True)
    lay({"m.py": tree}, ("go",))
    assert ast.dump(tree, include_attributes=True) == once
    ends = [one for one in ast.walk(tree) if isinstance(one, ast.Name) and one.id == ADDED]
    assert len(ends) == 1
    calls = {one.func.attr: one for one in ast.walk(tree) if isinstance(one, ast.Call) and isinstance(one.func, ast.Attribute)}
    assert ADDED not in ast.unparse(calls["execute"]) and ast.unparse(calls["go"].args[0]) == f"sql + ' ' + {ADDED}"
    assert ast.dump(_laid(source, ())) == ast.dump(ast.parse(source))


def test_the_nodes_of_an_open_end_are_reached_and_stand_at_places_of_their_own() -> None:
    tree = _laid(_through('sql + " AND a=1"', handed="1"))
    (call,) = (one for one in ast.walk(tree) if isinstance(one, ast.Call) and ast.unparse(one.func) == "self.go")
    added = [one for one in ast.walk(call.args[0]) if isinstance(one, ast.expr)]
    assert len({(one.lineno, one.col_offset, one.end_lineno, one.end_col_offset) for one in added}) == len(added) == 5
    (blank,), (more,) = ([one for one in added if isinstance(one, kind) and ast.unparse(one) != "sql"] for kind in (ast.Constant, ast.Name))
    assert blank.end_col_offset == more.col_offset
    assert set(map(id, added)) <= set(map(id, astwalk.walk(tree)))
    for one in added:
        assert any(child is one for child in ast.iter_child_nodes(one.parent))  # type: ignore[attr-defined]


def test_a_call_that_hands_no_statement_gets_no_open_end() -> None:
    tree = _laid(_through('sql + " AND a=1"', handed="1", rest="    def g(self):\n        self.go()\n"))
    assert ast.unparse(tree).count(ADDED) == 1 and "self.go()" in ast.unparse(tree)


@pytest.mark.parametrize("run, before, said", [
    ("sql", "", "sql"), ("", "", None), ("other(sql)", "", None), ('" /* a */ " + sql', "", "sql"), ('" AND " + sql', "", None),
    ('f"{sql!r}"', "", "sql"), ("sql % held", "", "sql"), ("sql.format(held)", "", "sql"), ("sql.strip()", "", "sql"),
    ("sql.strip(x)", "", None), ("sql if held else x", "", None), ("sql if held else self.y", "", None), ("(given := sql)", "", "sql"),
    ("given", "given = sql", "sql"), ("given", "given = last = sql", "sql"), ("given", "last = sql\nother = last\ngiven = other", "sql"),
    ("given", "given = sql\ngiven += x", "sql"), ("given", "given = sql\ngiven = given + x", "sql"), ("given", "given = sql\ngiven = x", None),
    ("given", "given = sql\ngiven *= 2", None), ("given", "given = given", None), ("given", "given, y = sql", None), ("self.sql", "", None),
], ids=str)  # fmt: skip
def test_the_parameter_a_run_starts_with_on_every_way(run: str, before: str, said: str | None) -> None:
    lines = "".join(f"    {line}\n" for line in before.split("\n") if line)
    (func,) = ast.parse(f"def go(self, sql, held, x):\n{lines}    self.cur.execute({run})\n").body
    assert isinstance(func, ast.FunctionDef)
    assert sql.parameter_run(func, func.body[-1].value) == said  # type: ignore[attr-defined]


def test_the_blanks_a_long_text_begins_with_are_read_once() -> None:
    """A pattern that split them in every way did not end on a pin's text."""
    text = (" " * 40 + "\n") * 20 + "/* a */ " * 200
    assert sql._past_comments(text) == "" and sql._past_comments(text + "UPDATE") == "UPDATE"
    assert sql._begins_open(text + "{}") and not sql._begins_open(text + "x {}") and not sql._begins_open("/* {}")


def test_a_run_whose_def_no_caller_is_read_by_is_not_said_to_be_handed_in() -> None:
    (func,) = ast.parse("def plain(sql, held):\n    cur.execute(sql, held)\n    cur.execute(other(sql), held)\n").body
    assert isinstance(func, ast.FunctionDef)
    calls = [one for one in ast.walk(func) if isinstance(one, ast.Call) and isinstance(one.func, ast.Attribute)]
    skips = [sql._skip_without_text(func, call, ast.Name("sql")) for call in calls]
    assert [one.reason for one in skips if one is not None] == [sql.SKIP_HANDED_IN, sql.SKIP_UNRENDERED]


# --- a call in no function's own body -----------------------------------------------------------------------------------


@pytest.mark.parametrize("rest", [
    f'    def h(self, held, x):\n        k = lambda: self.cur.execute("{TEXT}" + x, held)\n        k()\n',
    f'    done = conn.cur.execute("{TEXT}")\n', f'conn.cur.execute("{TEXT}")\n',
    f'    def h(self, held, x=cur.execute("{TEXT}")):\n        pass\n', f'    def h(self, *, x=cur.execute("{TEXT}")):\n        pass\n',
    f'    @told(cur.execute("{TEXT}"))\n    def h(self):\n        pass\n', f'    def h(self, x: cur.execute("{TEXT}")):\n        pass\n',
    f'    def h(self) -> cur.execute("{TEXT}"):\n        pass\n',
    f'    def h(self):\n        def k(x=self.cur.execute("{TEXT}")):\n            pass\n',
    f'    def h(self):\n        class K(made(self.cur.execute("{TEXT}"))):\n            pass\n',
], ids=("a lambda's", "a class's", "the module's", "a default's", "a keyword's default's", "a decorator's", "an annotation's",
        "what it returns", "an inner def's default's", "an inner class's base's"))  # fmt: skip
def test_a_run_in_no_function_s_own_body_stops_the_build(tmp_path: Path, rest: str) -> None:
    with pytest.raises(UnreadRunnerCalls, match="called in the body of no function"):
        _build(tmp_path, _source("sql", rest=rest))


def test_a_run_in_a_def_inside_a_def_is_read_as_its_own(tmp_path: Path) -> None:
    inner = f'    def h(self, held, x):\n        def k():\n            self.cur.execute("{TEXT}" + x, held)\n        k()\n'
    fragment, _times = _build(tmp_path, _source("sql", rest=inner))
    assert _statements(fragment) == [(TEXT.strip(), ()), (TEXT + "{}", ())]


# --- a statement that may begin at a hole -------------------------------------------------------------------------------


@pytest.mark.parametrize("before, stops", [
    ('" AND a=1 " + ', True), ('"DELETE FROM ATLAS_PANDA.x WHERE a=1; " + ', True), ('"WITH x AS (SELECT 1 FROM dual) " + ', True),
    ('"EXPLAIN PLAN FOR " + ', True), ('"SELECT COUNT(*) FROM (" + ', False),
], ids=("a fragment", "behind another", "behind a WITH", "explained", "in a query's FROM"))  # fmt: skip
def test_a_part_at_which_a_statement_may_begin_stops_the_build(tmp_path: Path, before: str, stops: bool) -> None:
    source = _source("sql", f"        sql = {before}held['w']\n")
    if not stops:
        _build(tmp_path, source)
        return
    with pytest.raises(UnreadRunRefused, match=r"m\.py:\d+"):
        _build(tmp_path, source)


def test_a_def_that_puts_a_part_of_one_before_it_stops_the_build(tmp_path: Path) -> None:
    with pytest.raises((UnreadRunnerCalls, UnreadRunRefused), match=r"m\.py:3"):
        _build(tmp_path, _through('" AND a=1 " + sql'))


def test_a_def_of_a_cursor_s_name_that_adds_stops_the_build(tmp_path: Path) -> None:
    """An open end behind every statement of the corpus would say nothing of any."""
    with pytest.raises(UnreadRunRefused, match=r"D\.execute"):
        _build(tmp_path, _through('sql + " AND a=1"', name="execute", handed="1"))
