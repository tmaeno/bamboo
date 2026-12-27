"""The last part of a runner call's argument, left out as a tracing comment only where it can be nothing else
(renderedtexts.TextsReader.tail_rests, sql.tails_kept): ``execute(sql + x)`` whose caller hands a condition was read as
the statement without it, its WHERE said to be read whole."""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Optional

import pytest

from bamboo.codemap.core import texts as T
from bamboo.codemap.core.census import CALLERS_SEEN, INSTANCE_STORES_SEEN
from bamboo.codemap.core.evaluator.renderings import Rendered
from bamboo.codemap.panda import renderedtexts, sql
from bamboo.codemap.panda.handedruns import _as_handed
from bamboo.codemap.panda.movers import FILLED_STAYS
from bamboo.codemap.panda.runnerargs import UnreadRunnerCalls
from bamboo.codemap.panda.sqlqueue import UnreadRunRefused
from tests.codemap_roots import write_pin_pyproject
from tests.test_panda_tagvalues import _alone

TEXT = "UPDATE ATLAS_PANDA.JEDI_Tasks SET status=:s WHERE id=:id "


def _source(run: str, before: str = "", takes: str = "", rest: str = "") -> str:
    """A class whose ``f`` runs *run*, after *before*, taking *takes* besides its binds; *rest*: the class's other lines."""
    return (f'class D:\n    def f(self, held{takes}):\n        sql = "{TEXT}"\n{before}'
            f"        self.cur.execute({run}, held)\n{rest}")  # fmt: skip


def _by(*handed: str) -> str:
    """Callers of ``f``, each handing one text."""
    return "".join(f"    def g{i}(self):\n        self.f({{}}, {one})\n" for i, one in enumerate(handed))


#: The last parts that may be more than a comment.
OPEN = {
    "a condition handed": _source("sql + x", takes=", x", rest=_by('" AND a=1"')),
    "one caller of two hands a condition": _source("sql + x", takes=", x", rest=_by('" /* a */"', '" OR 1=1"')),
    "no caller": _source("sql + x", takes=", x"),
    "a condition after a comment": _source("sql + x", takes=", x", rest=_by('" /* a */ OR 1=1"')),
    "a condition by default": _source("sql + x", takes=", x=' OR 1=1'"),
    "a condition in place of the default": _source("sql + x", takes=', x=" /* a */"', rest=_by('" OR 1=1"')),
    "handed by keyword": _source("sql + x", takes=", x",
                                 rest='    def g(self):\n        self.f({}, x=" OR 1=1")\n'),
    "handed by a spread": _source("sql + x", takes=", x", rest="    def g(self, k):\n        self.f({}, **k)\n"),
    "a call not read": _source("sql + x", "        x = other(held)\n"),
    "a mapping's value": _source('sql + held["w"]'),
    "an attribute set elsewhere": _source("sql + self.T", rest='    T = " /* a */"\n    def g(self, v):\n        self.T = v\n'),
    "on one of two ways": _source("sql + x", "        x = ' /* a */'\n        if held:\n            x = self.w\n"),
    "one of two in the call": _source('sql + (" /* a */" if held else self.w)'),
    "built in a loop": _source("sql + x", "        x = ''\n        for k in held:\n            x += ' AND a=:a'\n"),
    "a condition before the comment": _source('sql + x + " /* a */"', takes=", x", rest=_by('" AND a=1"')),
    "a condition after the comment": _source('sql + " /* a */" + x', takes=", x", rest=_by('" AND a=1"')),
    "in brackets": _source('sql + (" /* a */" + x)', takes=", x", rest=_by('" AND a=1"')),
    "or nothing": _source('sql + (x or "")', takes=", x", rest=_by('" AND a=1"')),
    "by str": _source("sql + str(x)", takes=", x", rest=_by('" AND a=1"')),
    "an f-string's last": _source('f"{sql} {x}"', takes=", x", rest=_by('" AND a=1"')),
    "an f-string's last, not known": _source('f"{sql} {held}"'),
    "an f-string's last but one": _source('f"{sql} {x} {y}"', "        y = '/* a */'\n", ", x", _by('" AND a=1"')),
    "closing a comment of the text": _source("sql + x", '        sql += " /* "\n', ", x", _by('" */ AND a=1"')),
    "to the line's end": _source("sql + x", takes=", x", rest=_by('" -- a"')),
}  # fmt: skip

#: The last parts that can only be a comment, and what that rests on.
SHUT = {
    "written out": (_source('sql + " /* a */"'), ()),
    "nothing": (_source('sql + ""'), ()),
    "handed": (_source("sql + x", takes=", x", rest=_by('" /* a */"', '" /* b */"')), (CALLERS_SEEN,)),
    "handed, by an f-string": (_source('f"{sql} {x}"', takes=", x", rest=_by('"/* a */"')), (CALLERS_SEEN,)),
    "by default": (_source("sql + x", takes=', x=" /* a */"', rest="    def g(self):\n        self.f({})\n"),
                   (CALLERS_SEEN,)),
    "one of two": (_source('sql + (" /* a */" if held else " /* b */")'), ()),
    "the class's": (_source("sql + self.T", rest='    T = " /* a */"\n'), (INSTANCE_STORES_SEEN,)),
    "filled in": (_source("sql + x", "        x = ' /* D.%s */' % held\n"), (FILLED_STAYS,)),
}  # fmt: skip


@pytest.mark.parametrize("cover", (False, True), ids=("texts", "cover"))
@pytest.mark.parametrize("name", OPEN)
def test_a_last_part_that_may_be_more_than_a_comment_is_read(tmp_path: Path, name: str, cover: bool) -> None:
    found = _alone(tmp_path, OPEN[name], cover)
    assert found and not all(one.whole for one in found), found


@pytest.mark.parametrize("cover", (False, True), ids=("texts", "cover"))
@pytest.mark.parametrize("name", SHUT)
def test_a_last_part_that_is_only_a_comment_is_left_out_and_stood_on(tmp_path: Path, name: str, cover: bool) -> None:
    source, rests = SHUT[name]
    found = _alone(tmp_path, source, cover)
    assert found and all(one.text.strip() == TEXT.strip() and one.whole and one.rests == rests for one in found), found


def test_a_comment_put_together_in_the_call_is_no_one_part_and_is_read(tmp_path: Path) -> None:
    (one,) = _alone(tmp_path, _source('sql + " /* " + x + " */"', takes=", x"))
    assert one.whole and "/*" in one.text and one.rests == (FILLED_STAYS,)


def test_the_text_s_own_comments_are_stood_on_beside_the_last_part(tmp_path: Path) -> None:
    (one,) = _alone(tmp_path, _source("sql + x", '        sql += " /* D.%s */" % held\n', ", x", _by('" /* a */"')))
    assert one.whole and one.rests == (CALLERS_SEEN, FILLED_STAYS)


@pytest.mark.parametrize("known, complete", (((), True), ((" /* a */",), False)), ids=("no text", "not every text"))
def test_a_last_part_not_read_through_is_not_left_out(tmp_path: Path, monkeypatch, known: tuple, complete: bool) -> None:
    whole = renderedtexts.renderings

    def cut(view: Any, span: Any, hooks: Any) -> Any:
        got = whole(view, span, hooks)
        if span.col != TAIL:
            return got
        return Rendered(tuple(T.SqlTemplate((T.Literal(one, None),)) for one in known), complete, ())  # type: ignore[arg-type]

    source = _source('sql + " /* a */"')
    TAIL = next(one for one in ast.walk(ast.parse(source)) if isinstance(one, ast.BinOp)).right.col_offset
    monkeypatch.setattr(renderedtexts, "renderings", cut)
    (one,) = _alone(tmp_path, source)
    assert one.text.endswith("/* a */")


def test_a_condition_written_in_the_call_is_the_statement_s(tmp_path: Path) -> None:
    (one,) = _alone(tmp_path, _source("sql + \" AND state='a'\""))
    assert one.whole and one.text.endswith("AND state='a'")


# --- through a build: sqleval's runs are told the same answer -----------------------------------------------------------


def _build(root: Path, source: str, kept: Optional[dict[str, frozenset[sql.Place]]] = None) -> tuple[Any, list[int]]:
    """The map of a pin of one module, and how often it was read through; *kept*: what is known before the first time."""
    from bamboo.codemap.panda.plugin import PandaCodeMapPlugin

    (root / "pandaserver").mkdir(parents=True)
    (root / "pandaserver" / "__init__.py").write_text("")
    (root / "pandaserver" / "m.py").write_text(source)
    write_pin_pyproject(root)
    plugin = PandaCodeMapPlugin()
    plugin.prepare(root)
    once, times = plugin._read, []

    def run() -> Any:
        times.append(1)
        if kept is None:
            return once()
        with sql.tails_kept(kept):
            return once()

    plugin._read = run  # type: ignore[method-assign]
    return plugin.run(), times


def _statements(fragment: Any) -> list[tuple[str, tuple[str, ...]]]:
    return sorted((one["text"].strip(), tuple(one.get("rests", ()))) for one in fragment.statements)


def test_a_build_reads_again_where_a_last_part_may_hold_sql(tmp_path: Path) -> None:
    """Every reader of the statement sees it end in what is not known; the second reading leaves nothing of the first."""
    source = OPEN["a condition handed"]
    fragment, times = _build(tmp_path / "twice", source)
    assert len(times) == 2
    assert [text.endswith("{}") for text, _rests in _statements(fragment)] == [True]
    call = next(one for one in ast.walk(ast.parse(source)) if isinstance(one, ast.BinOp))
    place = (call.lineno, call.col_offset, call.end_lineno or 0, call.end_col_offset or 0)
    file = next(iter({one["key"]["site"]["span"]["module"]["path"] for one in fragment.statements}))
    told, once = _build(tmp_path / "once", source, {file: frozenset({place})})
    assert len(once) == 1
    first, second = (one.model_dump_json().replace(str(tmp_path / name), "") for one, name in ((fragment, "twice"), (told, "once")))
    assert first == second


def test_a_build_reads_once_where_every_last_part_is_a_comment(tmp_path: Path) -> None:
    fragment, times = _build(tmp_path, SHUT["handed"][0])
    assert len(times) == 1
    assert _statements(fragment) == [(TEXT.strip(), (CALLERS_SEEN,))]


@pytest.fixture
def func() -> Iterator[ast.FunctionDef]:
    tree = ast.parse(OPEN["a condition handed"])
    yield next(one for one in ast.walk(tree) if isinstance(one, ast.FunctionDef))


def test_a_run_told_to_keep_a_last_part_leaves_it_as_a_hole(func: ast.FunctionDef) -> None:
    (one,) = sql.executions(func)
    assert one.sql == TEXT and not one.holes
    ((place, _text),) = sql.left_out(func).items()
    with sql.tails_kept({"any.py": frozenset({place})}):
        (kept,) = sql.executions(func)
        assert kept.sql.startswith(TEXT) and len(kept.holes) == 1 and not sql.left_out(func)
    (after,) = sql.executions(func)
    assert after.sql == TEXT and not after.holes


def test_a_place_is_one_file_s_and_every_file_s_where_the_file_is_not_known(monkeypatch) -> None:
    one, other, func = (1, 0, 1, 9), (2, 0, 2, 9), ast.parse("def f(): pass").body[0]
    for file, places in (("a.py", {one}), ("b.py", {other}), ("c.py", set()), (None, {one, other})):
        monkeypatch.setattr(sql, "_CALLS", SimpleNamespace(types=SimpleNamespace(file_of=lambda _func, file=file: file)))
        with sql.tails_kept({"a.py": frozenset({one}), "b.py": frozenset({other})}):
            assert sql._kept_in(func) == places, file


def test_each_reading_is_of_new_trees_and_told_all_that_was_found(tmp_path: Path, monkeypatch) -> None:
    """A last part found only once another is read whole adds to it; one found again though it was told stops the build."""
    from bamboo.codemap.panda.plugin import PandaCodeMapPlugin, _MayHoldSql

    one, other = (1, 0, 1, 9), (2, 0, 2, 9)
    told, trees = [], []
    plugin = PandaCodeMapPlugin()
    plugin._modules = [object()]  # type: ignore[list-item]
    monkeypatch.setattr(plugin, "_parse", lambda: setattr(plugin, "_modules", [object()]))

    def read() -> Any:
        told.append(dict(sql._KEPT_TAILS))
        trees.append(plugin._modules[0])
        raise _MayHoldSql({"a.py": frozenset({(one, other, one)[len(told) - 1]})})

    monkeypatch.setattr(plugin, "_read", read)
    with pytest.raises(RuntimeError, match="left out all the same"):
        plugin.run()
    assert told == [{}, {"a.py": {one}}, {"a.py": {one, other}}]
    assert len(set(map(id, trees))) == 3 and not sql._KEPT_TAILS


# --- a def that runs the statement it is handed -------------------------------------------------------------------------


def _through(run: str, before: str = "", name: str = "go", handed: str = '" /* a */"', takes: str = "x", rest: str = "") -> str:
    """``f`` hands its statement to *name*, which runs *run*."""
    return (f"class D:\n    def {name}(self, sql, held, {takes}):\n{before}        self.cur.execute({run}, held)\n"
            f'    def f(self, held):\n        sql = "{TEXT}"\n        self.{name}(sql, held, {handed})\n{rest}')  # fmt: skip


@pytest.mark.parametrize("run, before, more, rests", [
    ("sql", "", {}, ()), ('sql + " /* a */"', "", {}, ()), ("sql + tag", '        tag = " /* a */"\n', {}, ()),
    ('f"{sql} {tag}"', '        tag = "/* a */"\n', {}, ()),
    ("sql", "        sql = sql.strip()\n", {}, ()),
    ('sql + (" /* a */" if held else " /* b */")', "", {}, ()),
    ('sql + " /* D.%s */" % held', "", {}, (FILLED_STAYS,)),
    ("sql + self.T", "", {"rest": '    T = " /* a */"\n'}, (INSTANCE_STORES_SEEN,)),
], ids=("as it came", "a comment", "a comment by name", "by an f-string", "stripped", "one of two", "a comment filled in",
        "the class's"))  # fmt: skip
def test_a_statement_handed_on_with_a_comment_rests_on_what_the_comment_does(
    tmp_path: Path, run: str, before: str, more: dict[str, str], rests: tuple[str, ...]
) -> None:
    fragment, _times = _build(tmp_path, _through(run, before, **more))
    assert _statements(fragment) == [(TEXT.strip(), rests)]


def test_what_a_def_adds_is_stood_on_through_every_name_it_is_handed_on_by(tmp_path: Path) -> None:
    source = _through('sql + " /* D.%s */" % held', rest=(
        "    def on(self, sql, held):\n        self.go(sql, held, 1)\n    def further(self, sql, held):\n        self.on(sql, held)\n"
        f'    def g(self, held):\n        self.further("{TEXT}", held)\n    def h(self, held):\n        self.cur.execute("{TEXT}", held)\n'
    ))  # fmt: skip
    fragment, _times = _build(tmp_path, source)
    assert _statements(fragment) == [(TEXT.strip(), ()), *[(TEXT.strip(), (FILLED_STAYS,))] * 2]


@pytest.mark.parametrize("run, before", [
    ('sql + " AND a=1" + " /* a */"', ""), ("sql + y", ""), ("sql + tag", "        tag = other(held)\n"),
    ("sql", '        sql += " AND a=1"\n'), ("sql", '        if held:\n            sql = sql + " AND a=1"\n'),
    ("sql", "        sql = other(sql)\n"), ("sql", "        sql = sql.replace('id=:id', '1=1')\n"),
    ("sql.replace('id=:id', '1=1')", ""), ("sql.format(held)", ""), ("sql % held", ""), ("sql.strip('a')", ""),
    ('sql + " /* a */"', "        if held:\n            sql = self.text\n"),
    ("sql", "        if held:\n            sql, y = self.text\n"), ("sql", "        for sql in held:\n            pass\n"),
    ("sql + tag", "        tag = ' /* a */'\n        if held:\n            tag = sql\n"),
    ("sql + tag", "        tag = sql.replace('id=:id', '1=1')\n"), ("sql", "        sql *= 2\n"),
    ("sql", "        sql: str = sql.replace('id=:id', '1=1')\n"), ('sql + (sql.format(1) if held else "")', ""),
    ("sql if held else sql.format(1)", ""), ('f"{sql!r}"', ""), ('f"{sql:>9}"', ""),
], ids=str)  # fmt: skip
def test_a_def_changing_the_statement_it_is_handed_stops_the_build(tmp_path: Path, run: str, before: str) -> None:
    """The callers' statements were read without what it does to them, and said to be read whole."""
    with pytest.raises((UnreadRunnerCalls, UnreadRunRefused), match=r"m\.py:\d+ (go changes the statement|D\.go )"):
        _build(tmp_path, _through(run, before, takes="x, y=None"))


@pytest.mark.parametrize("run, before, goes", [
    ("sql", "", True), ("sql + tag", "tag = 1", True), ('f"{sql} {tag}"', "tag = 1", True), ("sql.strip()", "", True),
    ("sql", "sql += tag", True), ("sql", "sql = sql + tag", True), ("given", "given = sql", True), ("(given := sql)", "", True),
    ("sql if held else sql + tag", "", True), ("sql + (tag if held else x)", "", True), ("given", "given: str = sql", True),
    ("sql", "if held: sql = self.text", False), ("given", "given = sql\nif held: given = self.text", False),
    ("sql if held else self.text", "", False), ("self.text if held else sql", "", False), ("x", "if held: x = sql", False),
    ("sql", "sql, y = self.text", False), ("sql", "for sql in held: pass", False), ("sql", "sql *= 2", False),
    ("sql + sql.lower()", "", False), ("sql.lower() + sql", "", False), ("sql % held", "", False),
    ('f"{sql!r}"', "", False), ('f"{sql:>9}"', "", False), ("sql.strip(tag)", "", False), ("sql.lower()", "", False),
    ("sql if held else sql.lower()", "", False), ("sql.lower() if held else sql", "", False), ("sql[0]", "", False),
    ("sql", "sql: str = sql.lower()", False), ("sql", "sql += sql.lower()", False), ("given", "given = sql.lower()", False),
], ids=str)  # fmt: skip
def test_whether_a_statement_goes_on_as_it_came(run: str, before: str, goes: bool) -> None:
    lines = "".join(f"    {line}\n" for line in before.split("\n") if line)
    (func,) = ast.parse(f"def go(self, sql, held, x):\n{lines}    self.cur.execute({run}, held)\n").body
    call = func.body[-1].value  # type: ignore[attr-defined]
    assert _as_handed(func, call.args[0], "sql") is goes


def test_a_run_of_which_not_every_text_is_known_stops_the_build(tmp_path: Path, monkeypatch) -> None:
    whole = renderedtexts.TextsReader.added

    def cut(self: Any, *asked: Any) -> Any:
        with monkeypatch.context() as patch:
            patch.setattr(renderedtexts, "renderings", lambda *at: replace(renderings(*at), complete=False))
            return whole(self, *asked)

    renderings = renderedtexts.renderings
    monkeypatch.setattr(renderedtexts.TextsReader, "added", cut)
    with pytest.raises(UnreadRunnerCalls, match="go changes the statement"):
        _build(tmp_path, _through("sql"))


@pytest.mark.parametrize("run, before, more", [
    ("sql + x", "", {}), ("sql + x", "", {"takes": 'x=" /* a */"', "handed": ""}), ("sql.strip()", "", {}),
    ("sql", '        if held:\n            sql = sql + " /* a */"\n', {}), ("sql", '        sql += " /* a */"\n', {}),
], ids=("the caller's", "by default", "stripped in the call", "on one way", "added to it"))  # fmt: skip
def test_a_harmless_change_that_is_not_read_stops_the_build_too(
    tmp_path: Path, run: str, before: str, more: dict[str, str]
) -> None:
    """The limits.  The calls by a runner's name are runs, held as no def's callers: what they hand beside the statement
    is not known."""
    with pytest.raises((UnreadRunnerCalls, UnreadRunRefused)):
        _build(tmp_path, _through(run, before, **more))


def test_a_def_s_own_statements_and_a_cursor_s_wrapper_may_be_put_together(tmp_path: Path) -> None:
    """Its own are read where they stand; a call by a cursor's name lands in the driver, whatever wraps it."""
    own = _through("sql", f'        given = "{TEXT}" + " AND b=1"\n        self.cur.execute(given, held)\n')
    fragment, _times = _build(tmp_path / "own", own)
    assert [text.endswith("AND b=1") for text, _rests in _statements(fragment)] == [False, True]
    _build(tmp_path / "cursor", _through("sql", "        sql = other(sql)\n", "execute"))
