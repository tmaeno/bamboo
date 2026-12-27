"""A test on a statement's way that asks the very value it writes (bamboo.querier.ownvalue, design 3.15.150)."""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path as FsPath
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import view as core_view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.view import FlowView
from bamboo.codemap.panda.view import Holders
from bamboo.codemap.sql import keys as K
from bamboo.querier import ownvalue
from bamboo.querier.path import Path
from tests.codemap_roots import fixture_roots

COLUMN, OTHER = (K.ColumnKey(K.TableKey("t"), name) for name in ("state", "old"))

#: each def runs the statement by ``run(m)``, and fills the bind by ``m = put(value)``
_SOURCE = """\
class Spec:
    state = None
    tagged = property(lambda self: 1)

    def __init__(self):
        self.other = None

    def shown(self):
        return 1


class Told(Spec):
    kept: str

    def __getattribute__(self, name):
        ret = object.__getattribute__(self, name)
        if ret is None:
            return "NULL"
        return ret


class Wrapper:
    wrapped: str

    def __getattribute__(self, name):
        return getattr(object.__getattribute__(self, "inner"), name)


def calm(o):
    return 1


def sets(o):
    o.state = 1


def deep():
    sets(HELD)


def by_name(o, n):
    setattr(o, n, 1)


def by_dict(o):
    vars(o).update(state=1)


def guarded(o):
    if o.state == "done":
        calm(o)
        m = put(o.state)
        run(m)


def no_guard(o):
    m = put(o.state)
    run(m)


def other_field(o):
    if o.other == "done":
        m = put(o.state)
        run(m)


def other_object(o, p):
    if p.state == "done":
        m = put(o.state)
        run(m)


def not_in(s):
    if s not in ("done", "failed"):
        m = put(s)
        run(m)


def early(s):
    if s == "done":
        return
    m = put(s)
    run(m)


def in_else(s):
    if s == "done":
        pass
    else:
        m = put(s)
        run(m)


def part(s, c):
    if s == "done" and c():
        m = put(s)
        run(m)


def part_or(s, c):
    if s == "done" or c():
        m = put(s)
        run(m)


def later(s):
    m = put(s)
    if s == "done":
        run(m)


def later_past_one(s, c):
    m = put(s)
    if s == "done":
        if c():
            m = put(s)
        run(m)


def filled_again_inside(s, c):
    if s == "done":
        s = c()
        m = put(s)
        run(m)


def bound_past_both(s, c):
    if s == "done":
        s = c()
    m = put(s)
    if s == "done":
        s = c()
        run(m)


def bound_after(s, c):
    m = put(s)
    s = c()
    if s == "done":
        run(m)


def stored(o, c):
    if o.state == "done":
        o.state = c()
        m = put(o.state)
        run(m)


def stored_on_another(o, p, c):
    if o.state == "done":
        p.state = c()
        m = put(o.state)
        run(m)


def stored_other(o, c):
    if o.state == "done":
        o.other = c()
        m = put(o.state)
        run(m)


def object_bound(o, c):
    if o.state == "done":
        o = c()
        m = put(o.state)
        run(m)


def called(o):
    if o.state == "done":
        sets(o)
        m = put(o.state)
        run(m)


def called_deep(o):
    if o.state == "done":
        deep()
        m = put(o.state)
        run(m)


def called_by_name(o):
    if o.state == "done":
        by_name(o, "state")
        m = put(o.state)
        run(m)


def called_by_dict(o):
    if o.state == "done":
        by_dict(o)
        m = put(o.state)
        run(m)


def called_before_and_after(o):
    sets(o)
    if o.state == "done":
        m = put(o.state)
        sets(o)
        run(m)


def raised(o):
    m = put(o.state)
    try:
        sets(o)
        return
    except ValueError:
        pass
    if o.state == "done":
        run(m)


def another_turn(items, c):
    m = put(None)
    for s in items:
        if c():
            m = put(s)
        if s == "done":
            run(m)


def this_turn(items):
    for s in items:
        m = put(s)
        if s == "done":
            run(m)


def turn_guard(items):
    for s in items:
        if s == "done":
            m = put(s)
            run(m)


def inner_turn(s, c):
    if s == "done":
        while c():
            m = put(s)
            run(m)
            s = c()


def walrus(s, c):
    if (s := c()) == "done":
        m = put(s)
        run(m)


def walrus_after(s, c):
    if s == "done" and (s := c()):
        m = put(s)
        run(m)


def caught(s, c):
    m = put(s)
    try:
        c()
    except ValueError as s:
        pass
    if s == "done":
        run(m)


def nested(s):
    def inner():
        nonlocal s
        s = 1

    if s == "done":
        inner()
        m = put(s)
        run(m)


def made(o):
    if o.tagged == "done":
        m = put(o.tagged)
        run(m)


def wrapped(o):
    if o.wrapped == "done":
        m = put(o.wrapped)
        run(m)


def outer():
    outside.look()


def handed(o):
    if o.state == "done":
        outside.look(o)
        m = put(o.state)
        run(m)


def handed_by_another_name(o):
    q = o
    if o.state == "done":
        outside.look(q)
        m = put(o.state)
        run(m)


def handed_in_a_list(o, them):
    if o.state == "done":
        outside.look(them)
        m = put(o.state)
        run(m)


def handed_deeper(o):
    if o.state == "done":
        outer()
        m = put(o.state)
        run(m)


def handed_a_name(s):
    if s == "done":
        outside.look(s)
        m = put(s)
        run(m)


def handed_before(o):
    outside.look(o)
    if o.state == "done":
        m = put(o.state)
        run(m)


def unknown_between(o):
    if o.state == "done":
        unknown()
        m = put(o.state)
        run(m)


def driver_between(o, conn):
    if o.state == "done":
        conn.begin()
        m = put(o.state)
        run(m)


def read_between(o):
    if o.state == "done":
        object.__getattribute__(o, "other")
        m = put(o.state)
        run(m)


def read_by_another(o, them):
    if o.state == "done":
        them.__getattribute__(o)
        m = put(o.state)
        run(m)


def read_by_another_builtin(o):
    if o.state == "done":
        dict.__getattribute__(o, "other")
        m = put(o.state)
        run(m)


def read_by_no_builtin(o, object):
    if o.state == "done":
        object.__getattribute__(o, "other")
        m = put(o.state)
        run(m)


def object_looks(o):
    if o.state == "done":
        object.look(o)
        m = put(o.state)
        run(m)


def deleted(o):
    if o.state == "done":
        del o.state
        m = put(o.state)
        run(m)


def deleted_by_name(o):
    if o.state == "done":
        delattr(o, "state")
        m = put(o.state)
        run(m)


def deleted_by_any(o, n):
    if o.state == "done":
        object.__delattr__(o, n)
        m = put(o.state)
        run(m)


def deletes(o):
    del o.state


def deleted_deeper(o):
    if o.state == "done":
        deletes(o)
        m = put(o.state)
        run(m)


def deleted_other(o):
    if o.state == "done":
        del o.other
        delattr(o, "other")
        m = put(o.state)
        run(m)


def stored_by_name(o, n, c):
    if o.state == "done":
        o.__dict__[n] = c()
        m = put(o.state)
        run(m)


def kept(o):
    if o.kept == "done":
        m = put(o.kept)
        run(m)


def method(o):
    if o.shown == "done":
        m = put(o.shown)
        run(m)


def of_the_module():
    if HELD == "done":
        m = put(HELD)
        run(m)


def called_value(o):
    if o.shown() == "done":
        m = put(o.shown())
        run(m)
"""

class World:
    """The pin of the source."""

    def __init__(self, root: FsPath) -> None:
        calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": root}), {}))
        index = calls.index
        sites = core_view.Sites(Builder(calls, index).build(), index, unheld={})
        self.flow = FlowView(index)
        self.path = Path(self.flow, Holders([], []), sites)
        self.sites = sites
        self.defs = {key.qualname: key for key, one in index.records.items() if one.kind == "function"}
        self.reached_from = self.path.reached_from
        self.path.reached_from = self._closed  # type: ignore[method-assign]
        self.said: dict[str, tuple[str, str, Optional[str]]] = {
            "look": ("assumption", "outside_returns_outside", None),
            "begin": ("assumption", "driver_talks_only_to_db", None),
            "__getattribute__": ("assumption", "outside_calls_back_only_handed", None),
            "unknown": ("", "", "open")}  # fmt: skip

    def _closed(self, statements: Any) -> Any:
        """The calls as a map with types has them: by the names above, and a call of any other name that has no target as
        one that runs no code of the corpus."""
        defs, calls = self.reached_from(statements)
        found = []
        for call in calls:
            by, name, open_ = self.said.get(self._named(call), ("premise", "builtin_runs_no_corpus_code", None))
            targets = [one for one in call.outcomes if one.targets]
            closed = SimpleNamespace(by=by, name=name) if by else None
            found.append(SimpleNamespace(site=call.site, outcomes=[
                SimpleNamespace(open=None if targets else open_, closed=None if targets else closed)]))  # fmt: skip
        return defs, found

    def _named(self, one: Any) -> str:
        node = self.flow._expr(one.site.span)
        func = node.func if isinstance(node, ast.Call) else None
        return func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""

    def lines(self, name: str) -> tuple[list[Any], Any]:
        """The fills of the def *name*, each a Fill's face, and its last statement that runs."""
        fills, run = [], None
        for one in sorted(self.flow.stmts_of(self.defs[name]), key=lambda one: one.key.line):
            node = self.flow._stmt(one.key)
            value: Any = getattr(node, "value", None)
            called = value.func.id if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) else None
            if called == "put":
                fills.append(SimpleNamespace(value=self.flow._span(value.args[0]), at=one.key))
            run = one.key if called == "run" else run
        return fills, run

    def shut(self, name: str, value: str = "failed", n: int = 0) -> bool:
        fills, run = self.lines(name)
        return ownvalue.OwnValues(self, [COLUMN]).shut_out(run, fills[n], value) is not None


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> World:
    root = tmp_path_factory.mktemp("fixture") / "pkg"
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(textwrap.dedent(_SOURCE))
    return World(root)


def test_the_value_that_the_test_lets_through_is_not_shut_out_and_every_other_is(world: World) -> None:
    assert world.shut("guarded") and not world.shut("guarded", "done")
    for name in ("no_guard", "other_field", "other_object", "called_value", "of_the_module"):
        assert not world.shut(name), name


@pytest.mark.parametrize("name", ["not_in", "early", "in_else"])
def test_a_test_whose_other_side_leads_there_shuts_out_what_it_names(world: World, name: str) -> None:
    assert world.shut(name, "done") and not world.shut(name, "ready")


def test_a_test_that_asks_more_is_read_as_far_as_the_value_decides_it(world: World) -> None:
    assert world.shut("part") and not world.shut("part", "done")
    assert not world.shut("part_or")


def test_the_test_may_come_after_the_fill_where_every_way_passes_it(world: World) -> None:
    assert world.shut("later") and not world.shut("later", "done")
    assert world.shut("later_past_one", n=0)
    assert world.shut("bound_past_both")  # what was stored had been asked before the name was bound anew
    assert world.shut("this_turn") and world.shut("turn_guard")


@pytest.mark.parametrize("name", ["filled_again_inside", "bound_after", "object_bound", "walrus", "walrus_after", "caught",
                                  "nested",
                                  "inner_turn", "another_turn"])  # fmt: skip
def test_a_name_bound_between_the_two_may_hold_another_value(world: World, name: str) -> None:
    assert not world.shut(name, n=1 if name == "another_turn" else 0)


@pytest.mark.parametrize("name", ["stored", "stored_on_another", "stored_by_name", "called", "called_deep",
                                  "called_by_name", "called_by_dict", "raised", "deleted", "deleted_by_name",
                                  "deleted_by_any", "deleted_deeper"])  # fmt: skip
def test_a_field_may_have_been_stored_between_the_two_on_any_object_and_by_any_call(world: World, name: str) -> None:
    assert not world.shut(name)


def test_a_store_of_another_field_or_outside_the_stretch_changes_nothing(world: World) -> None:
    assert world.shut("stored_other") and world.shut("deleted_other") and world.shut("called_before_and_after")


def test_a_call_that_is_not_known_leaves_a_field_open_and_no_name(world: World) -> None:
    assert not world.shut("unknown_between") and world.shut("handed_a_name")  # no call binds a name of the def


def test_a_field_that_a_class_makes_by_code_is_not_read(world: World) -> None:
    assert not world.shut("made") and not world.shut("wrapped") and not world.shut("method")
    assert world.shut("kept")  # one whose class gives it as it is stored


@pytest.mark.parametrize("name", ["handed", "handed_by_another_name", "handed_in_a_list", "handed_deeper", "read_by_another",
                                  "read_by_another_builtin", "read_by_no_builtin", "object_looks"])  # fmt: skip
def test_a_call_that_goes_outside_between_the_two_may_have_the_object(world: World, name: str) -> None:
    assert not world.shut(name)


def test_the_driver_and_a_plain_read_are_let_through_and_rested_on(world: World) -> None:
    def rests(name: str) -> Any:
        fills, run = world.lines(name)
        return ownvalue.OwnValues(world, [COLUMN]).shut_out(run, fills[0], "failed")

    assert rests("guarded") == rests("handed_before") == ()
    assert rests("driver_between") == (("driver-talks-only-to-db", "assumed"),)
    assert rests("read_between") == (("outside-calls-back-only-handed", "assumed"),)


# --- a statement's texts ---


def _text(world: World, name: str, *sets: Any, op: str = "update") -> Any:
    run = world.lines(name)[1]
    text = "SET state=:s, old=:o"
    return SimpleNamespace(op=op, text=text, sets=sets or (_set(),), text_spans=(), unresolved=(),
                           key=SimpleNamespace(site=SimpleNamespace(span=run)), name=name)  # fmt: skip


def _set(column: Any = COLUMN, kind: str = "bind", at: tuple[int, int] = (10, 12), may: bool = False) -> Any:
    return SimpleNamespace(column=column, kind=kind, value=SimpleNamespace(start=at[0], end=at[1]), may=may)


@pytest.fixture
def cannot(world: World, monkeypatch: pytest.MonkeyPatch) -> Any:
    asked: list[str] = []
    whole = [True]

    def fills_of(text: Any, bind: str) -> Any:
        asked.append(bind)
        return SimpleNamespace(fills=world.lines(text.name)[0], whole=whole[0], premises=(("the fills", "holds"),))

    monkeypatch.setattr(world, "fills_of", fills_of, raising=False)
    monkeypatch.setattr(world, "judged", lambda pairs: tuple((key, verdict or "holds") for key, verdict in pairs),
                        raising=False)
    monkeypatch.setattr(ownvalue.PV, "text_rests", lambda text: [] if text.name != "guarded" else [
        (ownvalue.PV.FILLED_STAYS, "assumed"), ("callers-seen", None)])  # fmt: skip

    def ask(*texts: Any, value: Any = "failed") -> Any:
        return ownvalue.OwnValues(world, [COLUMN]).cannot(texts, value)

    ask.asked, ask.whole = asked, whole  # type: ignore[attr-defined]
    return ask


def test_every_text_and_every_fill_has_to_shut_the_value_out(world: World, cannot: Any) -> None:
    guarded, early = _text(world, "guarded"), _text(world, "early")
    assert cannot(guarded) == [
        (ownvalue.PV.FILLED_STAYS, "assumed"), ("callers-seen", "holds"), ("the fills", "holds")]  # fmt: skip
    assert cannot(early, value="done") == [("the fills", "holds")]
    assert cannot(guarded, early) is None and cannot(guarded, early, value="done") is None
    assert cannot(_text(world, "another_turn")) is None
    assert cannot() is None
    cannot.whole[0] = False
    assert cannot(guarded) is None


def test_the_bind_is_that_of_the_column_s_own_set(world: World, cannot: Any) -> None:
    assert cannot(_text(world, "guarded", _set(OTHER, at=(18, 20)), _set())) is not None
    assert cannot.asked == [":s"]


def test_only_a_bare_bind_that_every_run_sets_is_read(world: World, cannot: Any) -> None:
    for sets in ([_set(kind="expression")], [_set(may=True)], [_set(OTHER)], [_set(), _set(kind="literal")]):
        assert cannot(_text(world, "guarded", *sets)) is None
    assert cannot(_text(world, "guarded", op="insert")) is None


@pytest.mark.parametrize("value", [None, "NULL", "", "5", 5, "2026-12-26", "to do", "1E"])
def test_a_value_that_another_one_may_be_written_as_is_not_read(world: World, cannot: Any, value: Any) -> None:
    assert cannot(_text(world, "guarded"), value=value) is None


def test_what_reads_attributes_as_they_are_stored() -> None:
    def gives(*body: str) -> bool:
        source = "def __getattribute__(self, name):\n" + "".join(f"    {one}\n" for one in body)
        (def_,) = ast.parse(source).body
        assert isinstance(def_, ast.FunctionDef)
        return ownvalue._gives_stored(def_)

    plain = "object.__getattribute__(self, name)"
    assert gives(f"ret = {plain}", "if ret is None:", "    return 'NULL'", "return ret")
    assert not gives(f"return getattr({plain}, name)")
    assert not gives("return object.__getattribute__(self, 'inner')")
    assert not gives(f"return {plain} or DEFAULT")
    assert not gives(f"ret = {plain}", "return ret.inner")
    assert not gives("return 1")
