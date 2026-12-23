"""P-d2's condition (1), composed (bamboo.querier.tieholds): depth 0 and depth 1 over the map's views.

The unit tests hand in fakes of the views (class answers built from core.view's real ClassAnswer / NotAClass, Exprs
from core.expr); the wiring test runs the real ClassIndex and FlowView over a pin written in the test.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bamboo.codemap.core import expr as E
from bamboo.codemap.core import keys as K
from bamboo.codemap.core.view import (
    CENSUS_ASSUMED,
    ClassAnswer,
    ClassIndex,
    FlowView,
    NotAClass,
    ReadChange,
    ViewError,
)
from bamboo.codemap.sql.keys import ColumnKey, TableKey
from bamboo.querier import logrecords as L
from bamboo.querier import place as P
from bamboo.querier import positive
from bamboo.querier import tieholds as T

MODULE = K.Module(K.Corpus("panda", "panda-server"), "pandajedi/x.py")
SPAN = K.Span(MODULE, 3, 4, 3, 30)
SITE = K.SiteKey(SPAN, "call")
TASK_CLASS = K.DefKey(K.Module(K.Corpus("panda", "panda-server"), "pandajedi/jedicore/JediTaskSpec.py"),
                      "JediTaskSpec")
COLUMN = ColumnKey(TableKey("jedi_tasks"), "jeditaskid")
A = CENSUS_ASSUMED
#: class_of's (key, "assumed") pairs (design 3.15.94), as __call__ gives them to tie() (3.15.96), and their keys
HELD_PAIRS = (("annotation-holds", A), ("subclasses-in-corpus", A))
HELD = tuple(key for key, _ in HELD_PAIRS)


@dataclass(frozen=True)
class Table:
    name: str = "jedi_tasks"
    rows_of: str = "JediTaskSpec"
    identity: tuple[str, ...] = ("jeditaskid",)
    identity_attrs: tuple[str, ...] = ("JediTaskSpec.jediTaskID",)


def _answer(named: K.DefKey = TASK_CLASS, premises: tuple[tuple[str, str], ...] = HELD_PAIRS) -> ClassAnswer:
    return ClassAnswer(frozenset({named}), named, premises)


class Classes:
    def __init__(self, answers: dict[str, Any], changes: tuple[Any, ...] = ()) -> None:
        self.answers = answers
        self.changes = changes

    def of(self, name: E.Name) -> Any:
        return self.answers[name.id]

    def read_changes(self, answer: ClassAnswer, attr: str) -> tuple[Any, ...]:
        return self.changes


@dataclass(frozen=True)
class Arg:
    expr: Any
    how: str = "filled"


@dataclass(frozen=True)
class Site:
    site: Any


@dataclass(frozen=True)
class Caller:
    site: Site
    via: str = "instance"
    launched: bool = False


@dataclass(frozen=True)
class Callers:
    calls: tuple[Caller, ...]
    complete: bool = True
    stops: tuple[str, ...] = ()
    premises: tuple[str, ...] = ()
    closed_by: tuple[str, ...] = ()


class View:
    def __init__(self, handed: dict[Any, tuple[Arg, Any]] | None = None) -> None:
        self.handed = handed or {}

    def statement_of(self, span: Any) -> Any:
        return ("stmt", span)

    def arguments_at(self, site: Any, def_: Any, via: str = "instance", *, launched: bool = False) -> dict[str, Any]:
        arg, _ = self.handed[site]
        return {"tid": arg}

    def expr_of(self, span: Any) -> Any:
        return next(expr for arg, expr in self.handed.values() if arg.expr == span)


@dataclass(frozen=True)
class End:
    kind: str
    def_: Any = None
    parameter: str = ""


@dataclass(frozen=True)
class Way:
    end: End
    through: tuple[Any, ...] = ()


@dataclass(frozen=True)
class Sources:
    ways: tuple[Way, ...] = ()
    stops: tuple[Any, ...] = ()


@dataclass
class Origin:
    sources: Sources = field(default_factory=Sources)

    def sources_of_name(self, name: str, at: Any) -> Sources:
        return self.sources


MAKER = K.DefKey(MODULE, "make")
TO_PARAM = Sources((Way(End("parameter", MAKER, "tid")),))


@dataclass(frozen=True)
class PrintKey:
    site: Any
    logger: Any
    template: int = 0


@dataclass(frozen=True)
class PrintSite:
    key: PrintKey
    level: str = "INFO"
    template: Any = None
    premises: tuple[str, ...] = ()
    scope: Any = None


@dataclass(frozen=True)
class HK:
    template: Any
    in_prefix: bool
    index: int
    in_suffix: bool = False


def _placed(value: Any) -> tuple[P.Placed, HK]:
    template = E.Template("fstring", (E.Literal("done"),), None,
                          (E.Literal("<jediTaskID="), E.Hole(value), E.Literal("> ")))
    key = PrintKey(SITE, SITE)
    hole = HK(key, True, 0)
    return P.Placed(PrintSite(key), None, {hole: "7"}, 0, "as built", None, None, template, frozenset({hole})), hole


def _holds(classes: Classes, view: View | None = None, origin: Origin | None = None,
           callers: Callers | None = None, names: dict[str, int] | None = None) -> T.TieHolds:
    sites = type("S", (), {"callers_of": lambda self, key: callers or Callers(())})()
    return T.TieHolds(classes, view or View(), sites, origin or Origin(), [Table()],
                      names if names is not None else {"JediTaskSpec": 1})


def _reason(got: T.Held | T.NotHeld) -> str:
    assert isinstance(got, T.NotHeld), got
    return got.reason


def _attr(base: str, attr: str = "jediTaskID") -> E.Attribute:
    return E.Attribute(E.Name(base), attr)


def test_depth_0_holds_an_annotated_parameters_identity_attribute() -> None:
    placed, hole = _placed(_attr("task"))
    got = _holds(Classes({"task": _answer()})).explain(placed, hole, COLUMN)
    assert got == T.Held(0, HELD_PAIRS)
    assert _holds(Classes({"task": _answer()}))(placed, hole, COLUMN) == HELD_PAIRS


def test_depth_0_says_why_not() -> None:
    placed, hole = _placed(_attr("task"))
    pickle = K.DefKey(TASK_CLASS.module, "PickleJediTaskSpec")
    assert _holds(Classes({"task": _answer(pickle)})).explain(placed, hole, COLUMN) == T.NotHeld(
        0, T.ANOTHER_CLASS, "PickleJediTaskSpec")
    other, other_hole = _placed(_attr("task", "status"))
    assert _reason(_holds(Classes({"task": _answer()})).explain(other, other_hole, COLUMN)) == T.NOT_THE_COLUMN
    binds = ReadChange(K.DefKey(TASK_CLASS.module, "Sub"), "binds")
    assert _reason(_holds(Classes({"task": _answer()}, (binds,))).explain(placed, hole, COLUMN)) == T.READ_CHANGES
    hook = ReadChange(TASK_CLASS, "hook", "none-as-NULL")
    assert isinstance(_holds(Classes({"task": _answer()}, (hook,))).explain(placed, hole, COLUMN), T.Held)
    assert _reason(_holds(Classes({"task": _answer()}), names={"JediTaskSpec": 2}).explain(placed, hole, COLUMN)) \
        == T.NOT_UNIQUE
    assert _reason(_holds(Classes({})).explain(*_placed(E.Constant(1, "int")), COLUMN)) == T.HOLE_FORM


def test_depth_1_holds_where_every_caller_hands_an_identity_attribute() -> None:
    placed, hole = _placed(E.Name("tid"))
    one, two = K.Span(MODULE, 10, 0, 10, 5), K.Span(MODULE, 20, 0, 20, 5)
    view = View({"c1": (Arg(one), _attr("spec")), "c2": (Arg(two), _attr("task"))})
    callers = Callers((Caller(Site("c1")), Caller(Site("c2"))), premises=("mcp-dated",))
    classes = Classes({"spec": _answer(premises=(("self-is-its-class", A), ("subclasses-in-corpus", A))),
                       "task": _answer()})
    holds = _holds(classes, view, Origin(TO_PARAM), callers)
    got = holds.explain(placed, hole, COLUMN)
    # class_of's pairs as given, then the callers' premise_facts key at None (R1536 1), each key once
    assert got == T.Held(1, (("self-is-its-class", A), ("subclasses-in-corpus", A), ("annotation-holds", A),
                             ("mcp-dated", None)))
    # the HoldsFn tie() reads gives the same pairs (3.15.96)
    assert holds(placed, hole, COLUMN) == got.premises


def test_a_hole_held_by_a_caller_list_rests_on_the_rules_the_list_does() -> None:
    """3.15.138: a call of the def's name that a closing rule closed is no caller, by that rule; one with no key
    withholds what rests on the tie, and one Python guarantees says nothing."""
    placed, hole = _placed(E.Name("tid"))
    span = K.Span(MODULE, 10, 0, 10, 5)
    rules = ("no_runtime_methods", "object_init_runs_nothing", "outside_calls_back_only_handed")
    callers = Callers((Caller(Site("c1")),), closed_by=rules)
    got = _holds(Classes({"task": _answer()}), View({"c1": (Arg(span), _attr("task"))}), Origin(TO_PARAM),
                 callers).explain(placed, hole, COLUMN)  # fmt: skip
    keyless = ("no_runtime_methods", None)
    assert got == T.Held(1, (*HELD_PAIRS, keyless, ("outside-calls-back-only-handed", A)))
    assert positive.stand(got.premises, None, {}).withheld == (("no_runtime_methods", positive.NO_VERDICT),)
    assert positive.stand([one for one in got.premises if one != keyless], None, {}).stands


def test_one_key_with_two_verdicts_raises() -> None:
    """R1536 2: an equal pair again is skipped; the same key with another verdict is never a silent first-wins."""
    import pytest

    assert T._union((("k", A),), (("k", A), ("j", None))) == (("k", A), ("j", None))
    with pytest.raises(T.VerdictConflict):
        T._union((("k", A),), (("k", None),))
    # planted through the real path: a callers list naming a class_of key at None
    placed, hole = _placed(E.Name("tid"))
    span = K.Span(MODULE, 10, 0, 10, 5)
    callers = Callers((Caller(Site("c1")),), premises=("annotation-holds",))
    holds = _holds(Classes({"task": _answer()}), View({"c1": (Arg(span), _attr("task"))}), Origin(TO_PARAM), callers)
    with pytest.raises(T.VerdictConflict):
        holds.explain(placed, hole, COLUMN)


def test_depth_1_says_why_not() -> None:
    placed, hole = _placed(E.Name("tid"))
    span = K.Span(MODULE, 10, 0, 10, 5)
    good = Classes({"task": _answer()})
    one = Callers((Caller(Site("c1")),))
    assert _reason(_holds(good, View({"c1": (Arg(span), _attr("task"))}), Origin(Sources((), ("stop",))), one).explain(
        placed, hole, COLUMN)) == T.WAYS
    assert _holds(good, View(), Origin(TO_PARAM), Callers((), complete=False, stops=("request",))).explain(
        placed, hole, COLUMN) == T.NotHeld(1, T.CALLERS_INCOMPLETE, "request")
    assert _reason(_holds(good, View(), Origin(TO_PARAM), Callers(())).explain(placed, hole, COLUMN)) == T.NO_CALLER
    assert _holds(good, View({"c1": (Arg(span, "default"), _attr("task"))}), Origin(TO_PARAM), one).explain(
        placed, hole, COLUMN) == T.NotHeld(1, T.ARGUMENT, "default")
    assert _holds(good, View({"c1": (Arg(span), E.Name("task"))}), Origin(TO_PARAM), one).explain(
        placed, hole, COLUMN) == T.NotHeld(1, T.ARGUMENT, "Name")
    not_a_class = Classes({"task": NotAClass("not-on-list", "a subscript")})
    assert _holds(not_a_class, View({"c1": (Arg(span), _attr("task"))}), Origin(TO_PARAM), one).explain(
        placed, hole, COLUMN) == T.NotHeld(1, T.NOT_A_CLASS + "not-on-list", "a subscript")
    # a hole x.a whose x is no class here: the callers must hand a bare y
    xa, xa_hole = _placed(_attr("tid"))
    classes = Classes({"tid": NotAClass("not-on-list"), "task": _answer()})
    assert _holds(classes, View({"c1": (Arg(span), E.Name("task"))}), Origin(TO_PARAM), one).explain(
        xa, xa_hole, COLUMN) == T.Held(1, HELD_PAIRS)


def test_depth_1_names_only_the_views_own_refusal_of_a_callers_arguments() -> None:
    """R1239: arguments_at's ViewError is a named no; any other error is a fault and raises, never a reason."""
    import pytest

    placed, hole = _placed(E.Name("tid"))
    one = Callers((Caller(Site("c1")),))
    good = Classes({"task": _answer()})

    class Refuses(View):
        def arguments_at(self, site: Any, def_: Any, via: str = "instance", *, launched: bool = False) -> dict:
            raise ViewError("no call there")

    class Breaks(View):
        def arguments_at(self, site: Any, def_: Any, via: str = "instance", *, launched: bool = False) -> dict:
            raise KeyError("a fault")

    assert _holds(good, Refuses(), Origin(TO_PARAM), one).explain(placed, hole, COLUMN) == T.NotHeld(
        1, T.ARGUMENTS_UNREAD, "ViewError")
    with pytest.raises(KeyError):
        _holds(good, Breaks(), Origin(TO_PARAM), one).explain(placed, hole, COLUMN)


def test_tie_reads_the_premises_holds_gives() -> None:
    placed, hole = _placed(_attr("task"))
    rec = L.Record(L.Token("q0", 1, "records-r1.jsonl", 1), "m1", "f", "f", 0, "h", (), False, "formed",
                   datetime.datetime(2026, 12, 1), (), (), None)
    from bamboo.querier import laidrows as R

    laid = R.KeyValues({COLUMN: R.Laid(7, R.RowsToken(1, "rows.json", "/x"))})
    got = P.tie(rec, [placed], [COLUMN], laid, _holds(Classes({"task": _answer()})), key_premises=())
    assert got.tied and got.premises == HELD
    # class_of's verdicts reach the tie (3.15.96): neither key is a census key, both stand as "assumed"
    assert got.verdicts == HELD_PAIRS


PIN = {
    "pandajedi/__init__.py": "",
    "pandajedi/jedicore/__init__.py": "",
    "pandajedi/jedicore/JediTaskSpec.py": (
        "from typing import Any\n\n\nclass JediTaskSpec:\n    jediTaskID = None\n\n"
        "    def __getattribute__(self, name: str) -> Any:\n        ret = object.__getattribute__(self, name)\n"
        "        if ret is None:\n            return \"NULL\"\n        return ret\n"),
    "pandajedi/gen.py": (
        "from pandajedi.jedicore.JediTaskSpec import JediTaskSpec\n\n\n"
        "def generate(taskSpec: JediTaskSpec) -> None:\n    tag = taskSpec.jediTaskID\n    return tag\n"),
}


def test_depth_0_through_the_real_class_index_and_its_hook(tmp_path: Path) -> None:
    from bamboo.codemap.core.flowview import read_pin

    pin = tmp_path / "pin"
    for name, text in PIN.items():
        (pin / name).parent.mkdir(parents=True, exist_ok=True)
        (pin / name).write_text(text)
    distributions = [{"system": "panda", "distribution": "panda-server", "packages": ["pandajedi"]}]
    index = read_pin(pin, distributions)
    view = FlowView(index)
    module = next(m for m in (rec.span.module for rec in index.records.values()) if m.path == "pandajedi/gen.py")
    value = view.expr_of(K.Span(module, 5, 10, 5, 29))  # taskSpec.jediTaskID, its Name with the parameter binding
    assert isinstance(value, E.Attribute) and isinstance(value.value, E.Name)
    classes = ClassIndex(index, view, pin)
    names = {rec.name: 0 for rec in index.records.values() if rec.kind == "class"}
    for rec in index.records.values():
        if rec.kind == "class":
            names[rec.name] += 1
    placed, hole = _placed(value)
    holds = T.TieHolds(classes, view, type("S", (), {})(), Origin(), [Table()], names)
    got = holds.explain(placed, hole, COLUMN)
    # the annotation answers JediTaskSpec, and its __getattribute__ is the pinned none-as-NULL body: held at depth 0
    assert isinstance(got, T.Held) and got.depth == 0 and ("annotation-holds", A) in got.premises
    # 3.15.96: the tie through the real class_of and the map's real identity_unique_answer on the e6s jedi_tasks
    # TableRecord carries every key's producer verdict, so DRIVER's pairs (3.15.92) stand under 0.10.8 on assumed keys
    # alone; under 0.10.6 they withhold
    import json

    from bamboo.codemap.core.models import TableRecord
    from bamboo.codemap.panda.view import identity_unique_answer
    from bamboo.querier import laidrows as R
    from bamboo.querier import positive as POS

    fixture = json.loads((Path(__file__).parent / "fixtures" / "querier_wiring_e6s_tables.json").read_text())
    (tasks,) = [TableRecord.model_validate(t) for t in fixture["tables"] if t["name"] == "jedi_tasks"]
    line = L.Record(L.Token("q0", 1, "records-r1.jsonl", 1), "m1", "f", "f", 0, "h", (), False, "formed",
                    datetime.datetime(2026, 12, 1), (), (), None)
    laid = R.KeyValues({COLUMN: R.Laid(7, R.RowsToken(1, "rows.json", "/x"))})
    tie = P.tie(line, [placed], [COLUMN], laid, holds, key_premises=identity_unique_answer(tasks)[1])
    assert tie.tied and tie.premises[-1] == "schema-is-stamped-ddl"
    assert tie.verdicts == tuple((key, A) for key in tie.premises)
    pairs = tuple(tie.verdicts)
    assert POS.stand(pairs, None, {}, "0.10.8") == POS.Standing(True, tie.premises, (), ())
    assert not POS.stand(pairs, None, {}, "0.10.6").stands


def test_a_key_named_twice_by_one_holds_answer_is_kept_once() -> None:
    placed, hole = _placed(_attr("task"))
    rec = L.Record(L.Token("q0", 1, "records-r1.jsonl", 1), "m1", "f", "f", 0, "h", (), False, "formed",
                   datetime.datetime(2026, 12, 1), (), (), None)
    from bamboo.querier import laidrows as R

    laid = R.KeyValues({COLUMN: R.Laid(7, R.RowsToken(1, "rows.json", "/x"))})
    got = P.tie(rec, [placed], [COLUMN], laid, lambda pl, h, column: (("a", None), ("b", A), ("a", None)),
                key_premises=())
    assert got.premises == ("a", "b") and got.verdicts == (("b", A),)


DEPTH1 = '''\
class JediTaskSpec:
    jediTaskID = None


def make_one(tid):
    tag = f"<jediTaskID={tid}>"
    return tag


def make_two(tid):
    tag = f"<jediTaskID={tid}>"
    return tag


def good(taskSpec: JediTaskSpec):
    make_one(taskSpec.jediTaskID)
    make_two(taskSpec.jediTaskID)


def bad(x):
    make_two(x)
'''


def test_depth_1_through_the_real_origin_sites_arguments_and_class_index(tmp_path: Path) -> None:
    """R1235 1: the five seams depth 1 crosses -- ORIGIN's ways, Sites.callers_of's calls, arguments_at, expr_of and
    class_of on the Name expr_of builds -- on the real views over a pin written here."""
    from bamboo.codemap.core import calls as calls_mod
    from bamboo.codemap.core import view as V
    from bamboo.codemap.core.callsites import Builder
    from bamboo.querier.entry import Entry
    from bamboo.querier.origin import Origin as RealOrigin
    from tests.codemap_roots import FIXTURE, fixture_roots

    root = tmp_path / "pkg"
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(DEPTH1)
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": root}), {}))
    sites = V.Sites(Builder(calls, calls.index).build(), calls.index, unheld={})
    flow = FlowView(calls.index)
    origin = RealOrigin(Entry(flow, sites))
    classes = ClassIndex(calls.index, flow, tmp_path)
    module = K.Module(FIXTURE, "pkg/m.py")
    names: dict[str, int] = {}
    for rec in calls.index.records.values():
        if rec.kind == "class":
            names[rec.name] = names.get(rec.name, 0) + 1
    holds = T.TieHolds(classes, flow, sites, origin, [Table()], names)

    def hole_at(line: int) -> tuple[P.Placed, HK]:
        name_span = K.Span(module, line, 25, line, 28)  # tid inside f"<jediTaskID={tid}>"
        value = flow.expr_of(name_span)
        assert isinstance(value, E.Name) and value.id == "tid" and value.bindings  # a Name with its binding
        template = E.Template("fstring", (E.Literal("done"),), None,
                              (E.Literal("<jediTaskID="), E.Hole(value), E.Literal("> ")))
        key = PrintKey(SITE, K.SiteKey(name_span, "call"))  # the prefix hole is read at the maker statement
        hole = HK(key, True, 0)
        return P.Placed(PrintSite(key), None, {hole: "7"}, 0, "as built", None, None, template,
                        frozenset({hole})), hole

    one = holds.explain(*hole_at(6), COLUMN)
    assert isinstance(one, T.Held) and one.depth == 1 and ("annotation-holds", A) in one.premises, one
    two = holds.explain(*hole_at(11), COLUMN)
    assert two == T.NotHeld(1, T.ARGUMENT, "Name"), two  # bad() hands a bare x
