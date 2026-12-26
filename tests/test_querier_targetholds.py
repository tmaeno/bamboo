"""Rule (i) (bamboo.querier.targetholds; designs 3.15.123 and 3.15.126): a hole holds the row's identity for one target
only where it holds the very value the target takes the row by.  The FlowView is the map's, over a module made here."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from bamboo.codemap.core import calls
from bamboo.codemap.core import expr as E
from bamboo.codemap.core.keys import Module, SiteKey, Span
from bamboo.codemap.core.texts import HoleKey
from bamboo.codemap.core.view import FlowView
from bamboo.codemap.sql.keys import ColumnKey, TableKey
from bamboo.querier import place as P
from bamboo.querier import targetholds as T
from bamboo.querier.ran import MAY_BE_THIS_ROW, OTHER_ROW, THIS_ROW
from tests.codemap_roots import FIXTURE, fixture_roots

FILE = "pkg/m.py"
M = Module(FIXTURE, FILE)
COLUMN = ColumnKey(TableKey("things"), "id")
_SOURCE = """\
def plain(log, tid, other):
    mark = make(tid)
    log.info(tid)
    log.info(other)
    log.info(int(tid))
    record(tid)
    log.info(tid, "after")


def rebound(log, tid):
    log.info(tid, "first")
    tid = tid + 1
    log.info(tid, "second")
    record(tid)
    tid = None
    log.info(tid, "third")


def armed(log, tid, c):
    log.info(tid, "armed")
    if c:
        tid = 1
    record(tid)


def loop(log, rows):
    for tid in rows:
        log.info(tid, "turn")
        record(tid)


def late(log, rows, tid):
    while rows:
        log.info(tid, "late")
        record(tid)
        tid = rows.pop()


def between(log, rows, tid):
    while rows:
        log.info(tid, "top")
        if rows[0]:
            tid = rows.pop()
        record(tid)


def below(log, rows, tid):
    while rows:
        record(tid)
        if rows[0]:
            tid = rows.pop()
        log.info(tid, "bottom")


def past(log, rows):
    for tid in rows:
        log.info(tid, "in a turn")
    record(tid)


def before_the_end(log, rows):
    for tid in rows:
        record(tid)
    log.info(tid, "past the last")


def inner(log, rows, more):
    for tid in rows:
        for one in more:
            log.info(tid, "in the inner")
        record(tid)


def target_binds(log, rows):
    for one in rows:
        if one:
            tid = one
        else:
            tid = record(tid)
        log.info(tid, "after it")


def print_binds(log, rows):
    for one in rows:
        if one:
            tid = one
        else:
            tid = log.info(tid, "binds")
        record(tid)


def part_way(log, rows):
    for tid in rows:
        try:
            log.info(tid, "before it")
            tid, (one, two) = rows.pop()
        except ValueError:
            record(tid)


def walrus(log, rows, tid):
    while rows:
        if rows[0] and (tid := rows.pop()):
            pass
        log.info(tid, "walrus")
        record(tid)


def in_a_display(log, rows, tid):
    while rows:
        any((tid := one) for one in rows)
        log.info(tid, "display")
        record(tid)


def caught(log, rows):
    try:
        rows.pop()
    except KeyError as tid:
        log.info(tid, "caught")
        record(tid)


def matched(log, rows):
    match rows:
        case [tid]:
            log.info(tid, "matched")
            record(tid)


def attribute(log, spec, other):
    log.info(spec.tid)
    log.info(spec.name)
    log.info(other.tid)
    record(spec.tid)
"""


@pytest.fixture(scope="module")
def view(tmp_path_factory: Any) -> FlowView:
    root = tmp_path_factory.mktemp("fixture") / "pkg"
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(_SOURCE)
    return FlowView(calls.Calls(calls.Types(fixture_roots({"pkg": root}), {})).index)


def _call(view: FlowView, def_: str, marker: str, name: str) -> tuple[Any, Span]:
    """The first argument of the call at the first line of *def_* that holds *marker*, as an Expr, and its statement;
    *name* the argument's text there."""
    lines = _SOURCE.splitlines()
    first = next(n for n, text in enumerate(lines) if f"def {def_}(" in text)
    line = next(n for n, text in enumerate(lines[first:], first + 1) if marker in text)
    text = lines[line - 1]
    at = text.index("(" + name) + 1
    span = Span(M, line, at, line, at + len(name))
    return view.expr_of(span), view.statement_of(span)


@dataclass(frozen=True)
class Print:
    key: Any


@dataclass(frozen=True)
class Line:
    """A placed line whose one hole is *value*, read at *at*: in the message, or in the mark made there."""

    template: Any
    print: Print
    handed: Any = None


def _placed(value: Any, at: Span, prefix: bool = False, parameter: bool = False) -> Any:
    """*at*: where the hole is read, the print's place or, for a mark's, its maker's (the print then stands nowhere)."""
    hole, site = E.Hole(value), SiteKey(at, "call")
    template = E.Template("mark" if prefix else "fstring", () if prefix else (hole,), None, (hole,) if prefix else ())
    logger = 0 if parameter else site if prefix else None
    stands = SiteKey(Span(M, 1, 0, 1, 1), "call") if prefix else site
    return Line(template, Print(SimpleNamespace(site=stands, logger=logger)), site if parameter else None)


def _holds(view: FlowView, def_: str, marker: str, name: str, target: str = "record(", takes: Optional[str] = None,
           **more: Any) -> bool:  # fmt: skip
    """Whether the hole at *marker*, holding *name*, holds the value the call at *target* takes the row by."""
    takes = takes or "tid"
    value, at = _call(view, def_, marker, name)
    want, where = _call(view, def_, target, takes)
    held = T.value_of(want)
    assert held is not None
    holds = T.TargetHolds(view, where, held, only=True)
    got = holds(_placed(value, at, **more), HoleKey(None, bool(more.get("prefix")), 0, False), COLUMN)
    assert got in (None, ())
    return got == ()


def test_the_same_name_with_the_same_bindings_holds_before_and_after_the_target(view: FlowView) -> None:
    assert _holds(view, "plain", "log.info(tid)", "tid")
    assert _holds(view, "plain", '"after"', "tid")
    assert not _holds(view, "plain", "log.info(other)", "other")
    assert not _holds(view, "plain", "int(tid)", "int(tid)")  # another form of the value is not the value


def test_a_mark_is_read_where_its_logger_was_made(view: FlowView) -> None:
    assert _holds(view, "plain", "make(tid)", "tid", prefix=True)
    assert _holds(view, "plain", "make(tid)", "tid", prefix=True, parameter=True)  # the Logger a caller hands
    value, _ = _call(view, "plain", "log.info(tid)", "tid")
    _, elsewhere = _call(view, "loop", "log.info(tid", "tid")
    want, where = _call(view, "plain", "record(", "tid")
    held = T.value_of(want)
    assert held is not None
    line = _placed(value, elsewhere, prefix=True)  # made in another def: its name is that def's
    assert T.TargetHolds(view, where, held, only=True)(line, HoleKey(None, True, 0, False), COLUMN) is None


def test_a_name_bound_again_between_is_another_value(view: FlowView) -> None:
    assert not _holds(view, "rebound", '"first"', "tid")
    assert _holds(view, "rebound", '"second"', "tid")
    assert not _holds(view, "rebound", '"third"', "tid")
    assert not _holds(view, "armed", '"armed"', "tid")  # on one way only


def test_within_a_loop_one_turn_is_read(view: FlowView) -> None:
    assert _holds(view, "loop", '"turn"', "tid")
    assert _holds(view, "late", '"late"', "tid")  # bound at the turn's end, for the next


def test_the_same_bindings_do_not_do_where_one_runs_between(view: FlowView) -> None:
    """Both reads see the parameter and the binding of an earlier turn, and the binding runs between the two."""
    for def_, marker in (("between", '"top"'), ("below", '"bottom"')):
        value, _ = _call(view, def_, marker, "tid")
        want, _ = _call(view, def_, "record(", "tid")
        one, two = T.value_of(value), T.value_of(want)
        assert one is not None and one == two
        assert not _holds(view, def_, marker, "tid")


def test_past_a_loop_the_name_holds_its_last_turns_value_alone(view: FlowView) -> None:
    """3.15.141: one binding, the loop's own, is seen on both sides, and a line of an earlier turn names another row."""
    for def_, marker in (("past", '"in a turn"'), ("before_the_end", '"past the last"')):
        value, _ = _call(view, def_, marker, "tid")
        want, at = _call(view, def_, "record(", "tid")
        held = T.value_of(want)
        assert held is not None and T.value_of(value) == held and not _holds(view, def_, marker, "tid")
    assert _holds(view, "inner", '"in the inner"', "tid")  # one turn of the loop that binds it holds both


def test_a_statement_that_binds_the_name_itself_reads_another_value(view: FlowView) -> None:
    """Both reads see the two bindings, and what the one that binds reads is what the name held before."""
    for def_, marker in (("target_binds", '"after it"'), ("print_binds", '"binds"')):
        value, _ = _call(view, def_, marker, "tid")
        want, _ = _call(view, def_, "record(", "tid")
        held = T.value_of(want)
        assert held is not None and len(held.bindings) == 2 and T.value_of(value) == held
        assert not _holds(view, def_, marker, "tid")


def test_a_store_that_raises_after_the_name_is_bound_gives_another_value(view: FlowView) -> None:
    assert not _holds(view, "part_way", '"before it"', "tid")


def test_a_name_bound_at_no_statement_is_not_read(view: FlowView) -> None:
    """Where ``:=`` or ``except .. as`` runs the flow does not say, so whether it runs between is not known."""
    for def_, marker in (("walrus", '"walrus"'), ("in_a_display", '"display"'), ("caught", '"caught"')):
        value, _ = _call(view, def_, marker, "tid")
        want, _ = _call(view, def_, "record(", "tid")
        held = T.value_of(want)
        assert held is not None and T.value_of(value) == held
        assert any(view.statement_of(one.stmt) != one.stmt for one in held.bindings)
        assert not _holds(view, def_, marker, "tid")
    assert _holds(view, "matched", '"matched"', "tid")  # a ``case`` is bound by its ``match``, a statement


def test_the_value_is_the_same_only_at_a_statement_of_the_targets_def(view: FlowView) -> None:
    want, at = _call(view, "plain", "record(", "tid")
    held = T.value_of(want)
    assert held is not None
    holds = T.TargetHolds(view, view.statement_of(at), held, only=True)
    _value, other = _call(view, "loop", '"turn"', "tid")
    _value, mine = _call(view, "plain", '"after"', "tid")
    assert holds.same_at(view.statement_of(mine)) and not holds.same_at(view.statement_of(other))


def test_an_attribute_names_its_own_objects_and_never_surely(view: FlowView) -> None:
    """R1775: something the def runs in between may store it; that is not looked for, so the line only may name the
    row."""
    assert _holds(view, "attribute", "log.info(spec.tid)", "spec.tid", takes="spec.tid")
    assert not _holds(view, "attribute", "log.info(spec.name)", "spec.name", takes="spec.tid")
    assert not _holds(view, "attribute", "log.info(other.tid)", "other.tid", takes="spec.tid")
    for takes, sure in (("spec.tid", False), ("tid", True)):
        value, where = _call(view, "attribute" if "." in takes else "plain", "record(", takes)
        held = T.value_of(value)
        assert held is not None and T.TargetHolds(view, where, held, only=True).sure == sure
        assert not T.TargetHolds(view, where, held, only=False).sure  # it may take another row


# --- a print whose every line names the row (3.15.139) ---


def _record(view: FlowView, def_: str, *holes: tuple[str, str], prefix: Optional[str] = None) -> Any:
    """A PrintSite: its message's *holes*, each at the first line with its marker holding its name, and *prefix*: the
    marker of the call that made its logger, whose mark holds ``tid``."""
    read = [_call(view, def_, marker, name) for marker, name in holes]
    mark = None if prefix is None else _call(view, def_, prefix, "tid")
    template = E.Template("fstring", tuple(E.Hole(value) for value, _ in read), None,
                          () if mark is None else (E.Hole(mark[0]),))  # fmt: skip
    logger = None if mark is None else SiteKey(mark[1], "call")
    at = read[0][1] if read else _call(view, def_, "log.info(tid)", "tid")[1]
    return SimpleNamespace(key=SimpleNamespace(site=SiteKey(at, "call"), logger=logger), template=template)


def _named(view: FlowView, def_: str, prints: Any, takes: str = "tid", only: bool = True) -> bool:
    want, where = _call(view, def_, "record(", takes)
    held = T.value_of(want)
    assert held is not None
    return T.names_the_row(prints, T.TargetHolds(view, where, held, only=only), COLUMN)


def test_a_print_names_the_row_where_each_of_its_lines_holds_the_targets_own_value(view: FlowView) -> None:
    here, other = ("log.info(tid)", "tid"), ("log.info(other)", "other")
    assert _named(view, "plain", [_record(view, "plain", here)])
    assert _named(view, "plain", [_record(view, "plain", other, here)])  # in one of its holes
    assert _named(view, "plain", [_record(view, "plain", prefix="make(tid)")])  # in the logger's mark
    # another object's id, though it is of the row's class: a run on our row would print that one
    assert not _named(view, "plain", [_record(view, "plain", other)])
    # through another logger, or by another template, a line of the call names no row
    assert not _named(view, "plain", [_record(view, "plain", here), _record(view, "plain")])
    assert not _named(view, "plain", [])


def test_a_print_shows_the_value_in_its_holes_though_it_may_not_name_the_row_by_it(view: FlowView) -> None:
    """updateTask_JEDI: its tag holds the id of the object it is handed (3.15.143)."""
    want, where = _call(view, "attribute", "record(", "spec.tid")
    held = T.value_of(want)
    assert held is not None
    holds = T.TargetHolds(view, where, held, only=True)
    prints = [_record(view, "attribute", ("log.info(spec.name)", "spec.name"), ("log.info(spec.tid)", "spec.tid"))]
    assert T.shows_the_value(prints, holds, COLUMN) and not T.names_the_row(prints, holds, COLUMN)
    assert T.value_holes(prints[0], holds, COLUMN) == [prints[0].template.parts[1]]
    other = _record(view, "attribute", ("log.info(spec.name)", "spec.name"))
    assert not T.shows_the_value([*prints, other], holds, COLUMN) and not T.shows_the_value([], holds, COLUMN)
    # by the very hole of the template, of its message or of its logger's mark
    want, where = _call(view, "plain", "record(", "tid")
    value = T.value_of(want)
    assert value is not None
    mark = _record(view, "plain", ("log.info(other)", "other"), prefix="make(tid)")
    assert T.value_holes(mark, T.TargetHolds(view, where, value, only=True), COLUMN)[0] is mark.template.prefix[0]


def test_a_print_does_not_surely_name_the_row_where_the_value_may_be_another_by_then(view: FlowView) -> None:
    assert not _named(view, "rebound", [_record(view, "rebound", ('"first"', "tid"))])
    assert not _named(view, "between", [_record(view, "between", ('"top"', "tid"))])
    assert not _named(view, "attribute", [_record(view, "attribute", ("log.info(spec.tid)", "spec.tid"))], "spec.tid")
    # a target that may take a row by a constant too
    assert not _named(view, "plain", [_record(view, "plain", ("log.info(tid)", "tid"))], only=False)


def test_the_value_a_target_takes_its_row_by_is_the_one_name_under_its_binds(view: FlowView) -> None:
    def fills(*names: str, def_: str = "plain", why: tuple[str, ...] = (), rests: Any = ()) -> Any:
        spans = [_call(view, def_, "log.info(" + name if name != "tid" else "record(", name)[0] for name in names]
        return SimpleNamespace(whole=not why, premises=rests, fills=[SimpleNamespace(value=one) for one in spans])

    reading = SimpleNamespace(expr_of=lambda value: value)  # the fills hold what the view reads there
    want, _ = _call(view, "plain", "record(", "tid")
    tid = T.value_of(want)
    assert tid is not None
    filled: Any = lambda *binds: T.filled_by(reading, binds)  # type: ignore[arg-type]  # noqa: E731
    assert filled(((("a", "assumed"),), fills("tid", rests=(("b", "holds"),)))) == T.Filled(
        tid, True, (("a", "assumed"), ("b", "holds")))  # fmt: skip
    assert filled(((), fills("tid")), ((), fills("tid"))) == T.Filled(tid, True, ())  # two texts, one value
    assert filled(((), fills("tid")), ((), fills("other"))) is None  # and by two names
    assert filled(((), fills("tid", "tid"))) == T.Filled(tid, True, ())  # stored on two ways, one value (3.15.142)
    assert filled(((), fills("tid", "other"))) is None is filled(((), fills("int(tid)")))
    assert filled(((), fills("tid", why=("not whole",)))) is None is filled(((), None))
    assert filled() is None
    constant = SimpleNamespace(whole=True, premises=(), fills=[SimpleNamespace(value=want),
                                                               SimpleNamespace(value=E.Constant(None, "NoneType"))])
    assert filled(((), constant)) == T.Filled(tid, False, ())


def test_a_form_that_is_no_name_is_no_value() -> None:
    for expr in (E.Constant(1, "int"), E.Name("free"), E.Attribute(E.Constant(1, "int"), "a"), None):
        assert T.value_of(expr) is None


def test_a_line_another_print_may_have_written_may_be_the_rows(view: FlowView) -> None:
    value, at = _call(view, "plain", "log.info(tid)", "tid")
    want, where = _call(view, "plain", "record(", "tid")
    held = T.value_of(want)
    assert held is not None
    holds, hole = T.TargetHolds(view, where, held, only=True), HoleKey(None, False, 0, False)
    relay, elsewhere = _call(view, "loop", "log.info(tid", "tid")

    def line(value: Any, at: Span, text: str = "7") -> Any:
        made = _placed(value, at)
        return P.Placed(made.print, None, {hole: text}, 0, "as built", None, None, made.template, frozenset({hole}),
                        ("a-premise",))  # fmt: skip

    laid = SimpleNamespace(value=lambda column: SimpleNamespace(value=7) if column == COLUMN else None)
    rec: Any = SimpleNamespace(token=None)

    def said(*placed: Any) -> str:
        own = {SiteKey(at, "call")}
        row, tie = T.row_said(rec, placed, own, [COLUMN], laid, holds, narrowed=(), key_premises=())
        assert tie.tied == (row in (THIS_ROW, MAY_BE_THIS_ROW)) and "a-premise" in tie.premises
        return row

    mine, other = line(value, at), line(relay, elsewhere)
    assert said(mine) == THIS_ROW
    assert said(mine, other) == said(other, mine) == MAY_BE_THIS_ROW
    assert said(other) == P.NOT_COVERED  # none of the target's own prints
    after = _call(view, "plain", '"after"', "tid")
    assert said(line(*after), other) == P.NOT_COVERED  # names the value, and is no print looked for
    assert said(line(value, at, "8")) == said(line(value, at, "8"), other) == P.NOT_COVERED  # another row's id
    want, where = _call(view, "attribute", "record(", "spec.tid")
    value, at = _call(view, "attribute", "log.info(spec.tid)", "spec.tid")
    held = T.value_of(want)
    assert held is not None
    holds = T.TargetHolds(view, where, held, only=True)
    assert said(line(value, at)) == MAY_BE_THIS_ROW  # every print names it, and x.a is never sure


TAKEN = (("the bind's fill", "holds"), ("the key", None))


@dataclass(frozen=True)
class OwnLine:
    """A line of the target's own print, of the given texts in its hole, one for each placement.  *beside*: the text of a
    second hole, which holds another value; *another*: one placement more, which shows that value alone."""

    view: FlowView

    def said(self, *texts: str, mine: Any = 7, cut: bool = False, sure: bool = True, columns: int = 1,
             name: str = "tid", sole: bool = True, beside: Optional[str] = None, another: bool = False
             ) -> Optional[tuple[str, P.Tie]]:  # fmt: skip
        want, where = _call(self.view, "plain", "record(", "tid")
        held = T.value_of(want)
        assert held is not None
        holds, hole = T.TargetHolds(self.view, where, held, only=sure), HoleKey(None, False, 0, False)
        made, other = (_placed(*_call(self.view, "plain", f"log.info({one})", one)) for one in (name, "other"))
        two, next_ = E.Template("fstring", (*made.template.parts, *other.template.parts), None, ()), HoleKey(None, False, 1, False)

        def placed(text: str, print_: Any = made, template: Any = None) -> Any:
            shown = {hole: text} if beside is None else {next_: beside, hole: text}
            template = template or (made.template if beside is None else two)
            return P.Placed(print_.print, None, shown, 0, "as built", None, None, template,
                            frozenset(shown if sole else ()), ("the file",), (("the file", "holds"),))  # fmt: skip

        found = [*map(placed, texts), *([placed(texts[0], other, other.template)] if another else [])]
        laid = SimpleNamespace(value=lambda column: None if mine is None else SimpleNamespace(value=mine))
        rec: Any = SimpleNamespace(token=None, cut=cut)
        return T.row_taken(rec, found, [COLUMN] * columns, laid, holds, taken=TAKEN, narrowed=(("narrowed", "holds"),),
                           key_premises=(("one row", "assumed"),))  # fmt: skip


def test_a_line_is_of_the_row_whose_id_the_target_takes_it_by(view: FlowView) -> None:
    line = OwnLine(view)
    for text, row in (("7", THIS_ROW), ("8", OTHER_ROW), ("8" * 5000, OTHER_ROW)):
        got = line.said(text)
        assert got is not None and got[0] == row and got[1].tied
        # the target's taking its row by the value, where the line stands, what else it might be, and the row's key
        assert dict(P.pairs_of(got[1])) == {**dict(TAKEN), "the file": "holds", "narrowed": "holds", "one row": "assumed"}
    both = line.said("8", "8")
    assert both is not None and both[0] == OTHER_ROW
    # by the value's own hole, whatever another holds
    for text, row in (("7", THIS_ROW), ("8", OTHER_ROW)):
        beside = line.said(text, beside="7" if text == "8" else "8")
        assert beside is not None and beside[0] == row


def test_a_line_that_does_not_surely_name_one_row_is_of_none(view: FlowView) -> None:
    line = OwnLine(view)
    for text in ("17", "70", "None", "", "08", "8.0", " 8", "-8", "\u0668", "'8'"):
        assert line.said(text) is None, text
    assert line.said("7", "8") is None is line.said()
    assert line.said("7", another=True) is None is line.said("8", another=True)  # it may stand where the value is not shown
    # cut, a line may name this row whole, and not another
    whole, part = line.said("7", cut=True), line.said("8", cut=True)
    assert whole is not None and whole[0] == THIS_ROW and part is None
    for kept in ("7", "8"):
        assert line.said(kept, sure=False) is None is line.said(kept, columns=2)
        assert line.said(kept, name="other") is None is line.said(kept, sole=False)
        assert line.said(kept, mine=None) is None is line.said(kept, mine=True)
    by_text = line.said("7", mine="7")  # an id of letters has no form by which another is told
    assert by_text is not None and by_text[0] == THIS_ROW and line.said("8", mine="7") is None
