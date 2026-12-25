"""The ways that a def's own flags allow (bamboo.codemap.core.flagways; must_pass's flags, the querier's 3.15.142)."""

import ast
import textwrap
from typing import Optional

import pytest

from bamboo.codemap.core.corpus import read_modules
from bamboo.codemap.core.flowview import END, FlowView, StmtKey, ViewError
from bamboo.codemap.core.keys import ArmKey, Module, Span
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")


def _view(body: str, head: str = "def f(c, xs, x=None):") -> tuple[FlowView, dict[str, StmtKey]]:
    """A def with *body* and each statement of it by the word that begins a line: ``start()``, ``mark()``, ``to()``."""
    text = f"{head}\n" + textwrap.indent(textwrap.dedent(body), "    ")
    view = FlowView(read_modules([(M, text.encode())]))
    found: dict[str, StmtKey] = {}
    for key in _statements(view):
        found.setdefault(text.splitlines()[key.line - 1].strip(), key)
    return view, found


def _statements(view: FlowView) -> list[Span]:
    return [Span(M, one.lineno, one.col_offset, one.end_lineno or 0, one.end_col_offset or 0)
            for one in ast.walk(view.index.trees[M]) if isinstance(one, ast.stmt)]  # fmt: skip


def _asks(body: str, head: str = "def f(c, xs, x=None):", start: Optional[str] = "start()", flags: bool = True) -> bool:
    """Whether every way from ``start()``, or from the def's entry, to ``to()`` passes ``mark()``."""
    view, at = _view(body, head)
    return view.must_pass([at["mark()"]], at["to()"], start=at[start] if start is not None else None, flags=flags)


#: updateTask_JEDI's statusUpdated: the write stands between, and the recorder under the flag.
UPDATED = "x = False\nif c:\n    start()\n    x = True\nrun()\nif {test}:\n    mark()\nto()\n"
#: getTasksToExecCommand_JEDI's toSkip: the lock's handler sets it, and the write stands under its denial.
SKIP = "x = False\ntry:\n    lock()\n    mark()\nexcept Exception:\n    x = True\nif {test}:\n    to()\n"


@pytest.mark.parametrize("test", ["x", "x is True", "x is not False", "not not x", "x == True", "x or c", "x and True"])
def test_a_test_goes_by_the_constant_the_way_gave(test: str) -> None:
    body = UPDATED.format(test=test)
    assert _asks(body) and not _asks(body, flags=False)


@pytest.mark.parametrize("test", ["not x", "x is False", "not x and c", "x == False", "c and not x"])
def test_a_handler_s_flag_shuts_the_way_below(test: str) -> None:
    body = SKIP.format(test=test)
    assert _asks(body, start=None) and not _asks(body, start=None, flags=False)


def _updated(run: str = "run()", test: str = "x", after: str = "") -> str:
    return UPDATED.format(test=test).replace("run()", run) + after


@pytest.mark.parametrize("body", [
    # the constants do not decide the test, or another side leads there
    _updated(test="x and c"), _updated(test="c"), _updated(test="not x"), _updated(test="x == c"),
    _updated(test="g(x)"), SKIP.format(test="c or not x"), SKIP.format(test="x"),
    # the name was given something else on the way, or something nobody knows
    _updated("x = False"), _updated("x = c"), _updated("if c:\n    x = None"), _updated("x += 1"),
    _updated("x: bool = c"), _updated("for x in xs:\n    pass"), _updated("import x"), _updated("import x.y"),
    _updated("try:\n    run()\nexcept Exception as x:\n    pass"), _updated("def x():\n    pass"), _updated("x: bool"),
    # a name bound in a way that is not read, anywhere in the def; or one that another may bind
    _updated("if c:\n    x, y = c"), _updated().replace("x = True", "x = c[0] = True"), "global x\n" + _updated(),
    _updated(after="with c as x:\n    pass\n"), _updated(after="g(x := c)\n"), _updated(after="del x\n"),
    _updated(after="[x] = c\n"), _updated(after="def g():\n    nonlocal x\n    x = False\n"),
    _updated(after="match c:\n    case {'a': 1, **x}:\n        pass\n"),
    _updated(after="match c:\n    case [1, *x]:\n        pass\n"),
    _updated(after="match c:\n    case x:\n        pass\n"),
])  # fmt: skip
def test_a_way_stays_where_no_constant_shuts_it(body: str) -> None:
    assert not _asks(body, start="start()" if "start()" in body else None)


def test_a_parameter_and_a_name_not_yet_bound_hold_nothing_known() -> None:
    assert not _asks("start()\nif x:\n    mark()\nto()\n")
    assert not _asks("if c:\n    x = True\nstart()\nif x:\n    mark()\nto()\n")
    assert _asks("x = True\nif c:\n    run()\nstart()\nif x:\n    mark()\nto()\n")  # given before the start


def test_a_raise_leaves_with_the_value_from_before_its_statement() -> None:
    body = ("start()\nx = False\ntry:\n    x = {value}\n    run()\n    x = False\n"
            "except Exception:\n    if {test}:\n        mark()\n    to()\n")  # fmt: skip
    assert _asks(body.format(value="True", test="x"))  # run() alone may raise into it, and x is True there
    assert not _asks(body.format(value="g()", test="x"))  # g() may raise, x still False
    assert not _asks(body.format(value="True", test="not x"))
    loop = ("start()\nx = False\nfor one in xs:\n    try:\n        run()\n    except Exception:\n        x = True\n"
            "        break\nif x:\n    mark()\nto()\n")  # fmt: skip
    assert not _asks(loop)
    assert _asks(loop.replace("to()", "if x:\n    to()"))


def test_a_loop_is_walked_turn_by_turn() -> None:
    """The constant of the turn before stands at the next turn's test."""
    body = "x = False\nstart()\nfor one in xs:\n    if x:\n        to()\n    mark()\n    x = True\n"
    assert _asks(body) and not _asks(body, flags=False)
    assert not _asks(body.replace("    mark()\n    x = True\n", "    x = True\n    if c:\n        mark()\n"))
    turned = "start()\nx = True\nwhile x:\n    mark()\n    x = False\nto()\n"
    assert _asks(turned) and not _asks(turned, flags=False)
    assert not _asks(turned.replace("x = True", "x = c"))
    # out of the while only by its test, and into its else; a break leaves with what it had
    assert _asks("start()\nx = True\nwhile x:\n    if c:\n        x = False\n        mark()\nelse:\n    to()\n")
    assert not _asks("start()\nx = True\nwhile x:\n    if c:\n        break\n    x = False\n    mark()\nto()\n")
    left = ("start()\nx = 1\nwhile True:\n    if x == 2:\n        break\n    if c:\n        x = 2\n        mark()\n"
            "to()\n")  # fmt: skip
    assert _asks(left) and not _asks(left.replace("x == 2", "x"))


def test_each_constant_is_itself() -> None:
    body = "start()\nx = {one}\nif c:\n    x = {two}\nif x == {asked}:\n    mark()\nto()\n"
    assert not _asks(body.format(one="'a'", two="'b'", asked="'a'"))
    assert _asks(body.format(one="'a'", two="'a'", asked="'a'"))
    many = "start()\nx = 0\n" + "".join(f"if c == {n}:\n    x = {n}\n" for n in range(1, 9))
    assert _asks(many + "if x < 9:\n    mark()\nto()\n") and not _asks(many + "if x < 8:\n    mark()\nto()\n")


def test_two_names_stand_together() -> None:
    """Whichever way c goes, one of the two is set."""
    body = "x = y = False\nstart()\nif c:\n    x = True\nelse:\n    y = True\nif {test}:\n    mark()\nto()\n"
    assert _asks(body.format(test="x or y"))
    assert not _asks(body.format(test="x and y")) and not _asks(body.format(test="x"))
    assert _asks("x = y = False\nstart()\nif c:\n    x = y = True\nif x:\n    mark()\nif y:\n    to()\n")


def test_the_names_whose_tests_stand_around_the_places_come_first_and_the_rest_is_not_read() -> None:
    names = [f"n{at}" for at in range(12)]
    before = "".join(f"{one} = False\nif c:\n    {one} = True\n" for one in names)
    tested = "".join(f"if {one}:\n    run()\n" for one in names)
    body = before + tested + SKIP.format(test="not x")
    assert _asks(body, start=None)  # past 256 combinations the far ones are left out, not x
    first = before.replace("n0 = False\nif c:\n    n0 = True\n", "start()\nn0 = True\n")
    others = tested.replace("if n0:\n    run()\n", "")
    assert _asks(first + others + "if n0:\n    mark()\n" + others + "to()\n")  # around mark()


def test_a_name_is_read_once_and_up_to_the_last_combination_that_fits() -> None:
    def set_and_tested(count: int) -> str:
        names = [f"n{at}" for at in range(count)]
        given = "".join(f"{one} = True\n" for one in names)
        return f"start()\n{given}if {' and '.join(names)}:\n    mark()\nto()\n"

    assert _asks(set_and_tested(8)) and not _asks(set_and_tested(9))  # 256 combinations, and 512
    often = "z = 0\n" + "if z:\n    run()\n" * 9  # a name tested nine times before the one that is needed
    assert _asks("start()\nx = True\ny = False\n" + often + "if x:\n    y = True\nif y:\n    mark()\nto()\n")


def test_an_annotation_alone_says_no_more_of_its_name() -> None:
    assert _asks("x: bool\n" + UPDATED.format(test="x"))


def test_the_flags_go_with_the_arms_the_end_and_what_is_entered() -> None:
    view, at = _view(UPDATED.format(test="x and c").replace("to()", "last()"))
    mark, start, test = at["mark()"], at["start()"], at["if x and c:"]
    went = [ArmKey(test, "body")]
    assert not view.must_pass([mark], at["last()"], start=start, flags=True)
    plain, by = _view(UPDATED.format(test="x"))
    assert not plain.must_pass([by["mark()"]], by["to()"], start=by["start()"])  # read only where asked for
    assert view.must_pass([mark], at["last()"], start=start, flags=True, taken=went)
    assert not view.must_pass([mark], END, region=_def(view), start=start, flags=True)
    assert view.must_pass([mark, at["run()"]], END, region=_def(view), start=start, flags=True)
    view, at = _view("x = False\ntry:\n    start()\n    x = True\n    if x:\n        mark()\n    run()\n"
                     "except Exception:\n    if x:\n        to()\n")  # fmt: skip
    assert not view.must_pass([at["mark()"]], at["to()"], start=at["start()"], flags=True)  # by mark()'s own raise
    assert view.must_pass([at["mark()"]], at["to()"], start=at["start()"], flags=True, entered=True)


def test_where_no_way_goes_nothing_is_passed_on_every_way() -> None:
    assert not _asks("start()\nx = False\nif x:\n    mark()\n    to()\n")
    assert _asks("start()\nx = False\nif x:\n    run()\nmark()\nif not x:\n    pass\nto()\n")


def test_a_module_s_name_is_anyone_s() -> None:
    text = "x = False\nstart()\nx = True\nif x:\n    mark()\nto()\n"
    view = FlowView(read_modules([(M, text.encode())]))
    at = {text.splitlines()[key.line - 1].strip(): key for key in _statements(view)}
    assert not view.must_pass([at["mark()"]], at["to()"], start=at["start()"], flags=True)


def _def(view: FlowView):  # type: ignore[no-untyped-def]
    return next(key for key in view.index.records if key.qualname == "f")


# --- where the ways start: at a try, at a handler, at a loop ---

#: The exception of ``run()`` goes to the handler, {first} its first statement, and below it to ``to()`` or not.
TAKEN = "ok = True\ntry:\n    ok = False\n    run()\nexcept Exception{name}:\n    {first}\n"


def _from_handler(body: str, flags: bool = True, index: int = 0) -> tuple[bool, bool]:
    """From the first try's handler: whether every way to ``to()`` passes ``mark()``, and whether none comes there."""
    view, at = _view(body)
    start, to = ArmKey(at["try:"], "handler", index), at["to()"]
    return (view.must_pass([at["mark()"]] if "mark()" in at else [], to, start=start, flags=flags),
            view.cannot_pass([to], to, start=start, to_ran=True))  # fmt: skip


@pytest.mark.parametrize("name", ["", " as e"])
def test_the_ways_of_an_exception_start_at_its_handler_and_its_first_statement_counts(name: str) -> None:
    def body(first: str, below: str = "") -> str:
        return TAKEN.format(name=name, first=first) + below

    for flags in (False, True):
        assert _from_handler(body("mark()", "to()\n"), flags=flags) == (True, False)
    assert _from_handler(body("to()")) == (False, False)
    assert _from_handler(body("log()", "to()\n")) == (False, False)
    assert _from_handler(body("mark()\n    to()")) == (True, False)
    assert _from_handler(body("try:\n        mark()\n    finally:\n        log()", "to()\n"))[0]
    # past the handler's end too, where Python has deleted its name
    past = body("log()", "if c:\n    mark()\nto()\n")
    assert _from_handler(past) == (False, False)
    view, at = _view(past)
    assert not view.cannot_pass([at["mark()"]], at["to()"], start=ArmKey(at["try:"], "handler", 0))


def test_the_flags_go_into_a_handler_as_they_stood_where_each_statement_raised() -> None:
    below = "if ok:\n    to()\nelse:\n    mark()\n"
    assert not _from_handler(TAKEN.format(name="", first="log()") + below)[1]  # by the branches alone it comes to to()
    for ways, body in ((False, TAKEN), (True, TAKEN.replace("    ok = False\n    run()", "    run()\n    ok = False")),
                       (True, TAKEN.replace("    ok = False\n", "    other()\n    ok = False\n"))):  # fmt: skip
        view, at = _view(body.format(name="", first="log()") + below + "last()\n")
        start, to = ArmKey(at["try:"], "handler", 0), at["to()"]
        assert view.must_pass([to], to, start=start, to_ran=True, flags=True) is ways


def test_each_handler_starts_its_own_ways_and_an_arm_that_is_none_is_refused() -> None:
    body = "try:\n    run()\nexcept KeyError:\n    mark()\nexcept Exception:\n    log()\nto()\n"
    assert _from_handler(body) == (True, False) and _from_handler(body, index=1) == (False, False)
    view, at = _view(body)
    for arm in (ArmKey(at["try:"], "handler", 2), ArmKey(at["try:"], "body")):
        with pytest.raises(ViewError):
            view.must_pass([at["mark()"]], at["to()"], start=arm)
        with pytest.raises(ViewError):
            view.cannot_pass([at["mark()"]], at["to()"], start=arm)


@pytest.mark.parametrize("end", ["except Exception:\n    log()\n", "finally:\n    log()\n",
                                 "except Exception:\n    log()\nelse:\n    pass\nfinally:\n    pass\n"])  # fmt: skip
def test_a_try_is_passed_at_its_header_as_any_statement(end: str) -> None:
    view, at = _view(f"start()\ntry:\n    run()\n{end}to()\n")
    head, to = at["try:"], at["to()"]
    for flags in (False, True):
        assert view.must_pass([head], to, start=at["start()"], flags=flags)
        assert view.must_pass([at["run()"]], to, start=head, flags=flags, entered=True)
        assert not view.must_pass([at["start()"]], to, start=head, flags=flags)
    assert not view.cannot_pass([to], to, start=head, to_ran=True)
    assert not view.cannot_pass([at["run()"]], to, start=head)
    assert not view.cannot_pass([head], to, start=at["start()"])


def test_what_a_try_binds_is_bound_after_its_start() -> None:
    view, at = _view("x = 0\ntry:\n    x = 1\n    run()\nexcept Exception as x:\n    start()\nto()\n")
    bound = view.bound_between(_def(view), "x", at["try:"], at["to()"])
    assert [one.stmt.line for one in bound] == [4]  # not the except's name, which its handler's end deletes
    bound = view.bound_between(_def(view), "x", at["try:"], at["start()"])
    assert [one.stmt.line for one in bound] == [4, 6]  # run() raised, once x was 1


def test_a_way_from_a_loop_goes_round_it_and_a_region_is_one_turn() -> None:
    view, at = _view("while c:\n    if x:\n        mark()\n        continue\n    run()\nto()\n")
    loop = at["while c:"]
    assert not view.cannot_pass([at["mark()"]], at["to()"], start=loop)  # round, and out
    assert not view.cannot_pass([at["mark()"]], at["run()"], start=loop)
    assert view.cannot_pass([at["mark()"]], at["run()"], region=loop)  # in one turn it is not


def test_a_for_is_passed_again_at_each_turn_s_head() -> None:
    view, at = _view("for x in xs:\n    start()\n    to()\nlast()\n")
    head = at["for x in xs:"]
    assert not view.cannot_pass([head], at["to()"], start=at["start()"])  # the next turn binds x anew
    assert view.cannot_pass([head], at["to()"], region=head)  # in one turn it is the start
    assert view.cannot_pass([head], at["last()"], start=at["last()"])
    # as *to* it is where the loop begins: its next turn is its first statement's
    assert view.cannot_pass([head], head, start=at["to()"], to_ran=True)
    assert not view.cannot_pass([at["start()"]], at["start()"], start=at["to()"], to_ran=True)
