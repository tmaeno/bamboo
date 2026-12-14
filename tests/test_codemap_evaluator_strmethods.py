"""Point's str methods and known-sequence subscript (M1 step 2, R464): split / strip / lstrip / rstrip on a known str
with known arguments, and a known list / tuple read by a known int, as Python gives them -- checked against Python's
own results on a grid (the oracle is Python, not Point), with the raising cases unknown (their rule raised:
test_codemap_evaluator_raised, R469)."""

from __future__ import annotations

import ast
import itertools

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.evaluator import NOT_KNOWN, UNKNOWN, Env, Known, evaluate
from bamboo.codemap.core.evaluator.run import EnvKey
from bamboo.codemap.core.keys import Binding, Module, Span
from tests.codemap_roots import FIXTURE

_MODULE = Module(FIXTURE, "pkg/m.py")
_BOUND = Binding(Span(_MODULE, 1, 0, 9, 0), "s")


class _Values(Env):
    """An Env holding the value of `s` (one parameter binding); no call is run."""

    def __init__(self, value: object) -> None:
        self.held = Known(value, "token:s")

    def value(self, key: EnvKey) -> object:
        return self.held if key == _BOUND else NOT_KNOWN

    def call(self, name: str):  # type: ignore[no-untyped-def]
        return None


def _x(text: str) -> E.Expr:
    builder = E.Builder(
        lambda node: None, lambda node: (_BOUND,) if node.id == "s" else (), lambda node: Binding(_BOUND.stmt, "w")
    )
    return builder.build(ast.parse(text, mode="eval").body)


def _point(text: str, value: object) -> object:
    return evaluate(_x(text), _Values(value)).value


_STRINGS = ["", " ", "a b", "  a  b  ", "a.b.c", ".a..b.", " /* DBProxy.getConfigValue */", "\u00fcn\u00ef c\u00f6d\u00e9",
            "a\tb\nc", "...", "a..b"]  # fmt: skip
_SEPS = [None, " ", ".", "..", "/*"]
_MAXSPLITS = [None, -1, 0, 1]
_CHARS = [None, " ", " ."]


def _args(*given: object) -> tuple[str, tuple[object, ...]]:
    """The call's argument text and the values Python is handed: trailing Nones left out as not given."""
    values = list(given)
    while values and values[-1] is None:
        values.pop()
    return ", ".join(repr(one) for one in values), tuple(values)


def test_split_and_its_items_are_pythons_own_on_the_grid():
    """R464 2: s.split(sep, maxsplit) and its items by every index from -4 to 3, against Python's: equal where Python
    gives a value, unknown where it raises IndexError."""
    checked = 0
    for text, sep, maxsplit in itertools.product(_STRINGS, _SEPS, _MAXSPLITS):
        if sep is None and maxsplit is not None:
            spelled, handed = f"None, {maxsplit}", (None, maxsplit)
        else:
            spelled, handed = _args(sep, maxsplit)
        expected = text.split(*handed)
        assert _point(f"s.split({spelled})", text) == expected, (text, spelled)
        for index in range(-4, 4):
            got = _point(f"s.split({spelled})[{index}]", text)
            try:
                assert got == expected[index], (text, spelled, index)
            except IndexError:
                assert got is UNKNOWN, (text, spelled, index)
            checked += 1
    assert checked > 1500


def test_strip_and_its_siblings_are_pythons_own_on_the_grid():
    for text, chars, method in itertools.product(_STRINGS, _CHARS, ("strip", "lstrip", "rstrip")):
        spelled, handed = _args(chars)
        assert _point(f"s.{method}({spelled})", text) == getattr(text, method)(*handed), (text, method, chars)


def test_the_comment_a_tagged_logger_is_handed_gives_its_method_name():
    """The use that asks for it (create_tagged_logger's body on the caller's constant comment)."""
    assert _point('s.split(" ")[-2].split(".")[-1]', " /* DBProxy.getConfigValue */") == "getConfigValue"


def test_where_python_raises_or_an_argument_is_not_known_there_is_no_value():
    """R464 1: split("") raises ValueError, an index out of range IndexError -- unknown; a keyword, an argument not
    known, a receiver not a str, a bool index, a maxsplit not an int: unknown."""
    assert _point('s.split("")', "a b") is UNKNOWN
    assert _point("s.split()[9]", "a b") is UNKNOWN
    assert _point('s.split(sep=" ")', "a b") is UNKNOWN
    assert _point("s.split(y)", "a b") is UNKNOWN
    assert _point("s.strip()", 3) is UNKNOWN
    assert _point('s.split(" ", "1")', "a b") is UNKNOWN
    assert _point("s.split()[True]", "a b") is UNKNOWN
    assert _point("s.split(' ', 1, 2)", "a b") is UNKNOWN


def test_a_known_list_or_tuple_is_read_by_a_known_int_and_nothing_else_is():
    assert _point("('a', 'b')[-1]", None) == "b" and _point("['x', 'y'][0]", None) == "x"
    assert _point("('a', 'b')[2]", None) is UNKNOWN
    assert _point("('a', 'b')[s]", None) is UNKNOWN  # an index not known
    assert _point("'ab'[0]", None) is UNKNOWN  # a str is not read by index: not in R464's list
