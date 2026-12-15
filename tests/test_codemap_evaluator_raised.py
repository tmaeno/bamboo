"""Point's errors of the code read and the forms it declines (spec 7.6's promise, decision 9; the auditor's R469,
R470, R471; the querier's gaps A and B).

- Where Python raises on the known values -- an error Point meets running the form it reads, a known argument of
  another kind, a list affix, an operator, sign or subscript Python refuses -- the value is unknown with rule raised
  and the error's type; the type is Python's own (each text is run by Python too, the oracle).
- Only a certain error is raised: past a pending pair of a comparison chain, or in an ``and`` / ``or`` operand past
  one unknown or deciding (read by truth), Python may not reach it -- not-known, named "raises if reached".
- A form Point does not compute on known values keeps rule not-known and is named in the shape ("declined: ...");
  Python is run on such a form only to learn whether it raises, never where its result could be unbounded.
- An operand not known still names the missing binding.  No value moves: only Reasons change.
"""

from __future__ import annotations

import ast
import re

import pytest

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.evaluator import (
    NOT_KNOWN,
    UNKNOWN,
    Env,
    Known,
    Shape,
    evaluate,
    truth,
)
from bamboo.codemap.core.evaluator import run as R
from bamboo.codemap.core.evaluator.run import EnvKey
from bamboo.codemap.core.keys import Binding, Module, Span
from tests.codemap_roots import FIXTURE

_MODULE = Module(FIXTURE, "pkg/m.py")
_DEF = Span(_MODULE, 1, 0, 9, 0)
#: `u` is reached by two bindings (an if / else above the read).
_U = (Binding(Span(_MODULE, 2, 0, 2, 1), "u"), Binding(Span(_MODULE, 3, 0, 3, 1), "u"))


def _boom(*args: object) -> object:
    return 1 // 0


class _Values(Env):
    """An Env holding values by name (each name's parameter binding; `u` by its two bindings), and pure calls."""

    def __init__(self, values: dict[str, object] | None = None, calls: dict[str, object] | None = None) -> None:
        self.values: dict[object, Known] = {}
        for name, value in (values or {}).items():
            if name == "u":
                assert isinstance(value, tuple)
                self.values.update({bound: Known(one, "token:u") for bound, one in zip(_U, value, strict=True)})
            elif value is not NOT_KNOWN:
                self.values[Binding(_DEF, name)] = Known(value, f"token:{name}")
        self.calls = {"boom": _boom, **(calls or {})}

    def value(self, key: EnvKey) -> object:
        return self.values.get(key, NOT_KNOWN)

    def call(self, name: str):  # type: ignore[no-untyped-def]
        return self.calls.get(name)


def _x(text: str) -> E.Expr:
    builder = E.Builder(
        lambda node: None,
        lambda node: _U if node.id == "u" else (Binding(_DEF, node.id),),
        lambda node: Binding(_DEF, node.target.id),
    )
    return builder.build(ast.parse(text, mode="eval").body)


def _why(text: str, calls: dict[str, object] | None = None, **values: object):  # type: ignore[no-untyped-def]
    verdict = evaluate(_x(text), _Values(values, calls))
    return verdict.value, verdict.why[0]


def _python_error(text: str, values: dict[str, object]) -> str:
    """The type of the error Python raises running *text* with *values* bound (this file's constant texts)."""
    try:
        eval(text, {"re": re, "boom": _boom}, dict(values))  # noqa: S307 -- the oracle, on this file's own texts
    except Exception as error:  # noqa: BLE001
        return type(error).__name__
    raise AssertionError(f"{text!r} does not raise in Python")


_RAISING: list[tuple[str, dict[str, object]]] = [
    # an error Point meets running the form it reads (R469)
    ("1 / 0", {}),
    ("s // 0", {"s": 3}),
    ("s % 0.0", {"s": 1.5}),
    ('re.search("(", s)', {"s": "a"}),
    ('re.sub("(", "x", s)', {"s": "a"}),
    ('s.split("")', {"s": "a b"}),
    ("[1, 2][5]", {}),
    ("s.split()[9]", {"s": "a b"}),
    ('s.split("")[0]', {"s": "a b"}),  # the container's error, under a subscript Point does not read
    ("[1 / 0][0]", {}),
    ("[1, 2][1 / 0]", {}),
    ("s < 1", {"s": "a"}),
    ("1 in s", {"s": "a"}),
    ("(s < 1) == True", {"s": "a"}),
    ("not (s < 1)", {"s": "a"}),
    ("boom(1)", {}),
    ("boom(1) < 2", {}),
    ('2 < 3 < "a"', {}),  # every pair before the refused one decided: certain (R470 2)
    # a known argument of another kind, a list affix (R470 4)
    ("s.split(1)", {"s": "a b"}),
    ("s.strip(3)", {"s": "a b"}),
    ('s.split(" ", "1")', {"s": "a b"}),
    ("s.split(' ', 1, 2)", {"s": "a b"}),
    ("s.split(None, 1000000000000000000000000000000)", {"s": "a b"}),
    ('s.startswith(["a"])', {"s": "a b"}),
    ('s.endswith(("a", 1))', {"s": "a b"}),
    ("re.search(1, s)", {"s": "a"}),
    # an operator, sign, subscript or display Python refuses on known values (R471 A)
    ('s - "b"', {"s": "a"}),
    ("s + 1", {"s": "a"}),
    ("None + 1", {}),
    ("-s", {"s": "a"}),
    ("~s", {"s": "a"}),
    ("s | 1", {"s": "a"}),
    ("s[0]", {"s": 3}),
    ('s["a"]', {"s": (1, 2)}),
    ("s.strip()", {"s": 3}),
    ("{[1], 2}", {}),
]


@pytest.mark.parametrize(("text", "values"), _RAISING)
def test_where_python_raises_on_the_known_values_the_rule_is_raised_with_its_type(text: str, values: dict) -> None:
    value, why = _why(text, **values)
    assert value is UNKNOWN, text
    assert (why.rule, why.detail) == ("raised", _python_error(text, values)), text


def test_past_a_pending_pair_an_error_is_not_certain() -> None:
    """R470 2: Python reaches a pair only while the ones before hold."""
    for text, error in (('s < 2 < "a"', "TypeError"), ("s < 2 < boom(1)", "ZeroDivisionError"),
                        ("s < 2 < [1][3]", "IndexError")):  # fmt: skip
        value, why = _why(text, s=NOT_KNOWN)
        assert value is UNKNOWN and why.rule == "not-known", text
        assert why.missing == (Binding(_DEF, "s"),) and why.shape == f"raises if reached: {error}", text


def test_an_operand_truth_may_not_reach_names_its_error_but_does_not_raise() -> None:
    """R470 2 at truth: every operand of an and / or is read; Python reaches one only past known, non-deciding ones."""
    verdict = truth(_x("s or (1 / 0)"), None, _Values({"s": NOT_KNOWN}))
    assert verdict.value is UNKNOWN
    assert [(one.rule, one.shape, one.detail) for one in verdict.why] == [
        ("not-known", None, None),
        ("not-known", "raises if reached: ZeroDivisionError", None),
    ]
    decided = truth(_x("True or (1 / 0) or boom(1)"), None, _Values())
    assert decided.value is True
    assert [one.shape for one in decided.why[1:]] == ["raises if reached: ZeroDivisionError"] * 2
    reached = truth(_x("False or (1 / 0)"), None, _Values())
    assert (reached.why[1].rule, reached.why[1].detail) == ("raised", "ZeroDivisionError")


_DECLINED: list[tuple[str, dict[str, object], str]] = [
    ('s + b"b"', {"s": b"a"}, "BinOp Add (bytes, bytes)"),
    ("s * 2", {"s": "a"}, "BinOp Mult (str, int)"),
    ("True + 1", {}, "BinOp Add (bool, int)"),
    ("2 ** 3", {}, "BinOp Pow (int, int)"),
    ('"%d" % s', {"s": 1}, "BinOp Mod (str, int)"),
    ("-True", {}, "UnaryOp USub (bool)"),
    ("s.upper()", {"s": "a"}, "call upper"),
    ("len(s)", {"s": "a"}, "call len"),
    ('s.split(sep=" ")', {"s": "a b"}, "keyword call split"),
    ("s.split(None, True)", {"s": "a b"}, "call split (str, NoneType, bool)"),
    ('s.split(b" ")', {"s": b"a b"}, "call split (bytes, bytes)"),
    ("'ab'[0]", {}, "Subscript (str, int)"),
    ("[[1], 2]", {}, "list display (list)"),
    ('re.sub("a", "b", s)', {"s": "a"}, "call re.sub (its pattern matches)"),
    ('re.search("a")', {}, "call re.search (1 arguments)"),
    ('re.search(b"a", s)', {"s": b"a"}, "call re.search (bytes, bytes)"),
    ('s is "a"', {"s": "a"}, "Compare Is (str, str)"),
    ("not s", {"s": Shape("list", 1)}, "truth of list Shape"),
    ("s", {"s": ["p", "q"]}, "a value of no Point kind (list)"),
    ("f(**s)", {"s": 1}, "call f (a ** spread)"),
    ("f([1])", {}, "call f (an argument not settled: list)"),
    ("g()", {}, "call g (a result of no Point kind: list)"),
]


@pytest.mark.parametrize(("text", "values", "form"), _DECLINED)
def test_a_form_point_does_not_compute_on_known_values_is_named(text: str, values: dict, form: str) -> None:
    """R471 B: rule not-known, the declined form in the shape, the value unknown as before."""
    value, why = _why(text, {"f": lambda *a, **k: 1, "g": lambda: [1]}, **values)
    assert value is UNKNOWN, text
    assert (why.rule, why.shape, why.detail) == ("not-known", f"declined: {form}", None), text


def test_an_unread_subscript_keeps_the_keys_whose_values_could_decide_it() -> None:
    """R472 7, R473: where the container is not known, or is a list or tuple with an index not known, asking for them
    can decide the subscript (a settled tuple by an int), so their missing keys are kept.  Nothing else can be asked:
    a known container Point does not read by index (a str), an index known only in part, a Shape container -- each is
    declined by its kinds (R474), so a stop does not count it as waiting on asks."""
    s, t, x = (Binding(_DEF, name) for name in "stx")
    cases: list[tuple[str, dict[str, object], tuple[Binding, ...]]] = [
        ("x[0]", {"x": NOT_KNOWN}, (x,)),
        ("s[t]", {"s": ("a", "b"), "t": NOT_KNOWN}, (t,)),
        ("(1, 2)[t]", {"t": NOT_KNOWN}, (t,)),
        ("x[t]", {"x": NOT_KNOWN, "t": NOT_KNOWN}, (x, t)),
    ]
    for text, values, missing in cases:
        verdict = evaluate(_x(text), _Values(values))
        value, why = verdict.value, verdict.why[0]
        assert value is UNKNOWN and (why.rule, why.shape, why.missing) == ("not-known", "Subscript", missing), text
    assert _why("x[0]", x=("a",))[0] == "a" and _why("s[t]", s=("a", "b"), t=1)[0] == "b"
    declined: list[tuple[str, dict[str, object], str]] = [
        ("x[0]", {"x": Shape("list", 2)}, "Subscript (list Shape)"),
        ("s[t]", {"s": "ab", "t": NOT_KNOWN}, "Subscript (str, index not known)"),
        ("s[t]", {"s": ("a",), "t": Shape("tuple", 1)}, "Subscript (tuple, tuple Shape)"),
    ]
    for text, values, form in declined:
        verdict = evaluate(_x(text), _Values(values))
        assert verdict.value is UNKNOWN, text
        why = verdict.why[0]
        assert (why.rule, why.shape, why.missing) == ("not-known", f"declined: {form}", ()), text


def test_str_plus_str_is_computed_on_two_known_strs() -> None:
    """Step 5b-2a (R640 Q2 (a), R642): BinOp Add on two known strs is computed -- its result is bounded, the lengths
    add -- under the rules a number's sum takes: env-value on a known binding, python-op on constants; a read whose
    bindings are alike gives its one str to it."""
    value, why = _why('s + "b"', s="a")
    assert value == "ab" and why.rule == "env-value" and _why("s + 1", s=2)[1].rule == "env-value"
    value, why = _why('"a" + "b"')
    assert value == "ab" and why.rule == "python-op"
    assert _why('u + "b"', u=("a", "a"))[0] == "ab"


def test_str_plus_str_keeps_every_other_reading() -> None:
    """Step 5b-2a lifts R471 B for two known strs only: bindings that differ, a known operand of another kind, an
    operand not known, and bytes read as before."""
    value, why = _why('u + "b"', u=("a", "c"))
    assert value is UNKNOWN and (why.rule, why.shape) == ("not-known", "bindings differ")
    for text in ("s + 1", 's * "b"', 's - "b"'):  # another operator on two strs is Python's error, as before
        value, why = _why(text, s="a")
        assert value is UNKNOWN and (why.rule, why.detail) == ("raised", "TypeError"), text
    value, why = _why('s + "b"', s=NOT_KNOWN)
    assert value is UNKNOWN and why.rule == "not-known" and why.missing == (Binding(_DEF, "s"),)
    value, why = _why('s + b"b"', s=b"a")
    assert value is UNKNOWN and (why.rule, why.shape) == ("not-known", "declined: BinOp Add (bytes, bytes)")


def test_bindings_that_differ_are_named() -> None:
    value, why = _why("u", u=("a", "b"))
    assert value is UNKNOWN and (why.rule, why.shape, why.missing) == ("not-known", "bindings differ", ())
    assert _why("u", u=("a", "a"))[0] == "a"


def test_an_unbounded_form_is_never_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """R471 A's guard: a sequence repeated by an int, a str formatted by %, a power, a left shift are declined without
    running -- Python would build the result before Point drops it."""

    def never(*args: object) -> object:
        raise AssertionError(f"ran {args!r}")

    for op in ("Mult", "Mod"):
        monkeypatch.setitem(R._CLASSIFIED_OPS, op, never)
    unbounded = [
        ('"x" * 1000000000', "BinOp Mult (str, int)"),
        ("1000000000 * [1]", "BinOp Mult (int, list)"),
        ('b"x" * True', "BinOp Mult (bytes, bool)"),
        ('"%1000000000d" % 1', "BinOp Mod (str, int)"),
        ("2 ** 1000000000", "BinOp Pow (int, int)"),
        ("1 << 1000000000", "BinOp LShift (int, int)"),
    ]
    for text, form in unbounded:
        value, why = _why(text)
        assert value is UNKNOWN and why.shape == f"declined: {form}", text


def test_an_operand_not_known_names_the_missing_binding() -> None:
    """The control: no error and no declined form where an operand is not known, whatever Python would do."""
    for text in ("s + 1", 's - "b"', "s / 0", "s < 1", 's.split(" ")', "s.startswith(['a'])", "-s"):
        value, why = _why(text, s=NOT_KNOWN)
        assert value is UNKNOWN and why.rule == "not-known", text
        assert why.missing == (Binding(_DEF, "s"),) and why.shape is None, text


def test_the_values_do_not_move() -> None:
    """Only the Reason changes: a pair Python refuses leaves the chain pending, as before, so a later False still
    decides (Python raises there, so its statement does not run: v0.36); the forms Point read before give what they
    gave."""
    assert _why('"a" < 1 < 0')[0] is False
    assert _why('s.split(" ")[-1]', s="a b")[0] == "b" and _why('s.startswith(("a", "b"))', s="b")[0] is True
    assert _why("s + 1", s=2)[0] == 3 and _why("s[0]", s=("p",))[0] == "p"
