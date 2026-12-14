"""Point (spec 7.6 v0.35; 7.6a's design 3.1-3.5, x13_cx/p226/design_76a.md draft 3, amendments A2-A4; the
auditor's Q430)."""

from __future__ import annotations

import ast
import itertools
import random
import re

import pytest

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.evaluator import (
    NOT_KNOWN,
    NOT_NONE,
    UNKNOWN,
    Env,
    Known,
    Shape,
    evaluate,
    truth,
)
from bamboo.codemap.core.evaluator import domains as D
from bamboo.codemap.core.evaluator.run import EnvKey
from bamboo.codemap.core.keys import Binding, Module, Span
from tests.codemap_roots import FIXTURE

_MODULE = Module(FIXTURE, "pkg/m.py")
_DEF = Span(_MODULE, 1, 0, 9, 0)


def _binding(name: str, line: int = 1) -> Binding:
    return Binding(Span(_MODULE, line, 0, line, 1) if line != 1 else _DEF, name)


def _x(text: str) -> E.Expr:
    """*text* as Expr, each Name read reached by its parameter's binding alone (a test's own fixture)."""
    builder = E.Builder(lambda node: None, lambda node: (_binding(node.id),), lambda node: _binding(node.target.id, 2))
    return builder.build(ast.parse(text, mode="eval").body)


class _Values(Env):
    """An Env holding values by name (each name's parameter binding), and pure calls by spelling."""

    def __init__(self, values: dict[str, object] | None = None, calls: dict[str, object] | None = None) -> None:
        self.values = {_binding(name): Known(value, f"token:{name}") for name, value in (values or {}).items()}
        self.calls = calls or {}

    def value(self, key: EnvKey) -> object:
        return self.values.get(key, NOT_KNOWN) if isinstance(key, Binding) else NOT_KNOWN

    def call(self, name: str):  # type: ignore[no-untyped-def]
        return self.calls.get(name)


def _t(text: str, **values: object) -> object:
    return truth(_x(text), None, _Values(values)).value


def test_constants_and_comparisons_read_as_python_reads_them():
    assert _t("1 < 2 < 3") is True and _t("1 < 3 < 2") is False
    assert _t("'a' in ['a', 'b']") is True and _t("'c' not in ('a', 'b')") is True
    assert _t("x == 'queued'", x="queued") is True and _t("x != 'queued'", x="running") is True
    assert _t("x > 0", x=1) is True and _t("x < y", x=1) is UNKNOWN
    assert _t("-1 < 0") is True and _t("x + 1 == 3", x=2) is True and _t("x + 1 == 3", x=True) is UNKNOWN


def test_an_atom_holding_other_is_unknown_and_and_or_stay_three_valued():
    """7.1 read at the atom (v0.35): ``flag or <Other>`` is True with flag True; ``flag and <Other>`` unknown."""
    assert _t("flag or any(x for x in y)", flag=True) is True
    assert _t("flag and any(x for x in y)", flag=True) is UNKNOWN
    assert _t("not flag and [a for a in b]", flag=True) is False
    verdict = truth(_x("flag and any(x for x in y)"), None, _Values({"flag": True}))
    other = verdict.why[-1]
    assert other.rule == "other-shape" and other.shape == "GeneratorExp" and other.value is UNKNOWN
    lam = truth(_x("(lambda: 1)()"), None, _Values())
    assert lam.why[0].rule == "other-shape" and lam.why[0].shape == "Lambda"


def test_is_decides_only_against_none_true_false_ellipsis():
    """Correction (i): identity is a value's fact only for the singletons."""
    assert _t("x is None", x=None) is True and _t("x is not None", x="a") is True
    assert _t("x is True", x=1) is False
    assert _t("x is 'a'", x="a") is UNKNOWN and _t("x is y", x=1, y=1) is UNKNOWN


def test_a_display_written_in_the_test_is_its_own_kind():
    """Cause (vii): ``x == ()`` with x handed ``()`` is True (today's evaluator read the display as a list)."""
    assert _t("x == ()", x=()) is True and _t("x == []", x=()) is False
    assert _t("x in {1, 2}", x=2) is True and _t("x == {}", x=()) is UNKNOWN


def test_a_name_is_read_by_every_binding_reaching_it():
    """(ii): all bindings left known and alike decide; any missing, or two unlike, leave it unknown; Env.reaching
    narrows them by the read, and an empty set means the read does not run on this run."""
    bindings = (_binding("x"), _binding("x", 5))
    name = E.Name("x", bindings)
    test = E.Compare(name, ("Is",), (E.Constant(None, "none"),))

    class Both(Env):
        def __init__(self, values, reaching=None):  # type: ignore[no-untyped-def]
            self.values, self.narrowed = values, reaching

        def value(self, key):  # type: ignore[no-untyped-def]
            return self.values.get(key, NOT_KNOWN)

        def reaching(self, name):  # type: ignore[no-untyped-def]
            return self.narrowed

    alike = {bindings[0]: Known(None), bindings[1]: Known(None)}
    assert truth(test, None, Both(alike)).value is True
    verdict = truth(test, None, Both({bindings[0]: Known("abc"), bindings[1]: Known(None)}))
    assert verdict.value is UNKNOWN
    missing = truth(test, None, Both({bindings[0]: Known("abc")}))
    assert missing.value is UNKNOWN and missing.why[0].missing == (bindings[1],)
    assert truth(test, None, Both({bindings[0]: Known("abc")}, [bindings[0]])).value is False
    assert truth(test, None, Both(alike, [])).value is UNKNOWN
    used = truth(test, None, Both(alike)).why[0]
    assert used.rule == "env-value" and [one.key for one in used.used] == list(bindings)


def test_value_kinds_through_a_binding():
    """3.3: a tuple shape decides by its length; a list or set shape decides nothing; NOT_NONE only ``is None``; an
    unsettled value (a list) is unknown."""
    assert _t("x == ()", x=Shape("tuple", 2)) is False and _t("x == (1, 2)", x=Shape("tuple", 2)) is UNKNOWN
    assert _t("x != 'a'", x=Shape("tuple", 1)) is True and _t("x", x=Shape("tuple", 0)) is False
    assert _t("1 in x", x=Shape("tuple", 0)) is False and _t("1 in x", x=Shape("tuple", 1)) is UNKNOWN
    assert _t("x == []", x=Shape("list", 2)) is UNKNOWN and _t("x", x=Shape("set", 1)) is UNKNOWN
    assert _t("x is None", x=Shape("list", 1)) is False
    assert _t("x is None", x=NOT_NONE) is False and _t("x is not None", x=NOT_NONE) is True
    assert _t("x", x=NOT_NONE) is UNKNOWN and _t("x == []", x=NOT_NONE) is UNKNOWN
    assert _t("x == []", x=[]) is UNKNOWN


def test_an_and_or_read_as_a_value_waits_for_every_operand_before_it():
    """Cause (viii): ``(a and b) == 0`` with a unknown is unknown, not b's answer (today's skipped a)."""
    assert _t("(a and b) == 0", b=False) is UNKNOWN
    assert _t("(a and b) == 0", a=0, b=False) is True and _t("(a and b) == 0", a="", b=False) is False
    assert _t("(a or b) == 'x'", a="x") is True


def test_the_library_tests_and_pure_calls():
    assert _t("re.search('_dis\\\\d+$', dsn) is None", dsn="a_dis12") is False
    assert _t("re.search('_dis\\\\d+$', dsn) is None", dsn="abc") is True
    assert _t("s.startswith(('a', 'b'))", s="beta") is True
    env = _Values({"n": 3}, {"len": len, "boom": lambda v: 1 // 0})
    assert truth(_x("len('abc') == n"), None, env).value is True
    assert truth(_x("len('abc') == n"), None, env).why[0].rule == "env-value"
    raised = truth(_x("boom(1)"), None, env)
    assert raised.value is UNKNOWN and raised.why[0].rule == "raised" and raised.why[0].detail == "ZeroDivisionError"


def test_what_today_leaves_unknown_stays_unknown():
    """A3: an IfExp, an attribute, a subscript, a template, a dict display."""
    for text in ("(1 if c else 2) == 1", "job.status == 'a'", "d['k'] == 1", "f'{x}' == 'a'", "{1: 2} == {1: 2}"):
        assert _t(text, c=True, x="a") is UNKNOWN, text


def test_fixed_atoms_are_read_first_by_their_key():
    test = _x("a == 1 and b == 2")
    fixed = {E.atom_key(_x("b == 2")): False}
    verdict = truth(test, fixed, _Values({"a": 1}))
    assert verdict.value is False


def test_evaluate_gives_the_value_and_never_raises():
    assert evaluate(_x("x + 1"), _Values({"x": 2})).value == 3
    assert evaluate(_x("x + 1"), _Values()).value is UNKNOWN
    assert evaluate(_x("boom(1)"), _Values(calls={"boom": lambda v: [][v]})).why[0].rule == "raised"


# --- monotone (3.5; closes R94's open item) ------------------------------------------------------------------------

_TESTS = [
    "a", "not a", "a and b", "a or b", "a and not b or c", "a is None", "a is not None", "a == 'x'", "a != b",
    "a in ('x', 'y')", "a not in ['x', None]", "a < b < c", "(a and b) == c", "(a or b) is None", "a == ()",
    "a and (b or c is None)", "not (a == b and c)", "a + 1 == b", "a.startswith('x')", "len(a) == b",
    "a is True or b is False", "(a, b) == (c, 1)", "a in b",
]  # fmt: skip
_DOMAIN = [None, True, False, 0, 1, "", "x", (), ("x",), Shape("tuple", 1), Shape("list", 0), NOT_NONE]


@pytest.mark.parametrize("text", _TESTS)
def test_a_value_added_never_turns_a_decided_answer_over(text):
    """For every assignment of a, b, c from the domain, every narrower Env (some names unknown) that decides
    gives the full Env's answer: knowing more only decides more."""
    test = _x(text)
    names = ["a", "b", "c"]
    for full in itertools.product(_DOMAIN, repeat=3):
        values = dict(zip(names, full, strict=True))
        answer = truth(test, None, _Values(values, {"len": len})).value
        for kept in itertools.product((True, False), repeat=3):
            narrow = {name: value for (name, value), keep in zip(values.items(), kept, strict=True) if keep}
            partial = truth(test, None, _Values(narrow, {"len": len})).value
            assert partial is UNKNOWN or partial == answer, (text, narrow, values, partial, answer)


def test_a_tuple_shape_in_a_display_compares_item_by_item():
    """A handed tuple's shape on the left of ``in``: unequal to every string or None, so not in a display of them
    (as today's Displayed); a tuple item of its length leaves it unknown."""
    assert _t("x in ['a', 'b']", x=Shape("tuple", 2)) is False
    assert _t("x not in ('', None)", x=Shape("tuple", 2)) is True
    assert _t("x in [(1, 2)]", x=Shape("tuple", 2)) is UNKNOWN and _t("x in [(1,)]", x=Shape("tuple", 2)) is False


def test_a_match_is_a_match_not_true():
    """Cause (ix) (the auditor's Q430 1): ``re.search`` gives a Match where it matches -- true, none of the
    singletons, equal to nothing Point reads; today's evaluator read it as True."""
    assert _t("re.search('x', a)", a="axe") is True and _t("not re.search('x', a)", a="axe") is False
    assert _t("re.search('x', a) is not None", a="axe") is True and _t("re.search('x', a) is None", a="b") is True
    assert _t("re.search('x', a) is True", a="axe") is False
    assert _t("re.search('x', a) == True", a="axe") is UNKNOWN
    assert _t("re.search('x', a) in (True,)", a="axe") is UNKNOWN
    assert evaluate(_x("f(re.search('x', a))"), _Values({"a": "axe"}, {"f": lambda v: v is True})).value is UNKNOWN


def test_not_none_is_no_none_and_nothing_else():
    """Q430 2: ``is True`` / ``is False`` of a NOT_NONE value stay unknown; a Shape is none of the singletons."""
    assert _t("a is True", a=NOT_NONE) is UNKNOWN and _t("a is b", a=True, b=NOT_NONE) is UNKNOWN
    assert _t("a is not False", a=Shape("list", 1)) is True


def test_a_list_affix_is_not_read_and_a_tuple_shape_never_equals_a_list():
    """Q430 4: a list affix is Python's TypeError, so unknown; Q430 6: a tuple never equals a list."""
    assert _t("s.startswith(['a'])", s="abc") is UNKNOWN and _t("s.endswith(('c',))", s="abc") is True
    assert _t("x == [1, 2]", x=Shape("tuple", 2)) is False
    assert _t("x == y", x=Shape("tuple", 1), y=Shape("list", 1)) is False
    assert _t("y == x", x=Shape("tuple", 1), y=Shape("list", 1)) is False  # either way round (R179 b)


# --- sound: a decided answer is Python's on every value the kinds stand for (the auditor's Q430 3) ----------------

_STANDS_FOR: dict[str, list[object]] = {
    "tuple": [(), (None,), ("x",), (0, 1), ("x", "y"), ((),)],
    "list": [[], [None], ["x"], [0, 1], ["x", "y"]],
    "set": [{0}, {"x"}, {0, 1}],
    "not none": ["x", "", 0, 1, True, False, Ellipsis, (), ("x",), [], ["x"], {}],
}


def _concrete(value: object) -> list[object]:
    if isinstance(value, Shape):
        return [one for one in _STANDS_FOR[value.kind] if len(one) == value.length]  # type: ignore[arg-type]
    if value is NOT_NONE:
        return _STANDS_FOR["not none"]
    return [value]


_SOUND_TESTS = _TESTS + [
    "re.search('x', a) == True", "re.search('x', a) is True", "bool(re.search('x', a))", "a == b == c",
    "a in (b, c)", "(a or b) == c", "a is not None and a == b", "not (a in b)",
]  # fmt: skip


@pytest.mark.parametrize("text", _SOUND_TESTS)
def test_a_decided_answer_is_pythons_on_every_value_the_kinds_stand_for(text):
    """For every assignment of a, b, c from the domain that Point decides, Python's eval of the text on values the
    kinds stand for (sampled, seeded) gives the same truth wherever it does not raise."""
    test = _x(text)
    rng = random.Random(f"76a1:{text}")
    compared = 0
    for full in itertools.product(_DOMAIN, repeat=3):
        answer = truth(test, None, _Values(dict(zip("abc", full, strict=True)), {"len": len, "bool": bool})).value
        if answer is UNKNOWN:
            continue
        combos = list(itertools.product(*(_concrete(one) for one in full)))
        for combo in rng.sample(combos, min(len(combos), 12)):
            names = {"a": combo[0], "b": combo[1], "c": combo[2], "re": re, "len": len, "bool": bool}
            try:
                held = bool(eval(text, {"__builtins__": {}}, names))  # noqa: S307 -- the test's own texts
            except Exception:  # noqa: BLE001 -- Python raises: the line does not run; not a difference
                continue
            compared += 1
            assert held == answer, (text, full, combo, answer)
    assert compared > 0, text


def test_an_envs_own_error_is_raised_by_its_source():
    """Decision 9's count (the auditor's R191): an error the reader's Env raises is the reader's bug, named by its
    source; an error of the expression read (a pure call's ZeroDivisionError) keeps its type alone."""

    class Broken(Env):
        def value(self, key):  # type: ignore[no-untyped-def]
            raise RuntimeError("a reader's bug")

        def reaching(self, name):  # type: ignore[no-untyped-def]
            return None

    verdict = truth(_x("x is None"), None, Broken())
    assert verdict.value is UNKNOWN and verdict.why[0].rule == "raised"
    assert verdict.why[0].detail == "env.value: RuntimeError"
    own = truth(_x("boom(1)"), None, _Values(calls={"boom": lambda v: 1 // 0}))
    assert own.why[0].detail == "ZeroDivisionError"


def test_a_mapping_is_read_only_by_a_decided_key():
    """Spec v0.43.4: a Mapping an Env hands is read by a subscript with a decided key, nested too; a missing key and
    an undecided key are unknown; nothing else decides on it -- ``==``, ``in``, its truth, ``len``, ``is``."""
    inner = D.mapping([("doing", "aborting"), ("done", "toabort")])
    mapping = D.mapping([("kill", inner), ("n", 1)])
    env = _Values({"m": mapping, "k": "kill"})
    assert evaluate(_x("m['kill']['done']"), env).value == "toabort"
    assert evaluate(_x("m[k]['doing']"), env).value == "aborting"
    assert evaluate(_x("m['n'] == 1"), env).value is True  # a value read out decides as its own kind
    assert evaluate(_x("m['missing']"), env).value is UNKNOWN
    assert evaluate(_x("m[u]"), env).value is UNKNOWN  # u is not known: the key is not decided
    for text in ("m == m", "m != 1", "'kill' in m", "m is None", "m is not None", "len(m)", "m['kill'] == m['kill']",
                 "m[('kill',)]"):  # fmt: skip
        assert evaluate(_x(text), env).value is UNKNOWN, text
    assert truth(_x("m"), None, env).value is UNKNOWN
    assert truth(_x("not m['kill']"), None, env).value is UNKNOWN


def test_any_other_subscript_stays_unread_with_its_reason():
    """A subscript of anything but a Mapping, or a known list / tuple by a known int (M1 step 2, R464), is unknown as
    before (A3), its Reason the unread shape alone: what reading its value met is not kept.  R464 narrowed A3: a known
    tuple by a known int is now read.  A known container and index Point does not read name the form (R471 B); a
    tuple by an index not known keeps what reading met, the index's missing key and the tuple's use (R472 7, R473)."""
    assert evaluate(_x("t[0]"), _Values({"t": ("a",)})).value == "a"
    declined = evaluate(_x("t[0]"), _Values({"t": "ab"}))
    assert declined.value is UNKNOWN and declined.why[0].shape == "declined: Subscript (str, int)"
    assert declined.why[0].rule == "not-known" and declined.why[0].used == ()
    kept = evaluate(_x("t[i]"), _Values({"t": ("a",)}))
    assert kept.value is UNKNOWN and (kept.why[0].rule, kept.why[0].shape) == ("not-known", "Subscript")
    assert kept.why[0].missing == (_binding("i"),) and [one.key for one in kept.why[0].used] == [_binding("t")]


def test_a_mapping_refuses_equal_keys_and_other_kinds():
    assert D.mapping([(1, "a"), (True, "b")]) is None  # Python keeps one: the display read as written would differ
    assert D.mapping([(("k",), "a")]) is None
    assert D.mapping([("k", ["a"])]) is None  # a list itself is no value kind; its Shape is
    assert D.mapping([("k", D.Shape("list", 1))]) is not None
