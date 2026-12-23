"""core.prints.message_template (M1 step 3a): a log call's message as a Template -- %, .format and concatenation read
off the Expr -- checked against Python's own output over grids: the template's regex matches every text Python
prints, and an integer conversion's hole reads the digits Python writes (R461: the producer and the matcher
together)."""

from __future__ import annotations

import ast
import itertools
import re

import pytest

from bamboo.codemap.core import expr as E
from bamboo.codemap.core import prints as P
from bamboo.codemap.core import texts as T


def _x(text: str) -> E.Expr:
    builder = E.Builder(lambda node: None, lambda node: (), lambda node: None)  # type: ignore[arg-type,return-value]
    return builder.build(ast.parse(text, mode="eval").body)


def _prints(template: E.Template, printed: str) -> bool:
    return re.fullmatch(T.template_regex(template), printed, re.S) is not None


_PERCENT_FORMATS = ["%s", "%d", "%5d", "%-5d", "%05d", "%+d", "% d", "%x", "%5.2f", "%.3f", "%e", "%r", "%c", "%%",
                    "%i", "%u", "%o", "%-8s", "%10s"]  # fmt: skip
_VALUES: dict[str, list[object]] = {"s": ["a", "", "a b"], "d": [0, 7, -42, 123456], "x": [255],
                                    "f": [3.14159, -2.0], "e": [12345.678],
           "r": ["q"], "c": [65], "i": [3], "u": [9], "o": [8]}  # fmt: skip


def _kind(conversion: str) -> str:
    return conversion[-1] if conversion[-1] in _VALUES else "s"


@pytest.mark.parametrize("left", _PERCENT_FORMATS)
@pytest.mark.parametrize("right", _PERCENT_FORMATS)
def test_a_percent_message_s_template_matches_every_text_python_prints(left: str, right: str) -> None:
    text = f"x={left} y={right} end"
    kinds = [_kind(one) for one in (left, right) if one != "%%"]
    for values in itertools.product(*(_VALUES[kind] for kind in kinds)):
        source = f"{text!r} % ({', '.join(repr(v) for v in values)}{',' if len(values) == 1 else ''})"
        template = P.message_template(_x(source))
        assert template.style == "percent"
        printed = eval(source)  # noqa: S307 -- the oracle, on this test's own texts
        assert _prints(template, printed), (source, printed, T.template_regex(template))
        holes = [one for one in template.parts if isinstance(one, E.Hole)]
        assert [one.written for one in holes] == [one for one in (left, right) if one != "%%"]
        assert [E.render(one.value) if one.value is not None else None for one in holes] == [repr(v) for v in values]


def test_a_percent_message_s_width_star_mapping_and_a_text_python_refuses():
    star = P.message_template(_x("'n=%*d.' % (5, 3)"))
    assert _prints(star, "n=    3.") and [one.written for one in star.parts if isinstance(one, E.Hole)] == ["%*d"]
    assert E.render(star.parts[1].value) == "3"  # the width takes the first argument
    keyed = P.message_template(_x("'%(a)s and %(b)d' % {'a': 'x', 'b': 2}"))
    assert [one.value for one in keyed.parts if isinstance(one, E.Hole)] == [None, None]  # by key: not read
    assert _prints(keyed, "x and 2")
    assert P.message_template(_x("'rate %s at 5%' % (r,)")) is None  # a lone % at the end: Python raises, no line
    single = P.message_template(_x("'n=%s' % t"))
    assert [one.value for one in single.parts if isinstance(one, E.Hole)] == [None]  # t may be a one-item tuple


_FORMAT_FIELDS = ["{}", "{0}", "{:>5}", "{:d}", "{:5d}", "{:05d}", "{!r}", "{:.2f}", "{:,}", "{:x}"]


@pytest.mark.parametrize("field", _FORMAT_FIELDS)
def test_a_format_message_s_template_matches_every_text_python_prints(field: str) -> None:
    for value in (0, 7, -42, 1234567):
        source = f"{('v=[' + field + '] end')!r}.format({value!r})"
        template = P.message_template(_x(source))
        assert template.style == "format"
        printed = eval(source)  # noqa: S307 -- the oracle
        assert _prints(template, printed), (source, printed, T.template_regex(template))


def test_a_format_message_names_its_arguments_as_python_does():
    """``{.attr}`` is numbered automatically; a field inside a spec takes its own argument (R502 4)."""
    template = P.message_template(_x("'{} {name} {} {.attr} {:{w}} {}'.format(a, b, c, d, e, name=f, w=5)"))
    holes = [one for one in template.parts if isinstance(one, E.Hole)]
    assert [one.written for one in holes] == ["{}", "{name}", "{}", "{.attr}", "{:{w}}", "{}"]
    assert [E.render(one.value) if one.value is not None else None for one in holes] == ["a", "f", "b", None, "d", "e"]
    nested = P.message_template(_x("'{:{}} {}'.format(a, 5, b)"))
    assert [E.render(one.value) for one in nested.parts if isinstance(one, E.Hole)] == ["a", "b"]  # 5 is the width's
    # the old reading: automatic then manual numbering -- Python raises, so no record
    assert P.message_template(_x("'{} {name} {0} {1.attr} {:{w}}'.format(a, b, name=c, w=5)")) is None


def test_a_concatenation_a_constant_an_f_string_and_anything_else():
    joined = P.message_template(_x("'job ' + str(pid) + f' at {site}' + ' done'"))
    assert joined.style == "concat"
    assert [one.text if isinstance(one, E.Literal) else E.render(one.value) for one in joined.parts] == [
        "job ", "str(pid)", " at ", "site", " done"
    ]  # fmt: skip
    assert P.message_template(_x("'plain'")).parts == (E.Literal("plain"),)
    assert P.message_template(_x("f'a {b}'")).style == "fstring"
    other = P.message_template(_x("get_elapsed_time()"))
    assert other.style == "concat" and len(other.parts) == 1 and E.render(other.parts[0].value) == "get_elapsed_time()"


def test_a_log_call_s_arguments_after_a_str_message_are_logging_s_percent_arguments():
    """The querier's 1c6ff4ed 1: logging prints ``msg % args`` where a call passes arguments after its message."""
    lazy = P.message_template(_x("'task %d on %s'"), (_x("tid"), _x("site")))
    assert lazy.style == "percent" and _prints(lazy, "task 12 on CERN")
    assert [E.render(one.value) for one in lazy.parts if isinstance(one, E.Hole)] == ["tid", "site"]
    keyed = P.message_template(_x("'%(a)s'"), (_x("{'a': 1}"),))
    assert [one.value for one in keyed.parts if isinstance(one, E.Hole)] == [None]
    assert P.message_template(_x("f'x {y}'"), (_x("z"),)).parts == (E.Hole(_x("f'x {y}'")),)  # not a str: one hole
    call = _x("log.debug('%s %s', a, *rest)")
    assert isinstance(call, E.Call)
    spread = P.message_template(call.args[0], call.args[1:])
    assert [one.value for one in spread.parts if isinstance(one, E.Hole)] == [None, None]
    only = _x("log.debug('%s %s', *rest)")
    assert isinstance(only, E.Call)  # every argument a spread: it may hand nothing (R506 1)
    assert P.message_template(only.args[0], only.args[1:]).parts == (E.Hole(only.args[0]),)


@pytest.mark.parametrize("text", ["x%d|", "x%%|", "50% off", "%s", "%s %s", "plain", "%(k)s"])
def test_a_log_call_whose_arguments_are_all_spreads_matches_whatever_logging_prints(text: str) -> None:
    """R506 1: ``log.info(text, *xs)`` -- xs may be empty, and logging then prints the text as written."""
    import logging

    call = _x(f"log.info({text!r}, *xs)")
    assert isinstance(call, E.Call)
    template = P.message_template(call.args[0], call.args[1:])
    for xs in ((), (1,), (1, 2), ({"k": 1},)):
        try:
            printed = logging.LogRecord("n", 20, "p", 1, text, xs or None, None).getMessage()
        except (TypeError, ValueError, KeyError):
            continue
        assert template is not None and _prints(template, printed), (text, xs, printed)


def test_a_percent_text_is_parsed_as_cpython_parses_it():
    """R506 2 and the scan behind it: a key's parentheses counted, a precision with no digits, one length letter, and
    a ``%`` type only right after ``%``."""
    nested = P.message_template(_x("'%(a(b))s!' % {'a(b)': 1}"))
    assert nested is not None and _prints(nested, "1!") and nested.parts[0].written == "%(a(b))s"
    assert P.message_template(_x("'%(a(b)s' % {'a(b': 1}")) is None  # an incomplete key
    bare = P.message_template(_x("'%.f|%hd' % (1.5, 2)"))
    assert bare is not None and _prints(bare, "2|2")
    for refused in ("'%5%' % (1,)", "'%(a)5%' % {'a': 1}", "'%lld' % (1,)", "'%l' % (1,)", "'%(a)' % {'a': 1}"):
        assert P.message_template(_x(refused)) is None, refused
    assert P.message_template(_x("'%(x)*d' % {'x': 1}")) is None  # a * with a mapping: not enough arguments


# --- where Python raises: no line, no record (the auditor's R502 4), checked against Python itself --------------------

_RAISE_TEXTS = ["x", "%s", "%s %s", "100%% %s", "%(k)s", "%(k)s %s", "%s %(k)s", "%*d", "%ld", "%5.2f %d",
                "50% off", "%(a(b))s", "%(a(b)s", "%.f", "%5%", "%(k)5%", "%hd", "%lld", "%(k)*d", "%.*f"]  # fmt: skip
_RAISE_OPERANDS = ["()", "(1,)", "(1, 2)", "(1, 2, 3)", "{'k': 1}", "{'j': 1}", "{}", "1", "[1]", "{1}", "'ab'",
                   "(5, 3)", "(*t,)", "{'a(b)': 1}", "(2, 1.5)"]  # fmt: skip
#: Python's raises that hang only on the text and the operand's form: where one of these is raised, the reading
#: gives no record.  Any other (a key missing, ``%d`` of a str or a dict) hangs on a value: the record is kept.
_FORM_RAISES = ("not enough arguments", "not all arguments converted", "format requires a mapping",
                "incomplete format", "unsupported format character", "* wants int")  # fmt: skip


def _raised(source: str, names: dict) -> tuple[object, str]:
    try:
        return eval(source, names), ""  # noqa: S307 -- the oracle
    except (TypeError, ValueError, KeyError) as error:
        return None, f"{type(error).__name__}: {error}"


@pytest.mark.parametrize("text", _RAISE_TEXTS)
@pytest.mark.parametrize("operand", _RAISE_OPERANDS)
def test_a_percent_message_has_no_record_exactly_where_python_raises_on_the_form(text: str, operand: str) -> None:
    source = f"{text!r} % {operand}"
    template = P.message_template(_x(source))
    outcomes = [_raised(source, {"t": t}) for t in ((), (1,), (1, 2))] if "*t" in operand else [_raised(source, {})]
    for printed, raised in outcomes:
        if template is None:
            assert raised, source  # never drop a line Python prints (a value's raise may come first)
        elif printed is not None:
            assert _prints(template, printed), (source, printed)
        elif "*t" not in operand:
            assert not any(one in raised for one in _FORM_RAISES), (source, raised)  # a form raise: no record


@pytest.mark.parametrize("text", _RAISE_TEXTS)
@pytest.mark.parametrize("args", ["", "1", "1, 2", "1, 2, 3", "{'k': 1}", "{'j': 1}", "{}", "[1]", "5, 3", "x"])
def test_a_log_call_s_lazy_arguments_have_no_record_only_where_logging_raises(text: str, args: str) -> None:
    """logging's own LogRecord.getMessage is the oracle (one non-empty mapping is the operand itself); ``x`` is a name
    the reading cannot see, bound here to each of an int, a tuple and a mapping."""
    import logging

    exprs = [_x(one) for one in args.split(", ")] if args else []
    template = P.message_template(_x(repr(text)), exprs)
    for x in ((7,), ((1, 2),), ({"k": 1},)) if "x" in args else ((None,),):
        values = tuple(eval(one) for one in args.split(", ")) if args and "x" not in args else (x[0],) if args else ()
        try:
            printed = logging.LogRecord("n", 10, "p", 1, text, values or None, None).getMessage()
        except (TypeError, ValueError, KeyError):
            printed = None
        if template is None:
            assert printed is None, (text, args, values)
        elif printed is not None:
            assert _prints(template, printed), (text, args, printed)


_FORMAT_TEXTS = ["{}", "{} {}", "{0} {}", "{0} {1}", "{a}", "{.real}", "{0.real} {1}", "{:{}}", "{0:{1}}", "{:{w}}",
                 "{a[0]}", "{2}"]  # fmt: skip


@pytest.mark.parametrize("text", _FORMAT_TEXTS)
@pytest.mark.parametrize("call", ["()", "(1)", "(1, 2)", "(1, a=[2])", "(1, 2, w=3)", "(a=[5])", "(*t)", "(**k)"])
def test_a_format_message_has_no_record_only_where_python_raises(text: str, call: str) -> None:
    source = f"{text!r}.format{call}"
    template = P.message_template(_x(source))
    outcomes = set()
    for t, k in (((), {}), ((1, 2, 3), {"a": [1], "w": 2})):
        try:
            outcomes.add(eval(source, {"t": t, "k": k}))  # noqa: S307 -- the oracle
        except (IndexError, KeyError, ValueError, AttributeError, TypeError):
            outcomes.add(None)
    if template is None:
        assert outcomes == {None}, source
    for printed in outcomes - {None}:
        assert _prints(template, printed), (source, printed)


def test_a_sum_is_a_text_where_one_operand_is_said_to_be_one() -> None:
    """``a + b + str(c)``: core sees no names, so the reader that does says whether ``str`` is the builtin."""
    a, b = E.Name("a"), E.Name("b")
    call = E.Call(E.Name("str"), (E.Name("c"),), ())
    message = E.BinOp("Add", E.BinOp("Add", a, b), call)
    whole, parted = P.message_template(message), P.message_template(message, is_text=lambda one: one is call)
    assert whole is not None and whole.parts == (E.Hole(message),)
    assert parted is not None and parted.parts == (E.Hole(a), E.Hole(b), E.Hole(call))
