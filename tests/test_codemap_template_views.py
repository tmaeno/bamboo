"""Spec 7.4's views on a log Template (M1 step 1; design 2.10 section 2): template_regex, literals, match with HoleKeys
(prefix and parts numbered apart), and may_overlap's rule checked against a brute force over short texts."""

from __future__ import annotations

import itertools
import re

import pytest

from bamboo.codemap.core import expr as E
from bamboo.codemap.core import texts as T

OWNER = "record"  # a stand-in for a PrintKey: match only carries it into the HoleKeys


def _hole(written: str | None = None) -> E.Hole:
    return E.Hole(E.Name("v"), written=written)


#: archiveJob's form: a create_tagged_logger mark (`<callee> < <mark> >`) then a %-style message.
_ARCHIVE = E.Template(
    "percent",
    (E.Literal("status="), _hole("%s"), E.Literal(" n="), _hole("%d")),
    None,
    (E.Literal("archiveJob < PandaID="), E.Hole(E.Name("PandaID")), E.Literal(" > ")),
)


def test_the_regex_reads_prefix_then_message_and_an_integer_hole_only_digits():
    assert T.literals(_ARCHIVE) == ["archiveJob < PandaID=", " > ", "status=", " n="]
    assert re.fullmatch(T.template_regex(_ARCHIVE), "archiveJob < PandaID=12 > status=running n=5", re.S)
    assert not re.fullmatch(T.template_regex(_ARCHIVE), "archiveJob < PandaID=12 > status=running n=five", re.S)


def test_match_keys_each_hole_by_its_record_and_place():
    """HoleKey (spec 7.4 v0.44): the record, whether in the prefix, and the place among the prefix's or the parts'
    holes, each numbered from 0."""
    found = T.match(_ARCHIVE, "archiveJob < PandaID=12 > status=a b n= 7", OWNER)
    assert found == {
        T.HoleKey(OWNER, True, 0): "12",
        T.HoleKey(OWNER, False, 0): "a b",
        T.HoleKey(OWNER, False, 1): " 7",
    }
    assert T.match(_ARCHIVE, "another line", OWNER) is None


def test_the_last_hole_takes_the_continuation_lines_and_a_valueless_prefix_any_mark():
    """The last hole runs to the end, newlines too (a traceback after `execute() : {e}`); D2's "prefix not known" is
    one valueless hole that reads any mark."""
    failed = E.Template("fstring", (E.Literal("execute() : "), E.Hole(E.Name("e"))), None, (E.Hole(None),))
    text = "anything < x=1 > execute() : boom\nTraceback (most recent call last):\n  ..."
    found = T.match(failed, text, OWNER)
    assert found == {
        T.HoleKey(OWNER, True, 0): "anything < x=1 > ",
        T.HoleKey(OWNER, False, 0): "boom\nTraceback (most recent call last):\n  ...",
    }


def _literal(text: str) -> E.Template:
    return E.Template("fstring", (E.Literal(text),))


def _parts(*parts: object) -> E.Template:
    made = tuple(E.Literal(one) if isinstance(one, str) else one for one in parts)
    return E.Template("percent", made)  # type: ignore[arg-type]


_ALPHABET = "ab1 =,_*+-"
_BOUND = 5


def _common(first: E.Template, second: E.Template) -> list[str]:
    """Every text over a small alphabet, up to a length bound, that both regexes match whole."""
    one = re.compile(T.template_regex(first), re.S)
    two = re.compile(T.template_regex(second), re.S)
    return [
        text
        for size in range(_BOUND + 1)
        for text in ("".join(chars) for chars in itertools.product(_ALPHABET, repeat=size))
        if one.fullmatch(text) and two.fullmatch(text)
    ]


@pytest.mark.parametrize(
    "first, second, said",
    [
        (_literal("a=1"), _literal("a=1"), True),
        (_literal("a=1"), _literal("a=b"), False),
        (_literal("a=1"), _parts("a=", _hole("%d")), True),
        (_literal("a=b"), _parts("a=", _hole("%d")), False),
        (_parts("a", _hole()), _parts("b", _hole()), False),
        (_parts(_hole(), "a"), _parts(_hole(), "b"), False),
        (_parts(_hole("%d"), "="), _parts("a", _hole()), False),
        (_parts("=", _hole("%d")), _parts(_hole(), "a"), False),
        (_parts("a", _hole(), "b"), _parts("a", _hole(), "b", _hole()), None),
        (_parts("a", _hole()), _parts("ab", _hole()), None),
        (_parts(_hole("{:>5}"), "="), _parts("a", _hole()), None),
        (_parts(_hole("{:,d}"), "a"), _literal("1,1a"), True),
        (_parts(_hole("{:*>3d}"), "a"), _literal("**1a"), True),
        (_parts(_hole("{:=+4d}"), "a"), _literal("+  1a"), True),
    ],
)
def test_may_overlap_agrees_with_a_brute_force(first, second, said):
    """R437 9: True only where a common text exists, False only where none does (within the bound, over an alphabet
    holding ',' '_' '*' '+' '-'), None otherwise -- checked against the regexes, whose own soundness the grids below
    check against Python's output (R461: a brute force on the regexes alone carries a regex's error)."""
    assert T.may_overlap(first, second) is said
    assert T.may_overlap(second, first) is said
    common = _common(first, second)
    if said is True:
        assert common
    if said is False:
        assert not common


_VALUES = (0, 7, -42, 1234567)


def _spec_grid() -> list[str]:
    """Format specs of type d over fill x align x sign x '#' x '0' x width x grouping, the ones Python accepts."""
    specs = []
    for fill, align, sign, alt, zero, width, group in itertools.product(
        ("", " ", "0", "*", "x"), ("", "<", ">", "=", "^"), ("", "+", "-", " "), ("", "#"), ("", "0"), ("", "6"),
        ("", ",", "_"),
    ):
        if fill and not align:
            continue
        spec = f"{fill}{align}{sign}{alt}{zero}{width}{group}d"
        try:
            for value in _VALUES:
                format(value, spec)
        except ValueError:
            continue
        specs.append(spec)
    return specs


def test_every_text_python_prints_through_a_format_spec_matches_the_holes_regex():
    """R461: template_regex is sound against Python itself -- for every d-type spec of the grid, written as a .format
    hole and as an f-string hole, every text format() prints for 0, 7, -42 and 1234567 matches whole."""
    specs = _spec_grid()
    assert len(specs) > 500
    for spec in specs:
        by_format = E.Template("format", (E.Hole(E.Name("v"), written="{:" + spec + "}"),))
        by_fstring = E.Template("fstring", (E.Hole(E.Name("v"), None, E.Template("fstring", (E.Literal(spec),))),))
        for template in (by_format, by_fstring):
            pattern = re.compile(T.template_regex(template), re.S)
            for value in _VALUES:
                assert pattern.fullmatch(format(value, spec)), (spec, value, T.template_regex(template))


def test_every_text_python_prints_through_a_percent_format_matches_the_holes_regex():
    """R461: the same for %-formats: flags x width x precision x d / i / u."""
    count = 0
    for flags, width, precision, kind in itertools.product(
        ("", "-", "+", " ", "0", "#", "-+", "+0", "- "), ("", "5"), ("", ".3"), "diu"
    ):
        written = f"%{flags}{width}{precision}{kind}"
        pattern = re.compile(T.template_regex(E.Template("percent", (E.Hole(E.Name("v"), written=written),))), re.S)
        for value in _VALUES:
            assert pattern.fullmatch(written % value), (written, value)
            count += 1
    assert count > 400


def test_a_grouped_or_star_filled_or_equal_aligned_spec_is_read_as_python_prints_it():
    """R461's counter-cases, each printed by Python and matched: the regex refused them before the fix."""
    cases = [(",d", 1234567), ("_d", 1234567), (">6,d", 1234567), ("*>6d", 7), ("x^7d", -42), ("=+6d", 7), ("=6d", -42)]
    for spec, value in cases:
        template = E.Template("format", (E.Hole(E.Name("v"), written="{:" + spec + "}"), E.Literal(" rows")))
        assert T.match(template, format(value, spec) + " rows", OWNER) is not None, spec
    assert T.may_overlap(_parts(_hole("{:,d}"), " rows"), _literal("1,234 rows")) is True
