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


# --- the optional mark (Hole.after; the auditor's R482 2, R483 2) ---


def _logwrapper_line(mark: str, message: str) -> str:
    """A line's message region as LogWrapper writes it: ``prefix + " " + message`` where the prefix is not "", the
    message alone where it is (pandacommon's LogWrapper.info)."""
    return mark + " " + message if mark != "" else message


def _optional(parts: tuple, style: str = "concat") -> E.Template:
    return E.Template(style, parts, None, (E.Hole(E.Name("mark"), after=" "),))


@pytest.mark.parametrize("mark", ["", "abc", "abc ", "a b", " lead", "PandaID=7"])
def test_an_optional_mark_matches_every_line_logwrapper_writes_and_match_gives_its_value(mark):
    """R483 2: a mark "" (no blank), a text, a text ending in its own blank -- each line matches, and match gives the
    mark without the blank LogWrapper adds, "" for none: a reader strips nothing."""
    template = _optional((E.Literal("done"),))
    found = T.match(template, _logwrapper_line(mark, "done"), OWNER)
    assert found == {T.HoleKey(OWNER, True, 0): mark}


def test_an_optional_mark_before_a_message_that_begins_with_a_hole_splits_by_the_first_way_that_matches():
    """The ambiguity of adjacent holes, stated (template_regex's docstring): every line matches, and the captures
    print the line again; where two splits print it, the one read may not be the one written."""
    template = _optional((E.Hole(E.Name("y")), E.Literal(" end")))
    for mark, value in (("", "7"), ("abc", "7"), ("abc", "x y"), ("", "abc 7")):
        line = _logwrapper_line(mark, value + " end")
        found = T.match(template, line, OWNER)
        assert found is not None, line
        read_mark, read_value = found[T.HoleKey(OWNER, True, 0)], found[T.HoleKey(OWNER, False, 0)]
        assert _logwrapper_line(read_mark, read_value + " end") == line
    found = T.match(template, "abc 7 end", OWNER)
    # though a mark "" and a value "abc 7" print it too
    assert found == {T.HoleKey(OWNER, True, 0): "abc", T.HoleKey(OWNER, False, 0): "7"}


def test_an_optional_hole_round_trips_in_json_and_every_other_hole_writes_as_before():
    template = _optional((E.Literal("done"),))
    written = E.to_json(template)
    assert written["prefix"][0]["hole"]["after"] == " "
    assert E.from_json(written) == template
    plain = E.to_json(_ARCHIVE)
    assert all("after" not in part["hole"] for part in plain["prefix"] + plain["parts"] if "hole" in part)
    for bad in ("", 3):
        broken = E.to_json(template)
        broken["prefix"][0]["hole"]["after"] = bad
        with pytest.raises(E.ExprFormError):
            E.from_json(broken)


def test_an_optional_integer_hole_at_the_start_is_not_read_as_digits_there():
    """may_overlap: an optional hole may print nothing, so a literal letter at the other's anchored start does not
    make the two disjoint."""
    mark = E.Hole(E.Name("n"), written="%d", after=" ")
    optional = E.Template("percent", (E.Literal("x"), _hole("%s")), None, (mark,))
    other = E.Template("percent", (E.Literal("x"), _hole("%s")))
    assert T.may_overlap(optional, other) is not False
    for template in (optional, other):
        assert re.fullmatch(T.template_regex(template), "x then", re.S)


# --- the sole split (sole_holes; the querier's 2f8384d3, the auditor's R484) ---

_INT = re.compile(T._INTEGER_HOLE)


def _every_split(template: E.Template, line: str) -> list[dict[int, object]]:
    """Every split of *line* the template allows, read by brute force (not by the regexes): per hole, by its place in
    the prefix-parts-suffix sequence, its (start, end) or "absent" (an optional hole that printed nothing)."""
    sequence = T._sequence(template)
    found: list[dict[int, object]] = []

    def walk(k: int, at: int, got: dict[int, object]) -> None:
        if k == len(sequence):
            if at == len(line):
                found.append(dict(got))
            return
        part = sequence[k][1]
        if isinstance(part, E.Literal):
            if line.startswith(part.text, at):
                walk(k + 1, at + len(part.text), got)
            return
        if part.after is not None:
            walk(k + 1, at, {**got, k: "absent"})
        for end in range(at, len(line) + 1):
            if T._integer(part) and not _INT.fullmatch(line[at:end]):
                continue
            after = part.after or ""
            if line.startswith(after, end):
                walk(k + 1, end + len(after), {**got, k: (at, end)})

    walk(0, 0, {})
    return found


def _keys(template: E.Template) -> dict[int, T.HoleKey]:
    return T.hole_keys(template, OWNER)


def test_a_sole_hole_is_placed_alike_by_every_split_of_the_line():
    """Soundness, against a brute force of every split: over every template of up to three parts drawn from literals,
    any-text holes, integer holes and optional marks, and every line of up to five characters it matches, each hole
    sole_holes signs is placed at one span (or absent) by every split.  It also signs most of the holes that are."""
    pieces = [E.Literal("a"), E.Literal(" "), E.Literal("a "), E.Literal("1"), _hole(), _hole("%d"),
              E.Hole(E.Name("v"), after=" ")]  # fmt: skip
    pairs = signed = unique_total = 0
    for size in range(1, 4):
        for parts in itertools.product(pieces, repeat=size):
            if not any(isinstance(one, E.Hole) for one in parts):
                continue
            template = E.Template("percent", tuple(parts))
            keys = _keys(template)
            for length in range(0, 6):
                for chars in itertools.product("a 1", repeat=length):
                    line = "".join(chars)
                    splits = _every_split(template, line)
                    said = T.sole_holes(template, line, OWNER)
                    if not splits:
                        assert said == frozenset(), (parts, line)
                        continue
                    pairs += 1
                    unique = {keys[i] for i in keys if len({str(one[i]) for one in splits}) == 1}
                    assert said <= unique, (parts, line, sorted(said - unique, key=str))
                    signed += len(said)
                    unique_total += len(unique)
    assert pairs > 10_000 and signed > 0.6 * unique_total


def test_the_querier_s_three_shapes_get_no_sign_where_the_split_is_not_one():
    """2f8384d3: adjacent holes; a literal that may occur inside a hole's value; the optional mark before a hole."""
    adjacent = E.Template("fstring", (E.Literal("x="), E.Hole(E.Name("a")), E.Hole(E.Name("b"))))
    assert T.sole_holes(adjacent, "x=12", OWNER) == frozenset()
    inner = E.Template("fstring", (E.Hole(E.Name("a")), E.Literal("="), E.Hole(E.Name("b"))))
    assert T.sole_holes(inner, "k=v=w", OWNER) == frozenset()
    assert T.sole_holes(inner, "k=v", OWNER) == {T.HoleKey(OWNER, False, 0), T.HoleKey(OWNER, False, 1)}
    marked = _optional((E.Hole(E.Name("y")), E.Literal(" end")))
    assert T.sole_holes(marked, "abc 7 end", OWNER) == frozenset()  # mark "abc" with 7, or no mark with "abc 7"
    # one split only: no mark and "7" (a mark "7" would print "7 " then the message, "7  end")
    assert T.sole_holes(marked, "7 end", OWNER) == {T.HoleKey(OWNER, True, 0), T.HoleKey(OWNER, False, 0)}
    assert T.match(marked, "7 end", OWNER) == {T.HoleKey(OWNER, True, 0): "", T.HoleKey(OWNER, False, 0): "7"}
    after_literal = _optional((E.Literal("done "), E.Hole(E.Name("y"))))
    assert T.sole_holes(after_literal, "abc done 7", OWNER) == {T.HoleKey(OWNER, True, 0), T.HoleKey(OWNER, False, 0)}


def test_an_ordinary_record_line_is_sole_in_every_hole():
    found = T.match(_ARCHIVE, "archiveJob < PandaID=12 > status=running n=5", OWNER)
    assert found is not None
    assert T.sole_holes(_ARCHIVE, "archiveJob < PandaID=12 > status=running n=5", OWNER) == set(found)
    assert T.sole_holes(_ARCHIVE, "no such line", OWNER) == frozenset()


# --- the suffix (spec 7.4 v0.44.7): what the logger writes after the message --------------------------------------

_MEMORY = (E.Literal(" (mem usage "), E.Hole(None, written="{0}"), E.Literal(" MB)"))


def test_a_suffix_is_read_after_the_message_and_its_holes_keyed_apart():
    """LogWrapper's memory figure after the message (seeMem): the suffix's hole is keyed in_suffix, numbered from 0
    within the suffix; the message's holes keep their numbers; the suffix's hole is the last, so it runs to the end."""
    held = E.Template("fstring", (E.Literal("got "), E.Hole(E.Name("n")), E.Literal(" rows")), None,
                      (E.Literal("PandaID="), E.Hole(E.Name("job")), E.Literal(" ")), _MEMORY)  # fmt: skip
    line = "PandaID=12 got 3 rows (mem usage 512 MB)"
    assert T.match(held, line, OWNER) == {
        T.HoleKey(OWNER, True, 0): "12",
        T.HoleKey(OWNER, False, 0): "3",
        T.HoleKey(OWNER, False, 0, True): "512",
    }
    assert T.sole_holes(held, line, OWNER) == set(T.hole_keys(held, OWNER).values())
    assert T.match(held, "PandaID=12 got 3 rows", OWNER) is None  # the suffix is not optional in its record
    assert T.literals(held) == ["PandaID=", " ", "got ", " rows", " (mem usage ", " MB)"]
    with pytest.raises(ValueError):
        T.HoleKey(OWNER, True, 0, True)


def test_a_message_ending_in_a_hole_before_the_suffix_keeps_its_sole_capture():
    """The record with the suffix: the message's last hole stops at the suffix's literal, so it is sole where the
    literal occurs once; a line with the literal twice is not."""
    held = E.Template("fstring", (E.Literal("done "), E.Hole(E.Name("x"))), None, (), _MEMORY)
    assert T.sole_holes(held, "done abc (mem usage 7 MB)", OWNER) == {
        T.HoleKey(OWNER, False, 0), T.HoleKey(OWNER, False, 0, True)}  # fmt: skip
    assert T.HoleKey(OWNER, False, 0) not in T.sole_holes(held, "done a (mem usage 1 MB) (mem usage 7 MB)", OWNER)


# --- the required-literals pre-test (R1262 3, the auditor's R1267) --------------------------------------------------


def _pretest_templates() -> list[E.Template]:
    """Overlapping literals ("ab" then "b"), an integer hole and an optional hole beside a literal, a suffix after a
    message hole, and adjacent holes before a suffix (the shape that stalled on real lines, R1249)."""
    return [
        _ARCHIVE,
        _parts("ab", _hole(), "b"),
        _parts(_hole(), "ab", _hole(), "b"),
        _parts("n=", _hole("%d"), " rows"),
        _optional((E.Literal("x"), _hole(), E.Literal("y"))),
        E.Template("fstring", (E.Literal("done "), E.Hole(E.Name("x"))), None, (), _MEMORY),
        E.Template("fstring", (_hole(), E.Literal(" "), _hole()), None, (E.Hole(None),), _MEMORY),
    ]


def _pretest_lines() -> list[str]:
    grid = ["".join(one) for size in range(6) for one in itertools.product("ab y7", repeat=size)]
    return grid + [
        "abb", "abab", "n=12 rows", "n= rows", "n=x rows", "xzy", "m xzy", "xy", "abc y", "y abc x",
        "archiveJob < PandaID=12 > status=a n=5", "archiveJob < PandaID=12 > status=a n=",
        "done abc (mem usage 7 MB)", "done abc (mem usage 7 MB", "a b (mem usage 7 MB)", "a b (mem usage 7MB)",
        "w (mem usage 1 MB) (mem usage 2 MB)", "a  b (mem usage  MB)",
    ]


def _answers(templates: list[E.Template], lines: list[str]) -> list[object]:
    found: list[object] = []
    for template in templates:
        for line in lines:
            found.append((T.match(template, line, OWNER), sorted(map(repr, T.sole_holes(template, line, OWNER))),
                          T.may_overlap(_literal(line), template) if line else None))
    return found


def test_the_pre_test_is_false_only_where_the_regex_does_not_fullmatch():
    """may_fit is a necessary condition: wherever it says no, the regex finds no fullmatch -- on overlapping
    literals, an integer hole and an optional hole beside a literal, and at and off the anchored ends.  Both answers
    occur, so the check is not vacuous."""
    said = {True: 0, False: 0}
    for template in _pretest_templates():
        pattern = re.compile(T.template_regex(template), re.S)
        for line in _pretest_lines():
            fits = T.may_fit(template, line)
            said[fits] += 1
            if not fits:
                assert pattern.fullmatch(line) is None, (T.template_regex(template), line)
    assert said[True] and said[False]


def test_every_answer_is_the_same_with_and_without_the_pre_test(monkeypatch):
    """match, sole_holes (its present variants' after-texts too) and may_overlap answer alike with the pre-test and
    with it always passing; a pre-test broken by one character (each literal searched one place past the previous
    end) changes some answer, so the comparison sees a wrong pre-test (R1267 2's control)."""
    templates, lines = _pretest_templates(), _pretest_lines()
    with_pre = _answers(templates, lines)
    monkeypatch.setattr(T, "_possible", lambda texts, line, ends: True)
    assert _answers(templates, lines) == with_pre

    def off_by_one(texts: list[str], line: str, ends: tuple[str, str]) -> bool:
        if not (line.startswith(ends[0]) and line.endswith(ends[1])):
            return False
        at = 0
        for text in texts:
            found = line.find(text, at + 1 if at else 0)
            if found < 0:
                return False
            at = found + len(text)
        return True

    monkeypatch.setattr(T, "_possible", off_by_one)
    assert _answers(templates, lines) != with_pre


def test_the_compile_cache_answers_alike_cleared_and_warm():
    """_compiled holds compiled patterns only: answers read on a cleared cache and again on the warm one are the
    same, and the cache is unbounded (R1267 3)."""
    templates, lines = _pretest_templates(), _pretest_lines()[-40:]
    T._compiled.cache_clear()
    cold = _answers(templates, lines)
    assert T._compiled.cache_info().currsize > 0
    assert _answers(templates, lines) == cold
    assert T._compiled.cache_info().maxsize is None


# --- sole_holes' placements without regexes (R1273 1, the auditor's R1274) ------------------------------------------


def _regex_spans(sequence: list, shown: dict, line: str, greedy: bool) -> dict[int, tuple[int, int]] | None:
    """The spans the replaced regexes gave: every hole any text, lazy (.*?) or greedy (.*), its after-text behind it
    -- re's own answer, the oracle for _hole_spans."""
    holes, out = [], []
    for i, (_, part) in enumerate(sequence):
        if isinstance(part, E.Literal):
            out.append(re.escape(part.text))
        elif shown.get(i, True):
            holes.append(i)
            out.append(("(.*)" if greedy else "(.*?)") + (re.escape(part.after) if part.after is not None else ""))
    found = re.fullmatch("".join(out), line, re.S)
    return None if found is None else {i: found.span(group) for group, i in enumerate(holes, start=1)}


def _span_templates() -> list[E.Template]:
    """The pre-test's shapes, plus adjacent holes (two and three side by side, at the start, the middle and the end)
    and a run of holes split by one repeated literal (update_job's shape, R1249 S2)."""
    return [
        *_pretest_templates(),
        _parts(_hole(), _hole(), "a", _hole()),
        _parts("a", _hole(), _hole(), _hole(), "b"),
        _parts("b", _hole(), _hole()),
        _parts(_hole(), ", ", _hole(), ", ", _hole(), ", ", _hole()),
        _optional((_hole(), E.Literal("y"), _hole())),
        _optional((E.Literal("x"),)),
        _optional((E.Literal("ab"),)),
        _optional((E.Literal("done"),)),
    ]


def _every_variant(template: E.Template):
    sequence = T._sequence(template)
    optional = [i for i, (_, part) in enumerate(sequence) if isinstance(part, E.Hole) and part.after is not None]
    for present in itertools.product((False, True), repeat=len(optional)):
        yield sequence, dict(zip(optional, present, strict=True))


def test_the_placement_chain_gives_re_s_lazy_and_greedy_spans():
    """Each variant's lazy and greedy hole spans, by the find / rfind chain, equal re's own on every generated line --
    overlapping literals, anchored ends, adjacent holes, an optional hole with and without its after-text, a repeated
    separator; both outcomes occur (some lines match, some do not)."""
    matched = 0
    lines = _pretest_lines() + ["7, 7, 7, 7", "7, , 7, 7, 7, 7", "a , b", "ab b", "bb", "yxy", "m y n",
                                "a bxzy", "ab xzy", "m n xy", "a b y", " xy", "m  x y",  # after-text apart from x
                                "x x", "xx", "x", "ab ab", "abXab", "done done"]  # a lone literal at both ends
    for template in _span_templates():
        for sequence, shown in _every_variant(template):
            tokens = T._variant(sequence, shown)
            for line in lines:
                for greedy in (False, True):
                    said = T._hole_spans(tokens, line, greedy)
                    assert said == _regex_spans(sequence, shown, line, greedy), (template, shown, line, greedy)
                    matched += said is not None
    assert matched


def test_a_greedy_chain_off_by_one_is_seen(monkeypatch):
    """R1274's control: the greedy chain searching one place short of the next literal changes some span."""
    original = T._placed

    def short(texts, line, anchored, greedy=False):
        if not greedy:
            return original(texts, line, anchored, greedy)
        until, places = len(line) - 1, [0] * len(texts)
        for i in range(len(texts) - 1, -1, -1):
            found = line.rfind(texts[i], 0, max(until, 0))
            if found < 0:
                return None
            places[i], until = found, found
        return places

    monkeypatch.setattr(T, "_placed", short)
    lines = _pretest_lines()
    differs = any(T._hole_spans(T._variant(sequence, shown), line, True) != _regex_spans(sequence, shown, line, True)
                  for template in _span_templates() for sequence, shown in _every_variant(template) for line in lines)
    assert differs


def test_adjacent_holes_lazy_first_empty_greedy_last_empty():
    """re's order for holes side by side: lazily the first is empty, greedily the last is."""
    template = _parts("a", _hole(), _hole(), "b")
    tokens = T._variant(T._sequence(template), {})
    assert T._hole_spans(tokens, "axyb", False) == {1: (1, 1), 2: (1, 3)}
    assert T._hole_spans(tokens, "axyb", True) == {1: (1, 3), 2: (3, 3)}


def test_an_after_text_and_the_literal_after_it_are_placed_together():
    """A shown mark's after-text and the message's first literal have no hole between: they stand side by side, so a
    line whose blank and "x" are apart does not match (re's answer), though each is found alone."""
    template = _optional((E.Literal("x"), _hole(), E.Literal("y")))
    sequence = T._sequence(template)
    shown = {0: True}
    assert T._hole_spans(T._variant(sequence, shown), "a bxzy", False) is None
    assert _regex_spans(sequence, shown, "a bxzy", False) is None
    assert T._hole_spans(T._variant(sequence, shown), "a xzy", False) == {0: (0, 1), 2: (3, 4)}


def test_literals_side_by_side_across_places_are_placed_together():
    """R1280 1: a prefix's last literal and the message's first, and the message's last and the suffix's first, have
    no hole between in the line: _variant merges across the place boundary, and the spans are re's."""
    held = E.Template("fstring", (E.Literal("done "), E.Hole(E.Name("n")), E.Literal(" rows")), None,
                      (E.Literal("PandaID="), E.Hole(E.Name("job")), E.Literal(" > ")), _MEMORY)  # fmt: skip
    sequence = T._sequence(held)
    tokens = T._variant(sequence, {})
    assert [value for kind, value in tokens if kind == "lit"] == ["PandaID=", " > done ", " rows (mem usage ", " MB)"]
    for line in ("PandaID=1 > done 2 rows (mem usage 3 MB)", "PandaID=1 > x done 2 rows (mem usage 3 MB)",
                 "PandaID=1 > done 2 rows x (mem usage 3 MB)", "PandaID=1 >done 2 rows (mem usage 3 MB)"):
        for greedy in (False, True):
            assert T._hole_spans(tokens, line, greedy) == _regex_spans(sequence, {}, line, greedy), (line, greedy)
    assert T._hole_spans(tokens, "PandaID=1 > x done 2 rows (mem usage 3 MB)", False) is None


def test_an_absent_optional_hole_joins_the_literals_on_its_two_sides():
    """R1280 2: with the mark left out its after-text goes too, so "<" and "x" stand side by side in that variant only;
    the shown variant keeps the hole and its blank between them.  Both variants' spans are re's."""
    template = E.Template("concat", (E.Literal("x"), _hole()), None, (E.Literal("<"), E.Hole(E.Name("m"), after=" ")))
    sequence = T._sequence(template)
    absent, shown = {1: False}, {1: True}
    assert [value for kind, value in T._variant(sequence, absent) if kind == "lit"] == ["<x"]
    assert [value for kind, value in T._variant(sequence, shown) if kind == "lit"] == ["<", " x"]
    for line in ("<x7", "<a x7", "< x7", "<ax7", "<a  x7", "<a xx", "x7"):
        for variant in (absent, shown):
            for greedy in (False, True):
                assert T._hole_spans(T._variant(sequence, variant), line, greedy) == _regex_spans(
                    sequence, variant, line, greedy), (line, variant, greedy)


def test_a_lone_literal_at_both_ends_must_be_the_whole_line():
    """R1289: a variant with no hole is one literal anchored at both ends -- the line must be that literal, not start
    and end with two of its occurrences; both chains, and sole_holes' answer equal to re's."""
    for line, text in (("x x", "x"), ("abXab", "ab"), ("ab ab", "ab"), ("done done", "done")):
        assert T._placed([text], line, (True, True)) is None
        assert T._placed([text], line, (True, True), greedy=True) is None
        assert re.fullmatch(re.escape(text), line) is None
    assert T._placed(["x"], "x", (True, True)) == [0] == T._placed(["x"], "x", (True, True), greedy=True)
    for text, line in (("x", "x x"), ("done", "done done"), ("ab", "ab ab")):
        template = _optional((E.Literal(text),))
        sequence = T._sequence(template)
        for shown in ({0: False}, {0: True}):
            for greedy in (False, True):
                assert T._hole_spans(T._variant(sequence, shown), line, greedy) == _regex_spans(
                    sequence, shown, line, greedy), (text, line, shown, greedy)
        assert T.sole_holes(template, line, OWNER) == {T.HoleKey(OWNER, True, 0)}
