"""core.evaluator.renderings (7.6b1a): one chain of bindings read off FlowView into style ``sql`` Templates, each
literal at its writing statement, carried by the run's own statements -- today's texts_at rules, on synthetic code."""

import ast
import textwrap

import pytest

from bamboo.codemap.core import texts as T
from bamboo.codemap.core.corpus import read_modules
from bamboo.codemap.core.evaluator.renderings import (
    ASSUMED,
    FRAGMENT,
    Hooks,
    renderings,
)
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import DefKey, Module, Span
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")


def _view(source: str) -> FlowView:
    return FlowView(read_modules([(M, textwrap.dedent(source).encode())]))


def _stmt(view: FlowView, line: int) -> Span:
    """The outermost statement starting at *line*."""
    for node in ast.walk(view.index.trees[M]):
        if isinstance(node, ast.stmt) and node.lineno == line:
            return Span(M, node.lineno, node.col_offset, node.end_lineno or node.lineno, node.end_col_offset or 0)
    raise AssertionError(f"no statement at {line}")


def _executed(view: FlowView) -> Span:
    """The first argument of the one ``cur.execute(...)`` call."""
    for node in ast.walk(view.index.trees[M]):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "execute":
            arg = node.args[0]
            return Span(M, arg.lineno, arg.col_offset, arg.end_lineno or arg.lineno, arg.end_col_offset or 0)
    raise AssertionError("no execute call")


def _read(source: str, **hooks):
    view = _view(source)
    return view, renderings(view, _executed(view), Hooks(DefKey(M, "f"), **hooks))


def _one(source: str, **hooks):
    view, got = _read(source, **hooks)
    assert got.complete and len(got.templates) == 1, got
    return view, T.reading(got.templates[0])


def _places(view: FlowView, read: T.Reading) -> list:
    """Each piece as (text, kind, the line of its statement or None), the statement checked to be *view*'s."""
    out = []
    for piece in read.pieces:
        if piece.span is not None:
            assert view.statement_of(piece.span) == piece.span  # a literal's place is its writing statement
        out.append((read.text[piece.start : piece.end], piece.kind, piece.span.line if piece.span else None))
    return out


def test_a_constant_is_one_literal_at_its_statement_carried_by_it() -> None:
    view, read = _one(
        """\
        def f(cur):
            cur.execute("SELECT 1 FROM dual")
        """
    )
    assert read.text == "SELECT 1 FROM dual"
    assert _places(view, read) == [("SELECT 1 FROM dual", "literal", 2)]
    assert read.via == (_stmt(view, 2),)


def test_a_chain_of_assignments_and_augmented_adds_keeps_each_writer() -> None:
    view, read = _one(
        """\
        def f(cur):
            sql = "SELECT a "
            sql += "FROM t"
            cur.execute(sql)
        """
    )
    assert read.text == "SELECT a FROM t"
    assert _places(view, read) == [("SELECT a ", "literal", 2), ("FROM t", "literal", 3)]
    assert read.via == (_stmt(view, 2), _stmt(view, 3))


def test_a_read_two_bindings_reach_is_several_and_not_drawn() -> None:
    _, got = _read(
        """\
        def f(cur, c):
            if c:
                sql = "SELECT a FROM t"
            else:
                sql = "SELECT b FROM t"
            cur.execute(sql)
        """
    )
    assert got.templates == () and not got.complete and got.why == ("several: sql",)


def test_a_parameter_with_no_default_is_a_hole_carried_by_nothing() -> None:
    view, read = _one(
        """\
        def f(cur, table):
            cur.execute(f"SELECT a FROM {table}")
        """
    )
    assert read.text == "SELECT a FROM {}"
    assert _places(view, read) == [("SELECT a FROM ", "literal", 2), ("{}", "hole", None)]
    assert read.via == (_stmt(view, 2),)


def test_a_parameter_with_a_default_and_a_loop_grown_text_are_several() -> None:
    _, with_default = _read(
        """\
        def f(cur, table="t"):
            cur.execute("SELECT a FROM " + table)
        """
    )
    assert with_default.why == ("several: table",)
    _, grown = _read(
        """\
        def f(cur, names):
            sql = "SELECT 1"
            for name in names:
                sql += ", " + name
            cur.execute(sql)
        """
    )
    assert grown.why == ("several: sql",)


def test_a_fragment_the_run_s_own_augmented_add_appends_stays_a_hole_with_its_reason() -> None:
    source = """\
        def f(cur, where):
            sql = "SELECT a FROM t "
            sql += where
            cur.execute(sql)
        """
    view, read = _one(source)
    # today's _fragments_out cuts it (class (a) of today's); kept: a hole stands for any string (R287 1)
    assert read.text == "SELECT a FROM t {}"
    assert read.via == (_stmt(view, 2),)  # a value not known at all enters where it is read: no carrier
    _, got = _read(source)
    (hole,) = [part for part in got.templates[0].parts if isinstance(part, T.Hole)]
    assert hole.why == FRAGMENT


def test_format_and_percent_fill_their_fields_in_place() -> None:
    view, read = _one(
        """\
        def f(cur, name):
            sql = "SELECT {} FROM {table}".format(name, table="t")
            cur.execute(sql)
        """
    )
    assert read.text == "SELECT {} FROM t"
    # " FROM " and "t" are written at one statement and carried alike: one stretch, as today's pieces
    assert _places(view, read) == [("SELECT ", "literal", 2), ("{}", "hole", None), (" FROM t", "literal", 2)]
    view, read = _one(
        """\
        def f(cur):
            sql = "SELECT %s FROM t WHERE x LIKE 'a%%'" % ("a",)
            cur.execute(sql)
        """
    )
    assert read.text == "SELECT a FROM t WHERE x LIKE 'a%'"


def test_str_methods_change_the_text_as_today_s_sqleval_runs_them() -> None:
    view, read = _one(
        """\
        def f(cur, x):
            head = "  select a from t  "
            sql = head.strip().upper() + " WHERE b = :b".replace(":b", ":c")
            cur.execute(sql)
        """
    )
    assert read.text == "SELECT A FROM T WHERE b = :c"
    assert _places(view, read) == [("SELECT A FROM T", "literal", 2), (" WHERE b = :c", "literal", 3)]
    assert read.via == (_stmt(view, 2), _stmt(view, 3))
    view, read = _one(
        """\
        def f(cur, x):
            sql = ("SELECT a FROM t" + x).removeprefix("SELECT ")
            cur.execute(sql)
        """
    )
    assert read.text == "a FROM t{}"
    _, cut = _read(
        """\
        def f(cur, x):
            sql = (x + "SELECT a").removeprefix("{")
            cur.execute(sql)
        """
    )
    assert T.reading(cut.templates[0]).text == "{}"  # a slice through a hole is a hole


def test_a_join_of_a_display_places_items_at_the_display_and_separators_at_the_join() -> None:
    view, read = _one(
        """\
        def f(cur):
            names = ["a", "b"]
            sql = "SELECT " + ", ".join(names) + " FROM t"
            cur.execute(sql)
        """
    )
    assert read.text == "SELECT a, b FROM t"
    assert _places(view, read)[1:4] == [("a", "literal", 2), (", ", "literal", 3), ("b", "literal", 2)]


def test_a_join_of_a_list_grown_in_place_is_a_hole_the_join_made_carried_like_text() -> None:
    view, read = _one(
        """\
        def f(cur, x):
            names = ["a"]
            names.append(x)
            sql = "SELECT " + ",".join(names)
            cur.execute(sql)
        """
    )
    assert read.text == "SELECT {}"
    assert read.via == (_stmt(view, 4),)
    view, rendered = _read(
        """\
        def f(cur, x):
            names = ["a"]
            names.append(x)
            sql = "SELECT " + ",".join(names)
            cur.execute(sql)
        """
    )
    (hole,) = [part for part in rendered.templates[0].parts if isinstance(part, T.Hole)]
    assert hole.made and hole.why == "a join of a list built along paths"


def test_a_dict_display_read_by_a_constant_key_and_by_an_unknown_one() -> None:
    _, read = _one(
        """\
        def f(cur):
            tables = {"j": "jobs", "f": "files"}
            cur.execute("SELECT a FROM " + tables["f"])
        """
    )
    assert read.text == "SELECT a FROM files"
    _, got = _read(
        """\
        def f(cur, k):
            tables = {"j": "jobs", "f": "files"}
            cur.execute("SELECT a FROM " + tables[k])
        """
    )
    assert got.why == ("several: a mapping read by a key not known",)


def test_re_sub_keeps_untouched_text_in_place_and_puts_written_text_at_the_call() -> None:
    view, read = _one(
        """\
        import re

        def f(cur):
            sql = "SELECT a  FROM t"
            sql = re.sub("  ", " ", sql)
            cur.execute(sql)
        """
    )
    assert read.text == "SELECT a FROM t"
    assert _places(view, read) == [("SELECT a", "literal", 4), (" ", "literal", 5), ("FROM t", "literal", 4)]


def test_a_callee_s_return_is_read_in_the_callee_with_what_the_call_hands_it() -> None:
    source = """\
        def q(table, cols="a"):
            return "SELECT " + cols + " FROM " + table

        def f(cur):
            cur.execute(q("t"))
        """
    view = _view(source)
    targets = {"q": [(DefKey(M, "q"), "instance")]}

    def callees(site):
        return targets["q"] if site.span.line == 5 else []

    read = T.reading(renderings(view, _executed(view), Hooks(DefKey(M, "f"), callees=callees)).templates[0])
    assert read.text == "SELECT a FROM t"
    # the callee's literals are where the callee wrote them; the run's own statement carries what it handed
    assert _places(view, read) == [
        ("SELECT ", "literal", 2), ("a", "literal", 1), (" FROM ", "literal", 2), ("t", "literal", 5)
    ]  # fmt: skip
    assert read.via == (_stmt(view, 5),)
    shallow = renderings(view, _executed(view), Hooks(DefKey(M, "f"), callees=callees), hops=0)
    assert T.reading(shallow.templates[0]).text == "{}"  # past the hops: a hole


def test_a_call_with_no_single_target_is_a_hole() -> None:
    _, read = _one(
        """\
        def f(cur, obj):
            cur.execute(obj.query())
        """
    )
    assert read.text == "{}"


def test_an_augmented_add_carries_only_what_it_appends() -> None:
    view, read = _one(
        """\
        def f(cur):
            table = "jobs"
            sql = f"DELETE FROM {table} "
            sql += "WHERE a = :a"
            other = sql + " AND b = :b"
            cur.execute(other)
        """
    )
    assert read.text == "DELETE FROM jobs WHERE a = :a AND b = :b"
    # first seen over the stretches' ways: "DELETE FROM " (3, 5), "jobs" (2, 3, 5), "WHERE a = :a" (4, 5), ... --
    # the += at 4 does not carry what was there before it (today's Build.via order)
    assert read.via == (_stmt(view, 3), _stmt(view, 5), _stmt(view, 2), _stmt(view, 4))


def test_writes_a_later_augmented_add_keeps_are_one_chain_a_branch_s_are_two() -> None:
    view, read = _one(
        """\
        def f(cur):
            sql = "SELECT a "
            sql += "FROM t "
            sql += "WHERE b = :b"
            cur.execute(sql)
        """
    )
    assert read.text == "SELECT a FROM t WHERE b = :b"
    assert read.via == (_stmt(view, 2), _stmt(view, 3), _stmt(view, 4))
    _, got = _read(
        """\
        def f(cur, c):
            sql = "SELECT a FROM t"
            if c:
                sql += " WHERE b = :b"
            cur.execute(sql)
        """
    )
    assert got.why == ("several: sql",)
    _, got = _read(
        """\
        def f(cur, c):
            sql = "SELECT a FROM t"
            if c:
                sql += " WHERE b = :b"
            sql += " ORDER BY a"
            cur.execute(sql)
        """
    )
    assert got.why == ("several: sql",)  # the earlier += reads two writes


def test_format_reads_a_text_built_in_several_statements_and_unescapes_braces() -> None:
    view, read = _one(
        """\
        def f(cur, x):
            sql = "SELECT a FROM {0} "
            sql += "WHERE b = {1} AND c = '{{x}}'"
            cur.execute(sql.format("t", x))
        """
    )
    assert read.text == "SELECT a FROM t WHERE b = {} AND c = '{x}'"
    assert _places(view, read) == [
        ("SELECT a FROM ", "literal", 2), ("t", "literal", 4), (" ", "literal", 2), ("WHERE b = ", "literal", 3),
        ("{}", "hole", None), (" AND c = '{x}'", "literal", 3),
    ]  # fmt: skip
    _, got = _read(
        """\
        def f(cur):
            sql = "SELECT a FROM {0} "
            sql += "WHERE b = 1"
            for table in ["t", "u"]:
                cur.execute(sql.format(table))
        """
    )
    assert got.why == ("several: table",)  # a loop target's items: b1b's


def test_a_hole_in_a_format_s_text_takes_no_field_and_the_reading_says_it_assumed_so() -> None:
    _, rendered = _read(
        """\
        def f(cur, u):
            cur.execute(("SELECT a FROM t WHERE " + u + " x={}").format("a", "b"))
        """
    )
    assert T.reading(rendered.templates[0]).text == "SELECT a FROM t WHERE {} x=a"  # as Python, and today's
    assert rendered.complete and rendered.why == (ASSUMED + "a format's text holds a hole whose value holds no brace",)


def test_re_sub_runs_over_the_whole_text_so_a_match_across_two_parts_is_read() -> None:
    view, read = _one(
        """\
        import re

        def f(cur):
            head = "SELECT a "
            cur.execute(re.sub(r"\\s+", " ", head + "  FROM t"))
        """
    )
    assert read.text == "SELECT a FROM t"
    # every blank run is a match (a single blank too), written at the call; "FROM t" was written at that statement
    # too, so the stretches of one place run together (today's pieces, checked on today's texts_at)
    assert _places(view, read) == [("SELECT", "literal", 4), (" ", "literal", 5), ("a", "literal", 4), (" FROM t", "literal", 5)]


def test_a_callee_that_can_return_none_is_two_texts_and_one_that_only_does_is_a_hole() -> None:
    view = _view(
        """\
        def maybe(a):
            if a:
                return "t1"

        def none_only():
            return

        def f(cur, a):
            cur.execute("SELECT a FROM " + maybe(a))

        def g(cur):
            cur.execute("SELECT a FROM " + none_only())
        """
    )
    targets = {9: DefKey(M, "maybe"), 12: DefKey(M, "none_only")}

    def callees(site):
        return [(targets[site.span.line], "instance")] if site.span.line in targets else []

    texts = [
        node.args[0]
        for node in ast.walk(view.index.trees[M])
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "execute"
    ]
    spans = [Span(M, one.lineno, one.col_offset, one.end_lineno or 0, one.end_col_offset or 0) for one in texts]
    spans.sort(key=lambda one: one.line)
    in_f = renderings(view, spans[0], Hooks(DefKey(M, "f"), callees=callees))
    assert in_f.why == ("several: maybe (and None)",)  # "t1" or "None": b1b's (today draws both)
    in_g = renderings(view, spans[1], Hooks(DefKey(M, "g"), callees=callees))
    assert T.reading(in_g.templates[0]).text == "SELECT a FROM {}"


def test_an_augmented_add_in_a_try_body_whose_handler_reaches_the_read_is_several() -> None:
    _, got = _read(
        """\
        def f(cur, g):
            sql = "SELECT a FROM t"
            try:
                sql += g()
            except Exception:
                pass
            cur.execute(sql)
        """
    )
    assert got.why == ("several: sql",)  # "SELECT a FROM t" runs when g raises


@pytest.mark.xfail(strict=True, reason="core reaching does not take a suppressing with's exit (R287 2): switch (1)")
def test_a_with_whose_manager_suppresses_lets_the_earlier_binding_reach_the_read() -> None:
    _, got = _read(
        """\
        import contextlib

        def f(cur, a):
            sql = "SELECT 1 FROM t"
            with contextlib.suppress(ValueError):
                if a:
                    raise ValueError("a")
                sql = "SELECT 2 FROM t"
            cur.execute(sql)
        """
    )
    assert got.why == ("several: sql",)
