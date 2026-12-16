"""core.evaluator.renderings (7.6b1a): one chain of bindings read off FlowView into style ``sql`` Templates, each
literal at its writing statement, carried by the run's own statements -- today's texts_at rules, on synthetic code."""

import ast
import textwrap
from typing import Optional

import pytest

from bamboo.codemap.core import texts as T
from bamboo.codemap.core.corpus import read_modules
from bamboo.codemap.core.evaluator import NOT_KNOWN
from bamboo.codemap.core.evaluator import renderings as rendering_module
from bamboo.codemap.core.evaluator.renderings import (
    ASSUMED,
    COVERED,
    FRAGMENT,
    Hooks,
    renderings,
)
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import AttributeKey, DefKey, Module, Span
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


def _read(source: str, types: Optional[dict] = None, **hooks):
    """*source*'s execute read by renderings; *types*: a Name's classes by its id (mypy's, as the build hands them:
    R294 / R295), every other name of no type."""
    view = _view(source)
    if types is not None:
        hooks["name_types"] = _typed(view, types)
    return view, renderings(view, _executed(view), Hooks(DefKey(M, "f"), **hooks))


def _typed(view: FlowView, types: dict):
    def name_types(span: Span) -> Optional[tuple]:
        node = view._expr(span)
        return types.get(node.id) if isinstance(node, ast.Name) else None

    return name_types


def _one(source: str, **hooks):
    view, got = _read(source, **hooks)
    assert got.complete and len(got.templates) == 1, got
    return view, T.reading(got.templates[0])


def _texts(rendered) -> list[str]:
    """The texts of a Rendered, sorted."""
    return sorted(T.reading(one).text for one in rendered.templates)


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


def test_a_read_two_bindings_reach_is_one_chain_per_binding() -> None:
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
    assert got.complete and _texts(got) == ["SELECT a FROM t", "SELECT b FROM t"]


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


def test_a_str_default_is_the_default_or_a_hole_and_a_loop_grown_text_is_a_repeat_part() -> None:
    view, with_default = _read(
        """\
        def f(cur, table="t"):
            cur.execute("SELECT a FROM " + table)
        """
    )
    # the default, which a caller leaving the argument out runs, or what a caller hands (today's make_choice)
    assert _texts(with_default) == ["SELECT a FROM t", "SELECT a FROM {}"]
    default = next(one for one in with_default.templates if T.reading(one).text == "SELECT a FROM t")
    # written in the def (today's lit at the function), carried by no statement of the run
    assert _places(view, T.reading(default)) == [("SELECT a FROM ", "literal", 2), ("t", "literal", 1)]
    _, grown = _read(
        """\
        def f(cur, names):
            sql = "SELECT 1"
            for name in names:
                sql += ", " + name
            cur.execute(sql)
        """
    )
    # a name a for over an unknown sequence only appends to: one repeat part for the passes (3.3, today's marks);
    # zero passes listed apart, never drawn (UNKNOWN_EMPTY False)
    assert _texts(grown) == [f"SELECT 1{T.REPEAT_OPEN}, {{}}{T.REPEAT_CLOSE}"]
    assert [T.reading(one).text for one in grown.zero_passes] == ["SELECT 1"]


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
    assert got.why[:1] == ("several: a mapping read by a key not known",)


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


def test_writes_a_later_augmented_add_keeps_are_one_chain_a_branch_s_are_two_chains() -> None:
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
    assert _texts(got) == ["SELECT a FROM t", "SELECT a FROM t WHERE b = :b"]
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
    assert _texts(got) == ["SELECT a FROM t ORDER BY a", "SELECT a FROM t WHERE b = :b ORDER BY a"]  # the earlier += reads two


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
    # a known sequence's items: one pass each, so the call runs once per item (today unrolls it)
    assert _texts(got) == ["SELECT a FROM t WHERE b = 1", "SELECT a FROM u WHERE b = 1"]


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
    # "t1", or the None its end hands back read as "None": one per chain (today draws both)
    assert _texts(in_f) == ["SELECT a FROM None", "SELECT a FROM t1"]
    none_at = next(one for one in in_f.templates if T.reading(one).text.endswith("None"))
    assert _places(view, T.reading(none_at)) == [("SELECT a FROM ", "literal", 9), ("None", "literal", 1)]
    in_g = renderings(view, spans[1], Hooks(DefKey(M, "g"), callees=callees))
    assert T.reading(in_g.templates[0]).text == "SELECT a FROM {}"


def test_an_augmented_add_in_a_try_body_whose_handler_reaches_the_read_is_two_chains() -> None:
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
    assert _texts(got) == ["SELECT a FROM t", "SELECT a FROM t{}"]  # "SELECT a FROM t" runs when g raises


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
    assert _texts(got) == ["SELECT 1 FROM t", "SELECT 2 FROM t"]


def test_a_statement_putting_a_text_into_the_name_holding_it_carries_nothing_new() -> None:
    view, got = _read(
        """\
        def f(cur, c):
            sql = "UPDATE t SET "
            sql += "a=1,"
            if c:
                sql += "b=:b,"
            sql = sql[:-1]
            sql += " WHERE k=:k"
            cur.execute(sql)
        """
    )
    # `sql = sql[:-1]` puts sql's own pieces back into sql: no carrier (today's sqleval.carried); checked on today's
    # texts_at: via [2, 3, 7] and [2, 3, 5, 7]
    vias = sorted((T.reading(one).text, [v.line for v in T.reading(one).via]) for one in got.templates)
    assert vias == [("UPDATE t SET a=1 WHERE k=:k", [2, 3, 7]), ("UPDATE t SET a=1,b=:b WHERE k=:k", [2, 3, 5, 7])]


def test_a_number_added_is_arithmetic_not_text() -> None:
    _, read = _one(
        """\
        def f(cur, n):
            cur.execute(f"SELECT a FROM t WHERE rownum<={n + 1}")
        """
    )
    assert read.text == "SELECT a FROM t WHERE rownum<={}"  # never "...{}1": n + 1 is a number read at run time
    _, read = _one(
        """\
        def f(cur):
            cur.execute(f"SELECT a FROM t WHERE rownum<={8 + 1}")
        """
    )
    assert read.text == "SELECT a FROM t WHERE rownum<=9"


def test_a_number_added_reads_the_write_its_chain_chose() -> None:
    _, got = _read(
        """\
        def f(cur, n):
            try:
                n = int(n)
            except ValueError:
                n = 8
            cur.execute(f"SELECT a FROM t WHERE rownum<={n + 1}")
        """
    )
    assert _texts(got) == ["SELECT a FROM t WHERE rownum<=9", "SELECT a FROM t WHERE rownum<={}"]  # as today's two


# --- 3.2b's pruning (b1b): a chain is dropped only where truth says its constraints cannot all hold


def test_two_appends_under_one_test_are_taken_together() -> None:
    _, got = _read(
        """\
        def f(cur, x):
            a = "SELECT 1 FROM t1 WHERE 1=1"
            b = " UNION SELECT 1 FROM t2 WHERE 1=1"
            if x is not None:
                a += " AND x=:x"
                b += " AND x=:x"
            cur.execute(a + b)
        """
    )
    # a chain taking a's += and skipping b's has (a) x is not None and (b) not(x is not None): one test both ways
    assert _texts(got) == [
        "SELECT 1 FROM t1 WHERE 1=1 AND x=:x UNION SELECT 1 FROM t2 WHERE 1=1 AND x=:x",
        "SELECT 1 FROM t1 WHERE 1=1 UNION SELECT 1 FROM t2 WHERE 1=1",
    ]


def test_a_skipped_write_s_single_guard_fixes_its_arm_and_narrows_a_flag() -> None:
    _, got = _read(
        """\
        def f(cur, ids):
            s = ""
            go = True
            if ids:
                s = ":id1"
            else:
                go = False
            if go:
                cur.execute("SELECT 1 FROM t WHERE i IN (" + s + ")")
        """
    )
    # the chain of s = "" skips s = ":id1": not(ids) fixes the else arm, where go = False reaches `if go`
    assert _texts(got) == ["SELECT 1 FROM t WHERE i IN (:id1)"]


def test_an_early_return_above_the_call_rules_out_a_chain_needing_its_test() -> None:
    _, got = _read(
        """\
        def f(cur, a):
            sql = "SELECT 1"
            if a:
                sql = "SELECT 2"
            if a:
                return
            cur.execute(sql)
        """,
        {"a": ("builtins.bool",)},
    )
    assert _texts(got) == ["SELECT 1"]  # (c): the call runs only where a is false


def test_a_skipped_write_in_the_try_body_holding_the_read_still_says_its_guard() -> None:
    _, got = _read(
        """\
        def f(cur, x):
            try:
                sql = "SELECT 1 FROM t1 "
                if x is not None:
                    sql += "AND x=:x "
                sql += "UNION SELECT 1 FROM t2 "
                if x is not None:
                    sql += "AND x=:x "
                cur.execute(sql)
            except Exception:
                return None
        """
    )
    # an exception before the second `+=` leaves the try body, the run with it: skipping it still means not(x...)
    assert _texts(got) == ["SELECT 1 FROM t1 AND x=:x UNION SELECT 1 FROM t2 AND x=:x ", "SELECT 1 FROM t1 UNION SELECT 1 FROM t2 "]


def test_a_skipped_write_in_a_try_body_the_read_is_outside_of_says_nothing() -> None:
    _, got = _read(
        """\
        def f(cur, x):
            sql = "SELECT 1"
            try:
                if x:
                    sql = "SELECT 2"
                g()
                if x:
                    sql = "SELECT 3"
            except Exception:
                pass
            cur.execute(sql)
        """
    )
    # g() may raise after "SELECT 2" with x true: "SELECT 2" runs although the later write's guard holds
    assert _texts(got) == ["SELECT 1", "SELECT 2", "SELECT 3"]


def test_a_test_in_a_loop_reading_only_names_bound_outside_it_is_one_atom() -> None:
    _, got = _read(
        """\
        def f(cur, flag, items):
            if flag:
                sql = "SELECT 1"
            else:
                sql = "SELECT 2"
            for _item in items:
                if flag:
                    cur.execute(sql)
        """,
        {"flag": ("builtins.bool",)},
    )
    assert _texts(got) == ["SELECT 1"]  # the call's guard reads flag, bound outside the loop: one atom


def test_a_test_in_a_loop_reading_a_name_the_loop_binds_says_nothing() -> None:
    _, got = _read(
        """\
        def f(cur, items, x):
            sql = "SELECT 0"
            for _item in items:
                if x:
                    sql = "SELECT 1"
                if not x:
                    cur.execute(sql)
                x = not x
        """
    )
    # x is bound in the loop: "SELECT 1" written on a pass with x true runs on the next, where x is false -- the
    # two tests are not one atom across passes, so the chain stays
    assert _texts(got) == ["SELECT 0", "SELECT 1"]


def test_a_test_and_its_negative_comparison_are_one_atom() -> None:
    _, got = _read(
        """\
        def f(cur, n):
            if n == -1:
                sql = "DELETE FROM t "
            else:
                sql = "UPDATE t SET n=:n "
            sql += "WHERE k=:k"
            if n != -1:
                cur.execute(sql)
        """,
        {"n": ("builtins.int",)},
    )
    assert _texts(got) == ["UPDATE t SET n=:n WHERE k=:k"]  # n == -1 and n != -1 on one chain cannot both hold


def test_a_flag_set_beside_a_skipped_write_decides_its_and() -> None:
    _, got = _read(
        """\
        def f(cur, task, dataset):
            sql = "SELECT a FROM t WHERE "
            use_and = False
            if task is not None:
                sql += "task=:task "
                use_and = True
            if dataset is not None:
                if use_and:
                    sql += "AND "
                sql += "dataset=:dataset "
            cur.execute(sql)
        """
    )
    # design 3.2a 1: the chain skipping the first `+=` gets not(task is not None), which fixes that arm and narrows
    # use_and to False -- no stray "AND"; the four texts Python runs, each once
    assert _texts(got) == [
        "SELECT a FROM t WHERE ",
        "SELECT a FROM t WHERE dataset=:dataset ",
        "SELECT a FROM t WHERE task=:task ",
        "SELECT a FROM t WHERE task=:task AND dataset=:dataset ",
    ]


def test_a_test_over_an_attribute_or_a_call_has_no_key() -> None:
    _, got = _read(
        """\
        def f(cur, obj):
            if obj.ready():
                sql = "SELECT 1"
            else:
                sql = "SELECT 2"
            if not obj.ready():
                cur.execute(sql)
        """
    )
    # obj.ready() may answer otherwise the second time: no key, so neither chain is ruled out (3.2b (a); R293)
    assert _texts(got) == ["SELECT 1", "SELECT 2"]


def test_a_not_equal_against_a_name_stays_its_own_atom() -> None:
    _, got = _read(
        """\
        def f(cur, a, b):
            if a == b:
                sql = "SELECT 1"
            else:
                sql = "SELECT 2"
            if a != b:
                cur.execute(sql)
        """
    )
    # no builtin constant on either side: a class may define __ne__ (R293 4), so `!=` is not read as `not ==`
    assert _texts(got) == ["SELECT 1", "SELECT 2"]


def test_a_skipped_write_in_an_inner_try_whose_handler_the_read_follows_says_nothing() -> None:
    _, got = _read(
        """\
        def f(cur, x, g):
            try:
                sql = "SELECT 1"
                try:
                    g()
                    if x:
                        sql = "SELECT 2"
                except ValueError:
                    pass
                cur.execute(sql)
            except Exception:
                return None
        """
    )
    # the inner try's body does not hold the read: g() raising there leaves "SELECT 1" to the read, x or not (R293 2)
    assert _texts(got) == ["SELECT 1", "SELECT 2"]


def test_a_name_over_a_mutable_value_keeps_no_key_across_two_tests() -> None:
    source = """\
        def f(cur, xs):
            if not xs:
                sql = "SELECT 1"
            else:
                sql = "SELECT 2"
            xs.append(1)
            if xs:
                cur.execute(sql)
        """
    # xs is a list: `not xs` and `xs` are not one atom across the append (it runs "SELECT 1": R294)
    assert _texts(_read(source, {"xs": ("builtins.list",)})[1]) == ["SELECT 1", "SELECT 2"]
    assert _texts(_read(source)[1]) == ["SELECT 1", "SELECT 2"]  # no type: unknown too (R295)
    assert _texts(_read(source, {"xs": ("builtins.tuple",)})[1]) == ["SELECT 1", "SELECT 2"]  # a tuple: not taken


def test_an_identity_test_keeps_its_key_whatever_the_type() -> None:
    _, got = _read(
        """\
        def f(cur, x):
            if x is None:
                sql = "SELECT 1"
            else:
                sql = "SELECT 2"
            x.append(1)
            if x is not None:
                cur.execute(sql)
        """,
        {"x": ("builtins.list", "builtins.None")},
    )
    assert _texts(got) == ["SELECT 2"]  # `is None` is identity: a change in place does not move it (R294's control)


def test_a_list_display_s_value_is_not_read_across_a_change_in_place() -> None:
    _, got = _read(
        """\
        def f(cur, x):
            xs = []
            if x:
                sql = "SELECT 1"
                xs.append(x)
            else:
                sql = "SELECT 2"
            if xs:
                cur.execute(sql)
        """
    )
    # xs = [] is not known empty at `if xs`: the append changed it, so "SELECT 1" stays (it runs)
    assert _texts(got) == ["SELECT 1", "SELECT 2"]


# --- loops of unknown length (3.3), each expectation checked on today's texts_at (texts and via)


def _marked(rendered) -> list[str]:
    return sorted(
        T.reading(one).text.replace(T.REPEAT_OPEN, "<o>").replace(T.REPEAT_CLOSE, "<c>") for one in rendered.templates
    )


def test_a_repeat_part_ends_less_the_separator_a_slice_cuts() -> None:
    _, got = _read(
        """\
        def f(cur, names):
            sql = "SELECT a FROM t WHERE x IN ("
            for name in names:
                sql += ":" + name + ","
            sql = sql[:-1] + ")"
            cur.execute(sql)
        """
    )
    assert _marked(got) == ["SELECT a FROM t WHERE x IN (<o>:{}<c>)"]
    assert [T.reading(one).text for one in got.zero_passes] == ["SELECT a FROM t WHERE x IN )"]
    assert [v.line for v in T.reading(got.templates[0]).via] == [2, 3, 5]  # the loop carries the passes (today's)


def test_a_repeat_part_holds_each_text_one_pass_may_append() -> None:
    _, got = _read(
        """\
        def f(cur, ids):
            sql = "SELECT a FROM t WHERE "
            for i, _x in enumerate(ids):
                if i > 0:
                    sql += " OR "
                sql += "id=:id{}".format(i)
            cur.execute(sql)
        """
    )
    assert _marked(got) == ["SELECT a FROM t WHERE <o> OR id=:id{}id=:id{}<c>"]  # two alternatives, as today's


def test_a_while_reading_its_text_is_unrolled_and_its_zero_passes_drawn() -> None:
    _, got = _read(
        """\
        def f(cur, n):
            sql = "SELECT a FROM t WHERE x IN ("
            while len(sql) < 30 + 3 * n:
                sql += ":x,"
            cur.execute(sql[:-1] + ")")
        """
    )
    # the loop reads its text: unrolled to one and two passes, as today's, and one covering text for more passes
    # (R297: a repeat part before the two, so a run of 3+ passes matches); a while's test may be false from the start
    assert _marked(got) == [
        "SELECT a FROM t WHERE x IN (:x)",
        "SELECT a FROM t WHERE x IN (:x,:x)",
        "SELECT a FROM t WHERE x IN (<o>:x,<c>:x,:x)",
        "SELECT a FROM t WHERE x IN )",
    ]
    assert COVERED in got.why


def test_a_name_a_known_sequence_s_loop_appends_to_reads_each_pass_in_order() -> None:
    view, read = _one(
        """\
        def f(cur):
            sql = "UPDATE f SET status=:status"
            for c in ["lfn", "GUID"]:
                sql += f",{c}=:{c}"
            sql += " WHERE row_ID=:row_ID"
            cur.execute(sql)
        """
    )
    # unrolled item by item (checked on today's texts_at: texts, pieces and via the same)
    assert read.text == "UPDATE f SET status=:status,lfn=:lfn,GUID=:GUID WHERE row_ID=:row_ID"
    assert [v.line for v in read.via] == [2, 4, 3, 5]


# --- a list built by appends in a loop, then joined (each expectation checked on today's texts_at: texts and via)


def test_a_list_appended_to_in_a_loop_and_joined_is_a_listed_repeat_part() -> None:
    _, got = _read(
        """\
        def f(cur, attrs, seq):
            attr_list = []
            for attr in attrs:
                if attr in seq:
                    attr_list.append(f"{seq[attr]}")
                else:
                    attr_list.append(f":{attr}")
            cur.execute("INSERT INTO t VALUES(" + ",".join(attr_list) + ")")
        """
    )
    # one item per pass, each pass one of the appended values in the code's order, joined by "," (today's joined_by)
    assert _marked(got) == ["INSERT INTO t VALUES(<o>{},:{}<c>)"]


def test_a_list_appended_to_over_a_known_sequence_is_unrolled() -> None:
    view, read = _one(
        """\
        def f(cur):
            attr_list = []
            for attr in ["a", "b"]:
                attr_list.append(f":{attr}")
            cur.execute("INSERT INTO t VALUES(" + ",".join(attr_list) + ")")
        """
    )
    assert read.text == "INSERT INTO t VALUES(:a,:b)"


def test_a_known_sequence_bound_to_a_name_is_unrolled_and_its_for_carries_nothing() -> None:
    _, got = _read(
        """\
        def f(cur):
            tables = ("t1", "t2")
            for table in tables:
                cur.execute(f"SELECT 1 FROM {table}")
        """
    )
    assert _texts(got) == ["SELECT 1 FROM t1", "SELECT 1 FROM t2"]
    assert sorted({v.line for one in got.templates for v in T.reading(one).via}) == [2, 4]  # not the for (3)


def test_a_pass_that_may_append_nothing_draws_the_text_with_nothing_appended() -> None:
    _, got = _read(
        """\
        def f(cur, attrs, changed):
            attr_list = []
            for attr in attrs:
                if attr in changed:
                    attr_list.append(f"{attr}=:{attr}")
            cur.execute("UPDATE t SET " + ",".join(attr_list) + " WHERE k=:k")
        """
    )
    # every append is under a test: passes may append nothing, so the empty list joined is a text too (today's two)
    assert _marked(got) == ["UPDATE t SET  WHERE k=:k", "UPDATE t SET <o>{}=:{}<c> WHERE k=:k"]


def test_a_loop_s_write_read_at_the_call_alone_is_read_by_its_loop() -> None:
    _, read = _one(
        """\
        def f(cur):
            sql = "UPDATE f SET status=:status"
            for c in ["lfn", "GUID"]:
                sql += f",{c}=:{c}"
            cur.execute(sql + " WHERE k=:k")
        """
    )
    # the loop's += is the read's one last write: still the known sequence unrolled, never passes of an unknown loop
    assert read.text == "UPDATE f SET status=:status,lfn=:lfn,GUID=:GUID WHERE k=:k"


# --- pruning in a callee with the values the call hands (R299), each callee read in a context of its own


def _two_defs(source: str, callee: str):
    view = _view(source)
    lines = {
        node.lineno
        for node in ast.walk(view.index.trees[M])
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == callee
    }

    def callees(site):
        return [(DefKey(M, callee), "instance")] if site.span.line in lines else []

    return view, renderings(view, _executed(view), Hooks(DefKey(M, "f"), callees=callees))


def test_a_callee_s_branch_an_argument_decides_is_read_per_call() -> None:
    source = """\
        def g(kind):
            sql = "SELECT 1"
            if kind == "a":
                sql += " WHERE a=1"
            return sql

        def f(cur):
            cur.execute(g("a") + " UNION " + g("b"))
        """
    _, got = _two_defs(source, "g")
    # two calls, two contexts: "a" keeps the WHERE, "b" drops it (today reads the callee with what each call hands)
    assert _texts(got) == ["SELECT 1 WHERE a=1 UNION SELECT 1"]
    _, got = _two_defs(source.replace('g("a")', 'g(kind="a")'), "g")
    assert _texts(got) == ["SELECT 1 WHERE a=1 UNION SELECT 1"]  # by keyword, then by position


def test_a_display_only_read_decides_a_membership_one_escaping_or_stored_into_does_not() -> None:
    only_read = """\
        def h(d=None):
            if d is None:
                d = {}
            sql = "S"
            if "k" in d:
                sql += " K"
            return sql

        def f(cur):
            cur.execute(h())
        """
    assert _texts(_two_defs(only_read, "h")[1]) == ["S"]  # d is None, so d = {}, read only: "k" in d is false
    escaping = only_read.replace('            sql = "S"', '            touch(d)\n            sql = "S"')
    assert _texts(_two_defs(escaping, "h")[1]) == ["S", "S K"]  # it goes into touch(): unknown (R299 4)
    stored = only_read.replace('            sql = "S"', '            d["k"] = 1\n            sql = "S"')
    assert _texts(_two_defs(stored, "h")[1]) == ["S", "S K"]  # a store into it: unknown (and Python runs "S K")


def test_an_int_default_is_a_hole_and_a_str_default_decides_the_tests_on_its_chain() -> None:
    _, int_default = _read(
        """\
        def f(cur, days=90):
            cur.execute(f"SELECT a FROM t WHERE d>{days}")
        """
    )
    assert _texts(int_default) == ["SELECT a FROM t WHERE d>{}"]  # today's: only a str default is read
    _, decided = _read(
        """\
        def f(cur, parents=None, table="t"):
            sql = "SELECT a FROM " + table
            if table is None:
                sql += " WHERE 1=0"
            cur.execute(sql)
        """
    )
    # the chain taking the default "t" reads `table is None` false; the hole's chain reads both arms
    assert _texts(decided) == ["SELECT a FROM t", "SELECT a FROM {}", "SELECT a FROM {} WHERE 1=0"]


def test_an_if_expression_is_one_value_per_chain_its_test_read_as_the_value_taken_says() -> None:
    _, both = _read(
        """\
        def f(cur, flag):
            sql = "SELECT a FROM " + ("t1" if flag else "t2")
            cur.execute(sql)
        """
    )
    assert _texts(both) == ["SELECT a FROM t1", "SELECT a FROM t2"]
    _, decided = _read(
        """\
        def f(cur):
            mode = None
            sql = "SELECT a FROM " + ("t1" if mode is None else "t2")
            cur.execute(sql)
        """
    )
    assert _texts(decided) == ["SELECT a FROM t1"]  # truth decides the test against "t2" (today's decide)
    _, met_twice = _read(
        """\
        def f(cur, flag):
            sql = "SELECT " + ("a" if flag is None else "b")
            if flag is None:
                sql += " FROM t1"
            else:
                sql += " FROM t2"
            cur.execute(sql)
        """
    )
    # one test, both ways, on one chain: dropped
    assert _texts(met_twice) == ["SELECT a FROM t1", "SELECT b FROM t2"]


def test_a_comprehension_s_join_is_the_hole_the_join_makes() -> None:
    view, got = _read(
        """\
        def f(cur, labels):
            sql = "SELECT a FROM t WHERE x IN (" + ", ".join(f":l_{one}" for one in labels) + ")"
            cur.execute(sql)
        """
    )
    assert _texts(got) == ["SELECT a FROM t WHERE x IN ({})"]
    assert got.complete


def test_a_callee_s_returns_are_one_per_chain_each_with_its_own_guards_and_an_unpacked_known_item() -> None:
    view = _view(
        """\
        def arch(age):
            views = [(7, "V7"), (30, "V30")]
            for limit, name in views:
                if age < limit:
                    return name
            if age is None:
                return "VNONE"
            return

        def f(cur, age):
            cur.execute("SELECT a FROM " + arch(age))
        """
    )

    def callees(site):
        return [(DefKey(M, "arch"), "instance")] if site.span.line == 11 else []

    got = renderings(view, _executed(view), Hooks(DefKey(M, "f"), callees=callees))
    # each return one per chain; the loop's item one per chain, its unpacked name the item's element; the bare return
    # read as "None"
    assert _texts(got) == ["SELECT a FROM None", "SELECT a FROM V30", "SELECT a FROM V7", "SELECT a FROM VNONE"]
    v7 = next(one for one in got.templates if T.reading(one).text.endswith("V7"))
    assert _places(view, T.reading(v7)) == [("SELECT a FROM ", "literal", 11), ("V7", "literal", 2)]


def test_a_callee_s_return_whose_guards_the_handed_constant_decides_against_is_dropped() -> None:
    view = _view(
        """\
        def pick(kind):
            if kind is None:
                return "T0"
            return "T1"

        def f(cur):
            cur.execute("SELECT a FROM " + pick(None) + ", " + pick(True))
        """
    )

    def callees(site):
        return [(DefKey(M, "pick"), "instance")] if site.span.line == 7 else []

    got = renderings(view, _executed(view), Hooks(DefKey(M, "f"), callees=callees))
    # per call: "T0" under `kind is None` (a), "T1" past the early return above it (c) -- each by its handed constant
    assert _texts(got) == ["SELECT a FROM T0, T1"]


def _counted(monkeypatch) -> list:
    """The plans of the runs renderings walks (one reader each, on code with no loop)."""
    made: list = []

    class Counted(rendering_module._Reader):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            made.append(list(self.plan))

    monkeypatch.setattr(rendering_module, "_Reader", Counted)
    return made


def test_a_prefix_whose_constraints_cannot_hold_drops_every_chain_sharing_it_unwalked(monkeypatch) -> None:
    made = _counted(monkeypatch)
    _, got = _read(
        """\
        def f(cur, a, b1, b2, b3, b4):
            s = "x"
            if a:
                s = "y"
            t1 = "1"
            if b1:
                t1 = "2"
            t2 = "1"
            if b2:
                t2 = "2"
            t3 = "1"
            if b3:
                t3 = "2"
            t4 = "1"
            if b4:
                t4 = "2"
            if a:
                return
            cur.execute(s + t1 + t2 + t3 + t4)
        """,
        {"a": ("builtins.bool",)},
    )
    assert len(_texts(got)) == 16 and all(text.startswith("x") for text in _texts(got))
    # s = "y" needs a, the early return not a: its first choice already cannot hold, so its 16 chains are one run
    assert len(made) == 16 + 1


_LEAVES = """\
    def f(cur, a, b0, b1, b2, b3, c):
        t1 = "1"
        if b1:
            t1 = "2"
        t2 = "1"
        if b2:
            t2 = "2"
        t3 = "1"
        if b3:
            t3 = "2"
        if a:
            u = "p"
            if c:
                u = "q"
        s = "x"
        if b0:
            s = "y" + t1 + t2 + t3 + u
        if a:
            return
        cur.execute(s)
    """


def test_every_chain_walked_counts_toward_the_bound_a_dropped_one_too(monkeypatch) -> None:
    made = _counted(monkeypatch)
    view = _view(_LEAVES)
    hooks = Hooks(DefKey(M, "f"), name_types=_typed(view, {"a": ("builtins.bool",)}))
    # s = "y" reads u, every write of which needs a against the early return: its 16 chains are dropped at their
    # last choice, each walked
    got = renderings(view, _executed(view), hooks)
    assert got.complete and _texts(got) == ["x"] and len(made) == 1 + 16
    made.clear()
    got = renderings(view, _executed(view), hooks, bound=1)
    assert not got.complete and got.why == (rendering_module.SET_BOUND, rendering_module.RUNS_BOUND)
    assert len(made) == 1 * 8 + 1


def test_a_loop_s_start_is_the_last_write_before_it_not_one_a_later_augmented_add_extends() -> None:
    _, got = _read(
        """\
        def f(cur, rows):
            sql = "INSERT INTO C "
            sql += "VALUES ("
            for name in rows:
                sql += name + ","
            sql = sql[:-1]
            sql += ") "
            cur.execute(sql)
        """
    )
    # `sql = "INSERT INTO C "` reaches the loop's start only through the += after it: that +='s value, no start of
    # its own (a text without "VALUES (" no execution writes)
    assert [one.replace("", "<").replace("", ">") for one in _texts(got)] == ["INSERT INTO C VALUES (<{}>) "]


def _unmarked(rendered) -> list[str]:
    """The texts, a repeat part shown as <...>."""
    return [one.replace("", "<").replace("", ">") for one in _texts(rendered)]


def test_a_separator_test_on_the_first_pass_reads_the_start_the_chain_took() -> None:
    _, got = _read(
        """\
        def f(cur, attrs):
            ret = ""
            for attr in attrs:
                if ret != "":
                    ret += ","
                ret += attr
            cur.execute("SELECT " + ret + " FROM t")
        """
    )
    texts = _unmarked(got)
    # the "," a pass appends only where ret is not "": never on the pass whose start is ret = "" (R300); the covering
    # text past the passes unrolled reads no value (its tests unread, R297)
    assert not [one for one in texts if one.startswith("SELECT ,")], texts
    assert "SELECT {} FROM t" in texts and "SELECT {},{} FROM t" in texts


def test_a_test_on_a_known_sequence_s_item_reads_the_item_the_chain_took() -> None:
    _, got = _read(
        """\
        def f(cur):
            for table in ("A", "B", "C"):
                if table != "B":
                    if table == "A":
                        cur.execute("SELECT 1 FROM " + table)
        """
    )
    assert _texts(got) == ["SELECT 1 FROM A"]


def test_a_callee_s_chosen_return_decides_the_caller_s_test_on_it() -> None:
    view = _view(
        """\
        def arch(age):
            if age > 10:
                return None
            return "T1"

        def f(cur, age):
            v = arch(age)
            if v is None:
                return
            cur.execute("SELECT a FROM " + v)
        """
    )

    def callees(site):
        return [(DefKey(M, "arch"), "instance")] if site.span.line == 7 else []

    got = renderings(view, _executed(view), Hooks(DefKey(M, "f"), callees=callees))
    # the chain whose call returned None meets `v is None` true, and the return above the execute: dropped
    assert _texts(got) == ["SELECT a FROM T1"]


_AFTER_LOOP = {
    "known": """\
        def f(cur, extra, rows):
            sql = "UPDATE t SET a=1"
            for k in ["b", "c"]:
                sql += "," + k + "=:" + k
            if extra:
                sql += ",d=:d"
            sql += " WHERE x=1"
            cur.execute(sql)
        """,
    "appended": """\
        def f(cur, extra, rows):
            sql = "UPDATE t SET a=1"
            for k in rows:
                sql += ",{}"
            if extra:
                sql += ",d=:d"
            sql += " WHERE x=1"
            cur.execute(sql)
        """,
}


@pytest.mark.parametrize("shape", sorted(_AFTER_LOOP))
def test_a_write_after_a_loop_read_whole_is_a_chain_beside_the_loop(shape: str) -> None:
    _, got = _read(_AFTER_LOOP[shape])
    texts = _unmarked(got)
    # the read after `if extra` takes the += under it or the loop whole (job_complex 4078's nEvents): both drawn
    assert len(texts) == 2 and sum(one.endswith(",d=:d WHERE x=1") for one in texts) == 1, texts


def test_a_write_of_an_empty_text_carries_nothing() -> None:
    view, got = _read(
        """\
        def f(cur, ids):
            sql = "SELECT 1 FROM t WHERE (y=1 "
            extra = ""
            if ids:
                extra = "OR x IN (:a) "
            sql += extra
            sql += ") "
            cur.execute(sql)
        """
    )
    by_text = {T.reading(one).text: sorted(stmt.line for stmt in T.reading(one).via) for one in got.templates}
    # today's via: `extra = ""` and the += putting it put no piece (task_complex 1644)
    assert by_text == {"SELECT 1 FROM t WHERE (y=1 ) ": [2, 7], "SELECT 1 FROM t WHERE (y=1 OR x IN (:a) ) ": [2, 5, 6, 7]}


_EXITS_NOT_LEAVING = {
    "a raise before the return, caught": """\
        def f(cur, x):
            sql = "SELECT 1"
            if x is None:
                sql = "SELECT 2"
            try:
                if x is None:
                    g()
                    return
            except ValueError:
                pass
            cur.execute(sql)
        """,
    "a continue skipping the return": """\
        def f(cur, flag, ys):
            sql = "SELECT 1"
            if flag:
                sql = "SELECT 2"
            for y in ys:
                if flag:
                    if y:
                        continue
                    return
            cur.execute(sql)
        """,
}


@pytest.mark.parametrize("shape", sorted(_EXITS_NOT_LEAVING))
def test_an_exit_arm_some_way_through_which_goes_on_rules_out_nothing(shape: str) -> None:
    view, got = _read(_EXITS_NOT_LEAVING[shape], {"flag": ("builtins.bool",)})
    # the call runs with the exit's test true (the handler, or the continue): guards_of gives no exit there -- the
    # `if` is no earlier statement of a block holding the call -- so (c) says nothing (R305 1)
    assert not [one for one in view.guards_of(view.statement_of(_executed(view))) if one.exit]
    assert _texts(got) == ["SELECT 1", "SELECT 2"]


_EXITS_LEAVING = {
    "a try holding the if and the call": """\
        def f(cur, x):
            sql = "SELECT 1"
            if x is None:
                sql = "SELECT 2"
            try:
                if x is None:
                    g()
                    return
                cur.execute(sql)
            except ValueError:
                pass
        """,
    "a continue skipping the call in its pass": """\
        def f(cur, x, ys):
            sql = "SELECT 1"
            if x is None:
                sql = "SELECT 2"
            for y in ys:
                if x is None:
                    if y:
                        continue
                    return
                cur.execute(sql)
        """,
}


@pytest.mark.parametrize("shape", sorted(_EXITS_LEAVING))
def test_an_exit_whose_every_way_skips_the_call_rules_out_its_test(shape: str) -> None:
    _, got = _read(_EXITS_LEAVING[shape])
    # a raise before the return leaves the try with the call; the continue skips the call, and `x is None` (no name
    # the loop binds) takes the same arm in every pass: the call never runs with x None (R305 1)
    assert _texts(got) == ["SELECT 1"]


def _cover(source: str, types: Optional[dict] = None):
    view = _view(source)
    hooks = Hooks(DefKey(M, "f"), name_types=_typed(view, types)) if types else Hooks(DefKey(M, "f"))
    return rendering_module.cover(view, _executed(view), hooks)


def test_the_cover_draws_each_independent_branch_taken_and_not_in_some_text() -> None:
    ifs = "".join(f"\n            if a{n}:\n                sql += \" AND c{n}=1\"" for n in range(1, 11))
    got = _cover(
        f"""\
        def f(cur, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10):
            sql = "SELECT 1 FROM t WHERE x=1"{ifs}
            cur.execute(sql)
        """
    )
    texts = [T.reading(one).text for one in got.templates]
    # past set-bound (1,024 chains), a covering read: each term appended in some text and missing from some other,
    # every (choice, option) pair found, none cut; never complete (b1c)
    assert not got.complete and got.why[0] == rendering_module.COVER and len(texts) <= rendering_module.COVER_CAP
    for n in range(1, 11):
        assert any(f" AND c{n}=1" in one for one in texts) and any(f" AND c{n}=1" not in one for one in texts)
    assert got.covered > 0 and got.not_found == 0 and got.cut == 0


def test_the_cover_finds_a_branch_feasible_only_beside_a_later_option_elsewhere() -> None:
    got = _cover(
        """\
        def f(cur, a, b):
            sql = "SELECT 1"
            if a:
                x = 1
            else:
                x = 2
            if x == 2 and b:
                sql += " AND y"
            cur.execute(f"{sql} LIMIT {x}")
        """,
        {"x": ("builtins.int",)},
    )
    texts = sorted(T.reading(one).text for one in got.templates)
    # " AND y" holds only with x = 2: the greedy pass pairs it with x = 1 and loses it, the targeted search finds it
    # beside x = 2 (R309 3); no text joins it with x = 1
    assert "SELECT 1 AND y LIMIT 2" in texts and "SELECT 1 AND y LIMIT 1" not in texts
    assert any(one.endswith("LIMIT 1") for one in texts) and got.not_found == 0


@pytest.mark.parametrize(
    ("added", "binds"),
    [
        # task_complex 2946's shape: a difference plus a name bound to numbers in two branches
        ("n - m + margin", "    if big:\n        margin = 200000\n    else:\n        margin = 0\n"),
        ("-n + 1", ""),
        ("n * 2 + total", "    total = 7\n"),
    ],
    ids=["arithmetic plus a name bound to numbers", "a sign", "a name bound to one number"],
)
def test_a_plus_beside_a_number_is_a_sum_not_text(added: str, binds: str) -> None:
    _, got = _read(
        f"""\
def f(cur, x, n, m, big):
{binds}    sql = "SELECT a FROM t WHERE ROWNUM <= {{1}} ORDER BY {{0}}"
    cur.execute(sql.format(x, {added}))
"""
    )
    # str + int raises, so a + beside arithmetic or a name every binding of which binds a number is a sum -- one value
    # read at run time, never the number's digits run on to a hole ("<= {}200000", task_complex 2946 before)
    assert _texts(got) == ["SELECT a FROM t WHERE ROWNUM <= {} ORDER BY {}"]


def test_a_cover_key_names_a_loop_counter_its_passes_left_at_zero_as_no_pass() -> None:
    reader = rendering_module._Reader(None, Hooks(DefKey(M, "f")))
    span = Span(M, 3, 4, 3, 9)
    # a run that took a pass of loop 11 and came back holds it at 0 in its raw keys, one that did not lacks it: the
    # cover's key is one for both (else a pair splits in two, one half met only where no chain is kept)
    assert reader.stable(("augmented", "ret", span, 0, 7, ((11, 0), (13, 1)))) == reader.stable(
        ("augmented", "ret", span, 0, 7, ((13, 1),))
    )
    assert reader.stable(("augmented", "ret", span, 0, 7, ((11, 0),)))[-1] == ()


_GUARDED = """\
def f(cur, task, dataset, mode, a, b, flag):
    if {guard}:
        return
    sql = "SELECT x FROM t WHERE "
    if task is not None:
        sql += "task=:task "
    if dataset is not None:
        sql += "AND dataset=:dataset "
    cur.execute(sql)
"""
_WHERE = "SELECT x FROM t WHERE "


@pytest.mark.parametrize(
    ("guard", "expected"),
    [
        # getFilesInDatasetWithID's shape: an exit on a conjunction of None tests rules out the chain skipping both
        ("task is None and dataset is None",
         ["task=:task ", "task=:task AND dataset=:dataset ", "AND dataset=:dataset "]),
        ("not (task is not None or dataset is not None)",
         ["task=:task ", "task=:task AND dataset=:dataset ", "AND dataset=:dataset "]),
        ("task is None or dataset is None", ["task=:task AND dataset=:dataset "]),
        # one test, as before: met both ways on the chain
        ("task is None", ["task=:task ", "task=:task AND dataset=:dataset "]),
        # a leaf the chain does not fix leaves the exit unknown: nothing ruled out by it
        ("task is None and flag", ["", "task=:task ", "task=:task AND dataset=:dataset ", "AND dataset=:dataset "]),
    ],
    ids=["and", "not of or", "or", "one test", "a leaf not fixed"],
)
def test_an_exit_guard_made_of_atoms_is_judged_over_the_chains_atoms(guard: str, expected: list) -> None:
    _, got = _read(_GUARDED.format(guard=guard))
    # R4: the exit's literal (c) and the skipped writes' literals (b) are facts of one chain; an `and` / `or` over
    # them is judged three-valued over those atoms, each leaf over its positive form (spec 7.6 3.2b as written)
    assert _texts(got) == sorted(_WHERE + one for one in expected)


def test_a_not_equal_leaf_meets_its_equal_atom_only_against_a_builtin_constant() -> None:
    source = """\
def f(cur, task, mode, a, b):
    if {guard} and task is None:
        return
    sql = "SELECT x FROM t WHERE "
    if {test}:
        sql += "m=1 "
    if task is not None:
        sql += "AND task=:task "
    cur.execute(sql)
"""
    # the names typed str, as mypy hands them (an untyped name is no atom: R294 / R295)
    types = {"mode": ("builtins.str",), "a": ("builtins.str",), "b": ("builtins.str",)}
    # against a str constant, `mode != "x"` is `not mode == "x"` (R293 4): the chain skipping both writes has
    # mode == "x" false and task None, the exit true -- ruled out, and the premise noted
    _, got = _read(source.format(guard='mode != "x"', test='mode == "x"'), types)
    assert _WHERE not in _texts(got)
    assert ASSUMED + "!= against a builtin constant is not ==" in got.why
    # between two names `a != b` keeps its own key (a class may define __ne__): `a == b` false does not reach it
    _, got = _read(source.format(guard="a != b", test="a == b"), types)
    assert _WHERE in _texts(got)


def test_a_plus_beside_a_name_bound_to_a_string_stays_a_join() -> None:
    _, got = _read(
        """\
def f(cur, x):
    suffix = " x"
    sql = "SELECT a FROM t WHERE b = {}".format(x) + suffix
    cur.execute(sql)
"""
    )
    # numeric() reads a name every binding of which binds a numeric constant: a str one leaves the + a join (R333)
    assert _texts(got) == ["SELECT a FROM t WHERE b = {} x"]


_PREFIXED = """\
def helper(attrs, prefix=None):
    out = []
    for attr in attrs:
        if prefix is not None:
            out.append(f"{{prefix}}.{{attr}}")
        else:
            out.append(f"{{attr}}")
    return ",".join(out)


def f(cur, attrs):
    cur.execute(f"INSERT INTO t ({{helper(attrs{handed})}}) VALUES (:a)")
"""


@pytest.mark.parametrize(("handed", "expected"), [("", "{}"), (", 'p'", "p.{}")], ids=["the default", "handed"])
def test_an_append_a_handed_constant_rules_out_in_every_pass_is_no_alternative(handed: str, expected: str) -> None:
    _, got = _two_defs(_PREFIXED.format(handed=handed), "helper")
    # R2: a pass's guards read in the call's context -- the default None (or the "p" handed) decides `prefix is not
    # None` in every pass, so one append is the list's only alternative (SpecBase.columnNames' `None.` before)
    assert _texts(got) == [f"INSERT INTO t ({T.REPEAT_OPEN}{expected}{T.REPEAT_CLOSE}) VALUES (:a)"]


def test_a_grown_text_a_handed_constant_rules_out_in_every_pass_drops_that_way() -> None:
    _, got = _two_defs(
        """\
def helper(attrs, prefix=None):
    ret = ""
    for attr in attrs:
        if prefix is not None:
            ret += f"{prefix}."
        ret += f"{attr},"
    ret = ret[:-1]
    return ret


def f(cur, attrs):
    cur.execute(f"INSERT INTO t ({helper(attrs)}) VALUES (:a)")
""",
        "helper",
    )
    # JediDatasetSpec.columnNames' shape: the pass way taking `ret += f"{prefix}."` is ruled out by the default
    assert not any("None" in one for one in _texts(got))


@pytest.mark.parametrize(
    ("test", "kept"),
    [
        # a test on the name the loop binds: unknown in a pass, both ways stay (R329 1)
        ('attr == "x"', ["X", "{}"]),
        # per atom (R330): use_seq handed False decides the `and` whatever attr holds
        ("use_seq and attr in seqs", ["{}"]),
    ],
    ids=["a loop-bound name", "per atom"],
)
def test_a_pass_test_is_decided_only_by_what_holds_in_every_pass(test: str, kept: list) -> None:
    _, got = _two_defs(
        f"""\
def helper(attrs, seqs, use_seq=False):
    out = []
    for attr in attrs:
        if {test}:
            out.append("X")
        else:
            out.append(f"{{attr}}")
    return ",".join(out)


def f(cur, attrs, seqs):
    cur.execute(f"SELECT {{helper(attrs, seqs)}} FROM t")
""",
        "helper",
    )
    (text,) = _texts(got)
    inside = text[text.index(T.REPEAT_OPEN) + 1 : text.index(T.REPEAT_CLOSE)]
    assert sorted(inside.split(",")) == sorted(kept)


def test_a_plus_beside_a_parameter_handed_a_number_is_a_sum() -> None:
    _, got = _two_defs(
        """\
def helper(n, margin=100):
    return n + margin


def f(cur, n):
    cur.execute("SELECT a FROM t WHERE rownum <= {}".format(helper(n)))
""",
        "helper",
    )
    # R2: numeric() reads the constant the context hands a parameter, a default the call omits included
    # (h_callee_number's `<= {}100` before)
    assert _texts(got) == ["SELECT a FROM t WHERE rownum <= {}"]


def test_a_default_rebound_before_the_loop_decides_a_pass_through_the_chains_value() -> None:
    _, got = _two_defs(
        """\
def helper(attrs, defaults=None):
    if defaults is None:
        defaults = {}
    out = []
    for attr in attrs:
        if attr in defaults:
            out.append("NULL")
        else:
            out.append(f"{attr}")
    return ",".join(out)


def f(cur, attrs):
    cur.execute(f"INSERT INTO t ({helper(attrs)}) VALUES (:a)")
""",
        "helper",
    )
    # R329 2: `defaults` is bound before the loop, so the handed None does not decide it in a pass; the chain's value
    # does (Env.reaching on the arm the None takes: `{}`), and `attr in {}` is false whatever attr holds
    # (JediFileSpec.columnNames' defaultVales)
    assert _texts(got) == [f"INSERT INTO t ({T.REPEAT_OPEN}{{}}{T.REPEAT_CLOSE}) VALUES (:a)"]


def test_a_format_over_a_repeat_part_reads_it_as_a_hole_is_read() -> None:
    _, got = _read(
        """\
def f(cur, ids, order):
    sql = "SELECT a FROM t WHERE x IN ("
    for i in ids:
        sql += ":i,"
    sql = sql[:-1] + ") ORDER BY {0}"
    cur.execute(sql.format(order))
"""
    )
    # spec 7.6 v0.43.2 (F4): the fields are read in the literal parts, the repeat part kept whole -- before, the whole
    # format was one hole -- under the premise that its value holds no brace
    assert _texts(got) == [f"SELECT a FROM t WHERE x IN ({T.REPEAT_OPEN}:i{T.REPEAT_CLOSE}) ORDER BY {{}}"]
    assert got.why == (ASSUMED + "a format's text holds a repeat part whose value holds no brace",)


def test_a_format_over_a_repeat_part_whose_text_holds_a_brace_is_a_hole() -> None:
    _, got = _read(
        """\
def f(cur, ids, order):
    sql = "SELECT a FROM t WHERE x IN ("
    for i in ids:
        sql += "{y},"
    sql = sql[:-1] + ") ORDER BY {0}"
    cur.execute(sql.format(order, y=1))
"""
    )
    # the premise unmet: format reads the part's own `{y}` as a field, so the whole is a hole
    assert _texts(got) == ["{}"]


def test_a_filter_joined_from_a_set_rides_through_a_format() -> None:
    _, got = _read(
        """\
def f(cur, ids, down, order):
    skip = set()
    for one in ids:
        if one in down:
            skip.add(one)
    flt = ""
    keys = []
    if skip:
        for k, _one in enumerate(sorted(skip)):
            key = f":c_{k}"
            keys.append(key)
        flt = f"AND (c IS NULL OR c NOT IN ({','.join(keys)})) "
    sql = "SELECT a FROM t WHERE x=:x "
    sql += flt
    sql += "ORDER BY {0}"
    cur.execute(sql.format(order))
"""
    )
    # task_complex 2946's constituent filter: before F4 its variant was one bare `{}`
    assert "{}" not in _texts(got)
    assert any("NOT IN (" in one for one in _texts(got))


# --- F5 (spec 7.4 v0.43.2, R1 / R3): a pass read at its position -- the first pass and the later ones


def _repeats(rendered) -> list:
    """Each repeat part of *rendered*'s templates, as (first's readings, alternatives' readings)."""
    out = []
    for template in rendered.templates:
        for part in template.parts:
            if isinstance(part, T.Repeat):
                out.append(([T.reading(T.SqlTemplate(one)).text for one in part.first],
                            sorted(T.reading(T.SqlTemplate(one)).text for one in part.alternatives)))  # fmt: skip
    return out


def _ran(source: str, *args) -> list[str]:
    """The texts *source*'s f hands cur.execute, run on *args*."""
    ran: list[str] = []

    class Cur:
        def execute(self, sql, *_rest):
            ran.append(sql)

    space: dict = {}
    exec(textwrap.dedent(source), space)  # noqa: S102
    space["f"](Cur(), *args)
    return ran


def test_a_text_accumulator_writes_its_separator_on_the_later_passes_only() -> None:
    _, got = _read(
        """\
        def f(cur, cols):
            ret = ""
            for c in cols:
                if ret != "":
                    ret += ","
                ret += ":" + c
            cur.execute("SELECT a FROM t WHERE b IN (" + ret + ")")
        """
    )
    # the first pass starts from ret = "" (the "," arm cannot run), a later pass from a ret every pass made non-empty
    # (the "," arm must run): before, `:{}:{}` and `,:{}` first passes were drawn and the covering read `,:{}:{}`
    assert _marked(got) == [
        "SELECT a FROM t WHERE b IN (:{})",
        "SELECT a FROM t WHERE b IN (:{},:{})",
        "SELECT a FROM t WHERE b IN (<o>:{},:{}<c>,:{},:{})",
    ]
    assert _repeats(got) == [([":{}"], [",:{}"])]


def test_a_flag_set_on_every_way_writes_its_separator_on_the_later_passes_only() -> None:
    _, got = _read(
        """\
        def f(cur, cols):
            sql = "SELECT a FROM t WHERE "
            use_and = False
            for c in cols:
                if use_and:
                    sql += "AND "
                sql += "{}=:{} ".format(c, c)
                use_and = True
            cur.execute(sql)
        """
    )
    assert _marked(got) == ["SELECT a FROM t WHERE <o>{}=:{} AND {}=:{} <c>"]
    assert _repeats(got) == [(["{}=:{} "], ["AND {}=:{} "])]


def test_a_flag_set_on_some_ways_only_leaves_both_arms_on_the_later_passes() -> None:
    _, got = _read(
        """\
        def f(cur, cols):
            sql = "SELECT a FROM t WHERE "
            use_and = False
            for c in cols:
                if use_and:
                    sql += "AND "
                sql += "{}=:{} ".format(c, c)
                if c:
                    use_and = True
            cur.execute(sql)
        """
    )
    assert _repeats(got) == [(["{}=:{} "], ["AND {}=:{} ", "{}=:{} "])]


def test_a_continue_before_the_flag_is_set_leaves_the_later_passes_undecided() -> None:
    _, got = _read(
        """\
        def f(cur, cols):
            sql = "SELECT a FROM t WHERE "
            use_and = False
            for c in cols:
                if use_and:
                    sql += "AND "
                sql += "{}=:{} ".format(c, c)
                if not c:
                    continue
                use_and = True
            cur.execute(sql)
        """
    )
    # R330 2 (h_continue_first): the way through the continue reaches the back edge with use_and as it was; the
    # continue also makes may_append_nothing say a pass may append nothing (it reads any continue), so `first` holds
    # the empty text too -- no string beyond the start alone, which is drawn
    assert _repeats(got) == [(["{}=:{} ", ""], ["AND {}=:{} ", "{}=:{} "])]
    assert "SELECT a FROM t WHERE " in _marked(got)


def test_an_emptiness_test_on_a_dict_the_loop_fills_decides_each_position() -> None:
    _, got = _read(
        """\
        def f(cur, cols):
            sql = "SELECT a FROM t"
            var_map = {}
            for c in cols:
                if len(var_map) == 0:
                    sql += " WHERE "
                else:
                    sql += " AND "
                sql += "{}=:{}".format(c, c)
                var_map[c] = 1
            cur.execute(sql, var_map)
        """
    )
    # misc_standalone 1174's shape: before, the reading wrote ` AND {}=:{} WHERE {}=:{}`
    assert _marked(got) == ["SELECT a FROM t<o> WHERE {}=:{} AND {}=:{}<c>"]


def test_a_union_builder_reads_each_pass_with_the_text_it_holds() -> None:
    _, got = _read(
        """\
        def f(cur, tables):
            sql = ""
            for t in tables:
                if sql != "":
                    sql += "UNION ALL "
                sql += "SELECT a FROM {} WHERE x=:x ".format(t)
            cur.execute(sql)
        """
    )
    # the loop reads its text (unrolled, 3.3): pass two reads the text pass one left, the pass after the covering
    # the text the covered passes left -- non-empty -- so `UNION ALL` runs on each; the covering's first pass alone
    # starts from "" (spec 7.4: each pass's tests read with that pass's value)
    assert _marked(got) == [
        "<o>SELECT a FROM {} WHERE x=:x UNION ALL SELECT a FROM {} WHERE x=:x <c>"
        "UNION ALL SELECT a FROM {} WHERE x=:x UNION ALL SELECT a FROM {} WHERE x=:x ",
        "SELECT a FROM {} WHERE x=:x ",
        "SELECT a FROM {} WHERE x=:x UNION ALL SELECT a FROM {} WHERE x=:x ",
    ]


def test_a_union_builder_over_a_known_list_reads_its_first_item_as_the_first_pass() -> None:
    source = """\
        def f(cur):
            sql = ""
            for t in ("a", "b"):
                if sql != "":
                    sql += "UNION ALL "
                sql += "SELECT a FROM {} WHERE x=:x ".format(t)
            cur.execute(sql)
        """
    _, got = _read(source)
    # R3 (task_standalone 1493's shape): the first item with the first pass's premise, the second with a later's;
    # before, four texts, three of them no run makes
    assert _texts(got) == _ran(source) == ["SELECT a FROM a WHERE x=:x UNION ALL SELECT a FROM b WHERE x=:x "]


def test_an_inner_loop_s_first_pass_may_follow_an_outer_pass() -> None:
    _, got = _read(
        """\
        def f(cur, groups):
            ret = ""
            for g in groups:
                for c in g:
                    if ret != "":
                        ret += ","
                    ret += ":" + c
            cur.execute("SELECT a FROM t WHERE b IN (" + ret + ")")
        """
    )
    # R330 1 (h_nested_accum): the inner loop's head is reached again by the outer back edge with ret non-empty, so
    # its first pass may write "," -- `first` holds both, the first pass's own form first (the reading parses)
    assert _repeats(got) == [([":{}", ",:{}"], [",:{}"])]
    assert "SELECT a FROM t WHERE b IN (:{}:{})" not in _marked(got)
    assert "SELECT a FROM t WHERE b IN (<o>:{},:{}<c>,:{},:{})" in _marked(got)


def test_an_inner_loop_after_its_own_reset_starts_from_the_reset() -> None:
    _, got = _read(
        """\
        def f(cur, groups):
            for g in groups:
                ret = ""
                for c in g:
                    if ret != "":
                        ret += ","
                    ret += ":" + c
                cur.execute("SELECT a FROM t WHERE b IN (" + ret + ")")
        """
    )
    assert _repeats(got) == [([":{}"], [",:{}"])]


def test_a_test_after_the_pass_writes_its_name_is_read_with_no_premise() -> None:
    source = """\
        def f(cur, cols):
            ret = ""
            for c in cols:
                ret += ":" + c
                if ret != "":
                    ret += ","
            cur.execute("SELECT a FROM t WHERE b IN (" + ret + ")")
        """
    _, got = _read(source)
    # the pass start's ret = "" no longer holds at the test: had it decided the test, the covering's first pass
    # would be `:{}` alone, and a run of three passes or more (its first pass `:x,`) would match no text
    assert _ran(source, ["x"]) == ["SELECT a FROM t WHERE b IN (:x,)"]
    assert "SELECT a FROM t WHERE b IN (:{},)" in _marked(got)
    assert _repeats(got) and all(first == [] for first, _later in _repeats(got))


def test_a_test_on_the_loop_s_target_stays_undecided_at_every_position() -> None:
    _, got = _read(
        """\
        def f(cur, attrs):
            sql = "SELECT a FROM t WHERE x=1"
            for attr in attrs:
                if attr == "b":
                    sql += " AND b=:b"
                sql += " AND {}=:{}".format(attr, attr)
            cur.execute(sql)
        """
    )
    assert _repeats(got) == [([], [" AND b=:b AND {}=:{}", " AND {}=:{}"])]


def test_a_formatted_text_with_a_literal_stretch_is_known_non_empty() -> None:
    def appends(text: str) -> bool:
        return rendering_module._appends_text(ast.parse(text, mode="eval").body)

    assert appends('"SELECT {} ".format(t)') and appends('"a=%s" % x') and appends('"%%" % ()')
    assert not appends('"{}".format(t)') and not appends('"%s" % x') and not appends('"{".format(t)')
    assert not appends("c") and appends('":" + c')


def test_a_first_pass_that_may_append_nothing_leaves_the_empty_text_in_first() -> None:
    source = """\
        def f(cur, cols):
            sql = "SELECT a FROM t WHERE "
            use_and = False
            for c in cols:
                if use_and:
                    sql += "AND "
                if c:
                    sql += c + "=1 "
                use_and = True
            cur.execute(sql)
        """
    _, got = _read(source)
    # a first pass on an empty c appends nothing and sets use_and: the second pass writes `AND x=1` first -- the
    # repeat part's strings hold it only with the empty text among `first`'s
    assert _ran(source, ["", "x"]) == ["SELECT a FROM t WHERE AND x=1 "]
    assert _repeats(got) == [(["{}=1 ", ""], ["AND ", "AND {}=1 "])]


def test_a_known_sequence_s_pass_may_append_nothing() -> None:
    source = """\
        def f(cur, extra):
            sql = "SELECT a FROM t WHERE x=1"
            for table in ("a", "b"):
                if table == "b" or extra:
                    sql += f" AND {table}=:{table}"
            cur.execute(sql)
        """
    _, got = _read(source)
    # each pass's texts hold the way that appends nothing (h_known_cond): from b1b on, unrolled drew no such pass and
    # missed the text the run makes when extra is false
    assert set(_ran(source, False) + _ran(source, True)) <= set(_texts(got))
    # the item test is not decided in a pass (the target unknown there, R2's rule): the other two are drawn too
    assert _texts(got) == [
        "SELECT a FROM t WHERE x=1",
        "SELECT a FROM t WHERE x=1 AND a=:a",
        "SELECT a FROM t WHERE x=1 AND a=:a AND b=:b",
        "SELECT a FROM t WHERE x=1 AND b=:b",
    ]


def test_a_dict_a_call_takes_before_the_loop_has_no_first_pass_premise() -> None:
    _, got = _read(
        """\
        def f(cur, cols, common):
            sql = "SELECT a FROM t"
            var_map = {}
            common(var_map)
            for c in cols:
                if len(var_map) == 0:
                    sql += " WHERE "
                else:
                    sql += " AND "
                sql += "{}=:{}".format(c, c)
                var_map[c] = 1
            cur.execute(sql, var_map)
        """
    )
    # the call may fill var_map before the first pass: its emptiness there is not known, both arms stay first
    assert _repeats(got) == [([" WHERE {}=:{}", " AND {}=:{}"], [" AND {}=:{}"])]


def test_a_dict_a_call_takes_in_the_loop_has_no_later_pass_premise() -> None:
    _, got = _read(
        """\
        def f(cur, cols, flush):
            sql = "SELECT a FROM t"
            var_map = {}
            for c in cols:
                if len(var_map) == 0:
                    sql += " WHERE "
                else:
                    sql += " AND "
                sql += "{}=:{}".format(c, c)
                var_map[c] = 1
                flush(var_map)
            cur.execute(sql, var_map)
        """
    )
    # the call may empty var_map after the fill: no premise at either position (the loop's own name then)
    assert _repeats(got) == [([], [" AND {}=:{}", " WHERE {}=:{}"])]


def test_a_brace_in_a_first_pass_alternative_leaves_the_format_premise_unmet() -> None:
    later = ((T.Literal(",x", None), T.Hole(None, "attr")),)
    assert not rendering_module._braced(T.Repeat(later, first=((T.Literal("x", None), T.Hole(None, "attr")),)))
    # F4's premise reads `first` too (spec 7.6 v0.43.2): a field a format would read there
    assert rendering_module._braced(T.Repeat(later, first=((T.Literal("{y}", None),),)))


def test_a_cut_end_reads_first_too() -> None:
    hole = T.Hole(None, "attr")
    later = ((T.Literal(",", None), hole, T.Literal(",", None)),)
    text = T.SqlTemplate((T.Literal("IN (", None), T.Repeat(later, first=((hole, T.Literal(",", None)),))))
    # every alternative, `first`'s included, ends with the cut text: it moves into the part's end
    cut = rendering_module._cut_end(text, 1)
    assert cut is not None and cut.parts[-1].end == ","
    # a one-pass run ends with `first`'s alternative: where that lacks the tail, the cut is no text any run gives
    lacking = T.SqlTemplate((T.Literal("IN (", None), T.Repeat(later, first=((hole,),))))
    assert rendering_module._cut_end(lacking, 1) is None


def test_statement_records_read_the_cover_where_the_renderings_are_set_bound() -> None:
    from bamboo.codemap.panda import renderedtexts

    class Reader(renderedtexts.TextsReader):
        def __init__(self, answer: tuple) -> None:  # the readings stubbed: only records_texts' choice is read
            self.answer = answer

        def texts_at(self, func, call, module):  # type: ignore[no-untyped-def]
            return self.answer

        def cover_at(self, func, call, module):  # type: ignore[no-untyped-def]
            return [_said("covering 1"), _said("covering 2")], False, (rendering_module.COVER,)

    drawn = Reader(([_said("one"), _said("two")], True, ()))
    capped = Reader(([], False, (rendering_module.SET_BOUND,)))
    other = Reader(([], False, ("a runner call with no text argument",)))
    # switch (1): texts_at's texts where they are every one; past set-bound the cover's, never complete; any other
    # incomplete answer as it is, labelled apart -- no cover (R314 3)
    assert drawn.records_texts(None, None, None) == (  # type: ignore[arg-type]
        [_said("one"), _said("two")], True, "rendered"
    )
    assert capped.records_texts(None, None, None) == (  # type: ignore[arg-type]
        [_said("covering 1"), _said("covering 2")], False, "rendered covering"
    )
    assert other.records_texts(None, None, None) == ([], False, "rendered incomplete")  # type: ignore[arg-type]


def _said(text: str):  # type: ignore[no-untyped-def]
    """A drawn text that is one literal stretch."""
    from bamboo.codemap.panda import renderedtexts

    return renderedtexts.Built(text, ((0, len(text), "literal", None),), ())


def test_statement_records_leave_out_a_text_whose_leading_keyword_is_a_hole() -> None:
    """R703, R713: a text whose leading keyword is a hole (``{}``: a value the renderings know nothing of --
    ``statement.sql``, a mapping's item, a loaded JSON's -- alone, with a comment after it, or with its tail) says
    nothing of the statement: left out, and the answer short of every text.  Kept, it was a statement of no table in a
    run said complete (``_read_unprocessed_inputs``' three ``{}`` and job_complex_module 4607's ``{} /* ... */`` on
    each pin)."""
    from bamboo.codemap.panda import renderedtexts

    class Reader(renderedtexts.TextsReader):
        def __init__(self, answer: tuple) -> None:  # the readings stubbed: only records_texts' choice is read
            self.answer = answer

        def texts_at(self, func, call, module):  # type: ignore[no-untyped-def]
            return self.answer

        def cover_at(self, func, call, module):  # type: ignore[no-untyped-def]
            return [_said("covering"), blank], False, (rendering_module.COVER,)

    def built(*parts: tuple[str, str]):  # type: ignore[no-untyped-def]
        pieces, at = [], 0
        for kind, text in parts:
            if kind != "mark":  # a repeat mark is in no stretch
                pieces.append((at, at + len(text), kind, None))
            at += len(text)
        return renderedtexts.Built("".join(text for _kind, text in parts), tuple(pieces), ())

    hole = built(("hole", "{}"))
    blank = built(("hole", "{}"), ("literal", " "))
    for none in (
        hole,
        blank,
        built(("hole", "{}"), ("literal", " /* DBProxy.get_job_statistics_per_site_label_resource */")),
        built(("hole", "{}"), ("literal", " WHERE PandaID=:PandaID")),
        built(("literal", "  /* a tag */ "), ("hole", "{}"), ("literal", " AND x=:x")),
        built(("literal", "-- a line\n"), ("hole", "{}")),
    ):
        assert not renderedtexts.says_text(none), none.reading
    for some in (
        built(("literal", "SELECT "), ("hole", "{}")),
        built(("literal", "/* a tag */ SELECT a FROM "), ("hole", "{}"), ("literal", ".T")),
        built(("literal", "SET LOCAL statement_timeout TO "), ("hole", "{}")),
    ):
        assert renderedtexts.says_text(some), some.reading

    # R714: each mark T.reading writes that can open a text, through the producer itself
    def read(*parts):  # type: ignore[no-untyped-def]
        one = T.reading(T.SqlTemplate(parts))
        return renderedtexts.Built(one.text, tuple((p.start, p.end, p.kind, p.span) for p in one.pieces), one.via)

    select = (T.Literal("SELECT PandaID FROM ", None), T.Hole(None, "table"))
    for kind, text, says in (
        # task_standalone_module 1493: a loop's passes, each a SELECT: the pass is the text
        ("repeat open, a literal pass", read(T.Repeat((select,))), True),
        ("repeat open, a pass led by a hole", read(T.Repeat(((T.Hole(None, "x"), T.Literal(" AND y=:y", None)),))), False),
        ("two repeats open", read(T.Repeat(((T.Repeat((select,)),),))), True),
        ("a repeat of blanks closed, then a literal", read(T.Repeat(((T.Literal(" ", None),),)), *select), True),
        ("a repeat with no alternatives: any text", read(T.Repeat(()), T.Literal(" AND x=:x", None)), False),
        ("a joiner after a pass that wrote nothing", read(T.Repeat(((), select), listed=True, joiner=" UNION ALL ")), False),
        ("a comment, then a repeat", read(T.Literal("/* tag */ ", None), T.Repeat((select,))), True),
    ):
        assert text.reading.startswith(("/*", T.REPEAT_OPEN)), (kind, text.reading)
        assert renderedtexts.says_text(text) is says, (kind, text.reading)
    alone = Reader(([hole], True, ()))
    among = Reader(([_said("UPDATE T SET a=1"), hole], True, ()))
    capped = Reader(([], False, (rendering_module.SET_BOUND,)))
    assert alone.records_texts(None, None, None) == ([], False, "rendered incomplete")  # type: ignore[arg-type]
    assert among.records_texts(None, None, None) == (  # type: ignore[arg-type]
        [_said("UPDATE T SET a=1")], False, "rendered incomplete"
    )
    assert capped.records_texts(None, None, None) == (  # type: ignore[arg-type]
        [_said("covering")], False, "rendered covering"
    )


def test_the_renderings_envs_answer_not_known_for_an_attribute_key() -> None:
    """Spec v0.43.3 (7.6, Env): a chain's Env and the handed-only Env supply bindings only.  Asked an AttributeKey
    they answer NOT_KNOWN and raise nothing -- the chain's in a pass of a loop too, where it first asks whether the
    key is bound in the loop.  Fails on 28bed15e: both read the key's ``stmt``."""
    view = _view("""
        def f(a):
            for x in a:
                pass
        """)
    asked = AttributeKey(M, "ST_done")
    loop = ast.parse("for x in a:\n    pass\n").body[0]
    assert rendering_module._ChainEnv(view, []).value(asked) is NOT_KNOWN
    assert rendering_module._ChainEnv(view, [], unknown_in=loop).value(asked) is NOT_KNOWN
    assert rendering_module._HandedOnly(view, {"a": 1}).value(asked) is NOT_KNOWN


# --- the flow view's scope stop (step 5a-3; R620): a reader keeping Binding writes checks the stop first ---------


def _hole_whys(x: object, out: Optional[list] = None) -> list:
    out = [] if out is None else out
    if isinstance(x, T.Hole):
        out.append(x.why)
    for field in getattr(x, "__dataclass_fields__", {}):
        value = getattr(x, field, None)
        for one in value if isinstance(value, (tuple, list)) else [value]:
            if hasattr(one, "__dataclass_fields__"):
                _hole_whys(one, out)
    return out


@pytest.mark.parametrize("source", [
    # earlier (a +=): the += statement holds a comprehension binding sql
    """\
    def f(cur, parts):
        sql = "SELECT a "
        sql += "FROM t" + "".join([sql for sql in parts])
        cur.execute(sql)
    """,
    # starts (a loop's start): the for's header holds a comprehension binding sql
    """\
    def f(cur, names, parts):
        sql = "SELECT 1"
        for name in [sql for sql in parts]:
            sql += ", " + name
        cur.execute(sql)
    """,
])  # fmt: skip
def test_a_reading_the_scope_stop_covers_is_a_hole_with_its_reason(source: str) -> None:
    _view_, got = _read(source)
    assert got.templates and all(rendering_module.SCOPE_HOLE in _hole_whys(one) for one in got.templates)


def test_a_nonlocal_rebind_never_narrows_to_the_enclosing_write() -> None:
    """(b): the read's Name has no bindings (the by-read path), so the reading is one hole -- never "SELECT a FROM t"
    alone, which a nested reset() may have replaced."""
    _view_, got = _read(
        """\
        def f(cur):
            sql = "SELECT a "
            def reset():
                nonlocal sql
                sql = "SELECT b "
            reset()
            sql += "FROM t"
            cur.execute(sql)
        """
    )
    assert _texts(got) == ["{}"]
