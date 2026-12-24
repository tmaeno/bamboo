"""Loops that add to one text and stand in a third loop: each starts from what the other left in the pass before.  The
renderer went round and round on them, and ended in a RecursionError.  PanDA builds a text so for a print
(workflow_utils.py, ``cond_dump_str``), and none for a statement yet (2026-12-24)."""

import re
import textwrap

import pytest

from bamboo.codemap.core import texts as T
from tests.test_codemap_renderings import _read


def _pattern(template: T.SqlTemplate) -> str:
    """The texts that *template* stands for: a hole any text, a repeat part one pass of it or more."""
    out = ""
    for part in template.parts:
        if isinstance(part, T.Literal):
            out += re.escape(part.text)
        elif isinstance(part, T.Repeat) and part.alternatives:
            assert not part.listed and not part.end
            one, more = ("(?:" + "|".join(_pattern(T.SqlTemplate(way)) for way in ways) + ")"
                         for ways in (part.first or part.alternatives, part.alternatives))  # fmt: skip
            out += f"{one}{more}*"
        else:
            out += ".*"
    return out


#: The body after ``sql = "S "``, and texts that runs of it give, each loop over r() with a pass or more (a for at no
#: pass is listed apart: Rendered.zero_passes).
ROUNDS = {
    "two loops": ("""
        for i in r():
            for j in r():
                sql += "e "
            for k in r():
                sql += "a "
        """, ["S e a ", "S e e a ", "S e a a e a "]),
    "a for and a while": ("""
        for i in r():
            for j in r():
                sql += "e "
            while p():
                sql += "a "
        """, ["S e ", "S e a a ", "S e a e e a "]),
    "two loops in an if's arms": ("""
        for i in r():
            if p():
                for j in r():
                    sql += "e "
            else:
                for k in r():
                    sql += "a "
        """, ["S e a ", "S a e e a "]),
    "two loops, two loops up": ("""
        for i in r():
            for j in r():
                for k in r():
                    sql += "e "
                for k in r():
                    sql += "a "
        """, ["S e a e a "]),
    "two loops, one over known items": ("""
        for i in r():
            for j in r():
                sql += "e "
            for k in ("1 ", "2 "):
                sql += k
        """, ["S e 1 2 ", "S e e 1 2 e 1 2 "]),
}  # fmt: skip


@pytest.mark.parametrize("kind", ROUNDS)
def test_loops_that_add_to_one_text_in_turn_are_read_to_an_end(kind):
    body, texts = ROUNDS[kind]
    lines = textwrap.indent(textwrap.dedent(body).strip("\n"), "    ")
    _view, got = _read(f'def f(cur, r, p):\n    sql = "S "\n{lines}\n    cur.execute(sql)\n')
    assert got.complete
    patterns = [_pattern(one) for one in got.templates]
    assert [text for text in texts if not any(re.fullmatch(one, text) for one in patterns)] == []


def test_the_text_begun_anew_each_pass_is_read_without_a_hole():
    _view, got = _read("""
        def f(cur, r):
            for i in r():
                sql = "S "
                for j in r():
                    sql += "e "
                for k in r():
                    sql += "a "
                cur.execute(sql)
        """)
    assert got.complete and not any(isinstance(part, T.Hole) for one in got.templates for part in one.parts)


def test_a_loop_that_the_reader_of_a_pass_comes_back_to_is_read_to_an_end():
    """The outer loop is over known items, so each pass is read by a reader of its own: they share what is under way."""
    _view, got = _read("""
        def f(cur, p, z):
            sql = "S "
            for i in ["h ", "i "]:
                while (i := z()):
                    while p():
                        sql += i
                    try:
                        z()
                    except ValueError as err:
                        sql += str(err)
                if p() and (i := "e "):
                    try:
                        sql += i
                    except ValueError as err:
                        i = "d "
            cur.execute(sql)
        """)
    assert got.complete or got.why == ("set-bound",)
