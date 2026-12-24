"""The renderer's texts against the ways Python has: a name bound any way it knows, and shapes a fuzz of random
defs, run for real, found where a text was called completely read while a run gives another (2026-12-24)."""

import re
import textwrap

import pytest

from bamboo.codemap.core import texts as T
from tests.test_codemap_renderings import _read

#: Every way Python binds a name (the language reference, 4.2.1): (what binds ``x``, what puts it in the text).
BINDERS = {
    "assignment": ('x = "a=:a"\n', "sql += x\n"),
    "annotated assignment": ('x: str = "a=:a"\n', "sql += x\n"),
    "augmented assignment": ('x = "a"\nx += "=:a"\n', "sql += x\n"),
    "tuple target": ('x, y = "a=:a", 1\n', "sql += x\n"),
    "starred target": ('y, *x = 1, "a=:a"\n', "sql += x\n"),
    "for target": ("for x in rows:\n    pass\n", "sql += x\n"),
    "with target": ("with open(p) as x:\n    pass\n", "sql += x\n"),
    "except": ("try:\n    p()\nexcept ValueError as x:\n    sql += x\n", ""),
    "except star": ("try:\n    p()\nexcept* ValueError as x:\n    sql += x\n", ""),
    "import": ("import os as x\n", "sql += x\n"),
    "import from": ("from os import sep as x\n", "sql += x\n"),
    "def": ("def x():\n    pass\n", "sql += x\n"),
    "class": ("class x:\n    pass\n", "sql += x\n"),
    "match capture": ("match p:\n    case x:\n        sql += x\n", ""),
    "match as": ("match p:\n    case str() as x:\n        sql += x\n", ""),
    "match star": ("match p:\n    case [*x]:\n        sql += x\n", ""),
    "match rest": ("match p:\n    case {**x}:\n        sql += x\n", ""),
    "parameter": ("", "sql += p\n"),
    "global": ("global x\n", "sql += x\n"),
    "del": ('x = "a=:a"\ndel x\n', "sql += x\n"),
    ":= in an if": ('if (x := "a=:a"):\n    pass\n', "sql += x\n"),
    ":= in an and": ('if p and (x := "a=:a"):\n    sql += x\n', ""),
    ":= in a while's test": ("while (x := p.pop()):\n    sql += x\n", ""),
    ":= in a call": ('p(x := "a=:a")\n', "sql += x\n"),
    ":= in a comprehension": ("y = [(x := one) for one in rows]\n", "sql += x\n"),
    ":= in the statement that reads it": ("", 'sql += (x := "a=:a") + x\n'),
}


@pytest.mark.parametrize("looped", [False, True], ids=["alone", "in a loop"])
@pytest.mark.parametrize("kind", BINDERS)
def test_a_name_bound_any_way_python_has_is_read_or_left_a_hole(kind, looped):
    """A ``:=`` and an ``except``'s name are bound by no statement: their place raised ViewError and stopped a build."""
    lines = "".join(BINDERS[kind]).splitlines()
    source = 'def f(cur, rows, p):\n    sql = "SELECT 1 FROM t WHERE "\n' + ("    for r in rows:\n" if looped else "")
    source += "".join(f"{' ' * (8 if looped else 4)}{line}\n" for line in lines) + "    cur.execute(sql)\n"
    _view_of, got = _read(source)
    assert got.complete and got.templates
    known = kind in ("assignment", "annotated assignment", "augmented assignment")
    texts = [T.reading(one).text for one in got.templates]
    assert any("a=:a" in one for one in texts) == known, texts
    assert known or any("{}" in one for one in texts), texts


def test_a_write_by_a_walrus_says_nothing_of_the_guards_it_was_not_run_under():
    """``p and (x := ..)``: with ``q`` true and ``p`` false the text is the first write's, so reading that write says
    nothing against ``q``, which the text itself also asks."""
    _view_of, got = _read("""
        def f(cur, p, q):
            x = "a"
            sql = "SELECT 1 FROM t WHERE "
            if q:
                if p and (x := "b"):
                    pass
            if q:
                sql += "q AND "
            cur.execute(sql + x)
        """)
    assert got.complete
    assert "SELECT 1 FROM t WHERE q AND a" in {T.reading(one).text for one in got.templates}


#: Defs whose text a loop over known items writes, with the texts a run of them gives (r() runs one to three passes).
KNOWN_LOOPS = {
    "in a loop, the text not begun anew": ("""
        for i in r():
            for j in ["h ", "k "]:
                sql += j
        """, ["S h k ", "S h k h k ", "S h k h k h k "], False),
    "in a loop over known items": ("""
        for i in ["1 ", "2 "]:
            for j in ["h ", "k "]:
                sql += j
        """, ["S h k h k "], False),
    "in a loop, begun anew on one way only": ("""
        for i in r():
            if c():
                sql = "N "
            for j in ["h ", "k "]:
                sql += j
        """, ["S h k ", "S h k h k ", "N h k ", "N h k h k "], False),
    "sets the name after another write": ("""
        x = "x0 "
        for j in ["h ", "k "]:
            for l in r():
                x = "b "
            x = "d "
        sql += x
        """, ["S d "], False),
    "sets the name on one way, adds on the other": ("""
        for j in ["h ", "k "]:
            if c():
                sql = j
            else:
                sql += j
        """, ["S h k ", "h k ", "k "], False),
    "read inside, grown by the pass before": ("""
        y = "y0 "
        for j in ["h ", "k "]:
            y += j
            sql += y
        """, ["S y0 h y0 h k "], False),
    "the text run inside, grown by the pass before": ("""
        for j in ["h ", "k "]:
            sql += j
            if c():
                break
        """, ["S h ", "S h k "], False),
    "alone": ("""
        for j in ["h ", "k "]:
            sql += j
        """, ["S h k "], True),
    "in a loop, the text begun anew": ("""
        for i in r():
            sql = "N "
            for j in ["h ", "k "]:
                sql += j
        """, ["N h k "], True),
}  # fmt: skip


@pytest.mark.parametrize("kind", KNOWN_LOOPS)
def test_a_loop_over_known_items_is_unrolled_only_where_it_adds_once(kind):
    """Its passes, one after the other, are the text it leaves where the name is only added to and the loop is not come
    to again holding what it left; else the text is any text -- never a complete list that a run's text is not in."""
    body, texts, unrolled = KNOWN_LOOPS[kind]
    lines = textwrap.indent(textwrap.dedent(body).strip("\n"), "    ")
    _view_of, got = _read(f'def f(cur, r, c):\n    sql = "S "\n{lines}\n    cur.execute(sql)\n')
    assert got.complete
    read = [T.reading(one).text for one in got.templates]
    assert all(any(re.fullmatch(re.escape(one).replace(r"\{\}", ".*"), text) for one in read) for text in texts), read
    assert not unrolled or set(texts) <= set(read) and not any("{}" in one for one in read), read


#: A write of the text where no ``if`` says whether it runs (e() may raise, c() is any value).
BEHIND_NO_TEST = {
    "an except's body": "try:\n    e()\nexcept ValueError:\n    {}\n",
    "a try's else": "try:\n    e()\nexcept ValueError:\n    pass\nelse:\n    {}\n",
    "a case": "match c():\n    case 1:\n        {}\n",
    "a guarded case": "match c():\n    case _ if c():\n        {}\n",
    "an except inside an except": (
        "try:\n    try:\n        e()\n    except KeyError:\n        pass\nexcept ValueError:\n    {}\n"),
}


@pytest.mark.parametrize("write", ['sql += "d "', 'sql = "N "'])
@pytest.mark.parametrize("kind", BEHIND_NO_TEST)
def test_a_write_behind_no_test_that_did_not_run_says_nothing_of_the_tests_around_it(kind, write):
    """Under a test that holds (``m`` is "a"), the text without the write was dropped, and the rest said to be all."""
    block = textwrap.indent(BEHIND_NO_TEST[kind].format(write), "        ")
    _view_of, got = _read(
        f'def f(cur, e, c):\n    m = "a"\n    sql = "S "\n    if m:\n{block}    if m:\n        sql += "b "\n'
        "    cur.execute(sql)\n")
    assert got.complete
    texts = {T.reading(one).text for one in got.templates}
    assert texts == {"S b ", "S d b " if "+=" in write else "N b "}


def test_the_write_of_an_except_that_holds_the_read_too_is_told_by_its_tests():
    _view_of, got = _read("""
        def f(cur, e):
            m = "a"
            try:
                e()
            except ValueError:
                sql = "S "
                if m:
                    sql += "d "
                cur.execute(sql)
        """)
    assert [T.reading(one).text for one in got.templates] == ["S d "]


def test_a_walrus_before_a_plus_equals_is_a_chain_of_its_own_and_its_skipping_says_nothing():
    """``last_writes`` asks no way from a ``:=``; that ``x := "b"`` was not taken does not say ``m`` is false."""
    _view_of, got = _read("""
        def f(cur, p):
            m = "a"
            x = "x "
            if m:
                if p and (x := "b"):
                    x += "c "
            cur.execute("S " + x)
        """)
    assert got.complete
    assert "S x " in {T.reading(one).text for one in got.templates}
