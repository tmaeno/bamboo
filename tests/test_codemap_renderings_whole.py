"""The renderer's texts against the ways Python has: a name bound any way it knows."""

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
