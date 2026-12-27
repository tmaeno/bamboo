"""What a print inside the cursor's own execute says of the statement handed in (bamboo.codemap.panda.cursorprints): which
statements surely leave its line, which binds it shows, and that the same code written another way says the same or nothing."""

from __future__ import annotations

import ast
import textwrap
from typing import Any

import pytest

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.corpus import read_modules, span_of
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import DefKey, Module, SiteKey
from bamboo.codemap.core.prints import PrintKey, PrintSite, print_site_json
from bamboo.codemap.core.texts import match
from bamboo.codemap.panda.view import CursorPrint, CursorPrints, named_binds
from bamboo.codemap.sql.text import REPEAT_CLOSE, REPEAT_OPEN
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/cursor.py")
HEAD = """\
TABLES = ("TASKS", "JOBS")

def wanted(sql):
    head = " ".join(sql.upper().split()).split(" WHERE ")[0]
    return ("UPDATE " in head or "INSERT " in head) and "STATUS" in head and any(table in head for table in TABLES)

def fix(binds):
    binds[":id"] = 1

def shown(binds):
    ret = {}
    for key, val in binds.items():
        if "ID" in key.upper() or "STATUS" in key.upper():
            if hasattr(val, "getvalue"):
                val = val.getvalue()
            ret[key] = val
    return ret
"""
EXECUTE = """\
def execute(self, sql, varDict=None, cur=None):
    if varDict is None:
        varDict = {}
    if cur is None:
        cur = self.cur
    given = sql
    sql = self.change(sql)
    if self.backend == "oracle":
        ret = cur.execute(sql, varDict)
    else:
        ret = cur.execute(sql.lower(), other(varDict))
    self.tell(given, [varDict], cur)
    return ret
"""
MANY = """\
def executemany(self, sql, params):
    if sql is None:
        raise ValueError("no statement")
    given = sql
    self.cur.executemany(self.change(sql), params)
    self.tell(given, params, self.cur)
"""
TELL = """\
def tell(self, sql, params, cur):
    try:
        if not wanted(sql):
            return
        by = place(2)
        for binds in params:
            log.debug(f"wrote by={by} n={cur.rowcount} {shown(binds)}")
    except Exception as e:
        log.error(f"failed: {e}")
"""
REST = """\
def change(self, sql):
    return sql

class SQLDumper:
    def execute(self, sql, binds):
        return self.cursor.execute(sql, binds)
"""


def _read(execute: str = EXECUTE, many: str = MANY, tell: str = TELL, head: str = HEAD) -> CursorPrints:
    source = head + "\nclass WrappedCursor:\n" + textwrap.indent("\n".join((execute, many, tell)), "    ") + "\n" \
        + textwrap.indent(REST.partition("class ")[0], "    ") + "class " + REST.partition("class ")[2]  # fmt: skip
    index = read_modules([(M, source.encode())])
    flow = FlowView(index)
    prints = []
    for node in ast.walk(index.trees[M]):
        if isinstance(node, ast.Call) and ast.unparse(node.func).startswith("log."):
            site, text = SiteKey(span_of(M, node), "call"), flow.expr_of(span_of(M, node.args[0]))
            if not isinstance(text, E.Template):
                text = E.Template("concat", (E.Literal(str(getattr(text, "value", ""))),))
            prints.append(print_site_json(PrintSite(PrintKey(site, None, 0), DefKey(M, "WrappedCursor.tell"), "DEBUG", text)))
    return CursorPrints(flow, prints)


def _one(found: CursorPrints, name: str = "execute") -> CursorPrint:
    (one,) = [one for one in found.prints if one.method.qualname == f"WrappedCursor.{name}"]
    return one


STATEMENTS = (("UPDATE s.TASKS SET status=:status WHERE id=:id", True),
              ("INSERT INTO s.JOBS (id,jobstatus) VALUES (:id,:jobstatus)", True),
              ("update s.tasks set status=:status where id=:id", True),
              ("UPDATE s.TASKS SET name=:name WHERE status=:status", False), ("SELECT status FROM s.TASKS", False),
              ("UPDATE s.FILES SET status=:status WHERE id=:id", False))  # fmt: skip


def test_a_line_of_the_runner_is_of_every_statement_that_passes_its_tests() -> None:
    found = _read()
    assert not found.unread and len(found.prints) == 2
    for name, many in (("execute", False), ("executemany", True)):
        one = _one(found, name)
        assert [one.surely_of(text) for text, _ in STATEMENTS] == [says for _, says in STATEMENTS]
        assert (one.many, one.frames, one.binds, one.count) == (many, 2, 2, 1) and len(one.failed) == 1
        assert [one.shows(bind) for bind in (":id", ":newStatus", ":name")] == [True, True, False]


def test_a_test_is_asked_of_a_statement_written_over_lines_too() -> None:
    """The map writes one space for any white space, so a test on the text as it came may miss the statement."""
    head = HEAD.replace('" ".join(sql.upper().split())', "sql.upper()")
    one = _one(_read(head=head))
    assert not any(one.surely_of(text) for text, says in STATEMENTS if says)


SAME = {
    "the-test-turned": ("tell", "        if not wanted(sql):\n            return\n", "        if wanted(sql):\n            pass\n        else:\n            return\n"),
    "the-test-outside": ("execute", "    self.tell(given, [varDict], cur)", "    if wanted(given):\n        self.tell(given, [varDict], cur)"),
    "more-in-the-arm": ("tell", "        if not wanted(sql):\n            return\n", "        if not wanted(sql):\n            log.debug('none')\n            return None\n"),
    "handed-by-name": ("execute", "self.tell(given, [varDict], cur)", "self.tell(sql=given, params=[varDict], cur=cur)"),
    "binds-in-a-name": ("tell", "            log.debug(f\"wrote by={by} n={cur.rowcount} {shown(binds)}\")",
                        "            held = shown(binds)\n            log.debug(f\"wrote by={by} n={cur.rowcount} {held}\")"),
    "count-in-front": ("tell", "n={cur.rowcount} {shown(binds)}", "{shown(binds)} n={cur.rowcount}"),
    "the-arms-turned": ("execute", 'if self.backend == "oracle":\n        ret = cur.execute(sql, varDict)\n    else:\n        ret = cur.execute(sql.lower(), other(varDict))',
                        'if self.backend != "oracle":\n        ret = cur.execute(sql.lower(), other(varDict))\n    else:\n        ret = cur.execute(sql, varDict)'),
    "a-comprehension": ("head", HEAD[HEAD.index("    ret = {}"):], '    return {k: v for k, v in binds.items() if "ID" in k.upper() or "STATUS" in k.upper()}\n'),
    "skipped-entries": ("head", '        if "ID" in key.upper() or "STATUS" in key.upper():\n            if hasattr(val, "getvalue"):\n                val = val.getvalue()\n            ret[key] = val\n',
                        '        if not ("ID" in key.upper() or "STATUS" in key.upper()):\n            continue\n        ret[key] = val\n'),
}  # fmt: skip


def _with(where: str, old: str, new: str) -> CursorPrints:
    given = {"execute": EXECUTE, "tell": TELL, "head": HEAD, "many": MANY}
    assert given[where].count(old) == 1
    return _read(**{where: given[where].replace(old, new)})


@pytest.mark.parametrize("change", SAME.values(), ids=SAME)
def test_the_same_code_written_another_way_says_the_same(change: tuple[str, str, str]) -> None:
    one = _one(_with(*change))
    assert [one.surely_of(text) for text, _ in STATEMENTS] == [says for _, says in STATEMENTS]
    assert [one.shows(bind) for bind in (":id", ":newStatus", ":name")] == [True, True, False]


NOT_SURE = {
    "a-way-past-it": ("execute", "    self.tell(", "    if ret is None:\n        return ret\n    self.tell("),
    "before-the-run": ("execute", "    sql = self.change(sql)\n", "    self.tell(given, [varDict], cur)\n    return None\n"),
    "a-clock": ("tell", "if not wanted(sql):", "if not wanted(sql) or quiet():"),
    "no-try": ("tell", TELL, TELL.replace("    try:\n", "    if True:\n").partition("    except")[0]),
    "a-silent-except": ("tell", '        log.error(f"failed: {e}")', "        pass"),
    "a-narrow-except": ("tell", "except Exception as e", "except KeyError as e"),
    "binds-changed": ("execute", "    self.tell(", "    varDict[':status'] = 1\n    self.tell("),
    "handed-to-another": ("execute", "    self.tell(", "    another.fix(varDict)\n    self.tell("),
    "handed-to-one-that-changes-them": ("execute", "    self.tell(", "    fix(varDict)\n    self.tell("),
    "binds-of-another": ("execute", "[varDict]", "[other(varDict)]"),
    "another-statement": ("execute", "self.tell(given,", "self.tell(ret,"),
    "an-entry-changed": ("head", "            ret[key] = val\n", "            ret[key] = val[:5]\n"),
    "some-entries-unsure": ("head", '"ID" in key.upper() or', "secret(key) or"),
}  # fmt: skip


@pytest.mark.parametrize("change", NOT_SURE.values(), ids=NOT_SURE)
def test_a_line_that_may_be_missing_or_show_another_thing_is_not_relied_on(change: tuple[str, str, str]) -> None:
    for one in _with(*change).prints:
        if one.method.qualname.endswith(".execute"):
            assert not (one.surely_of(STATEMENTS[0][0]) and one.shows(":id"))


def test_a_count_of_another_cursor_is_not_the_statements() -> None:
    assert _one(_with("execute", "[varDict], cur)", "[varDict], self.other)")).count is None


def test_a_class_that_hands_a_statement_on_is_told_by_its_lines() -> None:
    found = _read()
    assert found.flow.index is not None
    record = next(one for key, one in found.flow.index.records.items() if key.qualname == "SQLDumper.execute")
    assert found.hands_on("cursor.py", record.span.line) and not found.hands_on("cursor.py", 1)
    assert not found.hands_on("other.py", record.span.line)


def _line(found: CursorPrints, prints: Any, text: str) -> Any:
    one = _one(found)
    (template,) = found._templates[one.site]
    captures = match(template, text, prints)
    return None if captures is None else one.said(template, captures, prints)


@pytest.mark.parametrize("tell", [TELL, TELL.replace("n={cur.rowcount} {shown(binds)}", "{shown(binds)} n={cur.rowcount}"),
                                  TELL.replace("{shown(binds)}", "{shown(binds)} end")], ids=["last", "first", "more-after"])
def test_the_count_and_the_binds_of_a_line_are_read_as_what_they_are(tell: str) -> None:
    """Between them any space may be the one the print wrote, where each is any text."""
    found = _read(tell=tell)

    def line(count: str, binds: str, by: str = "f:m.py:7") -> Any:
        said = ("n=%s %s" if tell == TELL else "%s n=%s" if "n=" not in tell.split("shown(binds)")[0] else "n=%s %s end")
        return _line(found, "owner", f"wrote by={by} " + said % ((binds, count) if said.startswith("%s") else (count, binds)))

    for binds in ({":id": 7, ":status": "a b"}, {":id": 7, ":status": "x n=3 {'a': 1}"}, {":id": 7, ":status": "} n=1"}, {}):
        got = line("12", str(binds))
        assert (got.count, got.binds) == (12, binds) and [text for hole, text in got.captures.items() if hole in got.sole][0] == "f:m.py:7"
    assert line("None", "{':id': 7}").count is None and line("-1", "{':id': 7}").count == -1
    for count, binds in (("x", "{':id': 7}"), ("1", "{':id': 7"), ("1", "a text"), ("1", "{7: 7}")):
        assert line(count, binds) is None


def test_a_call_hands_its_statement_to_the_method_it_names() -> None:
    found = _read()
    calls = {ast.unparse(node): SiteKey(span_of(M, node), "call") for node in ast.walk(found.flow.index.trees[M])  # type: ignore[union-attr]
             if isinstance(node, ast.Call)}  # fmt: skip
    for text, name in (("self.cur.executemany(self.change(sql), params)", "executemany"),
                       ("cur.execute(sql, varDict)", "execute"), ("wanted(sql)", "execute")):  # fmt: skip
        assert found.of(calls[text]) == (_one(found, name),)


def test_the_binds_a_text_names_are_told_with_whether_they_are_every_one() -> None:
    assert named_binds("UPDATE t SET a=:a,b=':x' WHERE id=:id") == (frozenset({":a", ":id"}), True)
    assert not named_binds(f"UPDATE t SET a=:a WHERE id IN ({REPEAT_OPEN}:id{{}},{REPEAT_CLOSE})")[1]


def test_a_line_with_two_dicts_that_may_be_the_binds_is_not_read() -> None:
    found = _read(tell=TELL.replace("wrote by={by} n={cur.rowcount} {shown(binds)}", "{by} {shown(binds)} {by}"))
    assert _line(found, "owner", "f {':id': 7} g").binds == {":id": 7}
    assert _line(found, "owner", "f {':id': 7} {':id': 8} g") is None
    # what else a line shows is said to be sure only where it is
    beside = _read(tell=TELL.replace("wrote by={by} n={cur.rowcount} {shown(binds)}", "{by} {by} {shown(binds)}"))
    assert len(_line(beside, "owner", "f g {':id': 7}").sole) == 2 and not _line(beside, "owner", "f g h {':id': 7}").sole
