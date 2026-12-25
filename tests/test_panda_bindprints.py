"""Which print shows the binds a run is handed, and what a line of it says (bamboo.codemap.panda.bindprints)."""

from __future__ import annotations

import ast
import datetime
import textwrap
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.callsites import CallSite, Closed, Outcome
from bamboo.codemap.core.corpus import read_modules, span_of
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import DefKey, Module, SiteKey, to_json
from bamboo.codemap.core.prints import Part, PrintKey, PrintSite, print_site_json
from bamboo.codemap.core.view import Sites
from bamboo.codemap.panda.view import BindPrint, BindPrints, PrintedText, Shown
from bamboo.codemap.sql import keys as K
from bamboo.codemap.sql.statement import read_statement, statement_json
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")
_OWN = Outcome(closed=Closed("premise", "builtin_runs_no_corpus_code", "python:no-corpus-dunder"))
TEXT = "UPDATE s.t SET a=:a WHERE x=:x"
PREFIX = (E.Literal("f < x="), E.Hole(None), E.Literal(" > "))
NEW = "varMap = {}\nvarMap[':x'] = a\n"
PRINT = "log.debug(sql + comment + str(varMap))\n"
RUN = "self.cur.execute(sql + comment, varMap)\n"


def _message(value: E.Expr) -> tuple[Part, ...]:
    """The parts a build reads of a message, a ``+`` of strings: *comment*, a name of one string, in place as it."""
    if isinstance(value, E.BinOp):
        return (*_message(value.left), *_message(value.right))
    if isinstance(value, E.Template):
        return tuple(part for one in value.parts for part in (
            _message(one.value) if isinstance(one, E.Hole) and isinstance(one.value, E.Name) else (one,)))  # fmt: skip
    if isinstance(value, E.Constant):
        return (E.Literal(str(value.value)),)
    return (E.Literal(" /* f */"),) if isinstance(value, E.Name) and value.id == "comment" else (E.Hole(value),)


def _build(body: str, texts: tuple[str, ...] = (TEXT,), complete: bool = True, prefix: tuple = (), suffix: tuple = (),
           names: str = "a, b, given, keys, held, log, sql, comment", head: str = ""
           ) -> tuple[BindPrints, list[SiteKey], list[PrintSite]]:  # fmt: skip
    """The answers over one method with *body*: a run's texts are *texts*, a ``log.debug(..)`` one PrintSite with the
    logger's *prefix* and *suffix*; ``str``, ``repr`` and ``print`` run no corpus code.  Also the runs and the prints,
    each in order.  *head*: what stands before the class."""
    source = f"{head}class P:\n    def f(self, {names}):\n" + textwrap.indent(textwrap.dedent(body), " " * 8)
    index = read_modules([(M, source.encode())])
    flow, def_ = FlowView(index), DefKey(M, "P.f")
    sites, statements, runs, prints = [], [], [], []
    calls = [one for one in ast.walk(index.trees[M]) if isinstance(one, ast.Call)]
    for node in sorted(calls, key=lambda one: (one.lineno, one.col_offset)):
        key, said = SiteKey(span_of(M, node), "call"), ast.unparse(node.func)
        if said == "self.cur.execute":
            callee: dict[str, Any] = {"node": "Attribute", "attr": "execute"}
            statements += [read_statement(K.StatementKey(key, K.digest(one)), one, (), lambda column: None)
                           for one in texts]  # fmt: skip
            runs.append({"site": to_json(key), "complete": complete})
        else:
            callee = {"node": "Name", "id": said}
        if said in ("self.cur.execute", "str", "repr", "print"):
            sites.append(CallSite(key, def_, (_OWN,), callee))
        if said == "log.debug":
            template = E.Template("concat", _message(flow.expr_of(span_of(M, node.args[0]))), None, prefix, suffix)
            prints.append(PrintSite(PrintKey(key, None, 0), def_, "DEBUG", template))
    fragment = SimpleNamespace(statements=[statement_json(one) for one in statements], statement_runs=runs,
                               print_sites=[print_site_json(one) for one in prints])  # fmt: skip
    found = BindPrints.of_fragment(fragment, Sites(sites, index, unheld={}))
    return found, list(dict.fromkeys(one.key.site for one in statements)), prints


def _of(body: str, **how: Any) -> tuple[BindPrint, ...]:
    """The prints given of the last run of *body*."""
    answers, runs, _prints = _build(body, **how)
    return answers.of(runs[-1])


WHOLE = PrintedText("", True, "", True)


@pytest.mark.parametrize(("body", "where"), [
    (NEW + PRINT + RUN, "before"), (NEW + RUN + PRINT, "after"),
    ("varMap = given.valuesMap()\nvarMap[':x'] = a\n" + PRINT + RUN, "before"),  # what else holds it runs nowhere
    # what may change the dict stands on no way between the two that passes neither again
    (NEW + "for one in keys:\n    varMap[':x'] = one\n    " + PRINT + "    " + RUN, "before"),
    ("for one in keys:\n    varMap = {':x': one}\n    " + PRINT + "    " + RUN + "    varMap.clear()\n", "before"),
    (NEW + "if given:\n    " + PRINT + "else:\n    varMap[':x'] = b\n" + RUN, "before"),
    # a handler's name is gone when it ends: past it nothing runs with the name
    (NEW + PRINT + "try:\n    a()\nexcept OSError as varMap:\n    pass\n" + RUN, "before"),
    # what stands between changes nothing of it
    (NEW + PRINT + "b = varMap[':x']\nb = len(keys)\nif varMap.get(':x'):\n    b = 1\n" + RUN, "before"),
    (NEW + PRINT + "held[':x'] = 2\nself.cur.execute(given, a)\n" + RUN, "before"),
    (NEW + PRINT + "given(**varMap)\ngiven(*varMap)\n" + RUN, "before"),
])  # fmt: skip
def test_a_print_of_the_dict_handed_is_given(body: str, where: str) -> None:
    (one,) = _of(body)
    assert (one.where, one.hole) == (where, 1) and one.text is not None


@pytest.mark.parametrize("body", [
    NEW + PRINT + "varMap = {':x': b}\n" + RUN,
    NEW + PRINT + "if given:\n    varMap = held\n" + RUN,
    NEW + PRINT + "for varMap in keys:\n    pass\n" + RUN,
    NEW + PRINT + "with given as varMap:\n    pass\n" + RUN,
    NEW + PRINT + "try:\n    a()\nexcept OSError as varMap:\n    " + RUN,
    NEW + PRINT + "import varMap\n" + RUN,
    NEW + PRINT + "def varMap():\n    pass\n" + RUN,
    NEW + PRINT + "match given:\n    case [varMap]:\n        pass\n" + RUN,
    NEW + PRINT + "b = (varMap := given)\n" + RUN,
    NEW + PRINT + "varMap[':x'] = b\n" + RUN,
    NEW + PRINT + "varMap[':x'] += 1\n" + RUN,
    NEW + PRINT + "del varMap[':x']\n" + RUN,
    NEW + PRINT + "varMap |= given\n" + RUN,
    NEW + PRINT + "varMap.update(given)\n" + RUN,
    NEW + PRINT + "varMap.pop(':x')\n" + RUN,
    NEW + PRINT + "b = varMap.setdefault\n" + RUN,
    NEW + PRINT + "given(varMap)\n" + RUN,
    NEW + PRINT + "given(one=varMap)\n" + RUN,
    NEW + PRINT + "if given.fill(varMap):\n    pass\n" + RUN,
    NEW + PRINT + "global varMap\n" + RUN,
    NEW + "varMap = " + RUN.strip() + "\n" + PRINT + "a(self.cur)\n",
    "def g():\n    nonlocal varMap\n    varMap = b\n" + NEW + PRINT + "g()\n" + RUN,
    # another name may hold the dict, and something runs between
    NEW + "held = varMap\n" + PRINT + "held[':x'] = b\n" + RUN,
    NEW + "given.one = varMap\n" + PRINT + "given.change()\n" + RUN,
    "varMap = given.valuesMap()\n" + PRINT + "given.change()\n" + RUN,
    NEW + "def g():\n    varMap[':x'] = b\n" + PRINT + "g()\n" + RUN,
    # a way between the two that a turn of the loop makes
    "varMap = {}\nfor one in keys:\n    if one:\n        " + PRINT + "    varMap[':x'] = one\n" + RUN,
    # .. whose head binds the name anew, the run not made in that turn
    "for varMap in keys:\n    if varMap:\n        " + RUN + PRINT,
    # the name is another's at the one place
    NEW + "if given:\n    " + PRINT + "    return\nvarMap[':x'] = b\n" + RUN,
    # a hole that is not the dict whole, or not once
    NEW + "log.debug(sql + comment + str(varMap[':x']))\n" + RUN,
    NEW + "log.debug(sql + comment + str([varMap]))\n" + RUN,
    NEW + "log.debug('a' + str(varMap) + str(varMap))\n" + RUN,
    NEW + "log.debug(sql + comment + given(varMap))\n" + RUN,
    # no name handed, nothing handed
    NEW + PRINT + "self.cur.execute(sql + comment, {':x': a})\n",
    NEW + PRINT + "self.cur.execute(sql + comment)\n",
    NEW + PRINT + "self.cur.execute(*varMap, varMap)\n",
])  # fmt: skip
def test_a_print_that_may_show_another_dict_is_not_given(body: str) -> None:
    assert _of(body) == ()


@pytest.mark.parametrize("how", [
    {"body": NEW + "str = given\n" + PRINT + RUN}, {"head": "str = make\n"}, {"head": "from made import *\n"},
    {"head": "from made import str\n"}, {"head": "def str(x):\n    return ''\n"},
    {"names": "a, given, keys, held, log, sql, comment, str"},
    {"body": NEW + "global str\n" + PRINT + RUN}, {"head": "def other():\n    global str\n    str = make\n"},
])  # fmt: skip
def test_a_name_that_hides_the_builtin_prints_what_it_likes(how: dict[str, Any]) -> None:
    """The auditor's control: ``str`` is the builtin's only where nothing of the def, of one around it or of the file
    binds the name."""
    assert len(_of(NEW + PRINT + RUN)) == 1
    assert _of(**{"body": NEW + PRINT + RUN, **how}) == ()


def test_a_run_that_puts_a_value_into_its_dict_is_not_shown_by_a_print_after_it() -> None:
    into = ("INSERT INTO s.t (a) VALUES (:a) RETURNING x INTO :x",)
    assert _of(NEW + RUN + PRINT, texts=into) == ()
    assert len(_of(NEW + PRINT + RUN, texts=into)) == 1


def test_a_print_beside_another_run_is_given_only_where_the_dict_is_the_same() -> None:
    body = NEW + PRINT + RUN + "log.debug(f'done {varMap}')\n" + "varMap[':x'] = b\n" + PRINT + RUN
    answers, runs, prints = _build(body)
    first, second = (answers.of(one) for one in runs)
    assert [(one.print, one.where) for one in first] == [(prints[0].key.site, "before"), (prints[1].key.site, "after")]
    assert [(one.print, one.where) for one in second] == [(prints[2].key.site, "before")]


@pytest.mark.parametrize(("message", "run", "text"), [
    ("sql + comment + str(varMap)", "sql + comment", WHOLE),
    ("sql + comment + repr(varMap)", "sql + comment", WHOLE),
    ("f'{sql}{comment}{varMap}'", "sql + comment", WHOLE),
    ("'running sql: ' + sql + comment + ' var:' + str(varMap)", "sql + comment",
     PrintedText("running sql: ", True, " var:", True)),
    ("f'{b}: {sql} {varMap}'", "sql", PrintedText(": ", False, " ", True)),
    ("sql + str(varMap)", "sql + ' /* f */'", PrintedText("", True, "", False)),
    ("f'{sql} {varMap}'", "sql + comment", PrintedText("", True, " ", False)),  # comment = ' /* f */'
    ("sql + str(varMap)", "sql + given", None),  # no comment that is known
    ("str(varMap)", "sql + comment", None),
    ("given + str(varMap)", "sql + comment", None), ("f'{sql}{varMap!s}'", "sql", WHOLE),
    ("sql + a + str(varMap)", "sql", None),  # what stands between is no string
    ("comment + sql + str(varMap)", "sql + comment", PrintedText("", False, "", False)),
    ("sql + str(varMap) + comment", "sql + comment", PrintedText("", True, "", False)),
    ("sql + given + str(varMap)", "sql + comment", None),
    ("make() + str(varMap)", "make()", None),  # read again, it may be another text
    ("sql.strip() + str(varMap)", "sql.strip()", None), ("sql + str(a) + str(varMap)", "sql + str(b)", None),
    ("f'{sql!r}{varMap}'", "sql", None), ("'UPDATE t' + str(varMap)", "'UPDATE t'", WHOLE),
])  # fmt: skip
def test_the_text_is_placed_where_the_message_holds_the_run_s_own_pieces(
        message: str, run: str, text: Optional[PrintedText]) -> None:  # fmt: skip
    body = f"comment = ' /* f */'\nsql = {TEXT!r}\n" + NEW + f"log.debug({message})\nself.cur.execute({run}, varMap)\n"
    (one,) = _of(body)
    assert one.text == text


@pytest.mark.parametrize("between", [
    "sql += ' AND x=:x'\n", "sql = given\n", "if given:\n    sql = sql + ' AND x=:x'\n", "comment = given\n",
])  # fmt: skip
def test_a_text_that_may_have_changed_since_the_print_is_not_given_and_the_dict_still_is(between: str) -> None:
    """The auditor's control: ``sql + str(m)`` printed, then ``sql += ..`` before the run."""
    head = f"comment = given\nsql = {TEXT!r}\n" + NEW
    (one,) = _of(head + PRINT + between + RUN)
    assert one.text is None and one.where == "before"
    (one,) = _of(head + between + PRINT + RUN)
    assert one.text == WHOLE


def test_a_text_bound_again_in_a_turn_of_a_loop_is_not_given() -> None:
    """The bindings that reach the two places are the same; a way between them passes one."""
    body = NEW + "sql = b\nwhile keys:\n    " + PRINT + "    if given:\n        sql = a\n    " + RUN
    before, after = _of("comment = b\n" + body)  # the next turn prints the dict of this one's run
    assert (before.where, after.where) == ("before", "after") and before.text is None and after.text == WHOLE


# --- a line ---

LINE = "UPDATE s.t SET a=:a WHERE x=:x"
BODY = "comment = ' /* f */'\nsql = given\n" + NEW + PRINT + RUN


def _read(message: str, body: str = BODY, **how: Any) -> Optional[Shown]:
    answers, runs, prints = _build(body, **how)
    (one,) = answers.of(runs[-1])
    return answers.read(one, prints[-1], message)


def test_a_line_says_the_values_the_columns_set_and_the_row_taken() -> None:
    message = LINE + " /* f */{':a': datetime.datetime(2026, 12, 1, 3, 4), ':x': 5}"
    shown = _read("f < x=5 > " + message, prefix=PREFIX)
    assert shown is not None and shown.statement is not None
    assert shown.binds == {":a": datetime.datetime(2026, 12, 1, 3, 4), ":x": 5}
    said = shown.statement
    assert said.op == "update" and [one.table.name for one in said.tables] == ["t"]
    assert [(one.column.column, one.kind, said.text[one.value.start : one.value.end]) for one in said.sets
            if one.value is not None] == [("a", "bind", ":a")]  # fmt: skip
    assert [(one.column.column, one.scope, one.bind) for one in said.pairs] == [("x", "row", ":x")]
    assert said.text == TEXT and shown.of == (K.StatementKey(said.key.site, K.digest(TEXT)),)


def test_a_line_gives_each_column_its_value_and_names_those_whose_value_it_does_not_say() -> None:
    line = ("UPDATE s.t SET a=:a,b='x y',c=5,d=e,e=CURRENT_DATE,g=g+:n,h=NULL,i='None',j=:gone WHERE x=:x AND k=:k"
            " /* f */{':a': None, ':n': 1, ':x': 5, ':k': 2}")  # fmt: skip
    shown = _read(line, texts=("UPDATE s.t SET {} WHERE {}",))
    assert shown is not None
    assert {one.column: value for one, value in shown.written.items()} == {"a": None, "b": "x y", "c": 5,
                                                                             "h": None, "i": "None"}  # fmt: skip
    assert {one.column for one in shown.computed} == {"d", "e", "g", "j"}
    assert shown.unread == ()
    shown = _read("DELETE FROM s.t WHERE x=:x /* f */{':x': 5}", texts=("DELETE FROM s.t WHERE x=:x",))
    assert shown is not None and shown.binds == {":x": 5}
    assert not shown.written and not shown.computed and not shown.unread


@pytest.mark.parametrize(("text", "written", "unread"), [
    ("UPDATE s.t SET c=:x,(a,b)=(SELECT 1,2 FROM u)", ["c"], ("SET (a,b)=(SELECT 1,2 FROM u)",)),
    ("INSERT INTO s.t VALUES (:x,1)", [], ("t",)), ("INSERT INTO s.t (a,b) VALUES (:x)", ["a"], ("b",)),
    ("MERGE INTO s.t USING u ON (t.x=u.x) WHEN MATCHED THEN UPDATE SET t.a=:x", [], ("MERGE",)),
    ("INSERT INTO s.t (a) VALUES (:x)", ["a"], ()),
])  # fmt: skip
def test_a_line_names_what_of_its_statement_sets_columns_that_are_not_read(
        text: str, written: list[str], unread: tuple[str, ...]) -> None:  # fmt: skip
    """A column in neither mapping is not set only where nothing is left unread."""
    shown = _read(text + " /* f */{':x': 5}", texts=(text,))
    assert shown is not None and [one.column for one in shown.written] == written and shown.unread == unread


@pytest.mark.parametrize("message", [
    "f < x=5 > UPDATE s.t SET a=:a WHERE x > :x AND b=' > ' /* f */{':x': \"it's {b} > c\"}",  # the prefix's end again
    "f < x=a > b > UPDATE s.t SET a=:a WHERE x=:x /* f */{':x': \"it's {b} > c\"}",
])  # fmt: skip
def test_the_text_begins_where_what_is_left_reads_as_one_statement(message: str) -> None:
    shown = _read(message, prefix=PREFIX, texts=("UPDATE s.t SET a=:a WHERE {}",))
    assert shown is not None and shown.statement is not None
    assert shown.statement.text.startswith("UPDATE s.t") and shown.binds == {":x": "it's {b} > c"}
    assert shown.of is not None and len(shown.of) == 1


def test_a_prefix_not_known_and_a_suffix_are_left_out() -> None:
    message = "g < y > UPDATE s.t SET a=:a WHERE x=:x /* f */{':x': 1} (mem usage 5 MB)"
    suffix = (E.Literal(" (mem usage "), E.Hole(None), E.Literal(" MB)"))
    shown = _read(message, prefix=(E.Hole(None),), suffix=suffix)
    assert shown is not None and shown.statement is not None
    assert shown.statement.text == TEXT and shown.binds == {":x": 1}


@pytest.mark.parametrize("message", [
    LINE + " /* f */{':x': 5",  # a line cut short
    LINE + " /* f */[5]", LINE + " /* f */{5: 1}", "done /* f */{':x': 5}", "UPDATE SET WHERE /* f */{':x': 5}",
    LINE + " /* g */{':x': 5}", "f < x=5 > " + LINE + " /* f */{':x': 5}",  # a line of no such print
])  # fmt: skip
def test_a_line_that_does_not_read_whole_says_nothing(message: str) -> None:
    assert _read(message) is None


def test_the_lead_and_the_gap_are_no_part_of_the_text() -> None:
    body = "sql = given\n" + NEW + "log.debug('sql: ' + sql + ' var:' + str(varMap))\nself.cur.execute(sql, varMap)\n"
    shown = _read("sql: " + LINE + " var:{':x': 5}", body)
    assert shown is not None and shown.statement is not None and shown.statement.text == TEXT
    body = "sql = given\n" + NEW + "log.debug(f'{b}: {sql} {varMap}')\nself.cur.execute(sql, varMap)\n"
    shown = _read("a: b: " + LINE + " {':x': 5}", body)  # nothing but the reading says where it begins
    assert shown is not None and shown.statement is not None and shown.statement.text == TEXT


@pytest.mark.parametrize(("text", "is_it"), [
    (TEXT, True), ("UPDATE {}.t SET a=:a WHERE x=:x", True), ("UPDATE s.t SET \ue000a=:a,b=:b\ue001 WHERE x=:x", True),
    (TEXT + " /* f */", True), ("UPDATE {}.t SET a=:a WHERE {}=:x{}", True),
    ("UPDATE s.u SET a=:a WHERE x=:x", False), ("UPDATE s.t SET a=:a", False), ("UPDATE {}.t SET b=:b WHERE {}", False),
    ("UPDATE s.t SET a=:a WHERE x=:x AND {}", False), ("UPDATE s.t SET a=:a WHERE x=:x{}=:x", False),
    ("UPDATE s.u SET {} WHERE x=:x", False), ("UPDATE s.t SET {} WHERE x=:y", False),
    ("{}UPDATE s.t SET a=:a{}", True), ("{}SET{}UPDATE{}", False),
])  # fmt: skip
def test_a_line_is_of_the_texts_that_may_have_been_written_so(text: str, is_it: bool) -> None:
    message = LINE + " /* f */{':x': 5}"
    shown = _read(message, texts=(text,))
    assert shown is not None and (shown.of != ()) is is_it
    shown = _read(message, texts=(text,), complete=False)  # the run may have a text not read
    assert shown is not None and (shown.of is not None) is is_it


def test_a_message_that_goes_on_is_not_read_where_the_line_does_not() -> None:
    """Nothing before the text but the lead: a line that begins otherwise is another's."""
    body = "sql = given\n" + NEW + "log.debug(sql + str(varMap))\nself.cur.execute(sql, varMap)\n"
    assert _read(LINE + "{':x': 5}", body) is not None
    assert _read("so " + LINE + "{':x': 5}", body) is None


def test_a_list_is_any_list_where_the_record_spells_it_as_one_bind() -> None:
    """insertFilesForDataset_JEDI's sum of its inputs' events: lines the querier held were read as no run's."""
    body = "comment = ' /* f */'\nsql = given\n" + NEW + PRINT + RUN
    line = "UPDATE s.t SET a=:a WHERE x=:x AND type IN (:type_input,:type_pseudo_input) /* f */{':x': 5}"
    shown = _read(line, body, texts=("UPDATE {}.t SET a=:a WHERE x=:x AND type IN (:type___in)",))
    assert shown is not None and shown.of is not None and len(shown.of) == 1
    shown = _read(line, body, texts=("UPDATE {}.t SET a=:a WHERE x=:x AND kind IN (:type___in)",))
    assert shown is not None and shown.of == ()


def test_a_line_whose_text_is_not_known_gives_the_dict_alone_where_it_can_stand_at_one_place() -> None:
    body = NEW + "log.debug('for ' + given + ' with ' + str(varMap))\nself.cur.execute(sql, varMap)\n"
    assert _read("for a with {':x': 5}", body) == Shown({":x": 5}, None, None)
    assert _read("for a with b with {':x': 5}", body) is None
    assert _read("for a with 5", body) is None


def test_a_line_is_read_as_a_line_of_the_print_given_alone() -> None:
    answers, runs, prints = _build(BODY + "log.debug('x')\n")
    (one,) = answers.of(runs[0])
    assert answers.read(one, prints[0], LINE + " /* f */{':x': 5}") is not None
    assert answers.read(one, prints[1], "x") is None
