"""What may stand under a bind when its statement runs (bamboo.codemap.panda.bindfills; design bind_fills d1)."""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core.callsites import (
    Builder,
    CallSite,
    Closed,
    Outcome,
    Target,
)
from bamboo.codemap.core.corpus import read_modules, span_of
from bamboo.codemap.core.keys import DefKey, Module, SiteKey, Span, to_json
from bamboo.codemap.core.view import Sites
from bamboo.codemap.panda import bindfills as BF
from bamboo.codemap.panda.view import BindFills, Fills
from bamboo.codemap.sql import keys as K
from bamboo.codemap.sql.statement import read_statement, statement_json
from tests.codemap_roots import FIXTURE, fixture_roots

M = Module(FIXTURE, "pkg/m.py")
_OWN = Outcome(closed=Closed("premise", "builtin_runs_no_corpus_code", "python:no-corpus-dunder"))
TEXT = "UPDATE t SET a=:a WHERE x=:x"
RUN = "self.cur.execute(S, varMap)\n"


def _build(body: str, text: str = TEXT, first: str = "SELECT b FROM u WHERE x=:x",
           complete: bool = True, maker: str = "", ways: Optional[tuple[Outcome, ...]] = None
           ) -> tuple[BindFills, list, list[str]]:  # fmt: skip
    """The answers over one method with *body*: its ``self.cur.execute(S, ..)`` (or ``S + ..``) runs *text*, an
    ``execute(T, ..)`` before it *first*, every text of it where *complete*; ``str`` and ``print`` run no corpus code.  *maker*: the body
    of a method ``make`` that ``self.make(..)`` calls, or ends as *ways* say."""
    source = "class P:\n    def f(self, a, b, given, keys, held):\n" + textwrap.indent(textwrap.dedent(body), " " * 8)
    made = source.count("\n") + 1
    if maker:
        source += "\n" + textwrap.indent(textwrap.dedent(maker), " " * 4)
    index = read_modules([(M, source.encode())])
    sites, statements, runs = [], [], []
    for node in ast.walk(index.trees[M]):
        if not isinstance(node, ast.Call):
            continue
        key, said = SiteKey(span_of(M, node), "call"), ast.unparse(node.func)
        scope = DefKey(M, "P.make" if maker and node.lineno > made else "P.f")
        runner = said in ("self.cur.execute", "held.cur.execute")
        callee = {"node": "Attribute", "attr": "execute"} if runner else {"node": "Name", "id": said}
        if runner or said in ("str", "print"):
            sites.append(CallSite(key, scope, (_OWN,), callee))
        if said == "self.make" and maker:
            target = Outcome(targets=(Target(DefKey(M, "P.make")),))
            sites.append(CallSite(key, scope, ways or (target,), {"node": "Attribute", "attr": "make"}))
        if runner:
            what = text if ast.unparse(node.args[0]).split()[0] == "S" else first
            one = read_statement(K.StatementKey(key, K.digest(what)), what, (), lambda column: None)
            statements.append(one)
            runs.append({"site": to_json(key), "complete": complete or what == text})
    fragment = SimpleNamespace(statements=[statement_json(one) for one in statements], statement_runs=runs)
    asked = [one for one in statements if one.text == text]
    return BindFills.of_fragment(fragment, Sites(sites, index, unheld={})), asked, source.splitlines()


def _ask(body: str, bind: str = ":x", **texts: Any) -> tuple[list[str], tuple[str, ...], bool]:
    """The expressions that may fill *bind* at the last run of S, each ``value`` or ``value under key``; why there may
    be more; whether it rests on what a runner changes."""
    answers, asked, lines = _build(body, **texts)
    found = answers.of(asked[-1], bind)

    def said(span: Span) -> str:
        return lines[span.line - 1].encode()[span.col : span.end_col].decode()

    return ([said(one.value) + (f" under {said(one.key)}" if one.key is not None else "") for one in found.fills],
            found.why, bool(found.premises))  # fmt: skip


NEW = "varMap = {}\n"


@pytest.mark.parametrize(("body", "fills"), [
    (NEW + "varMap[':x'] = a\n" + RUN, ["a"]),
    ("varMap = {':x': a, ':a': b}\n" + RUN, ["a"]), ("varMap = dict()\nvarMap[':x'] = a\n" + RUN, ["a"]),
    ("self.cur.execute(S, {':a': b, ':x': a})\n", ["a"]),
    ("self.cur.execute(S, {':x': a, given: b})\n", ["a", "b under given"]),
    ("self.cur.execute(S, {':x': b, ':x': a})\n", ["a"]),
    ("varMap = {k: b for k in keys}\nvarMap[':x'] = a\n" + RUN, ["a"]),
    # the last one is the one: an earlier store, an earlier dict of the name
    (NEW + "varMap[':x'] = b\nvarMap[':x'] = a\n" + RUN, ["a"]),
    (NEW + "varMap[':x'] = b\nheld.append(varMap)\nvarMap = {}\nvarMap[':x'] = a\n" + RUN, ["a"]),
    # two dicts under one name, and a store that both reach
    (NEW + "varMap[':x'] = a\nif given:\n    varMap = {}\nvarMap[':x'] = b\n" + RUN, ["b"]),
    (NEW + "if given:\n    varMap = {':y': b}\nvarMap[':x'] = a\n" + RUN, ["a"]),
    ("if given:\n    varMap = {':x': a}\nelse:\n    varMap = {':x': b}\n" + RUN, ["a", "b"]),
    (NEW + "varMap[':x'] = a\nif given:\n    varMap = {}\nvarMap[keys] = b\nvarMap[':x'] = a\n" + RUN, ["a"]),
    (NEW + "for k in keys:\n    varMap[':x'] = a\n    " + RUN + "    varMap = {}\n", ["a"]),
    # several: two arms, and a key computed at run time (record_job_status_change)
    (NEW + "if given:\n    varMap[':x'] = a\nelse:\n    varMap[':x'] = b\n" + RUN, ["a", "b"]),
    (NEW + "varMap[':x'] = a\nfor k in varMap:\n    if varMap[k] == 'NULL':\n        varMap[k] = None\n" + RUN,
     ["a", "None under k"]),
    (NEW + "varMap[':x'] = a\nfor k in keys:\n    varMap[k] = b\n" + RUN, ["a", "b under k"]),
    # a computed key that cannot be this one, by its shape
    (NEW + "varMap[':x'] = a\nfor k in keys:\n    varMap[f':p_{k}'] = b\n" + RUN, ["a"]),
    # uses that keep the dict apart
    (NEW + "varMap[':x'] = a\nprint(S + str(varMap))\nif varMap and ':x' in varMap:\n    b = varMap[':x']\n" + RUN,
     ["a"]),
    (NEW + "varMap[':x'] = a\nprint(f'{varMap}')\nb = {**varMap}\n" + RUN, ["a"]),
    (NEW + "self.go(*varMap)\nself.go(**varMap)\nb = str(object=varMap)\nvarMap[':x'] = a\n" + RUN, ["a"]),
    (NEW + "varMap[':x'] = a\nif not varMap:\n    b = [k for k in keys if varMap]\n" + RUN, ["a"]),
    # held by another after the run, or on another arm
    (NEW + "varMap[':x'] = a\n" + RUN + "held.append(varMap)\n", ["a"]),
    (NEW + "varMap[':x'] = a\nif given:\n    " + RUN + "else:\n    held.append(varMap)\n", ["a"]),
    # a def inside with a name of its own
    ("def g(varMap):\n    varMap[':x'] = b\n" + NEW + "varMap[':x'] = a\n" + RUN, ["a"]),
    ("def g():\n    global varMap\n    varMap = b\n" + NEW + "varMap[':x'] = a\n" + RUN, ["a"]),
    ("def g(varMap):\n    return lambda: varMap.pop(b)\n" + NEW + "varMap[':x'] = a\n" + RUN, ["a"]),
    ("def g():\n    return [varMap for varMap in keys]\n" + NEW + "varMap[':x'] = a\n" + RUN, ["a"]),
    # read by a comprehension, which runs where it stands
    (NEW + "varMap[':x'] = a\nb = [varMap[k] for k in keys]\n" + RUN, ["a"]),
    (NEW + "varMap[':x'] = a\nb = [varMap for varMap in keys]\n" + RUN, ["a"]),
])  # fmt: skip
def test_every_expression_that_may_stand_under_the_bind(body: str, fills: list[str]) -> None:
    assert _ask(body) == (fills, (), False)


@pytest.mark.parametrize(("body", "why"), [
    (NEW + "if given:\n    varMap[':x'] = a\n" + RUN, (BF.HOLE,)), (NEW + RUN, (BF.NO_WRITE,)),
    (NEW + "varMap[held] = b\nif given:\n    varMap[':x'] = a\n" + RUN, (BF.HOLE,)),
    (NEW + "for k in keys:\n    varMap[k] = a\n" + RUN, (BF.NO_WRITE,)),
    (NEW + "varMap[':x'] = a\nvarMap[':x'] += b\n" + RUN, (BF.NO_EXPRESSION,)),
    (NEW + "varMap[':x'] = a\ndel varMap[':x']\n" + RUN, (BF.NO_EXPRESSION,)),
    # changed by a call, or handed to one that may keep it
    (NEW + "varMap[':x'] = a\nvarMap.pop(':x')\n" + RUN, (BF.CALL,)),
    (NEW + "varMap[':x'] = a\nself.fill(varMap)\n" + RUN, (BF.CALL, BF.HELD)),
    (NEW + "if given:\n    varMap[':x'] = a\nself.fill(varMap)\n" + RUN, (BF.HOLE, BF.CALL, BF.HELD)),
    (NEW + "self.keep(varMap)\nvarMap[':x'] = a\nself.go()\n" + RUN, (BF.HELD,)),
    # another name for the same dict (R1824)
    (NEW + "varMap[':x'] = a\nvm = varMap\nvm[':x'] = b\n" + RUN, (BF.HELD,)),
    (NEW + "vm = varMap\nvm[':x'] = b\n" + RUN, (BF.NO_WRITE, BF.HELD)),
    (NEW + "varMap[':x'] = a\nself.held = varMap\nself.go()\n" + RUN, (BF.HELD,)),
    (NEW + "varMap[':x'] = a\nfor vm in [varMap]:\n    vm[':x'] = b\n" + RUN, (BF.HELD,)),
    (NEW + "varMap[':x'] = a\nboth = {'d': varMap}\nboth['d'][':x'] = b\n" + RUN, (BF.HELD,)),
    (NEW + "varMap[':x'] = a\nvm = given or varMap\nvm[':x'] = b\n" + RUN, (BF.HELD,)),
    (NEW + "varMap[':x'] = a\nvm = varMap if given else {}\nvm[':x'] = b\n" + RUN, (BF.HELD,)),
    (NEW + "varMap[':x'] = a\nset_ = varMap.__setitem__\nset_(':x', b)\n" + RUN, (BF.HELD,)),
    (NEW + "varMap[':x'] = a\nb = held[varMap]\n" + RUN, (BF.HELD,)),
    # a def inside that has the name of the method, whatever is bound beside it
    (NEW + "varMap[':x'] = a\ndef g():\n    varMap[':x'] = b\ng()\n" + RUN, (BF.HELD,)),
    (NEW + "varMap[':x'] = a\ng = lambda: varMap.pop(b)\ng()\n" + RUN, (BF.HELD,)),
    (NEW + "varMap[':x'] = a\ndef g():\n    c = [varMap for varMap in keys]\n    varMap[':x'] = b\ng()\n" + RUN,
     (BF.HELD,)),
    (NEW + "varMap[':x'] = a\ndef g():\n    def h(varMap):\n        pass\n    varMap[':x'] = b\ng()\n" + RUN,
     (BF.HELD,)),
    (NEW + "varMap[':x'] = a\ndef g():\n    return [k for varMap in [varMap] for k in varMap]\ng()\n" + RUN,
     (BF.HELD,)),
    (NEW + "varMap[':x'] = a\nclass C:\n    varMap = b\n    def h(self):\n        varMap[':x'] = b\nC().h()\n" + RUN,
     (BF.HELD,)),
    (NEW + "varMap[':x'] = a\ndef g():\n    nonlocal varMap\n    varMap = b\ng()\n" + RUN, (BF.CALL, BF.HELD)),
    (NEW + "varMap[':x'] = a\nb = [held.append(varMap) for k in keys]\n" + RUN, (BF.HELD,)),
    (NEW + "varMap[':x'] = a\ndef g(d=varMap):\n    d[':x'] = b\ng()\n" + RUN, (BF.HELD,)),
    (NEW + "varMap[':x'] = a\ndef g(varMap=varMap):\n    varMap[':x'] = b\ng()\n" + RUN, (BF.HELD,)),
    ("varMap = given\nvarMap[':x'] = a\nheld[':x'] = b\n" + RUN, (BF.NOT_NEW,)),
    ("varMap = given.copy()\nvarMap[':x'] = a\n" + RUN, (BF.NOT_NEW,)),
    # two dicts under one name, one with no write of the key (R1854)
    (NEW + "varMap[':x'] = a\nif given:\n    varMap = {}\n" + RUN, (BF.HOLE,)),
    (NEW + "varMap[':x'] = a\nif given:\n    varMap = {}\n    varMap[':y'] = b\n" + RUN, (BF.HOLE,)),
    (NEW + "for k in keys:\n    " + RUN + "    varMap = {}\n    varMap[':x'] = a\n", (BF.HOLE,)),
    ("if given:\n    varMap = given\nelse:\n    varMap = {':x': a}\n" + RUN, (BF.HOLE, BF.NOT_NEW)),
    ("if given:\n    varMap = given\nelse:\n    varMap = {}\nvarMap[':x'] = a\n" + RUN, (BF.NOT_NEW,)),
    ("varMap = made()\nvarMap[':x'] = a\n" + RUN, (BF.NOT_NEW,)),
    ("dict = given\nvarMap = dict()\nvarMap[':x'] = a\n" + RUN, (BF.NOT_NEW,)),
    # a name the function does not bind: nothing says what the dict held before
    ("lone[':x'] = a\nself.cur.execute(S, lone)\n", (BF.NO_WRITE, BF.NOT_NEW)),
    # a dict not read
    ("self.cur.execute(S, given)\n", (BF.NO_WRITE, BF.NOT_NEW)), ("self.cur.execute(S, given.all())\n", (BF.NO_NAME,)),
    ("self.cur.execute(S)\n", (BF.NO_DICT,)), ("self.cur.execute(S, {**given})\n", (BF.NO_WRITE, BF.NO_EXPRESSION)),
    ("self.cur.execute(S, {':x': a, **given})\n", (BF.NO_EXPRESSION,)),
])  # fmt: skip
def test_what_leaves_the_list_open_is_named(body: str, why: tuple[str, ...]) -> None:
    assert _ask(body)[1] == why


MADE = "varMap = self.make(b)\nvarMap[':x'] = a\n" + RUN
#: JobSpec.valuesMap's form: a dict of the method's own, filled in a loop, handed back.
VALUES = """
def make(self, b):
    ret = {}
    for attr in self.names:
        if attr in b:
            continue
        ret[f":{attr}"] = getattr(self, attr)
    return ret
"""


@pytest.mark.parametrize("maker", [
    VALUES, "def make(self, b):\n    return {':x': b}\n", "def make(self, b):\n    return {k: b for k in self.names}\n",
    "def make(self, b):\n    if b:\n        return dict()\n    ret = {}\n    return ret\n",
    "def make(self, b):\n    ret = {}\n    print(ret)\n    b = ret.get(':x')\n    return ret\n",
])  # fmt: skip
def test_a_dict_a_call_surely_makes_is_this_name_s_alone(maker: str) -> None:
    """updateJob: ``varMap = job.valuesMap(..)`` and then ``varMap[":PandaID"] = job.PandaID``: the store after the
    making stands on every way to the run, whatever the making put under the key."""
    assert _ask(MADE, maker=maker) == (["a"], (), False)
    # what the making put there is not read
    assert _ask("varMap = self.make(b)\n" + RUN, maker=maker)[1] == (BF.NO_WRITE,)
    assert _ask("varMap = self.make(b)\nif given:\n    varMap[':x'] = a\n" + RUN, maker=maker)[1] == (BF.HOLE,)


@pytest.mark.parametrize("maker", [
    "def make(self, b):\n    ret = {}\n    self.held = ret\n    return ret\n",  # kept
    "def make(self, b):\n    ret = {}\n    self.keep(ret)\n    return ret\n",
    "def make(self, b):\n    ret = {}\n    def g():\n        ret[':x'] = b\n    self.run(g)\n    return ret\n",
    "def make(self, b):\n    return self.held\n", "def make(self, b):\n    return b\n",  # another's
    "def make(self, b):\n    ret = b\n    return ret\n",
    "def make(self, b):\n    ret = {}\n    if b:\n        ret = b\n    return ret\n",
    "def make(self, b):\n    if b:\n        return self.held\n    return {}\n",
    "def make(self, b):\n    return self.make(b)\n",
    "def make(self, b):\n    ret = {}\n    yield ret\n    return ret\n",
    "def make(self, b):\n    yield 1\n    return {}\n",  # what it gives is a generator, whatever it returns
    "async def make(self, b):\n    return {}\n",
    "@kept\ndef make(self, b):\n    return {}\n", "def make(self, b):\n    pass\n",
])  # fmt: skip
def test_a_dict_a_call_may_share_is_not(maker: str) -> None:
    assert _ask(MADE, maker=maker)[1] == (BF.NOT_NEW,)


def test_a_call_with_a_way_not_read_may_give_any_dict() -> None:
    target = Outcome(targets=(Target(DefKey(M, "P.make")),))
    for other in (Outcome(open="receiver-undeclared"), _OWN, Outcome(raised="PlacedNowhere")):  # the last goes nowhere
        assert _ask(MADE, maker=VALUES, ways=(target, other))[1] == (BF.NOT_NEW,)


_FAMILY = """
class Spec:
    def valuesMap(self):
        ret = {}
        for name in ("a", "x"):
            ret[f":{name}"] = getattr(self, name)
        return ret

    def one(self):
        return self.other()

    def other(self):
        return self.one()

    def twice(self):
        return self.valuesMap()


class Late(Spec):
    pass


%s
class Proxy:
    def run(self, spec: Spec, a):
        varMap = spec.%s()
        varMap[":x"] = a
        self.cur.execute("SELECT b FROM u WHERE x=:x", varMap)
"""
_KEEPS = """class Kept(Late):
    def valuesMap(self):
        self.held = {}
        return self.held


"""


@pytest.mark.parametrize(("more", "called", "why"), [
    ("", "valuesMap", ()), ("", "twice", ()),
    (_KEEPS, "valuesMap", (BF.NOT_NEW,)), (_KEEPS, "twice", (BF.NOT_NEW,)),  # the object may be a Kept
    (_KEEPS.replace("self.held", "ret").replace("ret = {}", "ret = {}", 1), "valuesMap", ()),  # it makes one of its own
    ("", "one", (BF.NOT_NEW,)), ("", "other", (BF.NOT_NEW,)),  # each gives what the other gives
])  # fmt: skip
def test_every_class_the_object_may_be_has_to_make_a_new_dict(more: str, called: str, why: tuple[str, ...],
                                                              tmp_path: Path) -> None:  # fmt: skip
    """The auditor's two conditions, through the resolver's own ways: an override that keeps its dict, below a class
    below; and two methods that call each other."""
    root = tmp_path / "pandaserver"
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(_FAMILY % (more, called))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pandaserver": root}), {}))
    sites = Sites(Builder(calls, calls.index).build(), calls.index, unheld={})
    (run,) = [one.site for one in sites.found if (one.callee or {}).get("attr") == "execute"]
    text = "SELECT b FROM u WHERE x=:x"
    statement = read_statement(K.StatementKey(run, K.digest(text)), text, (), lambda column: None)
    answers = BindFills(sites, {run: [statement]}, frozenset({run}))
    assert answers.of(statement, ":x").why == why


def test_an_earlier_run_of_the_same_dict_rests_on_what_a_runner_changes() -> None:
    body = NEW + "varMap[':x'] = a\nself.cur.execute(T, varMap)\n" + RUN
    assert _ask(body) == (["a"], (), True)
    into = "INSERT INTO u (b) VALUES (1) RETURNING b INTO :x"
    assert _ask(body, first=into) == (["a"], (BF.CALL,), True)
    other = "INSERT INTO u (b) VALUES (1) RETURNING b INTO :y"
    assert _ask(body, first=other) == (["a"], (), True)
    # a text of it not read may be one that writes into the dict
    assert _ask(body, complete=False) == (["a"], (BF.CALL, BF.HELD), False)


def test_a_name_in_a_fill_is_read_where_it_is_stored() -> None:
    """A name bound again between the store and the run is another value: the bindings are those at the store."""
    answers, asked, _lines = _build(NEW + "c = a\nvarMap[':x'] = c\nc = b\n" + RUN)
    (fill,) = answers.of(asked[-1], ":x").fills
    (binding,) = answers.flow.expr_of(fill.value).bindings  # type: ignore[union-attr]
    assert (binding.stmt.line, fill.at.line) == (4, 5)


def test_a_statement_put_aside_and_a_bind_that_is_none_of_its() -> None:
    answers, asked, _lines = _build(NEW + "varMap[':x'] = a\n" + RUN)
    aside = SimpleNamespace(key=asked[0].key, binds=asked[0].binds, sets=(), deferred="k", queued=None)
    assert answers.of(aside, ":x") == Fills((), (BF.PUT_ASIDE,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="no bind"):
        answers.of(asked[0], ":y")


def test_the_bind_of_a_set_in_a_repeated_part_is_one_of_the_statement_s() -> None:
    """A run's text may not hold it, so Statement.binds leaves it out; a Write names it, and a reader asks by it."""
    text = "UPDATE t SET \ue000a=:a,b=:b\ue001 WHERE x=:x"
    answers, asked, _lines = _build(NEW + "varMap[':a'] = a\n" + RUN, text=text)
    assert [one.name for one in asked[0].binds] == [":x"]
    assert len(answers.of(asked[0], ":a").fills) == 1 and not answers.of(asked[0], ":b").whole
