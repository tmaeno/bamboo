"""A value put into an SQL text from outside the def that runs it, read as the comment it can only be
(panda.tagvalues; keys v0.45.57).

Every way of making a tracing comment is laid against every way of adding it to a statement, so a form that needs a
reading of its own shows; then the values that may be more than a comment, each of which must stay a hole."""

from __future__ import annotations

import ast
import re
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple, Optional

import pytest

from bamboo.codemap.core import calls as C
from bamboo.codemap.core import instancestores
from bamboo.codemap.core import texts as T
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.census import (
    CALLERS_SEEN,
    INSTANCE_STORES_SEEN,
    MODULE_STORES_SEEN,
)
from bamboo.codemap.core.declared import Declared
from bamboo.codemap.core.evaluator.renderings import _uncommented
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import Module, Span
from bamboo.codemap.core.rebound import module_stores
from bamboo.codemap.core.view import Sites
from bamboo.codemap.panda import bindprints, loggerbuild, tagvalues
from bamboo.codemap.panda.movers import FILLED_STAYS, text_rests
from bamboo.codemap.panda.renderedtexts import IN_QUOTES, TextsReader, _built_of
from bamboo.codemap.sql import statement as S
from tests.codemap_roots import FIXTURE, fixture_roots
from tests.test_sql_statement import _read

SET, WHERE = "UPDATE ATLAS_PANDA.JEDI_Tasks SET status=:s ", "WHERE id=:id "


class Found(NamedTuple):
    text: str
    whole: bool  # the statement's WHERE is read whole, and the texts are every one the call runs
    rests: tuple[str, ...]


def _reader(root: Path, sources: dict[str, str]) -> tuple[TextsReader, dict]:
    (root / "pkg").mkdir(parents=True)
    for name, source in {"__init__": "", "tags": 'TAG = " /* i */"\n', **sources}.items():
        (root / "pkg" / f"{name}.py").write_text(source)
    calls = C.Calls(C.Types(fixture_roots({"pkg": root / "pkg"}), {}))
    index = calls.index
    sites = Sites(Builder(calls, index).build(), index, unheld={})
    marked = instancestores.census(
        index.trees.items(), lambda node: held.key if (held := index.record_of(node)) is not None else None,
        [key for key, one in index.records.items() if one.kind == "class"], calls.typed.mro,
        instancestores.receivers_of(calls.typed), instancestores.constant_of(Declared(calls)),
    )  # fmt: skip
    flow = FlowView(index)
    stores = module_stores(index.trees.items(), [module.path for module in index.trees])
    origins = tagvalues.Origins(flow, sites, loggerbuild.related_of(calls.typed, index), stores=stores, instances=marked)
    return TextsReader(flow, sites, origins=origins), index.trees


def _runs(reader: TextsReader, module: Module, tree: ast.AST, handed_to_run: bool, cover: bool = False) -> list[Found]:
    """What the ``execute`` calls of *tree* run; a helper's own (``run``) only where the case hands it a text."""
    found: list[Found] = []
    for func in ast.walk(tree):
        if not isinstance(func, ast.FunctionDef) or func.name == "run" and not handed_to_run:
            continue
        for call in ast.walk(func):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "execute":
                built, whole, _why = (reader.cover_at if cover else reader.records_texts)(func, call, module)
                found += [Found(one.reading, bool(S.reads_whole(_read(one.reading))) and (whole or cover), one.rests)
                          for one in built] or [Found("", False, ())]  # fmt: skip
    return found


def _alone(tmp_path: Path, source: str, cover: bool = False, tags: Optional[str] = None) -> list[Found]:
    reader, trees = _reader(tmp_path, {"m": source, **({"tags": tags} if tags else {})})
    module = next(one for one in trees if one.path == "pkg/m.py")
    return _runs(reader, module, trees[module], "self.run(" in source, cover)


# --- every making by every adding ------------------------------------------------------------------------------------

#: How the tag is made: the module's text, the class body's, ``__init__``'s, the statement before it, its expression;
#: and what reading it rests on where it is made in the def itself.
MAKINGS: dict[str, tuple[str, str, str, str, str, set[str]]] = {
    "a text": ("", "", "", "", '" /* DBProxy.k */"', set()),
    "f-string, a hole": ("", "", "", "", 'f" /* DBProxy.{held} */"', {FILLED_STAYS}),
    "percent, a hole": ("", "", "", "", '" /* DBProxy.%s */" % held', {FILLED_STAYS}),
    "format, a hole": ("", "", "", "", '" /* DBProxy.{} */".format(held)', {FILLED_STAYS}),
    "a sum": ("", "", "", 'head = " /* DBProxy."', 'head + "k */"', set()),
    "one of two": ("", "", "", "", '" /* a */" if held else ""', set()),
    "made by a def": ('def make():\n    return " /* DBProxy.k */"\n', "", "", "", "make()", set()),
    "made by a def, a hole": ('def make(name):\n    return " /* DBProxy.%s */" % name\n', "", "", "", "make(held)",
                              {FILLED_STAYS}),
    "the module's constant": ('TAG = " /* DBProxy.m */"\n', "", "", "", "TAG", {MODULE_STORES_SEEN}),
    "the class's attribute": ("", '    tag = " /* c */"\n', "", "", "self.tag", {INSTANCE_STORES_SEEN}),
    "kept on self": ("", "", '        self.tag = " /* c */"\n', "", "self.tag", {INSTANCE_STORES_SEEN}),
    "imported": ("from pkg.tags import TAG\n", "", "", "", "TAG", {MODULE_STORES_SEEN}),
}  # fmt: skip

#: How it is added to the statement, by the lines of the def.
ADDINGS: dict[str, tuple[str, ...]] = {
    "sum in the call": ("self.cur.execute(sql + comment, held)",),
    "a name first": ("given = sql + comment", "self.cur.execute(given, held)"),
    "two names": ("given = sql + comment", "last = given", "self.cur.execute(last, held)"),
    "added to the name": ("sql += comment", "self.cur.execute(sql, held)"),
    "f-string in the call": ('self.cur.execute(f"{sql} {comment}", held)',),
    "f-string, a name first": ('given = f"{sql} {comment}"', "self.cur.execute(given, held)"),
    "f-string with the text": (f'self.cur.execute(f"{SET}{WHERE}{{comment}}", held)',),
    "percent": ('self.cur.execute("%s %s" % (sql, comment), held)',),
    "format": ('self.cur.execute("{} {}".format(sql, comment), held)',),
    "sum of three": ('self.cur.execute(sql + " " + comment, held)',),
    "one of two arms": ("if held:", "    given = sql + comment", "else:", "    given = sql", "self.cur.execute(given, held)"),
    "made by a def": ("self.cur.execute(tagged(sql, comment), held)",),
    "stripped": ("given = sql + comment.strip()", "self.cur.execute(given, held)"),
}  # fmt: skip

#: The ways that end the call's own argument in the tag: read, it is left out of the statement's text.
IN_THE_CALL = ("sum in the call", "f-string in the call", "sum of three")

#: The ways in which no statement is read at all, with a comment written out just as with one made elsewhere.
NO_STATEMENT: dict[str, tuple[str, ...]] = {
    "join": ('self.cur.execute(" ".join([sql, comment]), held)',),
    "run by a def": ("self.run(sql + comment, held)",),
    "keyword": ("self.cur.execute(sql=sql + comment, varDict=held)",),
}


def _source(adding: tuple[str, ...], handed: bool, making: tuple = MAKINGS["a text"], caller: str = "") -> str:
    """A class whose ``f`` runs one statement with the tag made by *making* and added by *adding*: made in ``f``, or
    *handed* to it by its two callers, the second in the words of *caller*."""
    module, body, init, before, expr, _rests = making
    made = [*([before] if before else []), f"comment = {expr}"]
    lines = [*([] if handed else made), f'sql = "{SET}"', f'sql += "{WHERE}"', *adding]

    def method(head: str, body_: list[str]) -> str:
        return f"    def {head}:\n" + "".join(f"        {one}\n" for one in body_) + "\n"

    source = f"{module}\n\ndef tagged(text, tag):\n    return text + tag\n\n\nclass P:\n{body}"
    source += f"    def __init__(self, cur):\n        self.cur = cur\n{init}\n"
    source += method("run(self, text, held)", ["self.cur.execute(text, held)"])
    source += method(f"f(self, held{', comment' if handed else ''})", lines)
    if handed:
        source += method("g(self, held)", [*made, "self.f(held, comment)"])
        source += method("h(self, held)", [caller or f"self.f(held, comment={expr})"] if caller or not before
                         else [before, f"self.f(held, comment={expr})"])  # fmt: skip
    return source


_ALL = [(making, adding, handed) for making in MAKINGS for adding in (*ADDINGS, *NO_STATEMENT) for handed in (False, True)]


@pytest.fixture(scope="module")
def every(tmp_path_factory) -> dict[tuple[str, str, bool], list[Found]]:
    """What each combination runs, all of them the modules of one corpus."""
    named = {f"m{i}": one for i, one in enumerate(_ALL)}
    reader, trees = _reader(tmp_path_factory.mktemp("every"), {
        name: _source({**ADDINGS, **NO_STATEMENT}[adding], handed, MAKINGS[making])
        for name, (making, adding, handed) in named.items()
    })  # fmt: skip
    held = {module.path.removeprefix("pkg/").removesuffix(".py"): module for module in trees}
    return {one: _runs(reader, held[name], trees[held[name]], one[1] == "run by a def") for name, one in named.items()}


@pytest.mark.parametrize("handed", (False, True), ids=("own", "handed"))
@pytest.mark.parametrize("adding", ADDINGS)
@pytest.mark.parametrize("making", MAKINGS)
def test_however_a_comment_is_made_and_added_the_where_is_read(every, making, adding, handed):
    found = every[(making, adding, handed)]
    assert found
    for one in found:
        assert one.whole and one.text.startswith((SET + WHERE).strip()) and "{}" not in one.text, one
        if "/*" in one.text or adding in IN_THE_CALL:  # left out as the call's last part, it is stood on all the same
            assert set(one.rests) == {*MAKINGS[making][5], *((CALLERS_SEEN,) if handed else ())}, one
        else:
            assert one.rests == (), one
    if adding not in IN_THE_CALL:
        assert any("/*" in one.text for one in found)


@pytest.mark.parametrize("adding", NO_STATEMENT)
def test_where_no_statement_is_read_a_comment_written_out_is_no_better(every, adding):
    """The limit is not the comment's: the text of the statement itself does not come out, and nothing is claimed."""
    for (making, how, _handed), found in every.items():
        if how == adding:
            assert not any(one.whole for one in found), (making, found)


# --- what may be more than a comment ---------------------------------------------------------------------------------

FIRST = ADDINGS["a name first"]
A = '    tag = " /* a */"\n'


def _handed(caller: str) -> str:
    return _source(FIRST, True, caller=caller)


def _adding(*lines: str) -> str:
    return _source((*lines, "self.cur.execute(given, held)"), True)


def _own(expr: str) -> str:
    return _source(FIRST, False, ("", "", "", "", expr, set()))


def _module(text: str, expr: str = "TAG") -> str:
    return _source(FIRST, False, (text + "\n", "", "", "", expr, set()))


def _attribute(body: str, init: str = "", after: str = "") -> str:
    return _source(FIRST, False, ("", body, init, "", "self.tag", set())) + after


_BASE = _handed("self.f(held, ' /* DBProxy.h */')")
_CALLED = "self.f(held, ' /* DBProxy.h */')"

OPEN: dict[str, str] = {
    "a caller hands SQL": _handed('self.f(held, " OR 1=1")'),
    "a caller hands a value": _handed('self.f(held, held["x"])'),
    "a caller hands a -- text": _handed('self.f(held, " -- x")'),
    "a caller hands a comment and SQL": _handed('self.f(held, "/* a */ OR 1=1 /* b */")'),
    "a caller hands an open comment": _handed('self.f(held, " /* a ")'),
    "a caller hands a comment, then a hole": _handed('self.f(held, f" /* a */ {held}")'),
    "a caller hands by a spread": _handed("self.f(*held)"),
    "nobody calls it": _BASE[: _BASE.index("    def g(")],
    "bound again to SQL": _adding("if held:", '    comment = "OR 1=1"', "given = sql + comment"),
    "a default of SQL left out": _handed("self.f(held)").replace("held, comment):", 'held, comment=" OR 1=1"):'),
    "handed to itself, grown by SQL": _source((*FIRST, 'self.f(held, " OR 1=1" + comment)'), True),
    "the module's constant is SQL": _module('TAG = " OR 1=1"'),
    "the module's constant set again": _module('TAG = " /* a */"\nif len(__name__):\n    TAG = " OR 1=1"'),
    "the module's constant set by a def": _module('TAG = " /* a */"\n\n\ndef put(x):\n    global TAG\n    TAG = x'),
    "the module's constant set by its name": _module('TAG = " /* a */"\n\n\ndef put(x):\n    globals()["TAG"] = x'),
    "the module's constant, then every name of another": _module('TAG = " /* a */"\nfrom pkg.tags import *'),
    "the module's constant by a tuple": _module('TAG = " /* a */"\nTAG, Z = " OR 1=1", 1'),
    "the module's constant added to": _module('TAG = " /* a */"\nTAG += " OR 1=1"'),
    "the module's constant by a for": _module('TAG = " /* a */"\nfor TAG in (" OR 1=1",):\n    pass'),
    "imported, set again by this module": _module(
        "import pkg.tags\nfrom pkg.tags import TAG\n\n\ndef put(x):\n    pkg.tags.TAG = x"),
    "imported, then added to": _module('from pkg.tags import TAG\nTAG += " OR 1=1"'),
    "imported, a name not there": _module("from pkg.tags import OTHER", "OTHER"),
    "imported from outside the corpus": _module("from string import digits", "digits"),
    "a class's attribute is SQL": _attribute('    tag = " OR 1=1"\n'),
    "a class's attribute, its object sets a value": _attribute(A, "        self.tag = cur.x\n"),
    "a class's attribute, set by a computed name": _attribute(
        A, after="    def put(self, name, x):\n        setattr(self, name, x)\n"),
    "a class's attribute, set on another object": _attribute(A, after="\ndef put(p: P, x):\n    p.tag = x\n"),
    "a class's attribute, set on the class": _attribute(A, after="\ndef put(x):\n    P.tag = x\n"),
    "a class's attribute, set on its type": _attribute(A, after="    def put(self, x):\n        type(self).tag = x\n"),
    "a class's attribute, its dict changed": _attribute(
        A, after="    def put(self, x):\n        self.__dict__.update(x)\n"),
    "a class's attribute, reads run code": _attribute(
        A, after="    def __getattribute__(self, n):\n        return ' OR 1=1'\n"),
    "a class's attribute, self is another object": _source(
        ("self = held", *FIRST), False, ("", A, "", "self = held", "self.tag", set())),
    "kept on self from a value": _attribute("", "        self.tag = cur.x\n"),
    "a subclass's is SQL": _attribute(A, after='\nclass Q(P):\n    tag = " OR 1=1"\n'),
    "a subclass's, annotated": _attribute(A, after='\nclass Q(P):\n    tag: str = " OR 1=1"\n'),
    "a subclass's, by a tuple": _attribute(A, after='\nclass Q(P):\n    other, tag = 1, " OR 1=1"\n'),
    "a subclass's, a property": _attribute(
        A, after='\nclass Q(P):\n    @property\n    def tag(self):\n        return " OR 1=1"\n'),
    "a base's comes first": _attribute(A, after="").replace("class P:", 'class B:\n    tag = " OR 1=1"\n\n\nclass P(B):'),
    "a class beside it is SQL": _attribute(A, after='\nclass M:\n    tag = " OR 1=1"\n\n\nclass Q(M, P):\n    pass\n'),
    "the body binds it again, annotated": _attribute(A + '    tag: str = " OR 1=1"\n'),
    "the body binds it in an if": _attribute(A + '    if len(__name__):\n        tag = " OR 1=1"\n'),
    "the body adds to it": _attribute(A + '    tag += " OR 1=1"\n'),
    "the body binds it by a tuple": _attribute(A + '    tag, other = " OR 1=1", 1\n'),
    "the body binds it by a for": _attribute(A + '    for tag in (" OR 1=1",):\n        pass\n'),
    "the body binds it by a with": _attribute(A + '    with open("x") as tag:\n        pass\n'),
    "the body binds it inside an expression": _attribute(A + '    y = (tag := " OR 1=1")\n'),
    "the body imports it": _attribute(A + "    from string import digits as tag\n"),
    "the body deletes it": _attribute(A + "    del tag\n"),
    "the body's name hides the module's": _attribute('    TAG = " OR 1=1"\n    tag = TAG\n').replace(
        "\n\ndef tagged", 'TAG = " /* a */"\n\n\ndef tagged', 1),
    "a comment in the text a format fills": _handed('self.f(held, " /* {} */")').replace(
        "given = sql + comment", 'given = (comment + "UPDATE t SET a=1 WHERE {}").format("id=:id", "id=:id OR 1=1")'),
    "in quotes, format": _adding(f'given = "{SET[:-3]}\'x{{}}\' {WHERE}".format(comment)'),
    "in quotes, f-string": _adding(f'given = f"{SET[:-3]}\'{{comment}}\' {WHERE}"'),
    "in quotes, in the WHERE": _adding(f'given = f"{SET}WHERE id=\'{{comment}}\'"'),
    "after a --": _adding(f'given = "{SET}{WHERE}-- " + comment'),
    "inside another comment": _adding(f'given = f"{SET}WHERE /* {{comment}} */ id=:id"'),
    "a comment inside the tag": _source(FIRST, True, ("", "", "", "", 'f" /* {self.tag} */"', set())).replace(
        "        self.cur = cur\n", '        self.cur = cur\n        self.tag = " /* a */"\n'),
    "a hole beside a comment": _own('f" /* a */ {held}"'),
    "a hole in a comment left open": _own('f" /* a {held}"'),
    "a hole between two comments": _own('f" /* {held} */ {held} /* */"'),
    "two texts that close and open": _own('" /* a " + " */ OR 1=1 /* " + " */"'),
    "a list of comments added in a loop": _adding("given = sql", "for one in held:", "    given += comment + one"),
    "the comment's end cut off": _adding("given = (sql + comment)[:-3]"),
    "the ends of comments added in a loop cut off": _adding(
        "given = sql", "for one in held:", "    given += comment", "given = given[:-3]"),
    "the comment's end taken out": _adding('given = (sql + comment).replace("*/", "")'),
    "the comment's stars taken out": _adding('given = (sql + comment).replace("*", "")'),
    "the comment's bars taken out": _adding('given = (sql + comment).replace("/", "")'),
    "the comment's end stripped": _adding('given = (sql + comment).strip("*/ ")'),
    "the comment's end removed": _adding('given = (sql + comment).removesuffix("*/")'),
    "the comment changed by a pattern": _adding("import re", 'given = re.sub("[*]/", "", sql + comment)'),
    "looked for in the text": _adding('given = (sql + "OR 1=1").replace(comment, "") + held'),
    "looked for in the text, it may be empty": _adding('given = sql.replace(comment, " OR c=:c ")'),
    "another parameter's attribute": _source(FIRST, False, ("", A, "", "", "held.tag", set())),
    "a class's attribute, set on an object not known": _attribute(A, after="\ndef put(o, x):\n    o.tag = x\n"),
    "a class's attribute, any name set on an object not known": _attribute(
        A, after="\ndef put(o, name, x):\n    setattr(o, name, x)\n"),
    "a caller hands more texts than are read": _handed("tag = ''\n" + "".join(
        f"        if held == {i}:\n            tag += ' /* {i} */'\n" for i in range(14)) + "        self.f(held, tag)"),
    # read by no part here, and not read wrongly: the walk's limits
    "limit: the module's attribute": _module("import pkg.tags", "pkg.tags.TAG"),
    "limit: a property": _attribute('    @property\n    def tag(self):\n        return " /* P */"\n\n'),
    "limit: the class's own attribute": _attribute(A).replace("= self.tag", "= P.tag"),
    "limit: annotated in the body": _attribute('    tag: str = " /* a */"\n'),
    "limit: a dict of tags": _module('TAGS = {"f": " /* a */"}', 'TAGS["f"]'),
    "limit: or an empty text": _adding('given = sql + (comment or "")'),
    "limit: None by default": _source(
        ("if comment is None:", '    comment = " /* d */"', *FIRST), True, caller="self.f(held)"
        ).replace("held, comment):", "held, comment=None):"),
}  # fmt: skip


@pytest.mark.parametrize("name", OPEN)
def test_what_may_be_more_than_a_comment_is_not_read_as_one(tmp_path, name):
    """Some text stays open or shows its SQL: never do all of them say a whole WHERE with the tag gone."""
    found = _alone(tmp_path, OPEN[name])
    assert any(not one.whole or "{}" in one.text or "OR 1=1" in one.text or T.REPEAT_OPEN in one.text for one in found), found
    assert not any(T.COMMENT in one.text for one in found)


@pytest.mark.parametrize("tags", [
    'TAG = " /* a */"\n\n\ndef put(x):\n    global TAG\n    TAG = x\n',
    'TAG = " /* a */"\nfrom string import *\n',
    'from pkg.m import TAG\n',
], ids=("set by a def there", "every name of another there", "in a circle"))  # fmt: skip
def test_an_imported_tag_is_asked_where_it_is_bound(tmp_path, tags):
    found = _alone(tmp_path, _module("from pkg.tags import TAG"), tags=tags)
    assert found and all("{}" in one.text or not one.whole for one in found), found


@pytest.mark.parametrize("change", ("nothing", "a class of no order", "a file the corpus walks past"))
def test_what_the_walk_does_not_know_stops_it(tmp_path, change):
    reader, trees = _reader(tmp_path, {"m": _attribute(A) if "class" in change else _module('TAG = " /* a */"')})
    origins = reader._tags.origins
    if change == "a class of no order":
        origins.instances = replace(origins.instances, unordered=frozenset(origins.flow.index.records))
    elif change == "a file the corpus walks past":
        origins.walked_past = lambda module: True
    module = next(one for one in trees if one.path == "pkg/m.py")
    (found,) = _runs(reader, module, trees[module], False)
    assert ("{}" not in found.text) is (change == "nothing"), found


@pytest.mark.parametrize("text, only", [
    ("", True), (" \n", True), (" /* a */ /**/", True), ("/* a", False), ("/* a */ b", False), ("-- a", False),
    ("/* a /* b */", False),  # one comment to the database: more than is needed is not claimed
])  # fmt: skip
def test_what_is_only_a_comment(text, only):
    assert (tagvalues.only_comment(T.SqlTemplate((_lit(text),))) is not None) is only


READ: dict[str, str] = {
    "by *args": _source(FIRST, True, caller='args = (held, " /* a */"); self.f(*args)'),
    "an empty default": _handed("self.f(held)").replace("held, comment):", 'held, comment=""):'),
    "handed on by a def, the tag only": _handed('self.i(held, "/* a */")')
    + "    def i(self, held, comment):\n        self.f(held, comment)\n",
    "a method bound to a name": _handed('run = self.f; run(held, " /* a */")'),
    "glued between": _adding(f'given = "{SET}" + comment + "{WHERE}"'),
    "handed to itself": _source((*FIRST, "self.f(held, comment)"), True),
    "a class's attribute, its object sets a comment too": _attribute(A, '        self.tag = " /* b */"\n'),
    "a method of self": _attribute('    def mark(self, n):\n        return " /* P.%s */" % n\n\n').replace(
        "self.tag", 'self.mark("f")'),
    "a staticmethod": _attribute('    @staticmethod\n    def mark(n):\n        return " /* P.%s */" % n\n\n').replace(
        "self.tag", 'P.mark("f")'),
    "annotated in the module": _module('TAG: str = " /* a */"'),
    "the frame's name": _module("import sys", 'f" /* DBProxy.{sys._getframe().f_code.co_name} */"'),
    "before the text": _adding("given = comment + sql"),
    "in the middle": _adding(f'given = "UPDATE ATLAS_PANDA.JEDI_Tasks " + comment + " SET status=:s {WHERE}"'),
    "put where a word stands": _adding('given = (sql + "TAG").replace("TAG", comment)'),
    "another word of the text changed": _adding('given = (sql + comment).replace("ATLAS_PANDA", "ATLAS_PANDA")'),
    "in small letters": _adding("given = (sql + comment).lower()"),
}  # fmt: skip


@pytest.mark.parametrize("name", READ)
def test_other_ways_to_hand_a_comment_are_read(tmp_path, name):
    found = _alone(tmp_path, READ[name])
    assert found and all(one.whole and "{}" not in one.text and "/*" in one.text for one in found), found


def test_the_covering_texts_of_a_call_are_written_the_same(tmp_path):
    """Past the bound of texts (cover_at): 2 x 6 x 6 x 6 of them, each with the comment handed in."""
    parts = [line for i in range(4) for j in range(6)
             for line in ((f"p{i} = ''" if not j else f"if held == {i * 10 + j}:"),
                          *(() if not j else (f"    p{i} = ' AND c{i}{j}=:c{i}{j}'",)))]  # fmt: skip
    source = _source((*parts, "given = sql + p0 + p1 + p2 + p3 + comment", "self.cur.execute(given, held)"), True)
    reader, trees = _reader(tmp_path, {"m": source})
    module = next(one for one in trees if one.path == "pkg/m.py")
    func = next(one for one in ast.walk(trees[module]) if isinstance(one, ast.FunctionDef) and one.name == "f")
    call = next(one for one in ast.walk(func) if isinstance(one, ast.Call) and "execute" in ast.unparse(one.func))
    built, whole, how = reader.records_texts(func, call, module)
    assert (whole, how) == (False, "rendered covering") and len(built) > 1
    for one in built:
        assert "/*...*/" in one.reading and "{}" not in one.reading and one.rests == (CALLERS_SEEN,)
        assert S.reads_whole(_read(one.reading))


# --- how a text is written ---------------------------------------------------------------------------------------------

_AT = Span(Module(FIXTURE, "pkg/m.py"), 1, 0, 1, 1)


def _lit(text: str) -> T.Literal:
    return T.Literal(text, _AT)


_TAG = T.Literal(T.COMMENT, _AT, comment=(CALLERS_SEEN,))
_HOLE = T.Hole(None, "why")


@pytest.mark.parametrize("parts, text, holes, rests", [
    ((_lit("A "), _TAG, _lit(" B "), _HOLE), "A /*...*/ B {}", ("why",), (CALLERS_SEEN,)),
    ((_lit("A /* "), _HOLE, _lit(" */ "), _HOLE), "A /* ... */ {}", ("why",), (FILLED_STAYS,)),
    ((_lit("A /* "), _HOLE), "A /* {}", ("why",), ()),
    ((_lit("A '/* "), _HOLE, _lit(" */'")), "A '/* {} */'", ("why",), ()),
    ((_lit("A 'it''s "), _TAG, _lit("' "), _TAG), "A 'it''s {}' /*...*/", None, (CALLERS_SEEN,)),
    ((_lit("A '"), _TAG), "A '{}", None, ()),
    ((_lit("A -- /* "), _HOLE, _lit(" */ "), _TAG, _lit("\n"), _TAG), "A -- /* {} */ {}\n/*...*/", None, (CALLERS_SEEN,)),
    ((_lit("A /* "), _HOLE, _TAG, _lit(" */")), "A /* {}{} */", None, ()),
    ((_lit('A "'), _TAG, _lit('" '), _TAG), 'A "{}" /*...*/', None, (CALLERS_SEEN,)),
    ((_lit("A '"), _TAG, _lit("' "), _HOLE), "A '{}' {}", (IN_QUOTES, "why"), ()),
])  # fmt: skip
def test_a_text_s_stretches_move_with_what_is_written(parts, text, holes, rests):
    built = _built_of(T.SqlTemplate(parts))
    assert (built.reading, built.rests) == (text, rests)
    assert "".join(built.reading[start:end] for start, end, _kind, _span in built.pieces) == built.reading
    # each hole of the text is a stretch of its own, told apart from text the code wrote
    assert [built.reading[s:e] for s, e, kind, _span in built.pieces if kind == "hole"] == re.findall(r"\{\}", text)
    assert {kind for _s, _e, kind, _span in built.pieces} <= {"literal", "hole"}
    if holes is not None:
        assert built.holes == holes


@pytest.mark.parametrize("loop", [T.Repeat(((_TAG,),)), T.Repeat(((_lit(" x"),),), first=((_TAG,),))], ids=("later", "first"))
def test_a_comment_a_loop_adds_rests_on_the_same(loop):
    built = _built_of(T.SqlTemplate((_lit("A"), loop, _lit(" B"))))
    assert "/*...*/" in built.reading and built.rests == (CALLERS_SEEN,)


def test_what_cuts_a_text_sees_no_comment_in_it():
    """Every part is opened, a loop's passes and its first one too."""
    loop = T.Repeat(((_lit(" x"), _TAG),), first=((_TAG,),))
    (opened,) = _uncommented(T.SqlTemplate((loop,))).parts
    assert isinstance(opened, T.Repeat)
    assert [[type(one) for one in some] for some in (*opened.alternatives, *opened.first)] == [[T.Literal, T.Hole], [T.Hole]]


def test_what_a_statement_s_reading_rests_on_is_written_only_where_there_is_any():
    plain = _read("UPDATE t SET a=:a WHERE id=:id")
    assert "rests" not in S.statement_json(plain) and text_rests(plain) == []
    tagged = S.statement_from_json({**S.statement_json(plain), "rests": [CALLERS_SEEN, FILLED_STAYS]})
    assert tagged.rests == (CALLERS_SEEN, FILLED_STAYS)
    assert S.statement_from_json(S.statement_json(tagged)) == tagged
    assert text_rests(tagged) == [(CALLERS_SEEN, None), (FILLED_STAYS, "assumed")]
    assert text_rests(S.statement_from_json({**S.statement_json(_read("UPDATE {}.t SET a=:a WHERE id=:id")),
                                             "rests": [CALLERS_SEEN]})) == [(FILLED_STAYS, "assumed"), (CALLERS_SEEN, None)]  # fmt: skip


# --- a printed statement laid against the text --------------------------------------------------------------------------

_TEXT = "UPDATE {}.JEDI_Tasks %sSET status=:s WHERE jediTaskID=:j%s"
_PRINTED = "UPDATE ATLAS_PANDA.JEDI_Tasks %sSET status=:s WHERE jediTaskID=:j%s"


@pytest.mark.parametrize("tag", ("/*...*/", "/* DBProxy.... */"))
@pytest.mark.parametrize("place", ("end", "middle", "front"))
def test_a_printed_statement_is_still_the_text_s_own(tag, place):
    def laid(text: str, one: str) -> str:
        return one + " " + text % ("", "") if place == "front" else text % ((one + " ", "") if place == "middle" else ("", " " + one))

    def may_be(text: str, printed: str) -> bool:
        cut = [bindprints.normalized(bindprints._COMMENT.sub("", one)) for one in (text, printed)]
        return bool(bindprints._may_be(*cut))

    assert may_be(laid(_TEXT, tag), laid(_PRINTED, "/* DBProxy.f */"))
    assert not may_be(laid(_TEXT, tag), laid(_PRINTED.replace("status", "other"), "/* DBProxy.f */"))


def test_two_ways_to_one_text_rest_on_what_either_stands_on(tmp_path):
    """statement_records: the statement of one text holds the premises of each build of it, in the keys' order."""
    from bamboo.codemap.panda.sqlruns import statement_records

    reader, trees = _reader(tmp_path, {"m": _source(FIRST, True)})
    module = next(one for one in trees if one.path == "pkg/m.py")
    func = next(one for one in ast.walk(trees[module]) if isinstance(one, ast.FunctionDef) and one.name == "f")
    call = next(one for one in ast.walk(func) if isinstance(one, ast.Call) and "execute" in ast.unparse(one.func))
    ((built,), whole, how) = reader.records_texts(func, call, module)
    assert built.rests == (CALLERS_SEEN,)
    for ways in ([built, built._replace(rests=(MODULE_STORES_SEEN, CALLERS_SEEN))],
                 [built._replace(rests=(MODULE_STORES_SEEN,)), built]):  # fmt: skip
        (made,), _runs_of, _counts = statement_records(reader.view, [(func, call, module)],
                                                       lambda *_call, drawn=ways: (drawn, whole, how),
                                                       lambda column: None, lambda column: None)  # fmt: skip
        assert made.rests == (CALLERS_SEEN, MODULE_STORES_SEEN)
        assert made.key.text == S.sql_keys.digest(made.text) and made.text.endswith("/*...*/")


def test_a_where_decided_by_its_terms_rests_on_what_the_text_s_comments_do():
    from bamboo.codemap.panda.movers import chain_truth, columns_of
    from bamboo.codemap.sql.keys import ColumnKey, TableKey

    column = ColumnKey(TableKey("jedi_tasks"), "status")
    text = "UPDATE ATLAS_PANDA.JEDI_Tasks SET a=:a WHERE status='done' /*...*/"
    read = S.statement_from_json({**S.statement_json(_read(text)), "rests": [CALLERS_SEEN]})
    assert columns_of(read, column, {"jedi_tasks"}) is not None
    for value in ("done", "failed"):
        told = chain_truth(read, {column: value})
        assert told.value is (value == "done") and (CALLERS_SEEN, None) in told.premises
