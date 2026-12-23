"""The value an attribute holds where a test above the read says it (the querier's 3.15.140 piece 4; design_v50 A).

``set_scout_job_data_to_tasks_jedi_db`` writes a task's status only where the object says one::

    if taskSpec.status == "exhausted":
        self.conn.begin()
        varMap = {":jediTaskID": taskSpec.jediTaskID, ":newStatus": taskSpec.status, ...}

The bind holds "exhausted" whatever the database held: :func:`known_by_test`.  It answers where all of these hold, else
None, which says nothing of the value:

- the read is one attribute of a name, and an ``if`` whose body holds it compares that attribute of that name with a
  string: ``==``, either side, or ``in`` a display of strings, alone or as a term of an ``and``;
- **the equality is str's own**: the attribute is declared ``str`` or ``Optional[str]`` in the body of the object's
  class or of a base, and no class of the corpus built on ``str`` has an ``__eq__`` of its own.  That what it holds is
  what it is declared is assumed, and each answer says so (:data:`ATTRIBUTE_ANNOTATION`);
- **the read gives the attribute as stored**: the object's class is known (:mod:`bamboo.codemap.core.classes`), and
  nothing of its line computes the attribute, but a None read as "NULL", which both the test and the read then are;
- **nothing between changes it**, from the comparison -- the later terms of its ``and`` too -- to the read, on any way
  that comes to no test again: no binding of the name, no store or deletion of an attribute of that name on any object,
  and no code that may do either below any site there, called or run with no call written (an operator, an attribute's
  read).  A site left open may do anything; one closed by a rule that is an assumption rests on it;
- **nobody else holds the object**: it is made in this run and kept nowhere but in locals (:mod:`bamboo.codemap.core.
  ownobject`), so neither another thread nor a call that was handed it earlier changes it between.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Optional, Union

from bamboo.codemap.core import calls as C
from bamboo.codemap.core import pathcond
from bamboo.codemap.core.callsites import CallSite
from bamboo.codemap.core.census import ASSUMED
from bamboo.codemap.core.classes import HOOK, NONE_AS_NULL, ClassAnswer, ClassIndex
from bamboo.codemap.core.closing import is_assumption, premise_key
from bamboo.codemap.core.corpus import base_name
from bamboo.codemap.core.expr import Name
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import DefKey, Span, StmtKey
from bamboo.codemap.core.ownobject import OwnObjects
from bamboo.codemap.core.reaching import reaching
from bamboo.codemap.core.view import Sites

_Function = Union[ast.FunctionDef, ast.AsyncFunctionDef]
#: The calls that store or delete an attribute by its name, and how far from the end of what they are handed it stands.
_STORES_BY_NAME = {"setattr": 2, "__setattr__": 2, "delattr": 1, "__delattr__": 1}

#: What every answer rests on beside its premises' keys, listed nowhere yet: the class's body annotates the attribute
#: ``str``, and what it holds is one.  Without it ``==`` might be another object's ``__eq__``, and fix no value.  It is
#: not ``annotation-holds``, which speaks of a parameter's and a return's annotation (core.classes).
ATTRIBUTE_ANNOTATION = "attribute-annotation-holds"


@dataclass(frozen=True)
class KnownByTest:
    """The strings the read may give, each named by the test, and nothing else: *values*, sorted; *test* the ``if``;
    *premises* as (key, verdict) pairs: the closing rules that are assumptions, by their keys -- one with none by its
    own name and None --, what the object's class rests on, and :data:`ATTRIBUTE_ANNOTATION`."""

    values: tuple[str, ...]
    test: StmtKey
    premises: tuple[tuple[str, Optional[str]], ...] = ()


class ValuesByTest:
    """The answers over one pin's views, what a definition may store read once."""

    def __init__(self, sites: Sites, flow: FlowView, classes: ClassIndex) -> None:
        assert sites.index is not None
        self.sites, self.flow, self.classes = sites, flow, classes
        self.own = OwnObjects(sites, flow, classes)
        self._stores: dict[DefKey, tuple[frozenset[str], bool]] = {}
        self._below: dict[DefKey, tuple[frozenset[DefKey], frozenset[str], bool]] = {}
        self._own_eq: Optional[bool] = None

    def known_by_test(self, value: Span) -> Optional[KnownByTest]:
        """What the expression at *value* holds by the nearest test above it (the module)."""
        read = self.flow._expr(value)
        if not (isinstance(read, ast.Attribute) and isinstance(read.value, ast.Name)):
            return None
        func = self.flow._enclosing_scope(read)
        at = self.flow._stmt(self.flow.statement_of(value))
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return None
        for test, term, given in self._tests(at, read):
            cls = self._class_of(read)
            if cls is None or not self._is_a_str(cls, read.attr) or not self.own.made_here(read.value, at):
                return None
            rests = self._unchanged(func, test, term, at, read)
            if rests is None:
                return None
            premises = {(premise_key(one) or one, ASSUMED if premise_key(one) else None) for one in rests}
            premises.add((ATTRIBUTE_ANNOTATION, None))
            return KnownByTest(tuple(sorted(given)), self.flow._span(test),
                               tuple(sorted(premises | set(cls.premises), key=lambda one: one[0])))  # fmt: skip
        return None

    # --- the test ---------------------------------------------------------------------------------------------------

    def _tests(self, at: ast.stmt, read: ast.Attribute) -> Iterator[tuple[ast.If, ast.expr, frozenset[str]]]:
        """Each ``if`` of the read's def whose body holds *at* and whose test says what *read* holds, the nearest first,
        with the term that says it and the strings."""
        below: ast.AST = at
        up = getattr(at, "parent", None)
        while up is not None and not isinstance(up, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            if isinstance(up, ast.If) and any(one is below for one in up.body):
                terms = up.test.values if isinstance(up.test, ast.BoolOp) and isinstance(up.test.op, ast.And) else [
                    up.test]  # fmt: skip
                for term in terms:
                    given = _strings(term, ast.unparse(read))
                    if given:
                        yield up, term, given
                        break
            below, up = up, getattr(up, "parent", None)

    # --- the object -------------------------------------------------------------------------------------------------

    def _class_of(self, read: ast.Attribute) -> Optional[ClassAnswer]:
        """The class of the object read, where a read of the attribute gives it as stored."""
        name = self.flow.expr_of(self.flow._span(read.value))
        answer = self.classes.of(name) if isinstance(name, Name) else None
        if not isinstance(answer, ClassAnswer):
            return None
        changes = self.classes.read_changes(answer, read.attr)
        return answer if all(one.kind == HOOK and one.form == NONE_AS_NULL for one in changes) else None

    def _is_a_str(self, cls: ClassAnswer, attribute: str) -> bool:
        """Whether every class of *cls* declares *attribute* a ``str`` or none, itself or by a base, and str's equality
        is its own."""
        if self._own_eq is None:
            built_on = [key for key, record in self.classes.index.records.items() if record.kind == "class"
                        and any(base_name(one) == "str" for one in getattr(self.flow.node_of(key), "bases", []))]
            family = {two for one in built_on for two in (one, *self.classes._subclasses(one))}
            self._own_eq = not any(isinstance(one, ast.FunctionDef) and one.name == "__eq__" for key in family
                                   for one in getattr(self.flow.node_of(key), "body", []))  # fmt: skip
        return self._own_eq and all(self._declared(one, attribute) == {"str"} for one in cls.classes)

    def _declared(self, cls: DefKey, attribute: str) -> set[str]:
        """The types the bodies of *cls* and its bases annotate *attribute* with, None apart."""
        found = set()
        for one in (cls, *self.classes._bases(cls)):
            for statement in getattr(self.flow.node_of(one), "body", []):
                if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name) and (
                        statement.target.id == attribute):  # fmt: skip
                    found.add(_but_none(statement.annotation))
        return found

    # --- between ----------------------------------------------------------------------------------------------------

    def _unchanged(self, func: _Function, test: ast.If, term: ast.expr, at: ast.stmt,
                   read: ast.Attribute) -> Optional[set[str]]:  # fmt: skip
        """The assumptions by which nothing between *term* of *test* and *read*, in *at*, changes the object's attribute
        or binds its name; None where something may."""
        assert isinstance(read.value, ast.Name)
        bound = pathcond.bindings(func, read.value.id)  # a def inside that rebinds it stops the flow at the read
        own = [one for one in C.own_nodes(func) if isinstance(one, ast.stmt)]
        inside = [one for one in own if one is not test and one is not at
                  and reaching(one, [test], taken=[(test, "body", 0)]) and reaching(at, [one], [test])]  # fmt: skip
        if any(one.site is two for one in bound for two in (*inside, at)):
            return None
        later = test.test.values if isinstance(test.test, ast.BoolOp) else []
        after = next((later[place + 1 :] for place, one in enumerate(later) if one is term), [])
        nodes = [two for one in inside for two in _of_itself(one)]
        nodes += [two for one in after for two in ast.walk(one)]
        around = {id(one) for one in _up_from(read)}
        nodes += [one for one in _of_itself(at) if id(one) not in around]
        if any(isinstance(one, ast.NamedExpr) and one.target.id == read.value.id for one in nodes):
            return None
        names, computed = _stored(nodes)
        if computed or read.attr in names:
            return None
        here = {self.flow._span(one) for one in nodes if hasattr(one, "lineno")}
        scope = self.flow.function_of(self.flow._span(at))
        rests: set[str] = set()
        for site in self.sites.calls_from(scope) if scope is not None else ():
            if site.site.span in here:
                below = self._stores_nothing([site], read.attr)
                if below is None:
                    return None
                rests |= below
        return rests

    def _stores_nothing(self, sites: Iterable[CallSite], attribute: str) -> Optional[set[str]]:
        """The assumptions by which nothing *sites* run stores an attribute of the name; None where something may."""
        rests: set[str] = set()
        for site in sites:
            if not site.outcomes:
                return None
            for outcome in site.outcomes:
                if outcome.open is not None or (outcome.closed is None and not outcome.targets):
                    return None
                if outcome.closed is not None and is_assumption(outcome.closed.name):
                    rests.add(outcome.closed.name)
                for target in outcome.targets:
                    defs, rules, opened = self._closure(target.def_)
                    if opened:
                        return None
                    for one in defs:
                        names, computed = self._stored_by(one)
                        if computed or attribute in names:
                            return None
                    rests |= rules
        return rests

    def _closure(self, start: DefKey) -> tuple[frozenset[DefKey], frozenset[str], bool]:
        """The definitions *start* comes to, itself among them, the assumptions that close a site of one, and whether
        one is left open."""
        if start not in self._below:
            met: set[DefKey] = set()
            rules: set[str] = set()
            opened = False
            todo = [start]
            while todo:
                here = todo.pop()
                if here in met:
                    continue
                met.add(here)
                for site in self.sites.calls_from(here):
                    opened |= not site.outcomes
                    for outcome in site.outcomes:
                        opened |= outcome.open is not None or (outcome.closed is None and not outcome.targets)
                        if outcome.closed is not None and is_assumption(outcome.closed.name):
                            rules.add(outcome.closed.name)
                        todo += [target.def_ for target in outcome.targets]
            self._below[start] = frozenset(met), frozenset(rules), opened
        return self._below[start]

    def _stored_by(self, def_: DefKey) -> tuple[frozenset[str], bool]:
        if def_ not in self._stores:
            self._stores[def_] = _stored(ast.walk(self.flow.node_of(def_)))
        return self._stores[def_]


def _strings(term: ast.expr, read: str) -> frozenset[str]:
    """The strings *term* says the expression spelled *read* is one of; none where it says no such thing."""
    if not (isinstance(term, ast.Compare) and len(term.ops) == 1):
        return frozenset()
    left, right, op = term.left, term.comparators[0], term.ops[0]
    if isinstance(op, ast.Eq):
        if ast.unparse(right) == read:
            left, right = right, left
        given = [right]
    elif isinstance(op, ast.In) and isinstance(right, (ast.List, ast.Tuple, ast.Set)):
        given = right.elts
    else:
        return frozenset()
    said = [one.value for one in given if isinstance(one, ast.Constant) and isinstance(one.value, str)]
    return frozenset(said) if ast.unparse(left) == read and len(said) == len(given) else frozenset()


def _but_none(annotation: ast.expr) -> str:
    """*annotation* spelled with no None: ``str`` for ``str | None`` and ``Optional[str]``, and for either as a text."""
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        said = annotation.value
        try:
            annotation = ast.parse(said, mode="eval").body
        except SyntaxError:
            return said
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        sides = [one for one in (annotation.left, annotation.right)
                 if not (isinstance(one, ast.Constant) and one.value is None)]  # fmt: skip
        return _but_none(sides[0]) if len(sides) == 1 else ast.unparse(annotation)
    if isinstance(annotation, ast.Subscript) and base_name(annotation.value) == "Optional":
        return _but_none(annotation.slice)
    return ast.unparse(annotation)


def _of_itself(statement: ast.stmt) -> Iterator[ast.AST]:
    """The nodes *statement* runs itself: a compound statement's header, not the statements it holds."""
    held: list[ast.AST] = []
    for name, value in ast.iter_fields(statement):
        if name in ("body", "orelse", "finalbody", "handlers", "cases"):
            continue
        held += [one for one in (value if isinstance(value, list) else [value]) if isinstance(one, ast.AST)]
    for one in held:
        yield from ast.walk(one)


def _up_from(node: ast.AST) -> Iterator[ast.AST]:
    """*node* and the expressions around it: they are made after it is read."""
    up: Optional[ast.AST] = node
    while up is not None and not isinstance(up, ast.stmt):
        yield up
        up = getattr(up, "parent", None)


def _stored(nodes: Iterable[ast.AST]) -> tuple[frozenset[str], bool]:
    """The names of the attributes *nodes* store or delete, on any object; and whether one stores by a name that is
    computed, or through an object's ``__dict__``."""
    names: set[str] = set()
    computed = False
    for one in nodes:
        if isinstance(one, ast.Attribute) and isinstance(one.ctx, (ast.Store, ast.Del)):
            names.add(one.attr)
        if isinstance(one, ast.Attribute) and one.attr == "__dict__":
            computed = True
        if isinstance(one, ast.Call) and base_name(one.func) in _STORES_BY_NAME:
            # ``setattr(o, name, v)``, ``object.__setattr__(o, name, v)``, ``super().__setattr__(name, v)``: the name
            # stands last but for what is stored
            place = len(one.args) - _STORES_BY_NAME[base_name(one.func)]
            name = one.args[place] if place >= 0 else None
            if isinstance(name, ast.Constant) and isinstance(name.value, str) and not any(
                    isinstance(two, ast.Starred) for two in one.args):  # fmt: skip
                names.add(name.value)
            else:
                computed = True
        if isinstance(one, ast.Call) and base_name(one.func) == "vars":
            computed = True
    return frozenset(names), computed
