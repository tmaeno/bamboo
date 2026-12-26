"""A test on a statement's way that asks the very value the statement writes (design 3.15.150, way C).

    if taskSpec.status == "exhausted":
        varMap = {":newStatus": taskSpec.status, ...}
        self.cur.execute("UPDATE .. SET status=:newStatus ..", varMap)

What the statement may write is not known from ``taskSpec.status`` alone.  But put a value V in its place, and the test
says that a run which held V did not come here.  So the statement wrote no V, whatever the row held and whenever it ran.

Two places are compared: the test, and the store that fills the bind (*fill*).

- **The test guards the fill**: what was stored had passed it.
- **The test guards the statement, and every way from the fill to the statement passes it**: what was stored passed it
  later.

In both, the value must be the same at the two.  It is a local name, or a field of one, spelled the same in both, and
between them (PATH.between) no statement binds the name, and for a field:

- none stores a field so named on any object, and no call there reaches a def that does, whatever it was handed, since
  the object may be known elsewhere by another name.  A store whose name is not read (``setattr(x, name, v)``, an
  object's ``__dict__``) may be one, and so may a call whose target is not known.  To delete the field is a store too:
  the next read gives the class's;
- no call there, or in a def that one reaches, goes outside the corpus by an assumption: what runs there may have the
  object, by any name or in a list, and store what it likes on it.  Two kinds are let through: a call on the database's
  driver, and ``object.__getattribute__``, which reads;
- no class makes the field a property.  A class may read every attribute by code of its own (``__getattribute__``): where
  that gives what is stored, or a fixed word for it (JobSpec's "NULL" for None), two reads give the same, and where it
  does otherwise, no field that such a class names is read here.

Which texts and fills: every text of the statement sets the column by a bind, bare and surely, and every expression that
may stand under the bind is shut out.  A bind of the WHERE says what the row held and is not read here.

Which values: a text of letters and ``_`` alone.  A driver writes a number or a date into a text column as a text, so a
value of digits may have come from one that the test took otherwise.  "NULL" is out, as a spec class writes it for None.

Not read: a second thread that holds the same object; code that runs with no call written (a dunder, another field's
property), as in PATH.alone; and an object of a class whose ``__getattribute__`` hands the read
on to another object (the wrappers of a database connection), of which no list of fields is known."""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import fields, replace
from functools import cached_property
from typing import Any, Optional

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.evaluator import Env, truth
from bamboo.codemap.core.keys import DefKey, StmtKey
from bamboo.codemap.core.view import CENSUS_ASSUMED
from bamboo.codemap.panda import view as PV
from bamboo.codemap.sql.keys import ColumnKey
from bamboo.querier.path import premises_of
from bamboo.querier.place import PremisePair

#: how a spec class writes None
_NULL = "NULL"
#: a store whose field's name is not read
_ANY = "*"
_PREMISE = "premise"

#: a local name, or a field of one, as the source spells it: the name, and the field or None
_Spelled = tuple[str, Optional[str]]


class OwnValues:
    """See the module docstring; one per attribute and pin, *columns* the attribute's."""

    def __init__(self, pin: Any, columns: Collection[ColumnKey]) -> None:
        self.pin = pin
        self.columns = columns
        self._kept: dict[tuple[StmtKey, StmtKey, _Spelled], Optional[tuple[PremisePair, ...]]] = {}

    def cannot(self, texts: Sequence[Any], value: Any) -> Optional[list[PremisePair]]:
        """What it rests on that no run of a statement writes *value*, by a test on its way; None where that is not shown.
        *texts*: every text that it may run."""
        if not isinstance(value, str) or not value.replace("_", "").isalpha() or value == _NULL or not texts:
            return None
        rests: list[PremisePair] = []
        for text in texts:
            sets = [one for one in text.sets if one.column in self.columns]
            if text.op != "update" or not sets or any(one.kind != "bind" or one.may or one.value is None for one in sets):
                return None
            if PV.filled_at_all(text):
                rests.append((PV.FILLED_STAYS, CENSUS_ASSUMED))
            at = self.pin.flow.statement_of(text.key.site.span)
            for one in sets:
                fills = self.pin.fills_of(text, text.text[one.value.start : one.value.end])
                if not fills.whole or not fills.fills:
                    return None
                rests += fills.premises
                for fill in fills.fills:
                    shut = self.shut_out(at, fill, value)
                    if shut is None:
                        return None
                    rests += shut
        return list(dict.fromkeys(rests))

    def shut_out(self, at: StmtKey, fill: Any, value: str) -> Optional[tuple[PremisePair, ...]]:
        """What it rests on that the statement at *at* runs with no *value* that *fill* stored; None where not shown."""
        flow = self.pin.flow
        spelled = _spelled(flow.expr_of(fill.value))
        if spelled is None:
            return None
        guards = [(one, one.at, fill.at) for one in flow.guards_of(fill.at)]
        guards += [(one, fill.at, one.at) for one in flow.guards_of(at) if one.at != fill.at
                   and flow.must_pass([one.at], at, start=fill.at)]  # fmt: skip
        for guard, first, then in guards:
            test = flow.expr_of(guard.test)
            if truth(_with(test, spelled, value), None, Env()).value is not (not guard.runs_on):
                continue
            if (first, then, spelled) not in self._kept:
                self._kept[first, then, spelled] = self._keeps(first, then, spelled)
            rests = self._kept[first, then, spelled]
            if rests is not None:
                return rests
        return None

    # --- whether the value is the same at two statements ---

    def _keeps(self, first: StmtKey, then: StmtKey, spelled: _Spelled) -> Optional[tuple[PremisePair, ...]]:
        """What it rests on that *spelled* says the same at *then* as it last did at *first*; None where it may not."""
        name, field = spelled
        flow, def_ = self.pin.flow, self.pin.flow.function_of(first)
        if def_ is None or flow.function_of(then) != def_ or flow.rebinds_nonlocal(def_, name):
            return None
        between = self.pin.path.between(first, then)
        statements = {one.key for one in flow.stmts_of(def_)}
        bound = [one.binding.stmt for one in flow.bindings_of(def_) if one.binding.name == name]
        whole = flow._span(flow.node_of(def_))  # a parameter's
        # none: a name of another scope.  One bound by no statement of the def is an ``except``'s or a ``:=``'s, whose
        # place is not read
        if not bound or any(one in between or one not in statements and one != whole for one in bound):
            return None
        if field is None:
            return ()
        by_statement, by_def = self._stores
        if field in self._made_by_code or any(
                by_statement.get(one, frozenset()) & {field, _ANY} for one in between):  # fmt: skip
            return None
        defs, calls = self.pin.path.reached_from(between)
        if not defs.isdisjoint({*by_def.get(field, ()), *by_def.get(_ANY, ())}):
            return None
        closed: set[str] = set()
        for call in calls:
            for one in call.outcomes:
                if one.open is not None or one.closed is not None and one.closed.by != _PREMISE and not (
                        one.closed.name == PV.closing.DRIVER_TALKS_ONLY_TO_DB or self._only_reads(call)):  # fmt: skip
                    return None
                closed |= {one.closed.name} if one.closed is not None and one.closed.by != _PREMISE else set()
        return premises_of(closed)

    def _only_reads(self, call: Any) -> bool:
        """Whether *call* is ``object.__getattribute__(..)``, Python's own, which stores nothing."""
        func = getattr(self.pin.flow.expr_of(call.site.span), "func", None)
        return isinstance(func, E.Attribute) and func.attr == "__getattribute__" and isinstance(func.value, E.Name) \
            and func.value.id == "object" and self.pin.flow.is_python_s(func.value)  # fmt: skip

    @cached_property
    def _stores(self) -> tuple[dict[StmtKey, set[str]], dict[str, set[DefKey]]]:
        """The fields that each statement of the corpus stores or deletes, and the defs that do so to each, :data:`_ANY` for
        one whose name is not read."""
        flow = self.pin.flow
        by_statement: dict[StmtKey, set[str]] = defaultdict(set)
        by_def: dict[str, set[DefKey]] = defaultdict(set)
        for tree in flow.index.trees.values():
            stored = [(one.node.target if isinstance(one.node, ast.comprehension) else one.node, one.name or _ANY)
                      for one in (*PV.store_sites(tree), *PV.unread_sites(tree))]  # fmt: skip
            for node, name in (*stored, *_deleted(tree)):
                at = flow.statement_of(flow._span(node))
                def_ = flow.function_of(at)
                by_statement[at].add(name)
                if def_ is not None:
                    by_def[name].add(def_)
        return dict(by_statement), dict(by_def)

    @cached_property
    def _made_by_code(self) -> frozenset[str]:
        """The names that a class of the corpus binds to a def, or to what a call or another expression gives, which may be a
        property, and those named by a class that reads its attributes otherwise than as they are stored."""
        found: set[str] = set()
        for tree in self.pin.flow.index.trees.values():
            for held in ast.walk(tree):
                if not isinstance(held, ast.ClassDef):
                    continue
                if any(isinstance(one, ast.FunctionDef) and one.name == "__getattribute__" and not _gives_stored(one)
                       for one in held.body):  # fmt: skip
                    found |= {one.name for one in PV.store_sites(held) if one.name is not None}
                    found |= {one.target.id for one in held.body
                              if isinstance(one, ast.AnnAssign) and isinstance(one.target, ast.Name)}  # fmt: skip
                for one in held.body:
                    if isinstance(one, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        found.add(one.name)
                    elif isinstance(one, (ast.Assign, ast.AnnAssign)) and not isinstance(
                            one.value, (ast.Constant, type(None))):  # fmt: skip
                        targets = one.targets if isinstance(one, ast.Assign) else [one.target]
                        found |= {name.id for target in targets for name in ast.walk(target) if isinstance(name, ast.Name)}
        return frozenset(found)


def _gives_stored(def_: ast.FunctionDef) -> bool:
    """Whether the ``__getattribute__`` *def_* reads nothing but the attribute asked for, as it is stored: its one kind of
    call is ``object.__getattribute__(self, name)``, and it names nothing else that is not its own."""
    own = [one.arg for one in def_.args.args]
    plain = f"object.__getattribute__({', '.join(own)})"
    calls = [one for one in ast.walk(def_) if isinstance(one, ast.Call)]
    inside = {id(one) for call in calls for one in ast.walk(call)}
    names = [one for stmt in def_.body for one in ast.walk(stmt) if isinstance(one, ast.Name) and id(one) not in inside]
    bound = {*own, *(one.id for one in names if isinstance(one.ctx, ast.Store))}
    if not calls or any(ast.unparse(one) != plain for one in calls) or any(one.id not in bound for one in names):
        return False
    return not any(isinstance(one, (ast.Attribute, ast.Subscript, ast.Global, ast.Nonlocal)) and id(one) not in inside
                   for stmt in def_.body for one in ast.walk(stmt))  # fmt: skip


def _deleted(tree: ast.AST) -> list[tuple[ast.AST, str]]:
    """The places in *tree* that delete an attribute, by ``del``, ``delattr`` or ``__delattr__``, each with its name,
    :data:`_ANY` where that is not written there."""
    found: list[tuple[ast.AST, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Del):
            found.append((node, node.attr))
        elif "delattr" == getattr(node, "id", None) or "__delattr__" == getattr(node, "attr", None):
            up = getattr(node, "parent", None)
            last = up.args[-1] if isinstance(up, ast.Call) and up.func is node and up.args else None
            found.append((node, last.value if isinstance(last, ast.Constant) and isinstance(last.value, str) else _ANY))
    return found


def _spelled(x: E.Expr) -> Optional[_Spelled]:
    """The name that *x* is, or the field of one; None for any other expression."""
    held, field = (x.value, x.attr) if isinstance(x, E.Attribute) else (x, None)
    return (held.id, field) if isinstance(held, E.Name) else None


def _with(x: Any, spelled: _Spelled, value: str) -> Any:
    """The expression *x* with *value* wherever it says *spelled*."""
    if isinstance(x, (E.Name, E.Attribute)) and _spelled(x) == spelled:
        return E.Constant(value, "str", x.span)
    if isinstance(x, tuple):
        return tuple(_with(one, spelled, value) for one in x)
    if isinstance(x, (*E.NODES, E.Keyword)):
        return replace(x, **{one.name: _with(getattr(x, one.name), spelled, value) for one in fields(x)
                             if one.name not in ("span", "site", "bindings", "key", "ref")})  # fmt: skip
    return x
