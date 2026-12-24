"""Whether an object a definition holds is reached by nothing but the locals of its own run (the auditor's R2016 A3).

``set_scout_job_data_to_tasks_jedi_db`` tests ``taskSpec.status`` and reads it again two lines on.  The two agree unless
something else holds the object and changes it between: another thread, or a call that kept it.  Nothing does where the
object is **made in this run and kept nowhere**: Python gives nobody a way to what only locals name.

- **Made in this run** (:meth:`OwnObjects.made_here`): every binding of the name that comes to the read is a call that
  makes a new object -- of a corpus class with no ``__new__`` and no metaclass, its ``__init__`` keeping it nowhere --
  or a call every target of which returns one, whole or at the place the name takes of its tuple: in the target, a name
  so made, and kept nowhere there but for the return.  The class, and each of its bases in the corpus, keeps ``self``
  nowhere in the methods that Python runs at such uses with no call written (:data:`_UNWRITTEN`).
- **Kept nowhere** (:meth:`OwnObjects._kept`): every use of the name, on a way that comes to the read without the name
  being bound again, is one of a closed list -- an attribute of it read or stored, a test of it, ``is``, a method of
  it called, a call handed it --, and each definition so called keeps its own parameter nowhere, by the same
  list.  Bound to another name, put in a container or an attribute, returned to a caller, read by a def or a lambda
  inside, handed to a call that is open or goes outside the corpus (but for the builtins of :data:`_LOOKS`): kept.
"""

from __future__ import annotations

import ast
from typing import Optional, Union

from bamboo.codemap.core import calls as C
from bamboo.codemap.core.callsites import CallSite
from bamboo.codemap.core.classes import ClassIndex
from bamboo.codemap.core.expr import Name
from bamboo.codemap.core.flowview import FlowView, ValueStop, ViewError
from bamboo.codemap.core.keys import Binding, DefKey, Span
from bamboo.codemap.core.reaching import is_the_builtin, reaching
from bamboo.codemap.core.view import Sites

_Function = Union[ast.FunctionDef, ast.AsyncFunctionDef]
#: The builtins that look at what they are handed and keep it nowhere.
_LOOKS = frozenset({"isinstance", "hasattr", "getattr", "setattr", "delattr", "id", "type", "bool", "callable"})
#: The methods of ``object`` that read or store an attribute of what they are handed first.
_OF_OBJECT = frozenset({"__setattr__", "__getattribute__", "__delattr__"})

#: The methods that a read or a store of an attribute, a test of the object and its end run with no call written.
_UNWRITTEN = ("__getattribute__", "__getattr__", "__setattr__", "__delattr__", "__bool__", "__len__", "__del__")


class OwnObjects:
    """The answers over one pin's views, each definition's parameters read once."""

    def __init__(self, sites: Sites, flow: FlowView, classes: ClassIndex) -> None:
        self.sites, self.flow, self.classes = sites, flow, classes
        self._at = {one.site.span: one for one in sites.found if one.site.kind == "call"}
        self._parameters: dict[tuple[DefKey, str], bool] = {}
        self._defined: dict[DefKey, list[tuple[DefKey, str]]] = {}
        self._methods = {record.name for record in classes.index.records.values() if record.kind == "function"}

    def made_here(self, name: ast.Name, at: ast.stmt) -> bool:
        """Whether the object *name* holds in the statement *at* was made in this run and is kept nowhere."""
        func = self.flow._enclosing_scope(name)
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return False
        return self._made(name, frozenset()) and self._kept_nowhere(func, name.id, at)

    def made_and_kept(self, name: str, at: ast.stmt) -> bool:
        """:meth:`made_here` of what *name* holds where the statement *at* reads it; False where *at* reads none."""
        reads = _reads(name, at)
        return bool(reads) and all(self.made_here(one, at) for one in reads)

    def kept_by_none(self, name: str, at: ast.stmt) -> bool:
        """Whether the def holding the statement *at* takes *name* as a parameter, binds it nowhere else, and keeps its
        object nowhere on the ways to *at*: the object is then as much the caller's own there as it was at the call."""
        func = self.flow._enclosing_scope(at)
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)) or name not in C.parameter_names(func):
            return False
        if not _reads(name, at) or any(name in _assigned_by(one) for one in own_statements(func)):
            return False
        return self._kept_nowhere(func, name, at)

    # --- made ---------------------------------------------------------------------------------------------------------

    def _made(self, name: ast.Name, under_way: frozenset[DefKey]) -> bool:
        """Whether every binding of *name* that comes to it makes its object, or binds None."""
        read = self.flow.expr_of(self.flow._span(name))
        return isinstance(read, Name) and bool(read.bindings) and all(
            self._makes(one, under_way) for one in read.bindings)  # fmt: skip

    def _value(self, binding: Binding) -> Union[Span, ValueStop, None]:
        try:
            return self.flow.value_of(binding)
        except ViewError:
            return None

    def _makes(self, binding: Binding, under_way: frozenset[DefKey]) -> bool:
        value = self._value(binding)
        if isinstance(value, Span):
            return self._new(self.flow._expr(value), None, under_way)
        if isinstance(value, ValueStop) and value.kind == "unpacked" and value.value is not None and value.steps:
            return len(value.steps) == 1 and self._new(self.flow._expr(value.value), value.steps[0], under_way)
        return False

    def _new(self, value: ast.expr, place: Optional[int], under_way: frozenset[DefKey]) -> bool:
        """Whether *value*, or its part at *place* of a tuple, is an object made here, or None."""
        if isinstance(value, ast.Constant):
            return value.value is None and place is None
        if not isinstance(value, ast.Call):
            return False
        site = self._at.get(self.flow._span(value))
        made = self.classes._class_named(self.flow._span(value).module, value.func, 0) if place is None else None
        if isinstance(made, DefKey) and self.classes.index.records[made].kind == "class":
            return self.classes._custom_new(made) is None and self._inits(site) and self._quiet(made)
        targets = _every_target(site)
        return bool(targets) and all(self._returns_new(one, place, under_way) for one in targets)

    def _inits(self, site: Optional[CallSite]) -> bool:
        """Whether what making the object runs keeps it nowhere: each ``__init__`` its ``self``, or none of the corpus
        runs."""
        if site is None or any(one.open is not None for one in site.outcomes):
            return False
        return all(self._parameter_kept_nowhere(target.def_, None, 0)
                   for one in site.outcomes for target in one.targets)  # fmt: skip

    def _quiet(self, cls: DefKey) -> bool:
        """Whether no method that runs with no call written keeps an object of *cls*, its own or a base's."""
        return all(self._parameter_kept_nowhere(method, None, 0) for one in (cls, *self.classes._bases(cls))
                   for method, record in self._of_class(one) if record in _UNWRITTEN)  # fmt: skip

    def _of_class(self, cls: DefKey) -> list[tuple[DefKey, str]]:
        """The methods *cls*'s own body defines, by name."""
        if not self._defined:
            for key, record in self.classes.index.records.items():
                if record.kind == "function" and record.cls is not None:
                    self._defined.setdefault(record.cls, []).append((key, record.name))
        return self._defined.get(cls, [])

    def _returns_new(self, def_: DefKey, place: Optional[int], under_way: frozenset[DefKey]) -> bool:
        node = self.flow.node_of(def_)
        if def_ in under_way or not isinstance(node, ast.FunctionDef):
            return False
        own = list(C.own_nodes(node))
        returns = [one for one in own if isinstance(one, ast.Return)]
        if any(isinstance(one, (ast.Yield, ast.YieldFrom)) for one in own):
            return False
        for one in returns:
            given = one.value
            if place is not None and isinstance(given, ast.Name):  # ``failed = False, None`` returned by its name
                read = self.flow.expr_of(self.flow._span(given))
                bound = [self._value(two) for two in read.bindings] if isinstance(read, Name) else []
                parts = [self.flow._expr(two) if isinstance(two, Span) else None for two in bound]
                if not parts or not all(isinstance(two, ast.Tuple) and place < len(two.elts) and isinstance(
                        two.elts[place], ast.Constant) for two in parts):  # fmt: skip
                    return False
                continue
            if place is not None:
                if not (isinstance(given, ast.Tuple) and place < len(given.elts)) or any(
                        isinstance(two, ast.Starred) for two in given.elts):  # fmt: skip
                    return False
                given = given.elts[place]
            if given is None or (isinstance(given, ast.Constant) and given.value is None):
                continue
            if isinstance(given, ast.Name):
                if not (self._made(given, under_way | {def_})
                        and self._kept_nowhere(node, given.id, one, returned=given)):  # fmt: skip
                    return False
            elif not self._new(given, None, under_way | {def_}):
                return False
        return bool(returns)

    # --- kept ---------------------------------------------------------------------------------------------------------

    def _kept_nowhere(self, func: _Function, name: str, at: Optional[ast.stmt],
                      returned: Optional[ast.Name] = None) -> bool:  # fmt: skip
        """Whether no use of *name* in *func* that comes to *at* with the name not bound again keeps its object; every
        use where *at* is None.  *returned*: the read that hands it back, and keeps nothing."""
        own = {id(one) for one in C.own_nodes(func)}
        binders = [one for one in own_statements(func) if name in _assigned_by(one)]
        for one in ast.walk(func):
            if not (isinstance(one, ast.Name) and one.id == name) or isinstance(one.ctx, ast.Store) or one is returned:
                continue
            if id(one) not in own:
                return False  # a def, a lambda or a comprehension inside reads it: it may outlive the run
            here = self.flow._stmt(self.flow.statement_of(self.flow._span(one)))
            if at is not None and here is not at and not reaching(at, [here], binders):
                continue
            if self._keeps(one):
                return False
        return True

    def _keeps(self, read: ast.Name) -> bool:
        """Whether this use of an object may keep it."""
        up = getattr(read, "parent", None)
        over = getattr(up, "parent", None)
        if isinstance(up, ast.Attribute):
            if not isinstance(up.ctx, ast.Load):
                return False
            if up.attr == "__dict__":
                return True  # its attributes, handed out whole
            if isinstance(over, ast.Call) and over.func is up:
                targets = _every_target(self._at.get(self.flow._span(over)))
                return not targets or not all(self._parameter_kept_nowhere(one, None, 0) for one in targets)
            return up.attr in self._methods  # a method not called holds its object
        if isinstance(up, ast.Compare):
            return not all(isinstance(one, (ast.Is, ast.IsNot)) for one in up.ops)
        if isinstance(up, ast.keyword):
            return not isinstance(over, ast.Call) or not self._takes(over, up.arg, None)
        if isinstance(up, ast.Call) and any(one is read for one in up.args):
            place = next(at for at, one in enumerate(up.args) if one is read)
            if any(isinstance(one, ast.Starred) for one in up.args[:place]):
                return True
            return not self._takes(up, None, place)
        return not _only_tested(read)

    def _takes(self, call: ast.Call, keyword: Optional[str], place: Optional[int]) -> bool:
        """Whether every def *call* may run keeps what it is handed so nowhere."""
        func = call.func
        if isinstance(func, ast.Name) and func.id in _LOOKS and is_the_builtin(func, func.id):
            if func.id == "isinstance" and "__instancecheck__" in self._methods:
                return False
            return place == 0
        if isinstance(func, ast.Attribute) and func.attr in _OF_OBJECT and isinstance(func.value, ast.Name) and (
                func.value.id == "object" and is_the_builtin(func.value, "object")):  # fmt: skip
            return place == 0
        targets = _every_target(self._at.get(self.flow._span(call)))
        return bool(targets) and all(self._parameter_kept_nowhere(
            one, keyword, None if place is None else place + self._bound(one, call)) for one in targets)  # fmt: skip

    def _bound(self, def_: DefKey, call: ast.Call) -> int:
        """1 where the call binds the def's first parameter itself."""
        record, node = self.classes.index.records[def_], self.flow.node_of(def_)
        decorators = {ast.unparse(one) for one in getattr(node, "decorator_list", ())}
        if record.cls is None or "staticmethod" in decorators:
            return 0
        on = call.func.value if isinstance(call.func, ast.Attribute) else None
        by_class = isinstance(on, ast.Name) and on.id == record.cls.qualname.rpartition(".")[2]
        return 0 if by_class and "classmethod" not in decorators else 1

    def _parameter_kept_nowhere(self, def_: DefKey, keyword: Optional[str], place: Optional[int]) -> bool:
        """Whether *def_* keeps nowhere what it takes under *keyword*, or at *place*."""
        node = self.flow.node_of(def_)
        if not isinstance(node, ast.FunctionDef) or any(isinstance(one, (ast.Yield, ast.YieldFrom))
                                                        for one in C.own_nodes(node)):  # fmt: skip
            return False
        args = node.args
        plain = [*args.posonlyargs, *args.args]
        name = keyword
        if place is not None:
            name = plain[place].arg if place < len(plain) else None
        if name is None or name not in {one.arg for one in (*plain, *args.kwonlyargs)}:
            return False  # a ``*`` or ``**`` parameter puts it in a container
        key = (def_, name)
        if key not in self._parameters:
            self._parameters[key] = True  # a call of itself keeps nothing its other uses do not
            self._parameters[key] = self._kept_nowhere(node, name, None)
        return self._parameters[key]


def _reads(name: str, at: ast.stmt) -> list[ast.Name]:
    names = (one for one in ast.walk(at) if isinstance(one, ast.Name) and one.id == name)
    return [one for one in names if isinstance(one.ctx, ast.Load)]


def own_statements(func: _Function) -> list[ast.stmt]:
    return [one for one in C.own_nodes(func) if isinstance(one, ast.stmt)]


def _assigned_by(statement: ast.stmt) -> set[str]:
    """The names the assignment *statement* binds.  A name bound any other way -- a loop's, a ``with``'s, an import's --
    holds no object made here (:meth:`OwnObjects._makes`), so no such binding stands last before one that is."""
    held: list[ast.expr] = []
    if isinstance(statement, ast.Assign):
        held = statement.targets
    elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
        held = [statement.target]
    return {one.id for target in held for one in ast.walk(target)
            if isinstance(one, ast.Name) and isinstance(one.ctx, ast.Store)}  # fmt: skip


def _every_target(site: Optional[CallSite]) -> list[DefKey]:
    """Every def the call at *site* runs; none where one may be missed, or it goes outside the corpus."""
    if site is None or any(one.open is not None or not one.targets for one in site.outcomes):
        return []
    return [target.def_ for one in site.outcomes for target in one.targets]


def _only_tested(read: ast.expr) -> bool:
    """Whether the value of *read* is only tested: up through ``not``, ``and`` and ``or`` to a statement's test."""
    child: ast.AST = read
    up = getattr(read, "parent", None)
    while isinstance(up, (ast.BoolOp, ast.UnaryOp)):
        if isinstance(up, ast.UnaryOp) and isinstance(up.op, ast.Not):
            return True
        child, up = up, getattr(up, "parent", None)
    return isinstance(up, (ast.If, ast.While, ast.IfExp, ast.Assert)) and up.test is child

