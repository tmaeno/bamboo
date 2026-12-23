"""Where Python may call code from: the map's ``CallSite`` records (spec v0.8 section 2; design p216 section 5).

Step 4 of the rebuild builds them on today's resolver, beside the old reach record.  This part reads the sites from
the source alone: each place a call may start, with its :class:`SiteKey` and its scope.

**Scopes** are Python's (spec 2.1): a function's or a lambda's body is its :class:`DefKey`, a class's body its
:class:`ClassBody`, a module's its :class:`ModuleBody`.  What runs when a ``def`` or ``class`` statement runs --
decorators, default values, bases and class keywords, and annotations where they are evaluated -- belongs to the scope
around it.  A comprehension's sites are its enclosing scope's.  An annotation is evaluated unless the module imports
``annotations`` from ``__future__``, and a local variable's annotation in a function never is.

**Kinds built here**, as today's reach record builds them (``reach.graph``):

- ``call``: every call, at the call's Span;
- ``decorate``: each decorator applied, at the decorator's Span (``@d(1)`` is a ``call`` and a ``decorate`` there);
- ``handed``: a name, an attribute or a lambda handed to a call -- an argument, a keyword's value, or an item of a
  list, tuple or set display or a dict display's value handed -- at the value's Span: a site only where the resolver
  places the value (part 2);
- ``setattr``: an attribute stored -- the ``Attribute``'s Span -- and ``setattr(o, name, v)``, at the call's Span;
- ``operator:<dunder>``: each dunder an operator may run, where a corpus class defines it, at the ``BinOp``'s,
  ``UnaryOp``'s or ``AugAssign``'s Span;
- ``enter`` / ``exit``: a ``with`` item's manager, where a corpus class defines the dunder, at the item's
  ``context_expr`` Span;
- class K (design p216 11.1; step 6a), each at the Span of the operand whose class's dunder runs -- a comparison
  (``compare:<the operator's dunder>``, ``contains``) at its pair's, from the left operand's start to the
  comparator's end, both operands' dunders its targets (T8) --, kept only where a
  class mypy gives it binds the dunder in the corpus: ``getattr`` (an attribute read: ``__getattribute__``,
  ``__getattr__``, a property's getter, a descriptor's ``__get__``), ``compare:<dunder>``, ``contains``, ``truth``,
  ``format`` (an f-string's ``{...}``, ``%``), ``pickle`` (pickling and copying), ``post_init`` (a dataclass's,
  at the call building it) and ``del`` (``del name``).

Step 6a places every site on mypy's types (``core.types_mypy``, through ``calls.Calls``): a receiver's classes, a
callee's definitions, a class's order; the resolver's own rules where those alone do not place a call are named in
the records (``Target.rule``, a close's rule, ``placing.typed`` with mypy's reason).
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Iterator, Optional, Union

from bamboo.codemap.core import (
    callfacts,
    closing,
    keys,
    reach,
    stdlib_facts,
    types_mypy,
)
from bamboo.codemap.core import calls as C
from bamboo.codemap.core.corpus import KEY_ATTRIBUTE, DefIndex, DefRecord, span_of
from bamboo.codemap.core.keys import (
    ClassBody,
    DefKey,
    Module,
    ModuleBody,
    OutsideType,
    Scope,
    SiteKey,
    Span,
)

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_HANDED = (ast.Name, ast.Attribute, ast.Lambda)
_DISPLAYS = (ast.List, ast.Tuple, ast.Set)


@dataclass(frozen=True, eq=False)
class Site:
    """A place in the source where Python may call code, before the resolver reads it.

    - *node*: the call, the decorator, the value handed, the attribute stored (or the ``setattr`` call), the operation,
      or the ``with`` item's manager;
    - *receiving*: for ``handed``, the call the value is handed to;
    - *operand*: the object whose dunder runs (``setattr``, ``operator:*``, ``enter`` / ``exit``);
    - *dunder* and *arguments*: the dunder and what it is given (an operator's other operand; a store's name and
      value, the value ``None`` where the statement gives none: an unpacking, a ``for`` target);
    - *placed_in*: the function today's resolver reads the site's names in -- the innermost ``def`` around it, a
      lambda's included; at a module's top (a class body there too) the module's tree, as the resolver reads a
      module's own body (``Types._of_name``).  A lambda's site is placed as its function's call, as today.
    """

    key: SiteKey
    scope: Scope
    node: ast.AST
    receiving: Optional[ast.Call] = None
    operand: Optional[ast.expr] = None
    dunder: Optional[str] = None
    arguments: tuple[Optional[ast.expr], ...] = ()
    placed_in: Optional[ast.AST] = None
    operation: Optional[ast.AST] = None  # operator, enter / exit: the operation or the ``with`` statement
    #: Other ``(operand, dunder)`` the site may run: a comparison's reflected dunder on its right operand.
    also: tuple[tuple[ast.expr, str], ...] = ()


def defined_methods(index: DefIndex) -> frozenset[str]:
    """The names the corpus's classes define as methods: a dunder's site counts only where one is."""
    return frozenset(record.name for record in index.records.values() if isinstance(record.parent, ClassBody))


def names_bound(index: DefIndex) -> frozenset[str]:
    """The names the corpus puts a value under, where an attribute of some object is read by the name: what a module
    binds at its top -- a def, a class, an import, a store, one a function declares ``global`` --, what a class body
    binds, an attribute stored, a ``setattr`` of a constant name, a constant key stored into a namespace
    (``globals()``, ``vars(m)``, ``m.__dict__``).  A call of any other name on an object nothing declares runs no code
    of the corpus; of one of these it may, with no method of the name: the object may be a module (the daemons'
    ``the_module.main(..)``) or keep a function in an attribute.  A store by a name computed at run time is the
    boundary's (census ``computed-names``)."""
    found: set[str] = set()
    for tree in index.trees.values():
        todo: list[tuple[ast.AST, bool]] = [(one, True) for one in ast.iter_child_nodes(tree)]
        while todo:
            node, read = todo.pop()  # *read*: a module's top or a class body, whose names are attributes
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and read:
                found.add(node.name)
            if isinstance(node, ast.Global):
                found.update(node.names)
            elif isinstance(node, (ast.Import, ast.ImportFrom)) and read:
                found.update((one.asname or one.name).split(".")[0] for one in node.names)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and read:
                found.add(node.id)
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                found.add(node.attr)
            elif isinstance(node, ast.Call):
                held = next((one for one in node.args[:2] if isinstance(one, ast.Constant)), None)
                given = held.value if held is not None and _called_name(node) in ("setattr", "__setattr__") else None
                found |= {given} if isinstance(given, str) else set()
                if isinstance(node.func, ast.Attribute) and _a_namespace(node.func.value):  # .update(m=f)
                    keys = [*node.args[:1]]
                    for one in node.args:
                        keys += [key for key in one.keys if key is not None] if isinstance(one, ast.Dict) else []
                    named = [one.value for one in keys if isinstance(one, ast.Constant)]
                    found.update(one for one in named if isinstance(one, str))
                    found.update(one.arg for one in node.keywords if one.arg is not None)
            elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store) and _a_namespace(node.value):
                found |= {node.slice.value} if isinstance(node.slice, ast.Constant) and isinstance(
                    node.slice.value, str) else set()  # fmt: skip
            inside = isinstance(node, ast.ClassDef) or (
                read and not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)))  # fmt: skip
            todo += [(one, inside) for one in ast.iter_child_nodes(node)]
    return frozenset(found)


def _a_namespace(node: ast.expr) -> bool:
    """Whether *node* holds the names of a module or an object: ``globals()``, ``vars(m)``, ``m.__dict__``."""
    return isinstance(node, ast.Attribute) and node.attr == "__dict__" or isinstance(node, ast.Call) and (
        _called_name(node) in ("globals", "vars", "locals"))  # fmt: skip


def _called_name(call: ast.Call) -> str:
    return call.func.id if isinstance(call.func, ast.Name) else call.func.attr if isinstance(
        call.func, ast.Attribute) else ""  # fmt: skip


def sites(index: DefIndex, module: Module, defined: frozenset[str]) -> list[Site]:
    """Every site of *module*, in the dump's order (spec 2.2: path, line, col, end line, end col, kind).  *defined* is
    :func:`defined_methods`'s answer."""
    tree = index.trees[module]
    walk = _Walk(module, defined, evaluated=not _future_annotations(tree))
    walk.statements(tree.body, ModuleBody(module), False, tree)
    return sorted(walk.found, key=lambda site: _order(site.key))


def _order(key: SiteKey) -> tuple[int, int, int, int, str]:
    span = key.span
    return (span.line, span.col, span.end_line, span.end_col, key.kind)


def _future_annotations(tree: ast.Module) -> bool:
    return any(
        isinstance(statement, ast.ImportFrom)
        and statement.module == "__future__"
        and any(alias.name == "annotations" for alias in statement.names)
        for statement in tree.body
    )


def _key(node: ast.AST) -> DefKey:
    key = getattr(node, KEY_ATTRIBUTE, None)
    if not isinstance(key, DefKey):
        raise ValueError(f"a definition without its key at line {getattr(node, 'lineno', '?')}")
    return key


class _Walk:
    """One module's walk: each node visited once, with the scope it runs in."""

    def __init__(self, module: Module, defined: frozenset[str], evaluated: bool) -> None:
        self.module = module
        self.defined = defined
        self.evaluated = evaluated
        self.found: list[Site] = []
        self.func: Optional[ast.AST] = None  # the innermost ``def`` around the node visited, else the module
        self._decorated: Optional[ast.AST] = None  # the def or class whose decorators are being read

    def site(self, node: ast.AST, kind: str, scope: Scope, span: Optional[Span] = None, **parts: object) -> None:
        key = SiteKey(span if span is not None else span_of(self.module, node), kind)
        self.found.append(Site(key, scope, node, placed_in=self.func, **parts))  # type: ignore[arg-type]

    # --- scopes -------------------------------------------------------------------------------------------------

    def statements(self, body: list[ast.stmt], scope: Scope, in_function: bool, func: Optional[ast.AST]) -> None:
        held, self.func = self.func, func
        for statement in body:
            self.node(statement, scope, in_function)
        self.func = held

    def node(self, node: ast.AST, scope: Scope, in_function: bool) -> None:
        if isinstance(node, _FUNCTIONS):
            self._decorated = node
            self._header(node, scope, in_function)
            self.statements(node.body, _key(node), True, node)
        elif isinstance(node, ast.ClassDef):
            self._decorated = node
            self._decorators(node.decorator_list, scope, in_function)
            for part in (*node.bases, *(keyword.value for keyword in node.keywords)):
                self.node(part, scope, in_function)
            self.statements(node.body, ClassBody(_key(node)), False, self.func)
        elif isinstance(node, ast.Lambda):
            self._defaults(node.args, scope, in_function)
            self.node(node.body, _key(node), in_function=True)
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            self._assignment(node, scope, in_function)
        else:
            self._sites(node, scope)
            for child in ast.iter_child_nodes(node):
                self.node(child, scope, in_function)

    def _header(self, node: Union[ast.FunctionDef, ast.AsyncFunctionDef], scope: Scope, in_function: bool) -> None:
        """What a ``def`` statement runs in *scope*: decorators, defaults, and annotations where evaluated."""
        self._decorators(node.decorator_list, scope, in_function)
        self._defaults(node.args, scope, in_function)
        if self.evaluated:
            arguments = node.args
            for argument in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs):
                if argument.annotation is not None:
                    self.node(argument.annotation, scope, in_function)
            for extra in (arguments.vararg, arguments.kwarg):
                if extra is not None and extra.annotation is not None:
                    self.node(extra.annotation, scope, in_function)
            if node.returns is not None:
                self.node(node.returns, scope, in_function)

    def _decorators(self, decorators: list[ast.expr], scope: Scope, in_function: bool) -> None:
        for decorator in decorators:
            self.site(decorator, "decorate", scope, operation=self._decorated)
            self.node(decorator, scope, in_function)

    def _defaults(self, arguments: ast.arguments, scope: Scope, in_function: bool) -> None:
        for default in (*arguments.defaults, *(one for one in arguments.kw_defaults if one is not None)):
            self.node(default, scope, in_function)

    def _assignment(
        self, node: Union[ast.Assign, ast.AugAssign, ast.AnnAssign], scope: Scope, in_function: bool
    ) -> None:
        """An assignment: a target attribute is stored with the statement's value; an annotation runs where it is
        evaluated (not in a function)."""
        targets = list(node.targets) if isinstance(node, ast.Assign) else [node.target]
        if isinstance(node, ast.AugAssign):
            self._operation(node, node.target, node.value, scope)
        if isinstance(node, ast.AnnAssign) and self.evaluated and not in_function:
            self.node(node.annotation, scope, in_function)
        for target in targets:
            if isinstance(target, ast.Attribute):
                self.site(
                    target, "setattr", scope, operand=target.value, arguments=(ast.Constant(target.attr), node.value)
                )
                self.node(target.value, scope, in_function)
            else:
                self.node(target, scope, in_function)
        if node.value is not None:
            self.node(node.value, scope, in_function)

    # --- sites --------------------------------------------------------------------------------------------------

    def _sites(self, node: ast.AST, scope: Scope) -> None:
        self._implicit(node, scope)
        if isinstance(node, ast.Call):
            self.site(node, "call", scope)
            self._handed(node, scope)
            written = callfacts.named_write(node)
            if written is not None and written.form == callfacts.NAMED_BUILTIN and written.value is not None:
                self.site(node, "setattr", scope, operand=written.holder, arguments=(written.name, written.value))
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            self.site(node, "setattr", scope, operand=node.value, arguments=(ast.Constant(node.attr), None))
        elif isinstance(node, ast.BinOp):
            self._operation(node, node.left, node.right, scope)
        elif isinstance(node, ast.UnaryOp) and type(node.op) in callfacts.OPERATOR_DUNDERS:
            dunder = callfacts.OPERATOR_DUNDERS[type(node.op)][0]
            if dunder in self.defined:
                self.site(node, f"operator:{dunder}", scope, operand=node.operand, dunder=dunder, operation=node)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            enter, leave = ("__aenter__", "__aexit__") if isinstance(node, ast.AsyncWith) else ("__enter__", "__exit__")
            for item in node.items:
                for kind, dunder, given in (("enter", enter, 0), ("exit", leave, 3)):
                    if dunder in self.defined:
                        none = tuple(ast.Constant(value=None) for _ in range(given))
                        manager = item.context_expr
                        self.site(
                            manager, kind, scope, operand=manager, dunder=dunder, arguments=none, operation=node
                        )

    def _defines(self, *dunders: str) -> bool:
        return any(one in self.defined for one in dunders)

    def _implicit(self, node: ast.AST, scope: Scope) -> None:
        """Class K (design p216 11.1; step 6a): the dunders Python runs with no call written -- an attribute read, a
        comparison, ``in``, a truth test, formatting, pickling and copying, a dataclass's ``__post_init__``,
        ``del`` --, each a site where some corpus class defines a dunder it may run; the Builder keeps one only where
        a class mypy gives the operand binds it."""
        defined = self._defines
        chains = callfacts.IMPLICIT_CHAINS
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            if defined("__getattribute__", "__getattr__", "__get__") or node.attr in self.defined:
                self.site(node, "getattr", scope, operand=node.value, dunder="__getattribute__",
                          arguments=(ast.Constant(node.attr),))  # fmt: skip
        elif isinstance(node, ast.Compare):
            # One site per pair, keyed from the left operand's start to the comparator's end (T8, spec v0.10 2.1:
            # chained or not); which operand's dunder runs is its targets' business, not the key's.
            for left, op, right in zip([node.left, *node.comparators], node.ops, node.comparators, strict=False):
                if isinstance(op, (ast.In, ast.NotIn)):
                    kind, runs = "contains", [(right, "__contains__")]
                elif type(op) in callfacts.COMPARE_DUNDERS:
                    forward, reflected = callfacts.COMPARE_DUNDERS[type(op)]
                    kind, runs = f"compare:{forward}", [(left, forward), (right, reflected)]
                else:
                    continue  # ``is``: no dunder
                runs = [(operand, dunder) for operand, dunder in runs if defined(*chains.get(dunder, (dunder,)))]
                if runs:
                    (operand, dunder), *also = runs
                    span = Span(self.module, left.lineno, left.col_offset, right.end_lineno or right.lineno,
                                right.end_col_offset if right.end_col_offset is not None else right.col_offset)
                    self.site(left, kind, scope, span=span, operand=operand, dunder=dunder,
                              arguments=(right if operand is left else left,), also=tuple(also))  # fmt: skip
        elif isinstance(node, ast.JoinedStr):
            for part in node.values:
                if isinstance(part, ast.FormattedValue):
                    dunder = "__repr__" if part.conversion in (ord("r"), ord("a")) else (
                        "__str__" if part.conversion == ord("s") else "__format__"
                    )
                    if defined(*chains.get(dunder, (dunder,))):
                        self.site(part.value, "format", scope, operand=part.value, dunder=dunder)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod) and isinstance(node.left, ast.Constant):
            if isinstance(node.left.value, str) and defined(*chains["__str__"]):
                for item in node.right.elts if isinstance(node.right, ast.Tuple) else [node.right]:
                    self.site(item, "format", scope, operand=item, dunder="__str__")
        elif isinstance(node, ast.Call):
            if defined("__post_init__"):
                self.site(node, "post_init", scope, operand=node.func, dunder="__post_init__")
            spelled = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            if spelled in callfacts.PICKLE_SPELLINGS and node.args and defined(*callfacts.PICKLES["copy.deepcopy"]):
                self.site(node, "pickle", scope, operand=node.args[0], dunder="__reduce_ex__")
        elif isinstance(node, ast.Delete):
            for target in node.targets:
                if isinstance(target, ast.Name) and defined("__del__"):
                    self.site(target, "del", scope, operand=target, dunder="__del__")
        tested: list[ast.expr] = []
        if isinstance(node, (ast.If, ast.While, ast.IfExp, ast.Assert)):
            tested = [node.test]
        elif isinstance(node, ast.BoolOp):
            tested = list(node.values)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            tested = [node.operand]
        elif isinstance(node, ast.comprehension):
            tested = list(node.ifs)
        if defined(*chains["__bool__"]):
            for one in tested:
                if not isinstance(one, (ast.Compare, ast.BoolOp, ast.Constant)) and not (
                    isinstance(one, ast.UnaryOp) and isinstance(one.op, ast.Not)
                ):
                    self.site(one, "truth", scope, operand=one, dunder="__bool__")

    def _operation(self, node: Union[ast.BinOp, ast.AugAssign], left: ast.expr, right: ast.expr, scope: Scope) -> None:
        """``a * b`` runs ``a.__mul__(b)``, and ``b.__rmul__(a)`` where that gives nothing back; ``a *= b`` runs
        ``a.__imul__(b)`` first."""
        if type(node.op) not in callfacts.OPERATOR_DUNDERS:
            return
        forward, reflected, inplace = callfacts.OPERATOR_DUNDERS[type(node.op)]
        runs = [(forward, left, right), (reflected, right, left)]
        if isinstance(node, ast.AugAssign):
            runs.insert(0, (inplace, left, right))
        for dunder, operand, other in runs:
            if dunder in self.defined:
                self.site(
                    node,
                    f"operator:{dunder}",
                    scope,
                    operand=operand,
                    dunder=dunder,
                    arguments=(other,),
                    operation=node,
                )

    def _handed(self, call: ast.Call, scope: Scope) -> None:
        for item in handed_values(call):
            self.site(item, "handed", scope, receiving=call)


def handed_values(call: ast.Call) -> list[ast.expr]:
    """The values *call* hands that the collector holds as ``handed`` sites: a Name, Attribute or Lambda that is a
    positional or keyword argument (a starred one's value), an item of a list / tuple / set display there (a starred
    item's value), or a dict display's value there.  The census of references no site holds (core.unheld) reads the
    same list."""
    found: list[ast.expr] = []
    for argument in (*call.args, *(keyword.value for keyword in call.keywords)):
        value = argument.value if isinstance(argument, ast.Starred) else argument
        items: list[ast.expr]
        if isinstance(value, _DISPLAYS):
            items = [one.value if isinstance(one, ast.Starred) else one for one in value.elts]
        elif isinstance(value, ast.Dict):
            items = list(value.values)
        else:
            items = [value]
        found.extend(item for item in items if isinstance(item, _HANDED))
    return found


# --- the records (spec 2.2) ---------------------------------------------------------------------------------------

MODES = ("inline", "callback", "thread", "process", "request", "unread")
#: How a call read its callee (:attr:`Target.via`, spec v0.22).
VIAS = ("instance", "class")

#: Today's resolver's reasons for placing nothing (or not only what it names), as the record's codes (design 5.3).
PLACING = {
    C.UNPLACED_OUTSIDE: "outside",
    C.UNPLACED_RECEIVER: "receiver-undeclared",
    C.UNPLACED_FORWARDED: "forwarded-getattr",
    C.UNPLACED_NO_METHOD: "no-method",
    C.UNPLACED_GETATTRIBUTE: "getattribute-may-supply",
    C.UNPLACED_DYNAMIC: "dynamic",
    C.UNPLACED_NAME: "name-not-function",
    C.UNPLACED_NO_INIT: "no-init-in-corpus",
    C.UNPLACED_BY_MODULE: "by-module",
    C.UNPLACED_OPEN: "open",
}

#: A handed value's mode until the receiving callee's table is read (step 4, part 4).
HANDED_MODE = "callback"
#: multiprocessing's process base as mypy names it (callfacts.STARTER_TYPES): a class that starts its target and is built
#: on it runs the target in a process (:meth:`Builder._launch_mode`).
_PROCESS_BASE = "multiprocessing.process.BaseProcess"

#: The placing codes the Builder gives itself, with their meaning: not a resolver's reason.  An implicit dunder's
#: receiver declared ``object`` (spec v0.19, 2.1-2.2): any class's object, so its dunder may be any corpus class's.
RECEIVER_OBJECT = "receiver-object"
BUILDER_PLACING = {RECEIVER_OBJECT: "the receiver is declared object"}

if set(PLACING.values()) | set(BUILDER_PLACING) != set(closing.PLACING_CODES):
    raise RuntimeError("the placing codes and the resolver's and the Builder's reasons differ")

#: A leaf reading (today's ``reach.Leaves``): for a call already placed, ``("database", assumption)`` or
#: ``("hole", why)``, else ``None``; and the rule a database leaf met (``panda:sql-runner:<method>``, ``name:cur``).
Leaves = Callable[[str, ast.AST, ast.Call, C.Placed], Optional[tuple[str, str]]]
#: The rule naming how a database leaf met its assumption, given the call, its placing, the assumption and the names of
#: the classes mypy gives the call's receiver (a corpus class by its name, one outside by its full name); ``None`` where
#: nothing names it (the call stays open).
DatabaseRule = Callable[[ast.Call, C.Placed, str, tuple[str, ...]], Optional[str]]


@dataclass(frozen=True, slots=True)
class Target:
    """A definition a site's call runs, how, and under which rule where Python's resolution alone does not place it.

    *via* (spec v0.22, 2.2): how the call read its callee -- ``instance`` (``obj.m(x)``: a method gets the object as
    its first parameter) or ``class`` (``Base.m(self, x)``: read off its class, the first argument goes to the first
    parameter) --, the resolver's on_class; ``instance`` for a target that is no method, where it means nothing.  An
    argument binder combines it with the def's own kind (a plain method, a classmethod, a staticmethod)."""

    def_: DefKey
    runs_as: tuple[DefKey, ...] = ()
    mode: str = "inline"
    rule: Optional[str] = None
    via: str = "instance"

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"not a mode: {self.mode!r}")
        if self.via not in VIAS:
            raise ValueError(f"not a via: {self.via!r}")


@dataclass(frozen=True, slots=True)
class Closed:
    """A rule that closes a site's way on: ``premise`` where Python guarantees it, ``assumption`` otherwise."""

    by: str
    name: str
    rule: str

    def __post_init__(self) -> None:
        if closing.rule(self.name).by != self.by:
            raise ValueError(f"{self.name} is a {closing.rule(self.name).by}, not a {self.by}")


@dataclass(frozen=True, slots=True)
class Outcome:
    """Where a site's call goes for one group of the classes ``self`` can be (spec 2.2)."""

    for_classes: tuple[DefKey, ...] = ()
    targets: tuple[Target, ...] = ()
    placing: Optional[str] = None
    closed: Optional[Closed] = None
    open: Optional[str] = None
    raised: Optional[str] = None
    #: Why mypy names no class where the placing says the receiver is undeclared (``types_mypy.Unknown``'s reason).
    typed: Optional[str] = None

    def __post_init__(self) -> None:
        if self.placing is not None and self.placing not in closing.PLACING_CODES:
            raise ValueError(f"not a placing code: {self.placing!r}")
        if self.open is not None and self.open not in closing.OPEN_REASONS:
            raise ValueError(f"not an open reason: {self.open!r}")


@dataclass(frozen=True, slots=True)
class CallSite:
    """A site and where its call goes.  The callee's expression (spec 7.2) is read as names and attributes only
    (:func:`expr_json`); the evaluator's full reading comes at step 9a."""

    site: SiteKey
    scope: Scope
    outcomes: tuple[Outcome, ...]
    callee: Optional[dict[str, Any]] = field(default=None, compare=False)  # JSON of spec 7.2's Expr, as far as read


class Builder:
    """Every site of the corpus with its outcomes, on today's resolver (*calls*) and the definition index built on the
    same trees (*index*: a site's nodes are the resolver's, so its readings are the ones the reach record has)."""

    def __init__(
        self,
        calls: C.Calls,
        index: DefIndex,
        leaves: Optional[Leaves] = None,
        database_rule: Optional[DatabaseRule] = None,
        sends: Iterable[tuple[str, ast.Call, ast.AST, str]] = (),
        late_database: Optional[dict[tuple[str, int], str]] = None,
    ) -> None:
        self.calls = calls
        self.types = calls.types
        self.index = index
        self.leaves = leaves
        self.database_rule = database_rule
        #: ``(file, line)`` -> the assumption: a call the layer above reads as the database only once every
        #: function's records are, where *leaves* left its statement unread (PanDA's ``objects.attach``: a runner
        #: running what its function's callees put, ``runner_runs_callees_sql``; design 5.2).
        self._late = dict(late_database or {})
        #: Each request the corpus's client sends, by its call's Span: the server's handlers of its route (design
        #: 5.1 ``sent``; *sends* are ``(file, call, handler, route)``, the handler its function's node, the route
        #: ``"<version> <route>"``).
        self._sent: dict[Span, list[DefKey]] = {}
        #: Each send's route by its call's Span and handler: today's sent edge's callee, for ``core.view.Spelled``
        #: only (interim, in memory, never dumped; deleted at step 9 with :attr:`texts`).
        self.routes: dict[tuple[Span, DefKey], str] = {}
        for file, call, handler, route in sends:
            module = index.module_at(file)
            key = getattr(handler, KEY_ATTRIBUTE, None)
            if isinstance(module, Module) and isinstance(key, DefKey):
                span = span_of(module, call)
                held = self._sent.setdefault(span, [])
                if key not in held:
                    held.append(key)
                self.routes.setdefault((span, key), route)
        self.defined = defined_methods(index)
        self.bound = names_bound(index)
        self._imports: dict[str, frozenset[str]] = {}
        self.report: Counter[str] = Counter()
        #: The handed values a builtin takes without calling or keeping them (callfacts.builds_nothing:
        #: ``isinstance(x, C)``, ``hasattr(C, name)``): no site is kept for them, and the census of references no site
        #: holds (core.unheld) reads them as held (the auditor's R584 1).
        self.handed_nothing: set[SiteKey] = set()
        #: Each kept site's callee as today's record cut it (``reach._cut``), for ``core.view.Spelled`` only: interim,
        #: in memory, never dumped (deleted at step 9).
        self.texts: dict[SiteKey, str] = {}
        #: What each kept site whose text names no call calls (:func:`_called`), for ``core.view.Spelled`` only, as
        #: *texts*: interim, in memory, never dumped (deleted at step 9).
        self.called: dict[SiteKey, tuple[str, ...]] = {}
        #: The rules *leaves* named a call the database by (and *late_database*'s): ``ReachNode.database``'s lines.
        self.database_names: set[str] = set()
        #: Each kept call site's file and Site, so :meth:`reclose` can build it again.
        self._kept: dict[SiteKey, tuple[str, Site]] = {}
        #: The calls made for decorators, kept: the resolver keeps a placing by the call's id.
        self._made: list[ast.Call] = []
        self._selves: dict[DefKey, list[tuple[str, ast.ClassDef]]] = {}

    def build(self) -> list[CallSite]:
        found: list[CallSite] = []
        for module in sorted(self.index.trees, key=lambda one: (one.corpus.system, one.corpus.distribution, one.path)):
            for site in sites(self.index, module, self.defined):
                outcomes = self._with_sent(site, self.outcomes(module.path, site))
                if outcomes:
                    found.append(CallSite(site.key, site.scope, outcomes, expr_json(module, _callee(site))))
                    self.report[f"sites:{site.key.kind.partition(':')[0]}"] += 1
                    self.texts[site.key] = reach._cut(_text_node(site))
                    called = _called(site)
                    if called:
                        self.called[site.key] = called
                    if site.key.kind == "call":
                        self._kept[site.key] = (module.path, site)
        return found

    def reclose(self, found: list[CallSite], late: dict[tuple[str, int], str]) -> list[CallSite]:
        """*found* with each call on a line of *late* built again under it: a call the layer above reads as the
        database only once every function's records are (``late_database``; PanDA's ``objects.attach``)."""
        self._late = dict(late)
        rebuilt: list[CallSite] = []
        for one in found:
            held = self._kept.get(one.site)
            if held is not None and (held[0], one.site.span.line) in self._late:
                file, site = held
                one = replace(one, outcomes=self._with_sent(site, self._call(file, site, cast_call(site.node))))
            rebuilt.append(one)
        return rebuilt

    def _with_sent(self, site: Site, outcomes: tuple[Outcome, ...]) -> tuple[Outcome, ...]:
        """A send's call runs the server's handler of its route in another process, the sender waiting for the reply:
        ``Target{handler, mode request, rule panda:sent}`` on each of the call's outcomes (spec 2.4)."""
        handlers = self._sent.get(site.key.span) if site.key.kind == "call" else None
        if not handlers:
            return outcomes
        sent = tuple(Target(handler, (), "request", "panda:sent") for handler in handlers)
        return tuple(
            replace(one, targets=one.targets + tuple(t for t in sent if t not in one.targets)) for one in outcomes
        )

    def outcomes(self, file: str, site: Site) -> tuple[Outcome, ...]:
        """*site*'s outcomes; none where the site is no site after all -- a value handed that names no definition, an
        implicit dunder that lands at no corpus definition of it (today's record keeps neither)."""
        kind = site.key.kind
        if kind == "call":
            return self._call(file, site, cast_call(site.node))
        if kind == "decorate":
            if self._outside_factory(file, site):
                rule = "python:outside-value"
                return (Outcome(placing="dynamic", closed=self._closed(closing.OUTSIDE_RETURNS_OUTSIDE, rule)),)
            if self._accessor(site):
                rule = "python:builtin-runs-no-corpus-code"
                return (Outcome(closed=self._closed(closing.BUILTIN_RUNS_NO_CORPUS_CODE, rule)),)
            return self._call(file, site, self._decorator_call(site.node), leaves=False)
        if kind == "handed":
            return self._handed(file, site)
        if kind in _K_KINDS or kind.startswith("compare:"):
            return self._k(file, site)
        return self._implicit(file, site)

    # --- calls ------------------------------------------------------------------------------------------------

    def _call(self, file: str, site: Site, call: ast.Call, leaves: bool = True) -> tuple[Outcome, ...]:
        func = site.placed_in
        assert func is not None, "the walk places every site: in its def, else in its module's tree"
        try:
            placed = self.calls.callees(file, func, call)  # type: ignore[arg-type]
            leaf = self.leaves(file, func, call, placed) if leaves and self.leaves is not None else None
        except Exception as error:  # noqa: BLE001 -- a failure is the site's raised outcome, not the build's end
            return (Outcome(raised=type(error).__name__),)
        if leaf is not None:
            kind, said = leaf
            late = self._late.get((file, call.lineno))
            if kind != "database" and late is not None and said.startswith(reach.HOLE_STATEMENT_NOT_READ):
                kind, said = "database", late
            if kind == "database":
                self.database_names.add(said)
                rule = (
                    self.database_rule(call, placed, said, self._receiver_names(file, call))
                    if self.database_rule is not None
                    else f"panda:{said}"
                )
                if rule is None:
                    self.report["database-unnamed-open"] += 1
                    return (Outcome(placing="receiver-undeclared", open="receiver-undeclared"),)
                return (Outcome(closed=self._closed(said, rule)),)
            return (Outcome(open="statement-not-read"),)
        objects = self._objects(file, func)
        found: list[Outcome] = []
        for for_classes, bound in self._groups(file, func, C._reads_self(call)):
            try:
                if bound:
                    placed = self.calls.callees(file, func, call, bound)  # type: ignore[arg-type]
                placing = self._placed(placed, for_classes)
                outcome = self._close(file, func, call, placed, placing, list(bound) or objects)
            except Exception as error:  # noqa: BLE001
                found.append(Outcome(for_classes, raised=type(error).__name__))
                continue
            found.append(outcome)
        try:
            handed = self._handed_overrides(file, call)
        except Exception as error:  # noqa: BLE001
            return (*found, Outcome(raised=type(error).__name__))
        if handed:
            found = [one if one.raised else replace(one, targets=_with(one.targets, handed)) for one in found]
        return tuple(found)

    def _handed_overrides(self, file: str, call: ast.Call) -> tuple[Target, ...]:
        """What outside code may call on the objects and classes of the corpus *call* hands it: each override of
        an outside class's method (design p216 5.2.2, ``python:override-handed``; ``logger.addHandler(Handler())``
        -> ``Handler.emit``), in the mode the callee runs what it is handed (5.5's table, else callback).  A value
        the walk makes a ``handed`` site of (a name, an attribute) is that site's."""
        outside = self._outside_callee(file, None, call)
        if outside is None:
            return ()
        found: list[Target] = []
        for keyword, item in _arguments(call):
            if not isinstance(item, _HANDED):
                found += [one for one in self._overrides(file, item, outside, keyword) if one not in found]
        return tuple(found)

    def _overrides(self, file: str, value: ast.expr, outside: str, keyword: Optional[str]) -> list[Target]:
        """The overrides of outside methods of the corpus classes *value* is an object or a class of, handed to the
        outside callee *outside* under *keyword*."""
        answer = self.calls.receiver_types(file, value)
        if isinstance(answer, types_mypy.Unknown):
            return []
        classes = self.calls._instances(answer)[0]
        classes += [
            built
            for one in answer
            if isinstance(one, types_mypy.ClassObject) and (built := self.calls._corpus(one.cls))
        ]
        mode = stdlib_facts.handed_mode(outside, keyword) or HANDED_MODE
        found: list[Target] = []
        for one in classes:
            held = self._targets(tuple(self.calls.overrides_of(one)), mode, None, C.RULE_OVERRIDE_HANDED)
            found += [target for target in held if target not in found]
        return found

    def _outside_factory(self, file: str, site: Site) -> bool:
        """Whether *site* decorates with the value a call placed outside the corpus returns (``@dataclass(...)``,
        ``@functools.wraps(f)``, ``@lru_cache(...)``): outside code's value (tmaeno, T11 item 3)."""
        if not isinstance(site.node, ast.Call):
            return False
        try:
            placed = self.calls.callees(file, site.placed_in, site.node)  # type: ignore[arg-type]
        except Exception:  # noqa: BLE001 -- not read as outside: the decorate site is placed as any
            return False
        return not placed.targets and placed.unplaced == C.UNPLACED_OUTSIDE

    def _accessor(self, site: Site) -> bool:
        """Whether *site* decorates a property's accessor with the property's own method (``@x.setter``)."""
        decorator, decorated = site.node, site.operation
        if not (
            isinstance(decorator, ast.Attribute)
            and decorator.attr in stdlib_facts.PROPERTY_ACCESSORS
            and isinstance(decorator.value, ast.Name)
            and decorated is not None
        ):
            return False
        record = self.index.record_of(decorated)
        return record is not None and record.accessor != "none" and record.name == decorator.value.id

    # --- closing rules (design 5.2) -----------------------------------------------------------------------------

    def _closed(self, name: str, rule: str) -> Closed:
        return Closed(closing.rule(name).by, name, rule)

    def _close(
        self,
        file: str,
        func: Optional[ast.AST],
        call: ast.Call,
        placed: C.Placed,
        outcome: Outcome,
        selves: list[tuple[str, ast.ClassDef]],
    ) -> Outcome:
        """Today's ``reach._close``, each close named and each silent return a closed outcome (design 5.2's table)."""
        reason, called = placed.unplaced, call.func
        if outcome.targets:
            if reason:
                return replace(outcome, open="may-land-elsewhere" if reason == C.UNPLACED_OPEN else PLACING[reason])
            return outcome
        attr = getattr(called, "attr", "")
        outside = closing.OUTSIDE_CALLS_BACK_ONLY_HANDED
        reads_receiver = reason == C.UNPLACED_RECEIVER or (reason == C.UNPLACED_OUTSIDE and attr in reach._PUTS)
        if reason in (C.UNPLACED_RECEIVER, C.UNPLACED_OUTSIDE) and isinstance(called, ast.Attribute) and (
                attr in self.bound and self._a_module_unnamed(file, called.value)):  # fmt: skip
            return replace(outcome, open="receiver-undeclared")
        if reads_receiver and isinstance(called, ast.Attribute):
            kind, detail = self._receiver_kind(file, func, called.value)
            if kind == reach._QUEUE and attr in reach._PUTS:
                if reach._given_back(self.calls, file, func, call):  # type: ignore[arg-type]
                    return replace(outcome, closed=self._closed(closing.QUEUE_GIVEN_BACK, "python:queue-given-back"))
                return replace(outcome, open="queue-may-carry-work")
            if reason == C.UNPLACED_OUTSIDE or kind in (reach._BUILTIN, reach._QUEUE):
                rule = "python:json-values" if detail == _JSON_VALUE else "python:outside-receiver"
                return replace(outcome, closed=self._closed(outside, rule))
            if kind == reach._OUTSIDE:
                return replace(outcome, closed=self._closed(closing.OUTSIDE_RETURNS_OUTSIDE, "python:outside-value"))
            # the class of the object, called, runs its ``__init__``; no other dunder is told here either
            if attr not in self.defined and attr not in self.bound and not attr.startswith("__"):
                return replace(outcome, closed=self._closed(closing.NO_RUNTIME_METHODS, f"name:{attr}"))
            return replace(outcome, open=outcome.placing)
        if reason == C.UNPLACED_OUTSIDE:
            return replace(outcome, closed=self._closed(outside, placed.rule or "python:outside-receiver"))
        if reason == C.UNPLACED_NO_INIT:
            return self._no_init(file, call, outcome)
        if reason == C.UNPLACED_NAME:
            if isinstance(called, ast.Name) and self.types.is_builtin(file, func, called.id):  # type: ignore[arg-type]
                return self._builtin(file, func, outcome, called.id, call)
            return replace(outcome, open="local-called")
        if reason == C.UNPLACED_NO_METHOD:
            asked = self._asked(file, call, selves)
            if (
                attr == callfacts.START
                and any(self.calls._method_of(one, callfacts.RUN).targets for one in asked)
                and any(self._built_outside(one) for one in asked)
            ):
                return replace(outcome, open="outside-start")
            if asked and all(self._built_outside(one) for one in asked):
                return replace(outcome, closed=self._closed(outside, "python:outside-base"))
            if attr == "__class__":
                return replace(outcome, open=outcome.placing)  # the class of the object, called
            return replace(outcome, closed=self._closed(closing.NO_RUNTIME_METHODS, f"name:{attr}"))
        if not reason:
            self.report["placed-nowhere"] += 1  # a defect: the build report gives its count (tmaeno, T11)
            return Outcome(outcome.for_classes, raised=closing.PLACED_NOWHERE)
        return replace(outcome, open="may-land-elsewhere" if reason == C.UNPLACED_OPEN else outcome.placing)

    def _receiver_names(self, file: str, call: ast.Call) -> tuple[str, ...]:
        """The names of the classes mypy gives *call*'s receiver: a corpus class's own name, an outside one's full."""
        if not isinstance(call.func, ast.Attribute):
            return ()
        answer = self.calls.receiver_types(file, call.func.value)
        if isinstance(answer, types_mypy.Unknown):
            return ()
        return tuple(
            one.qualname.rpartition(".")[2] if isinstance(one, DefKey) else one.fqname
            for one in answer
            if isinstance(one, (DefKey, OutsideType))
        )

    def _a_module_unnamed(self, file: str, receiver: ast.expr) -> bool:
        """Whether mypy says *receiver* is a module and no import of the file names it (``import_module(name)``): it may
        be any module, one of the corpus among them, so it is no outside object."""
        root = receiver
        while isinstance(root, ast.Attribute):
            root = root.value
        if file not in self._imports:
            tree = self.index.trees[self.index.module_at(file)]  # type: ignore[index]
            self._imports[file] = frozenset(
                (two.asname or two.name).split(".")[0] for one in ast.walk(tree)
                if isinstance(one, (ast.Import, ast.ImportFrom)) for two in one.names)  # fmt: skip
        if isinstance(root, ast.Name) and root.id in self._imports[file]:
            return False
        answer = self.calls.receiver_types(file, receiver)
        return not isinstance(answer, types_mypy.Unknown) and any(
            getattr(one, "fqname", "") == "types.ModuleType" for one in answer)  # fmt: skip

    def _receiver_kind(self, file: str, func: Optional[ast.AST], receiver: ast.expr) -> tuple[str, str]:
        """What mypy says a receiver no corpus class names is (``reach._Receivers``' kinds, design step 6a 3.1):
        a builtin type's value, a queue (:data:`callfacts.QUEUE_TYPES`), another class outside the corpus, or
        unknown with mypy's reason.  Where mypy says ``Any``: a value json makes is a builtin's
        (:meth:`_json_made`), and a value of a module outside the corpus and the standard library an outside one --
        unless mypy missed a module the corpus reads (``Calls.missed_corpus_modules``: the build's gate)."""
        answer = self.calls.receiver_types(file, receiver)
        if answer == types_mypy.UNREACHABLE and func is not None:
            # Code mypy finds unreachable where it binds the receiver to no type: read by the source (D3; 6b, locked).
            held = self.calls.classes_by_source(file, func, receiver)
            if held == []:
                return reach._OUTSIDE, "unreachable, outside by the source"
            return reach._UNKNOWN, answer.reason
        if isinstance(answer, types_mypy.Unknown) and self._json_made(file, func, receiver, 0):
            return reach._BUILTIN, _JSON_VALUE
        if answer == types_mypy.Unknown("missing-import") and not self.calls.missed_corpus_modules():
            return reach._OUTSIDE, answer.reason  # a value of a module outside the corpus and the standard library
        if isinstance(answer, types_mypy.Unknown):
            return reach._UNKNOWN, answer.reason
        names = [one.fqname for one in answer if isinstance(one, OutsideType)] + [
            one.cls.fqname
            for one in answer
            if isinstance(one, types_mypy.ClassObject) and isinstance(one.cls, OutsideType)
        ]
        if len(names) != len(answer) or not names:
            return reach._UNKNOWN, "corpus" if names or answer else "never"
        queued = [one for one in names if one in callfacts.QUEUE_TYPES]
        if queued:
            return reach._QUEUE, queued[0]
        if all(one.startswith("builtins.") for one in names):
            return reach._BUILTIN, ",".join(names)
        return reach._OUTSIDE, ",".join(names)

    def _json_made(self, file: str, func: Optional[ast.AST], value: ast.expr, depth: int) -> bool:
        """Whether *value* is what json makes (rule ``python:json-values``; :data:`callfacts.JSON_TYPES`): a call mypy
        names one of them handed no hook (``object_hook=``: the hook makes the values), an item read from such a
        value (``params['b']``, ``params.get('b')``), or a name every binding of which in the function is one or a
        literal (two hops at most)."""
        while isinstance(value, ast.Subscript):
            value = value.value
        if isinstance(value, ast.Call):
            callee = self.calls.callee_types(file, value)
            given = callee if isinstance(callee, tuple) else ()
            names = {one.fqname for one in given if isinstance(one, OutsideType)}
            if names & callfacts.JSON_TYPES:
                return not any(one.arg in callfacts.JSON_HOOKS for one in value.keywords)
            called = value.func
            return (
                isinstance(called, ast.Attribute)
                and called.attr in _JSON_READS
                and self._json_made(file, func, called.value, depth)
            )
        if not isinstance(value, ast.Name) or func is None or isinstance(func, ast.Module) or depth >= 2:
            return False
        bound: list[ast.expr] = []
        for node in C.own_nodes(func):
            if isinstance(node, ast.Assign) and any(C._binds(target, value.id) for target in node.targets):
                bound.append(node.value)
            elif isinstance(node, (ast.For, ast.AsyncFor)) and C._binds(node.target, value.id):
                bound.append(node.iter)
            elif isinstance(node, ast.arguments) and value.id in {
                one.arg for one in (*node.posonlyargs, *node.args, *node.kwonlyargs)
            }:
                return False  # a parameter: what a caller hands
        made = [one for one in bound if not isinstance(one, (ast.Dict, ast.List, ast.Constant))]
        return bool(made) and all(self._json_made(file, func, one, depth + 1) for one in made)

    def _asked(
        self, file: str, call: ast.Call, selves: list[tuple[str, ast.ClassDef]]
    ) -> list[tuple[str, ast.ClassDef]]:
        """The classes a call placed at no method was looked up on: ``self``'s, or what mypy gives its receiver."""
        receiver = call.func.value if isinstance(call.func, ast.Attribute) else None
        if isinstance(receiver, ast.Name) and receiver.id in ("self", "cls"):
            return selves
        answer = self.calls.receiver_types(file, receiver) if receiver is not None else types_mypy.NOT_CHECKED
        return [] if isinstance(answer, types_mypy.Unknown) else self.calls._instances(answer)[0]

    def _built_outside(self, declared: tuple[str, ast.ClassDef]) -> bool:
        """Whether *declared* is built on a class outside the corpus (``object`` aside), or on an ``Any`` base."""
        order = self.calls.mro_types(declared)
        return self.calls.mro_of(declared)[1] or any(
            isinstance(one, OutsideType) and one.fqname != "builtins.object" for one in order
        )

    def _class_built(self, file: str, call: ast.Call) -> Optional[tuple[str, ast.ClassDef]]:
        """The corpus class a call builds, as mypy binds the callee (a decorator's: its value's)."""
        answer = self.calls.callee_types(file, call)
        found = (
            [held for one in answer if isinstance(one, DefKey) and (held := self.calls.class_of(one))]
            if not isinstance(answer, types_mypy.Unknown)
            else []
        )
        return found[0] if len(found) == 1 else None

    def _no_init(self, file: str, call: ast.Call, outcome: Outcome) -> Outcome:
        """A class built with no ``__init__`` in the corpus (tmaeno, T11 item 3): ``object.__init__`` runs where no
        decorator made the class; a dataclass's generated ``__init__`` is a premise only where it runs no corpus code,
        else the outcome stays open; another decorated class, or one built outside, is the outside assumption.

        None of the three closes a class whose construction runs corpus code besides ``__init__`` -- a corpus
        ``__new__`` in its MRO, or a metaclass that is a corpus class with ``__call__``: Python runs those, not code
        outside.  Its outcome stays open (tmaeno, 2026-12-06); step 6 names them as targets."""
        outside = closing.OUTSIDE_CALLS_BACK_ONLY_HANDED
        built = self._class_built(file, call)
        if built is not None and self._constructs_through_corpus(*built):
            self.report["construct-through-corpus-open"] += 1
            return replace(outcome, open="no-init-in-corpus")
        if built is None or self._built_outside(built):
            return replace(outcome, closed=self._closed(outside, "python:outside-init"))
        if not built[1].decorator_list:
            return replace(outcome, closed=self._closed(closing.OBJECT_INIT_RUNS_NOTHING, "python:object-init"))
        if not self._is_dataclass(*built):
            return replace(outcome, closed=self._closed(outside, "python:outside-init"))
        if self._dataclass_init_runs_no_corpus_code(*built):
            rule = "python:dataclass-init"
            return replace(outcome, closed=self._closed(closing.DATACLASS_INIT_RUNS_NO_CORPUS_CODE, rule))
        self.report["dataclass-init-open"] += 1
        return replace(outcome, open="no-init-in-corpus")

    def _constructs_through_corpus(self, file: str, cls: ast.ClassDef) -> bool:
        """Whether building *cls* runs corpus code besides ``__init__``: a ``__new__`` a corpus class in its MRO
        binds, or a metaclass one of them names that is a corpus class binding ``__call__`` in its MRO -- or that
        is neither outside nor a class this reads, so may be one."""
        for where, holder in self.calls.mro_of((file, cls))[0]:
            if "__new__" in _bound_names(holder):
                return True
            for keyword in holder.keywords:
                if keyword.arg != "metaclass":
                    continue
                meta = self.types.class_named(where, keyword.value)
                if meta is None:
                    if not self._outside_name(where, keyword.value):
                        return True
                elif any("__call__" in _bound_names(one) for _file, one in self.calls.mro_of(meta)[0]):
                    return True
        return False

    def _is_dataclass(self, file: str, cls: ast.ClassDef) -> bool:
        """Whether a decorator of *cls* is ``dataclasses.dataclass`` (``@dataclass``, ``@dataclass(...)``), as mypy
        names what it calls."""
        for one in cls.decorator_list:
            answer = (
                self.calls.callee_types(file, one) if isinstance(one, ast.Call) else self.calls.value_types(file, one)
            )
            if not isinstance(answer, types_mypy.Unknown) and OutsideType("dataclasses.dataclass") in answer:
                return True
        return False

    def _dataclass_init_runs_no_corpus_code(self, file: str, cls: ast.ClassDef) -> bool:
        """The four conditions of the premise ``dataclass_init_runs_no_corpus_code`` (spec v0.13 2.4): no
        ``__post_init__`` and, unless frozen (a frozen one sets with ``object.__setattr__``), no ``__setattr__``
        that a corpus class in the MRO binds; over the fields ``dataclasses.fields`` reads (AB1) -- the annotated
        names of the class and its dataclass bases, not ``ClassVar``, a class's replacing its base's -- no
        ``default_factory`` that may be a corpus callable and no default that may be a corpus data descriptor (its
        ``__set__`` runs, frozen or not).  What the source cannot show safe fails: a premise holds only where Python
        guarantees it."""
        frozen = any(
            isinstance(one, ast.Call)
            and any(
                keyword.arg == "frozen" and isinstance(keyword.value, ast.Constant) and keyword.value.value is True
                for keyword in one.keywords
            )
            for one in cls.decorator_list
        )
        mro = self.calls.mro_of((file, cls))[0]
        for _where, holder in mro:
            bound = _bound_names(holder)
            if "__post_init__" in bound or (not frozen and "__setattr__" in bound):
                return False
        fields: dict[str, tuple[str, Optional[ast.expr]]] = {}
        for where, holder in reversed(mro):
            if holder is not cls and not self._is_dataclass(where, holder):
                continue
            for statement in holder.body:
                if (
                    isinstance(statement, ast.AnnAssign)
                    and isinstance(statement.target, ast.Name)
                    and not self._class_var(where, statement.annotation)
                ):
                    fields[statement.target.id] = (where, statement.value)
        return all(value is None or self._field_runs_no_corpus_code(where, value) for where, value in fields.values())

    def _class_var(self, file: str, annotation: ast.expr) -> bool:
        """Whether *annotation* is ``typing.ClassVar`` or a subscript of it: the name is no field."""
        named = annotation.value if isinstance(annotation, ast.Subscript) else annotation
        return self.types.imported_name(file, named) == ("typing", "ClassVar")

    def _field_runs_no_corpus_code(self, file: str, value: ast.expr) -> bool:
        """Whether the field whose class-body value is *value* is shown to run no corpus code in the generated
        ``__init__``: a literal; an object of a corpus class with no ``__set__`` in its MRO; ``dataclasses.field``
        whose ``default`` is so and whose ``default_factory`` is a builtin or a name from outside (T12: only a
        corpus callable fails).  Any other value may be a corpus data descriptor, any other factory a corpus
        callable."""
        try:
            ast.literal_eval(value)
            return True
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            pass
        if not isinstance(value, ast.Call):
            return False
        if self._callee_is(file, value, "dataclasses.field"):
            for keyword in value.keywords:
                if keyword.arg == "default":
                    safe = self._field_runs_no_corpus_code(file, keyword.value)
                elif keyword.arg == "default_factory":
                    safe = self._outside_name(file, keyword.value)
                else:
                    safe = keyword.arg is not None  # init=, repr=, ...: no code; **kwargs: unread
                if not safe:
                    return False
            return not value.args
        made = self._class_built(file, value)
        if made is None:
            return False
        return not any("__set__" in _bound_names(base) for _file, base in self.calls.mro_of(made)[0])

    def _callee_is(self, file: str, call: ast.Call, fqname: str) -> bool:
        answer = self.calls.callee_types(file, call)
        return not isinstance(answer, types_mypy.Unknown) and OutsideType(fqname) in answer

    def _outside_name(self, file: str, value: ast.expr) -> bool:
        """Whether *value* names a builtin no scope binds, or a name (or an attribute of one) imported from
        outside the corpus."""
        root = value
        while isinstance(root, ast.Attribute):
            root = root.value
        if not isinstance(root, ast.Name):
            return False
        if root is value and C.is_builtin_at(value, value.id):
            return True
        return self.types.imported_from_outside(file, root.id)

    def _builtin(self, file: str, func: Optional[ast.AST], outcome: Outcome, name: str, call: ast.Call) -> Outcome:
        """A builtin name no scope binds, by :func:`stdlib_facts.row` (design 5.2.1).  A builtin running a dunder of
        its arguments' classes is checked per site with mypy's types (step 6a): the dunder of each corpus class an
        argument can be is a target (``python:builtin-dunder``); where none can run, the premise
        ``python:no-corpus-dunder``; where an argument's class is unknown and the corpus defines such a dunder, open."""
        row = stdlib_facts.row(name, len(call.args))
        if row == stdlib_facts.NO_CORPUS_CODE:
            rule = "python:builtin-runs-no-corpus-code"
            return replace(outcome, closed=self._closed(closing.BUILTIN_RUNS_NO_CORPUS_CODE, rule))
        if row == stdlib_facts.A_DUNDER:
            return self._builtin_dunders(file, func, outcome, name, call)
        if row == stdlib_facts.ANYTHING:
            return replace(outcome, placing="dynamic", open="dynamic")
        self.report[f"builtin-unlisted:{name}"] += 1
        return replace(outcome, open="name-not-function")

    def _builtin_dunders(
        self, file: str, func: Optional[ast.AST], outcome: Outcome, name: str, call: ast.Call
    ) -> Outcome:
        """What a builtin of :data:`stdlib_facts.DUNDERS_RUN` runs at *call*: the dunders it looks up on each
        argument's class, as a receiver's (:meth:`_dunders_of`), one chain for the row's own and one for each of
        :data:`stdlib_facts.ALSO_RUN`'s; with no argument, none (``set()``); ``max`` and ``min`` of two or more
        arguments compare them (:data:`stdlib_facts.COMPARED`).  A keyword of :data:`stdlib_facts.KEYWORD_RUNS`
        (``print``'s ``file=``) is looked up the same way on its value's class, and a ``**`` spread, which may hold
        it, reads as a value of no known class.  The dunders it runs on the elements it iterates open the call where a
        corpus class defines one (the element's class is not read: step 6b, locked), as every implicit kind's (spec
        2.1)."""
        own, elements = stdlib_facts.DUNDERS_RUN.get(name, ((), ()))
        chains: tuple[tuple[str, ...], ...] = (own, *stdlib_facts.ALSO_RUN.get(name, ()))
        if name in stdlib_facts.COMPARING_SEVERAL and len(call.args) > 1:
            own, elements = stdlib_facts.COMPARED
            chains = (own,)
        arguments = call.args[: stdlib_facts.DUNDER_ARGUMENTS.get(name)]
        targets: list[Target] = []
        unknown = False
        for argument in arguments:
            for chain in chains:
                if isinstance(argument, ast.Starred):
                    unknown = unknown or any(one in self.defined for one in chain)
                    continue
                found, unread = self._dunders_of(file, argument, chain, func=func)
                targets += [one for one in found if one not in targets]
                unknown = unknown or unread
        for keyword in call.keywords:
            keyed = [chain for (builtin, word), held in stdlib_facts.KEYWORD_RUNS.items()
                     if builtin == name and (keyword.arg is None or keyword.arg == word) for chain in held]  # fmt: skip
            for chain in keyed:
                if keyword.arg is None:
                    unknown = unknown or any(one in self.defined for one in chain)
                    continue
                found, unread = self._dunders_of(file, keyword.value, chain, func=func)
                targets += [one for one in found if one not in targets]
                unknown = unknown or unread
        if arguments:
            unknown = unknown or any(one in self.defined for one in elements)
        if targets:
            return replace(outcome, targets=tuple(targets), open="receiver-undeclared" if unknown else None)
        if unknown:
            return replace(outcome, open="receiver-undeclared")
        rule = "python:no-corpus-dunder"
        return replace(outcome, closed=self._closed(closing.BUILTIN_RUNS_NO_CORPUS_CODE, rule))

    def _dunders_of(
        self,
        file: str,
        value: ast.expr,
        chain: tuple[str, ...],
        rule: Optional[str] = "python:builtin-dunder",
        func: Optional[ast.AST] = None,
    ) -> tuple[list[Target], bool]:
        """``(the first of *chain* each corpus class *value* can be binds, as targets; whether its class is unknown
        where the corpus defines one of *chain*)``: what Python runs looking a dunder up on *value*'s class.  Given the
        function *func* it is read in, a value mypy gives no class is read as a receiver is (:meth:`_receiver_kind`:
        what json makes a builtin's, a value of a module mypy found nowhere outside) and, in code mypy finds
        unreachable, by the source (:meth:`calls.Calls.classes_by_source`, rule ``python:mypy-unreachable``)."""
        if not any(one in self.defined for one in chain):
            return [], False
        answer = self.calls.receiver_types(file, value)
        classes: list[tuple[str, ast.ClassDef]]
        if answer == types_mypy.UNREACHABLE and func is not None:
            held = self.calls.classes_by_source(file, func, value)
            if held is None:
                return [], True
            classes, rule = held, C.RULE_UNREACHABLE
        elif isinstance(answer, types_mypy.Unknown):
            if func is not None and self._receiver_kind(file, func, value)[0] != reach._UNKNOWN:
                return [], False
            return [], True
        else:
            classes = self.calls._instances(answer)[0]
        found: list[Target] = []
        for cls in classes:
            for dunder in chain:
                placed = self.calls._method_of(cls, dunder)
                if placed.targets:
                    found += [one for one in self._targets(placed.targets, "inline", None, rule) if one not in found]
                    break
        return found, False

    def _decorator_call(self, decorator: ast.AST) -> ast.Call:
        """The call Python makes applying *decorator*: ``d(f)``, its callee the decorator's value."""
        assert isinstance(decorator, ast.expr)
        made = ast.Call(func=decorator, args=[], keywords=[])
        ast.copy_location(made, decorator)
        made.parent = getattr(decorator, "parent", None)  # type: ignore[attr-defined]
        setattr(made, C.MADE, C.MADE_OF_VALUE)
        self._made.append(made)
        return made

    def _placed(self, placed: C.Placed, for_classes: tuple[DefKey, ...], want: Optional[str] = None) -> Outcome:
        mode = "thread" if placed.thread else "inline"
        via = "class" if placed.on_class else "instance"
        targets = self._targets(placed.targets, mode, want, placed.rule or None, via)
        placing = None
        if placed.unplaced:
            placing = PLACING.get(placed.unplaced)
            if placing is None:
                raise ValueError(f"a reason with no code: {placed.unplaced!r}")
        # mypy's reason goes with a placing only (Outcome.typed): a call placed with targets says its origin by their
        # rule (A67 2), and a reason there would be one a dump never holds (site_json writes it inside the placing)
        return Outcome(for_classes, targets, placing, typed=(placed.typed or None) if placing is not None else None)

    def _targets(
        self,
        found: tuple[C.Target, ...],
        mode: str,
        want: Optional[str] = None,
        rule: Optional[str] = None,
        via: str = "instance",
    ) -> tuple[Target, ...]:
        targets: list[Target] = []
        for one in found:
            if want is not None and getattr(one.func, "name", None) != want:
                continue
            key = getattr(one.func, KEY_ATTRIBUTE, None)
            if not isinstance(key, DefKey):
                self.report["targets-without-key"] += 1
                continue
            runs_as = tuple(k for _file, cls in one.bound if isinstance(k := getattr(cls, KEY_ATTRIBUTE, None), DefKey))
            target = Target(key, runs_as, mode, rule, via)
            if target not in targets:
                targets.append(target)
        return tuple(targets)

    def _groups(
        self, file: str, func: Optional[ast.AST], reads_self: bool
    ) -> Iterator[tuple[tuple[DefKey, ...], tuple[tuple[str, ast.ClassDef], ...]]]:
        """``(for_classes, bound)``: once where nothing is read off ``self``, else once per class ``self`` can be,
        as today's reach record groups them (design 5.4)."""
        objects = self._objects(file, func) if reads_self else []
        classes = [getattr(cls, KEY_ATTRIBUTE, None) for _file, cls in objects]
        if not objects or not all(isinstance(one, DefKey) for one in classes):
            yield (), ()
            return
        for one, key in zip(objects, classes, strict=True):
            yield (key,), (one,)  # type: ignore[misc]

    def _objects(self, file: str, func: Optional[ast.AST]) -> list[tuple[str, ast.ClassDef]]:
        """The classes ``self`` can be in *func*: its class and each subclass in the corpus."""
        key = getattr(func, KEY_ATTRIBUTE, None) if func is not None else None
        if not isinstance(key, DefKey):
            return []
        if key not in self._selves:
            owned = self.types.method_class(file, func)  # type: ignore[arg-type]
            self._selves[key] = self.calls.objects_of(owned) if owned is not None else []
        return self._selves[key]

    # --- values handed ----------------------------------------------------------------------------------------

    def _handed(self, file: str, site: Site) -> tuple[Outcome, ...]:
        value, call, func = site.node, site.receiving, site.placed_in
        assert call is not None and isinstance(value, ast.expr)
        try:
            function = callfacts.builtin_function(self.types, file, func, call)  # type: ignore[arg-type]
        except Exception as error:  # noqa: BLE001
            return (Outcome(raised=type(error).__name__),)
        if function is not None and callfacts.builds_nothing(function, call, value):
            self.handed_nothing.add(site.key)
            return ()  # ``isinstance(x, C)``, ``hasattr(C, name)``: no constructor runs
        groups: list[tuple[tuple[DefKey, ...], tuple[C.Target, ...]]] = []
        if isinstance(value, ast.Lambda):
            groups.append(((), ()))
        else:
            for for_classes, bound in self._groups(file, func, _reads_self_value(value)):
                try:
                    named = self.calls.named_callables(file, func, value, bound)  # type: ignore[arg-type]
                except Exception as error:  # noqa: BLE001
                    return (Outcome(for_classes, raised=type(error).__name__),)
                if named:
                    groups.append((for_classes, named))
        try:
            outside = self._outside_callee(file, func, call) if not isinstance(value, ast.Lambda) else None
            keyword = next((one.arg for one in call.keywords if value is one.value), None)
            overrides = tuple(self._overrides(file, value, outside, keyword)) if outside is not None else ()
        except Exception as error:  # noqa: BLE001
            return (Outcome(raised=type(error).__name__),)
        if not groups:
            return (Outcome((), overrides),) if overrides else ()
        try:
            ways = self._handed_ways(file, func, call, value)
        except Exception as error:  # noqa: BLE001
            return (Outcome(raised=type(error).__name__),)
        found: list[Outcome] = []
        for for_classes, named in groups:
            targets: list[Target] = []
            for mode, rule in ways:
                held = (
                    (Target(_key(value), (), mode, rule),)
                    if isinstance(value, ast.Lambda)
                    else tuple(replace(one, rule=rule) for one in self._targets(named, mode))
                )
                targets.extend(one for one in held if one not in targets)
            unread = any(mode == "unread" for mode, _rule in ways)
            targets.extend(one for one in overrides if one not in targets)
            if targets:
                found.append(Outcome(for_classes, tuple(targets), open="handed-mode-unread" if unread else None))
        return tuple(found)

    def _handed_ways(
        self, file: str, func: Optional[ast.AST], call: ast.Call, value: ast.expr
    ) -> list[tuple[str, Optional[str]]]:
        """``(mode, rule)`` for each way the callee of *call* runs *value* handed to it (design 5.5): a launch first
        (today's :meth:`Calls.launched`: the starter's mode, rule :data:`~calls.RULE_LAUNCHED`; spec 2.2, tmaeno
        2026-12-09), then by the table of callees outside the corpus, by what a corpus callee does with its parameter --
        one hop -- else ``unread``."""
        keyword = next((one.arg for one in call.keywords if value is one.value), None)
        if keyword == "target" and self.calls.launched(file, func, call) is not None:  # type: ignore[arg-type]
            return [(self._launch_mode(file, func, call), C.RULE_LAUNCHED)]
        outside = self._outside_callee(file, func, call)
        if outside is not None:
            mode = stdlib_facts.handed_mode(outside, keyword)
            return [(mode, None)] if mode is not None else [("callback", "assume:outside-handed-callback")]
        placed = self.calls.callees(file, func, call)  # type: ignore[arg-type]
        if not placed.targets:
            if placed.unplaced == C.UNPLACED_OUTSIDE:
                return [("callback", "assume:outside-handed-callback")]
            return [("unread", None)]
        if self.calls.built_into_its_runner(file, func, call, value):
            return [("callback", C.RULE_BUILT_INTO)]  # the calls on the object it builds run it, and only they
        site = C.CallSite(file, func, call)  # type: ignore[arg-type]
        ways: list[tuple[str, Optional[str]]] = []
        for target in placed.targets:
            way = self._parameter_way(file, site, target, value)
            if way not in ways:
                ways.append(way)
        return ways

    def _launch_mode(self, file: str, func: Optional[ast.AST], call: ast.Call) -> str:
        """Where a launch runs its target: a library starter's own mode (the handed-modes table at ``target=``), else
        -- a class that starts its target (``ProcessWrapper``) -- ``process`` where ``multiprocessing``'s process base
        is in its method resolution order, as mypy reads it, and ``thread`` otherwise (a class built on
        ``threading.Thread``)."""
        outside = self._outside_callee(file, func, call)
        mode = stdlib_facts.handed_mode(outside, "target") if outside is not None else None
        if mode in (stdlib_facts.THREAD, stdlib_facts.PROCESS):
            return mode  # type: ignore[return-value]
        declared = self.calls.types.class_named(file, call.func)
        if declared is not None and any(
            isinstance(one, OutsideType) and one.fqname == _PROCESS_BASE for one in self.calls.mro_types(declared)
        ):
            return stdlib_facts.PROCESS
        return stdlib_facts.THREAD

    def _outside_callee(self, file: str, func: Optional[ast.AST], call: ast.Call) -> Optional[str]:
        """The name mypy gives *call*'s callee where it is outside the corpus: ``module.Class.method`` for a method of
        an object of one class outside the corpus -- the receiver's class, which may inherit the method
        (``concurrent.futures.thread.ThreadPoolExecutor.submit``) --, else the callee's own (``threading.Thread``,
        ``builtins.sorted``); ``None`` where the callee is of the corpus or mypy names none (step 6a; the auditor's
        A47 1: an import's name never said it is outside)."""
        called = call.func
        if isinstance(called, ast.Attribute):
            answer = self.calls.receiver_types(file, called.value)
            if not isinstance(answer, types_mypy.Unknown):
                classes = [one for one in answer if one != types_mypy.NONE_TYPE]
                if len(classes) == 1 and isinstance(classes[0], OutsideType):
                    return f"{classes[0].fqname}.{called.attr}"
        callee = self.calls.callee_types(file, call)
        if isinstance(callee, tuple) and len(callee) == 1 and isinstance(callee[0], OutsideType):
            return callee[0].fqname
        return None

    def _parameter_way(
        self, file: str, site: C.CallSite, target: C.Target, value: ast.expr
    ) -> tuple[str, Optional[str]]:
        """What the corpus function *target* does with the parameter *value* is handed to (design 5.5, one hop)."""
        bound = self.calls.handed(site, target)
        names = [name for name, held in bound.items() if held is value]
        if not names:
            return ("unread", None)
        uses = _uses(target.func, names[0])
        if "called" in uses:
            return ("inline", None)
        for inner, keyword in uses.get("handed", []):
            outside = self._outside_callee(target.file, target.func, inner)
            if outside is not None:
                mode = stdlib_facts.handed_mode(outside, keyword)
                return (mode, None) if mode is not None else ("callback", "assume:outside-handed-callback")
        if "stored" in uses:
            return ("callback", "assume:stored-callable-called-later")
        return ("unread", None)

    # --- class K: the dunders Python runs with no call written (design p216 11.1; step 6a) ----------------------

    def _k(self, file: str, site: Site) -> tuple[Outcome, ...]:
        """A class-K site's targets: the dunder each corpus class mypy gives the operand binds first of the kind's
        chain (:data:`callfacts.IMPLICIT_CHAINS`); for ``getattr`` its ``__getattribute__``, its ``__getattr__``
        where the name is no definition of the class, the getter of a property and a descriptor's ``__get__``; for
        ``post_init`` the ``__post_init__`` of the corpus dataclass a call builds; for ``pickle`` what the pickling
        or copying callee mypy names looks up.  None, and no record, where mypy names no corpus class."""
        assert site.operand is not None and site.dunder is not None
        kind = site.key.kind
        try:
            if kind == "getattr":
                targets = self._getattr(file, site)
            elif kind == "post_init":
                built = self._class_built(file, cast_call(site.node))
                found: tuple = ()
                if built is not None and self._is_dataclass(*built):
                    found = self.calls._method_of(built, "__post_init__").targets
                targets = list(self._targets(found, "inline"))
            elif kind == "pickle":
                callee = self.calls.callee_types(file, cast_call(site.node))
                given = callee if isinstance(callee, tuple) else ()
                names = [one.fqname for one in given if isinstance(one, OutsideType)]
                chain = next((callfacts.PICKLES[one] for one in names if one in callfacts.PICKLES), ())
                targets = self._dunders_of(file, site.operand, chain, None)[0] if chain else []
            else:
                targets = []
                for operand, dunder in ((site.operand, site.dunder), *site.also):
                    chain = callfacts.IMPLICIT_CHAINS.get(dunder, (dunder,))
                    targets += [one for one in self._dunders_of(file, operand, chain, None)[0] if one not in targets]
        except Exception as error:  # noqa: BLE001
            return (Outcome(raised=type(error).__name__),)
        if targets and self.calls.in_unreachable(file, site.node):
            # A site has no placing to say it: its targets do (the auditor's A67 2; tmaeno 2026-12-07, A).
            targets = [replace(one, rule=C.RULE_UNREACHABLE) for one in targets]
        return (Outcome((), tuple(targets)),) if targets else ()

    def _getattr(self, file: str, site: Site) -> list[Target]:
        assert site.operand is not None
        answer = self.calls.receiver_types(file, site.operand)
        if isinstance(answer, types_mypy.Unknown):
            return []
        name = str(site.arguments[0].value) if isinstance(site.arguments[0], ast.Constant) else ""
        found: list[Target] = []
        for cls in self.calls._instances(answer)[0]:
            held = list(self.calls._method_of(cls, "__getattribute__").targets)
            own = self.calls._method_of(cls, name).targets
            if own and _is_property(own[0].func):
                held += own
            elif not own:
                held += self.calls._method_of(cls, "__getattr__").targets
                held += self._descriptor_gets(cls, name)
            found += [one for one in self._targets(tuple(held), "inline") if one not in found]
        return found

    def _descriptor_gets(self, cls: tuple[str, ast.ClassDef], name: str) -> list[C.Target]:
        """``__get__`` of the corpus class whose object a class of *cls*'s order binds *name* to in its body."""
        for where, holder in self.calls.mro_of(cls)[0]:
            for statement in holder.body:
                targets = statement.targets if isinstance(statement, ast.Assign) else (
                    [statement.target] if isinstance(statement, ast.AnnAssign) else []
                )
                if any(isinstance(one, ast.Name) and one.id == name for one in targets):
                    value = getattr(statement, "value", None)
                    made = self._class_built(where, value) if isinstance(value, ast.Call) else None
                    return list(self.calls._method_of(made, "__get__").targets) if made is not None else []
        return []

    # --- implicit dunders -------------------------------------------------------------------------------------

    def _implicit(self, file: str, site: Site) -> tuple[Outcome, ...]:
        """A store's ``__setattr__``, an operator's or a ``with``'s dunder: placed as the call Python makes, where it
        lands at a corpus definition of the dunder.  Where the receiver's class is not declared
        (``receiver-undeclared``) it is closed as an ordinary call's site is (:meth:`_close`; spec A27: a value
        outside code returned, a builtin's) and else kept open, since it may land at one (tmaeno 2026-12-08: an
        undeclared receiver's implicit call was dropped, which hid a possible call from calls_from with no reason).
        A receiver declared ``object`` may be any class's object: kept open too (``receiver-object``, spec v0.19),
        no corpus dunder made its target.  It does not go through :meth:`_close`, and must not: ``_close`` reads the
        resolver's reason, here ``outside``, which spec A27 always closes by a named rule where there is no target --
        read as outside, which v0.19 says it is not.  The Builder's ``receiver-object`` replaces that reason, and no
        closing rule reads it, so A27's "no rule closed it" holds and the outcome stays open.  A receiver whose class
        is known and defines no corpus dunder calls no corpus code: no outcome."""
        func = site.placed_in
        if site.key.kind == "setattr":
            name, value = site.arguments
            assert name is not None
            implicit = self.calls.stored(site.node, name, value)  # type: ignore[arg-type]
            want = "__setattr__"
        else:
            assert site.operation is not None and site.operand is not None and site.dunder is not None
            arguments = [one for one in site.arguments if one is not None]
            implicit = self.calls.operated(site.operation, site.operand, site.dunder, arguments)
            want = site.dunder
        found: list[Outcome] = []
        for for_classes, bound in self._groups(file, func, C._reads_self(implicit)):
            try:
                placed = self.calls.callees(file, func, implicit, bound)  # type: ignore[arg-type]
            except Exception as error:  # noqa: BLE001 -- today a silent drop; now the site's raised outcome
                found.append(Outcome(for_classes, raised=type(error).__name__))
                continue
            outcome = self._placed(placed, for_classes, want)
            if outcome.targets:
                found.append(Outcome(for_classes, outcome.targets))
            elif outcome.placing == "receiver-undeclared":
                try:
                    held = self._close(file, func, implicit, placed, outcome, list(bound) or self._objects(file, func))
                except Exception as error:  # noqa: BLE001 -- as in _call: the site's raised outcome
                    held = Outcome(for_classes, raised=type(error).__name__)
                found.append(held)
            elif outcome.placing == "outside" and self._declared_object(file, site.operand):
                found.append(replace(outcome, placing=RECEIVER_OBJECT, open=RECEIVER_OBJECT))
        return tuple(found)

    def _declared_object(self, file: str, operand: Optional[ast.expr]) -> bool:
        """Whether mypy says *operand* is declared ``object`` and nothing narrower: an object of any class."""
        if operand is None:
            return False
        answer = self.calls.receiver_types(file, operand)
        if isinstance(answer, types_mypy.Unknown) or not answer:
            return False
        return all(isinstance(one, OutsideType) and one.fqname == "builtins.object" for one in answer)


#: What :meth:`Builder._receiver_kind` says of a value json makes, and the methods of a JSON value that read a value in
#: it (a dict's and a list's).
_JSON_VALUE = "a value json makes"
_JSON_READS = frozenset({"get", "pop", "setdefault", "copy", "values", "items", "keys"})

#: The class-K kinds (design p216 11.1) but ``compare:<dunder>``.
_K_KINDS = frozenset({"getattr", "contains", "truth", "format", "pickle", "post_init", "del"})


def _is_property(func: ast.AST) -> bool:
    """Whether *func* is a property's getter (``@property``, ``@functools.cached_property``)."""
    for decorator in getattr(func, "decorator_list", ()):
        named = decorator.attr if isinstance(decorator, ast.Attribute) else getattr(decorator, "id", "")
        if named in ("property", "cached_property"):
            return True
    return False


def _with(targets: tuple[Target, ...], more: tuple[Target, ...]) -> tuple[Target, ...]:
    return targets + tuple(one for one in more if one not in targets)


def _arguments(call: ast.Call) -> Iterator[tuple[Optional[str], ast.expr]]:
    """``(keyword, value)`` of each value *call* hands its callee: an argument, a keyword's value, an item of a list,
    tuple or set display or a dict display's value handed (as the walk reads ``handed`` values)."""
    for keyword, argument in (*((None, one) for one in call.args), *((one.arg, one.value) for one in call.keywords)):
        value = argument.value if isinstance(argument, ast.Starred) else argument
        if isinstance(value, _DISPLAYS):
            items = [one.value if isinstance(one, ast.Starred) else one for one in value.elts]
        elif isinstance(value, ast.Dict):
            items = list(value.values)
        else:
            items = [value]
        for item in items:
            yield keyword, item


def _called(site: Site) -> tuple[str, ...]:
    """What *site* calls where its text is no call's callee (``core.view.Hole.called``; tmaeno 2026-12-08, F2: a hole
    reader reads an implicit hole by it, not by its text): a store's ``__setattr__``, an operator's or a ``with``'s
    dunder, and for class K the names :meth:`Builder._k` looks up -- each dunder's chain, a getattr's
    ``__getattr__`` / ``__get__`` and the attribute's name (a property's getter), every pickling chain.  ``()`` for a
    call, a value handed or a decorator, whose text names what it calls."""
    kind = site.key.kind
    if kind in ("call", "handed", "decorate"):
        return ()
    if kind == "setattr":
        return ("__setattr__",)
    assert site.dunder is not None, f"a {kind} site is built with its dunder"
    if kind not in _K_KINDS and not kind.startswith("compare:"):
        return (site.dunder,)
    if kind == "getattr":
        named = site.arguments[0] if site.arguments else None
        found = ["__getattribute__", "__getattr__", "__get__"]
        found += [str(named.value)] if isinstance(named, ast.Constant) else []
    elif kind == "pickle":
        found = [one for chain in callfacts.PICKLES.values() for one in chain]
    else:
        dunders = [site.dunder, *(dunder for _operand, dunder in site.also)]
        found = [one for dunder in dunders for one in callfacts.IMPLICIT_CHAINS.get(dunder, (dunder,))]
    return tuple(sorted(set(found)))


def operand_runs(site: Site) -> list[tuple[Optional[ast.expr], tuple[Optional[ast.expr], ...], tuple[str, ...]]]:
    """What an implicit site runs, operand by operand (the view fix, R912 / R921): ``(the operand a dunder runs on,
    what the dunder is given after self, the dunders it may be)`` -- the site's own operand with its recorded
    arguments and the dunders :func:`_called` reads for it, and each ``also`` pair's operand (a comparison's reflected
    dunder on its right operand) with the site's own operand as its other.  A ``post_init`` site's operand is the
    class constructed (the call's callee), not the new instance the dunder runs on: no operand.  None for a
    ``call`` / ``handed`` / ``decorate`` site."""
    kind = site.key.kind
    if kind in ("call", "handed", "decorate"):
        return []
    if kind == "post_init":
        return [(None, (), ("__post_init__",))]
    if kind in ("setattr", "getattr", "pickle"):
        own = _called(site)
    else:
        own = tuple(callfacts.IMPLICIT_CHAINS.get(site.dunder or "", (site.dunder or "",)))
    runs = [(site.operand, tuple(site.arguments), own)]
    for operand, dunder in site.also:
        runs.append((operand, (site.operand,), tuple(callfacts.IMPLICIT_CHAINS.get(dunder, (dunder,)))))
    return runs


def _text_node(site: Site) -> ast.AST:
    """What today's record printed as an edge's or a hole's callee: a call's callee, a value handed, an operation,
    a store, a decorator."""
    if site.key.kind == "call":
        return cast_call(site.node).func
    return site.operation if site.operation is not None else site.node


def cast_call(node: ast.AST) -> ast.Call:
    assert isinstance(node, ast.Call)
    return node


def _bound_names(cls: ast.ClassDef) -> set[str]:
    """The names *cls*'s body binds: by ``def``, or by assigning to a bare name (``__setattr__ = ...``)."""
    bound: set[str] = set()
    for statement in cls.body:
        if isinstance(statement, _FUNCTIONS):
            bound.add(statement.name)
        elif isinstance(statement, ast.Assign):
            bound.update(target.id for target in statement.targets if isinstance(target, ast.Name))
        elif isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
            bound.add(statement.target.id)
    return bound


def _reads_self_value(value: ast.expr) -> bool:
    """Whether a value handed is read off ``self``, ``cls`` or ``super()`` (today's ``reach._reads_self``)."""
    if not isinstance(value, ast.Attribute):
        return False
    receiver = value.value
    return (isinstance(receiver, ast.Name) and receiver.id in ("self", "cls")) or (
        isinstance(receiver, ast.Call) and isinstance(receiver.func, ast.Name) and receiver.func.id == "super"
    )


_STORING = frozenset({"append", "add", "put", "put_nowait", "insert", "extend", "setdefault", "update", "appendleft"})


def _uses(func: ast.AST, name: str) -> dict[str, list]:
    """How *func* uses its parameter *name*: ``called`` (``name(...)``), ``handed`` (``(call, keyword)`` for each call
    it is handed to), ``stored`` (into an attribute, an item or a container's method)."""
    found: dict[str, list] = {}
    for node in ast.walk(func):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == name:
                found.setdefault("called", []).append(node)
            for argument in node.args:
                if isinstance(argument, ast.Name) and argument.id == name:
                    if isinstance(node.func, ast.Attribute) and node.func.attr in _STORING:
                        found.setdefault("stored", []).append(node)
                    else:
                        found.setdefault("handed", []).append((node, None))
            for keyword in node.keywords:
                if isinstance(keyword.value, ast.Name) and keyword.value.id == name:
                    found.setdefault("handed", []).append((node, keyword.arg))
        elif (
            isinstance(node, (ast.Assign, ast.AnnAssign))
            and isinstance(node.value, ast.Name)
            and node.value.id == name
        ):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(one, (ast.Attribute, ast.Subscript)) for one in targets):
                found.setdefault("stored", []).append(node)
    return found


# --- the records as JSON (spec 2.2; the dump's ``call_sites`` and ``defs``) -------------------------------------


def _callee(site: Site) -> ast.AST:
    """The expression a site calls: a call's callee, a decorator, a value handed; for an implicit dunder the
    attribute stored, the operation, or the ``with`` item's manager."""
    if site.key.kind == "call" and isinstance(site.node, ast.Call):
        return site.node.func
    if site.key.kind == "setattr" and isinstance(site.node, ast.Call):
        return site.node.func
    return site.node


def expr_json(module: Module, node: ast.AST) -> dict[str, Any]:
    """*node* as spec 7.2's ``Expr``, read as names and attributes; anything else ``Other`` (never read as decided)."""
    span = keys.to_json(span_of(module, node)) if hasattr(node, "lineno") else None
    if isinstance(node, ast.Name):
        return {"node": "Name", "span": span, "id": node.id}
    if isinstance(node, ast.Attribute):
        return {"node": "Attribute", "span": span, "value": expr_json(module, node.value), "attr": node.attr}
    return {"node": "Other", "span": span, "ast_type": type(node).__name__}


def site_json(site: CallSite) -> dict[str, Any]:
    return {
        "site": keys.to_json(site.site),
        "scope": keys.to_json(site.scope),
        "callee": site.callee,
        "outcomes": [_outcome_json(one) for one in site.outcomes],
    }


def _outcome_json(outcome: Outcome) -> dict[str, Any]:
    return {
        "for_classes": [keys.to_json(one) for one in outcome.for_classes],
        "targets": [
            {
                "def": keys.to_json(one.def_),
                "runs_as": [keys.to_json(cls) for cls in one.runs_as],
                "mode": one.mode,
                "rule": one.rule,
                # Written only where a method was read off its class (spec v0.22): instance is the default.
                **({"via": one.via} if one.via != "instance" else {}),
            }
            for one in outcome.targets
        ],
        "placing": (
            {"reason": outcome.placing, **({"typed": outcome.typed} if outcome.typed else {})}
            if outcome.placing is not None
            else None
        ),
        "closed": (
            {"by": outcome.closed.by, "name": outcome.closed.name, "rule": outcome.closed.rule}
            if outcome.closed is not None
            else None
        ),
        "open": {"reason": outcome.open} if outcome.open is not None else None,
        "raised": {"type": outcome.raised} if outcome.raised is not None else None,
    }


def def_json(record: DefRecord) -> dict[str, Any]:
    return {
        "key": keys.to_json(record.key),
        "kind": record.kind,
        "span": keys.to_json(record.span),
        "accessor": record.accessor,
        "binding": record.binding,
        "is_async": record.is_async,
        "name": record.name,
        "parent": keys.to_json(record.parent),
        "cls": keys.to_json(record.cls) if record.cls is not None else None,
    }


def defs_in_order(index: DefIndex) -> list[DefRecord]:
    """The definitions in the dump's order: by module path, then where they start."""
    return sorted(
        index.records.values(),
        key=lambda one: (one.span.module.path, one.span.line, one.span.col, one.span.end_line, one.span.end_col),
    )
