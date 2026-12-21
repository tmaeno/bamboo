"""Declared constants (switch (2); spec v0.43.4 588393e7, 7.6's Env): what an attribute or a free name reads where a
class -- through its MRO -- or a module assigns it once.  The bind reader's settle Env supplies it through
``Env.value(AttributeKey)``, under a premise a corpus census checks; what the census cannot see is named ASSUMED in
the token.

- :meth:`Declared.key_of` is FlowView's ``attribute_keys`` hand-in, an AttributeKey by what declares the name
  (values.declared_constant's reading):
  - ``Cls.attr``: the class of Cls's MRO whose body assigns *attr* (its DefKey);
  - ``mod.attr``: an imported module (its Module);
  - a free name: its own module, or the module it is imported from -- never a name a function, lambda,
    comprehension or class around the read binds (a closure's, a local's: the auditor's R364 5), nor a base name
    so bound.
  Anything else has no key.
- :meth:`Declared.value` gives the value the declaration assigns once, as Point reads values: today's
  ``_assigned_once`` rule (a literal, a display of literals, or such a name) where the declaring body binds the name
  -- and each name followed -- at that one assignment and nowhere else (no ``for`` / ``with`` target, import, def,
  class, walrus, ``del``, augmented store: R364 3).  A tuple display is a tuple; a list or set display its Shape,
  the items carried for the reader's spelling (Point compares a Shape as a list or a set, never as a tuple: R364 1);
  a dict display a Mapping (spec v0.43.4, :func:`mapping_of`).  It is :class:`~.evaluator.run.Known` with the
  premise's token where the census passes, else NOT_KNOWN.
- The census, over the whole corpus, built once:
  - no store to an attribute of the name anywhere but its declaration: any target form, augmented, ``del``,
    ``setattr`` / ``delattr`` or ``__setattr__`` / ``__delattr__`` (bound or through a class) with the literal name
    (:func:`stored_by_name`, R430 4), a ``self.<name>`` store in a method;
  - for a module name, no ``global <name>``;
  - for a value that can change in place (a list's or set's Shape, a Mapping), every load of the name that may be
    this one reads it without changing it or letting it out (:func:`load_read_only`, a whitelist: R364 4).  A load
    may be this one where it resolves to the declaration (``Cls.name`` through Cls's MRO, a subclass not redeclaring
    it included; ``mod.name``; the free name in its module or imported from it), or where it does not resolve (an
    instance's ``obj.name``, a name in a module with a ``*`` import); a load resolving elsewhere, or a local's, does
    not count.  A load handing the value whole to a name or attribute in a module or class body (a re-export,
    ``enum_x = other.enum_x``) passes where every load of that alias is read-only in turn, one level.
  It counts the forms it cannot see -- ``setattr`` / ``delattr`` with a computed name, ``__setattr__`` /
  ``__delattr__`` with a computed name, a store by name taken as a value (bound to a name, passed on: its calls are
  not seen), ``__dict__``, ``vars(``, ``globals(``, ``exec(``, ``eval(`` -- and names them ASSUMED in every token.
  The census also reads the pin's files the corpus walks past (a package read in part), for their stores only
  (:func:`walked_past`, R438).  Every token ends with what it still does not see, as one premise (R436 1): a store in
  code outside the pin or in a test module, and a load changing a value in place in a walked-past file.

The whitelist (:func:`load_read_only`, shared with panda.settle's local census): from the load up, subscripts and
``.get(k)`` down to settled values, or it ends in a comparison, a test, a ``for`` over it, ``.keys()``, ``.items()``
/ ``.values()`` iterated by a ``for`` whose target is read so in turn (or over settled values, anywhere), an operand
of a binary operation whose new container holds settled values only and whose other operand is surely of a builtin
type (``A + B`` of two declared lists: :meth:`Declared.known_operand`, R365), or as an argument of a reader call -- a
builtin of :data:`READERS` called by its bare name where nothing around the call binds that name, or a callee the
reader hands in, resolved by the import it is called through (:meth:`Declared.reader_call`; R364 2).  Anything else
refuses: an assignment, a return or yield, a display holding it, a store through a subscript, any other call or
method.
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Iterable,
    Mapping,
    NamedTuple,
    Optional,
    Protocol,
    Sequence,
)

from bamboo.codemap.core.evaluator import domains as D
from bamboo.codemap.core.evaluator.run import NOT_KNOWN, Known
from bamboo.codemap.core.keys import AttributeKey, Module

if TYPE_CHECKING:
    from bamboo.codemap.core.calls import Calls

#: How many names a declaration is followed through (``A = B``, ``B = "x"``): today's _CONSTANT_HOPS.
HOPS = 4
#: How many levels of a value's items the whitelist follows through ``for`` targets.
DEPTH_CAP = 4
#: The builtins that read their argument and do not change it (the auditor's R360 (i)).
READERS = frozenset(
    {"list", "tuple", "set", "frozenset", "sorted", "len", "str", "repr", "any", "all", "enumerate", "zip", "iter",
     "min", "max", "sum"}  # fmt: skip
)
_SCALARS = (str, int, float, bool, type(None))
_FUNCTION_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_UNSET: Any = object()
#: How a load of a name resolves (:meth:`Declared.resolve`).
KEYED, ELSEWHERE, UNRESOLVED = "keyed", "elsewhere", "unresolved"


class Declared:
    """Declared constants of one corpus: their keys (FlowView's hand-in) and their values (the settle Env's).

    *readers*: callees beside :data:`READERS` known to read their argument only, each by the module it is imported
    from and its name, with its premise -- the reader's hand-in (panda: the IN-list helper, with the library version
    read)."""

    def __init__(self, calls: Calls, readers: Optional[dict[tuple[str, str], str]] = None) -> None:
        self.calls = calls
        self.readers = dict(readers or {})
        #: per key: the node declaring it (a module's tree or a class) and whether it is a module's
        self._holders: dict[AttributeKey, tuple[ast.AST, bool]] = {}
        self._census: Optional[_Census] = None
        self._star: dict[str, bool] = {}

    # --- the keys ---------------------------------------------------------------------------------------------------

    def key_of(self, module: Module, node: ast.AST) -> Optional[AttributeKey]:
        """The AttributeKey *node* (an attribute, or a free name) reads in *module*, by what declares it; None."""
        how, key = self.resolve(module, node)
        return key if how == KEYED else None

    def resolve(self, module: Module, node: ast.AST) -> tuple[str, Optional[AttributeKey]]:
        """How a load of *node* in *module* resolves: KEYED with its key; ELSEWHERE where it is surely not a declared
        constant's (a local, a closure's, a class or module that does not declare it); UNRESOLVED where it may be any
        (an instance's attribute, a name under a ``*`` import)."""
        types = self.calls.types
        file = module.path
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and shadowed(node.value, node.value.id):
                return UNRESOLVED, None  # a local named as a class or module: what it holds is not read
            held = types.class_named(file, node.value)
            if held is not None:
                for _where, cls in types.mro(*held) or [held]:
                    if _assignments(cls.body, node.attr, False):
                        record = self.calls.index.record_of(cls)
                        if record is None:
                            return UNRESOLVED, None
                        return KEYED, self._keep(AttributeKey(record.key, node.attr), cls, False)
                return ELSEWHERE, None
            target = types.module_named(file, node.value)
            if target is None:
                return UNRESOLVED, None
            key = self._module_key(target, node.attr)
            return (KEYED, key) if key is not None else (ELSEWHERE, None)
        if isinstance(node, ast.Name):
            if shadowed(node, node.id):
                return ELSEWHERE, None
            imported = types.imports(file).get(node.id)
            if imported is not None:
                name, attribute = imported
                key = self._module_key(types.module_file(name), attribute) if attribute else None
                return (KEYED, key) if key is not None else (ELSEWHERE, None)
            key = self._module_key(file, node.id)
            if key is not None:
                return KEYED, key
            return (UNRESOLVED, None) if self._star_import(file) else (ELSEWHERE, None)
        return UNRESOLVED, None

    def _module_key(self, file: Optional[str], name: str) -> Optional[AttributeKey]:
        if file is None:
            return None
        tree = self.calls.types.tree(file)
        module = self.calls.index.module_at(file)
        if tree is None or not isinstance(module, Module) or not _assignments(tree.body, name, True):
            return None
        return self._keep(AttributeKey(module, name), tree, True)

    def _keep(self, key: AttributeKey, holder: ast.AST, module: bool) -> AttributeKey:
        self._holders.setdefault(key, (holder, module))
        return key

    def _star_import(self, file: str) -> bool:
        if file not in self._star:
            tree = self.calls.types.tree(file)
            self._star[file] = tree is not None and any(
                isinstance(node, ast.ImportFrom) and any(one.name == "*" for one in node.names)
                for node in ast.walk(tree)
            )
        return self._star[file]

    # --- the values -------------------------------------------------------------------------------------------------

    def value(self, key: AttributeKey) -> object:
        """The value *key*'s declaration assigns once, Known with the premise's token where the census passes;
        NOT_KNOWN otherwise -- a key this never named, a declaration not one value, a store or a load the census
        refuses."""
        held = self._holders.get(key)
        if held is None:
            return NOT_KNOWN
        holder, module = held
        body: list[ast.stmt] = holder.body  # type: ignore[attr-defined]
        found, aliases, items = _assigned_once(body, key.name, module, 0)
        if found is _UNSET or any(len(bound_in(holder).get(one, ())) != 1 for one in (*aliases, *items)):
            return NOT_KNOWN
        census = self.census()
        mutable = not D.settled(found)
        # an alias (``X = Y``) holds the same object, so a list, set or mapping is changed through any of them; a
        # scalar or a tuple, and an item's name, were read once when the display ran: no later store reaches them
        names = aliases if mutable else [key.name]
        if not all(census.unchanged(AttributeKey(key.owner, one), module, found if mutable else None) for one in names):
            return NOT_KNOWN
        return Known(found, census.token("declared constant", mutable))

    def keys_of(self, key: AttributeKey) -> Optional[tuple[str, ...]]:
        """The keys of the dict display *key*'s declaration assigns once, where every key is a string literal and the
        census finds the dict unchanged: no other store by name, and every load that may be this one read-only, the
        values taken as settled -- a load handing a value on does not change the keys (the attribute stop's names
        rule, core.instancestores; installSC's statusCodeMap, whose values are objects :meth:`value` does not read).
        None otherwise."""
        held = self._holders.get(key)
        if held is None:
            return None
        holder, module = held
        values = _assignments(holder.body, key.name, module)  # type: ignore[attr-defined]
        if len(values) != 1 or not isinstance(values[0], ast.Dict) or len(bound_in(holder).get(key.name, ())) != 1:
            return None
        spelled = values[0].keys
        if not all(isinstance(one, ast.Constant) and isinstance(one.value, str) for one in spelled):
            return None
        keys = tuple(dict.fromkeys(one.value for one in spelled))  # type: ignore[union-attr]
        if not self.census().unchanged(key, module, D.Mapping(tuple((one, None) for one in keys))):
            return None
        return keys

    def census(self) -> _Census:
        if self._census is None:
            self._census = _Census(self)
        return self._census

    # --- the reader calls -------------------------------------------------------------------------------------------

    def reader_call(self, call: ast.Call) -> bool:
        """Whether *call* reads its arguments only: a builtin of READERS by its bare name, nothing around the call
        binding that name (a module-level ``def sorted`` or a parameter ``list`` would); or a handed-in reader,
        through the import it is called by (a corpus def of the same name elsewhere is not it)."""
        file = self.calls.types.file_of(call)
        if file is None:
            return False
        func = call.func
        if isinstance(func, ast.Name):
            if shadowed(func, func.id) or func.id in bound_in(_root(call)):
                imported = self.calls.types.imports(file).get(func.id)
                return imported is not None and imported in self.readers
            return func.id in READERS
        if isinstance(func, ast.Attribute) and not (
            isinstance(func.value, ast.Name) and shadowed(func.value, func.value.id)
        ):
            target = self.calls.types.module_named(file, func.value)
            return target is not None and any(
                func.attr == name and target == self.calls.types.module_file(module) for module, name in self.readers
            )
        return False

    def known_operand(self, node: ast.expr) -> bool:
        """Whether *node* is surely of a builtin type, so ``x + node`` / ``node + x`` runs only builtin dunders: a
        literal, a display, an f-string; a binary operation of two such; or a declared constant (an attribute or a
        free name keyed to its declaration) whose one binding assigns a literal or a display of literals, with no other
        store by name and no ``global`` -- its type stays the declared one whatever happens to its contents (its loads
        need not be read-only for that, so asking it reads no other constant's census)."""
        if isinstance(node, (ast.Constant, ast.List, ast.Tuple, ast.Set, ast.Dict, ast.JoinedStr)):
            return True
        if isinstance(node, ast.BinOp):
            return self.known_operand(node.left) and self.known_operand(node.right)
        if not isinstance(node, (ast.Name, ast.Attribute)):
            return False
        file = self.calls.types.file_of(node)
        module = self.calls.index.module_at(file) if file is not None else None
        if not isinstance(module, Module):
            return False
        how, key = self.resolve(module, node)
        held = self._holders.get(key) if how == KEYED and key is not None else None
        if held is None or key is None:
            return False
        holder, in_module = held
        found, aliases, items = _assigned_once(holder.body, key.name, in_module, 0)  # type: ignore[attr-defined]
        if found is _UNSET or any(len(bound_in(holder).get(one, ())) != 1 for one in (*aliases, *items)):
            return False
        census = self.census()
        return all(census.unchanged(AttributeKey(key.owner, one), in_module, None) for one in aliases)


def _root(node: ast.AST) -> ast.AST:
    while getattr(node, "parent", None) is not None:
        node = node.parent  # type: ignore[attr-defined]
    return node


# --- scopes ---------------------------------------------------------------------------------------------------------

_BOUND = "_bamboo_bound_in"  # the node's own attribute holding its bound_in, read once per scope node


def bound_in(scope: ast.AST) -> dict[str, list[ast.AST]]:
    """Every name *scope* (a module, a class, a function, a lambda, a comprehension) binds in its own body, with the
    nodes binding it: parameters, any store or ``del`` target, a def or class, an import, an ``except`` name, a match
    capture, a walrus (one inside a comprehension binds here), ``global`` / ``nonlocal``.  A nested scope's own body
    is its own."""
    held: Optional[dict[str, list[ast.AST]]] = getattr(scope, _BOUND, None)
    if held is not None:
        return held
    found: dict[str, list[ast.AST]] = {}

    def add(name: str, node: ast.AST) -> None:
        found.setdefault(name, []).append(node)

    stack: list[ast.AST] = []
    if isinstance(scope, _FUNCTION_SCOPES):
        args = scope.args
        for one in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg):
            if one is not None:
                add(one.arg, one)
        stack.extend(scope.body if isinstance(scope.body, list) else [scope.body])
    elif isinstance(scope, _COMPREHENSIONS):
        for generator in scope.generators:
            stack.append(generator.target)
            stack.extend(generator.ifs)
        stack.extend([scope.key, scope.value] if isinstance(scope, ast.DictComp) else [scope.elt])
    else:
        stack.extend(getattr(scope, "body", []))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            add(node.name, node)
            continue
        if isinstance(node, ast.Lambda):
            continue
        if isinstance(node, _COMPREHENSIONS):
            for inner in ast.walk(node):
                if isinstance(inner, ast.NamedExpr) and isinstance(inner.target, ast.Name):
                    add(inner.target.id, inner)
            stack.append(node.generators[0].iter)  # the first iterable runs here
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            add(node.id, node)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name != "*":
                    add(alias.asname or alias.name.split(".")[0], node)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            add(node.name, node)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            add(node.name, node)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            add(node.rest, node)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for name in node.names:
                add(name, node)
        stack.extend(ast.iter_child_nodes(node))
    setattr(scope, _BOUND, found)
    return found


def shadowed(node: ast.AST, name: str) -> bool:
    """Whether a function, lambda or comprehension around *node* binds *name* (a local, a closure's), or the class
    whose body *node* sits in directly does; False where the nearest such binding is a ``global``, or none is."""
    current = getattr(node, "parent", None)
    in_function = False
    while current is not None and not isinstance(current, ast.Module):
        if isinstance(current, (*_FUNCTION_SCOPES, *_COMPREHENSIONS)):
            sites = bound_in(current).get(name, ())
            if any(isinstance(one, ast.Global) for one in sites):
                return False
            if sites:
                return True
            in_function = True
        elif isinstance(current, ast.ClassDef) and not in_function:
            if bound_in(current).get(name):
                return True
            in_function = True  # an enclosing class's body is not seen from inside this one
        current = getattr(current, "parent", None)
    return False


# --- the declaration ------------------------------------------------------------------------------------------------


def _assignments(body: list[ast.stmt], name: str, module: bool) -> list[ast.expr]:
    """The values *name* is assigned in *body* (a class's, or a module's top level and under its ``if`` / ``try`` /
    ``with``): today's _assigned_once statements."""
    from bamboo.codemap.core.calls import _module_statements

    statements = list(_module_statements(body)) if module else body
    return [
        node.value
        for node in statements
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        and node.value is not None
        and any(
            isinstance(target, ast.Name) and target.id == name
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        )
    ]


def _assigned_once(body: list[ast.stmt], name: str, module: bool, hops: int) -> tuple[Any, list[str], list[str]]:
    """The value *name* is assigned once in *body*, as Point reads it, or _UNSET; the names holding that same object
    (*name* and the names it was assigned from); and the names an item of a display was read from."""
    values = _assignments(body, name, module)
    if len(values) != 1 or hops > HOPS:
        return _UNSET, [name], []
    found, aliases, items = _literal(values[0], body, module, hops)
    return found, [name, *aliases], items


def _literal(value: ast.expr, body: list[ast.stmt], module: bool, hops: int) -> tuple[Any, list[str], list[str]]:
    if isinstance(value, ast.Constant):
        return (value.value if isinstance(value.value, _SCALARS) else _UNSET), [], []
    if isinstance(value, ast.Name):
        return _assigned_once(body, value.id, module, hops + 1)
    if isinstance(value, (ast.List, ast.Tuple, ast.Set)):
        items: list[object] = []
        names: list[str] = []
        for element in value.elts:
            if isinstance(element, ast.Starred):
                return _UNSET, [], []
            one, aliases, inner = _literal(element, body, module, hops)
            if not isinstance(one, _SCALARS):
                return _UNSET, [], []
            items.append(one)
            names.extend((*aliases, *inner))
        return _display(value, items), [], names
    if isinstance(value, ast.Dict):
        found = mapping_of(value)
        return (_UNSET if found is None else found), [], []
    return _UNSET, [], []


def _display(node: ast.expr, items: list[object]) -> object:
    """A display of literal items as Point reads it: a tuple a tuple; a list or a set its Shape, the items carried."""
    if isinstance(node, ast.Tuple):
        return tuple(items)
    if isinstance(node, ast.Set):
        kept: list[object] = []
        for one in items:  # Python's set keeps the first of equal items (1 and True are one)
            if not any(hash(one) == hash(other) and one == other for other in kept):
                kept.append(one)
        return D.Shape("set", len(kept), tuple(kept))
    return D.Shape("list", len(items), tuple(items))


def mapping_of(node: ast.Dict) -> Optional[D.Mapping]:
    """A dict display of literals as a Mapping (spec v0.43.4): keys str, numbers, bool, None; values such literals,
    tuples of them, a list of them as its Shape (items carried), or a nested display of the same; None for anything
    else (a ``**`` spread, a name, two equal keys)."""
    pairs: list[tuple[object, object]] = []
    for key, value in zip(node.keys, node.values, strict=True):
        if not (isinstance(key, ast.Constant) and isinstance(key.value, D.MAPPING_KEYS)):
            return None
        held = _held(value)
        if held is _UNSET:
            return None
        pairs.append((key.value, held))
    return D.mapping(pairs)


def _held(value: ast.expr) -> Any:
    """A Mapping's value written as a literal, or _UNSET."""
    if isinstance(value, ast.Constant):
        return value.value if isinstance(value.value, D.MAPPING_KEYS) else _UNSET
    if isinstance(value, ast.Dict):
        found = mapping_of(value)
        return _UNSET if found is None else found
    if isinstance(value, (ast.Tuple, ast.List)):
        items = [_held(one) for one in value.elts]
        if any(one is _UNSET or not isinstance(one, D.MAPPING_KEYS) for one in items):
            return _UNSET
        return _display(value, items)
    return _UNSET


# --- the whitelist --------------------------------------------------------------------------------------------------

class Hooks(Protocol):
    """What the whitelist asks its reader (:class:`Declared` answers both)."""

    def reader_call(self, call: ast.Call) -> bool:
        """Whether *call* reads its arguments only."""

    def known_operand(self, node: ast.expr) -> bool:
        """Whether *node*'s type is known to be a builtin's, so a binary operation with it runs no corpus dunder."""


#: The census's re-export rule: (the target name, the module or class body holding the statement, the values) ->
#: whether every load of the alias is read-only.
Reexport = Callable[[str, ast.AST, Sequence[object]], bool]


def mutable(found: Sequence[object]) -> bool:
    """Whether one of *found* can change in place: anything not settled (a Shape, a Mapping)."""
    return any(not D.settled(one) for one in found)


def loads_read_only(scope: ast.AST, name: str, found: Sequence[object], hooks: Hooks, depth: int = 0) -> bool:
    """Whether every load of *name* in *scope* (nested scopes too, any binding of the name), holding one of *found*,
    is read-only (:func:`load_read_only`); a ``global`` / ``nonlocal`` of the name refuses."""
    if not mutable(found):
        return True
    if depth > DEPTH_CAP:
        return False
    for node in ast.walk(scope):
        if isinstance(node, (ast.Global, ast.Nonlocal)) and name in node.names:
            return False
        if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Load):
            if not load_read_only(node, found, hooks, None, depth):
                return False
    return True


def load_read_only(
    node: ast.AST, found: Sequence[object], hooks: Hooks, reexport: Optional[Reexport] = None,
    depth: int = 0,
) -> bool:  # fmt: skip
    """Whether the load *node*, holding one of *found*, reads it without changing it or letting it out (the
    module's whitelist)."""
    at, held = node, list(found)
    while mutable(held):
        parent = getattr(at, "parent", None)
        if isinstance(parent, ast.Subscript) and parent.value is at:
            if not isinstance(parent.ctx, ast.Load):
                return False
            held, at = _step(held, parent.slice), parent
            continue
        if isinstance(parent, ast.Attribute) and parent.value is at:
            call = getattr(parent, "parent", None)
            if not (isinstance(call, ast.Call) and call.func is parent and not call.keywords):
                return False
            if not all(isinstance(one, D.Mapping) for one in held):
                return False
            if parent.attr == "keys" and not call.args:
                return True
            if parent.attr == "get" and len(call.args) == 1:
                held, at = [*_step(held, call.args[0]), None], call
                continue
            if parent.attr in ("items", "values") and not call.args:
                # a view changes no mapping: it can only hand out a value that itself can change, so it is read-only
                # where every value is settled, or where it is compared (``v in m.values()``) or iterated read-only
                inner = [value for one in held if isinstance(one, D.Mapping) for value in one.values()]
                if not mutable(inner) or isinstance(getattr(call, "parent", None), ast.Compare):
                    return True
                return _iterated(call, parent.attr, held, hooks, depth)
            return False
        if isinstance(parent, ast.Compare):
            return True
        if isinstance(parent, ast.BinOp) and not mutable(_contents(held)):
            # a new list, set or mapping (``A + B``, ``m | n``) of settled values -- where the other operand's type is
            # a builtin's: else Python hands this value to that operand's own (reflected) dunder, which may change it
            # (the auditor's R365 probe)
            other = parent.right if parent.left is at else parent.left
            return hooks.known_operand(other)
        if isinstance(parent, (ast.If, ast.While, ast.IfExp, ast.Assert)) and parent.test is at:
            return True
        if isinstance(parent, ast.Call) and at in parent.args:
            return hooks.reader_call(parent)  # a Mapping's keys and a Shape's items are literals
        if isinstance(parent, (ast.For, ast.AsyncFor, ast.comprehension)) and parent.iter is at:
            return True  # a Mapping iterates its keys, a Shape its literal items
        if reexport is not None and at is node and _reexported(parent, at):
            target = parent.targets[0] if isinstance(parent, ast.Assign) else parent.target  # type: ignore[union-attr]
            assert isinstance(target, ast.Name)
            return reexport(target.id, parent.parent, held)  # type: ignore[union-attr]
        return False
    return True


def _contents(found: Sequence[object]) -> list[object]:
    """What a new container built from *found* holds: a Mapping's values; a Shape's items, literals here (a declared
    display's or a Mapping's list -- the Shapes this module makes)."""
    held: list[object] = []
    for one in found:
        if isinstance(one, D.Mapping):
            held.extend(one.values())
        elif isinstance(one, D.Shape):
            held.extend(one.items if one.items is not None else [D.UNKNOWN])
        else:
            held.append(one)
    return held


def _reexported(statement: object, value: ast.AST) -> bool:
    """Whether *statement* hands *value* whole to one name in a module's or a class's body."""
    if isinstance(statement, ast.Assign):
        targets = statement.targets
    elif isinstance(statement, ast.AnnAssign):
        targets = [statement.target]
    else:
        return False
    holder = getattr(statement, "parent", None)
    return (
        statement.value is value
        and len(targets) == 1
        and isinstance(targets[0], ast.Name)
        and isinstance(holder, (ast.Module, ast.ClassDef))
    )


def _step(found: Sequence[object], key: ast.expr) -> list[object]:
    """The values one subscript down: a decided key's value (None where the key is missing), else every value; a
    Shape's item is a literal."""
    decided = key.value if isinstance(key, ast.Constant) and isinstance(key.value, D.MAPPING_KEYS) else _UNSET
    stepped: list[object] = []
    for one in found:
        if not isinstance(one, D.Mapping):
            stepped.append(None)
        elif decided is _UNSET:
            stepped.extend(one.values())
        else:
            got = one.get(decided)
            stepped.append(None if got is D.UNKNOWN else got)
    return stepped


def _iterated(call: ast.Call, attr: str, held: Sequence[object], hooks: Hooks, depth: int) -> bool:
    loop = getattr(call, "parent", None)
    if not (isinstance(loop, (ast.For, ast.AsyncFor, ast.comprehension)) and loop.iter is call):
        return False
    inner = [value for one in held if isinstance(one, D.Mapping) for value in one.values()]
    if not mutable(inner):
        return True
    target = loop.target
    if attr == "items":
        if not (isinstance(target, ast.Tuple) and len(target.elts) == 2):
            return False
        target = target.elts[1]
    scope = getattr(loop, "parent", None)
    while scope is not None and not isinstance(scope, (*_FUNCTION_SCOPES, ast.Module)):
        scope = getattr(scope, "parent", None)
    return (
        isinstance(target, ast.Name)
        and scope is not None
        and loads_read_only(scope, target.id, inner, hooks, depth + 1)
    )


# --- the census -----------------------------------------------------------------------------------------------------


class _Census:
    """The corpus read once: attribute stores and ``global`` names by name, every load of a name some module or class
    body assigns (kept by name with its module and node, resolved only for the names asked), and the forms unseen."""

    def __init__(self, declared: Declared) -> None:
        from bamboo.codemap.core.calls import _module_statements

        self.declared = declared
        self.stored: Counter[str] = Counter()
        self.globals: Counter[str] = Counter()
        self.loads: dict[str, list[tuple[Module, ast.AST]]] = {}
        self.unseen: Counter[str] = Counter()
        self._refused: dict[tuple[str, object], int] = {}
        self._called: set[int] = set()  # the funcs of the stores by name met so far (R430 4)
        trees = declared.calls.index.trees
        #: The pin's files the corpus walks past, read for their stores only (R438): their loads are not resolved.
        self.walked = walked_past(declared.calls.types)
        self.forwards = forwarders([*trees.values(), *(tree for _module, tree in self.walked)])
        names: set[str] = set()
        for tree in trees.values():
            for holder in (tree, *(one for one in ast.walk(tree) if isinstance(one, ast.ClassDef))):
                body = holder.body  # type: ignore[attr-defined]
                for node in _module_statements(body) if holder is tree else body:
                    if isinstance(node, (ast.Assign, ast.AnnAssign)):
                        for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                            if isinstance(target, ast.Name):
                                names.add(target.id)
        self._names = names
        for module, tree in trees.items():
            for node in ast.walk(tree):
                self._read(module, node)
        for _module, tree in self.walked:
            for node in ast.walk(tree):
                self._read_stores(node)

    def _read(self, module: Module, node: ast.AST) -> None:
        if isinstance(node, ast.Global):
            self.globals.update(node.names)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in self._names:
            self.loads.setdefault(node.id, []).append((module, node))
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) and node.attr in self._names:
            self.loads.setdefault(node.attr, []).append((module, node))
        self._read_stores(node)

    def _read_stores(self, node: ast.AST) -> None:
        """The stores *node* makes, every form, and the forms unseen -- all a walked-past file is read for (R438)."""
        for target in _stored(node):
            if isinstance(target, ast.Attribute):
                self.stored[target.attr] += 1
        if isinstance(node, ast.Attribute) and node.attr == "__dict__":
            self.unseen["__dict__"] += 1
        # A store by name loaded but not called there -- bound to a name, passed on -- runs where the census does not
        # see it.  ast.walk reaches a call before its func, so the funcs called are known by then.
        taken = (isinstance(node, ast.Name) and node.id in STORES_BY_NAME) or (
            isinstance(node, ast.Attribute) and node.attr in (*STORES_BY_NAME, *DUNDER_STORES_BY_NAME)
        )
        if taken and isinstance(getattr(node, "ctx", None), ast.Load) and id(node) not in self._called:
            self.unseen[TAKEN_AS_VALUE] += 1
        if not isinstance(node, ast.Call):
            return
        func = node.func
        called = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
        placed = stored_by_name(node, self.forwards)
        if placed is not None:
            self._called.add(id(func))
            if isinstance(placed.name, ast.Constant) and isinstance(placed.name.value, str):
                self.stored[placed.name.value] += 1
            else:
                self.unseen[COMPUTED[placed.kind]] += 1
        if called in ("vars", "globals", "exec", "eval"):
            self.unseen[f"{called}("] += 1

    def refused(self, key: AttributeKey, found: Sequence[object], reexport: bool = True) -> int:
        """The loads of *key*'s name that may be *key*'s -- resolving to its owner, or not resolving -- and are not
        read-only (a re-export passing where its alias's loads are read-only, one level)."""
        cached = self._refused.get((key.name, key.owner)) if reexport else None
        if cached is not None:
            return cached
        declared = self.declared
        count = 0
        for module, node in self.loads.get(key.name, ()):
            how, resolved = declared.resolve(module, node)
            if how == ELSEWHERE or (how == KEYED and resolved is not None and resolved.owner != key.owner):
                continue

            def alias(name: str, holder: ast.AST, held: Sequence[object], module: Module = module) -> bool:
                if isinstance(holder, ast.Module):
                    owner: object = module
                else:
                    record = declared.calls.index.record_of(holder)
                    if record is None:
                        return False
                    owner = record.key
                return self.refused(AttributeKey(owner, name), held, reexport=False) == 0  # type: ignore[arg-type]

            if not load_read_only(node, found, declared, alias if reexport else None):
                count += 1
        if reexport:
            self._refused[(key.name, key.owner)] = count
        return count

    def unchanged(self, key: AttributeKey, module: bool, found: Optional[object]) -> bool:
        """Whether the census finds no store to *key*'s name but its declaration, no ``global`` for a module name,
        and -- for a value that can change in place (*found*) -- no load of it that is not read-only."""
        if self.stored[key.name] or (module and self.globals[key.name]):
            return False
        return found is None or self.refused(key, [found]) == 0

    def token(self, premise: str, mutable: bool = False) -> str:
        unseen = ", ".join(f"{kind} {count}" for kind, count in sorted(self.unseen.items()))
        read_only = ""
        if mutable:
            readers = sorted(self.declared.readers.items())
            handed = "; ".join(f"{module}.{name} {why}" for (module, name), why in readers)
            read_only = f"; every load read-only: builtins{'; ' + handed if handed else ''}"
        return f"{premise} (census: no other store by name{read_only}; ASSUMED: {unseen or 'none'}; {self.boundary()})"

    def boundary(self) -> str:
        """The census's boundary, one premise in every token (R436 1, R438 1): what it still does not see -- a store,
        of any form, in code outside the pin or in a test module (walked past: not run in the deployment, with the
        test code that does run named by :data:`~bamboo.codemap.core.callfacts.TEST_CODE_RUN`); and,
        in the pin's files the corpus walks past (:func:`~bamboo.codemap.core.calls.left_out`: the packages of this
        corpus read in part), a load changing a value in place, since their loads are not resolved -- their stores are
        read (:func:`walked_past`)."""
        from bamboo.codemap.core.callfacts import PACKAGE_FILES, TEST_CODE_RUN

        roots = set(self.declared.calls.types.roots)
        parts = sorted(set(PACKAGE_FILES) & roots)
        walked = f" (read in part: {', '.join(parts)})" if parts else ""
        notes = "".join(f"; {TEST_CODE_RUN[package]}" for package in sorted(set(TEST_CODE_RUN) & roots))
        return (
            f"{BOUNDARY_PREMISE} code outside the pin, and test modules (not run in the deployment{notes}); no load "
            f"changing a value in place in the pin's files the corpus walks past{walked}, whose stores are read"
        )


#: The calls that store or delete an attribute by name (R430 4): the builtins, ``(object, name[, value])``, and the
#: dunders with the arity they take bound -- ``obj.__setattr__(name, value)`` -- one less than through a class --
#: ``object.__setattr__(obj, name, value)``.
STORES_BY_NAME = ("setattr", "delattr")
DUNDER_STORES_BY_NAME = {"__setattr__": 2, "__delattr__": 1}
#: The census's unseen forms of a store by name, named in every token (ASSUMED, spec v0.43.3), by the form's kind.
COMPUTED = {
    "builtin": "setattr / delattr with a computed name",
    "dunder": "__setattr__ / __delattr__ with a computed name",
    "forwarder": "a store by name through a forwarder with a computed name",
}
TAKEN_AS_VALUE = "a store by name taken as a value"
#: The census's boundary, the head of the premise every token ends with (:meth:`_Census.boundary`, R436 1).
BOUNDARY_PREMISE = "no store, of any form, in a file the census does not read:"


def rebinds_nonlocal(scope: ast.AST, name: str) -> bool:
    """Whether *scope* declares *name* ``nonlocal`` and binds it in its own body (a store, a ``del``, an augmented,
    ``for``, ``with`` or walrus target, an import-as, an except-as: anything :func:`bound_in` counts besides the
    declaration) -- a nested store of an enclosing function's variable.  A declaration that only reads binds nothing
    (R621 1).  The one reading the flow view's scope stop (b) and the census :func:`nested_nonlocal_stores` share."""
    held = bound_in(scope).get(name, ())
    return any(isinstance(one, ast.Nonlocal) for one in held) and any(not isinstance(one, ast.Nonlocal) for one in held)


#: The census nested-nonlocal-stores' one form (M1 step 5a-3; R622).
NONLOCAL_STORE = "nonlocal store"
NONLOCAL_STORE_FORMS = (NONLOCAL_STORE,)


def nested_nonlocal_stores(trees: Iterable[tuple[Module, ast.Module]]) -> list[tuple[Module, int, str]]:
    """The census nested-nonlocal-stores (M1 step 5a-3; R622): each ``nonlocal`` declaration, as (module, line, form),
    of a name its function also stores to (:func:`rebinds_nonlocal`) -- a write of an enclosing function's variable
    that runs at each call of the nested function, not at its line.  The readers of pathcond's ``nested`` bindings
    place a binding by its site, so they rest on this census being empty: the build refuses where it is not."""
    found: list[tuple[Module, int, str]] = []
    for module, tree in trees:
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for name, held in bound_in(node).items():
                if rebinds_nonlocal(node, name):
                    found.extend((module, one.lineno, NONLOCAL_STORE) for one in held if isinstance(one, ast.Nonlocal))
    return sorted(set(found), key=lambda one: (one[0].path, one[1]))


def walked_past(types: Any) -> list[tuple[Module, ast.Module]]:
    """The pin's files the corpus walks past (:func:`~bamboo.codemap.core.calls.left_out`: a package the corpus reads
    in part), test modules left out as the corpus leaves them, each as (Module, tree): the census reads their stores
    (R438).  The build's index holds none of them, so their loads resolve nowhere, and mypy gives them no types."""
    from bamboo.codemap.core.calls import is_test_module, left_out, parsed

    found: list[tuple[Module, ast.Module]] = []
    for package, root in sorted(types.roots.items()):
        for path in sorted(Path(root).rglob("*.py")):
            rel = f"{package}/{path.relative_to(root).as_posix()}"
            if left_out(rel) and not is_test_module(rel):
                held = parsed(path)
                if held is not None:
                    found.append((Module(types.corpus_of(rel), rel), held[1]))
    return found


class Forwarder(NamedTuple):
    """A function that stores by name with one of its own parameters as the name (SpecBase's ``_orig_setattr(self,
    name, value)`` running ``super().__setattr__(name, value)``): the parameter's position and name, whether the
    function is a method, which a bound call hands one argument less, and its positional parameters' count."""

    position: int
    parameter: str
    method: bool
    arity: int


class StoreByName(NamedTuple):
    """A call that stores or deletes an attribute by name: its form's kind (builtin, dunder, forwarder), its receiver
    and its name argument -- None where the arguments do not place them."""

    kind: str
    receiver: Optional[ast.expr]
    name: Optional[ast.expr]


#: A forwarder name two functions forward under in different ways (R436 4): its calls give a name not known.
AMBIGUOUS = Forwarder(-1, "", False, -1)


def forwarders(trees: Iterable[ast.AST]) -> dict[str, Forwarder]:
    """The forwarders in *trees*, by the function's name (R430 4).  Read one hop: a function forwarding to a forwarder
    is not one itself -- its call is counted where it is, with a computed name, ASSUMED.  By name, so a call of another
    function of the same name counts too, as a store.  Two forwarders of one name that disagree (position, parameter,
    method or arity) make the name :data:`AMBIGUOUS`: its calls give a store whose name is not known, named ASSUMED,
    never one read at the other's position (R436 4).  A dunder is no forwarder: the language runs it (ConBridge's
    ``__getattribute__`` storing a method by the name read), and a call of it by name runs another class's
    (``object.__getattribute__(self, "x")``); the store inside it is counted where it is."""
    found: dict[str, Forwarder] = {}
    for tree in trees:
        methods = {
            id(one)
            for holder in ast.walk(tree)
            if isinstance(holder, ast.ClassDef)
            for one in holder.body
            if isinstance(one, (ast.FunctionDef, ast.AsyncFunctionDef))
            and not any(isinstance(d, ast.Name) and d.id == "staticmethod" for d in one.decorator_list)
        }
        for func in ast.walk(tree):
            if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)) or (
                func.name.startswith("__") and func.name.endswith("__")
            ):
                continue
            parameters = [one.arg for one in (*func.args.posonlyargs, *func.args.args)]
            for call in ast.walk(func):
                placed = stored_by_name(call) if isinstance(call, ast.Call) else None
                if placed is not None and isinstance(placed.name, ast.Name) and placed.name.id in parameters:
                    position = parameters.index(placed.name.id)
                    one = Forwarder(position, placed.name.id, id(func) in methods, len(parameters))
                    found[func.name] = one if found.get(func.name, one) == one else AMBIGUOUS
                    break
    return found


def stored_by_name(node: ast.Call, forwards: Optional[Mapping[str, Forwarder]] = None) -> Optional[StoreByName]:
    """For a call that stores or deletes an attribute by name, its form, receiver and name argument; None for any
    other call.

    ``setattr`` / ``delattr`` (a name, or an attribute such as ``builtins.setattr``) take ``(object, name[, value])``.
    ``__setattr__`` / ``__delattr__`` take ``(name[, value])`` bound (``obj.__setattr__``, ``super().__setattr__``) and
    ``(object, name[, value])`` through a class (``object.__setattr__``, ``type(obj).__delattr__``).  A call of one of
    *forwards* (:func:`forwarders`) hands the name at the forwarder's parameter -- one place less through a bound
    method, ``obj._orig_setattr("x", v)``, told from a call through the class by handing fewer arguments than the
    method's positional parameters -- or by keyword; its receiver is the bound call's object.  Arguments that place no
    name -- a starred argument, another arity -- give a store by name whose name is not known."""
    func = node.func
    called = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
    starred = any(isinstance(one, ast.Starred) for one in node.args)
    if called in STORES_BY_NAME:
        if len(node.args) >= 2 and not starred:
            return StoreByName("builtin", node.args[0], node.args[1])
        return StoreByName("builtin", None, None)
    if isinstance(func, ast.Attribute) and called in DUNDER_STORES_BY_NAME:
        bound = DUNDER_STORES_BY_NAME[called]
        if not starred and len(node.args) == bound:
            return StoreByName("dunder", func.value, node.args[0])
        if not starred and len(node.args) == bound + 1:
            return StoreByName("dunder", node.args[0], node.args[1])
        return StoreByName("dunder", None, None)
    forward = forwards.get(called) if forwards and called is not None else None
    if forward is None:
        return None
    if forward == AMBIGUOUS:
        return StoreByName("forwarder", None, None)
    bound_call = forward.method and isinstance(func, ast.Attribute) and len(node.args) < forward.arity
    position = forward.position - 1 if bound_call else forward.position
    through_class = forward.method and isinstance(func, ast.Attribute) and not bound_call and bool(node.args)
    if isinstance(func, ast.Attribute) and bound_call:
        receiver: Optional[ast.expr] = func.value
    else:
        receiver = node.args[0] if through_class and not starred else None
    by_keyword = [one.value for one in node.keywords if one.arg == forward.parameter]
    if by_keyword:
        return StoreByName("forwarder", receiver, by_keyword[0])
    if not starred and 0 <= position < len(node.args):
        return StoreByName("forwarder", receiver, node.args[position])
    return StoreByName("forwarder", receiver, None)


def _stored(node: ast.AST) -> list[ast.expr]:
    """The targets *node* stores to or deletes, unpacked."""
    if isinstance(node, ast.Assign):
        targets = list(node.targets)
    elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
        targets = [node.target]
    elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
        targets = [node.target]
    elif isinstance(node, (ast.With, ast.AsyncWith)):
        targets = [item.optional_vars for item in node.items if item.optional_vars is not None]
    elif isinstance(node, ast.Delete):
        targets = list(node.targets)
    elif isinstance(node, ast.NamedExpr):
        targets = [node.target]
    else:
        return []
    found: list[ast.expr] = []
    while targets:
        one = targets.pop()
        if isinstance(one, (ast.Tuple, ast.List)):
            targets.extend(one.elts)
        elif isinstance(one, ast.Starred):
            targets.append(one.value)
        else:
            found.append(one)
    return found
