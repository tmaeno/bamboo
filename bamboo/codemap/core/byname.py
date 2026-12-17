"""Methods a corpus call reaches by a name computed at run time (R864 2, R865, R868, R870, R884):
``getattr(x, n)(...)``, or a local assigned from such a getattr and called (every getattr assigned to the name,
R884 1), with *n* not a constant.  callers_of lists no call that spells such a method's name, so each method the
call may reach gets ``implicit:called by name at <path>:<line>, ...`` (its own kind: a corpus caller whose arguments
ORIGIN can read; the sites listed, sorted), handed in through :attr:`bamboo.codemap.core.view.Sites.unnamed`.

*x*'s classes, a superset:

- ``self`` / ``cls`` (an instance method's or a classmethod's first parameter, never a staticmethod's): the enclosing
  class and the classes below it, by base names;
- a local every binding of which in its function calls a corpus class's name: every class of those names; one every
  binding of which calls a name its module imports from outside the corpus: an outside object, no corpus method;
- a module-level name imported ``from X import y`` from a package outside the corpus: an outside object;
- otherwise the build's reading of *x*'s type (*receivers*): its corpus classes and the classes below them (the
  resolver's "declared type and its subclasses"); an outside class reaches no corpus method;
- none of these (no type read): every method of every corpus class, and the site is named among the unresolved,
  which the build warns of (fail-closed).

The methods of each class and of its bases (by name).  A receiver that is a module -- ``import X``'s name, ``from X
import y`` where ``X.y`` is a corpus module or package, a local bound from ``__import__`` / ``import_module`` /
``sys.modules[...]``, or a non-constant getattr on such a name -- is no method receiver: its called value is a
module attribute (a class, which the dynamic-lookup stop covers, or a request dispatch's definition,
panda.dispatch); its sites are listed apart and never reach the fallback.  A site inside an *exempt* definition (a
forwarder's far end, whose command is a call its near end spells; a request dispatch the build stops otherwise) is
listed apart too, and so is a ``__getattr__`` / ``__getattribute__`` looking up its own *name* parameter unchanged:
it forwards an attribute access, so the caller spelled the name (placed by the resolver's forwarding rules, else a
``missed:`` stop).

Named limits and premises (R884 2 e - g; counts on pins s / j at R884):

- Read: function bodies only -- module-level code (2: mcp_main.py 42, a module receiver handed to create_tool, not
  called here; jedi_config.py's, not called), class bodies (0) and lambda bodies (0) are not.
- Premise (the outside rule): an outside callable's result, or an outside module's name, is no corpus object.  False
  for a from-imported ``deepcopy`` or ``pickle.loads`` of a corpus object; today its 4 sites are iDDS's
  ``iDDS_ClientManager`` / ``iDDS_Client`` constructors (idds_api 92 / 177, UserIF 130 / 210).
- Premise (the module rule): a non-constant getattr on a module is a module or a class; today's 2 such sites build a
  class (``cls(...)``), under the dynamic-lookup stop.
- A module-level import name rebound in a function by ``global x; x = ...``, or by another module's ``mod.x = ...``
  store, is still read as a module or an outside name (R887 3; 0 / 0 on the pins).
- Forms: only ``getattr(x, n)`` is read.  ``x.__getattribute__(n)`` / ``object.__getattribute__(x, n)`` (16 on s,
  each inside a ``__getattribute__`` forwarding its own parameter, or with a constant name), ``vars(x)[n]`` /
  ``x.__dict__[n]`` (4 on s, data reads), ``operator.methodcaller`` / ``attrgetter`` (0) and ``inspect.getmembers``
  (2: extract_allowed_methods, pinned by panda.dispatch; a tarfile's) are not.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Callable, Collection, Optional, Sequence

from bamboo.codemap.core.corpus import KEY_ATTRIBUTE, DefIndex, base_name
from bamboo.codemap.core.keys import DefKey, Module

CALLED_BY_NAME = "implicit:called by name at"
_IMPORTS = frozenset({"__import__", "import_module"})
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)

#: The classes the value of an expression is an instance (or the class object) of, as the build reads its type:
#: corpus classes; ``()`` where it is of outside classes only; None where no type is read.
Receivers = Callable[[Module, ast.expr], Optional[Sequence[DefKey]]]


@dataclass
class ByName:
    """What :func:`called_by_name` read: the stops by method, and the sites by how they were taken."""

    stops: dict[DefKey, str] = field(default_factory=dict)
    sites: list[str] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    modules: list[str] = field(default_factory=list)
    exempt: list[str] = field(default_factory=list)
    outside: list[str] = field(default_factory=list)
    forwarding: list[str] = field(default_factory=list)


def _site(module: Module, line: int) -> str:
    return f"{module.path}:{line}"


def _order(one: str) -> tuple[str, int]:
    path, _, line = one.rpartition(":")
    return path, int(line)


def _callee(node: ast.Call) -> Optional[str]:
    func = node.func
    return func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None


def _module_path(dotted: str, paths: set[str]) -> bool:
    base = dotted.replace(".", "/")
    return f"{base}.py" in paths or f"{base}/__init__.py" in paths


_MODULE, _OUTSIDE = "module", "outside"


def _import_kind(node: ast.Import | ast.ImportFrom, alias: ast.alias, paths: set[str],
                 packages: set[str]) -> tuple[str, Optional[str]]:  # fmt: skip
    """The name an import binds, and what it binds: a module (``import X``; ``from X import y`` with ``X.y`` a corpus
    module), an outside object (from a package outside the corpus), or None (a corpus class, function or value)."""
    if isinstance(node, ast.Import):
        name = (alias.asname or alias.name).split(".")[0]
        return name, _MODULE
    name = alias.asname or alias.name
    module = node.module or ""
    if node.level or not module:
        return name, None
    if module.split(".")[0] not in packages:
        return name, _OUTSIDE
    return name, _MODULE if _module_path(f"{module}.{alias.name}", paths) else None


def _imports(tree: ast.Module, paths: set[str], packages: set[str]) -> tuple[set[str], set[str]]:
    """A module's module-level names bound to a module, and to an outside object: by its module-level imports only
    (top-level statements, guarded ones included; not a def's or a class's body), and only where the module binds the
    name by nothing else -- a function-local import is that function's (R885)."""
    kinds: dict[str, set[Optional[str]]] = {}
    pending: list[ast.AST] = list(tree.body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                name, kind = _import_kind(node, alias, paths, packages)
                kinds.setdefault(name, set()).add(kind)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            kinds.setdefault(node.name, set()).add(None)
        elif isinstance(node, ast.Lambda):
            continue
        else:
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                kinds.setdefault(node.id, set()).add(None)
            pending.extend(ast.iter_child_nodes(node))
    modules = {name for name, found in kinds.items() if found == {_MODULE}}
    outside = {name for name, found in kinds.items() if found == {_OUTSIDE}}
    return modules, outside


def _lookup(node: ast.AST) -> Optional[ast.Call]:
    """*node* if it is ``getattr(x, n)`` with *n* not a constant."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" \
            and len(node.args) > 1 and not isinstance(node.args[1], ast.Constant):  # fmt: skip
        return node
    return None


def _own(func: ast.AST) -> list[ast.AST]:
    """*func*'s own nodes: no nested function, class or lambda body."""
    found: list[ast.AST] = []
    pending = list(ast.iter_child_nodes(func))
    while pending:
        node = pending.pop()
        found.append(node)
        if not isinstance(node, _SCOPES):
            pending.extend(ast.iter_child_nodes(node))
    return found


def _bindings(func: ast.FunctionDef | ast.AsyncFunctionDef, paths: set[str],
              packages: set[str]) -> dict[str, list[ast.expr | str | None]]:  # fmt: skip
    """Each name *func* binds, with what each binding gives it: the value of a plain ``name = value``; for an import,
    "module" or "outside" where it binds one (:func:`_import_kind`); None for any other binding (a parameter, a tuple
    target, a loop's, a with's, an augmented one, a corpus name imported, a ``global``)."""
    found: dict[str, list[ast.expr | str | None]] = {}
    args = func.args
    for one in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
        if one is not None:
            found.setdefault(one.arg, []).append(None)
    plain: set[int] = set()
    for node in _own(func):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            found.setdefault(node.targets[0].id, []).append(node.value)
            plain.add(id(node.targets[0]))
    for node in _own(func):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and id(node) not in plain:
            found.setdefault(node.id, []).append(None)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                name, kind = _import_kind(node, alias, paths, packages)
                found.setdefault(name, []).append(kind)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for name in node.names:
                found.setdefault(name, []).append(None)
    return found


def _moduleish(func: ast.FunctionDef | ast.AsyncFunctionDef, imported: set[str],
               bindings: dict[str, list[ast.expr | str | None]]) -> set[str]:  # fmt: skip
    """The names *func* reads as a module: a module-level module name it does not rebind, and a local every binding
    of which is an import call, ``sys.modules[...]`` or a non-constant getattr on such a name."""
    found = {name for name in imported if name not in bindings}
    changed = True
    while changed:
        changed = False
        for name, values in bindings.items():
            if name in found or not values:
                continue
            # a getattr on the name itself (``mod = getattr(mod, part)`` in a loop down a dotted path) keeps it one
            if all(_module_value(value, found | {name}) for value in values):
                found.add(name)
                changed = True
    return found


def _module_value(value: ast.expr | str | None, modules: set[str]) -> bool:
    """Whether a binding's *value* is a module: a module import, an import call, ``sys.modules[...]``, or a
    non-constant getattr on a name of *modules* (the module rule: a module's attribute read by name is taken as a
    module too)."""
    if isinstance(value, str):
        return value == _MODULE
    if isinstance(value, ast.Call) and _callee(value) in _IMPORTS:
        return True
    if isinstance(value, ast.Subscript) and ast.unparse(value.value) == "sys.modules":
        return True
    looked = _lookup(value) if isinstance(value, ast.AST) else None
    return looked is not None and isinstance(looked.args[0], ast.Name) and looked.args[0].id in modules


def _called(func: ast.AST) -> list[ast.Call]:
    """The getattr calls of *func*'s own body whose value is called: directly, or through a local -- every getattr
    assigned to the name, the call through it taking them all (R884 1)."""
    nodes = _own(func)
    held: dict[str, list[ast.Call]] = {}
    for node in nodes:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            looked = _lookup(node.value)
            if looked is not None:
                held.setdefault(node.targets[0].id, []).append(looked)
    found: list[ast.Call] = []
    for node in nodes:
        if isinstance(node, ast.Call):
            looked = _lookup(node.func)
            through = [looked] if looked is not None else \
                held.get(node.func.id, []) if isinstance(node.func, ast.Name) else []  # fmt: skip
            for one in through:
                if all(one is not seen for seen in found):
                    found.append(one)
    return found


def called_by_name(index: DefIndex, receivers: Receivers, exempt: Collection[DefKey] = ()) -> ByName:
    """The methods corpus calls may reach by a computed name, each with its stop (module docstring)."""
    result = ByName()
    classes: dict[str, list[DefKey]] = {}
    nodes: dict[DefKey, ast.ClassDef] = {}
    owner: dict[int, DefKey] = {}
    for tree in index.trees.values():
        for node in ast.walk(tree):
            key = getattr(node, KEY_ATTRIBUTE, None)
            if isinstance(node, ast.ClassDef) and isinstance(key, DefKey):
                classes.setdefault(node.name, []).append(key)
                nodes[key] = node
                for one in node.body:
                    if isinstance(one, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        owner[id(one)] = key

    def up(key: DefKey, seen: tuple[DefKey, ...] = ()) -> set[DefKey]:
        if key in seen:
            return set()
        found = {key}
        for base in nodes[key].bases:
            for other in classes.get(base_name(base), ()):
                found |= up(other, (*seen, key))
        return found

    def below(key: DefKey) -> set[DefKey]:
        found = {key}
        changed = True
        while changed:
            changed = False
            names = {one.qualname.rsplit(".", 1)[-1] for one in found}
            for other, node in nodes.items():
                if other not in found and any(base_name(base) in names for base in node.bases):
                    found.add(other)
                    changed = True
        return found

    def family(keys: Collection[DefKey]) -> set[DefKey]:
        """The classes an object declared as one of *keys* may be, and their bases: below, then up."""
        return set().union(set(), *(up(one) for key in keys for one in below(key)))

    reached: dict[DefKey, set[str]] = {}
    paths = {module.path for module in index.trees}
    packages = {path.split("/", 1)[0] for path in paths}
    for module, tree in index.trees.items():
        imported, outside_names = _imports(tree, paths, packages)
        # a __getattr__ / __getattribute__'s name parameter, also as a free name of the functions nested in it
        forwarded_name: dict[int, str] = {}
        for func in ast.walk(tree):
            if isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)) and len(func.args.args) > 1 \
                    and func.name in ("__getattr__", "__getattribute__"):  # fmt: skip
                parameter = func.args.args[1].arg
                if any(isinstance(one, ast.Name) and one.id == parameter and isinstance(one.ctx, ast.Store)
                       for one in ast.walk(func)):  # fmt: skip
                    continue  # the name is rebound: no longer the attribute asked for (R876 2)
                for inner in ast.walk(func):
                    if isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        forwarded_name.setdefault(id(inner), parameter)
        for func in ast.walk(tree):
            if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            calls = _called(func)
            if not calls:
                continue
            key = getattr(func, KEY_ATTRIBUTE, None)
            bindings = _bindings(func, paths, packages)
            modules = _moduleish(func, imported, bindings)
            made: dict[str, set[str]] = {}
            outside: set[str] = set()
            for name, values in bindings.items():
                callees = [_callee(value) if isinstance(value, ast.Call) else None for value in values]
                if callees and all(callee in classes for callee in callees):
                    made[name] = {callee for callee in callees if callee is not None}
                elif values and all(value == _OUTSIDE or (callee in outside_names and callee not in classes)
                                    for value, callee in zip(values, callees, strict=True)):  # fmt: skip
                    outside.add(name)
            outside |= {name for name in outside_names if name not in bindings}
            static = any(ast.unparse(one) == "staticmethod" for one in func.decorator_list)
            first = func.args.args[0].arg if func.args.args and not static else None
            asked = forwarded_name.get(id(func))
            for call in calls:
                site = _site(module, call.lineno)
                if key in exempt:
                    result.exempt.append(site)
                    continue
                receiver = call.args[0]
                if asked is not None and isinstance(call.args[1], ast.Name) and call.args[1].id == asked:
                    result.forwarding.append(site)
                    continue
                if isinstance(receiver, ast.Name) and receiver.id in modules:
                    result.modules.append(site)
                    continue
                if isinstance(receiver, ast.Name) and receiver.id in outside:
                    result.outside.append(site)
                    continue
                result.sites.append(site)
                found: Optional[set[DefKey]]
                if isinstance(receiver, ast.Name) and first is not None and receiver.id == first and id(func) in owner \
                        and len(bindings.get(first, ())) == 1:  # fmt: skip
                    found = family([owner[id(func)]])
                elif isinstance(receiver, ast.Name) and receiver.id in made:
                    found = set().union(set(), *(up(one) for name in made[receiver.id] for one in classes[name]))
                else:
                    read = receivers(module, receiver)
                    found = None if read is None else family([one for one in read if one in nodes])
                if found is None:
                    result.unresolved.append(site)
                    found = set(nodes)  # fail-closed: every method of every class
                for cls in found:
                    reached.setdefault(cls, set()).add(site)
    for cls, sites in reached.items():
        listed = sorted(sites, key=_order)
        for node in nodes[cls].body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                method = DefKey(cls.module, f"{cls.qualname}.{node.name}")
                if method in index.records:
                    result.stops[method] = f"{CALLED_BY_NAME} {', '.join(listed)}"
    for listed_sites in (result.sites, result.unresolved, result.modules, result.exempt, result.outside,
                         result.forwarding):
        listed_sites.sort(key=_order)
    return result


__all__ = ["CALLED_BY_NAME", "ByName", "Receivers", "called_by_name"]
