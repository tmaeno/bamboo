"""Stores into a corpus module's global from another file, and a function's store to a global it declares ``global``
(the auditor's R512 / R518 / R521 / R522): the census the logger walk (panda.loggerbuild.WrapsWalk) and the resolver
(core.calls, a callee through such a global) read, each store as one more binding of the global, in every process.
In core, since the resolver is: panda reads it from here."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Collection, Iterable, Iterator, Mapping, Optional

from bamboo.codemap.core.calls import imports_of
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.keys import Module, Span


@dataclass(frozen=True)
class ModuleStore:
    """A store into a corpus module's global from another file, or a function's store to a global it declares
    ``global`` (the census of the auditor's R512 / R522): where it is (*module*, *line*), its *form*, the *target*
    module's path, the global's *name* (None where not a constant), the stored value's Span (None where it cannot be
    read: a file walked past, a name not constant, an augmented store) and its node (for the resolver, which reads
    the value in the storing file)."""

    module: Module
    line: int
    form: str
    target: str
    name: Optional[str]
    value: Optional[Span]
    node: Optional[ast.expr] = field(default=None, compare=False, repr=False)


def module_stores(trees: Iterable[tuple[Module, ast.AST]], corpus: Collection[str],
                  readable: Collection[Module] = ()) -> list[ModuleStore]:  # fmt: skip
    """The census of stores into a corpus module's global from another file, over *trees* (the corpus and the walked-
    past files): ``M.name = v`` (annotated; augmented, its value unread; a tuple or list target, each item against a
    display of as many, else unread), ``setattr(M, "name", v)``, ``M.__dict__["name"] = v``, ``vars(M)["name"] = v``
    and ``sys.modules["a.b"].name = v``, where M is a name or an attribute chain the file's imports resolve to a
    module of *corpus* (paths) -- relative ones against the file's package, a package alias's chain followed (the
    auditor's R518); and in a function that declares ``global X``, its own stores to X (form "global store", the
    file's own module the target: no module binding of it otherwise; R522).  *readable*: the files whose values the
    walk reads (the corpus); a value elsewhere is None.

    Not counted (the boundary): a ``for`` or ``with`` target ``M.x``; a store through a module object no import binds
    (importlib.import_module(...), a parameter, sys.modules.get(...)).  A name a function declares ``global`` has no
    binding there (FlowView._binders: its stores write the outer name), so a read in that function gets the module's
    bindings and these stores; the function's own store of it is counted here, as one more store of the module's
    global."""
    dotted = {path[:-3].replace("/", "."): path for path in corpus if path.endswith(".py")}
    dotted.update({path[: -len("/__init__.py")].replace("/", "."): path for path in corpus
                   if path.endswith("/__init__.py")})  # fmt: skip
    readable = set(readable)
    return [one for module, tree in trees for one in _stores_in(module, tree, dotted, module in readable)]


def _stores_in(module: Module, tree: ast.AST, dotted: Mapping[str, str], readable: bool) -> list[ModuleStore]:
    """:func:`module_stores` in one file: each store whose holder resolves, through the file's imports
    (calls.imports_of, relative ones against the file's package; a package alias's attribute chain followed), to a
    corpus module."""
    imports = imports_of(module.path, tree)

    def resolved(x: ast.expr) -> Optional[str]:
        """The dotted name an attribute chain spells through the imports, its head bound by one."""
        if isinstance(x, ast.Name):
            held = imports.get(x.id)
            return None if held is None else (f"{held[0]}.{held[1]}" if held[1] else held[0])
        if isinstance(x, ast.Attribute):
            head = resolved(x.value)
            return None if head is None else f"{head}.{x.attr}"
        return None

    def held(x: ast.expr) -> Optional[str]:
        if isinstance(x, ast.Subscript) and ast.unparse(x.value) == "sys.modules" \
                and isinstance(x.slice, ast.Constant) and isinstance(x.slice.value, str):  # fmt: skip
            return dotted.get(x.slice.value)
        name = resolved(x)
        return None if name is None else dotted.get(name)

    found: list[ModuleStore] = []

    def add(node: ast.AST, form: str, target: str, name: Optional[str], value: Optional[ast.expr]) -> None:
        if target == module.path and form != "global store":
            return  # the module's own global through its own import: its own binding
        read = value if value is not None and readable else None
        span = span_of(module, read) if read is not None else None
        found.append(ModuleStore(module, getattr(node, "lineno", 0), form, target, name, span, read))

    def paired(target: ast.expr, value: Optional[ast.expr]) -> Iterator[tuple[ast.expr, Optional[ast.expr]]]:
        """Each single target of a store with its value: a tuple or list target against a display of as many items
        (no starred one), else with no value read."""
        if isinstance(target, (ast.Tuple, ast.List)):
            items = value.elts if isinstance(value, (ast.Tuple, ast.List)) else None
            same = items is not None and len(items) == len(target.elts) and not any(
                isinstance(one, ast.Starred) for one in [*target.elts, *items])  # fmt: skip
            for i, one in enumerate(target.elts):
                yield from paired(one.value if isinstance(one, ast.Starred) else one,
                                  items[i] if same and items is not None else None)  # fmt: skip
        else:
            yield target, value

    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)) and node.value is not None:
            # an augmented store's new value is not its operand: not read
            value = None if isinstance(node, ast.AugAssign) else node.value
            for whole in node.targets if isinstance(node, ast.Assign) else [node.target]:
                for target, one in paired(whole, value):
                    if isinstance(target, ast.Attribute) and (path := held(target.value)) is not None:
                        add(node, "attribute store", path, target.attr, one)
                    elif isinstance(target, ast.Subscript):
                        inner = target.value
                        holder = (inner.value if isinstance(inner, ast.Attribute) and inner.attr == "__dict__" else
                                  inner.args[0] if isinstance(inner, ast.Call) and ast.unparse(inner.func) == "vars"
                                  and inner.args else None)  # fmt: skip
                        if holder is not None and (path := held(holder)) is not None:
                            key = target.slice.value if isinstance(target.slice, ast.Constant) else None
                            add(node, "dict store", path, key if isinstance(key, str) else None, one)
        elif isinstance(node, ast.Call) and ast.unparse(node.func) == "setattr" and len(node.args) >= 3:
            if (path := held(node.args[0])) is not None:
                key = node.args[1].value if isinstance(node.args[1], ast.Constant) else None
                add(node, "setattr", path, key if isinstance(key, str) else None, node.args[2])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            declared = {name for inner in _own(node) if isinstance(inner, ast.Global) for name in inner.names}
            for stmt in _own(node) if declared else ():
                if isinstance(stmt, (ast.Assign, ast.AugAssign, ast.AnnAssign)) and stmt.value is not None:
                    stored = None if isinstance(stmt, ast.AugAssign) else stmt.value
                    for whole in stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]:
                        for target, item in paired(whole, stored):
                            if isinstance(target, ast.Name) and target.id in declared:
                                add(stmt, "global store", module.path, target.id, item)
    return found


def _own(func: ast.AST) -> Iterator[ast.AST]:
    """The nodes of *func*'s own body, not of a function or class nested in it."""
    stack = list(ast.iter_child_nodes(func))
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            stack.extend(ast.iter_child_nodes(node))
