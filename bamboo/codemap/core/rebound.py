"""Stores into a corpus module's global from another file, and a function's store to a global it declares ``global``
(the auditor's R512 / R518 / R521 / R522): the census the logger walk (panda.loggerbuild.WrapsWalk) and the resolver
(core.calls, a callee through such a global) read, each store as one more binding of the global, in every process.
In core, since the resolver is: panda reads it from here."""

from __future__ import annotations

import ast
import builtins
from dataclasses import dataclass, field
from typing import Collection, Iterable, Iterator, Mapping, Optional

from bamboo.codemap.core.calls import imports_of
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.keys import Module, Span

#: The census's forms (the stamp's ``forms``, core.census): a store into another module's global by an attribute, a
#: dict item (its ``__dict__``, vars()) or setattr; a for / with / comprehension target on one, its value unread
#: (R533); and a function's own binding of a name it declares ``global`` (R522): an assignment, a walrus, a loop or
#: with target, an import, a def or class (the value read only for the first two), and a store through the file's own
#: ``globals()`` (R1765 1).
ATTRIBUTE_STORE, DICT_STORE, SETATTR, LOOP_OR_WITH, GLOBAL_STORE = (
    "attribute store", "dict store", "setattr", "loop or with target", "global store")
MODULE_STORE_FORMS = (ATTRIBUTE_STORE, DICT_STORE, SETATTR, LOOP_OR_WITH, GLOBAL_STORE)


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


class BuiltinRebound(ValueError):
    """A file's global of a builtin's name is, or may be, stored where the file itself does not show it."""


def refuse_builtins(stores: Iterable[ModuleStore]) -> None:
    """Refuse the build where a store of the census may put another object under a builtin's name in a file's globals:
    one of such a name, or of a name not read.  ``range`` and ``str`` are read as Python's where nothing in the file
    binds them (core.reaching.is_the_builtin, core.forward.Files.builtin)."""
    wrong = [(one.module.path, one.line, one.form, one.target, one.name) for one in stores
             if one.name is None or hasattr(builtins, one.name)]  # fmt: skip
    if wrong:
        raise BuiltinRebound(f"stored under a builtin's name, or one not read: {wrong[:10]}: what reads a builtin by "
                             "its name has to be told")  # fmt: skip


def module_stores(trees: Iterable[tuple[Module, ast.AST]], corpus: Collection[str],
                  readable: Collection[Module] = ()) -> list[ModuleStore]:  # fmt: skip
    """The census of stores into a corpus module's global from another file, over *trees* (the corpus and the walked-
    past files): ``M.name = v`` (annotated; augmented, its value unread; a tuple or list target, each item against a
    display of as many, else unread), ``setattr(M, "name", v)``, ``M.__dict__["name"] = v``, ``vars(M)["name"] = v``
    and ``sys.modules["a.b"].name = v``, where M is a name or an attribute chain the file's imports resolve to a
    module of *corpus* (paths) -- relative ones against the file's package, a package alias's chain followed (the
    auditor's R518); a for / with / comprehension target on such a module (``for M.x in ...``, ``with f() as M.x``,
    tuple forms too: form "loop or with target", its value unread; R533); and in a function that declares ``global
    X``, its own bindings of X (form "global store", the file's own module the target: no module binding of it
    otherwise; R522) -- an assignment or a walrus, its value read, or a loop or with target, an import, a def or
    class, unread.  And the file's own ``globals()``, or ``vars()`` / ``locals()`` at its top (form "global store" too):
    an item stored, its value read; any other use but one that only looks (:data:`_LOOKS`), its name None.
    *readable*: the files whose values the walk reads (the corpus); a value elsewhere is None.

    Not counted (the boundary, core.census's module-stores keys): a store through a module object no import binds
    (importlib.import_module(...), a parameter, sys.modules.get(...)), a name computed at run time, code run by exec
    or eval, code outside the pin, test modules.  A name a function declares ``global`` has no
    binding there (FlowView._binders: its stores write the outer name), so a read in that function gets the module's
    bindings and these stores; the function's own store of it is counted here, as one more store of the module's
    global."""
    dotted = {path[:-3].replace("/", "."): path for path in corpus if path.endswith(".py")}
    dotted.update({path[: -len("/__init__.py")].replace("/", "."): path for path in corpus
                   if path.endswith("/__init__.py")})  # fmt: skip
    readable = set(readable)
    return [one for module, tree in trees for one in _stores_in(module, tree, dotted, module in readable)]


#: What only looks at a namespace: by a method of its own, by a call it is handed to -- exec and eval among them: what
#: they run is the boundary's (exec-eval).
_LOOKS = (("get", "keys", "values", "items", "copy", "__contains__", "__getitem__", "__len__"),
          ("len", "bool", "list", "tuple", "set", "sorted", "dict", "str", "repr", "print", "exec", "eval"))


def own_namespace_uses(tree: ast.AST) -> Iterator[tuple[ast.Call, Optional[ast.AST]]]:
    """Every ``globals()`` of *tree*, and ``vars()`` / ``locals()`` outside any function, that may store into it: with
    the subscript storing an item, None for any other use but one that only looks (:data:`_LOOKS`)."""
    parents = {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.args
                and node.func.id in ("globals", "vars", "locals")):  # fmt: skip
            continue
        above = parents.get(id(node))
        around = above
        while around is not None and not isinstance(around, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            around = parents.get(id(around))
        if node.func.id != "globals" and around is not None:
            continue
        if isinstance(above, ast.Subscript) and above.value is node:
            if not isinstance(above.ctx, ast.Load):
                yield node, above
        elif not (isinstance(above, (ast.Compare, ast.For, ast.comprehension, ast.FormattedValue))
                  or (isinstance(above, ast.Attribute) and above.attr in _LOOKS[0])
                  or (isinstance(above, ast.Call) and node in above.args and isinstance(above.func, ast.Name)
                      and above.func.id in _LOOKS[1])):  # fmt: skip
            yield node, None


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
        if target == module.path and form != GLOBAL_STORE:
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

    def stored(node: ast.AST, whole: ast.expr, value: Optional[ast.expr], form: Optional[str] = None) -> None:
        """Each single target of *whole* that is a corpus module's attribute or dict item: *form* where given (a loop
        or with target), else by the target's shape."""
        for target, one in paired(whole, value):
            if isinstance(target, ast.Attribute) and (path := held(target.value)) is not None:
                add(node, form or "attribute store", path, target.attr, one)
            elif isinstance(target, ast.Subscript) and id(target) in own:
                key = target.slice.value if isinstance(target.slice, ast.Constant) else None
                own.discard(id(target))
                add(node, GLOBAL_STORE, module.path, key if isinstance(key, str) else None, one)
            elif isinstance(target, ast.Subscript):
                inner = target.value
                holder = (inner.value if isinstance(inner, ast.Attribute) and inner.attr == "__dict__" else
                          inner.args[0] if isinstance(inner, ast.Call) and ast.unparse(inner.func) == "vars"
                          and inner.args else None)  # fmt: skip
                if holder is not None and (path := held(holder)) is not None:
                    key = target.slice.value if isinstance(target.slice, ast.Constant) else None
                    add(node, form or "dict store", path, key if isinstance(key, str) else None, one)

    uses = list(own_namespace_uses(tree))
    own = {id(item) for _node, item in uses if item is not None}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)) and node.value is not None:
            # an augmented store's new value is not its operand: not read
            value = None if isinstance(node, ast.AugAssign) else node.value
            for whole in node.targets if isinstance(node, ast.Assign) else [node.target]:
                stored(node, whole, value)
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            # each item's value is not read (R533); a comprehension has no line of its own: its target's
            stored(node.target if isinstance(node, ast.comprehension) else node, node.target, None, LOOP_OR_WITH)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for with_item in node.items:
                if with_item.optional_vars is not None:
                    stored(with_item.optional_vars, with_item.optional_vars, None, LOOP_OR_WITH)
        elif isinstance(node, ast.Call) and ast.unparse(node.func) == "setattr" and len(node.args) >= 3:
            if (path := held(node.args[0])) is not None:
                key = node.args[1].value if isinstance(node.args[1], ast.Constant) else None
                add(node, "setattr", path, key if isinstance(key, str) else None, node.args[2])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            declared = {name for inner in _own(node) if isinstance(inner, ast.Global) for name in inner.names}
            for stmt in _own(node) if declared else ():
                if isinstance(stmt, (ast.Assign, ast.AugAssign, ast.AnnAssign)) and stmt.value is not None:
                    given = None if isinstance(stmt, ast.AugAssign) else stmt.value
                    for whole in stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]:
                        for target, item in paired(whole, given):
                            if isinstance(target, ast.Name) and target.id in declared:
                                add(stmt, GLOBAL_STORE, module.path, target.id, item)
                elif isinstance(stmt, ast.NamedExpr) and stmt.target.id in declared:
                    add(stmt, GLOBAL_STORE, module.path, stmt.target.id, stmt.value)
                else:
                    for name in _binds(stmt) & declared:  # a loop or with target, an import, a def or class
                        add(stmt, GLOBAL_STORE, module.path, name, None)
    for use, stored_item in uses:
        if stored_item is None or id(stored_item) in own:  # any other use, or an item no statement above stores (del)
            add(use, GLOBAL_STORE, module.path, None, None)
    return found


def _binds(stmt: ast.AST) -> set[str]:
    """The names *stmt* binds other than by an assignment or a walrus: a for / with target's names, an import's, a
    def's or class's own name."""
    if isinstance(stmt, (ast.For, ast.AsyncFor)):
        return {one.id for one in ast.walk(stmt.target) if isinstance(one, ast.Name)}
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return {one.id for item in stmt.items if item.optional_vars is not None
                for one in ast.walk(item.optional_vars) if isinstance(one, ast.Name)}  # fmt: skip
    if isinstance(stmt, ast.Import):
        return {(one.asname or one.name).split(".")[0] for one in stmt.names}
    if isinstance(stmt, ast.ImportFrom):
        return {one.asname or one.name for one in stmt.names}
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {stmt.name}
    return set()


def _own(func: ast.AST) -> Iterator[ast.AST]:
    """The nodes of *func*'s own body, not of a function or class nested in it."""
    stack = list(ast.iter_child_nodes(func))
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            stack.extend(ast.iter_child_nodes(node))
