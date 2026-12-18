"""The ways the code may reach a class without naming it, by language form (M2a premise work, design d1 section 1).

A superset by form: every site of each form is listed, whether or not a class can come out of it; what each site may
yield is a separate reading (its bound).  A form with no hit is still a claim of the census.  A callee is matched by
the dotted name its module's imports resolve it to (``from copy import deepcopy as dc; dc(x)`` is ``copy.deepcopy``;
``import pickle as p; p.loads(b)`` is ``pickle.loads``), relative imports included and a name reached through a corpus
module followed through that module's own imports, transitively (R992 2), and by its bare name where the form is a
method or a builtin.
The eight forms:

- ``getattr``: ``getattr(x, n)`` / ``operator.attrgetter(n)`` / ``operator.methodcaller(n)`` /
  ``inspect.getattr_static(x, n)`` / ``x.__getattribute__(n)`` / ``object.__getattribute__(x, n)``, *n* not a string
  constant, any receiver;
- ``registry``: a subscript, load or store, of ``globals()`` / ``locals()`` / ``vars(...)`` / ``X.__dict__`` /
  ``sys.modules`` not by a string constant, and a ``.get`` / ``.pop`` / ``.setdefault`` on one with a key not a
  constant; and a read -- a subscript not by a constant, ``.get`` / ``.values`` / ``.items``, or a loop -- of a
  container that holds a class by name (a display with an element naming a class, or an item store of one), by the
  same expression text in the same module;
- ``import``: ``__import__`` / ``importlib.import_module`` on a non-constant; importlib.util / importlib.machinery /
  runpy loaders, ``load_module`` / ``load_source`` / ``exec_module``, anything of ``imp``; ``entry_points`` /
  ``iter_entry_points``; ``pkgutil.iter_modules`` / ``walk_packages``; and outside callees that import by a dotted
  name in what they are handed -- ``logging.config.dictConfig`` / ``fileConfig`` / ``listen``, ``pydoc.locate``,
  ``pkgutil.resolve_name`` -- whatever the argument (R998);
- ``eval``: ``exec`` / ``eval`` / ``compile`` (bare, or ``builtins.``) on a non-constant first argument;
- ``unpickle``: pickle / cPickle / _pickle / dill ``load`` / ``loads`` / ``Unpickler``, yaml ``load`` /
  ``unsafe_load`` / ``full_load``, jsonpickle ``decode``, ``shelve.open``;
- ``class-call``: every ``type(x)`` (one argument) and ``x.__class__`` but where it is only a comparison's operand,
  read for an attribute not called (``type(e).__name__``), formatted (an f-string part, an argument of str / repr /
  format / print, a logger method or ``.format``, an operand of ``%`` or an element of its tuple) or tested by
  isinstance / issubclass (R992 1): called, bound to a name (``e_type = type(e); raise e_type(msg)``), returned,
  passed on, in a display, or an attribute of it called (a classmethod may call its class);
- ``scan``: ``inspect.getmembers``, ``dir(...)``, ``.items() / .values() / .keys()`` of ``vars(x)`` / ``X.__dict__`` /
  ``globals()`` / ``locals()`` / ``sys.modules``, ``__subclasses__()``;
- ``stdlib-copy``: ``dataclasses.replace``, ``x._replace`` / ``x._make``, ``copy.copy`` / ``copy.deepcopy`` /
  ``copy.replace``.

A form's callee taken as a value rather than called (``dc = copy.deepcopy``, ``loads = pickle.loads`` re-exported by
assignment, ``functools.partial(getattr, obj)``, ``map(copy.deepcopy, xs)``) is a site of its form too, noted
``referenced`` (R995): it may be called later under any name.

The census reads the corpus's modules and the files it walks past (core.declared.walked_past, test modules left out
as the build leaves them).  A file it cannot parse is named in ``unread``: a site there is not seen, so a reader that
lifts on the census keeps its stop whole while any file is unread (R867).

Two limits.  A container filled by a decorator or a function from a parameter (``REGISTRY[key] = cls``, *cls* a
parameter) is not a holder: no class is named where it is filled (R991); the pins' registries of that shape are filled
from census sites (a loader's ``getattr``), so they inherit those sites' bounds.  A star import (``from m import *``)
binds no name the census follows; the pins have none outside test modules."""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Optional

from bamboo.codemap.core.keys import Module

GETATTR = "getattr"
REGISTRY = "registry"
IMPORT = "import"
EVAL = "eval"
UNPICKLE = "unpickle"
CLASS_CALL = "class-call"
SCAN = "scan"
STDLIB_COPY = "stdlib-copy"
#: The forms, in the order the module's docstring gives them.
FORMS = (GETATTR, REGISTRY, IMPORT, EVAL, UNPICKLE, CLASS_CALL, SCAN, STDLIB_COPY)

#: Resolved dotted names, by form (the module's imports resolve a callee's head).
_GETATTRS = frozenset({"getattr", "builtins.getattr", "operator.attrgetter", "operator.methodcaller",
                       "inspect.getattr_static"})  # fmt: skip
_IMPORTERS = frozenset({"__import__", "builtins.__import__", "importlib.import_module", "importlib.__import__"})
_LOADER_HEADS = ("importlib.util.", "importlib.machinery.", "runpy.", "imp.", "pkgutil.", "pkg_resources.",
                 "importlib.metadata.", "importlib_metadata.")  # fmt: skip
_LOADER_NAMES = frozenset({"spec_from_file_location", "module_from_spec", "exec_module", "load_module",
                           "load_source", "run_path", "run_module", "entry_points", "iter_entry_points",
                           "iter_modules", "walk_packages"})  # fmt: skip
_EVALS = frozenset({"eval", "exec", "compile", "builtins.eval", "builtins.exec", "builtins.compile"})
_UNPICKLES = frozenset(f"{module}.{name}" for module in ("pickle", "cPickle", "_pickle", "dill")
                       for name in ("load", "loads", "Unpickler")) | frozenset(
    {"yaml.load", "yaml.unsafe_load", "yaml.full_load", "jsonpickle.decode", "shelve.open"})  # fmt: skip
_STDLIB_COPIES = frozenset({"dataclasses.replace", "copy.copy", "copy.deepcopy", "copy.replace"})
#: Outside callees that import by a dotted name found in what the corpus hands them (R998, d2 problem 3): a site
#: whatever the argument, since a config object, not a string, carries the name.
_NAME_IMPORTERS = frozenset({"logging.config.dictConfig", "logging.config.fileConfig", "logging.config.listen",
                             "pydoc.locate", "pkgutil.resolve_name"})  # fmt: skip
#: Callees whose bare name is a builtin of a form: referenced without a call, they are a site too (R995).
_BUILTIN_FORMS = {"getattr": GETATTR, "__import__": IMPORT, "eval": EVAL, "exec": EVAL, "compile": EVAL,
                  "type": CLASS_CALL}  # fmt: skip
_NAMESPACE_CALLS = ("globals()", "locals()")


@dataclass(frozen=True, slots=True)
class LookupSite:
    """One census hit: its form, where it is (module and line), whether the corpus walks past its file, and a note
    (for a registry, a namespace subscript, a store, or a class-holding container's read; for a call, its name)."""

    form: str
    module: Module
    line: int
    walked_past: bool
    note: str = ""

    @property
    def site(self) -> str:
        """``path:line``, as the dynamic-lookup stop lists a site."""
        return f"{self.module.path}:{self.line}"


@dataclass(frozen=True, slots=True)
class Census:
    """Every hit of the eight forms, and the files the census could not read."""

    sites: tuple[LookupSite, ...]
    unread: tuple[str, ...]

    def by_form(self) -> dict[str, int]:
        """Hits per form, every form named (a form with no hit counts 0)."""
        counts = dict.fromkeys(FORMS, 0)
        for one in self.sites:
            counts[one.form] += 1
        return counts


def _text(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _dotted_module(path: str) -> str:
    """A module's dotted name from its path (``a/b/c.py`` -> ``a.b.c``; ``a/b/__init__.py`` -> ``a.b``)."""
    parts = path[:-3].split("/") if path.endswith(".py") else path.split("/")
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _imports(tree: ast.Module, module: str = "", package: bool = False) -> dict[str, str]:
    """A module's import table: each local name to the dotted name it stands for (``import a.b`` binds ``a``;
    ``import a.b as c`` binds ``c`` to ``a.b``; ``from a import b as c`` binds ``c`` to ``a.b``).  A relative import is
    resolved against *module*, the importing module's dotted name (*package*: it is a package's ``__init__``)."""
    table: dict[str, str] = {}
    base = module.split(".") if package else module.split(".")[:-1]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    table[alias.asname] = alias.name
                else:
                    head = alias.name.split(".")[0]
                    table[head] = head
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                up = base[: len(base) - (node.level - 1)] if node.level - 1 <= len(base) else []
                origin = ".".join([*up, *([node.module] if node.module else [])])
            else:
                origin = node.module or ""
            if not origin:
                continue
            for alias in node.names:
                table[alias.asname or alias.name] = f"{origin}.{alias.name}"
    return table


@dataclass(frozen=True, slots=True)
class _Scope:
    """A module's import table, and every corpus module's by dotted name: a name reached through a corpus module that
    imports it (``from pickle import loads`` there, ``from there import loads`` or ``there.loads`` here) is followed
    to where that module's table leads, transitively (R992 2)."""

    table: Mapping[str, str]
    tables: Mapping[str, Mapping[str, str]] = field(default_factory=dict)

    def follow(self, dotted: str) -> str:
        """*dotted* with its longest corpus-module prefix's next part replaced by what that module imports it as,
        again until no corpus module imports the next part (a cycle stops at a name already reached)."""
        seen: set[str] = set()
        while dotted not in seen:
            seen.add(dotted)
            parts = dotted.split(".")
            for cut in range(len(parts) - 1, 0, -1):
                nxt = self.tables.get(".".join(parts[:cut]), {}).get(parts[cut])
                if nxt is not None:
                    dotted = ".".join([nxt, *parts[cut + 1 :]])
                    break
            else:
                break
        return dotted


def _dotted(node: ast.AST, scope: _Scope) -> Optional[str]:
    """The dotted name an expression of names and attributes stands for, its head resolved by the module's imports
    and followed through corpus modules (``_Scope.follow``); None for any other expression."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return scope.follow(".".join([scope.table.get(node.id, node.id), *reversed(parts)]))


def _class_names(trees: Iterable[ast.Module]) -> set[str]:
    return {node.name for tree in trees for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}


def _holders(tree: ast.Module, classy: set[str]) -> set[str]:
    """The expression texts of containers that hold a class by name in *tree*: a display with an element naming one,
    or the container of an item store of one."""

    def names_class(node: ast.AST) -> bool:
        return (isinstance(node, ast.Name) and node.id in classy) or \
            (isinstance(node, ast.Attribute) and node.attr in classy)  # fmt: skip

    held: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        value = node.value
        elements = list(value.values) if isinstance(value, ast.Dict) else \
            list(value.elts) if isinstance(value, (ast.List, ast.Tuple, ast.Set)) else []  # fmt: skip
        if any(names_class(one) for one in elements):
            held.update(ast.unparse(one) for one in targets)
        for one in targets:
            if isinstance(one, ast.Subscript) and names_class(value):
                held.add(ast.unparse(one.value))
    return held


def _namespace(node: ast.AST, scope: _Scope) -> bool:
    """Whether *node* is a namespace: ``globals()`` / ``locals()`` / ``vars(...)`` / ``X.__dict__`` / ``sys.modules``
    (``sys`` by any import name)."""
    text = ast.unparse(node)
    if text in _NAMESPACE_CALLS or text.startswith("vars(") or text.endswith("__dict__"):
        return True
    return _dotted(node, scope) == "sys.modules"


def _class_of(node: ast.AST, scope: _Scope) -> bool:
    """Whether *node* is the class of an object: ``type(x)`` with one argument, or ``x.__class__``."""
    if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords and \
            _dotted(node.func, scope) in ("type", "builtins.type"):  # fmt: skip
        return True
    return isinstance(node, ast.Attribute) and node.attr == "__class__"


#: Callees whose arguments are only formatted or tested, so a class of an object handed to them is not called there.
_FORMATTERS = frozenset({"str", "repr", "format", "print", "isinstance", "issubclass", "builtins.str", "builtins.repr",
                         "builtins.format", "builtins.print", "builtins.isinstance",
                         "builtins.issubclass"})  # fmt: skip
_LOG_METHODS = frozenset({"debug", "info", "warning", "warn", "error", "exception", "critical", "log", "format"})


def _class_of_use(node: ast.AST, parents: Mapping[int, ast.AST], scope: _Scope) -> Optional[str]:
    """How a class of an object (*node*: ``type(x)`` / ``x.__class__``) is used, or None where it is only compared,
    read for an attribute, formatted (an f-string part, an argument of str / repr / format / print, a logger method
    or ``.format``, an operand of ``%`` or an element of its tuple) or tested by isinstance / issubclass -- none of
    which calls it.  Any other use may lead to a call: called, bound to a name, returned, passed on, put in a display
    (R992 1).  An attribute read that is itself called (``type(self).make(...)``) is a use too: a classmethod reached
    so may call its class."""
    up = parents.get(id(node))
    if isinstance(up, ast.Tuple) and isinstance(parents.get(id(up)), ast.BinOp):
        outer = parents[id(up)]
        if isinstance(outer, ast.BinOp) and isinstance(outer.op, ast.Mod) and outer.right is up:
            return None
    if isinstance(up, ast.Compare) or isinstance(up, ast.FormattedValue):
        return None
    if isinstance(up, ast.Attribute) and up.value is node:
        above = parents.get(id(up))
        return "attribute called" if isinstance(above, ast.Call) and above.func is up else None
    if isinstance(up, ast.BinOp) and isinstance(up.op, ast.Mod):
        return None
    if isinstance(up, ast.Call) and node in up.args:
        dotted = _dotted(up.func, scope) or ""
        name = up.func.attr if isinstance(up.func, ast.Attribute) else ""
        if dotted in _FORMATTERS or name in _LOG_METHODS:
            return None
        return "passed on"
    if isinstance(up, ast.Call) and up.func is node:
        return "called"
    if isinstance(up, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
        return "bound to a name"
    if isinstance(up, ast.Return):
        return "returned"
    return f"in {type(up).__name__}" if up is not None else "other"


def _call_form(call: ast.Call, holders: set[str], scope: _Scope) -> Optional[tuple[str, str]]:
    dotted = _dotted(call.func, scope) or ""
    name = call.func.attr if isinstance(call.func, ast.Attribute) else \
        call.func.id if isinstance(call.func, ast.Name) else ""  # fmt: skip
    args = call.args
    if dotted in _GETATTRS:
        last = dotted.rsplit(".", 1)[-1]
        index = 0 if last in ("attrgetter", "methodcaller") else 1
        if len(args) > index and not (last == "attrgetter" and all(_text(one) for one in args)) and \
                not (last != "attrgetter" and _text(args[index])):  # fmt: skip
            return GETATTR, last
        return None
    if name == "__getattribute__" and args and not _text(args[-1]):
        return GETATTR, name
    if dotted in _IMPORTERS and args and not _text(args[0]):
        return IMPORT, dotted
    if dotted in _NAME_IMPORTERS:
        return IMPORT, dotted
    if dotted.startswith(_LOADER_HEADS) or name in _LOADER_NAMES:
        return IMPORT, dotted or name
    if dotted in _EVALS and args and not _text(args[0]):
        return EVAL, dotted
    if dotted in _UNPICKLES:
        return UNPICKLE, dotted
    if dotted in ("inspect.getmembers", "dir", "builtins.dir") or name in ("getmembers", "__subclasses__"):
        return SCAN, name
    if name in ("items", "values", "keys") and isinstance(call.func, ast.Attribute) and \
            _namespace(call.func.value, scope):  # fmt: skip
        return SCAN, name
    if name in ("get", "pop", "setdefault") and isinstance(call.func, ast.Attribute) and \
            _namespace(call.func.value, scope) and args and not _text(args[0]):  # fmt: skip
        return REGISTRY, name
    if dotted in _STDLIB_COPIES or name in ("_replace", "_make"):
        return STDLIB_COPY, dotted or name
    if name in ("get", "values", "items") and isinstance(call.func, ast.Attribute) and \
            ast.unparse(call.func.value) in holders:  # fmt: skip
        return REGISTRY, name
    return None


def _referenced_form(node: ast.AST, parents: Mapping[int, ast.AST], scope: _Scope) -> Optional[tuple[str, str]]:
    """The form of a form's callee taken as a value rather than called (R995): ``dc = copy.deepcopy``, ``loads =
    pickle.loads`` re-exported by assignment, ``functools.partial(getattr, obj)``, ``map(copy.deepcopy, xs)`` -- it
    may be called later under any name.  A name or attribute (the outermost of a chain) resolving to a form's callee,
    and not a call's callee, an annotation's part, a class's base, a comparison's operand or an isinstance / issubclass
    argument."""
    up = parents.get(id(node))
    if isinstance(up, ast.Attribute) or (isinstance(up, ast.Call) and up.func is node):
        return None
    if isinstance(up, (ast.Compare, ast.ClassDef)) or _in_annotation(node, parents):
        return None  # a base or a metaclass keyword (``class M(type)``) is no value handed on
    if isinstance(up, ast.Call) and _dotted(up.func, scope) in ("isinstance", "issubclass", "builtins.isinstance",
                                                                 "builtins.issubclass"):  # fmt: skip
        return None
    dotted = _dotted(node, scope)
    if dotted is None:
        return None
    bare = dotted[len("builtins."):] if dotted.startswith("builtins.") else dotted
    if bare in _BUILTIN_FORMS and (isinstance(node, ast.Attribute) or not _locally_bound(node, parents)):
        return _BUILTIN_FORMS[bare], "referenced"
    for names, form in ((_GETATTRS, GETATTR), (_IMPORTERS | _NAME_IMPORTERS, IMPORT), (_EVALS, EVAL),
                        (_UNPICKLES, UNPICKLE), (_STDLIB_COPIES, STDLIB_COPY)):  # fmt: skip
        if dotted in names:
            return form, "referenced"
    if "." in dotted and dotted.startswith(_LOADER_HEADS):
        return IMPORT, "referenced"
    return None


def _in_annotation(node: ast.AST, parents: Mapping[int, ast.AST]) -> bool:
    child, up = node, parents.get(id(node))
    while up is not None:
        if isinstance(up, ast.AnnAssign) and up.annotation is child or isinstance(up, ast.arg) and \
                up.annotation is child or isinstance(up, (ast.FunctionDef, ast.AsyncFunctionDef)) and \
                up.returns is child:  # fmt: skip
            return True
        if isinstance(up, ast.stmt):
            return False
        child, up = up, parents.get(id(up))
    return False


def _locally_bound(node: ast.AST, parents: Mapping[int, ast.AST]) -> bool:
    """Whether a bare name is a store's or a parameter's in its enclosing def, so not the builtin (``type`` as a
    parameter name)."""
    if not isinstance(node, ast.Name):
        return False
    up = parents.get(id(node))
    while up is not None and not isinstance(up, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        up = parents.get(id(up))
    if up is None:
        return False
    params = {a.arg for a in ast.walk(up.args) if isinstance(a, ast.arg)}
    stores = {n.id for n in ast.walk(up) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    return node.id in params | stores


def _sites_of(module: Module, tree: ast.Module, walked_past: bool, corpus_classes: set[str],
              scope: _Scope) -> list[LookupSite]:  # fmt: skip
    classy = corpus_classes | {(a.asname or a.name) for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                               for a in node.names if (a.asname or a.name)[:1].isupper()}  # fmt: skip
    holders = _holders(tree, classy)
    found: list[LookupSite] = []

    def add(form: str, node: ast.AST, note: str = "") -> None:
        found.append(LookupSite(form, module, getattr(node, "lineno", 0), walked_past, note))

    parents = {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    for node in ast.walk(tree):
        if _class_of(node, scope):
            use = _class_of_use(node, parents, scope)
            if use is not None:
                add(CLASS_CALL, node, use)
        if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load):
            referenced = _referenced_form(node, parents, scope)
            if referenced is not None:
                add(referenced[0], node, referenced[1])
        if isinstance(node, ast.Call):
            hit = _call_form(node, holders, scope)
            if hit is not None:
                add(hit[0], node, hit[1])
        elif isinstance(node, ast.Subscript) and not _text(node.slice):
            if _namespace(node.value, scope):
                # a store too: a namespace written by name may later be read by name
                add(REGISTRY, node, "store" if isinstance(node.ctx, ast.Store) else "namespace")
            elif ast.unparse(node.value) in holders and isinstance(node.ctx, ast.Load) and \
                    not isinstance(node.slice, ast.Constant):  # fmt: skip
                add(REGISTRY, node, "subscript")
        elif isinstance(node, ast.For) and ast.unparse(node.iter) in holders:
            add(REGISTRY, node, "iteration")
    return found


def census(corpus: Mapping[Module, ast.Module], walked: Iterable[tuple[Module, Optional[ast.Module]]] = ()) -> Census:
    """The census over the corpus's modules (*corpus*, test modules left out as the build leaves them) and the files
    it walks past (*walked*: a tree, or None for a file that could not be parsed, which goes to ``unread``)."""
    from bamboo.codemap.core.calls import is_test_module

    walked = list(walked)
    readable = [(module, tree, False) for module, tree in corpus.items() if not is_test_module(module.path)]
    readable += [(module, tree, True) for module, tree in walked if tree is not None]
    unread = tuple(sorted(module.path for module, tree in walked if tree is None))
    classes = _class_names(tree for _module, tree, _past in readable)
    names = {module: _dotted_module(module.path) for module, _tree, _past in readable}
    tables = {names[module]: _imports(tree, names[module], module.path.endswith("__init__.py"))
              for module, tree, _past in readable}  # fmt: skip
    sites: list[LookupSite] = []
    for module, tree, past in readable:
        sites.extend(_sites_of(module, tree, past, classes, _Scope(tables[names[module]], tables)))
    sites.sort(key=lambda one: (one.module.path, one.line, one.form, one.note))
    return Census(tuple(sites), unread)
