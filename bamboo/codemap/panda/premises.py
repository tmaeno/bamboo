"""The premises writers_of rests on, read by a census each build (spec v0.45.2; the map's M2 step 2b; R745-R754).

Three premises, each a record of its state and of its hits -- what a hit may write is what writers_of then cannot
call complete (panda/writes.py):

- ``walked-past-stores``: the walked-past files (core.declared.walked_past: the rest of a package the corpus reads in
  part) store no attribute on an object of a corpus class.  Every store of theirs, read and unread forms (the shared
  reader, panda/stores.py), is a hit unless its object is known not to be one:
  - an own-self store in a walked-past class W: a hit on the corpus classes W is below (by name, through walked-past
    bases, transitively: ``classes``) and on the corpus classes below W (through walked-past classes, and every class
    below them: ``objects``); no hit where neither exists (R747 2, R754 A);
  - a receiver that is a parameter annotated with a name the file imports from a module neither of the corpus nor
    walked past: an outside object, no hit; from a corpus module: a hit on the classes of that name (R747 3); from a
    walked-past module: as an own-self store of that class (R755 1), and every attribute where it names no class;
  - a name bound once in its function to ``sys.modules[...]``: a module object, a hit on module attributes -- unless
    a corpus or walked-past file stores into ``sys.modules`` itself, then a hit on every attribute (R754 C);
  - any other receiver: a hit by the stored name on every class and module, or on every attribute for a computed
    name or a form not read.
- ``walked-past-sql``: the walked-past files write no table: each UPDATE / INSERT / DELETE / MERGE text in them is a hit
  (on every column of a class with columns: the table is named but not yet tied to its classes, M3).
- ``plugin-interface``: PluginFactory.get_plugin's setattr (pandacommon's plugin_factory) sets attributes only on an
  instance of a class the deployment's message-processor agent can run -- one whose MRO has ``initialize``,
  ``process`` and ``terminate``, which the agent calls on it, ``initialize`` first and unguarded -- or whose MRO is
  not read (R754 B).  It holds where every caller of get_plugin, in the corpus and the walked-past files, is
  MsgProcAgentBase._setup_instances, whose instances go only to the agent's threads, and the factory it makes is used
  there only as get_plugin's receiver (R758); else the site is a hit on every class.  The census cannot see a configured class outside the corpus that subclasses a corpus class.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Optional, cast

from bamboo.codemap.core.keys import DefKey, KeyFormError, Module, from_json, to_json
from bamboo.codemap.panda import stores

WALKED_PAST_STORES = "walked-past-stores"
WALKED_PAST_SQL = "walked-past-sql"
PLUGIN_INTERFACE = "plugin-interface"

#: Each premise's text (the contract revision gives them PremiseKeys).
TEXTS = {
    WALKED_PAST_STORES: "the walked-past files store no attribute on an object of a corpus class",
    WALKED_PAST_SQL: "the walked-past files write no table",
    PLUGIN_INTERFACE: (
        "PluginFactory.get_plugin sets attributes only on instances of classes the message-processor agent can run "
        "(initialize, process and terminate by their MRO), not seeing a configured class outside the corpus that "
        "subclasses a corpus class"
    ),
}

#: The plugin factory's store (pandacommon/pandautils/plugin_factory.py) and the one caller its premise rests on.
PLUGIN_FILE = "pandacommon/pandautils/plugin_factory.py"
PLUGIN_FUNCTION = "PluginFactory.get_plugin"
PLUGIN_CALLER = "MsgProcAgentBase._setup_instances"
PLUGIN_METHODS = ("initialize", "process", "terminate")

#: A text that writes a table (walked_past_wide.py's, widened by R755 3: any table spelling, %-formats included).
SQL_WRITE = re.compile(r"\b(update\s+(\S+)\s+set\b|insert\s+into\b(?:\s+(\S+))?|delete\s+from\b(?:\s+(\S+))?|"
                       r"merge\s+into\b(?:\s+(\S+))?)", re.I)  # fmt: skip
#: A text that ends in a write keyword: the start of a text joined to another (``"UPDATE " + t + " SET ..."``).
SQL_FRAGMENT = re.compile(r"\b(update|insert(\s+into)?|delete(\s+from)?|merge(\s+into)?)\s*$", re.I)


@dataclass(frozen=True)
class Hit:
    """A store or text a premise does not cover.  *on*: ``class`` (the object is of a corpus class: affected where the
    attribute's class is one of *classes*, or one of *objects* is in writers_of's family of it), ``module`` (a module
    object), ``any`` (an object of no known class), ``column`` (a table write: every column).  *name*: None for a
    computed name, a form not read or a table write."""

    file: str
    line: int
    form: str
    why: str
    on: str
    name: Optional[str] = None
    classes: tuple[DefKey, ...] = ()
    objects: tuple[DefKey, ...] = ()
    table: Optional[str] = None


@dataclass(frozen=True)
class Premise:
    premise: str
    state: str  # holds | fails
    files: int
    hits: tuple[Hit, ...] = ()
    site: Optional[tuple[str, int]] = None
    capable: tuple[DefKey, ...] = ()  # plugin-interface: the classes the agent can run


class Census:
    """The census over one build: *corpus*: the index's trees by Module; *past*: the walked-past (Module, tree) pairs;
    *mro*: a class's MRO over the corpus or None (ColumnMethods.mro); *runs_as*: a class's classes below and those
    unresolved (WriteBuilder.runs_as)."""

    def __init__(self, corpus: dict[Any, ast.Module], past: list[tuple[Any, ast.Module]],
                 mro: Callable[[DefKey], Optional[list[DefKey]]],
                 runs_as: Callable[[DefKey], tuple[list[DefKey], list[DefKey]]]) -> None:  # fmt: skip
        self.corpus = corpus
        self.past = past
        self.mro = mro
        self.runs_as = runs_as
        self.by_name: dict[str, list[DefKey]] = {}
        self.class_nodes: dict[DefKey, ast.ClassDef] = {}
        for module, tree in corpus.items():
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    key = DefKey(module, node.name)
                    self.by_name.setdefault(node.name, []).append(key)
                    self.class_nodes[key] = node
        self.corpus_modules = {_dotted(getattr(module, "path", str(module))) for module in corpus}
        self.past_modules = {_dotted(getattr(module, "path", str(module))) for module, _tree in past}
        self.past_classes: dict[str, list[ast.ClassDef]] = {}
        for _module, tree in past:
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    self.past_classes.setdefault(node.name, []).append(node)
        every = [*corpus.values(), *(tree for _m, tree in past)]
        self.sys_modules_stored = any(_stores_into_sys_modules(tree) for tree in every)
        self.every = every

    def premises(self) -> list[Premise]:
        return [self._stores(), self._sql(), self._plugin()]

    # --- walked-past-stores ---

    def _stores(self) -> Premise:
        hits: list[Hit] = []
        for module, tree in self.past:
            path = getattr(module, "path", str(module))
            parents = {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
            imports = _imports(tree)
            sites = [*stores.store_sites(tree), *stores.unread_sites(tree)]
            for site in sites:
                func, cls = _enclosing(site.node, parents)
                if path == PLUGIN_FILE and func is not None and _qualname(func, parents) == PLUGIN_FUNCTION:
                    continue  # the plugin-interface premise's own site
                hit = self._hit(path, site, func, cls, parents, imports)
                if hit is not None:
                    hits.append(hit)
        return Premise(WALKED_PAST_STORES, "fails" if hits else "holds", len(self.past), tuple(hits))

    def _hit(self, path: str, site: stores.StoreSite, func: Optional[ast.AST], cls: Optional[ast.ClassDef],
             parents: dict[int, ast.AST], imports: dict[str, str]) -> Optional[Hit]:  # fmt: skip
        line = getattr(site.node, "lineno", 0)
        form = site.form
        receiver = site.receiver
        me = _first_parameter(func) if func is not None and cls is not None and parents.get(id(func)) is cls else None
        if cls is not None and me is not None and (
            (receiver is None and not site.unread) or (isinstance(receiver, ast.Name) and receiver.id == me)
        ):
            up, below = self._walked_class(cls.name)
            if not up and not below:
                return None
            return Hit(path, line, form, "own self in a walked-past class a corpus class is above or below", "class",
                       site.name, tuple(up), tuple(below))  # fmt: skip
        if isinstance(receiver, ast.Name) and func is not None:
            annotation = _annotation(func, receiver.id)
            if annotation is not None:
                head = ast.unparse(annotation).split("[")[0].split(".")[0].strip("'\"")
                source = imports.get(head)
                walked = source is not None and self._in(source, self.past_modules)
                if source is not None and not walked and not self._in(source, self.corpus_modules):
                    return None  # an outside object (R747 3)
                named = ast.unparse(annotation).split("[")[0].rsplit(".", 1)[-1].strip("'\"")
                if source is not None and walked:
                    if named not in self.past_classes:
                        return Hit(path, line, form, "annotated with a walked-past name that is no class", "any",
                                   site.name)  # fmt: skip
                    up, below = self._walked_class(named)
                    if not up and not below:
                        return None
                    return Hit(path, line, form, "annotated with a walked-past class a corpus class is above or below",
                               "class", site.name, tuple(up), tuple(below))  # fmt: skip
                if source is not None:
                    found = self.by_name.get(named, [])
                    if found:
                        return Hit(path, line, form, "annotated with a corpus class", "class", site.name, (),
                                   tuple(self._below_all(found)))  # fmt: skip
            if _bound_once_to_sys_modules(func, receiver.id):
                if self.sys_modules_stored:
                    return Hit(path, line, form, "a sys.modules object, and sys.modules is stored into", "any",
                               site.name)  # fmt: skip
                return Hit(path, line, form, "a module object (sys.modules)", "module", site.name)
        why = "a form not read" if site.unread else "an object of no known class"
        return Hit(path, line, form, why, "any", site.name)

    def _walked_class(self, name: str) -> tuple[list[DefKey], list[DefKey]]:
        """The corpus classes a walked-past class *name* is below (through walked-past bases), and those below it
        (through walked-past classes), with every class below them -- by name, fail-closed where names repeat."""
        up: list[DefKey] = []
        seen: set[str] = set()
        todo = [name]
        while todo:
            one = todo.pop()
            if one in seen:
                continue
            seen.add(one)
            for node in self.past_classes.get(one, []):
                for base in node.bases:
                    base_name = ast.unparse(base).split("[")[0].rsplit(".", 1)[-1]
                    for key in self.by_name.get(base_name, []):
                        order = self.mro(key)
                        up.extend(order if order is not None else [key])
                    if base_name in self.past_classes:
                        todo.append(base_name)
        walked_below = {name}
        grew = True
        while grew:
            grew = False
            for one, nodes in self.past_classes.items():
                if one not in walked_below and any(
                    ast.unparse(base).split("[")[0].rsplit(".", 1)[-1] in walked_below for node in nodes for base in node.bases
                ):
                    walked_below.add(one)
                    grew = True
        direct = [key for key, node in self.class_nodes.items()
                  if any(ast.unparse(base).split("[")[0].rsplit(".", 1)[-1] in walked_below for base in node.bases)]  # fmt: skip
        return list(dict.fromkeys(up)), self._below_all(direct)

    def _below_all(self, classes: Iterable[DefKey]) -> list[DefKey]:
        out: list[DefKey] = []
        for one in classes:
            below, unresolved = self.runs_as(one)
            out.extend([one, *below, *unresolved])
        return list(dict.fromkeys(out))

    @staticmethod
    def _in(dotted: str, modules: set[str]) -> bool:
        """Whether *dotted* (a module, or a name in one) is one of *modules*."""
        return any(dotted == one or dotted.startswith(one + ".") for one in modules)

    # --- walked-past-sql ---

    def _sql(self) -> Premise:
        hits: list[Hit] = []
        for module, tree in self.past:
            path = getattr(module, "path", str(module))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    for match in SQL_WRITE.finditer(node.value):
                        table = next((one for one in match.groups()[1:] if one), None)
                        hits.append(Hit(path, node.lineno, match.group(1).split()[0].upper(), "a table write's text",
                                        "column", table=table))  # fmt: skip
                    fragment = SQL_FRAGMENT.search(node.value)
                    if fragment is not None and not SQL_WRITE.search(node.value):
                        hits.append(Hit(path, node.lineno, fragment.group(1).split()[0].upper(),
                                        "a text ending in a table write's keyword (joined to another)", "column"))  # fmt: skip
        return Premise(WALKED_PAST_SQL, "fails" if hits else "holds", len(self.past), tuple(hits))

    # --- plugin-interface ---

    def _plugin(self) -> Premise:
        site: Optional[tuple[str, int]] = None
        for module, tree in self.past:
            if getattr(module, "path", str(module)) != PLUGIN_FILE:
                continue
            parents = {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
            for one in stores.store_sites(tree):
                func, _cls = _enclosing(one.node, parents)
                if func is not None and _qualname(func, parents) == PLUGIN_FUNCTION and one.name is None:
                    site = (PLUGIN_FILE, getattr(one.node, "lineno", 0))
        if site is None:
            return Premise(PLUGIN_INTERFACE, "holds", 0)  # no such store on this pin: nothing rests on it
        if not self._callers_kept():
            return Premise(PLUGIN_INTERFACE, "fails", 1, (Hit(site[0], site[1], "setattr",
                           "get_plugin has a caller other than the agent's _setup_instances", "any"),), site)  # fmt: skip
        capable = self._capable()
        return Premise(PLUGIN_INTERFACE, "holds", 1, (Hit(site[0], site[1], "setattr", "a plugin instance", "class", None,
                       (), tuple(capable)),), site, tuple(capable))  # fmt: skip

    def _callers_kept(self) -> bool:
        """Whether every call of a get_plugin, and every reference to PluginFactory, in a module that names the
        factory, is in MsgProcAgentBase._setup_instances."""
        for tree in self.every:
            names_factory = any(_names_factory(node) for node in ast.walk(tree))
            if not names_factory:
                continue
            parents = {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
            for node in ast.walk(tree):
                use = (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get_plugin") or (
                    isinstance(node, ast.Name) and node.id == "PluginFactory" and isinstance(node.ctx, ast.Load)
                ) or (isinstance(node, ast.Attribute) and node.attr == "PluginFactory" and isinstance(node.ctx, ast.Load))  # fmt: skip
                if not use:
                    continue
                func, _cls = _enclosing(node, parents)
                if func is None or _qualname(func, parents) != PLUGIN_CALLER:
                    return False
                if not _factory_kept(func):
                    return False
        return True

    def _capable(self) -> list[DefKey]:
        """The corpus classes whose MRO has every plugin method, and those whose MRO is not read."""
        out = []
        for key in self.class_nodes:
            order = self.mro(key)
            if order is None:
                out.append(key)
                continue
            methods = {st.name for one in order if one in self.class_nodes for st in self.class_nodes[one].body
                       if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef))}  # fmt: skip
            if all(name in methods for name in PLUGIN_METHODS):
                out.append(key)
        return out


# --- reading writers_of against the premises ---


def opening(premises: Iterable[Premise], name: str, owner: Any, family: set[Any]) -> list[str]:
    """The premises whose hits may write the attribute *name* of *owner* (its writers_of family *family*)."""
    found = []
    for one in premises:
        for hit in one.hits:
            if hit.name is not None and hit.name != name:
                continue
            if hit.on == "any":
                pass
            elif hit.on == "module":
                if not isinstance(owner, Module) and type(owner).__name__ != "OutsideType":
                    continue
            elif hit.on == "column":
                if not isinstance(owner, DefKey):
                    continue
            elif hit.on == "class":
                if owner not in hit.classes and not (set(hit.objects) & family):
                    continue
            found.append(one.premise)
            break
    return found


def premise_from_json(value: Mapping[str, Any], table: Optional[Any] = None) -> Premise:
    """The Premise *value* writes (:func:`premise_json`'s inverse; M3 row 2).  Its text is not read back: the key's own
    (:data:`TEXTS`) stands.  Raises :class:`~bamboo.codemap.core.keys.KeyFormError` on a field it does not know."""
    fields, held = {"premise", "state", "files", "text", "hits"}, set(value)
    if not fields <= held <= fields | {"site", "capable"} or value["premise"] not in TEXTS:
        raise KeyFormError(f"a write premise: {value.get('premise')!r} with the fields {sorted(held)}")

    def defs(rows: Iterable[Any]) -> tuple[DefKey, ...]:
        return tuple(cast(DefKey, from_json(one, "DefKey", table)) for one in rows)

    hits = []
    for one in value["hits"]:
        needed = {"file", "line", "form", "why", "on"}
        if not needed <= set(one) <= needed | {"name", "classes", "objects", "table"}:
            raise KeyFormError(f"a write premise's hit: fields {sorted(one)}")
        hits.append(Hit(one["file"], one["line"], one["form"], one["why"], one["on"], one.get("name"),
                        defs(one.get("classes", ())), defs(one.get("objects", ())), one.get("table")))  # fmt: skip
    site = value.get("site")
    return Premise(value["premise"], value["state"], value["files"], tuple(hits),
                   (site["file"], site["line"]) if site is not None else None,
                   defs(value.get("capable", ())))  # fmt: skip


def premise_json(premise: Premise, table: Optional[Any] = None) -> dict[str, Any]:
    def key(one: Any) -> Any:
        return to_json(one, table)

    out: dict[str, Any] = {"premise": premise.premise, "state": premise.state, "files": premise.files,
                           "text": TEXTS[premise.premise], "hits": []}  # fmt: skip
    for hit in premise.hits:
        one: dict[str, Any] = {"file": hit.file, "line": hit.line, "form": hit.form, "why": hit.why, "on": hit.on}
        if hit.name is not None:
            one["name"] = hit.name
        if hit.classes:
            one["classes"] = [key(c) for c in hit.classes]
        if hit.objects:
            one["objects"] = [key(c) for c in hit.objects]
        if hit.table is not None:
            one["table"] = hit.table
        out["hits"].append(one)
    if premise.site is not None:
        out["site"] = {"file": premise.site[0], "line": premise.site[1]}
    if premise.capable:
        out["capable"] = [key(c) for c in premise.capable]
    return out


# --- helpers ---


def _names_factory(node: ast.AST) -> bool:
    """Whether *node* names the plugin factory: any import of its module (``import ...plugin_factory [as x]``,
    ``from ... import plugin_factory``, ``from ...plugin_factory import ...``), or ``PluginFactory`` by name or
    attribute (R755 2)."""
    if isinstance(node, ast.Import):
        return any(one.name.split(".")[-1] == "plugin_factory" for one in node.names)
    if isinstance(node, ast.ImportFrom):
        return (node.module or "").split(".")[-1] == "plugin_factory" or any(
            one.name in ("plugin_factory", "PluginFactory") for one in node.names
        )
    return (isinstance(node, ast.Name) and node.id == "PluginFactory") or (
        isinstance(node, ast.Attribute) and node.attr == "PluginFactory"
    )


def _factory_kept(func: ast.AST) -> bool:
    """Whether every name *func* binds to a ``PluginFactory()`` is used there only as the receiver of
    ``.get_plugin(...)`` (R758): a factory handed out could reach a get_plugin call in a module that never names it."""
    parents = {id(child): node for node in ast.walk(func) for child in ast.iter_child_nodes(node)}
    names: set[str] = set()
    for node in ast.walk(func):
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                and ((isinstance(node.value.func, ast.Name) and node.value.func.id == "PluginFactory")
                     or (isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "PluginFactory"))):  # fmt: skip
            for target in node.targets:
                if not isinstance(target, ast.Name):
                    return False  # stored on an object or unpacked: handed out
                names.add(target.id)
    for node in ast.walk(func):
        if isinstance(node, ast.Name) and node.id in names and isinstance(node.ctx, ast.Load):
            attribute = parents.get(id(node))
            call = parents.get(id(attribute)) if attribute is not None else None
            if not (isinstance(attribute, ast.Attribute) and attribute.attr == "get_plugin" and attribute.value is node
                    and isinstance(call, ast.Call) and call.func is attribute):  # fmt: skip
                return False
    return True


def _dotted(path: str) -> str:
    dotted = path[:-3] if path.endswith(".py") else path
    dotted = dotted.replace("/", ".")
    return dotted[: -len(".__init__")] if dotted.endswith(".__init__") else dotted


def _imports(tree: ast.AST) -> dict[str, str]:
    """A module's imported names: the bound name to the dotted name it binds."""
    out: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for one in node.names:
                if one.asname:
                    out[one.asname] = one.name
                else:
                    head = one.name.split(".")[0]
                    out.setdefault(head, head)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for one in node.names:
                out[one.asname or one.name] = f"{node.module}.{one.name}"
    return out


def _enclosing(node: ast.AST, parents: dict[int, ast.AST]) -> tuple[Optional[ast.AST], Optional[ast.ClassDef]]:
    """The innermost function holding *node*, and the class whose method it is (None where it is no method)."""
    func = None
    here = parents.get(id(node))
    while here is not None:
        if isinstance(here, (ast.FunctionDef, ast.AsyncFunctionDef)) and func is None:
            func = here
            outer = parents.get(id(here))
            return func, outer if isinstance(outer, ast.ClassDef) else None
        here = parents.get(id(here))
    return None, None


def _qualname(func: ast.AST, parents: dict[int, ast.AST]) -> str:
    names = [getattr(func, "name", "")]
    here = parents.get(id(func))
    while here is not None:
        if isinstance(here, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.append(here.name)
        here = parents.get(id(here))
    return ".".join(reversed(names))


def _first_parameter(func: ast.AST) -> Optional[str]:
    args = getattr(func, "args", None)
    if args is None:
        return None
    first = (args.posonlyargs + args.args)[:1]
    return first[0].arg if first else None


def _annotation(func: ast.AST, name: str) -> Optional[ast.expr]:
    args = getattr(func, "args", None)
    if args is None:
        return None
    for one in [*args.posonlyargs, *args.args, *args.kwonlyargs]:
        if isinstance(one, ast.arg) and one.arg == name:
            annotation: Optional[ast.expr] = one.annotation
            return annotation
    return None


def _bound_once_to_sys_modules(func: ast.AST, name: str) -> bool:
    """Whether *name* is bound exactly once in *func*, by ``name = sys.modules[...]`` (R754 C)."""
    binds = [n for n in ast.walk(func) if isinstance(n, ast.Name) and n.id == name and not isinstance(n.ctx, ast.Load)]
    if len(binds) != 1:
        return False
    for node in ast.walk(func):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and node.targets[0] is binds[0]
                and isinstance(node.value, ast.Subscript) and _is_sys_modules(node.value.value)):  # fmt: skip
            return True
    return False


def _is_sys_modules(node: ast.AST) -> bool:
    return isinstance(node, ast.Attribute) and node.attr == "modules" and isinstance(node.value, ast.Name) and node.value.id == "sys"


def _stores_into_sys_modules(tree: ast.AST) -> bool:
    """A store into ``sys.modules`` itself: a subscript store or del, a changing method, or a rebinding."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and not isinstance(node.ctx, ast.Load) and _is_sys_modules(node.value):
            return True
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and _is_sys_modules(node.func.value)
                and node.func.attr in ("update", "setdefault", "pop", "popitem", "clear", "__setitem__")):  # fmt: skip
            return True
        if isinstance(node, ast.Attribute) and node.attr == "modules" and not isinstance(node.ctx, ast.Load) and (
            isinstance(node.value, ast.Name) and node.value.id == "sys"
        ):
            return True
    return False
