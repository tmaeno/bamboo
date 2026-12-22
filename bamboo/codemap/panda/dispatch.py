"""The definitions PanDA's server runs for a request by the method's name (R858 3, R860, R864, R865): callers_of
lists no caller for them that a call spells, so each gets a request-kind stop naming the dispatch site, the HTTP
boundary -- a walk through it ends "came in by a request" rather than at an inline sibling's call.

Read from the source, no premise:

- v1 (``pandaserver/server/panda.py``, ``getattr(module, method_name)``): the modules ``module_mapping``'s literal
  names, each bound in panda.py by an import, and in each the definitions panda.py's ``extract_allowed_methods(m)``
  keeps.  Its rule -- the module's own top-level functions, public, not ``init_task_buffer`` -- is read here only
  while that function's body is the known one (:data:`KNOWN_RULES`, by :func:`columnmethods.body_hash`); another body
  widens the module's reach to every top-level definition (R864 1).
- v0 (``globals()[method_name]``): the names of ``srvcore/allowed_methods.py``'s literal lists, each resolved in
  panda.py's module scope (its own defs, its ``from ... import`` names).  A list not a literal, or a name not
  resolved, widens to every top-level definition of ``userinterface/UserIF.py``.
- MCP (``pandaserver/pandamcp/mcp_main.py``, ``getattr(api_module, func_name)`` handed to ``create_tool``): the
  names come from a deployment file, so every top-level name of the ``*_api`` modules under ``pandaserver/`` that
  resolves to a corpus definition, imported ones included (R864 1's widening, fail-closed).
- ``module_mapping`` not found, or not one dict literal of dict literals: every top-level definition of
  ``pandaserver/api`` and of UserIF.

A class reached gets the stop on its own ``__init__`` (a request may construct it).  The stop text is
``request:dispatched by name at <path>:<line>`` per dispatch site; the dispatch sites are the non-constant
``getattr`` / ``globals()[...]`` reads of panda.py and mcp_main.py, and a file with none is named by its path alone.
"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Mapping, Optional

from bamboo.codemap.core.corpus import KEY_ATTRIBUTE, DefIndex, base_name
from bamboo.codemap.core.keys import DefKey
from bamboo.codemap.core.view import HELD
from bamboo.codemap.panda.columnmethods import body_hash

PANDA = "pandaserver/server/panda.py"
MCP = "pandaserver/pandamcp/mcp_main.py"
USERIF = "pandaserver/userinterface/UserIF.py"
ALLOWED = "pandaserver/srvcore/allowed_methods.py"
API_PACKAGE = "pandaserver/api/"
RULE = "extract_allowed_methods"
#: extract_allowed_methods' body hashes this reader knows, with the rule each says (R864 1).
KNOWN_RULES = {"8cb3de88": "the module's own top-level functions, public, not init_task_buffer"}
STOP = "request:dispatched by name at"
#: The kinds of dispatch read: v1 and MCP by ``getattr``, v0 by ``globals()``; a reach widened for a shape not read
#: names both.
GETATTR, GLOBALS = "getattr", "globals"


def _defs(tree: ast.Module) -> dict[str, ast.AST]:
    """A module's top-level definitions by name."""
    kinds = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    return {node.name: node for node in tree.body if isinstance(node, kinds)}


def _module_path(dotted: str, paths: set[str]) -> Optional[str]:
    base = dotted.replace(".", "/")
    for one in (f"{base}.py", f"{base}/__init__.py"):
        if one in paths:
            return one
    return None


def _imports(tree: ast.Module, paths: set[str]) -> dict[str, tuple[str, Optional[str]]]:
    """A module's top-level ``from ... import`` names: bound name -> (the module's path, the attribute or None where
    the name is the module itself)."""
    found: dict[str, tuple[str, Optional[str]]] = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                bound = alias.asname or alias.name
                sub = _module_path(f"{node.module}.{alias.name}", paths)
                if sub is not None:
                    found[bound] = (sub, None)
                else:
                    owner = _module_path(node.module, paths)
                    if owner is not None:
                        found[bound] = (owner, alias.name)
    return found


def _sites(tree: ast.AST) -> dict[str, list[int]]:
    """The lines of a module's non-constant reads by name, by kind: ``getattr(x, n)`` and ``globals()[n]``."""
    lines: dict[str, set[int]] = {GETATTR: set(), GLOBALS: set()}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" \
                and len(node.args) > 1 and not isinstance(node.args[1], ast.Constant):  # fmt: skip
            lines[GETATTR].add(node.lineno)
        elif isinstance(node, ast.Subscript) and ast.unparse(node.value) == "globals()" \
                and not isinstance(node.slice, ast.Constant):  # fmt: skip
            lines[GLOBALS].add(node.lineno)
    return {kind: sorted(found) for kind, found in lines.items()}


class _Reach:
    """The definitions one dispatch reaches, keyed by DefKey (a class's: the ``__init__`` its construction resolves to,
    its own else each base's by name, every class of the name: a superset, as core.view's INIT_VALUE; R877)."""

    def __init__(self, index: DefIndex) -> None:
        self.index = index
        self.paths = {module.path: module for module in index.trees}
        self.found: dict[DefKey, set[str]] = {}
        #: The dispatch kinds the definitions added now are reached by.
        self.kinds: tuple[str, ...] = (GETATTR,)
        self.counts: Counter = Counter()
        self._classes: Optional[dict[str, list[tuple[DefKey, ast.ClassDef]]]] = None

    def tree(self, path: str) -> Optional[ast.Module]:
        module = self.paths.get(path)
        return self.index.trees.get(module) if module is not None else None

    def add(self, path: str, name: str) -> bool:
        module = self.paths.get(path)
        tree = self.tree(path)
        if module is None or tree is None:
            return False
        node = _defs(tree).get(name)
        if node is None:
            imported = _imports(tree, set(self.paths)).get(name)
            if imported is not None and imported[1] is not None:
                return self.add(imported[0], imported[1])
            return False
        key = DefKey(module, name)
        if isinstance(node, ast.ClassDef):
            for init in self._inits((key, node), ()):
                self.found.setdefault(init, set()).update(self.kinds)
            self.counts["classes"] += 1
        elif key in self.index.records:
            self.found.setdefault(key, set()).update(self.kinds)
        return True

    def _inits(self, cls: tuple[DefKey, ast.ClassDef], seen: tuple[DefKey, ...]) -> set[DefKey]:
        """The ``__init__`` defs constructing the class at *cls* may run, resolved upward by base names."""
        key, node = cls
        if key in seen:
            return set()
        init = DefKey(key.module, f"{key.qualname}.__init__")
        if init in self.index.records:
            return {init}
        if self._classes is None:
            self._classes = {}
            for tree in self.index.trees.values():
                for one in ast.walk(tree):
                    held = getattr(one, KEY_ATTRIBUTE, None)
                    if isinstance(one, ast.ClassDef) and isinstance(held, DefKey):
                        self._classes.setdefault(one.name, []).append((held, one))
        found: set[DefKey] = set()
        for base in node.bases:
            name = base_name(base)
            for other in self._classes.get(name, ()):
                found |= self._inits(other, (*seen, key))
        return found

    def every(self, path: str, imported: bool = False) -> None:
        tree = self.tree(path)
        if tree is None:
            return
        for name in _defs(tree):
            self.add(path, name)
        if imported:
            for owner, attribute in _imports(tree, set(self.paths)).values():
                if attribute is not None:
                    self.add(owner, attribute)


def _rule_known(reach: _Reach, imports: Mapping[str, tuple[str, Optional[str]]]) -> bool:
    """Whether panda.py's extract_allowed_methods is the known body."""
    where = imports.get(RULE)
    tree = reach.tree(where[0]) if where is not None else None
    node = _defs(tree).get(RULE) if tree is not None else None
    return isinstance(node, ast.FunctionDef) and body_hash(node, "") in KNOWN_RULES


def _literal_names(tree: Optional[ast.Module], target: str) -> Optional[list[str]]:
    """The strings of the list displays a module assigns or adds to *target*; None where one is not a literal."""
    if tree is None:
        return None
    names: list[str] = []
    for node in tree.body:
        value = None
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == target for t in node.targets):
            value = node.value
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == target:
            value = node.value
        if value is None:
            continue
        if not isinstance(value, (ast.List, ast.Tuple)):
            return None
        for one in value.elts:
            if not (isinstance(one, ast.Constant) and isinstance(one.value, str)):
                return None
            names.append(one.value)
    return names


def _entries(display: Optional[ast.expr]) -> Optional[list[dict[str, ast.expr]]]:
    """``module_mapping``'s entries (each ``{"module": ..., "allowed_methods": ...}``), where its display is a dict
    of dicts of dicts; None where it is not."""
    if not isinstance(display, ast.Dict):
        return None
    entries: list[dict[str, ast.expr]] = []
    for version in display.values:
        if not isinstance(version, ast.Dict):
            return None
        for entry in version.values:
            if not isinstance(entry, ast.Dict):
                return None
            entries.append({key.value: value for key, value in zip(entry.keys, entry.values, strict=True)
                            if isinstance(key, ast.Constant) and isinstance(key.value, str)})  # fmt: skip
    return entries


def _panda(reach: _Reach) -> None:
    """v1 and v0's reach, widened where the source is not the shape read."""
    tree = reach.tree(PANDA)
    if tree is None:
        return
    imports = _imports(tree, set(reach.paths))
    mapping = next((node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "module_mapping"),
                   None)  # fmt: skip
    display = next((node.value for node in ast.walk(mapping) if isinstance(node, (ast.Assign, ast.AnnAssign))
                    and isinstance(node.value, ast.Dict)), None) if mapping is not None else None  # fmt: skip
    entries = _entries(display)
    if entries is None:  # not the shape read: everything the dispatch may name, by either kind
        reach.counts["widened: module_mapping not read"] += 1
        reach.kinds = (GETATTR, GLOBALS)
        for path in reach.paths:
            if path.startswith(API_PACKAGE):
                reach.every(path)
        reach.every(USERIF)
        return
    known = _rule_known(reach, imports)
    reach.counts["rule known" if known else "widened: rule unknown"] += 1
    assigned = {t.id: node.value for node in tree.body if isinstance(node, ast.Assign) for t in node.targets
                if isinstance(t, ast.Name)}  # fmt: skip
    for fields in entries:
        module, allowed = fields.get("module"), fields.get("allowed_methods")
        reach.kinds = (GETATTR,)
        if isinstance(module, ast.Constant) and module.value is None:  # v0: panda.py's globals by the allowed names
            reach.kinds = (GLOBALS,)
            listed = None
            if isinstance(allowed, ast.Name) and allowed.id in imports:
                listed = _literal_names(reach.tree(imports[allowed.id][0]), imports[allowed.id][1] or allowed.id)
            if listed is None:
                reach.counts["widened: v0 list not literal"] += 1
                reach.every(USERIF)
                continue
            for name in listed:
                if not (reach.add(PANDA, name)):
                    reach.counts["widened: v0 name not resolved"] += 1
                    reach.every(USERIF)
            continue
        if not isinstance(module, ast.Name) or module.id not in imports or imports[module.id][1] is not None:
            reach.counts["widened: v1 module not read"] += 1
            for path in reach.paths:
                if path.startswith(API_PACKAGE):
                    reach.every(path)
            continue
        path = imports[module.id][0]
        call = assigned.get(allowed.id) if isinstance(allowed, ast.Name) else None
        ruled = known and isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == RULE \
            and len(call.args) == 1 and isinstance(call.args[0], ast.Name) and call.args[0].id == module.id  # fmt: skip
        module_tree = reach.tree(path)
        if module_tree is None:
            continue
        reach.counts["v1 modules"] += 1
        for name, node in _defs(module_tree).items():
            if ruled and (isinstance(node, ast.ClassDef) or name.startswith("_") or name == "init_task_buffer"):
                continue
            reach.add(path, name)


def _mcp(reach: _Reach) -> None:
    """MCP's reach: every top-level name of the ``*_api`` modules under pandaserver/, imported ones included."""
    if reach.tree(MCP) is None:
        return
    for path in sorted(reach.paths):
        if path.startswith("pandaserver/") and path.rsplit("/", 1)[-1].endswith("_api.py"):
            reach.counts["mcp modules"] += 1
            reach.every(path, imported=True)


#: The dated premise that MCP is not deployed (design d1 7.2; the owner's word of 2026-12-18 and the s7 yes).
MCP_DATED = "mcp-dated"


#: The prefix of MCP's dispatch stops (``request:dispatched by name at pandaserver/pandamcp/mcp_main.py:<line>``).
MCP_STOP = f"{STOP} {MCP}"


def is_mcp_stop(stop: str) -> bool:
    """mcp-dated's rule (design hand-ins d2 section 2): whether *stop* is one of MCP's dispatch stops, which a reader
    drops where the build's status for mcp-dated is held; panda.py's stops are not.  bamboo.codemap.panda.view
    registers it with core.view."""
    return stop.startswith(MCP_STOP)


def pinned_status(facts: Any, key: str, source_root: Optional[Path]) -> str:
    """The build's status for the premise *key* whose pins are files of the source (the dated MCP premise, s7 ask 1, the
    querier's 2a / 2b, the auditor's R1011; the deployment's facts on its logging, panda.logfiles.FACT_KEYS), which the
    dump records in hand_ins.premise_status and the build logs: ``held`` where the premise-facts input (*facts*,
    core.bounds.PremiseFacts) names *key* and every file it is pinned to has its recorded sha256 under
    *source_root*; else ``not given``, ``pin changed: no pin read`` (the premise has no pins, or the build no source
    root) or ``pin changed: <path>`` (that file missing or of another sha256), each of which drops nothing.  No stop
    drops at build time (design hand-ins d2): a reader applies :func:`is_mcp_stop` where this is held."""
    import hashlib

    premise = facts.premises.get(key) if facts is not None else None
    if premise is None:
        return "not given"
    if not premise.pins or source_root is None:
        return "pin changed: no pin read"
    for path, sha in premise.pins:
        held = Path(source_root) / path
        if not held.is_file() or hashlib.sha256(held.read_bytes()).hexdigest() != sha:
            return f"pin changed: {path}"
    return HELD


def mcp_status(facts: Any, source_root: Optional[Path]) -> str:
    """:func:`pinned_status` of :data:`MCP_DATED`."""
    return pinned_status(facts, MCP_DATED, source_root)


def mcp_defs(unnamed: Mapping[DefKey, Sequence[str]]) -> int:
    """How many definitions hold one of MCP's dispatch stops (:func:`is_mcp_stop`): what a reader may drop where
    mcp-dated is held, for the build's log."""
    return sum(1 for stops in unnamed.values() if any(is_mcp_stop(one) for one in stops))


def dispatched(index: DefIndex) -> tuple[dict[DefKey, tuple[str, ...]], dict[str, int]]:
    """Each definition a request may run by name, with its request-kind stops (one per dispatch site of the file
    that reaches it), and the counts the build logs."""
    stops: dict[DefKey, list[str]] = {}
    counts: Counter = Counter()
    for path, read in ((PANDA, _panda), (MCP, _mcp)):
        reach = _Reach(index)
        read(reach)
        counts.update({f"{path.rsplit('/', 1)[-1]}: {k}": v for k, v in reach.counts.items()})
        tree = reach.tree(path)
        if tree is None:
            continue
        lines = _sites(tree)
        texts = {kind: [f"{STOP} {path}:{line}" for line in found] or [f"{STOP} {path}"]
                 for kind, found in lines.items()}  # fmt: skip
        counts[f"{path.rsplit('/', 1)[-1]}: defs"] = len(reach.found)
        for key, kinds in reach.found.items():
            held = stops.setdefault(key, [])
            held.extend(one for kind in sorted(kinds) for one in texts[kind] if one not in held)
    return {key: tuple(sorted(one)) for key, one in stops.items()}, dict(sorted(counts.items()))


#: The dispatching functions' body hashes this reader knows (R876 1): panda.py's application, which looks the method
#: up by its name -- ``getattr(module, method_name)`` over module_mapping, ``globals()[method_name]`` over the allowed
#: names -- and calls the result.  Another body is not exempt: its calls by name go to core.byname like any other.
KNOWN_DISPATCHERS = {"c4ba9825": "panda.py's application: the request dispatch by the method's name"}


def dispatching(index: DefIndex) -> set[DefKey]:
    """The functions of panda.py that hold a dispatch site and whose body is a known dispatcher: their calls by name
    are the request dispatch, stopped by :func:`dispatched`, so core.byname leaves them out.  The exemption rests on
    the same reading as the stops; a changed body drops it (R876 1)."""
    found: set[DefKey] = set()
    for module, tree in index.trees.items():
        if module.path != PANDA:
            continue
        for node in ast.walk(tree):
            key = getattr(node, KEY_ATTRIBUTE, None)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and isinstance(key, DefKey) \
                    and any(lines for lines in _sites(node).values()) \
                    and body_hash(node, "") in KNOWN_DISPATCHERS:  # type: ignore[arg-type]  # fmt: skip
                found.add(key)
    return found


__all__ = ["KNOWN_DISPATCHERS", "KNOWN_RULES", "STOP", "dispatched", "dispatching"]
