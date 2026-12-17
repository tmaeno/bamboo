"""PanDA's forwarders (core.callfacts.FORWARDERS): a call to a near end crosses to another process, and the far end
runs the method by its name (R868 - R875).  Three readings:

- **The writer census** (R868 2, R884 3): each far end dispatches names written only by its own near end, so the
  command it runs is a call the parent spelled -- listed in callers_of where it is placed, else a ``missed:`` stop --
  and the far end's ``getattr`` is exempt from core.byname.  Each channel's writers are read broadly: every
  ``CommandObject(...)``, every ``"methodName"`` key written, every ``bridge_send(...)`` (ConBridge's child answers
  through ``bridge_sendError`` / ``bridge_sendResponse``, named as no command).  A writer found elsewhere is warned of,
  and that far end is not exempt.  Function bodies are read; module-level code and class bodies are not (a named
  limit, as core.byname's).
- **The relay marks** (R869, R873): a caller entry of a relayed call names its rule and the far end's site
  (:attr:`bamboo.codemap.core.view.Caller.relayed`).  A missing mark reads "no relay known", never "same process".
  Each rule's copy-back:

  - ``panda:jedi-taskbuffer-pipe`` (JEDI's command pipe, a call placed by calls.RULE_PIPE): the arguments are pickled
    to the child; its result comes back as a copy; the parent's arguments are unchanged.
  - ``panda:conbridge-socket if panda_config.usedbtimeout`` (a call on a DBProxy the pool hands out, and pin j's
    TaskBuffer forwarding in process to one, calls.RULE_FORWARDED_IN_PROCESS): DBProxyPool hands out a ConBridge
    when the deployment's ``panda_config.usedbtimeout`` is true -- a fact not in the source, so the mark is
    conditional.  Then the name and arguments are pickled over a socket, and ConBridge copies the child's changes
    back into the parent's arguments by type (``copyChanges`` / ``copyTbObjChanges``): a list refilled with the new
    elements; a dict's keys overwritten, none deleted; a JobSpec / FileSpec / DatasetSpec's state restored; any other
    object untouched.
- **The pool's proxies**: the call sites on a local bound from a call placed at ``DBProxyPool.get`` (a with-item) or
  ``DBProxyPool.getProxy`` (an assign), called as ``local.m(...)`` in the same function.  A proxy handed on to another
  function is not followed (a named limit: today only ``putProxy``, which calls nothing on it).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Callable, Iterable

from bamboo.codemap.core import calls as C
from bamboo.codemap.core.callfacts import FORWARDERS
from bamboo.codemap.core.callsites import CallSite
from bamboo.codemap.core.corpus import KEY_ATTRIBUTE, DefIndex, span_of
from bamboo.codemap.core.keys import DefKey, Module, SiteKey

PIPE = "panda:jedi-taskbuffer-pipe"
CONBRIDGE = "panda:conbridge-socket if panda_config.usedbtimeout"
POOL = "pandaserver/taskbuffer/DBProxyPool.py"
POOL_GETTERS = frozenset({"DBProxyPool.get", "DBProxyPool.getProxy"})
CONBRIDGE_END = "pandaserver/taskbuffer/ConBridge.py::ConBridge.bridge_run"
PIPE_END = "pandajedi/jedicore/Interaction.py::CommandReceiveInterface.start"
if C.RULE_PIPE != PIPE:
    raise RuntimeError("the pipe's relay rule is the resolver's RULE_PIPE, one name for the one fact")


def _is_command(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "CommandObject"


def _is_method_name(node: ast.AST) -> bool:
    if isinstance(node, ast.Dict):
        return any(isinstance(key, ast.Constant) and key.value == "methodName" for key in node.keys)
    return isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store) and \
        isinstance(node.slice, ast.Constant) and node.slice.value == "methodName"  # fmt: skip


def _is_send(node: ast.AST) -> bool:
    """Any ``bridge_send(...)`` call: what the socket carries, a name or anything else (R884 3)."""
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "bridge_send"


_CONBRIDGE = "pandaserver/taskbuffer/ConBridge.py::ConBridge"
#: Each far end -> the form that writes to the channel it reads, the definition expected to write its commands, and
#: the definitions known to write the channel otherwise (each named: no command).
WRITERS: dict[str, tuple[str, Callable[[ast.AST], bool], str, frozenset[str]]] = {
    PIPE_END: ("CommandObject(...)", _is_command, "pandajedi/jedicore/Interaction.py::MethodClass.__call__",
               frozenset()),
    "pandaserver/taskbuffer/TaskBufferInterface.py::TaskBufferInterface.thread_run": (
        '"methodName" written', _is_method_name,
        "pandaserver/taskbuffer/TaskBufferInterface.py::TaskBufferMethod.__call__", frozenset()),
    # the near end sends the name and the arguments; the child's two senders answer, child -> parent: a status and
    # a result, never a command
    CONBRIDGE_END: ("bridge_send(...)", _is_send, f"{_CONBRIDGE}.bridge_masterMethod.__call__",
                    frozenset({f"{_CONBRIDGE}.bridge_sendError", f"{_CONBRIDGE}.bridge_sendResponse"})),
}  # fmt: skip
if set(WRITERS) != set(FORWARDERS):
    raise RuntimeError("every forwarder's far end has its writer census")


@dataclass
class Relays:
    """What :func:`census` read, for the build to hand to Sites and to log."""

    exempt: set[DefKey] = field(default_factory=set)
    warnings: list[str] = field(default_factory=list)
    rules: dict[str, str] = field(default_factory=dict)
    sites: dict[SiteKey, str] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)


def _own(func: ast.AST) -> Iterable[ast.AST]:
    pending = list(ast.iter_child_nodes(func))
    while pending:
        node = pending.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            pending.extend(ast.iter_child_nodes(node))


def _functions(trees: Iterable[tuple[Module, ast.Module]]) -> Iterable[tuple[Module, ast.AST, str]]:
    """Each function with its ``path::qualname``, by the definition index's key where the tree has one."""
    for module, tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                key = getattr(node, KEY_ATTRIBUTE, None)
                name = f"{module.path}::{key.qualname}" if isinstance(key, DefKey) else f"{module.path}::?{node.name}"
                yield module, node, name


def _far_site(index: DefIndex, far: str) -> str:
    """The far end's dispatch site, ``path:line`` of its non-constant getattr (its path alone where none is read)."""
    path = far.partition("::")[0]
    for module, func, name in _functions(index.trees.items()):
        if name == far:
            for node in _own(func):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" \
                        and len(node.args) > 1 and not isinstance(node.args[1], ast.Constant):  # fmt: skip
                    return f"{module.path}:{node.lineno}"
    return path


def census(index: DefIndex, past: Iterable[tuple[Module, ast.Module]], found: Iterable[CallSite]) -> Relays:
    """The writer census, the relay rules' marks, and the pool proxies' call sites (module docstring)."""
    result = Relays()
    trees = [*index.trees.items(), *past]
    writers: dict[str, list[str]] = {far: [] for far in WRITERS}
    for _module, func, name in _functions(trees):
        for node in _own(func):
            for far, (_form, test, _expected, _answers) in WRITERS.items():
                if test(node):
                    writers[far].append(name)
    for far, (form, _test, expected, answers) in WRITERS.items():
        others = sorted({one for one in writers[far] if one != expected and one not in answers})
        result.counts[f"writers of {far.rsplit('::', 1)[-1]}"] = len(writers[far])
        if others or expected not in writers[far]:
            result.warnings.append(f"{far}: {form} written by {others or 'none of ' + expected}")
            continue
        path, _, qualname = far.partition("::")
        module = next((one for one in index.trees if one.path == path), None)
        if module is not None and DefKey(module, qualname) in index.records:
            result.exempt.add(DefKey(module, qualname))
    result.rules = {C.RULE_PIPE: f"{PIPE} at {_far_site(index, PIPE_END)}",
                    C.RULE_FORWARDED_IN_PROCESS: f"{CONBRIDGE} at {_far_site(index, CONBRIDGE_END)}"}  # fmt: skip
    conbridge = f"{CONBRIDGE} at {_far_site(index, CONBRIDGE_END)}"
    getters = {one.site.span for one in found if one.site.kind == "call" and any(
        target.def_.module.path == POOL and target.def_.qualname in POOL_GETTERS
        for outcome in one.outcomes for target in outcome.targets)}  # fmt: skip
    proxies = 0
    for module, func, _name in _functions(index.trees.items()):
        bound: set[str] = set()
        for node in _own(func):
            if isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if isinstance(item.optional_vars, ast.Name) and isinstance(item.context_expr, ast.Call) \
                            and span_of(module, item.context_expr) in getters:  # fmt: skip
                        bound.add(item.optional_vars.id)
            elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) \
                    and span_of(module, node.value) in getters:  # fmt: skip
                bound |= {target.id for target in node.targets if isinstance(target, ast.Name)}
        if not bound:
            continue
        proxies += 1
        for node in _own(func):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and isinstance(node.func.value, ast.Name) and node.func.value.id in bound:  # fmt: skip
                result.sites[SiteKey(span_of(module, node), "call")] = conbridge
    result.counts["functions holding a pool proxy"] = proxies
    result.counts["calls on a pool proxy"] = len(result.sites)
    return result
