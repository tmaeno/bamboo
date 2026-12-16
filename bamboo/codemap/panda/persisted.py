"""Where an attribute store is persisted: spec 11.1 Write.persisted_by / persisted_open (M2 step 4; design d4 3.2
(a)-(c), the auditor's R784).

A store ``b.a = v`` reaches the row when a statement later writes the object's columns: a *flush*.  A flush is a
call of the column method ``valuesMap`` on the object whose map an SQL run hands as its values -- ``varMap =
job.valuesMap(onlyChanged=True)`` beside ``SET {job.bindUpdateChangesExpression()}``, a whole-object INSERT -- or a
snapshot of it a deferred run (sqleval.DeferredCall, the census-read put) takes: the bulk path's
``extracted_sqls["job"] = {"sql": ..., "vars": [job.valuesMap(useSeq=False)]}``, hop "bulk-put"; or one whose items
the run's function copies into the dict the run hands (``for k, v in task.valuesMap(onlyChanged=True).items():
varMap[k] = v`` beside ``SET {task.bindUpdateChangesExpression()}``, ``varMap.update(...)``; R785 2).  The flush's
statements are its run's SQL Writes.

From the store, the reads of the object's binding that the store's binding reaches (FlowView's reaching bindings)
are followed:
- a flush after the store: found, with its statements;
- a ``valuesMap`` call no run reads as a flush: open, "a valuesMap snapshot not read as a run" (step 5 ties a put to
  its run): never empty;
- the object handed to a call, by position or keyword (R785 1): the callee's summary for the parameter it binds
  (arguments_at) -- a class's own ``__init__`` for a class (R785 3) -- what persists it there, transitively, and what
  lets it out; a ``*args`` / ``**kwargs`` parameter is open, as is a ``**`` spread; an open outcome is "an unknown
  call" ("the JEDI pipe left open" for a taskBufferIF call), a closed one "a closed call (its closing)"; a builtin of
  BUILTIN_READERS whose name the module does not bind only reads it (R785 4);
- the one container shape (b): the object in a list display, or appended / extended into a list, the list handed
  whole to a parameter whose summary persists its items (``for x in jobs: ... x.valuesMap()``);
- a method called on it (``job.save()``): the method's summary for its first parameter, as a hand-off (R789 1);
- a plain attribute read or store on it: followed on -- but a read of the stored attribute after the store (here,
  in a callee, a method of it, or getattr) is open: its value may reach a bind, a way not followed (READ_BACK);
- any other use lets it out: open, with that use as the cause (a return, an alias, a field, another container...);
- a use in a nested scope: open.
A read before the store inside a loop that holds the store may run after it on a later pass: it counts as later
(hop "a later pass"; R789 3).

A store on ``self`` in a method is persisted per caller (d4 (d)): its own outcome, not followed here.  So is a store
on an object a parameter holds (R789 2): with no flush here it is "parameter, per caller", never empty, and a flush
here leaves it found-open (its caller may flush it again).  An object the function did not make -- a call's result, a
container's item -- may be shared: SHARED opens it.  An outcome is "found" (statements, no cause), "found, open"
(statements and a cause), "open" (causes only) or "empty" (neither: only an object made here, never let out).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.keys import Binding, DefKey, SiteKey, Span

#: The column method whose map a flush hands its statement (spec 11.1; panda.columnmethods' valuesMap).
FLUSH_METHOD = "valuesMap"
#: The list methods the one container shape follows.
LIST_PUTS = ("append", "extend")
#: The builtins that only read an object handed them (R785 4), where the module does not rebind the name: not
#: setattr / delattr / vars, which change or hand out the object's state.
BUILTIN_READERS = frozenset({"isinstance", "issubclass", "str", "repr", "len", "getattr", "hasattr", "type", "id",
                             "bool", "int", "float", "hash", "format", "print"})  # fmt: skip
#: The rule placing a taskBufferIF call on JediTaskBuffer (the pickle hop, d4 3.2 (a)).
PIPE_RULE = "panda:jedi-taskbuffer-pipe"
_LOOPS = (ast.For, ast.AsyncFor, ast.While)
_NESTED = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef, ast.ListComp, ast.SetComp, ast.DictComp,
           ast.GeneratorExp)  # fmt: skip

FOUND = "found"
FOUND_OPEN = "found, open"
OPEN = "open"
EMPTY = "empty"
SELF_STORE = "self store, per caller"
#: A store on an object a parameter holds: its caller holds the object too and may flush it (R789 2).
PER_CALLER = "parameter, per caller"
#: The cause for an object the function did not make (a call's result, a container's item...): it may be shared, and
#: another holder may flush it (R789 2; same_object is M11's).
SHARED = "an object from a call / a container (may be shared)"
#: The stored attribute read again after the store (here, in a callee or a method of it): its value may reach a bind
#: or another object, which the rule does not follow.
READ_BACK = "the stored attribute read back (may reach a bind)"


@dataclass
class Reached:
    """What following an object (or a container of objects) reaches: the flushes' statements, the hops taken, and
    the causes that leave the answer open."""

    statements: set = field(default_factory=set)
    hops: set = field(default_factory=set)
    causes: set = field(default_factory=set)

    def add(self, other: "Reached", hop: Optional[str] = None) -> None:
        self.statements |= other.statements
        self.hops |= other.hops
        if hop is not None and other.statements:
            self.hops.add(hop)
        self.causes |= other.causes

    def outcome(self) -> str:
        if self.statements:
            return FOUND_OPEN if self.causes else FOUND
        return OPEN if self.causes else EMPTY


class Persisted:
    """persisted_by over the built views: *view* a FlowView, *calls_from* the sites' calls of a scope, *sql_writes*
    the SQL Writes (their run sites and statements).  *depth*: how many calls deep a summary follows before it is
    open ("too deep")."""

    def __init__(self, view: Any, calls_from: Callable[[Any], list[Any]], sql_writes: Iterable[Any],
                 depth: int = 12) -> None:  # fmt: skip
        self.view = view
        self.calls_from = calls_from
        self.depth = depth
        runs: dict[SiteKey, set] = {}
        for one in sql_writes:
            if one.statement is not None and isinstance(one.site, SiteKey) and one.kind != "select":
                runs.setdefault(one.site, set()).add(one.statement)
        #: span of a valuesMap call -> (the statements its run writes, the hop: "" or "bulk-put")
        self.flushes: dict[Span, tuple[frozenset, str]] = {}
        for site, statements in runs.items():
            for call, hop in self._flushed_maps(site):
                self.flushes[span_of(site.span.module, call)] = (frozenset(statements), hop)
        self._summaries: dict[tuple[DefKey, str, bool, Optional[str]], Reached] = {}
        self._parents: dict[int, dict[int, ast.AST]] = {}
        self._builtins: dict[tuple[Any, str], bool] = {}
        self._store_loops: set[int] = set()
        #: The attribute the store being followed writes: a read of it after the store may carry its value into a
        #: bind or another object, a way the rule does not follow (the querier's empty ask): open, never empty.
        self._attr: Optional[str] = None

    # --- the flushes ---

    def _flushed_maps(self, site: SiteKey) -> list[tuple[ast.Call, str]]:
        """The valuesMap calls whose map the run at *site* hands as its values: its dict argument, or the binding
        reaching it; for a deferred run (the put the census reads, no call at its site), the valuesMap calls inside
        the put, hop "bulk-put"."""
        try:
            node = self.view._expr(site.span)
        except Exception:  # noqa: BLE001 -- a site the view does not hold
            return []
        if not isinstance(node, ast.Call):
            return [(one, "bulk-put") for one in ast.walk(node) if _is_flush_call(one)]  # type: ignore[misc]
        if len(node.args) < 2:
            return []
        given = node.args[1]
        if _is_flush_call(given):
            return [(given, "")]  # type: ignore[list-item]
        if not isinstance(given, ast.Name):
            return []
        found = []
        for binding in self._reaching(site.span.module, given) or ():
            try:
                value = self.view.value_of(binding)
                bound = self.view._expr(value) if isinstance(value, Span) else None
            except Exception:  # noqa: BLE001
                continue
            if isinstance(bound, ast.Call) and _is_flush_call(bound):
                found.append((bound, ""))
        found.extend(self._copied_maps(site, given))
        return found

    def _copied_maps(self, site: SiteKey, given: ast.Name) -> list[tuple[ast.Call, str]]:
        """d4's named flush form (R785 2): a valuesMap call whose items the run's function copies into the dict the
        run hands -- ``for k, v in o.valuesMap(onlyChanged=True).items(): varMap[k] = v`` beside ``SET
        {o.bindUpdateChangesExpression()}`` (updateTask_JEDI), or ``varMap.update(o.valuesMap(...))`` -- the dict's
        store or update reached by a binding that reaches the run."""
        module = site.span.module
        try:
            scope = self.view.function_of(self.view.statement_of(site.span))
            func = self.view.node_of(scope) if scope is not None else None
        except Exception:  # noqa: BLE001
            return []
        runs = set(self._reaching(module, given) or ())
        if func is None or not runs:
            return []
        found: list[tuple[ast.Call, str]] = []
        for node in ast.walk(func):
            if isinstance(node, ast.For) and isinstance(node.iter, ast.Call) and \
                    isinstance(node.iter.func, ast.Attribute) and node.iter.func.attr == "items" and \
                    isinstance(node.iter.func.value, ast.Call) and _is_flush_call(node.iter.func.value):  # fmt: skip
                stores = [one for stmt in node.body for one in ast.walk(stmt) if isinstance(one, ast.Subscript)
                          and isinstance(one.ctx, ast.Store) and isinstance(one.value, ast.Name)
                          and one.value.id == given.id]  # fmt: skip
                if any(runs & set(self._reaching(module, one.value) or ()) for one in stores):  # type: ignore[arg-type]
                    found.append((node.iter.func.value, ""))
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "update" \
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == given.id and node.args \
                    and isinstance(node.args[0], ast.Call) and _is_flush_call(node.args[0]):  # fmt: skip
                if runs & set(self._reaching(module, node.func.value) or ()):
                    found.append((node.args[0], ""))
        return found

    # --- a store ---

    def of(self, write: Any) -> tuple[str, Reached]:
        """The outcome for the assign Write *write* (FOUND / FOUND_OPEN / OPEN / EMPTY / SELF_STORE) and what was
        reached."""
        reached = Reached()
        scope = write.scope
        try:
            func = self.view.node_of(scope) if isinstance(scope, DefKey) else None
            stmt = self.view._stmt(write.site) if isinstance(write.site, Span) else self.view._expr(write.site.span)
        except Exception:  # noqa: BLE001
            reached.causes.add("a store the view does not place")
            return OPEN, reached
        receiver = _receiver(stmt)
        if func is None or receiver is None:
            reached.causes.add("a store on no bare name" if receiver is None else "a store outside a function")
            return OPEN, reached
        module = (write.site if isinstance(write.site, Span) else write.site.span).module
        args = getattr(func, "args", None)
        first = (args.posonlyargs + args.args)[0].arg if args is not None and (args.posonlyargs + args.args) else None
        bindings = self._reaching(module, receiver)
        if not bindings:
            reached.causes.add("a receiver the view does not read")
            return OPEN, reached
        record = self.view.index.records.get(scope)
        if first is not None and receiver.id == first and record is not None and record.cls is not None and \
                all(one.stmt == record.span for one in bindings):  # fmt: skip
            return SELF_STORE, reached
        after = (stmt.end_lineno or stmt.lineno, stmt.end_col_offset or 0)  # type: ignore[attr-defined]
        parents = self._parents_of(func)
        self._store_loops = {id(one) for one in _enclosing(stmt, func, parents) if isinstance(one, _LOOPS)}
        self._attr = _stored_attr(stmt)
        try:
            reached.add(self._follow(module, scope, func, receiver.id, set(bindings), after, False, 0))
        finally:
            self._store_loops, self._attr = set(), None
        made = self._made_here(module, scope, bindings)
        if made == "parameter":
            if not reached.statements and not reached.causes:
                return PER_CALLER, reached
            reached.causes.add(PER_CALLER)  # found here, and its caller may flush it again: not every flush
        elif made == "shared":
            reached.causes.add(SHARED)
        return reached.outcome(), reached

    def _made_here(self, module: Any, scope: Any, bindings: Iterable[Any]) -> str:
        """Where the object the store's receiver holds comes from (R789 2): "made" where every reaching binding is a
        construction in this function (a corpus class's call, or a display); "parameter" where one is a parameter;
        else "shared" (a call's result, a container's item, a loop's target...)."""
        found = "made"
        for binding in bindings:
            try:
                value = self.view.value_of(binding)
                node = self.view._expr(value) if isinstance(value, Span) else None
            except Exception:  # noqa: BLE001
                return "shared"
            if node is None:
                if getattr(value, "kind", None) == "parameter":
                    found = "parameter"
                    continue
                return "shared"
            if isinstance(node, (ast.Dict, ast.List, ast.Set, ast.Tuple)):
                continue
            if not (isinstance(node, ast.Call) and self._constructs(module, scope, node)):
                return "shared"
        return found

    def _constructs(self, module: Any, scope: Any, call: ast.Call) -> bool:
        """Whether *call* makes a corpus class's object: every outcome of its site a construction -- a class, its own
        ``__init__``, or object's (closed as object_init_runs_nothing: a class with no ``__init__``)."""
        span = span_of(module, call)
        site = next((one for one in self.calls_from(scope) if one.site.span == span), None)
        if site is None or not site.outcomes:
            return False
        for outcome in site.outcomes:
            if not outcome.targets:
                if outcome.closed is None or outcome.closed.name != "object_init_runs_nothing":
                    return False
                continue
            for target in outcome.targets:
                record = self.view.index.records.get(target.def_)
                if record is None or not (record.kind == "class" or target.def_.qualname.endswith(".__init__")):
                    return False
        return True

    # --- following an object or a container ---

    def _follow(self, module: Any, scope: DefKey, func: ast.AST, name: str, bindings: set, after: tuple[int, int],
                items: bool, depth: int) -> Reached:  # fmt: skip
        """What the reads of *name* in *func* that *bindings* reach, at or after *after* for a flush, reach.  With
        *items*, the name holds a list of the objects followed."""
        reached = Reached()
        parents = self._parents_of(func)
        for node in ast.walk(func):
            if not isinstance(node, ast.Name) or node.id != name or not isinstance(node.ctx, ast.Load):
                continue
            read = self._reaching(module, node)
            if read is None:
                if _nested(node, func, parents):
                    reached.causes.add("used in a nested scope")
                continue
            if not bindings & set(read):
                continue
            if _nested(node, func, parents):
                reached.causes.add("used in a nested scope")
                continue
            reached.add(self._use(module, scope, func, node, parents, after, items, depth))
        return reached

    def _use(self, module: Any, scope: DefKey, func: ast.AST, node: ast.Name, parents: dict[int, ast.AST],
             after: tuple[int, int], items: bool, depth: int) -> Reached:  # fmt: skip
        """One read of the followed name: what it reaches, by where it stands (its parent).  A read before the store
        in a loop that holds the store may run after it on a later pass (R789 3): it counts as later, its flushes
        marked "a later pass"."""
        later = (node.lineno, node.col_offset) > after
        loop = not later and bool(self._store_loops) and any(id(one) in self._store_loops
                                                             for one in _enclosing(node, func, parents))  # fmt: skip
        reached = self._use_at(module, scope, func, node, parents, after, later or loop, items, depth)
        if loop and reached.statements:
            reached.hops.add("a later pass")
        return reached

    def _use_at(self, module: Any, scope: DefKey, func: ast.AST, node: ast.Name, parents: dict[int, ast.AST],
                after: tuple[int, int], later: bool, items: bool, depth: int) -> Reached:  # fmt: skip
        reached = Reached()
        up = parents.get(id(node))
        if isinstance(up, ast.Attribute) and up.value is node:
            outer = parents.get(id(up))
            if items:
                if up.attr in LIST_PUTS and isinstance(outer, ast.Call) and outer.func is up:
                    return reached  # more objects put in: each is followed from its own store
                reached.causes.add(f"a list used by its {up.attr}")
                return reached
            if up.attr == FLUSH_METHOD and isinstance(outer, ast.Call) and outer.func is up:
                flush = self.flushes.get(span_of(module, outer))
                if flush is None:
                    reached.causes.add("a valuesMap snapshot not read as a run (deferred, step 5)")
                elif later:
                    reached.statements |= set(flush[0])
                    reached.hops.add(flush[1] or "in-function")
                return reached
            if isinstance(outer, ast.Call) and outer.func is up:
                return self._method(module, scope, outer, later, depth)  # a method of it (R789 1)
            if later and self._attr is not None and up.attr == self._attr and isinstance(up.ctx, ast.Load):
                reached.causes.add(READ_BACK)
            return reached  # an attribute read or store on it
        if isinstance(up, ast.For) and up.iter is node and items:
            target = up.target
            if isinstance(target, ast.Name):
                item = Binding(span_of(module, up), target.id)
                reached.add(self._follow(module, scope, func, target.id, {item}, after, False, depth))
            else:
                reached.causes.add("a loop over the list unpacking its items")
            return reached
        if isinstance(up, (ast.List, ast.Tuple)) and not items:
            outer = parents.get(id(up))
            if isinstance(outer, ast.Call) and up in outer.args:
                return self._handed(module, scope, func, outer, up, later, True, depth)
            if isinstance(outer, ast.Assign) and outer.value is up and len(outer.targets) == 1 and \
                    isinstance(outer.targets[0], ast.Name):  # fmt: skip
                lst = outer.targets[0].id  # `jobs = [job]`, then the list handed on
                listed = self._follow(module, scope, func, lst, {Binding(span_of(module, outer), lst)}, after, True,
                                      depth)  # fmt: skip
                reached.add(listed, "container")
                return reached
            reached.causes.add("put in another container")
            return reached
        if isinstance(up, ast.keyword) and up.value is node:
            return self._keyword(module, scope, func, node, up, parents, later, items, depth)
        if isinstance(up, ast.Call) and node in up.args:
            if not items and isinstance(up.func, ast.Attribute) and up.func.attr in LIST_PUTS and \
                    isinstance(up.func.value, ast.Name):  # fmt: skip
                return self._listed(module, scope, func, up.func.value, after, depth)
            return self._handed(module, scope, func, up, node, later, items, depth)
        if isinstance(up, ast.Compare):
            return reached  # a test reads it
        reached.causes.add(f"used in {type(up).__name__}" if not isinstance(up, ast.Return) else "returned")
        return reached

    def _keyword(self, module: Any, scope: DefKey, func: ast.AST, node: ast.Name, keyword: ast.keyword,
                 parents: dict[int, ast.AST], later: bool, items: bool, depth: int) -> Reached:  # fmt: skip
        """A keyword argument (R785 1): a hand-off to the parameter it names; a ``**`` spread is open."""
        call = parents.get(id(keyword))
        if keyword.arg is None:
            return Reached(causes={"spread by **"})
        if not isinstance(call, ast.Call):
            return Reached(causes={"used in keyword"})
        return self._handed(module, scope, func, call, node, later, items, depth)

    def _method(self, module: Any, scope: DefKey, call: ast.Call, later: bool, depth: int) -> Reached:
        """A method called on the followed object (R789 1): each target's summary for its first parameter (the
        object is ``self`` there) -- what persists it there and what lets it out; an unresolved method is open."""
        reached = Reached()
        span = span_of(module, call)
        site = next((one for one in self.calls_from(scope) if one.site.span == span), None)
        if site is None:
            reached.causes.add("a method call no site holds")
            return reached
        for outcome in site.outcomes:
            if outcome.open is not None:
                reached.causes.add("an unknown method")
                continue
            if outcome.closed is not None and not outcome.targets:
                reached.causes.add(f"a closed method call ({outcome.closed.name})")
                continue
            for target in outcome.targets:
                try:
                    params = self.view.params_of(target.def_)
                except Exception:  # noqa: BLE001
                    params = []
                if not params or target.via != "instance":
                    reached.causes.add("a method the view does not bind")
                    continue
                summary = self.summary(target.def_, params[0].name, False, depth + 1)
                if not later:
                    summary = Reached(causes=set(summary.causes))
                reached.add(summary, "call")
        return reached

    def _listed(self, module: Any, scope: DefKey, func: ast.AST, lst: ast.Name, after: tuple[int, int],
                depth: int) -> Reached:  # fmt: skip
        """The object appended / extended into the list *lst*: the list's binding, followed as a list from the store
        on (a list handed before the store does not take its value)."""
        reached = Reached()
        bindings = self._reaching(module, lst)
        if not bindings:
            reached.causes.add("a list the view does not read")
            return reached
        if self._made_here(module, scope, bindings) != "made":
            reached.causes.add("put in a list held elsewhere")  # a parameter's or another holder's list
        reached.add(self._follow(module, scope, func, lst.id, set(bindings), after, True, depth), "container")
        return reached

    def _handed(self, module: Any, scope: DefKey, func: ast.AST, call: ast.Call, given: ast.AST, later: bool,
                items: bool, depth: int) -> Reached:  # fmt: skip
        """*given* (the object, or a list display / list of them with *items*) handed to *call*: each target's
        summary for the parameter it binds."""
        reached = Reached()
        if isinstance(call.func, ast.Name) and call.func.id in BUILTIN_READERS and self._builtin(module, call.func.id):
            if call.func.id == "getattr" and len(call.args) > 1 and isinstance(call.args[1], ast.Constant) and \
                    call.args[1].value == self._attr and later:  # fmt: skip
                reached.causes.add(READ_BACK)
            return reached  # a builtin that only reads it (R785 4)
        span = span_of(module, call)
        site = next((one for one in self.calls_from(scope) if one.site.span == span), None)
        if site is None:
            reached.causes.add("a call no site holds")
            return reached
        callee = ast.unparse(call.func)
        for outcome in site.outcomes:
            if outcome.open is not None:
                reached.causes.add("the JEDI pipe left open" if "taskBufferIF" in callee else "an unknown call")
                continue
            if outcome.closed is not None and not outcome.targets:
                reached.causes.add(f"a closed call ({outcome.closed.name})")
                continue
            for target in outcome.targets:
                record = self.view.index.records.get(target.def_)
                defs = self._constructed(target) if record is not None and record.kind == "class" else [target.def_]
                if not defs:
                    reached.causes.add("a class whose __init__ is not read")
                    continue
                for def_ in defs:
                    try:
                        bound = self.view.arguments_at(site.site, def_, target.via)
                    except Exception:  # noqa: BLE001
                        reached.causes.add("a call the view does not bind")
                        continue
                    at = span_of(module, given)
                    names = [name for name, arg in bound.items() if getattr(arg, "expr", None) == at]
                    if len(names) != 1:
                        reached.causes.add(self._unbound(def_))
                        continue
                    summary = self.summary(def_, names[0], items, depth + 1)
                    if not later:
                        summary = Reached(causes=set(summary.causes))  # handed before the store: only what lets it out
                    hop = "pickle" if target.rule == PIPE_RULE else "call"
                    reached.add(summary, hop)
        return reached

    def _constructed(self, target: Any) -> list[DefKey]:
        """A class target (R785 3): the ``__init__`` each class it may be defines itself (the target, its runs_as);
        none read where no class of them defines one (an inherited ``__init__`` is not read: open)."""
        found = []
        for cls in (target.def_, *target.runs_as):
            init = DefKey(cls.module, f"{cls.qualname}.__init__")
            if init in self.view.index.records and init not in found:
                found.append(init)
        return found

    def _unbound(self, def_: DefKey) -> str:
        """Why no one parameter of *def_* takes what a call hands it (R785 3): a ``*args`` / ``**kwargs`` it may fill
        (open: what the callee does with it is not read), else none."""
        try:
            kinds = {one.kind for one in self.view.params_of(def_)}
        except Exception:  # noqa: BLE001
            kinds = set()
        if kinds & {"var-positional", "var-keyword"}:
            return "handed to *args / **kwargs"
        return "handed where no one parameter takes it"

    def _builtin(self, module: Any, name: str) -> bool:
        """Whether *name* is Python's builtin in *module* (R785 4's census): no def, class, import, store, parameter,
        global or nonlocal of that name anywhere in the module's tree."""
        key = (module, name)
        held = self._builtins.get(key)
        if held is None:
            tree = self.view.index.trees.get(module)
            held = tree is not None and not any(_binds(one, name) for one in ast.walk(tree))
            self._builtins[key] = held
        return held

    # --- summaries (a) ---

    def summary(self, def_: DefKey, param: str, items: bool, depth: int = 0) -> Reached:
        """What *def_* does with its parameter *param* (with *items*, with each item of the list it is): the flushes
        persisting it, and the causes letting it out, transitively."""
        key = (def_, param, items, self._attr)
        held = self._summaries.get(key)
        if held is not None:
            return held
        if depth > self.depth:
            return Reached(causes={"too deep"})
        self._summaries[key] = Reached(causes={"a cycle"})  # read while it is built: open
        reached = Reached()
        try:
            func = self.view.node_of(def_)
            record = self.view.index.records.get(def_)
        except Exception:  # noqa: BLE001
            func, record = None, None
        if func is None or record is None:
            reached.causes.add("a callee the view does not hold")
        else:
            reached = self._follow(def_.module, def_, func, param, {Binding(record.span, param)}, (0, 0), items, depth)
        self._summaries[key] = reached
        return reached

    # --- helpers ---

    def _reaching(self, module: Any, node: ast.Name) -> Optional[tuple[Any, ...]]:
        try:
            read = self.view.expr_of(span_of(module, node))
        except Exception:  # noqa: BLE001
            return None
        return tuple(read.bindings) if isinstance(read, E.Name) else None

    def _parents_of(self, func: ast.AST) -> dict[int, ast.AST]:
        held = self._parents.get(id(func))
        if held is None:
            held = {}
            for here in ast.walk(func):
                for child in ast.iter_child_nodes(here):
                    held[id(child)] = here
            self._parents[id(func)] = held
        return held


def _is_flush_call(node: Optional[ast.AST]) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == FLUSH_METHOD \
        and isinstance(node.func.value, ast.Name)  # fmt: skip


def _binds(node: ast.AST, name: str) -> bool:
    """Whether *node* binds *name* in its scope: a def or class, an import, a store, a parameter, global / nonlocal."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name == name
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return any((one.asname or one.name.split(".", 1)[0]) == name for one in node.names)
    if isinstance(node, ast.Name):
        return node.id == name and not isinstance(node.ctx, ast.Load)
    if isinstance(node, ast.arg):
        return node.arg == name
    if isinstance(node, (ast.Global, ast.Nonlocal)):
        return name in node.names
    return False


def _stored_attr(stmt: ast.AST) -> Optional[str]:
    """The attribute a store statement writes (``b.a = v`` -> "a", ``setattr(b, "a", v)`` -> "a"), else None."""
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Attribute):
        return stmt.targets[0].attr
    if isinstance(stmt, (ast.AugAssign, ast.AnnAssign)) and isinstance(stmt.target, ast.Attribute):
        return stmt.target.attr
    call = stmt.value if isinstance(stmt, ast.Expr) else stmt
    if isinstance(call, ast.Call) and getattr(call.func, "id", None) == "setattr" and len(call.args) > 1 and \
            isinstance(call.args[1], ast.Constant) and isinstance(call.args[1].value, str):  # fmt: skip
        return call.args[1].value
    return None


def _receiver(stmt: ast.AST) -> Optional[ast.Name]:
    """The bare name a store statement stores an attribute on (``b.a = v``, ``b.a += v``, ``b.a: T = v``,
    ``setattr(b, "a", v)``), else None."""
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
        target: Optional[ast.AST] = stmt.targets[0]
    elif isinstance(stmt, (ast.AugAssign, ast.AnnAssign)):
        target = stmt.target
    elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        return _receiver(stmt.value)
    elif isinstance(stmt, ast.Call) and getattr(stmt.func, "id", None) == "setattr" and stmt.args:
        return stmt.args[0] if isinstance(stmt.args[0], ast.Name) else None
    else:
        return None
    if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
        return target.value
    return None


def _enclosing(node: ast.AST, func: ast.AST, parents: dict[int, ast.AST]) -> list[ast.AST]:
    """The nodes holding *node* inside *func*, innermost first."""
    found = []
    up = parents.get(id(node))
    while up is not None and up is not func:
        found.append(up)
        up = parents.get(id(up))
    return found


def _nested(node: ast.AST, func: ast.AST, parents: dict[int, ast.AST]) -> bool:
    up = parents.get(id(node))
    while up is not None and up is not func:
        if isinstance(up, _NESTED):
            return True
        up = parents.get(id(up))
    return False


__all__ = ["EMPTY", "FOUND", "FOUND_OPEN", "OPEN", "PER_CALLER", "Persisted", "READ_BACK", "Reached", "SELF_STORE",
           "SHARED"]
