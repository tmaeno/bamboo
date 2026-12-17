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
- a plain attribute read or store on it: followed on.  A read of the stored attribute after the store (here, in a
  callee, a method of it, or getattr) is followed to where its value ends (R799 / R801): through carriers
  (arithmetic, an f-string, str / int / format, the re functions, a method of it), locals and corpus callees; ended by
  a test or a consumer (VALUE_CONSUMERS: isinstance / len ..., the logger methods and print, by name); bound where a
  dict an SQL run hands puts it under a bind its Writes set A's own column with (in a table of A's class: a bind
  flush, found, hop "bind"), consumed under another column's bind or none; anything else -- a runner's argument (the
  SQL text itself), a dict no run takes, A's name on another object, a return -- is open (READ_BACK);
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
import re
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
#: The calls a read-back's value ends in (R801): tests by builtins, and the logger methods and print (by name, the
#: stated limit as R779's readers).  Not the runners: a runner's argument may be the SQL text itself.
VALUE_CONSUMERS = frozenset({"isinstance", "issubclass", "len", "type", "id", "hash", "bool", "print", "debug", "info",
                             "warning", "error", "exception", "critical"})  # fmt: skip
#: The calls whose result holds the value they are handed (R801): conversions, format, the re functions.
VALUE_CARRIERS = frozenset({"str", "repr", "int", "float", "format", "sub", "search", "match", "fullmatch", "findall",
                            "split", "strip", "lower", "upper", "replace"})  # fmt: skip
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
#: How A's value reaches a statement (1b, R817 / R825): as stored, through the listed transforms, or not known.
AS_STORED = "as-stored"
TRANSFORMED = "transformed"
UNKNOWN = "unknown"
#: A valuesMap flag given by an expression, not a constant.
_UNREAD = object()


@dataclass
class Reached:
    """What following an object (or a container of objects) reaches: the flushes' statements, the hops taken, and
    the causes that leave the answer open."""

    statements: set = field(default_factory=set)
    hops: set = field(default_factory=set)
    causes: set = field(default_factory=set)
    #: Diagnostic, not a record: (path, line, why) of each read-back value end found unknown (READ_BACK's ways).
    ends: set = field(default_factory=set)
    #: The statements kept on doubt (1b, R824 1; spec v0.45's `may`): a flush whose carrying of A is not decided.
    may: set = field(default_factory=set)
    #: statement -> how A's value reaches it (1b, R817 / R825): (AS_STORED | TRANSFORMED | UNKNOWN, the transforms in
    #: order).  Two ways with different values give UNKNOWN.  For the persisted_by writer; not a dump field yet.
    values: dict = field(default_factory=dict)
    #: Diagnostic, not a record: statement -> why its value is UNKNOWN (R830 3): "bind", "no values-map read",
    #: "__setattr__ not known", "__getattribute__ not known", or "conflict" (two ways giving different values).
    why: dict = field(default_factory=dict)

    def add(self, other: "Reached", hop: Optional[str] = None) -> None:
        self.statements |= other.statements
        self.hops |= other.hops
        if hop is not None and other.statements:
            self.hops.add(hop)
        self.causes |= other.causes
        self.ends |= other.ends
        self.may |= other.may
        for statement, value in other.values.items():
            self.note(statement, value, why=other.why.get(statement))

    def note(self, statement: Any, value: tuple[str, tuple[str, ...]], may: bool = False,
             why: Optional[str] = None) -> None:  # fmt: skip
        """Record *statement*'s value for A (and whether it is kept on doubt, why it is unknown); a second, different
        value: unknown, a conflict."""
        held = self.values.get(statement)
        if held is None or held == value:
            self.values[statement] = value
            if value[0] == UNKNOWN and why is not None:
                self.why.setdefault(statement, why)
        else:
            self.values[statement] = (UNKNOWN, ())
            self.why[statement] = "conflict"
        if may:
            self.may.add(statement)

    def outcome(self) -> str:
        if self.statements:
            return FOUND_OPEN if self.causes else FOUND
        return OPEN if self.causes else EMPTY


class Persisted:
    """persisted_by over the built views: *view* a FlowView, *calls_from* the sites' calls of a scope, *sql_writes*
    the SQL Writes (their run sites and statements).  *depth*: how many calls deep a summary follows before it is
    open ("too deep").  *values_map*: a class's ValuesMapRead (the column-method census's, 1b), or None."""

    def __init__(self, view: Any, calls_from: Callable[[Any], list[Any]], sql_writes: Iterable[Any],
                 depth: int = 12, tables_of: Optional[Callable[[Any, str], Iterable[str]]] = None,
                 statement_runs: Optional[Iterable[Any]] = None,
                 values_map: Optional[Callable[[Any], Any]] = None) -> None:  # fmt: skip
        self.view = view
        self.calls_from = calls_from
        self.depth = depth
        #: tables_of(owner, attribute): the tables, lowered, holding the rows of a class of the owner's family
        #: (writers_of's: the class, its bases, the classes below -- a PickleJobSpec store reaches jobsActive4): those
        #: whose TableRecord.rows_of is one of them, and the tables in such a table's family.  Not the learned
        #: spec_class tables (metaTable, jobParamsTable hold a job's columns, not its rows) -- except for an attribute
        #: its class's valuesMap overrides (JobSpec's _suppAttrs: jobParameters, metadata go to another table), whose
        #: tables are those plus the spec_class tables of the family that have its column (1b, R814 1 (b)).  A's own
        #: column is A's name in one of them; a bind into another table's column is consumed (precision only); the
        #: open-Write check reads the same tables.  The caller supplies it (R804 3, the querier's rows_of).
        self.tables_of = tables_of
        self.values_map = values_map
        self._owner: Any = None
        runs: dict[SiteKey, set] = {}
        #: A run's Writes with a column: (column, table, the binds its value names (lowered: the bind, and those in an
        #: expression or a clock's offset; R803 1), or None where its value's text is not read, statement).
        self._binds: dict[SiteKey, list[tuple[str, str, Optional[frozenset], Any]]] = {}
        #: A run's Writes not read whole (R802 1): the tables of its open Writes, None for a tableless Write.
        self._opens: dict[SiteKey, set] = {}
        #: Every run site, and whether its text is read whole (the statement runs' complete; R802 1).
        self._run_sites: dict[SiteKey, bool] = {}
        for one in sql_writes:
            if one.statement is not None and isinstance(one.site, SiteKey) and one.kind != "select":
                runs.setdefault(one.site, set()).add(one.statement)
                self._run_sites.setdefault(one.site, False)  # whole only as statement_runs say (R803 4)
                table = getattr(getattr(one, "table", None), "name", None)
                if table is None or (getattr(one, "role", None) == "open" and not getattr(one, "columns", ())):
                    self._opens.setdefault(one.site, set()).add(table)
                if getattr(one, "columns", None) and table is not None:
                    self._binds.setdefault(one.site, []).append(
                        (one.columns[0].column, table, _named_binds(getattr(one, "value", None)), one.statement))
        for run in statement_runs or ():
            self._run_sites[run.site] = bool(getattr(run, "complete", False))
        #: span of a valuesMap call -> (the statements its run writes, the hop: "" or "bulk-put")
        self.flushes: dict[Span, tuple[frozenset, str]] = {}
        for site, statements in runs.items():
            for call, hop in self._flushed_maps(site):
                self.flushes[span_of(site.span.module, call)] = (frozenset(statements), hop)
        #: (def, parameter, items, A, A's tables, A's owner) -> its summary: a read-back's bind depends on A's tables,
        #: a flush's carrying on A's owner's valuesMap (1b).
        self._summaries: dict[tuple[DefKey, str, bool, Optional[str], frozenset, Any], Reached] = {}
        self._parents: dict[int, dict[int, ast.AST]] = {}
        self._builtins: dict[tuple[Any, str], bool] = {}
        self._store_loops: set[int] = set()
        #: The attribute the store being followed writes: a read of it after the store may carry its value into a
        #: bind or another object, a way the rule does not follow (the querier's empty ask): open, never empty.
        self._attr: Optional[str] = None
        #: The tables of the store's class (lowered), A's column's tables; empty where not known.
        self._tables: frozenset = frozenset()
        self._values: dict[tuple, Reached] = {}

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
        # A is the attribute the Write names (a computed-name setattr's Write names each attribute it may set); the
        # statement's text only where the record names none (1b)
        self._attr = getattr(getattr(write, "attribute", None), "name", None) or _stored_attr(stmt)
        owner = getattr(getattr(write, "attribute", None), "owner", None)
        self._owner = owner
        self._tables = frozenset(one.lower() for one in (self.tables_of(owner, self._attr) or ())) \
            if self.tables_of is not None and owner is not None and self._attr is not None else frozenset()  # fmt: skip
        try:
            reached.add(self._follow(module, scope, func, receiver.id, set(bindings), after, False, 0))
        finally:
            self._store_loops, self._attr, self._tables, self._owner = set(), None, frozenset(), None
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
            if _nested(node, func, parents):
                # the view places no read in a nested scope (its bindings are empty): any may be this object (R804 1)
                reached.causes.add("used in a nested scope")
                continue
            read = self._reaching(module, node)
            if read is None:
                reached.causes.add("a read the view does not place")
                continue
            if not bindings & set(read):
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
                    carried = self._carries(outer)
                    if carried is not None:  # else the call surely does not carry A (1b): not A's flush
                        value, may, why = carried
                        reached.statements |= set(flush[0])
                        reached.hops.add(flush[1] or "in-function")
                        for statement in flush[0]:
                            reached.note(statement, value, may, why)
                return reached
            if isinstance(outer, ast.Call) and outer.func is up:
                return self._method(module, scope, outer, later, depth)  # a method of it (R789 1)
            if later and self._attr is not None and up.attr == self._attr and isinstance(up.ctx, ast.Load):
                reached.add(self._value(module, scope, func, up, parents, depth), "bind")  # R801: where it ends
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
            name = call.args[1] if call.func.id == "getattr" and len(call.args) > 1 else None
            if name is not None and later and (not isinstance(name, ast.Constant) or name.value == self._attr):
                # A's name, or a name not read (it may be A's, R830 2): where its value ends
                reached.add(self._value(module, scope, func, call, self._parents_of(func), depth), "bind")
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

    def _carries(self, call: ast.Call) -> Optional[tuple[tuple[str, tuple[str, ...]], bool, Optional[str]]]:
        """Whether a valuesMap *call* on the followed object carries A (1b; R814 / R815 / R824 - R826): None where it
        surely does not -- A not among the map's columns, useSeq read true with A a seq key, A overridden, onlyChanged
        read true with A kept out of the changed set; else A's value on its way in and whether the flush is kept on
        doubt (``may``: a flag not read, onlyChanged with A not excluded, the class's read not known), and why its
        value is unknown, if it is.  The class is the store's owner (its MRO's valuesMap, the census's
        ValuesMapRead)."""
        read = self.values_map(self._owner) if self.values_map is not None and self._owner is not None else None
        if read is None or self._attr is None:
            return (UNKNOWN, ()), True, "no values-map read"
        attr = self._attr
        flags = dict(read.defaults)
        for name in read.params:
            flags.setdefault(name, False)
        for position, given in enumerate(call.args):
            if position < len(read.params):
                flags[read.params[position]] = given.value if isinstance(given, ast.Constant) else _UNREAD
        for keyword in call.keywords:
            if keyword.arg is None:
                flags = dict.fromkeys(flags, _UNREAD)  # a ** spread: no flag read
            elif keyword.arg in flags:
                flags[keyword.arg] = keyword.value.value if isinstance(keyword.value, ast.Constant) else _UNREAD
        use_seq, only_changed = flags.get("useSeq", False), flags.get("onlyChanged", False)
        if attr not in read.columns or attr in read.overridden:
            return None  # (iv) a name the map does not iterate; (iii) written as the override's constant
        if use_seq is True and attr in read.seq:
            return None  # (i) the sequence gives the value
        excluded = read.excluded is not None and attr in read.excluded
        if only_changed is True and read.skip_unchanged and excluded:
            return None  # (ii) never in the changed set
        may = (use_seq is _UNREAD and attr in read.seq) or \
            (only_changed in (True, _UNREAD) and read.skip_unchanged)  # fmt: skip
        if not read.stores_given:
            return (UNKNOWN, ()), may, "__setattr__ not known"  # what it stores is not known (R824 3)
        if not read.gets_given:
            return (UNKNOWN, ()), may, "__getattribute__ not known"  # what valuesMap reads is not known (R835 1)
        transforms = read.value_of(attr)
        return ((TRANSFORMED, transforms) if transforms else (AS_STORED, ())), may, None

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

    # --- where a read-back's value ends (R799 / R801 / R802 / R803: READ_BACK narrowed to A's own column) ---

    def _unknown(self, module: Any, node: Any, why: str) -> Reached:
        return Reached(causes={READ_BACK}, ends={(module.path, getattr(node, "lineno", 0), why)})

    def _value(self, module: Any, scope: Any, func: ast.AST, node: ast.AST, parents: dict[int, ast.AST],
               depth: int, seen: frozenset = frozenset()) -> Reached:  # fmt: skip
        """Where the value *node* holds (a read of the stored attribute, or what carries it) ends: consumed (nothing),
        bound to A's own column by an SQL run (its statements, a bind flush), or unknown (READ_BACK).  Carriers pass
        it on; locals and corpus callees are followed; see the module's notes.  Memoised by (node, attribute, A's
        tables) across the stores followed: a result cut by depth or by a cycle (unknown) is kept for later stores
        too -- conservative, and the same for a fixed order of stores (R803 6)."""
        key = (span_of(module, node), self._attr, self._tables)
        held = self._values.get(key)
        if held is not None:
            return held
        if depth > self.depth or key in seen:
            return self._unknown(module, node, "too deep or a cycle")
        seen = seen | {key}
        found = self._value_at(module, scope, func, node, parents, depth, seen)
        self._values[key] = found
        return found

    def _value_at(self, module: Any, scope: Any, func: ast.AST, node: ast.AST, parents: dict[int, ast.AST],
                  depth: int, seen: frozenset) -> Reached:  # fmt: skip
        up = parents.get(id(node))
        if isinstance(up, (ast.BinOp, ast.BoolOp, ast.UnaryOp)) or (isinstance(up, ast.IfExp) and up.test is not node):
            return self._value(module, scope, func, up, parents, depth, seen)
        if isinstance(up, ast.FormattedValue):
            joined = parents.get(id(up))
            if joined is None:
                return self._unknown(module, node, "an f-string part")
            return self._value(module, scope, func, joined, parents, depth, seen)
        if isinstance(up, ast.Subscript):
            if up.value is node:
                return self._value(module, scope, func, up, parents, depth, seen)
            return Reached()  # used as a key
        if isinstance(up, ast.Attribute) and up.value is node:
            outer = parents.get(id(up))
            if isinstance(outer, ast.Call) and outer.func is up:
                return self._value(module, scope, func, outer, parents, depth, seen)  # a method's result
            return self._value(module, scope, func, up, parents, depth, seen)
        if isinstance(up, (ast.Compare, ast.Assert)) or (isinstance(up, (ast.If, ast.While, ast.IfExp)) and
                                                         up.test is node):  # fmt: skip
            return Reached()  # consumed by a test
        if isinstance(up, ast.keyword):
            call = parents.get(id(up))
            if isinstance(call, ast.Call) and up.arg is not None:
                return self._value_handed(module, scope, func, call, node, parents, depth, seen)
            return self._unknown(module, node, "a ** spread")
        if isinstance(up, ast.Call) and node in up.args:
            return self._value_handed(module, scope, func, up, node, parents, depth, seen)
        if isinstance(up, ast.Dict) and node in up.values:
            key = up.keys[up.values.index(node)]
            return self._bound(module, scope, func, up, key, parents, depth, seen)
        if isinstance(up, (ast.Assign, ast.AnnAssign)) and up.value is node:
            target = (up.targets[0] if isinstance(up, ast.Assign) and len(up.targets) == 1
                      else getattr(up, "target", None))  # fmt: skip
            if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                return self._bound(module, scope, func, target.value, target.slice, parents, depth, seen)
            if isinstance(target, ast.Attribute):
                if target.attr == self._attr:
                    return self._unknown(module, up, "A's name on another object")
                return Reached()  # another attribute: another column's writer
            if isinstance(target, ast.Name):
                return self._value_local(module, scope, func, target.id, Binding(span_of(module, up), target.id),
                                         parents, depth, seen)  # fmt: skip
        return self._unknown(module, node, f"used in {type(up).__name__}")

    def _value_local(self, module: Any, scope: Any, func: ast.AST, name: str, binding: Any,
                     parents: dict[int, ast.AST], depth: int, seen: frozenset) -> Reached:  # fmt: skip
        """A local holding the value: each read of it that *binding* reaches, followed the same way."""
        reached = Reached()
        for node in ast.walk(func):
            if not isinstance(node, ast.Name) or node.id != name or not isinstance(node.ctx, ast.Load):
                continue
            if _nested(node, func, parents):
                return self._unknown(module, node, "a nested scope")  # its reads are not placed (R804 1)
            read = self._reaching(module, node)
            if read is None:
                return self._unknown(module, node, "a read the view does not place")
            if binding in read:
                reached.add(self._value(module, scope, func, node, parents, depth, seen), "bind")
        return reached

    def _corpus_site(self, module: Any, scope: Any, call: ast.Call) -> tuple[Any, list[Any], bool]:
        """The call's site, its corpus targets, and whether some outcome has none (open, or closed outside)."""
        span = span_of(module, call)
        site = next((one for one in self.calls_from(scope) if one.site.span == span), None)
        if site is None or not site.outcomes:
            return site, [], True
        targets = [target for outcome in site.outcomes for target in outcome.targets]
        return site, targets, any(not outcome.targets for outcome in site.outcomes)

    def _value_handed(self, module: Any, scope: Any, func: ast.AST, call: ast.Call, given: ast.AST,
                      parents: dict[int, ast.AST], depth: int, seen: frozenset) -> Reached:  # fmt: skip
        """The value handed to a call (R803 5: calls_from first): each corpus target's parameter is followed (its
        value summary); where an outcome has no corpus target, a consumer by name ends it, a carrier by name passes it
        on, and anything else is unknown."""
        name = call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", None)
        site, targets, untargeted = self._corpus_site(module, scope, call)
        reached = Reached()
        if untargeted:
            by_name = isinstance(call.func, ast.Attribute) or (name is not None and self._builtin(module, name))
            if name in VALUE_CONSUMERS and by_name:
                pass
            elif name in VALUE_CARRIERS and by_name:
                reached.add(self._value(module, scope, func, call, parents, depth, seen), "bind")
            else:
                return self._unknown(module, call, f"handed to {name or 'a call'}, not followed")
        at = span_of(module, given)
        for target in targets:
            try:
                bound = self.view.arguments_at(site.site, target.def_, target.via)
            except Exception:  # noqa: BLE001
                return self._unknown(module, call, "a call the view does not bind")
            names = [one for one, arg in bound.items() if getattr(arg, "expr", None) == at]
            if len(names) != 1:
                return self._unknown(module, call, "handed where no one parameter takes it")
            reached.add(self._value_param(target.def_, names[0], depth + 1, seen), "bind")
        return reached

    def _value_param(self, def_: DefKey, param: str, depth: int, seen: frozenset) -> Reached:
        """A callee's parameter holding the value: its reads followed (the value summary, memoised with the
        attribute and its tables by _value's key)."""
        try:
            func = self.view.node_of(def_)
            record = self.view.index.records.get(def_)
        except Exception:  # noqa: BLE001
            func, record = None, None
        if func is None or record is None:
            return Reached(causes={READ_BACK}, ends={(def_.module.path, 0, "a callee the view does not hold")})
        parents = self._parents_of(func)
        return self._value_local(def_.module, def_, func, param, Binding(record.span, param), parents, depth, seen)

    def _bound(self, module: Any, scope: Any, func: ast.AST, holder: ast.AST, key: Optional[ast.AST],
               parents: dict[int, ast.AST], depth: int, seen: frozenset) -> Reached:  # fmt: skip
        """The value put under *key* in a dict (*holder*: the display, or the dict's name) that SQL runs in *func* hand
        as their values (R801 4, amended by R802 / R803).  Over the runs the dict reaches:
        - bound to A's own column -- found, by those statements (hop "bind": the statement may flush the store; the
          bind's value need not be the store's, so no reader takes the Write's value from it) -- where a run's SQL
          Write on A's column (in a table of A's class) names the key: its bind, or a bind in its expression or its
          clock's offset (R803 1);
        - unknown where a run's Writes are not read whole (an open Write on a table of A's, a tableless Write, a text
          not read whole), a Write on A's column has a value whose text is not read, the dict reaches no run, A's
          tables are not known, or a computed key meets a run with a Write on A's column;
        - else consumed (the key names other columns only, or a WHERE / a select);
        and every other use of the dict its binding reaches is an end of the value too (_dict_uses)."""
        if self._attr is None:
            return self._unknown(module, holder, "no stored attribute")
        runs, dict_name, bindings = self._runs_handing(module, scope, func, holder, parents)
        if not runs:
            return self._unknown(module, holder, "a dict no run takes")
        if not self._tables:
            return self._unknown(module, holder, "A's tables not known")
        constant = isinstance(key, ast.Constant) and isinstance(key.value, str)
        bind = _bind_name(key.value) if constant else None  # type: ignore[union-attr]
        column = self._attr.lower()
        reached = Reached()
        for site in runs:
            if not self._run_sites.get(site, False):
                return self._unknown(module, holder, "a run whose text is not read whole")
            opens = self._opens.get(site, set())
            if None in opens or opens & self._tables:
                return self._unknown(module, holder, "a run with an open or tableless Write")
            for col, table, names, statement in self._binds.get(site, ()):
                if col != column or table not in self._tables:
                    continue
                if names is None:
                    return self._unknown(module, holder, "a Write on A's column whose value is not read")
                if not constant:
                    return self._unknown(module, holder, "a computed key beside a Write on A's column")
                if bind in names:
                    reached.statements.add(statement)  # a bind flush of A's column
                    # the bound value need not be the store's (R823)
                    reached.note(statement, (UNKNOWN, ()), True, "bind")
        if dict_name is not None:
            reached.add(self._dict_uses(module, scope, func, dict_name, bindings, bind, runs, parents, depth, seen))
        return reached

    def _dict_uses(self, module: Any, scope: Any, func: ast.AST, name: str, bindings: set, bind: Optional[str],
                   runs: list[SiteKey], parents: dict[int, ast.AST], depth: int, seen: frozenset) -> Reached:
        """The dict's other uses its binding reaches (R802 3, R803 2 / 3, R804 1), each an end of the value -- a read of
        its name the view does not place, or in a nested scope (whose reads the view leaves unplaced), is unknown; a
        comprehension's first iter (run in the function) hands out keys -- : a run's own
        argument, a store into it, `D.update(...)` on it, its keys (`for k in D`, `D.keys()`), `k in D`, a consumer
        with no corpus target end nothing; `D[k]` / `D.get(k)` with the value's key -- or every one, where the value
        went in under a computed key -- is followed as the value; anything else (a copy, items / values, a call, an
        append to a list, a return, an alias) is unknown."""
        reached = Reached()
        run_calls = set()
        for site in runs:
            try:
                run_calls.add(id(self.view._expr(site.span)))
            except Exception:  # noqa: BLE001
                continue
        for node in ast.walk(func):
            if not isinstance(node, ast.Name) or node.id != name or not isinstance(node.ctx, ast.Load):
                continue
            comp = _first_iter(node, parents)
            if comp is not None and not _nested(comp, func, parents):
                continue  # a first iter runs in the function and hands out keys, whichever dict it is (R804 1)
            if _nested(node, func, parents):
                return self._unknown(module, node, "the dict's name in a nested scope")  # not placed (R804 1)
            read = self._reaching(module, node)
            if read is None:
                return self._unknown(module, node, "a read of the dict's name the view does not place")
            if not (bindings & set(read)):
                continue
            up = parents.get(id(node))
            if isinstance(up, ast.Call) and id(up) in run_calls and node in up.args:
                continue  # the run itself
            if isinstance(up, ast.Subscript) and up.value is node:
                if isinstance(up.ctx, ast.Store):
                    continue  # another value put into it
                got = _bind_name(up.slice.value) if isinstance(up.slice, ast.Constant) and \
                    isinstance(up.slice.value, str) else None  # fmt: skip
                if bind is None or got is None or got == bind:
                    reached.add(self._value(module, scope, func, up, parents, depth, seen), "bind")
                continue
            if isinstance(up, (ast.For, ast.comprehension)) and up.iter is node:
                continue  # its keys only
            if isinstance(up, ast.Attribute) and up.value is node:
                outer = parents.get(id(up))
                if isinstance(outer, ast.Call) and outer.func is up and up.attr in ("update", "keys"):
                    continue  # more values put into it, or its keys only
                if up.attr == "get" and isinstance(outer, ast.Call) and outer.func is up and outer.args:
                    first = outer.args[0]
                    got = _bind_name(first.value) if isinstance(first, ast.Constant) and \
                        isinstance(first.value, str) else None  # fmt: skip
                    if bind is None or got is None or got == bind:
                        reached.add(self._value(module, scope, func, outer, parents, depth, seen), "bind")
                    continue
                return self._unknown(module, node, f"the dict's {up.attr}")
            if isinstance(up, ast.Compare) and node in up.comparators:
                continue  # `k in D`
            if isinstance(up, ast.Call) and node in up.args:
                callee = up.func.attr if isinstance(up.func, ast.Attribute) else getattr(up.func, "id", None)
                _site, targets, untargeted = self._corpus_site(module, scope, up)
                by_name = isinstance(up.func, ast.Attribute) or (callee is not None and self._builtin(module, callee))
                if not targets and untargeted and callee in VALUE_CONSUMERS and by_name:
                    continue
                return self._unknown(module, node, f"the dict handed to {callee or 'a call'}")
            return self._unknown(module, node, f"the dict used in {type(up).__name__}")
        return reached

    def _runs_handing(self, module: Any, scope: Any, func: ast.AST, holder: ast.AST,
                      parents: dict[int, ast.AST]) -> tuple[list[SiteKey], Optional[str], set]:  # fmt: skip
        """The SQL run sites in *func* whose values are the dict *holder* -- a display that is the run's second
        argument, or a dict name whose binding reaches the run's dict argument (a display bound to a name too) -- with
        the dict's name and bindings where it has one."""
        if isinstance(holder, ast.Dict):
            outer = parents.get(id(holder))
            if isinstance(outer, ast.Call) and len(outer.args) > 1 and outer.args[1] is holder:
                site = SiteKey(span_of(module, outer), "call")
                return ([site] if site in self._run_sites else []), None, set()
            assign = outer if isinstance(outer, (ast.Assign, ast.AnnAssign)) else None
            target = (assign.targets[0] if isinstance(assign, ast.Assign) and len(assign.targets) == 1
                      else getattr(assign, "target", None))  # fmt: skip
            if assign is None or not isinstance(target, ast.Name):
                return [], None, set()
            bindings = {Binding(span_of(module, assign), target.id)}
            name = target.id
        elif isinstance(holder, ast.Name):
            found = self._reaching(module, holder)
            if not found:
                return [], None, set()
            bindings, name = set(found), holder.id
        else:
            return [], None, set()
        runs = []
        for site in self._run_sites:
            if site.span.module != module:
                continue
            try:
                call = self.view._expr(site.span)
            except Exception:  # noqa: BLE001
                continue
            if not (isinstance(call, ast.Call) and len(call.args) > 1 and isinstance(call.args[1], ast.Name)
                    and call.args[1].id == name and any(call is one for one in ast.walk(func))):  # fmt: skip
                continue
            if bindings & set(self._reaching(module, call.args[1]) or ()):
                runs.append(site)
        return runs, name, bindings

    # --- summaries (a) ---

    def summary(self, def_: DefKey, param: str, items: bool, depth: int = 0) -> Reached:
        """What *def_* does with its parameter *param* (with *items*, with each item of the list it is): the flushes
        persisting it, and the causes letting it out, transitively."""
        key = (def_, param, items, self._attr, self._tables, _keyed(self._owner))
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


_BIND = re.compile(r":(\w+)")


def _named_binds(value: Any) -> Optional[frozenset]:
    """The binds an SQL Write's value names, lowered, without the colon ("jobstatus"; R804 2: the runner binds a key
    with no colon as the colon's -- `varMap["jobStatus"]` binds `:jobStatus`): its bind, and the binds in an
    expression's or a clock offset's text (`nFilesUsed=nFilesUsed-:nFileRow`; R803 1); empty for a literal; None where
    its value's text is not read (no bind, no text: a column an INSERT with no list writes, an open value)."""
    if value is None:
        return None
    found = set()
    if getattr(value, "bind", None):
        found.add(_bind_name(value.bind))
    for part in (getattr(value, "value", None), getattr(value, "offset", None)):
        text = getattr(part, "text", None)
        if isinstance(text, str):
            found.update(one.lower() for one in _BIND.findall(text))
    if found or getattr(value, "kind", None) == "literal" or getattr(value, "value", None) is not None:
        return frozenset(found)
    return None


def _keyed(owner: Any) -> Any:
    """*owner* as a memo key: itself where hashable (a DefKey), else its text."""
    try:
        hash(owner)
    except TypeError:
        return repr(owner)
    return owner


def _bind_name(key: str) -> str:
    """A bind's name as the runner reads it: lowered, the leading colon dropped (R804 2)."""
    return key.lower().removeprefix(":")


def _first_iter(node: ast.AST, parents: dict[int, ast.AST]) -> Optional[ast.AST]:
    """The comprehension whose first generator iterates *node* -- evaluated in the enclosing scope -- or None."""
    up = parents.get(id(node))
    if not (isinstance(up, ast.comprehension) and up.iter is node):
        return None
    comp = parents.get(id(up))
    if isinstance(comp, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)) and comp.generators[0] is up:
        return comp
    return None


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
