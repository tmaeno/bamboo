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
  BUILTIN_READERS whose name the module does not bind only reads it (R785 4); and the outside calls step 4 part 2
  reads by their own rules (:meth:`Persisted._by_rule`): ``object.__setattr__`` / ``setattr`` (an attribute store on
  it, or a field it is put in), ``object.__getattribute__`` (getattr's read), ``enumerate`` / ``zip`` as a ``for``'s
  iter (the items to the target's element) -- a copy stays a closed call (R908);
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
import builtins
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.closing import BUILTIN_RUNS_NO_CORPUS_CODE
from bamboo.codemap.core.corpus import base_name, span_of
from bamboo.codemap.core.keys import Binding, DefKey, SiteKey, Span

#: The column method whose map a flush hands its statement (spec 11.1; panda.columnmethods' valuesMap).
FLUSH_METHOD = "valuesMap"
#: The list methods the one container shape follows.
LIST_PUTS = ("append", "extend")
#: The builtins that only read an object handed them (R785 4), where the module does not rebind the name: not
#: setattr / delattr / vars, which change or hand out the object's state.
BUILTIN_READERS = frozenset({"isinstance", "issubclass", "str", "repr", "len", "getattr", "hasattr", "type", "id",
                             "bool", "int", "float", "hash", "format", "print"})  # fmt: skip
#: The dunders each of BUILTIN_READERS runs on the object it is handed (R913 2): where a corpus class the object may be
#: defines one, its summary for self is read through (Persisted._dunders_run).
BUILTIN_DUNDERS = {"str": ("__str__", "__repr__"), "repr": ("__repr__",), "len": ("__len__",),
                   "getattr": ("__getattribute__", "__getattr__"), "hasattr": ("__getattribute__", "__getattr__"),
                   "bool": ("__bool__", "__len__"), "int": ("__int__", "__index__", "__trunc__"),
                   "float": ("__float__", "__index__"), "hash": ("__hash__",), "format": ("__format__", "__str__"),
                   "print": ("__str__", "__repr__")}  # fmt: skip
#: The calls a read-back's value ends in (R801): tests by builtins, and the logger methods and print (by name, the
#: stated limit as R779's readers).  Not the runners: a runner's argument may be the SQL text itself.
#: The logger methods among them: read as consumers only where the logger census says the receiver logs (R1093 1).
_LOGGER_METHODS = frozenset({"debug", "info", "warning", "error", "exception", "critical"})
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
#: The hops a persisted_by entry names (R1088 1 (b)), each a kind of way from the store to the statement:
IN_FUNCTION = "in-function"  # a flush in a function the object was followed into (the store's own included)
BULK_PUT = "bulk-put"  # a valuesMap snapshot a deferred put takes (step 5's census ties it to its run)
BIND = "bind"  # the stored attribute read back and bound into a run's dict under A's own column
CALL = "call"  # through a callee's summary for the parameter the object binds (v0.45's "callee-store")
PICKLE = "pickle"  # through the JEDI taskBufferIF pipe (v0.45's "pickle")
CONTAINER = "container"  # a list holding the object, handed whole
CALLER = "caller"  # into a caller of the store's function, from the call on (callers_of; v0.45's caller?)
LATER_PASS = "a later pass"  # a read before the store, on a later pass of a loop holding the store
HOPS = (IN_FUNCTION, BULK_PUT, BIND, CALL, PICKLE, CONTAINER, CALLER, LATER_PASS)
#: persisted_open's closed cause names (spec v0.45.12 PersistedOpen.cause: v0.45's four, six added by line 1042's
#: "with a note"; design_open_names.md, R1100 - R1102).  Each cause is set at the site that finds it, with the Span
#: where the answer opens (``at``); the reading beside it is the build log's.  not-read-yet (writes.NOT_READ_YET) is
#: a dump's mark of before the wiring: no wired path writes it.
#: After the store the object goes where the walk does not follow it (returned, stored, used in an expression or a
#: nested scope, handed on by a form not read): at the use.
CAUSE_ESCAPE = "escape"
#: Put in a container the walk does not follow whole: at the use, or the list's call.
CAUSE_CONTAINER = "container"
#: A call the object is handed to or that runs on it, whose code the walk does not read -- the store's own unread
#: __setattr__ / descriptor too: at the call, or the store.
CAUSE_UNRESOLVED_CALL = "unresolved-call"
#: Handed through the JEDI taskBufferIF pipe, left open: at the call.
CAUSE_JEDI_PIPE = "jedi-pipe"
#: The stored attribute read back; its value may reach a bind the walk does not end: at the use whose end is not read.
CAUSE_READ_BACK = "read-back"
#: The object comes from a call, a container or a loop -- others may hold and flush it: at the store, or the call.
CAUSE_SHARED = "shared"
#: The object came in from a caller and the function's callers are not all known, not read, or none: at the function.
CAUSE_CALLERS_UNKNOWN = "callers-unknown"
#: The walk stops here: the map does not read the place it needs, or a cycle or the depth limit cuts it -- at the
#: store, the call, or the function (the summarised def) where it stopped.
CAUSE_WALK_STOPPED = "walk-stopped"
#: A valuesMap snapshot in a deferred put the census does not tie, or changed before its run: at the valuesMap call.
CAUSE_DEFERRED_PUT = "deferred-put"
#: A store of a role the flush question is not read for (writes.NOT_WRITERS): at the store.
CAUSE_ROLE_UNREAD = "role-unread"
CAUSE_NAMES = (CAUSE_ESCAPE, CAUSE_CONTAINER, CAUSE_UNRESOLVED_CALL, CAUSE_JEDI_PIPE, CAUSE_READ_BACK, CAUSE_SHARED,
               CAUSE_CALLERS_UNKNOWN, CAUSE_WALK_STOPPED, CAUSE_DEFERRED_PUT, CAUSE_ROLE_UNREAD)  # fmt: skip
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
    #: statement -> the hops taken on the ways to it (the wiring's persisted_by entry, R1088 1): :data:`HOPS`.
    statement_hops: dict = field(default_factory=dict)
    #: persisted_open's record: (a name of :data:`CAUSE_NAMES`, the Span where the answer opens), one per pair (spec
    #: v0.45.12).  Each comes with its reading in *causes*, both added by :meth:`open`.
    opens: set = field(default_factory=set)

    def open(self, name: str, at: Span, reading: str) -> "Reached":
        """Leave the answer open: *name* (a :data:`CAUSE_NAMES`) at *at*, read as *reading* (the build log's)."""
        self.causes.add(reading)
        self.opens.add((name, at))
        return self

    @classmethod
    def opened(cls, name: str, at: Span, reading: str) -> "Reached":
        """A Reached open by one cause only."""
        return cls().open(name, at, reading)

    def open_part(self) -> "Reached":
        """Only what leaves the answer open (its readings and opens): a summary read before the store."""
        return Reached(causes=set(self.causes), opens=set(self.opens))

    def add(self, other: "Reached", hop: Optional[str] = None) -> None:
        self.statements |= other.statements
        self.hops |= other.hops
        if hop is not None and other.statements:
            self.hops.add(hop)
        for statement in other.statements:
            held = self.statement_hops.setdefault(statement, set())
            held |= other.statement_hops.get(statement, set())
            if hop is not None:
                held.add(hop)
        self.causes |= other.causes
        self.opens |= other.opens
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

    def hop(self, hop: str, statements: Iterable[Any]) -> None:
        """Mark each of *statements* (held here) as reached by *hop*."""
        self.hops.add(hop)
        for statement in statements:
            self.statement_hops.setdefault(statement, set()).add(hop)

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
                 values_map: Optional[Callable[[Any], Any]] = None,
                 callers_of: Optional[Callable[[DefKey], Any]] = None,
                 store_plain: Optional[Callable[[Any, str], Optional[str]]] = None,
                 construction: Optional[Callable[[DefKey], tuple[Optional[DefKey], Optional[str]]]] = None,
                 changed_puts: Optional[dict[SiteKey, str]] = None,
                 consumer: Optional[Callable[[Any, ast.Call], Optional[str]]] = None) -> None:  # fmt: skip
        self.view = view
        #: The wiring's hand-ins (R1089): *store_plain*(owner, attribute) says why a store may run code beside setting
        #: the attribute (a __setattr__ or a descriptor not read), None where it is plain; *construction*(class) gives
        #: the first __init__ along the class's MRO and why it is not read (a __new__, a metaclass); *changed_puts*,
        #: the bulk census's puts rewritten or opened before their run (site -> where / why, step 5).  None: not read,
        #: as before the wiring.
        self.store_plain = store_plain
        self.construction = construction
        self.changed_puts = changed_puts or {}
        #: *consumer*(module, call): for a logger-named call, None where it only logs what it is handed, else why not
        #: (loggerbuild.LoggerConsumers, R1093 1); None: the name alone, as before the wiring.
        self.consumer = consumer
        #: Sites.callers_of, the reader's hand-in (step 4 part 3): a store on self or on a parameter's object is
        #: followed into each caller (:meth:`_callers_reached`).  None: "self store, per caller" / "parameter, per
        #: caller", as before.
        self.callers_of = callers_of
        #: The hand-ins whose absence reads a store closer than the wiring does (R1095): without callers_of a self
        #: store reads "per caller" with no cause, without the R1089 / R1093 / R1088 2.5 ones the shapes they open
        #: read empty or found.  :func:`with_persisted` refuses a Persisted lacking any.  tables_of, values_map and
        #: statement_runs absent read unknown, never closer.
        self.missing = tuple(name for name, given in (("callers_of", callers_of), ("store_plain", store_plain),
                                                      ("construction", construction), ("changed_puts", changed_puts),
                                                      ("consumer", consumer)) if given is None)  # fmt: skip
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
        #: The classes a followed object of an owner class may be, and whether one has an outside base (_family).
        self._families: dict[Any, tuple[frozenset, bool]] = {}
        self._class_nodes: Optional[dict[str, list[tuple[DefKey, tuple[str, ...]]]]] = None
        #: A caller's outcome from its call on (part 3, R927 1), by (the call's SiteKey, the callee, the parameter, A,
        #: A's tables, A's owner): the call site is in the key -- two calls in one caller follow from two places.
        self._caller_memo: dict[tuple[Any, DefKey, str, Optional[str], frozenset, Any], Reached] = {}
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
        store_at = write.site if isinstance(write.site, Span) else write.site.span  # a cause about the store itself
        try:
            func = self.view.node_of(scope) if isinstance(scope, DefKey) else None
            stmt = self.view._stmt(write.site) if isinstance(write.site, Span) else self.view._expr(write.site.span)
        except Exception:  # noqa: BLE001
            reached.open(CAUSE_WALK_STOPPED, store_at, "a store the view does not place")
            return OPEN, reached
        receiver = _receiver(stmt)
        if func is None or receiver is None:
            reached.open(CAUSE_WALK_STOPPED, store_at,
                         "a store on no bare name" if receiver is None else "a store outside a function")
            return OPEN, reached
        module = store_at.module
        args = getattr(func, "args", None)
        first = (args.posonlyargs + args.args)[0].arg if args is not None and (args.posonlyargs + args.args) else None
        bindings = self._reaching(module, receiver)
        if not bindings:
            reached.open(CAUSE_WALK_STOPPED, store_at, "a receiver the view does not read")
            return OPEN, reached
        record = self.view.index.records.get(scope)
        self_store = first is not None and receiver.id == first and record is not None and record.cls is not None \
            and all(one.stmt == record.span for one in bindings)  # fmt: skip
        if self_store and self.callers_of is None:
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
        if self.store_plain is not None and isinstance(owner, DefKey) and self._attr is not None:
            hooked = self.store_plain(owner, self._attr)
            if hooked is not None:  # the store runs a hook or a descriptor that may let the object out (R1089 2)
                reached.open(CAUSE_UNRESOLVED_CALL, store_at, f"the store may run code beside setting it ({hooked})")
        made = "self" if self_store else self._made_here(module, scope, bindings)
        try:
            reached.add(self._follow(module, scope, func, receiver.id, set(bindings), after, False, 0))
            if self.callers_of is not None and made in ("self", "parameter") and isinstance(scope, DefKey):
                # part 3: the caller's flush, after the call -- in each caller, from the call on
                reached.add(self._callers_reached(scope, receiver.id, 0, frozenset(), store_at))
        finally:
            self._store_loops, self._attr, self._tables, self._owner = set(), None, frozenset(), None
        if made == "parameter" and self.callers_of is None:
            if not reached.statements and not reached.causes:
                return PER_CALLER, reached
            # found here, and its caller may flush it again: not every flush (unreached under R1095's guard)
            reached.open(CAUSE_CALLERS_UNKNOWN, self._def_at(scope) or store_at, PER_CALLER)
        elif made == "shared":
            reached.open(CAUSE_SHARED, store_at, SHARED)
        return reached.outcome(), reached

    # --- part 3: a store on self or on a parameter's object, followed in its callers (R927) ---

    def _callers_reached(self, def_: DefKey, param: str, depth: int, seen: frozenset, near: Span) -> Reached:
        """What the object *def_*'s parameter *param* holds reaches in *def_*'s callers, each from its call on
        (:meth:`_in_caller`), hop "caller": the union.  A caller list with stops adds "callers not all known: <the
        stops' kinds>" -- callers_of always carries ``implicit:__setattr__`` for a ``__setattr__`` and the dynamic
        lookup's stop for an ``__init__``, so a store there is "found, open" at best (R927 3); none: "no caller".
        Up a caller whose object is its own self or parameter again, to that caller's callers, within persisted's
        depth, a (def, parameter) seen on the way a cycle.  A cause here is at the function (its def's span); *near*,
        the store or the call it was reached from, where the view places no def."""
        key = (def_, param)
        at = self._def_at(def_) or near
        if key in seen:
            return Reached.opened(CAUSE_WALK_STOPPED, at, "a cycle")
        if depth > self.depth:
            return Reached.opened(CAUSE_WALK_STOPPED, at, "too deep")
        reached = Reached()
        try:
            callers = self.callers_of(def_) if self.callers_of is not None else None
        except Exception:  # noqa: BLE001
            callers = None
        if callers is None:
            reached.open(CAUSE_CALLERS_UNKNOWN, at, "callers not read")
            return reached
        if not callers.complete:
            kinds = sorted({_stop_kind(one) for one in callers.stops})
            reached.open(CAUSE_CALLERS_UNKNOWN, at, "callers not all known: " + "; ".join(kinds))
        if not callers.calls:
            reached.open(CAUSE_CALLERS_UNKNOWN, at, "no caller")
        for caller in callers.calls:
            reached.add(self._in_caller(caller, def_, param, depth, seen | {key}), "caller")
        return reached

    def _in_caller(self, caller: Any, def_: DefKey, param: str, depth: int, seen: frozenset) -> Reached:
        """What the object a call hands *def_*'s *param* reaches in the caller from the call on, followed as a store's
        object is (:meth:`_follow`), and up its callers where it is the caller's own self or parameter; where it is
        made elsewhere (a call's value, a container's item, a loop's target), "may be shared", as :meth:`of` reads a
        store's object.  Kept by the call site (R927 1)."""
        site = caller.site.site
        key = (site, def_, param, self._attr, self._tables, _keyed(self._owner))
        held = self._caller_memo.get(key)
        if held is not None:
            return held
        call_at = site.span  # every cause here is at the call (the memo's key)
        self._caller_memo[key] = Reached.opened(CAUSE_WALK_STOPPED, call_at, "a cycle")  # read while built: open
        reached = Reached()
        scope = caller.site.scope
        found = self._caller_object(caller, def_, param) if isinstance(scope, DefKey) else (None, "a caller outside a"
                                                                                          " function")  # fmt: skip
        node, why = found
        if node is None:
            reached.open(CAUSE_WALK_STOPPED, call_at, why)
        else:
            try:
                func = self.view.node_of(scope)
                module = site.span.module
                up = self._parents_of(func).get(id(node))
                # a construction's name is the assign's own target: its binding is the assign, not a read's
                bindings = (Binding(span_of(module, up), node.id),) if isinstance(node.ctx, ast.Store) and \
                    isinstance(up, ast.Assign) else self._reaching(module, node)  # fmt: skip
            except Exception:  # noqa: BLE001
                func, module, bindings = None, None, None
            if func is None or not bindings:
                reached.open(CAUSE_WALK_STOPPED, call_at, "a caller's object not read")
            else:
                after = (site.span.end_line, site.span.end_col)
                reached.add(self._follow(module, scope, func, node.id, set(bindings), after, False, depth + 1))
                args = getattr(func, "args", None)
                positional = (args.posonlyargs + args.args) if args is not None else []
                first = positional[0].arg if positional else None
                record = self.view.index.records.get(scope)
                own_self = node.id == first and record is not None and record.cls is not None and \
                    all(one.stmt == record.span for one in bindings)  # fmt: skip
                made = "self" if own_self else self._made_here(module, scope, bindings)
                if made in ("self", "parameter"):
                    reached.add(self._callers_reached(scope, node.id, depth + 1, seen, call_at))
                elif made == "shared":
                    # as of() reads a store's object (R789 2): a call's value, a container's item, a loop's target
                    # may be held elsewhere too -- TaskBuffer.activateJobs' `for job in jobs: proxy.activateJob(job)`
                    reached.open(CAUSE_SHARED, call_at, SHARED)
        self._caller_memo[key] = reached
        return reached

    def _caller_object(self, caller: Any, def_: DefKey, param: str) -> tuple[Optional[ast.Name], str]:
        """The bare name the call at *caller* hands *def_*'s *param*, or None and why not: arguments_at's binding;
        self of a method called on a receiver, the receiver; self of an ``__init__`` a construction runs, the name the
        construction is assigned to.  callers_of lists call sites (and launched ones, not read here): every other site
        naming *def_* -- an implicit dunder site, an attribute store running ``__setattr__`` -- is a ``site:<kind>``
        stop, no caller, so a store reached only that way reads "callers not all known" (R932; reading those sites
        as callers is the carried R920 (B))."""
        site = caller.site.site
        try:
            node = self.view._expr(site.span)
        except Exception:  # noqa: BLE001
            node = None
        if site.kind != "call" or caller.launched or not isinstance(node, ast.Call):
            return None, "a caller's object not read"
        params = self._param_names(def_)
        is_self = bool(params) and params[0] == param and self._is_method(def_)
        try:
            bound = self.view.arguments_at(site, def_, caller.via)
        except Exception:  # noqa: BLE001
            bound = {}
        arg = bound.get(param)
        if arg is not None and arg.expr is not None:
            try:
                value = self.view._expr(arg.expr)
            except Exception:  # noqa: BLE001
                value = None
            return (value, "") if isinstance(value, ast.Name) else (None, "a caller's object not read")
        if not is_self:
            return None, "a caller's object not read"
        name = def_.qualname.rsplit(".", 1)[-1]
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == name and name != "__init__":
            return (func.value, "") if isinstance(func.value, ast.Name) else (None, "a caller's object not read")
        if name == "__init__":
            up = self._parents_of(self.view.node_of(caller.site.scope)).get(id(node))
            if isinstance(up, ast.Assign) and up.value is node and len(up.targets) == 1 and \
                    isinstance(up.targets[0], ast.Name):  # fmt: skip
                return up.targets[0], ""
            return None, "a constructed object not bound to a name"
        return None, "a caller's object not read"

    def _def_at(self, def_: Any) -> Optional[Span]:
        """Where the function *def_* is (a cause about it, e.g. its callers): its def's span from the index's records,
        else from the view's node; None where neither holds it."""
        record = self.view.index.records.get(def_) if isinstance(def_, DefKey) else None
        if record is not None and isinstance(getattr(record, "span", None), Span):
            return record.span  # type: ignore[no-any-return]
        try:
            node = self.view.node_of(def_)
        except Exception:  # noqa: BLE001
            return None
        return span_of(def_.module, node) if node is not None and hasattr(node, "lineno") else None

    def _param_names(self, def_: DefKey) -> list[str]:
        try:
            return [one.name for one in self.view.params_of(def_)]
        except Exception:  # noqa: BLE001
            return []

    def _is_method(self, def_: DefKey) -> bool:
        record = self.view.index.records.get(def_)
        return record is not None and record.cls is not None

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
                if self.construction is not None and not self._construction_closed(target, record.kind == "class"):
                    return False
        return True

    def _not_a_logger(self, module: Any, call: ast.Call, name: Optional[str]) -> Optional[str]:
        """Why a logger-named by-name consumer is not read as one (R1093 1), or None: a name not a logger method, or
        no consumer hand-in, keeps the name's reading."""
        if self.consumer is None or name not in _LOGGER_METHODS or not isinstance(call.func, ast.Attribute):
            return None
        return self.consumer(module, call)

    def _construction_closed(self, target: Any, is_class: bool) -> bool:
        """Whether constructing each class *target* may make (a class target: it and its runs_as; an __init__ target:
        its runs_as, else the __init__'s own class) lets the new object out nowhere (R1089 1): its first __init__ along
        the MRO read as a summary of its first parameter with no cause, and no __new__, metaclass or outside class in
        the way."""
        assert self.construction is not None
        if is_class:
            classes = (target.def_, *target.runs_as)
        else:
            own = DefKey(target.def_.module, target.def_.qualname.rsplit(".", 1)[0])
            classes = tuple(target.runs_as) or (own,)
        for cls in classes:
            init, why = self.construction(cls)
            if why is not None:
                return False
            if init is None:
                continue  # object's __init__: runs nothing
            try:
                first = next(iter(self.view.params_of(init)), None)
            except Exception:  # noqa: BLE001 -- a def the view does not hold
                return False
            summary = self.summary(init, first.name, False, 1) if first is not None else None
            if summary is None or summary.causes:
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
                reached.open(CAUSE_ESCAPE, span_of(module, node), "used in a nested scope")
                continue
            read = self._reaching(module, node)
            if read is None:
                reached.open(CAUSE_WALK_STOPPED, span_of(module, node), "a read the view does not place")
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
            reached.hop(LATER_PASS, reached.statements)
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
                used = outer if isinstance(outer, ast.Call) and outer.func is up else up
                reached.open(CAUSE_CONTAINER, span_of(module, used), f"a list used by its {up.attr}")
                return reached
            if up.attr == FLUSH_METHOD and isinstance(outer, ast.Call) and outer.func is up:
                flush = self.flushes.get(span_of(module, outer))
                if flush is None:
                    reached.open(CAUSE_DEFERRED_PUT, span_of(module, outer),
                                 "a valuesMap snapshot not read as a run (deferred, step 5)")
                elif later:
                    carried = self._carries(outer)
                    if carried is not None:  # else the call surely does not carry A (1b): not A's flush
                        value, may, why = carried
                        reached.statements |= set(flush[0])
                        reached.hop(flush[1] or IN_FUNCTION, flush[0])
                        changed = [self.changed_puts[one.site] for one in flush[0]
                                   if flush[1] == BULK_PUT and getattr(one, "site", None) in self.changed_puts]
                        for statement in flush[0]:
                            if changed:
                                reached.note(statement, (UNKNOWN, ()), may, "the put changed before its run")
                            else:
                                reached.note(statement, value, may, why)
                        for where in changed:  # the census rewrote or opened the put (step 5): its vars may differ
                            reached.open(CAUSE_DEFERRED_PUT, span_of(module, outer),
                                         f"the put rewritten or opened before its run ({where})")
                return reached
            if isinstance(outer, ast.Call) and outer.func is up:
                return self._method(module, scope, outer, later, depth)  # a method of it (R789 1)
            if later and isinstance(up.ctx, ast.Load) and self._may_be_attr(up.attr):
                reached.add(self._value(module, scope, func, up, parents, depth), "bind")  # R801: where it ends
            return reached  # an attribute read or store on it
        if isinstance(up, ast.For) and up.iter is node and items:
            target = up.target
            if isinstance(target, ast.Name):
                item = Binding(span_of(module, up), target.id)
                reached.add(self._follow(module, scope, func, target.id, {item}, after, False, depth))
            else:
                reached.open(CAUSE_CONTAINER, span_of(module, up), "a loop over the list unpacking its items")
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
            reached.open(CAUSE_CONTAINER, span_of(module, up), "put in another container")
            return reached
        if isinstance(up, ast.keyword) and up.value is node:
            return self._keyword(module, scope, func, node, up, parents, later, items, depth)
        if isinstance(up, ast.Call) and node in up.args:
            ruled = self._by_rule(module, scope, func, up, node, parents, after, later, items, depth)
            if ruled is not None:
                return ruled
            if not items and isinstance(up.func, ast.Attribute) and up.func.attr in LIST_PUTS and \
                    isinstance(up.func.value, ast.Name):  # fmt: skip
                return self._listed(module, scope, func, up.func.value, after, depth, up)
            return self._handed(module, scope, func, up, node, later, items, depth)
        if isinstance(up, ast.Compare):
            return reached  # a test reads it
        reached.open(CAUSE_ESCAPE, _at(module, up, node),
                     f"used in {type(up).__name__}" if not isinstance(up, ast.Return) else "returned")
        return reached

    def _by_rule(self, module: Any, scope: DefKey, func: ast.AST, call: ast.Call, given: ast.Name,
                 parents: dict[int, ast.AST], after: tuple[int, int], later: bool, items: bool,
                 depth: int) -> Optional[Reached]:  # fmt: skip
        """Step 4 part 2's reader rules for calls with no corpus target, by form and by the builtin or stdlib name (a
        name the module binds otherwise is not taken, :meth:`_rule_name`); None for any other call, which
        :meth:`_handed` reads as before.
        - ``object.__setattr__(o, n, v)`` / ``setattr(o, n, v)``: *o* the followed object, an attribute store on it,
          read as ``o.x = v`` is (any name; an overwrite of A loses the stored value, it lets nothing out) -- for
          ``setattr`` through *o*'s class's own ``__setattr__`` where the corpus defines one (:meth:`_class_setattr`);
          *v* the followed object, put into a field of *o*, as ``p.x = obj`` is -- open, "put in a field by setattr".
        - ``object.__getattribute__(o, n)``: getattr's rule (R785 4 / R830 2) -- A's name or a name not a constant,
          after the store, follows the value; any other name passes.  (It returns the raw value, no get-time kinds:
          a matter for R851's value readers, not for where a store persists.)
        - Not ``copy.copy`` / ``copy.deepcopy`` (R908): the copied spec classes run ``__getstate__`` /
          ``__setstate__`` (values through ``__getattribute__``, the changed set reset), and a shallow copy of a
          holder shares the object -- a closed call, open, as before.
        - ``enumerate(lst)`` / ``zip(..., lst, ...)`` as a ``for``'s iter, the followed name holding a list: its
          items reach the target's element at the list's place -- 1 for enumerate, the argument's for zip -- followed
          as ``for x in lst`` is; an element not a bare name, "a loop over the list unpacking its items"."""
        kind = self._rule_name(module, call)
        if kind is None:
            return None
        reached = Reached()
        args = call.args
        if kind in ("setattr", "object.__setattr__") and not items and len(args) == 3:
            if args[0] is given:
                return self._class_setattr(module, scope, call, later, depth) if kind == "setattr" else reached
            if args[2] is given:
                reached.open(CAUSE_ESCAPE, span_of(module, call), "put in a field by setattr")
                return reached
            return None
        if kind == "object.__getattribute__" and not items and len(args) == 2 and args[0] is given:
            name = args[1]
            if later and self._may_be_attr(name.value if isinstance(name, ast.Constant) else None):
                reached.add(self._value(module, scope, func, call, parents, depth), "bind")
            return reached
        if kind in ("enumerate", "zip") and items:
            loop = parents.get(id(call))
            if not (isinstance(loop, ast.For) and loop.iter is call):
                return None
            place = 1 if kind == "enumerate" else next(index for index, one in enumerate(args) if one is given)
            if kind == "enumerate" and not (args and args[0] is given):
                return None
            target = loop.target
            element = target.elts[place] if isinstance(target, ast.Tuple) and len(target.elts) > place else None
            if not isinstance(element, ast.Name):
                reached.open(CAUSE_CONTAINER, span_of(module, loop), "a loop over the list unpacking its items")
                return reached
            item = Binding(span_of(module, loop), element.id)
            reached.add(self._follow(module, scope, func, element.id, {item}, after, False, depth))
            return reached
        return None

    def _class_setattr(self, module: Any, scope: DefKey, call: ast.Call, later: bool, depth: int) -> Reached:
        """``setattr(o, n, v)`` on the followed object *o* is ``o.__setattr__(n, v)`` (R911 review): each site at the
        call (the builtin call's, and the implicit ``__setattr__``'s where callsites records one) -- a corpus class's
        ``__setattr__`` its targets, each one's summary for its first parameter, as a method called on *o*
        (:meth:`_on_self`); object's own (a closed site, no target), an attribute store, nothing.  Not through
        ``arguments_at``: at a setattr site it binds *o* to ``__setattr__``'s *name* and *n* to *value* (a shift by
        one), which read ``self._limitValue[name]`` as *o* used in a subscript.  No site: open, "a setattr no site
        holds"."""
        span = span_of(module, call)
        sites = [one for one in self.calls_from(scope) if one.site.span == span]
        reached = Reached()
        if not sites:
            reached.open(CAUSE_UNRESOLVED_CALL, span, "a setattr no site holds")
            return reached
        for site in sites:
            reached.add(self._on_self(site, later, depth, builtin_passes=True))
        return reached

    def _dunders_run(self, builtin: str, depth: int, at: Span) -> Reached:
        """What a builtin of BUILTIN_READERS runs on the object it is handed where a corpus class the object may be
        (:meth:`_family`) defines the dunder (BUILTIN_DUNDERS; R913 2): that dunder's summary for its first parameter,
        read through as :meth:`_on_self` reads a method -- but, for getattr / hasattr, the named attribute's value
        ``__getattribute__`` / ``__getattr__`` hands back (READ_BACK in the summary, blind to the name): getattr's own
        rule follows that value at the call by its name (R830 2), and hasattr consumes it.  Counted on the pins (p2d):
        the dunders met are JobSpec's and FileSpec's ``__getattribute__`` (129 / 129 stores, through getattr), whose
        summaries hold READ_BACK alone -- so nothing moves today; a dunder that lets the object out would open it.  An
        outside class's dunder, and any dunder where the owner is not known (:meth:`_family` names no class), meets no
        closing here: R785 4's premise stands for them -- a builtin reader handing the object to outside or unread
        code is read as only reading it (R916; their count is carried to the view fix's measure)."""
        reached = Reached()
        dunders = BUILTIN_DUNDERS.get(builtin, ())
        if not dunders:
            return reached
        for cls in self._family(self._owner)[0]:
            for dunder in dunders:
                def_ = DefKey(cls.module, f"{cls.qualname}.{dunder}")
                if def_ not in self.view.index.records:
                    continue
                try:
                    params = self.view.params_of(def_)
                except Exception:  # noqa: BLE001
                    params = []
                if not params:
                    reached.open(CAUSE_UNRESOLVED_CALL, at, "a dunder the view does not bind")
                    continue
                summary = self.summary(def_, params[0].name, False, depth + 1)
                if summary is None:
                    reached.open(CAUSE_UNRESOLVED_CALL, at, "a callee the view does not hold")
                    continue
                part = summary.open_part()
                if builtin in ("getattr", "hasattr"):  # the value read back: getattr's rule follows it, hasattr's drops
                    part.causes.discard(READ_BACK)
                    part.opens = {one for one in part.opens if one[0] != CAUSE_READ_BACK}
                reached.add(part)
        return reached

    def _family(self, owner: Any) -> tuple[frozenset, bool]:
        """The corpus classes a followed object of the class *owner* may be -- *owner*, the classes above it and the
        classes below it, by their bases' names (corpus.base_name, the one reading of R884 4) -- and whether one of
        them has a base that is neither a corpus class nor a builtin class (an outside class, whose own dunders run
        outside code with the object; R913 1).  An owner the index does not name: no class, an outside base (the
        safe side)."""
        if owner is None or owner not in self.view.index.records:
            return frozenset(), True
        held = self._families.get(owner)
        if held is not None:
            return held
        nodes = self._classes_by_name()
        bases_of = {key: bases for named in nodes.values() for key, bases in named}
        found, todo, outside = set(), [owner], False
        while todo:
            key = todo.pop()
            if key in found:
                continue
            found.add(key)
            for name in bases_of.get(key, ()):
                if name in nodes:
                    todo.extend(one for one, _bases in nodes[name])
                elif not isinstance(getattr(builtins, name, None), type):
                    outside = True
        names = {key.qualname.rsplit(".", 1)[-1] for key in found}
        grew = True
        while grew:  # the classes below, by a base named as one of the family
            grew = False
            for key, bases in bases_of.items():
                if key not in found and set(bases) & names:
                    found.add(key)
                    names.add(key.qualname.rsplit(".", 1)[-1])
                    outside = outside or any(name not in nodes and not isinstance(getattr(builtins, name, None), type)
                                             for name in bases)  # fmt: skip
                    grew = True
        held = (frozenset(found), outside)
        self._families[owner] = held
        return held

    def _classes_by_name(self) -> dict[str, list[tuple[DefKey, tuple[str, ...]]]]:
        """Every corpus class by its name, with its bases' names (once per Persisted)."""
        if self._class_nodes is None:
            nodes: dict[str, list[tuple[DefKey, tuple[str, ...]]]] = {}
            for key, record in self.view.index.records.items():
                if record.kind != "class":
                    continue
                tree = self.view.index.trees.get(key.module)
                node = next((one for one in ast.walk(tree) if isinstance(one, ast.ClassDef) and one.name == record.name
                             and one.lineno == record.span.line), None) if tree is not None else None  # fmt: skip
                bases = tuple(base_name(one) for one in node.bases) if node is not None else ("<not read>",)
                nodes.setdefault(record.name, []).append((key, bases))
            self._class_nodes = nodes
        return self._class_nodes

    def _may_be_attr(self, name: Any) -> bool:
        """Whether a read by *name* -- an attribute's, getattr's or ``object.__getattribute__``'s name, None where it is
        computed -- may read A, so its value is followed: A not known, a computed name, or A's own (R910: one rule for
        the three reads; with A unknown every name may be A's)."""
        return self._attr is None or name is None or name == self._attr

    def _rule_name(self, module: Any, call: ast.Call) -> Optional[str]:
        """The name a part-2 rule reads *call* by, only where the module leaves it Python's own (:meth:`_builtin`):
        ``setattr`` / ``enumerate`` / ``zip``; ``object.__setattr__`` / ``object.__getattribute__``."""
        func_ = call.func
        if isinstance(func_, ast.Name):
            if func_.id in ("setattr", "enumerate", "zip") and self._builtin(module, func_.id):
                return func_.id
            return None
        if isinstance(func_, ast.Attribute) and isinstance(func_.value, ast.Name):
            held = func_.value.id
            if held == "object" and func_.attr in ("__setattr__", "__getattribute__") and \
                    self._builtin(module, "object"):  # fmt: skip
                return f"object.{func_.attr}"
        return None

    def _keyword(self, module: Any, scope: DefKey, func: ast.AST, node: ast.Name, keyword: ast.keyword,
                 parents: dict[int, ast.AST], later: bool, items: bool, depth: int) -> Reached:  # fmt: skip
        """A keyword argument (R785 1): a hand-off to the parameter it names; a ``**`` spread is open."""
        call = parents.get(id(keyword))
        if keyword.arg is None:
            return Reached.opened(CAUSE_ESCAPE, _at(module, keyword, node), "spread by **")
        if not isinstance(call, ast.Call):
            return Reached.opened(CAUSE_ESCAPE, _at(module, keyword, node), "used in keyword")
        return self._handed(module, scope, func, call, node, later, items, depth)

    def _method(self, module: Any, scope: DefKey, call: ast.Call, later: bool, depth: int) -> Reached:
        """A method called on the followed object (R789 1): each target's summary for its first parameter (the
        object is ``self`` there) -- what persists it there and what lets it out; an unresolved method is open."""
        span = span_of(module, call)
        site = next((one for one in self.calls_from(scope) if one.site.span == span), None)
        if site is None:
            return Reached.opened(CAUSE_UNRESOLVED_CALL, span, "a method call no site holds")
        return self._on_self(site, later, depth)

    def _on_self(self, site: Any, later: bool, depth: int, builtin_passes: bool = False) -> Reached:
        """What a site whose targets run with the followed object as ``self`` reaches: each target's summary for its
        first parameter.  An unresolved site is open; a closed one with no target is open too ("a closed method
        call"), but where *builtin_passes* and the closing is builtin_runs_no_corpus_code (no corpus class the object
        may be defines the dunder) while no class it may be has an outside base (:meth:`_family`, R913 1): object's
        own ``__setattr__``, an attribute store, nothing.  An outside base's ``__setattr__`` runs outside code with
        the object, so there, and under any other closing, it stays open."""
        reached = Reached()
        at = site.site.span  # every cause here is at the call
        for outcome in site.outcomes:
            if outcome.open is not None:
                reached.open(CAUSE_UNRESOLVED_CALL, at, "an unknown method")
                continue
            if outcome.closed is not None and not outcome.targets:
                if not (builtin_passes and outcome.closed.name == BUILTIN_RUNS_NO_CORPUS_CODE
                        and not self._family(self._owner)[1]):  # fmt: skip
                    reached.open(CAUSE_UNRESOLVED_CALL, at, f"a closed method call ({outcome.closed.name})")
                continue
            for target in outcome.targets:
                try:
                    params = self.view.params_of(target.def_)
                except Exception:  # noqa: BLE001
                    params = []
                if not params or target.via != "instance":
                    reached.open(CAUSE_UNRESOLVED_CALL, at, "a method the view does not bind")
                    continue
                summary = self.summary(target.def_, params[0].name, False, depth + 1)
                if summary is None:
                    reached.open(CAUSE_UNRESOLVED_CALL, at, "a callee the view does not hold")
                    continue
                if not later:
                    summary = summary.open_part()
                reached.add(summary, "call")
        return reached

    def _listed(self, module: Any, scope: DefKey, func: ast.AST, lst: ast.Name, after: tuple[int, int],
                depth: int, call: ast.Call) -> Reached:  # fmt: skip
        """The object appended / extended into the list *lst*: the list's binding, followed as a list from the store
        on (a list handed before the store does not take its value)."""
        reached = Reached()
        bindings = self._reaching(module, lst)
        if not bindings:
            reached.open(CAUSE_WALK_STOPPED, span_of(module, call), "a list the view does not read")
            return reached
        if self._made_here(module, scope, bindings) != "made":
            # a parameter's or another holder's list
            reached.open(CAUSE_CONTAINER, span_of(module, call), "put in a list held elsewhere")
        reached.add(self._follow(module, scope, func, lst.id, set(bindings), after, True, depth), "container")
        return reached

    def _handed(self, module: Any, scope: DefKey, func: ast.AST, call: ast.Call, given: ast.AST, later: bool,
                items: bool, depth: int) -> Reached:  # fmt: skip
        """*given* (the object, or a list display / list of them with *items*) handed to *call*: each target's
        summary for the parameter it binds."""
        reached = Reached()
        if isinstance(call.func, ast.Name) and call.func.id in BUILTIN_READERS and self._builtin(module, call.func.id):
            name = call.args[1] if call.func.id == "getattr" and len(call.args) > 1 else None
            if name is not None and later and self._may_be_attr(name.value if isinstance(name, ast.Constant) else None):
                # A's name, or a name not read (it may be A's, R830 2): where its value ends
                reached.add(self._value(module, scope, func, call, self._parents_of(func), depth), "bind")
            if not items:
                reached.add(self._dunders_run(call.func.id, depth, span_of(module, call)))  # its own dunder (R913 2)
            return reached  # a builtin that only reads it (R785 4)
        span = span_of(module, call)
        site = next((one for one in self.calls_from(scope) if one.site.span == span), None)
        if site is None:
            reached.open(CAUSE_UNRESOLVED_CALL, span, "a call no site holds")
            return reached
        callee = ast.unparse(call.func)
        for outcome in site.outcomes:
            if outcome.open is not None:
                if "taskBufferIF" in callee:
                    reached.open(CAUSE_JEDI_PIPE, span, "the JEDI pipe left open")
                else:
                    reached.open(CAUSE_UNRESOLVED_CALL, span, "an unknown call")
                continue
            if outcome.closed is not None and not outcome.targets:
                reached.open(CAUSE_UNRESOLVED_CALL, span, f"a closed call ({outcome.closed.name})")
                continue
            for target in outcome.targets:
                record = self.view.index.records.get(target.def_)
                defs = self._constructed(target) if record is not None and record.kind == "class" else [target.def_]
                if not defs:
                    reached.open(CAUSE_UNRESOLVED_CALL, span, "a class whose __init__ is not read")
                    continue
                for def_ in defs:
                    try:
                        bound = self.view.arguments_at(site.site, def_, target.via)
                    except Exception:  # noqa: BLE001
                        reached.open(CAUSE_UNRESOLVED_CALL, span, "a call the view does not bind")
                        continue
                    at = span_of(module, given)
                    names = [name for name, arg in bound.items() if getattr(arg, "expr", None) == at]
                    if len(names) != 1:
                        reached.open(CAUSE_UNRESOLVED_CALL, span, self._unbound(def_))
                        continue
                    summary = self.summary(def_, names[0], items, depth + 1)
                    if summary is None:
                        reached.open(CAUSE_UNRESOLVED_CALL, span, "a callee the view does not hold")
                        continue
                    if not later:
                        summary = summary.open_part()  # handed before the store: only what lets it out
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
        """The read-back value's end not read at *node*: open, read-back, at *node*."""
        return Reached(causes={READ_BACK}, opens={(CAUSE_READ_BACK, span_of(module, node))},
                       ends={(module.path, getattr(node, "lineno", 0), why)})  # fmt: skip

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
                why = self._not_a_logger(module, call, name)
                if why is not None:
                    return self._unknown(module, call, f"handed to {name} on {why}")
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
            callee = self._value_param(target.def_, names[0], depth + 1, seen)
            if callee is None:
                return self._unknown(module, call, "a callee the view does not hold")
            reached.add(callee, "bind")
        return reached

    def _value_param(self, def_: DefKey, param: str, depth: int, seen: frozenset) -> Optional[Reached]:
        """A callee's parameter holding the value: its reads followed (the value summary, memoised with the
        attribute and its tables by _value's key)."""
        try:
            func = self.view.node_of(def_)
            record = self.view.index.records.get(def_)
        except Exception:  # noqa: BLE001
            func, record = None, None
        if func is None or record is None:
            return None  # the caller opens it at its call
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
                    why = self._not_a_logger(module, up, callee)
                    if why is None:
                        continue
                    return self._unknown(module, node, f"the dict handed to {callee} on {why}")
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

    def summary(self, def_: DefKey, param: str, items: bool, depth: int = 0) -> Optional[Reached]:
        """What *def_* does with its parameter *param* (with *items*, with each item of the list it is): the flushes
        persisting it, and the causes letting it out, transitively.  A cut here (a cycle, the depth limit) is at
        *def_* -- the summary is shared by every store reaching it, so never at a store.  None where the view does
        not hold *def_*: the caller opens it at its own call ("a callee the view does not hold")."""
        key = (def_, param, items, self._attr, self._tables, _keyed(self._owner))
        held = self._summaries.get(key)
        if held is not None:
            return held
        try:
            func = self.view.node_of(def_)
            record = self.view.index.records.get(def_)
        except Exception:  # noqa: BLE001
            func, record = None, None
        if func is None or record is None:
            return None
        if depth > self.depth:
            return Reached.opened(CAUSE_WALK_STOPPED, record.span, "too deep")
        self._summaries[key] = Reached.opened(CAUSE_WALK_STOPPED, record.span, "a cycle")  # read while built: open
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


def _stop_kind(stop: str) -> str:
    """A callers_of stop's kind, short (its sites and rules left off): ``implicit:__init__ via a dynamic lookup:
    a.py:1, ...`` -> ``implicit:__init__ via a dynamic lookup``."""
    return stop.split(" at ", 1)[0].split(": ", 1)[0]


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


def _at(module: Any, node: Any, inner: ast.AST) -> Span:
    """The Span a cause opens at: *node*'s, or *inner*'s (the read inside it) where *node* has no place of its own --
    a withitem, a comprehension, a match case, or none."""
    return span_of(module, node if node is not None and hasattr(node, "lineno") else inner)


def _open_order(one: tuple[str, Span]) -> tuple[Any, ...]:
    """persisted_open's order: by name, then by place."""
    name, at = one
    return (name, repr(at.module), at.line, at.col, at.end_line, at.end_col)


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


def record(reached: Reached) -> tuple[tuple[Any, ...], tuple[dict[str, Any], ...]]:
    """The persisted_by entries and the persisted_open causes for what a store reached (the wiring, R1088): one entry
    per statement, sorted by its key, with its hops, its value and whether it is kept on doubt; one cause per (name,
    at) -- a closed name and the Span where the answer opens (spec v0.45.12, R1096 - R1102)."""
    from bamboo.codemap.panda.writes import PersistedEntry

    entries = []
    for statement in sorted(reached.statements, key=repr):
        kind, transforms = reached.values.get(statement, (UNKNOWN, ()))
        entries.append(PersistedEntry(statement, tuple(sorted(reached.statement_hops.get(statement, ()))), kind,
                                      tuple(transforms), statement in reached.may))  # fmt: skip
    return tuple(entries), tuple({"cause": name, "at": at} for name, at in sorted(reached.opens, key=_open_order))


def with_persisted(writes: Iterable[Any], persisted: "Persisted") -> tuple[list[Any], dict[str, int]]:
    """*writes* with each attribute store's persisted_by / persisted_open read (the wiring, R1066 / R1088): a store of
    an attribute whose role is a writer's, by :meth:`Persisted.of`; one whose role is in writes.NOT_WRITERS, or with
    no attribute read, by its stated cause.  An SQL Write is its own flush: unchanged.  The counts by outcome.  A
    *persisted* lacking a hand-in the wiring needs (:attr:`Persisted.missing`) is refused (R1095): its answers are the
    measure's, closer than the wiring's."""
    import dataclasses

    from bamboo.codemap.panda.writes import NOT_WRITERS

    if persisted.missing:
        raise ValueError(f"persisted_by not written from a Persisted without {', '.join(persisted.missing)} (R1095)")
    out: list[Any] = []
    counts: dict[str, int] = {}
    by: tuple[Any, ...]
    causes: tuple[dict[str, Any], ...]
    for one in writes:
        if getattr(one, "statement", None) is not None:
            out.append(one)
            continue
        # outside the population (R1088 3), never an empty persisted_open: a NOT_WRITERS role ("not a store a flush is
        # read for"), or no attribute read ("the attribute is not read") -- at the store; the build log counts them
        store_at = one.site if isinstance(one.site, Span) else one.site.span
        if one.role in NOT_WRITERS:
            label, by, causes = "not a writer", (), ({"cause": CAUSE_ROLE_UNREAD, "at": store_at},)
        elif one.attribute is None:
            label, by, causes = "no attribute", (), ({"cause": CAUSE_WALK_STOPPED, "at": store_at},)
        else:
            outcome, reached = persisted.of(one)
            by, causes = record(reached)
            label = outcome
        counts[label] = counts.get(label, 0) + 1
        out.append(dataclasses.replace(one, persisted_by=by, persisted_open=causes))
    return out, dict(sorted(counts.items()))


def family_tables(runs_as: Callable[[Any], tuple[Iterable[Any], Any]], mro: Optional[Callable[[Any], Any]],
                  schema: dict[str, frozenset[str]], classes: dict[str, frozenset[str]],
                  spec_tables: Callable[[str], Iterable[str]], table_columns: Callable[[str], frozenset[str]],
                  values_map: Optional[Callable[[Any], Any]]) -> Callable[[Any, str], list[str]]:
    """Persisted's *tables_of* (R804 3, 1b's R814 1 (b); step 4's probe_p3.tables_after made a shared part, R1088 4):
    the tables holding the rows of a class of A's family -- writers_of's family: the classes below the owner
    (*runs_as*) and each one's MRO -- by the schema's reading (recognizers.tables.rows_of over *schema*'s columns and
    *classes*, the declared attributes lowered); and, for an attribute its class's valuesMap overrides, the family's
    learned spec_class tables (*spec_tables*) that have A's column."""
    from bamboo.codemap.panda.recognizers.tables import rows_of

    rows: dict[str, set[str]] = {}
    for table, columns in schema.items():
        cls = rows_of(columns, classes)
        if cls:
            rows.setdefault(cls, set()).add(table)

    def family(owner: Any) -> set[str]:
        name = getattr(owner, "qualname", None)
        if not name:
            return set()
        if not isinstance(owner, DefKey):
            return {name.rsplit(".", 1)[-1]}
        below, _unresolved = runs_as(owner)
        found: set[Any] = set()
        for one in below:
            order = mro(one) if mro is not None else None
            found.update(order or [one])
        return {one.qualname.rsplit(".", 1)[-1] for one in found}

    def tables_of(owner: Any, attribute: str) -> list[str]:
        names = family(owner)
        found = {table for name in names for table in rows.get(name, ())}
        read = values_map(owner) if values_map is not None and hasattr(owner, "module") else None
        if read is not None and attribute in read.overridden:
            for name in names:
                for table in spec_tables(name):
                    if attribute.lower() in table_columns(table):
                        found.add(table.rsplit(".", 1)[-1].lower())
        return sorted(found)

    return tables_of
