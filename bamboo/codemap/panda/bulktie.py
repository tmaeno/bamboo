"""The bulk tie (spec 11.1, statements run later, (c1); M2 step 5, design step 5 (ii); the auditor's R1067 / R1068,
the positive list of R1074 - R1076).

A deferred run (:class:`bamboo.codemap.panda.sqleval.DeferredCall`) stores ``{"sql": S, "vars": V}`` in a mapping its
function takes as a parameter.  A runner function makes that mapping, hands it down -- by keyword, or as a dict entry
of that name spread into the call, with each forwarder passing its own parameter on -- combines what the puts stored
and runs it by ``executemany`` over ``M[k]["sqls"]`` for each key ``k`` of a literal key list (the bulk path:
``bulk_insert_new_jobs`` over ``insertNewJob``'s ten puts).  The census reads every such put and runner of the corpus
and ties each put to the run that runs it (``Write.runs_at``, ``Statement.deferred``, the run's ``runs_deferred``).

Whether a put's vars may differ at the run from what the put stored is read as a positive list, closed by
construction: every use of every object a put's vars can reach is on the list, or it opens the key -- so the census
errs only toward a stop.  The parts (design_step5_positive.md):

1. scope: each held object's whole life in its put's function, from its birth through the put to the end and a
   loop's later pass; the mapping's uses in every function holding it, and the runner's up to the run;
2. origin: the vars list and each bind dict in it made fresh in the put's function -- a display, or a listed fresh
   answer -- and each element a held list takes made fresh too (a parameter, an attribute, an item or another call's
   answer opens);
3. before the put, building forms only (a store into a bind dict takes any value; a held list takes fresh bind dicts
   only) and reads (a test, a comparison, an index, a format, len / str / repr / isinstance, a dict's keys); after
   it, reads only.  An alias, a reference stored, a call handed the object, a method's answer on it, iterating a held
   list, a with / match header, a capture: off the list;
4. a fresh rebinding dominating a use ends the name's life there (:class:`_Flow`);
5. (i): a cursor execute / executemany taking it in the other arm of the if holding the put, on that pass;
6. a fresh answer: a call whose receiver's classes (mypy) all run one def for themselves and every class below
   (:meth:`ColumnMethods.method_def`, R1076 C) with a body in :data:`FRESH_ANSWERS`;
7. a bind value may be anything: a closed bind value is a literal (sqlwrites.with_bind_values), which an in-place
   change of a value object cannot falsify (R1076);
8. locals / vars / eval / exec in a function opens every key it puts or holds;
9. the mapping's list: its puts, a forward (a call whose receiver's classes all run one def taking it at its own
   parameter of that name, R1076 D) and a test; the runner's: the mapping and the origin made afresh, the hand-off
   into a holder and the holders' listed uses (another constant key, an update into a name, the spread into a call
   running such a def, len, the loop binding a holder), the combine (init / copy), tests, the run's loop and the run.

A key opened is "rewritten before the run at <function>:<line>" -- the first change off the list, else the first use
-- never the put's own sources (R1062 2): the SetFroms naming a bind at its put gain that stop.

It stops, fail-closed, where the shape is not read whole; the put then gets an open SQL Write with no table, which
opens every table (the tableless rule, R767):

- (a) a runner whose key list is not a literal list of strings, or whose run no loop over that list reaches;
- (c) a mapping parameter handed by more than one origin, or an origin whose function holds no run or more than one,
  or a put function handed it by position at its index (anything but the caller's own parameter) or by ``*args`` /
  ``**`` from a function that is no origin: a put's runner is not one;
- (d) a put whose key is not a string constant, or not in its runner's key list, or whose mapping is no parameter or
  is handed by no origin: it may never run.

A put whose text is a hole is step 3's tableless SQL Write already (R767, R1067 3).  Every call of a put function is
counted by how it hands the mapping (R1069 3); on pins s and j alike, of 35: 28 do not pass it, 2 pass it by keyword,
4 forward the caller's own parameter by position, and 1 -- the runner's -- spreads ``**kwargs`` holding the dict entry
that names it (its ``*args`` cannot also reach the index: that would be a TypeError).
"""

from __future__ import annotations

import ast
import dataclasses
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from bamboo.codemap.core.keys import DefKey, Module, SiteKey, Span
from bamboo.codemap.panda import bulkpins, sqleval

#: The methods that change a container they are called on.
_MUTATORS = frozenset({"append", "extend", "update", "pop", "popitem", "insert", "remove", "clear", "setdefault",
                       "sort", "reverse", "__setitem__", "__delitem__"})  # fmt: skip
#: Every key of a mapping (a rewrite or a stop whose key is not one constant).
EVERY_KEY = "*"
#: The fresh answers (part 6), by (method, body hash -- columnmethods.body_hash): the bodies read as answering a dict
#: they make (``ret = {}``, filled with the object's values, returned): JobSpec.valuesMap (pandaserver/taskbuffer/
#: JobSpec.py 441 on pin s) and FileSpec.valuesMap (FileSpec.py 128); pins s and j alike.  Another body -- the other
#: valuesMap definitions too -- is not listed until read: a put taking its answer opens.
FRESH_ANSWERS = frozenset({("valuesMap", "97ae2821"), ("valuesMap", "2f7f25a6")})


@dataclass(frozen=True)
class Types:
    """What the census asks of mypy and of the corpus's classes (parts 6 and 9; R1076 C, D): *receivers* the classes
    of the value at a Span (types_mypy.Types.receiver_classes); *classes* the column-method census over the build's
    classes (columnmethods.ColumnMethods: ``method_def``, ``body_key``, ``node``); *fresh* the listed fresh answers;
    *mro* mypy's MROs (types_mypy.Types.mro), which method_def reads the classes below by (None: the census's own).
    Without it the census reads no call as fresh, a forward or the spread: those keys open."""

    receivers: Callable[[Span], Any]
    classes: Any
    fresh: frozenset[tuple[str, str]] = FRESH_ANSWERS
    mro: Optional[Callable[[DefKey], Any]] = None


@dataclass(frozen=True)
class Put:
    """One deferred run's store: its module, function, line, the SiteKey its SQL Writes sit at, the mapping (the
    function's parameter) and the key."""

    module: Module
    func: str
    line: int
    site: SiteKey
    mapping: str
    key: object
    node: Any = field(compare=False, repr=False)
    scope: Any = field(compare=False, repr=False)


@dataclass(frozen=True)
class Runner:
    """A run of a combined mapping: its function, the run's SiteKey, the literal key list (None where not one), the
    origin (the runner's own dict handed down) and the mapping it runs."""

    module: Module
    func: str
    site: SiteKey
    keys: Optional[tuple[str, ...]]
    mapping: str
    line: int
    node: Any = field(compare=False, repr=False)
    #: The run's own call (the executemany), as the tree holds it.
    call: Any = field(default=None, compare=False, repr=False)


@dataclass
class Census:
    """What the census read: the ties (a put's site -> its run's site), the keys each run runs, each put's mapping and
    key, the rewritten puts (site -> where, ``function:line``), the puts it opens (site -> why), the segments it read,
    and its stop lines."""

    runs_at: dict[SiteKey, SiteKey] = field(default_factory=dict)
    runs_deferred: dict[SiteKey, tuple[str, ...]] = field(default_factory=dict)
    deferred: dict[SiteKey, tuple[str, str]] = field(default_factory=dict)
    rewritten: dict[SiteKey, str] = field(default_factory=dict)
    opened: dict[SiteKey, str] = field(default_factory=dict)
    segments: list[str] = field(default_factory=list)
    stops: list[str] = field(default_factory=list)
    puts: list[Put] = field(default_factory=list)
    #: How each call of a put function hands the mapping, by form (R1069 3's count).
    handed: dict[str, int] = field(default_factory=dict)
    #: Each use off the list, ``key: function:line form: text`` (the first change, else the first use, is where a
    #: key is rewritten).
    uses: list[str] = field(default_factory=list)
    #: The uses on the list read, by form: R1076 D's count of the forwards and the spread among them.
    listed: dict[str, int] = field(default_factory=dict)
    #: Each lookup a fresh answer, a forward or the spread rests on, as the pinned list read it (R1081).
    pins: list[str] = field(default_factory=list)
    #: The rewritten puts whose first use off the list is no change seen (a call handed it, an alias, not made fresh):
    #: their stop reads "possibly changed before the run" (R1079 8).
    possibly: set[SiteKey] = field(default_factory=set)


def _params(func: ast.AST) -> set[str]:
    args = getattr(func, "args", None)
    if args is None:
        return set()
    return {one.arg for one in (*args.posonlyargs, *args.args, *args.kwonlyargs)}


def _root(node: ast.AST) -> Optional[str]:
    """The name a subscript / attribute chain rests on."""
    while isinstance(node, (ast.Subscript, ast.Attribute)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _chain(node: ast.AST) -> list[ast.AST]:
    """The indices of a subscript chain, outermost root first: ``M[k]["vars"][s]`` -> [k, "vars", s]."""
    out: list[ast.AST] = []
    while isinstance(node, (ast.Subscript, ast.Attribute)):
        if isinstance(node, ast.Subscript):
            out.append(node.slice)
        node = node.value
    return list(reversed(out))


def _key_of(target: ast.AST) -> object:
    """The mapping's key a store under ``M[k]...`` writes: the constant, else every key."""
    chain = _chain(target)
    if chain and isinstance(chain[0], ast.Constant) and isinstance(chain[0].value, str):
        return chain[0].value
    return EVERY_KEY


def _names(node: ast.AST) -> set[str]:
    return {one.id for one in ast.walk(node) if isinstance(one, ast.Name)}


def _empty(node: ast.AST) -> bool:
    """An empty container display, or a dict display of empty ones (``{"sqls": [], "vars": {}}``)."""
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return not node.elts
    if isinstance(node, ast.Dict):
        return all(value is not None and _empty(value) for value in node.values)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("dict", "list"):
        return not node.args and not node.keywords
    return False


def _header(stmt: ast.stmt) -> list[ast.AST]:
    """The expressions *stmt* evaluates itself: the whole of a simple statement, the header of a compound one (its
    test, iterable, context managers), not the statements in its body."""
    if isinstance(stmt, (ast.If, ast.While)):
        return [stmt.test]
    if isinstance(stmt, (ast.For, ast.AsyncFor)):
        return [stmt.iter]
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return [item.context_expr for item in stmt.items]
    if isinstance(stmt, (ast.Try, getattr(ast, "TryStar", ast.Try))):
        return []
    if isinstance(stmt, getattr(ast, "Match", ())):
        return [stmt.subject]  # type: ignore[attr-defined]
    return [stmt]


def _mutations(stmt: ast.stmt) -> list[tuple[str, ast.AST, Optional[ast.AST], str]]:
    """What *stmt* itself changes: ``(form, target, value, method)`` for a store or an augmented store into a subscript
    or a name, and a mutating method's call (its receiver as target, its first argument as value)."""
    out: list[tuple[str, ast.AST, Optional[ast.AST], str]] = []
    if isinstance(stmt, ast.Assign):
        out.extend(("store", target, stmt.value, "") for target in stmt.targets)
    elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
        out.append(("store", stmt.target, stmt.value, ""))
    elif isinstance(stmt, ast.AugAssign):
        out.append(("augmented", stmt.target, stmt.value, ""))
    elif isinstance(stmt, ast.Delete):
        out.extend(("delete", target, None, "") for target in stmt.targets)
    for part in _header(stmt):
        for node in ast.walk(part):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _MUTATORS:
                out.append(("call", node.func.value, node.args[0] if node.args else None, node.func.attr))
    return out


class _Reader:
    def __init__(self, trees: Iterable[tuple[Module, ast.AST]], runs: Iterable[tuple[ast.AST, ast.Call, Module]],
                 span_of: Callable[[Module, ast.AST], Any], types: Optional[Types] = None) -> None:  # fmt: skip
        self.trees = list(trees)
        self.runs = list(runs)
        self.span_of = span_of
        self.types = types
        self.census = Census()
        #: The ids of the fill values read fresh for the put at hand (:meth:`_fills`).
        self._fills_ok: set[int] = set()
        #: The pinned list's store reading (R1079 - R1081), where types are read.
        self._pins = bulkpins.Pins(self.trees, types.receivers, span_of, types.classes) if types is not None else None
        #: The puts whose rewrite so far is a call that may change them, not a change seen.
        self._by_call: set[SiteKey] = set()

    def site(self, module: Module, node: ast.AST) -> SiteKey:
        return SiteKey(self.span_of(module, node), "call")

    # --- the parts ---

    def puts(self) -> list[Put]:
        out = []
        for func, call, module in self.runs:
            if isinstance(call, sqleval.DeferredCall):
                out.append(Put(module, getattr(func, "name", "?"), call.lineno, self.site(module, call), call.mapping,
                               call.key, call, func))  # fmt: skip
        return out

    def functions(self) -> list[tuple[Module, ast.AST]]:
        return [(module, node) for module, tree in self.trees for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]  # fmt: skip

    def origins(self, mappings: set[str]) -> dict[str, list[tuple[Module, ast.AST, str, int]]]:
        """Per mapping parameter name, each place a function hands a dict of its own under that name: a keyword
        ``P=V`` or a dict entry ``"P": V`` whose value is not the function's own parameter P (that is a forward)."""
        found: dict[str, list[tuple[Module, ast.AST, str, int]]] = {}
        for module, func in self.functions():
            own = _params(func)
            for node in ast.walk(func):
                pairs: list[tuple[str, ast.AST, int]] = []
                if isinstance(node, ast.Call):
                    pairs.extend((one.arg, one.value, node.lineno) for one in node.keywords if one.arg is not None)
                elif isinstance(node, ast.Dict):
                    pairs.extend((key.value, value, node.lineno)
                                 for key, value in zip(node.keys, node.values, strict=True)
                                 if isinstance(key, ast.Constant) and isinstance(key.value, str))  # fmt: skip
                for name, value, line in pairs:
                    if name not in mappings:
                        continue
                    if isinstance(value, ast.Name) and value.id == name and name in own:
                        continue  # a forward of the function's own parameter
                    if isinstance(value, ast.Constant) and value.value is None:
                        continue  # handing None: no put runs
                    held = value.id if isinstance(value, ast.Name) else ast.unparse(value)
                    found.setdefault(name, []).append((module, func, held, line))
        return found

    def runners(self) -> list[Runner]:
        """Each run of ``M[k]["sqls"]``'s texts: a loop ``for S in M[k]["sqls"]`` holding an execute / executemany of
        S, its key from an enclosing ``for k in L`` with L one literal list of strings in the function."""
        out = []
        for module, func in self.functions():
            literal = self._literal_lists(func)
            loops = [node for node in ast.walk(func) if isinstance(node, ast.For)]
            for loop in loops:
                it = loop.iter
                chain = _chain(it)
                if not (isinstance(it, ast.Subscript) and len(chain) == 2 and isinstance(chain[1], ast.Constant)
                        and chain[1].value == "sqls" and isinstance(loop.target, ast.Name)):  # fmt: skip
                    continue
                mapping = _root(it)
                text = loop.target.id
                for node in ast.walk(loop):
                    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                            and node.func.attr in ("executemany", "execute") and node.args
                            and isinstance(node.args[0], ast.Name) and node.args[0].id == text):  # fmt: skip
                        key = chain[0]
                        keys = None
                        for outer in loops:
                            if (outer is not loop and isinstance(outer.target, ast.Name) and isinstance(key, ast.Name)
                                    and outer.target.id == key.id and any(n is loop for n in ast.walk(outer))
                                    and isinstance(outer.iter, ast.Name)):  # fmt: skip
                                keys = literal.get(outer.iter.id)
                        out.append(Runner(module, getattr(func, "name", "?"), self.site(module, node), keys,
                                          mapping or "?", node.lineno, func, node))  # fmt: skip
        return out

    @staticmethod
    def _literal_lists(func: ast.AST) -> dict[str, Optional[tuple[str, ...]]]:
        """Each name bound in *func* to a list / tuple display of string constants, bound once; None where bound
        otherwise or more than once."""
        bound: dict[str, list[ast.AST]] = {}
        for node in ast.walk(func):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        bound.setdefault(target.id, []).append(node.value)
        out: dict[str, Optional[tuple[str, ...]]] = {}
        for name, values in bound.items():
            value = values[0]
            strings = isinstance(value, (ast.List, ast.Tuple)) and all(
                isinstance(one, ast.Constant) and isinstance(one.value, str) for one in value.elts)  # fmt: skip
            if len(values) == 1 and strings:
                out[name] = tuple(one.value for one in value.elts)  # type: ignore[attr-defined]
            else:
                out[name] = None
        return out

    # --- the census ---

    def read(self) -> Census:
        c = self.census
        puts = self.puts()
        c.puts = puts
        mappings = {one.mapping for one in puts}
        origins = self.origins(mappings)
        runners = self.runners()
        otherwise = self._handed_otherwise(puts, origins)
        referenced = self._referenced({put.func for put in puts})
        for put in puts:
            # every put is a deferred store, tied or not (R1085 2): an opened put's statement is deferred with no
            # runs_at, its run not read -- never an immediate run at its site
            c.deferred[put.site] = (put.mapping, put.key if isinstance(put.key, str) else repr(put.key))
            if put.func in referenced:
                self._open(put, f"(c) the put function {put.func} is referenced other than by a call "
                                f"({', '.join(referenced[put.func])}): a hand-off through it may be "
                                "missed")  # fmt: skip
                continue
            if put.mapping in otherwise:
                self._open(put, f"(c) {put.mapping} may be handed otherwise than by keyword, a dict entry or a "
                                f"forward: {', '.join(otherwise[put.mapping])}")  # fmt: skip
                continue
            if put.mapping not in _params(put.scope):
                self._open(put, f"(d) the mapping {put.mapping} is no parameter of {put.func}: no runner hands it")
                continue
            handed = origins.get(put.mapping, [])
            if not handed:
                self._open(put, f"(d) no function hands {put.mapping}: the put at {put.func}:{put.line} may never run")
                continue
            if len({(id(func), held) for _module, func, held, _line in handed}) > 1:
                places = sorted(f"{getattr(func, 'name', '?')}:{line}" for _m, func, _h, line in handed)
                self._open(put, f"(c) {put.mapping} is handed by more than one origin: {', '.join(places)}")
                continue
            origin_module, origin_func, origin, origin_line = handed[0]
            own = [one for one in runners if one.node is origin_func]
            if len(own) != 1:
                self._open(put, f"(c) the origin of {put.mapping} at {getattr(origin_func, 'name', '?')}:"
                                f"{origin_line} holds {len(own)} runs of a combined mapping")  # fmt: skip
                continue
            runner = own[0]
            if runner.keys is None:
                self._open(put, f"(a) the run at {runner.func}:{runner.line} has no literal key list")
                continue
            if not isinstance(put.key, str) or put.key not in runner.keys:
                self._open(put, f"(d) the key {put.key!r} of the put at {put.func}:{put.line} is not in the key list "
                                f"of the run at {runner.func}:{runner.line}: it may never run")  # fmt: skip
                continue
            c.runs_at[put.site] = runner.site
        for runner in runners:
            ran = [key for key in runner.keys or () if any(
                c.runs_at.get(put.site) == runner.site and put.key == key for put in puts)]  # fmt: skip
            if ran:
                c.runs_deferred[runner.site] = tuple(ran)
        self._rewrites(puts, origins, runners)
        c.possibly = {site for site in c.rewritten if site in self._by_call}
        self._near_misses(puts)
        return c

    def _referenced(self, names: set[str]) -> dict[str, list[str]]:
        """Per put function name, each value reference to it other than a direct call (R1079 6): an attribute or a bare
        name not called, ``getattr`` with the name as a constant.  Such a reference may be called elsewhere, by a
        name the put-call count does not read."""
        out: dict[str, list[str]] = {}
        for module, tree in self.trees:
            parents = {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
            for node in ast.walk(tree):
                name = (node.attr if isinstance(node, ast.Attribute) else
                        node.id if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) else None)  # fmt: skip
                if name in names:
                    parent = parents.get(id(node))
                    if not (isinstance(parent, ast.Call) and parent.func is node):
                        out.setdefault(name, []).append(f"{module.path}:{getattr(node, 'lineno', 0)}")
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr"
                        and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant)
                        and node.args[1].value in names):  # fmt: skip
                    out.setdefault(node.args[1].value, []).append(f"{module.path}:{node.lineno}")
        return out

    def _handed_otherwise(self, puts: list[Put], origins: dict[str, list]) -> dict[str, list[str]]:
        """Per mapping, each call of a put function that may hand it otherwise than by keyword, a dict entry an origin
        spreads, or a forward of the caller's own parameter: by position at its index, or by ``*args`` / ``**``
        from a function that is no origin.  Every call of a put function is counted by its form
        (:attr:`Census.handed`)."""
        defs: dict[str, tuple[ast.AST, set[str]]] = {}
        for put in puts:
            held = defs.setdefault(put.func, (put.scope, set()))
            held[1].add(put.mapping)
        from_origin = {mapping: {id(func) for _m, func, _h, _l in handed} for mapping, handed in origins.items()}
        out: dict[str, list[str]] = {}
        handed: dict[str, int] = {}
        for module, caller in self.functions():
            own = _params(caller)
            for node in ast.walk(caller):
                if not isinstance(node, ast.Call):
                    continue
                callee = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
                if callee not in defs:
                    continue
                target, mappings = defs[callee]
                args = getattr(target, "args", None)
                params = [one.arg for one in (*args.posonlyargs, *args.args)] if args is not None else []
                for mapping in sorted(mappings):
                    if mapping not in params:
                        continue
                    index = params.index(mapping)
                    if isinstance(node.func, ast.Attribute) and params and params[0] in ("self", "cls"):
                        index -= 1  # a method called on its object
                    starred = any(isinstance(one, ast.Starred) for one in node.args)
                    spread = any(one.arg is None for one in node.keywords)
                    at = f"{module.path}:{node.lineno}"
                    if any(one.arg == mapping for one in node.keywords):
                        form = "keyword"
                    elif not starred and len(node.args) > index:
                        given = node.args[index]
                        if isinstance(given, ast.Name) and given.id == mapping and mapping in own:
                            form = "a forward by position"
                        else:
                            form = "by position"
                            out.setdefault(mapping, []).append(f"by position at {at}")
                    elif starred or spread:
                        if id(caller) in from_origin.get(mapping, set()):
                            form = "*args / ** from the origin, its dict entry naming it"
                        else:
                            form = "*args / ** from no origin"
                            out.setdefault(mapping, []).append(f"by *args / ** at {at}")
                    else:
                        form = "not passed"
                    handed[form] = handed.get(form, 0) + 1
        self.census.handed = handed
        return out

    def _near_misses(self, puts: list[Put]) -> None:
        """A ``{"sql": ..., "vars": ...}`` display no put stores (another container, a computed key): not read as a
        put, so its statement runs nowhere the census knows -- a stop line, so the skip is seen.  A display is a
        put's where it is the stored item of a put of that function: the assigned value at the put's line, or the
        ``M.setdefault(K, {...})`` default of a put on the same mapping and key."""
        placed = {(put.module.path, put.line) for put in puts}
        keyed = {(put.module.path, put.func, put.mapping, put.key) for put in puts}
        for module, func in self.functions():
            name = getattr(func, "name", "?")
            defaults = set()
            for node in ast.walk(func):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "setdefault"
                        and isinstance(node.func.value, ast.Name) and len(node.args) == 2
                        and isinstance(node.args[0], ast.Constant)
                        and (module.path, name, node.func.value.id, node.args[0].value) in keyed):  # fmt: skip
                    defaults.add(id(node.args[1]))
            for node in ast.walk(func):
                if not isinstance(node, ast.Dict) or id(node) in defaults or (module.path, node.lineno) in placed:
                    continue
                keys = {key.value for key in node.keys if isinstance(key, ast.Constant)}
                if keys == {"sql", "vars"}:
                    self.census.stops.append(f"(d) a {{sql, vars}} item stored by a form not read as a put at "
                                             f"{module.path}:{node.lineno} ({name})")  # fmt: skip

    def _open(self, put: Put, why: str) -> None:
        self.census.opened[put.site] = why
        self.census.stops.append(why)

    def _rewrite(self, puts: Iterable[Put], mapping: str, key: object, where: str, by_call: bool = False) -> None:
        """Each put on *mapping* at *key* (every key: EVERY_KEY) rewritten at *where*: the first change found, a
        change of the object itself before a call it is handed to (that only may change it)."""
        for put in puts:
            keyed = key == EVERY_KEY or put.key == key
            if put.mapping != mapping or not keyed:
                continue
            held = self.census.rewritten.get(put.site)
            if held is None or (put.site in self._by_call and not by_call):
                self.census.rewritten[put.site] = where
                if by_call:
                    self._by_call.add(put.site)
                else:
                    self._by_call.discard(put.site)

    # --- the positive list (R1074 - R1076): every use of a held object, of the mapping and of the runner's own
    # objects is on the list, or it opens its key ---

    def _off_list(self, puts: Iterable[Put], mapping: str, key: object, where: str, form: str, text: str,
                  change: bool) -> None:  # fmt: skip
        """A use not on the list at *where* (``function:line``): the puts on *mapping* at *key* (every key: EVERY_KEY)
        rewritten there -- the first change found, else the first use (:meth:`_rewrite`) -- and the use listed in
        :attr:`Census.uses`."""
        named = "every key" if key == EVERY_KEY else str(key)
        self.census.uses.append(f"{named}: {where} {form}: {text[:60]}")
        self._rewrite(puts, mapping, key, where, by_call=not change)

    def _listed(self, form: str) -> None:
        self.census.listed[form] = self.census.listed.get(form, 0) + 1

    def _rewrites(self, puts: list[Put], origins: dict[str, list], runners: list[Runner]) -> None:
        # (1) each put's function: the put's vars made fresh (part 2), and each held object's whole life (parts 1 - 5)
        for put in puts:
            self._put_function(put)
        # (2) every function holding the mapping parameter: each use of the mapping (part 9)
        for mapping in sorted({put.mapping for put in puts}):
            for module, func in self.functions():
                if mapping in _params(func):
                    self._holding(puts, mapping, module, func)
        # (3) the runner: its origin, the run's mapping and the holders of the origin, up to the run (part 9)
        for mapping, handed in origins.items():
            for module, func, origin, _line in handed:
                runner = next((one for one in runners if one.node is func), None)
                if runner is not None:
                    self._runner_side(puts, mapping, module, func, origin, runner)

    # --- (1) the put's function ---

    def _put_function(self, put: Put) -> None:
        func, name = put.scope, put.func
        flow = _Flow(func)
        at = self._put_statement(put, flow)

        def opens(where: str, form: str, text: str = "", change: bool = False) -> None:
            self._off_list([put], put.mapping, put.key, where, form, text, change)

        if at is None:
            opens(f"{name}:{put.line}", "(1) the put's statement is not placed")
            return
        self.census.segments.append(f"{put.module.path}:{name} after its put at {put.line}")
        dynamic = _dynamic(func)
        if dynamic is not None:
            opens(f"{name}:{dynamic}", "(8) locals / vars / eval / exec in the function")
        objects = self._held(put, func, flow, at, opens)
        if objects is None:
            return
        for held, (role, births) in sorted(objects.items()):
            self._life(put, func, flow, at, held, role, births, opens)

    def _held(self, put: Put, func: ast.AST, flow: "_Flow", at: ast.stmt,
              opens: Callable[..., None]) -> Optional[dict[str, tuple[str, list[ast.stmt]]]]:  # fmt: skip
        """Each object the put holds by a name, made fresh in the function (part 2): its role -- ``list`` the vars
        list an executemany takes, ``dict`` a bind dict -- and its births (the bindings reaching the put, or, for an
        element a held list takes, its fill).  None where the vars are not made fresh: the key opened."""
        where = f"{put.func}:{put.line}"
        given = put.node.args[1] if len(put.node.args) > 1 else None
        many = isinstance(put.node.func, ast.Attribute) and put.node.func.attr == "executemany"
        out: dict[str, tuple[str, list[ast.stmt]]] = {}
        if many and isinstance(given, ast.Name):
            roots = [(given.id, "list")]
        elif not many and isinstance(given, ast.Name):
            roots = [(given.id, "dict")]
        elif not many and given is not None and self._fresh_dict(given, put.module):
            roots = []
        else:
            opens(where, "(2) the vars are not made fresh", ast.unparse(given) if given is not None else "")
            return None
        self._fills_ok = set()
        for held, role in roots:
            births = self._fresh_births(func, flow, held, at, role, put.module, where, opens)
            if births is None:
                return None
            out[held] = (role, births)
        for held, role in roots:
            if role != "list":
                continue
            elements = self._fills(func, flow, held, out[held][1], at, put.module, opens)
            if elements is None:
                return None
            for element, births in elements.items():
                if element in out:
                    opens(where, "(2) one name held as the list and as its element", element)
                    return None
                out[element] = ("dict", births)
        return out

    def _fresh_dict(self, value: ast.AST, module: Module) -> bool:
        """A bind dict made in the call: a dict display, or a listed fresh answer (part 6)."""
        return isinstance(value, ast.Dict) or self._fresh_answer(value, module)

    def _fresh_answer(self, value: ast.AST, module: Module) -> bool:
        """A call of a listed method answering a dict it makes (part 6, R1076 C): every class mypy gives the receiver
        resolves the method to one def (none below differing, :meth:`ColumnMethods.method_def`) whose body is one of
        :data:`FRESH_ANSWERS`.  No types read, a receiver of no class, or another body: not fresh."""
        if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)) or self.types is None:
            return False
        method = value.func.attr
        if not any(one == method for one, _hash in self.types.fresh):
            return False
        targets = self._method_defs(module, value.func) or []
        return bool(targets) and all(
            (method, self.types.classes.body_key(one)) in self.types.fresh for one in targets)  # fmt: skip

    def _method_defs(self, module: Module, attribute: ast.Attribute) -> Optional[list[Any]]:
        """The defs a call of *attribute* runs, one per class mypy gives its receiver (R1076 D, R1081 3: an instance of
        a corpus class, none of the union anything else); None where a class does not read as the member list says
        (:meth:`ColumnMethods.lookup`), or where a store may make an object of the class set answer the name otherwise
        (:class:`bulkpins.Pins`).  Each lookup read is named in :attr:`Census.pins`."""
        if self.types is None or self._pins is None:
            return None
        found = self.types.receivers(self.span_of(module, attribute.value))
        if not isinstance(found, tuple) or not found:
            return None
        out = []
        classes: frozenset[DefKey] = frozenset()
        outside: frozenset[str] = frozenset()
        for cls in found:
            if not isinstance(cls, DefKey):
                return None
            read = self.types.classes.lookup(cls, attribute.attr, self.types.mro)
            if read is None:
                self._pin_line(f"{attribute.attr} on {cls.qualname}: the member list does not hold")
                return None
            out.append(read[0])
            classes, outside = classes | read[1], outside | read[2]
        opening, pinned = self._pins.opening(attribute.attr, classes, outside)
        names = ", ".join(sorted(one.qualname for one in found if isinstance(one, DefKey)))
        shown = ": " + "; ".join(opening[:5]) if opening else ""
        self._pin_line(f"{attribute.attr} on {names}: {len(classes)} class(es), {pinned} pinned site(s) held, "
                       f"{len(opening)} store(s) opening{shown}")  # fmt: skip
        return None if opening else out

    def _pin_line(self, line: str) -> None:
        if line not in self.census.pins:
            self.census.pins.append(line)

    def _fresh_births(self, func: ast.AST, flow: "_Flow", held: str, at: ast.stmt, role: str, module: Module,
                      where: str, opens: Callable[..., None]) -> Optional[list[ast.stmt]]:  # fmt: skip
        """The bindings of *held* reaching *at*, each making it fresh for its role; None (the key opened) where one
        does not, where the function's start may reach (a parameter, a name from outside), or where the name is bound
        by a form the census does not read."""
        other = _other_binding(func, held)
        if other is not None:
            opens(where, f"(2) {held} is bound by a form not read ({other})", held)
            return None
        births = []
        for stmt, value in _reaching(flow, func, held, at):
            if stmt is None:
                opens(where, f"(2) {held} may be a parameter or a name from outside", held)
                return None
            fresh = (isinstance(value, ast.List) if role == "list" else value is not None
                     and self._fresh_dict(value, module))  # fmt: skip
            if not fresh:
                opens(f"{getattr(func, 'name', '?')}:{stmt.lineno}", f"(2) {held} is not made fresh",
                      ast.unparse(value) if value is not None else "")  # fmt: skip
                return None
            births.append(stmt)
        return births

    def _fills(self, func: ast.AST, flow: "_Flow", held: str, births: list[ast.stmt], at: ast.stmt, module: Module,
               opens: Callable[..., None]) -> Optional[dict[str, list[ast.stmt]]]:  # fmt: skip
        """What the held list *held* takes before the put (its displays, append, insert, extend, a slot store, ``+=``):
        each a fresh bind dict (part 2, R1076) -- a display, a fresh answer, or a name each of whose bindings reaching
        the fill is one (an element: its births).  The fills read are kept (their nodes' ids) for :meth:`_life`; None
        (the key opened) where one is not fresh."""
        name = getattr(func, "name", "?")
        elements: dict[str, list[ast.stmt]] = {}
        binders = _binders(flow, held)
        for stmt in flow.statements:
            if not any(stmt is birth or _live(flow, held, birth, stmt, binders) for birth in births):
                continue
            if stmt is not at and flow.in_scope(stmt, at) and _live(flow, held, at, stmt, binders):
                continue  # after the put: a change, read by _life
            parents = _parents(stmt)
            values: list[ast.AST] = []
            if any(stmt is birth for birth in births):
                for bound, value in _bindings(stmt):
                    if bound == held and isinstance(value, ast.List):
                        values.extend(value.elts)
            for node in _occurrences(stmt, {held}):
                values.extend(_fill_values(node, parents))
            for value in values:
                if isinstance(value, ast.Starred):
                    opens(f"{name}:{stmt.lineno}", "(2) a fill not fresh", ast.unparse(value))
                    return None
                if self._fresh_dict(value, module):
                    self._fills_ok.add(id(value))
                    continue
                if isinstance(value, ast.Name):
                    reached = _reaching(flow, func, value.id, stmt)
                    other = _other_binding(func, value.id)
                    if other is None and reached and all(
                            one is not None and bound is not None and self._fresh_dict(bound, module)
                            for one, bound in reached):  # fmt: skip
                        self._fills_ok.add(id(value))
                        held_births = elements.setdefault(value.id, [])
                        held_births.extend(one for one, _b in reached if one is not None and not any(
                            one is seen for seen in held_births))  # fmt: skip
                        continue
                opens(f"{name}:{stmt.lineno}", "(2) a fill not fresh", ast.unparse(value))
                return None
        return elements

    def _life(self, put: Put, func: ast.AST, flow: "_Flow", at: ast.stmt, held: str, role: str,
              births: list[ast.stmt], opens: Callable[..., None]) -> None:  # fmt: skip
        """Every use of the object *held* names over its whole life in the function (part 1): from each birth, through
        the put, to the end and a loop's later pass, while no fresh rebinding ends it (part 4); each on the list
        (part 3, 5 (i)) or opening the key.  A capture by a nested function, class or lambda opens it too."""
        name = getattr(func, "name", "?")
        binders = _binders(flow, held)
        skip = _vars_nodes(put)
        for stmt in flow.statements:
            if not any(stmt is not birth and _live(flow, held, birth, stmt, binders) for birth in births):
                continue
            after = stmt is not at and flow.in_scope(stmt, at) and _live(flow, held, at, stmt, binders)
            parents = _parents(stmt)
            for node in _occurrences(stmt, {held}):
                if id(node) in skip or _binds_bare(node, parents):
                    continue  # the put itself; a rebinding (part 4 reads it)
                form = self._object_use(role, node, parents, after)
                if form is None:
                    continue
                if form == "a cursor call handed it" and not after and _arms_apart(flow, stmt, at):
                    self._listed("a cursor call in the if's other arm (5 (i))")
                    continue
                top, _parent = _climb(node, parents)
                opens(f"{name}:{stmt.lineno}", f"{form} ({'after' if after else 'before'} the put)",
                      ast.unparse(top), form.startswith("a change"))  # fmt: skip
        captured = _captured(func, held)
        if captured is not None:
            opens(f"{name}:{captured}", "captured by a nested function, class or lambda", held)

    def _object_use(self, role: str, node: ast.Name, parents: dict[int, ast.AST], after: bool) -> Optional[str]:
        """None where this use of a held object is on the list (part 3), else its form.  What the chain from the name
        reaches decides: the vars list (``list``), a bind dict (``dict``: the object, or an element of the list), or a
        value in one (``value``: anything, R1076 -- read freely; changed only before the put)."""
        if _in_deferred(node, parents):
            return "deferred (a lambda's body, or a generator's but its first iterable)"
        kind, top = role, node  # type: tuple[str, ast.AST]
        while True:
            parent = parents.get(id(top))
            if isinstance(parent, ast.Subscript) and parent.value is top:
                kind = "dict" if kind == "list" else "value"
                top = parent
                continue
            if isinstance(parent, ast.Attribute) and parent.value is top:
                call = parents.get(id(parent))
                if isinstance(call, ast.Call) and call.func is parent:
                    return self._method_use(kind, parent.attr, call, parents, after)
                if kind != "value":
                    return f"an attribute of it ({parent.attr})"
                top = parent
                continue
            break
        ctx = getattr(top, "ctx", None)
        if isinstance(ctx, (ast.Store, ast.Del)):
            if after:
                return "a change after the put (a store or a delete)"
            holder = parents.get(id(top))
            if kind == "list" and isinstance(holder, ast.AugAssign) and isinstance(top, ast.Name):
                values = _fill_values(top, parents)
                return None if values and all(id(one) in self._fills_ok for one in values) else "a fill not fresh (+=)"
            targets = (ast.For, ast.AsyncFor, ast.withitem, ast.comprehension)
            if kind in ("list", "dict") and isinstance(holder, targets):
                return "a store by a loop's or a with's target"
            if (kind == "dict" and role == "list" and isinstance(holder, ast.Assign) and isinstance(ctx, ast.Store)
                    and id(holder.value) not in self._fills_ok):  # fmt: skip
                return "a fill not fresh (a slot store)"
            return None  # building: a store into a bind dict takes any value (R1076)
        if kind == "value":
            return None
        return self._whole_use(kind, top, parents, after)

    def _method_use(self, kind: str, method: str, call: ast.Call, parents: dict[int, ast.AST],
                    after: bool) -> Optional[str]:  # fmt: skip
        if kind == "value":
            return f"a change after the put ({method})" if after and method in _MUTATORS else None
        if method in _MUTATORS:
            if after:
                return f"a change after the put ({method})"
            if kind == "dict":
                return None  # a bind dict being built: any value (R1076)
            if method in ("append", "insert", "extend"):
                values = _fill_values_of_call(call, method)
                return None if values and all(id(one) in self._fills_ok for one in values) else (
                    f"a fill not fresh ({method})")  # fmt: skip
            if method in ("sort", "reverse", "remove", "clear"):
                return None
            if method == "pop" and isinstance(parents.get(id(call)), ast.Expr):
                return None
            return f"a method's answer on it ({method})"
        if kind == "dict" and method in _DICT_READS:
            return None  # its keys and values only (R1076)
        if kind == "list" and method in ("index", "count"):
            return None
        return f"a method's answer on it ({method})"

    def _whole_use(self, kind: str, top: ast.AST, parents: dict[int, ast.AST], after: bool) -> Optional[str]:
        """The held list or a bind dict itself, used: a read (a test, a comparison, an index, a format, len / str /
        repr / isinstance, iterating a dict's keys), a fill already read, or a cursor call (5 (i), by the caller);
        anything else -- an alias, a reference stored, a call handed it, iterating a list, a with / match header --
        is not on the list."""
        parent = parents.get(id(top))
        if id(top) in self._fills_ok and not after:
            return None  # a held list taking this element (read by _fills)
        if isinstance(parent, ast.Subscript) and parent.slice is top:
            return None
        if isinstance(parent, (ast.Compare, ast.FormattedValue)):
            return None
        if isinstance(parent, ast.UnaryOp) and isinstance(parent.op, ast.Not):
            return None
        if isinstance(parent, ast.BoolOp):
            return None if _to_a_test(parent, parents) else "a value of and / or (R1075 4)"
        if isinstance(parent, (ast.If, ast.While, ast.Assert, ast.IfExp)) and parent.test is top:
            return None
        if isinstance(parent, ast.Call) and any(one is top for one in parent.args):
            callee = parent.func
            if isinstance(callee, ast.Name) and callee.id in _READS:
                return None
            if isinstance(callee, ast.Attribute) and callee.attr in ("execute", "executemany"):
                return "a cursor call handed it"
            return f"a call handed it ({ast.unparse(callee)[:30]})"
        if isinstance(parent, ast.keyword):
            return f"a call handed it ({parent.arg or '**'})"
        if isinstance(parent, (ast.For, ast.AsyncFor, ast.comprehension)) and parent.iter is top:
            return None if kind == "dict" else "iterating a held list (R1075 2)"
        if isinstance(parent, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            return "an alias or a reference stored"
        if isinstance(parent, (ast.withitem, getattr(ast, "Match", ast.withitem))):
            return "a with or match header (R1075 3)"
        return f"a form not listed ({type(parent).__name__})"

    # --- (2) the functions holding the mapping ---

    def _holding(self, puts: list[Put], mapping: str, module: Module, func: ast.AST) -> None:
        """Each use of the mapping parameter in *func* (part 9): the puts, a forward (R1076 D) and a test are listed;
        any other use opens the key its chain names, or every key."""
        name = getattr(func, "name", "?")
        flow = _Flow(func)
        self.census.segments.append(f"{module.path}:{name} holding {mapping}")
        mine = [put for put in puts if put.scope is func and put.mapping == mapping]
        listed = _put_nodes(mine, mapping, flow)

        def opens(stmt_line: int, form: str, text: str, key: object = EVERY_KEY, change: bool = False) -> None:
            self._off_list(puts, mapping, key, f"{name}:{stmt_line}", form, text, change)

        dynamic = _dynamic(func)
        if dynamic is not None:
            opens(dynamic, "(8) locals / vars / eval / exec in the function", mapping)
        captured = _captured(func, mapping)
        if captured is not None:
            opens(captured, "the mapping captured by a nested function, class or lambda", mapping)
        other = _other_binding(func, mapping)
        if other is not None:
            opens(getattr(func, "lineno", 0), f"the mapping bound by a form not read ({other})", mapping)
        binders = _binders(flow, mapping)
        for stmt in flow.statements:
            if not _live(flow, mapping, None, stmt, binders):
                continue  # rebound on every way here: another object
            parents = _parents(stmt)
            for node in _occurrences(stmt, {mapping}):
                if isinstance(node.ctx, ast.Store) and _binds_bare(node, parents):
                    continue
                if id(node) in listed:
                    self._listed("a put")
                    continue
                if _in_deferred(node, parents):
                    opens(stmt.lineno, "the mapping in a deferred body (a lambda's, a generator's)", mapping)
                    continue
                top, parent = _climb(node, parents)
                if top is node:
                    if isinstance(parent, ast.Compare) and _a_test_of(parent, node):
                        self._listed("a test of the mapping")
                        continue
                    forward = self._forward(module, node, parents, mapping)
                    if forward is not None:
                        self._listed(forward)
                        continue
                    method = parent.attr if isinstance(parent, ast.Attribute) else ""
                    opens(stmt.lineno, f"the mapping used ({type(parent).__name__}{f' .{method}' if method else ''})",
                          ast.unparse(top), _key_used(top, node, parent, parents), method in _MUTATORS)  # fmt: skip
                    continue
                change = isinstance(getattr(top, "ctx", None), (ast.Store, ast.Del)) or (
                    isinstance(parent, ast.Attribute) and parent.attr in _MUTATORS)  # fmt: skip
                opens(stmt.lineno, "the mapping's item used", ast.unparse(top), _key_of(top), change)

    def _forward(self, module: Module, node: ast.Name, parents: dict[int, ast.AST], mapping: str) -> Optional[str]:
        """``a forward by keyword`` / ``a forward by position`` where the bare mapping *node* is an argument of a call
        on a receiver whose classes all run a def taking it at its own parameter of that name (R1076 D), else None."""
        parent = parents.get(id(node))
        call = parents.get(id(parent)) if isinstance(parent, ast.keyword) else parent
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
            return None
        targets = self._method_defs(module, call.func)
        if not targets:
            return None
        if isinstance(parent, ast.keyword):
            if parent.arg != mapping:
                return None
            form = "a forward by keyword"
        else:
            index = next((at for at, one in enumerate(call.args) if one is node), None)
            if index is None or any(isinstance(one, ast.Starred) for one in call.args[:index + 1]):
                return None
            form = "a forward by position"
        for target in targets:
            body = self.types.classes.node(target) if self.types is not None else None
            args = getattr(body, "args", None)
            if args is None:
                return None
            positional = [one.arg for one in (*args.posonlyargs, *args.args)][1:]  # a method: its object first
            if form == "a forward by keyword":
                named = [one.arg for one in (*args.args, *args.kwonlyargs)]
                if mapping not in named:
                    return None
            elif index is None or index >= len(positional) or positional[index] != mapping:
                return None
        return form

    def _spread_holds(self, module: Module, call: ast.Call, mapping: str) -> bool:
        """Whether every def a call spreading a holder runs (R1076 D) takes the mapping at a parameter of its name that
        a keyword can fill: the holder's entry of that name lands there."""
        if not isinstance(call.func, ast.Attribute):
            return False
        targets = self._method_defs(module, call.func)
        if not targets or self.types is None:
            return False
        for target in targets:
            args = getattr(self.types.classes.node(target), "args", None)
            if args is None or mapping not in [one.arg for one in (*args.args, *args.kwonlyargs)]:
                return False
        return True

    # --- (3) the runner ---

    def _runner_side(self, puts: list[Put], mapping: str, module: Module, func: ast.AST, origin: str,
                     runner: Runner) -> None:  # fmt: skip
        """The runner up to its run (part 9): the run's mapping and the origin made afresh, the hand-off into a holder,
        the holders' listed uses, the combine (init / copy), tests, the run's loop and the run; any other use opens the
        key its chain names, or every key."""
        name = getattr(func, "name", "?")
        flow = _Flow(func)
        run_stmt = next((stmt for stmt in flow.statements if any(
            one is runner.call for part in _header(stmt) for one in ast.walk(part))), None)  # fmt: skip
        if run_stmt is None:
            self._off_list(puts, mapping, EVERY_KEY, f"{name}:{runner.line}", "the run's statement is not placed", "",
                           False)  # fmt: skip
            return
        run_loop = next((stmt for stmt in reversed(flow.statements) if isinstance(stmt, ast.For)
                         and any(one is runner.call for one in ast.walk(stmt))), None)  # fmt: skip
        own = {origin, runner.mapping}
        holders = _holders(flow, origin, mapping)
        c = self.census
        c.segments.append(f"{runner.module.path}:{name} before its combine, its combine and up to the run at "
                          f"{runner.line} (holders: {', '.join(sorted(holders)) or 'none'})")  # fmt: skip

        def opens(line: int, form: str, text: str, key: object = EVERY_KEY, change: bool = False) -> None:
            self._off_list(puts, mapping, key, f"{name}:{line}", form, text, change)

        names = own | holders
        dynamic = _dynamic(func)
        if dynamic is not None:
            opens(dynamic, "(8) locals / vars / eval / exec in the function", "")
        for held in sorted(names):
            captured = _captured(func, held)
            if captured is not None:
                opens(captured, "captured by a nested function, class or lambda", held)
            other = _other_binding(func, held)
            if other is not None:
                opens(getattr(func, "lineno", 0), f"bound by a form not read ({other})", held)
        for stmt in flow.statements:
            if _order(stmt) > _order(run_stmt) and not flow.share_a_loop(stmt, run_stmt):
                continue  # after the run
            combine = [(target, value) for form, target, value, method in _mutations(stmt) if _root(target) in own
                       and self._classify(form, target, value, method, origin, runner.mapping, stmt)
                       in ("init", "copy")]  # fmt: skip
            parents = _parents(stmt)
            for node in _occurrences(stmt, names):
                if _in_deferred(node, parents):
                    opens(stmt.lineno, "in a deferred body (a lambda's, a generator's)", node.id)
                    continue
                if node.id in holders:
                    verdict = self._holder_use(module, node, parents, mapping, holders, stmt)
                else:
                    verdict = self._own_use(node, parents, stmt, combine, runner, run_loop, mapping, module)
                if isinstance(verdict, str):
                    self._listed(verdict)
                    continue
                form, key, change = verdict
                top, _parent = _climb(node, parents)
                opens(stmt.lineno, form, ast.unparse(top), key, change)

    def _own_use(self, node: ast.Name, parents: dict[int, ast.AST], stmt: ast.stmt, combine: list,
                 runner: Runner, run_loop: Optional[ast.stmt], mapping: str, module: Module) -> Any:  # fmt: skip
        """A use of the origin or of the run's mapping: its listed form, or ``(form, key, change)``."""
        top, parent = _climb(node, parents)
        if top is node and isinstance(node.ctx, ast.Store):
            assign = parents.get(id(node))
            value = getattr(assign, "value", None)
            if isinstance(assign, (ast.Assign, ast.AnnAssign)) and value is not None and _empty(value):
                return "made afresh"
            return ("a rebinding to another object", EVERY_KEY, True)
        if isinstance(parent, ast.Dict) and top is node:
            at = next((i for i, one in enumerate(parent.values) if one is node), None)
            key = parent.keys[at] if at is not None else None
            holder = parents.get(id(parent))
            if (isinstance(key, ast.Constant) and key.value == mapping and isinstance(holder, ast.Assign)
                    and all(isinstance(one, ast.Name) for one in holder.targets)):  # fmt: skip
                return "the hand-off into a holder"
        if isinstance(parent, ast.keyword) and parent.arg == mapping and top is node:
            call = parents.get(id(parent))
            if isinstance(call, ast.Call) and self._spread_holds(module, call, mapping):
                return "the hand-off by keyword"
        if any(one is top for one in runner.call.args) or any(one.value is top for one in runner.call.keywords):
            return "the run"  # a direct argument of the run's call; one nested in another call is handed to that call
        if run_loop is not None and stmt is run_loop and top is run_loop.iter:  # type: ignore[attr-defined]
            return "the run's loop"
        for target, value in combine:
            if top is target or (value is not None and top is value):
                return "the combine (init / copy)"
        if isinstance(parent, ast.Subscript) and parent.slice is top:
            return "an index"
        if isinstance(parent, ast.Compare):
            return "a test"
        if isinstance(parent, ast.Call) and isinstance(parent.func, ast.Name) and parent.func.id in _READS:
            return "a read"
        change = isinstance(getattr(top, "ctx", None), (ast.Store, ast.Del)) or (
            isinstance(parent, ast.Attribute) and parent.attr in _MUTATORS)  # fmt: skip
        return (f"used ({type(parent).__name__})", _key_used(top, node, parent, parents), change)

    def _holder_use(self, module: Module, node: ast.Name, parents: dict[int, ast.AST], mapping: str,
                    holders: set[str], stmt: ast.stmt) -> Any:  # fmt: skip
        """A use of a holder (a name holding the origin under the mapping's name, R1075 9): its listed form, or
        ``(form, EVERY_KEY, change)``."""
        top, parent = _climb(node, parents)
        if top is node and isinstance(node.ctx, ast.Store):
            return "a holder bound"
        other = _another_constant_key(top, node, mapping)
        if other:
            return "a holder's other constant key"
        if top is node and isinstance(parent, ast.Attribute) and isinstance(parents.get(id(parent)), ast.Call):
            call = parents[id(parent)]
            assert isinstance(call, ast.Call)
            if (parent.attr in ("get", "pop", "setdefault") and call.args and isinstance(call.args[0], ast.Constant)
                    and isinstance(call.args[0].value, str) and call.args[0].value != mapping):  # fmt: skip
                return "a holder read by another constant key"
            if (parent.attr == "update" and len(call.args) == 1 and not call.keywords
                    and isinstance(call.args[0], ast.Name) and call.args[0].id in holders):  # fmt: skip
                return "a holder updated into a name"
        if top is node and isinstance(parent, ast.Call) and len(parent.args) == 1 and parent.args[0] is node:
            receiver = parent.func
            if isinstance(receiver, ast.Name) and receiver.id in _READS:
                return "a read"
            if (isinstance(receiver, ast.Attribute) and receiver.attr == "update"
                    and isinstance(receiver.value, ast.Name) and receiver.value.id in holders):  # fmt: skip
                return "a holder updated into a name"
        if top is node and isinstance(parent, ast.keyword) and parent.arg is None:
            spread = parents.get(id(parent))
            if isinstance(spread, ast.Call) and self._spread_holds(module, spread, mapping):
                return "the spread into the put function's call"
        if (top is node and isinstance(stmt, ast.For) and stmt.iter is node
                and _target_names(stmt.target) & holders):  # fmt: skip
            return "a loop binding a holder"
        if top is node and isinstance(parent, ast.Compare):
            return "a test"
        change = isinstance(getattr(top, "ctx", None), (ast.Store, ast.Del)) or (
            isinstance(parent, ast.Attribute) and parent.attr in _MUTATORS)  # fmt: skip
        return (f"a holder used ({type(parent).__name__})", EVERY_KEY, change)

    @staticmethod
    def _classify(form: str, target: ast.AST, value: Optional[ast.AST], method: str, origin: str, mapping: str,
                  stmt: ast.stmt) -> str:  # fmt: skip
        """init (an empty container, or a fresh entry keyed by what the origin holds), copy (a value the origin
        holds, under the same key), or rewrite."""
        reads_origin = origin in _names(target) or (value is not None and origin in _names(value))
        if form == "store" and isinstance(target, ast.Name):
            return "init" if value is not None and _empty(value) else "rewrite"
        if form == "call" and method == "setdefault":
            call = next((n for n in ast.walk(stmt) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                         and n.func.attr == "setdefault"), None)  # fmt: skip
            if call is not None and len(call.args) == 2 and _empty(call.args[1]):
                return "init"
        if form == "store" and value is not None and _empty(value):
            return "init" if origin in _names(target) else "rewrite"
        if value is not None and _root(value) == origin and reads_origin:
            dest, source = _chain(target), _chain(value)
            if dest and source and ast.dump(dest[0]) == ast.dump(source[0]):
                return "copy"
        return "rewrite"

    @staticmethod
    def _put_statement(put: Put, flow: "_Flow") -> Optional[ast.stmt]:
        """The statement holding the put (the DeferredCall's parent), as the function's flow places it."""
        parent = getattr(put.node, "parent", None)
        if isinstance(parent, ast.stmt) and id(parent) in flow.where:
            return parent
        placed = [stmt for stmt in flow.statements if stmt.lineno <= put.line]
        return placed[-1] if placed else None


#: A bind placeholder in a SetFrom's text (``:nJobs``): only such a value takes anything from the put's vars.
_BIND = re.compile(r":[A-Za-z_]\w*")
#: The calls a handed object is only read by.
_READS = frozenset({"len", "str", "repr", "isinstance"})
#: A bind dict's methods whose answers hold only its keys and values (R1076: a value may be anything).
_DICT_READS = frozenset({"get", "keys", "values", "items", "copy"})
#: The methods whose answer on the mapping is the item at their first argument's key (R1071 G1).
_ITEM_METHODS = frozenset({"get", "pop", "setdefault"})
#: The calls that read or change a function's names by their spelling (part 8).
_DYNAMIC = frozenset({"locals", "vars", "eval", "exec"})
#: The names that reach a frame's locals (R1079 9): ``sys._getframe``, ``inspect.currentframe``, ``frame.f_locals``.
_FRAMES = frozenset({"_getframe", "currentframe", "f_locals"})


def _own_parts(stmt: ast.stmt) -> list[ast.AST]:
    """What *stmt* evaluates or binds itself (:func:`_header`, with a loop's target and a with's ``as`` targets)."""
    parts = list(_header(stmt))
    if isinstance(stmt, (ast.For, ast.AsyncFor)):
        parts.append(stmt.target)
    elif isinstance(stmt, (ast.With, ast.AsyncWith)):
        parts.extend(item.optional_vars for item in stmt.items if item.optional_vars is not None)
    return parts


def _parents(stmt: ast.stmt) -> dict[int, ast.AST]:
    """Each node's parent in *stmt*'s own parts; a header part's is the statement, or its withitem."""
    out: dict[int, ast.AST] = {}
    items = {id(one): item for item in getattr(stmt, "items", None) or []
             for one in (item.context_expr, item.optional_vars) if one is not None}  # fmt: skip
    for part in _own_parts(stmt):
        if part is not stmt:
            out[id(part)] = items.get(id(part), stmt)
        for node in ast.walk(part):
            for child in ast.iter_child_nodes(node):
                out.setdefault(id(child), node)
    return out


def _occurrences(stmt: ast.stmt, names: set[str]) -> list[ast.Name]:
    """Each Name of *names* in *stmt*'s own parts, a lambda's body included."""
    return [node for part in _own_parts(stmt) for node in ast.walk(part)
            if isinstance(node, ast.Name) and node.id in names]  # fmt: skip


def _climb(node: ast.AST, parents: dict[int, ast.AST]) -> tuple[ast.AST, Optional[ast.AST]]:
    """The top of the subscript / attribute chain resting on *node*, and its parent; a method called on the chain
    stops it (the parent is then that Attribute, its own parent the Call)."""
    top = node
    while True:
        parent = parents.get(id(top))
        if isinstance(parent, ast.Subscript) and parent.value is top:
            top = parent
            continue
        if isinstance(parent, ast.Attribute) and parent.value is top:
            call = parents.get(id(parent))
            if isinstance(call, ast.Call) and call.func is parent:
                return top, parent
            top = parent
            continue
        return top, parent


def _binds_bare(node: ast.Name, parents: dict[int, ast.AST]) -> bool:
    """A store or a delete of the bare name (a binding, part 4's), not an augmented store into its object."""
    return isinstance(node.ctx, (ast.Store, ast.Del)) and not isinstance(parents.get(id(node)), ast.AugAssign)


def _in_deferred(node: ast.AST, parents: dict[int, ast.AST]) -> bool:
    """Whether *node* runs later than its statement (R1079 P4): in a lambda's body, or in a generator expression's
    element, conditions or inner iterables -- all but its first iterable, which runs at once."""
    child, current, via_iter = node, parents.get(id(node)), False
    while current is not None:
        if isinstance(current, ast.Lambda):
            return True
        if isinstance(current, ast.comprehension):
            via_iter = current.iter is child
        if isinstance(current, ast.GeneratorExp) and not (
                current.generators and child is current.generators[0] and via_iter):  # fmt: skip
            return True
        child, current = current, parents.get(id(current))
    return False


def _to_a_test(node: ast.AST, parents: dict[int, ast.AST]) -> bool:
    """Whether an and / or's value goes only to a test: an if / while / assert / conditional's test, a comparison, a
    ``not``, through and / or (R1075 4)."""
    current = node
    while True:
        parent = parents.get(id(current))
        if isinstance(parent, ast.UnaryOp) and isinstance(parent.op, ast.Not):
            return True
        if isinstance(parent, ast.BoolOp):
            current = parent
            continue
        if isinstance(parent, ast.Compare):
            return True
        return isinstance(parent, (ast.If, ast.While, ast.Assert, ast.IfExp)) and parent.test is current


def _a_test_of(compare: ast.Compare, node: ast.AST) -> bool:
    """``node is None`` / ``node is not None`` / ``k in node`` / ``k not in node``."""
    if len(compare.ops) != 1:
        return False
    op, left, right = compare.ops[0], compare.left, compare.comparators[0]
    if isinstance(op, (ast.Is, ast.IsNot)):
        other = right if left is node else left
        return isinstance(other, ast.Constant) and other.value is None
    return isinstance(op, (ast.In, ast.NotIn)) and right is node


def _another_constant_key(top: ast.AST, node: ast.AST, mapping: str) -> bool:
    """A holder's chain whose first index is a string constant other than the mapping's name."""
    if top is node:
        return False
    current = top
    while isinstance(current, (ast.Subscript, ast.Attribute)) and current.value is not node:
        current = current.value
    return (isinstance(current, ast.Subscript) and isinstance(current.slice, ast.Constant)
            and isinstance(current.slice.value, str) and current.slice.value != mapping)  # fmt: skip


def _target_names(target: ast.AST) -> set[str]:
    return {one.id for one in ast.walk(target) if isinstance(one, ast.Name)}


def _fill_values_of_call(call: ast.Call, method: str) -> list[ast.expr]:
    """What a held list's append / insert / extend puts in it: the argument, insert's second, extend's display's
    elements (another iterable: itself, which is no fresh dict)."""
    if method == "append":
        return call.args[:1]
    if method == "insert":
        return call.args[1:2]
    if method == "extend" and call.args:
        given = call.args[0]
        return list(given.elts) if isinstance(given, (ast.List, ast.Tuple)) else [given]
    return []


def _fill_values(node: ast.Name, parents: dict[int, ast.AST]) -> list[ast.expr]:
    """What the use *node* of a held list puts in it: a fill call, a slot store's value, ``+=``'s display's elements."""
    parent = parents.get(id(node))
    if isinstance(parent, ast.Attribute) and parent.value is node:
        call = parents.get(id(parent))
        if isinstance(call, ast.Call) and call.func is parent and parent.attr in ("append", "insert", "extend"):
            return _fill_values_of_call(call, parent.attr)
        return []
    if isinstance(parent, ast.Subscript) and parent.value is node and isinstance(parent.ctx, ast.Store):
        assign = parents.get(id(parent))
        if isinstance(assign, ast.Assign):
            return [assign.value]
        return []
    if isinstance(parent, ast.AugAssign) and parent.target is node:
        given = parent.value
        return list(given.elts) if isinstance(given, (ast.List, ast.Tuple)) else [given]
    return []


def _vars_nodes(put: Put) -> set[int]:
    """The ids of the nodes of the put's own vars: the stored item's ``"vars"`` value, or the appended map."""
    parent = getattr(put.node, "parent", None)
    if isinstance(parent, ast.Assign) and isinstance(parent.value, ast.Dict):
        for key, value in zip(parent.value.keys, parent.value.values, strict=True):
            if isinstance(key, ast.Constant) and key.value == "vars":
                return {id(one) for one in ast.walk(value)}
    given = put.node.args[1] if len(put.node.args) > 1 else None
    return {id(one) for one in ast.walk(given)} if given is not None else set()


def _put_nodes(puts: list[Put], mapping: str, flow: "_Flow") -> set[int]:
    """The ids of the mapping's names that are its puts in *flow*'s function: ``M[K] = {...}``'s target, ``M[K]["vars"]
    .append(E)``'s receiver, and ``M.setdefault(K, {"sql": ..., "vars": []})``'s for a key the function appends at."""
    out: set[int] = set()
    appended: set[object] = set()
    for put in puts:
        parent = getattr(put.node, "parent", None)
        if (isinstance(parent, ast.Assign) and len(parent.targets) == 1 and _root(parent.targets[0]) == mapping
                and len(_chain(parent.targets[0])) == 1):  # fmt: skip
            out.add(id(_name_of(parent.targets[0])))
        elif isinstance(parent, ast.Expr) and isinstance(parent.value, ast.Call):
            func = parent.value.func
            if isinstance(func, ast.Attribute) and func.attr == "append" and _root(func.value) == mapping:
                out.add(id(_name_of(func.value)))
                appended.add(put.key)
    for stmt in flow.statements:
        call = stmt.value if isinstance(stmt, ast.Expr) else None
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "setdefault"
                and isinstance(call.func.value, ast.Name) and call.func.value.id == mapping and len(call.args) == 2
                and not call.keywords and isinstance(call.args[0], ast.Constant) and call.args[0].value in appended
                and isinstance(call.args[1], ast.Dict)):  # fmt: skip
            continue
        item = {key.value: value for key, value in zip(call.args[1].keys, call.args[1].values, strict=True)
                if isinstance(key, ast.Constant)}  # fmt: skip
        if set(item) == {"sql", "vars"} and len(call.args[1].keys) == 2 and _empty(item["vars"]):
            out.add(id(call.func.value))
    return out


def _key_used(top: ast.AST, node: ast.AST, parent: Optional[ast.AST], parents: dict[int, ast.AST]) -> object:
    """The mapping's key a use off the list opens: its chain's constant first index, a get / pop / setdefault's
    constant key on the bare mapping (R1071 G1), else every key."""
    if top is not node:
        return _key_of(top)
    call = parents.get(id(parent)) if isinstance(parent, ast.Attribute) else None
    if (isinstance(parent, ast.Attribute) and parent.attr in _ITEM_METHODS and isinstance(call, ast.Call)
            and call.func is parent and call.args and isinstance(call.args[0], ast.Constant)
            and isinstance(call.args[0].value, str)):  # fmt: skip
        return call.args[0].value
    return EVERY_KEY


def _name_of(node: ast.AST) -> ast.AST:
    while isinstance(node, (ast.Subscript, ast.Attribute)):
        node = node.value
    return node


def _holders(flow: "_Flow", origin: str, mapping: str) -> set[str]:
    """The runner's names holding the origin under the mapping's name (R1075 9): an assignment's targets of a dict
    display holding it there; a name a holder is updated into; a loop's iterable whose target binds a holder."""
    held: set[str] = set()
    for stmt in flow.statements:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Dict):
            if any(isinstance(key, ast.Constant) and key.value == mapping and isinstance(value, ast.Name)
                   and value.id == origin for key, value in zip(stmt.value.keys, stmt.value.values, strict=True)):
                held |= {one.id for one in stmt.targets if isinstance(one, ast.Name)}
    grew = True
    while grew:
        grew = False
        for stmt in flow.statements:
            for part in _own_parts(stmt):
                for node in ast.walk(part):
                    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                            and node.func.attr == "update" and isinstance(node.func.value, ast.Name)
                            and len(node.args) == 1 and isinstance(node.args[0], ast.Name)
                            and node.args[0].id in held and node.func.value.id not in held):  # fmt: skip
                        held.add(node.func.value.id)
                        grew = True
            if (isinstance(stmt, ast.For) and isinstance(stmt.iter, ast.Name) and stmt.iter.id not in held
                    and _target_names(stmt.target) & held):  # fmt: skip
                held.add(stmt.iter.id)
                grew = True
    return held


def _dynamic(func: ast.AST) -> Optional[int]:
    """The line of the first call of locals / vars / eval / exec in *func* (part 8), or of a frame's reach
    (``_getframe``, ``currentframe``, ``f_locals``, R1079 9), or None."""
    for node in ast.walk(func):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _DYNAMIC:
            return node.lineno
        if (isinstance(node, ast.Attribute) and node.attr in _FRAMES) or (
                isinstance(node, ast.Name) and node.id in _FRAMES):  # fmt: skip
            return node.lineno
    return None


def _captured(func: ast.AST, name: str) -> Optional[int]:
    """The line of the first nested function, class or lambda of *func* naming *name*, or None."""
    for node in ast.walk(func):
        if node is func or not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if any(isinstance(one, ast.Name) and one.id == name for one in ast.walk(node)):
            return node.lineno
    return None


def _other_binding(func: ast.AST, name: str) -> Optional[str]:
    """A form binding *name* in *func* that the census does not read as a binding (an import, a handler's ``as``, a
    global / nonlocal declaration, a match capture, a nested def or class of that name), or None."""
    for node in ast.walk(func):
        if node is func:
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)) and any(
                (alias.asname or alias.name).split(".")[0] == name for alias in node.names):  # fmt: skip
            return "an import"
        if isinstance(node, ast.ExceptHandler) and node.name == name:
            return "a handler's as"
        if isinstance(node, (ast.Global, ast.Nonlocal)) and name in node.names:
            return "a global or nonlocal declaration"
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
            return "a nested def or class"
        if type(node).__name__ in ("MatchAs", "MatchStar") and getattr(node, "name", None) == name:
            return "a match capture"
        if type(node).__name__ == "MatchMapping" and getattr(node, "rest", None) == name:
            return "a match capture"
    return None


def _binders(flow: "_Flow", name: str) -> list[ast.stmt]:
    """The statements of *flow* binding *name* (:func:`_bindings`)."""
    return [stmt for stmt in flow.statements if any(bound == name for bound, _value in _bindings(stmt))]


def _kills(flow: "_Flow", kill: ast.stmt, source: Optional[ast.stmt], stmt: ast.stmt) -> bool:
    """Whether the rebinding *kill* ends the binding at *source* (None: the function's start) for *stmt*: it dominates
    *stmt* and runs after *source* on the same pass, or, on a later pass, runs before *stmt* inside the innermost
    loop around both (part 4)."""
    if not flow.dominates(kill, stmt):
        return False
    if source is None:
        return True
    if _order(stmt) > _order(source):
        return _order(kill) > _order(source)
    around = flow.loops.get(id(stmt), ())
    shared = [loop for loop in flow.loops.get(id(source), ()) if any(loop is one for one in around)]
    if not shared:
        return False
    inner = shared[-1]
    return _order(kill) < _order(stmt) and any(inner is one for one in flow.loops.get(id(kill), ()))


def _live(flow: "_Flow", name: str, source: Optional[ast.stmt], stmt: ast.stmt, binders: list[ast.stmt]) -> bool:
    """Whether *name* may still hold, at *stmt*, what it held at *source* (None: the function's start): *stmt* may run
    after *source*, and no other binding of the name ends it there."""
    if source is not None and not flow.in_scope(stmt, source):
        return False
    return not any(kill is not source and _kills(flow, kill, source, stmt) for kill in binders)


def _reaching(flow: "_Flow", func: ast.AST, name: str,
              at: ast.stmt) -> list[tuple[Optional[ast.stmt], Optional[ast.AST]]]:  # fmt: skip
    """The bindings of *name* that may reach *at*, each with its value; ``(None, None)`` where the function's start
    may (a parameter, or a name from outside)."""
    binders = _binders(flow, name)
    out: list[tuple[Optional[ast.stmt], Optional[ast.AST]]] = []
    for stmt in binders:
        if stmt is not at and _live(flow, name, stmt, at, binders):
            out.extend((stmt, value) for bound, value in _bindings(stmt) if bound == name)
    if not any(flow.dominates(one, at) for one in binders):
        out.append((None, None))
    return out


def _arms_apart(flow: "_Flow", use: ast.stmt, at: ast.stmt) -> bool:
    """5 (i): *use* and the put sit in the two arms (body, orelse) of one if, on one pass."""
    mine, theirs = flow.where.get(id(use)), flow.where.get(id(at))
    if not mine or not theirs:
        return False
    for depth in range(min(len(mine), len(theirs))):
        if mine[depth] == theirs[depth]:
            continue
        one, other = mine[depth][0], theirs[depth][0]
        if not (isinstance(one, tuple) and isinstance(other, tuple) and one[0] == other[0]
                and {one[1], other[1]} == {"body", "orelse"}):  # fmt: skip
            return False
        return isinstance(flow.nodes.get(one[0]), ast.If)  # type: ignore[arg-type]
    return False


def _bindings(stmt: ast.stmt) -> list[tuple[str, Optional[ast.AST]]]:
    """The names *stmt* binds, each with the expression it binds it to (the iterable for a for-target, the context
    manager for a with-target)."""
    def names(target: ast.AST) -> list[str]:
        if isinstance(target, ast.Name):
            return [target.id]
        if isinstance(target, (ast.Tuple, ast.List)):
            return [name for one in target.elts for name in names(one)]
        if isinstance(target, ast.Starred):
            return names(target.value)
        return []

    out: list[tuple[str, Optional[ast.AST]]] = []
    if isinstance(stmt, ast.Assign):
        out.extend((name, stmt.value) for target in stmt.targets for name in names(target))
    elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
        out.extend((name, stmt.value) for name in names(stmt.target))
    elif isinstance(stmt, (ast.For, ast.AsyncFor)):
        out.extend((name, stmt.iter) for name in names(stmt.target))
    elif isinstance(stmt, (ast.With, ast.AsyncWith)):
        out.extend((name, item.context_expr) for item in stmt.items if item.optional_vars is not None
                   for name in names(item.optional_vars))  # fmt: skip
    for part in _header(stmt):
        for node in ast.walk(part):
            if isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
                out.append((node.target.id, node.value))
    return out


class _Flow:
    """A function's statements by place: each one's chain of (block, index) from the body down, and the loops around
    it -- so a binding's reach is read by dominance, not by line (R1071 G2), and a loop's next pass is seen (G3)."""

    def __init__(self, func: ast.AST) -> None:
        self.where: dict[int, list[tuple[object, int]]] = {}
        self.loops: dict[int, tuple[ast.stmt, ...]] = {}
        self.statements: list[ast.stmt] = []
        #: Each statement by its id (an arm's key names its statement so).
        self.nodes: dict[int, ast.stmt] = {}

        def visit(stmts: list[ast.stmt], key: object, chain: list[tuple[object, int]],
                  loops: tuple[ast.stmt, ...]) -> None:  # fmt: skip
            for index, stmt in enumerate(stmts):
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                here = [*chain, (key, index)]
                self.where[id(stmt)] = here
                self.loops[id(stmt)] = loops
                self.nodes[id(stmt)] = stmt
                self.statements.append(stmt)
                looping = isinstance(stmt, (ast.For, ast.AsyncFor, ast.While))
                for name in ("body", "orelse", "finalbody"):
                    inner = (*loops, stmt) if looping and name == "body" else loops
                    visit(getattr(stmt, name, None) or [], (id(stmt), name), here, inner)
                for handler in getattr(stmt, "handlers", None) or []:
                    visit(handler.body, (id(handler), "body"), here, loops)
                for case in getattr(stmt, "cases", None) or []:
                    visit(case.body, (id(case), "body"), here, loops)

        visit(list(getattr(func, "body", [])), "body", [], ())
        self.statements.sort(key=_order)

    def dominates(self, binder: ast.stmt, stmt: ast.stmt) -> bool:
        """Whether *binder* has run, in the same pass, whenever *stmt* runs: *stmt* is later in *binder*'s block, or
        nested in a later statement of it, or in *binder*'s own body where its binding is its header's (a for-target,
        a with-target, a walrus in an if / while test).  A for-target reaches only its body (the loop may not run); a
        binding in an arm, a loop body, a try body or handler, or a with body does not reach past that compound
        statement."""
        mine, theirs = self.where.get(id(binder)), self.where.get(id(stmt))
        if mine is None or theirs is None or binder is stmt:
            return False
        block, index = mine[-1]
        depth = len(mine) - 1
        if len(theirs) <= depth or theirs[depth][0] != block:
            return False
        at = theirs[depth][1]
        if at > index:
            # a for-target binds only where the loop runs at least once: it reaches its body, not what follows
            return not isinstance(binder, (ast.For, ast.AsyncFor))
        if at == index and len(theirs) > depth + 1:
            inner = theirs[depth + 1][0]
            own = ({"body"} if isinstance(binder, (ast.For, ast.AsyncFor, ast.With, ast.AsyncWith))
                   else {"body", "orelse"} if isinstance(binder, (ast.If, ast.While)) else set())  # fmt: skip
            return isinstance(inner, tuple) and inner[0] == id(binder) and inner[1] in own
        return False

    def share_a_loop(self, one: ast.stmt, other: ast.stmt) -> bool:
        return bool({id(loop) for loop in self.loops.get(id(one), ())}
                    & {id(loop) for loop in self.loops.get(id(other), ())})  # fmt: skip

    def in_scope(self, stmt: ast.stmt, after: ast.stmt) -> bool:
        """Whether *stmt* may run after *after*: later by line, or on a later pass of a loop around both."""
        return _order(stmt) > _order(after) or (stmt is not after and self.share_a_loop(stmt, after))


def _order(stmt: ast.AST) -> tuple[int, int]:
    return getattr(stmt, "lineno", 0), getattr(stmt, "col_offset", 0)


def census(trees: Iterable[tuple[Module, ast.AST]], runs: Iterable[tuple[ast.AST, ast.Call, Module]],
           span_of: Callable[[Module, ast.AST], Any], types: Optional[Types] = None) -> Census:  # fmt: skip
    """The bulk tie's census over *trees* (each module and its tree) and the corpus's runs (sqlruns.corpus_runs'
    triples, the deferred runs among them); *span_of* the corpus span of a node; *types* mypy's receivers and the
    column-method census (:class:`Types`; None: no call is read as a fresh answer, a forward or the spread)."""
    return _Reader(trees, runs, span_of, types).read()


def with_runs_at(writes: list[Any], found: Census) -> list[Any]:
    """*writes* with each SQL Write at a tied put given its run (``runs_at``), and, for each put the census opens, an
    open SQL Write with no table at that put (it opens every table: R767), one per statement its Writes name."""
    out = []
    opened: dict[tuple[SiteKey, Any], Any] = {}
    for one in writes:
        site = one.site if isinstance(one.site, SiteKey) else None
        if site is not None and one.statement is not None and site in found.runs_at:
            one = dataclasses.replace(one, runs_at=found.runs_at[site])
        out.append(one)
        if site is not None and one.statement is not None and site in found.opened:
            opened.setdefault((site, one.statement), one)
    from bamboo.codemap.panda.writes import WriteValue

    for (_site, _statement), one in opened.items():
        out.append(dataclasses.replace(one, columns=(), table=None, role="open", value=WriteValue("runtime"),
                                       co_writes=(), if_changed=False))  # fmt: skip
    return out


def with_deferred(statements: list[Any], found: Census) -> list[Any]:
    """*statements* with each one at a put marked ``deferred`` (its mapping and key; spec v0.45.11 for a tied put,
    v0.45.12 for every put, tied or opened: R1085 2)."""
    from bamboo.codemap.sql.statement import Deferred

    out = []
    for one in statements:
        held = found.deferred.get(one.key.site)
        out.append(dataclasses.replace(one, deferred=Deferred(*held)) if held is not None else one)
    return out


def with_runs_deferred(runs: Iterable[Any], found: Census) -> int:
    """Each statement run at a run the census tied puts to gets the keys it runs (``runs_deferred``); the count."""
    count = 0
    for one in runs:
        keys = found.runs_deferred.get(one.site)
        if keys:
            one.runs_deferred = keys
            count += 1
    return count


def with_rewrite_stops(set_froms: Iterable[Any], found: Optional[Census]) -> int:
    """Each SetFrom at a rewritten put (its owner the put's function, its statement the put's line) whose text names
    a bind gains the stop the census names, so the bind it stands in for reads open (sqlwrites.with_bind_values); the
    count changed.  A SetFrom naming no bind (``CURRENT_DATE``) takes nothing from the put's vars, and keeps what it
    has.  No census (the build read no runs): nothing changes."""
    if found is None:
        return 0
    by_place = {(put.module.path, put.func, put.line): (found.rewritten[put.site], put.site in found.possibly)
                for put in found.puts if put.site in found.rewritten}  # fmt: skip
    changed = 0
    for one in set_froms:
        owner = getattr(one, "owner", "")
        path, _sep, func = owner.partition("::")
        held = by_place.get((path, func.rsplit(".", 1)[-1], getattr(one, "statement", 0)))
        if held is None or not _BIND.search(getattr(one, "text", "") or ""):
            continue
        stop = rewrite_stop(held[0], possibly=held[1])
        if not any(_same_stop(stop, held) for held in one.stops):
            one.stops.append(stop)
            changed += 1
    return changed


#: The KeyStop a rewritten put's SetFrom gains: KEY_STOPS' "value" ("it is {what} at {at}"), so it reads "it is
#: rewritten before the run at <function>:<line>" -- a change seen there -- or "it is possibly changed before the run
#: at ..." -- a use off the list there, no change seen (R1079 8).
REWRITTEN = "rewritten before the run"
POSSIBLY_CHANGED = "possibly changed before the run"


def rewrite_stop(where: str, possibly: bool = False) -> Any:
    """The stop a SetFrom at a put rewritten at *where* (``function:line``) takes; *possibly*: no change seen there."""
    from bamboo.codemap.core.models import KeyStop

    return KeyStop(kind="value", what=POSSIBLY_CHANGED if possibly else REWRITTEN, at=[where])


def _same_stop(one: Any, other: Any) -> bool:
    return all(getattr(one, name, None) == getattr(other, name, None) for name in ("kind", "what", "at"))


__all__ = ["EVERY_KEY", "FRESH_ANSWERS", "POSSIBLY_CHANGED", "REWRITTEN", "Census", "Put", "Runner", "Types", "census",
           "rewrite_stop", "with_deferred", "with_rewrite_stops", "with_runs_at", "with_runs_deferred"]
