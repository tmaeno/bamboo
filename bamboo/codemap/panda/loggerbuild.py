"""The Logger builder (M1 step 2c; design x13_cx/p228/M1/step2/design_2bc.md as the auditor's R482 / R483 answered it).

This first part is the walk a wrapper's logger is read by (:class:`WrapsWalk`): from the expression a maker is handed
as the logger it wraps, to every maker call that may have made that logger, as today's recognizers/logfile
``makers_of_value`` follows it, over the rebuild's views:

- a name read in a function: the bindings reaching it (``Name.bindings``), each to the value it binds
  (``FlowView.value_of``); a name no local binding reaches, its module's bindings of that name;
- a parameter: what each call into the function hands it (``Sites.callers_of``, ``FlowView.arguments_at``) -- one hop;
- ``self.<attr>`` in a method: every store of that attribute through ``self`` in the methods of the classes an object
  of the method's class may be (its order and the classes after which it comes: the *related* hook) -- one hop;
- a call: a maker's ends the walk; any other, the values its callees return (``returns_of``) -- one hop;
- ``a if c else b``, ``a or b``: each side; ``None``: no logger on that path.

Hops are counted to :data:`DEPTH` (today's ``_WRAP_DEPTH`` / ``_RETURN_DEPTH``).  Where not every path was followed
the walk says why, one of :data:`~bamboo.codemap.panda.loggers.UNREAD` ``["wraps"]``, and its makers are a stand-in
(R482 1): a reader filters nothing on them and rests no absence on them.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Collection, Iterable, Mapping, Optional, Sequence

from bamboo.codemap.core import census
from bamboo.codemap.core import expr as E
from bamboo.codemap.core.callerswatch import watch_of
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.evaluator import NOT_KNOWN, Env, Known, evaluate
from bamboo.codemap.core.flowview import FlowView, ViewError, _own_nodes
from bamboo.codemap.core.instancestores import NONE as NO_INSTANCE_STORES
from bamboo.codemap.core.instancestores import InstanceStores
from bamboo.codemap.core.keys import (
    Binding,
    ClassBody,
    DefKey,
    Module,
    ModuleBody,
    SiteKey,
    Span,
)
from bamboo.codemap.core.rebound import ModuleStore
from bamboo.codemap.core.view import Caller, Sites
from bamboo.codemap.panda import loggers as L
from bamboo.codemap.panda.loggers import KIND_STDLIB, MAKERS

#: How many hops the walk follows: a parameter to its callers, an attribute to its stores, a call to its returns.
DEPTH = 3
#: How many times a parameter may be handed on unchanged -- the caller's own parameter, bare, as the argument
#: (``super().__init__(log_stream)``): the same object, so no hop, but bounded (the auditor's R495 A).  Past it,
#: ``depth``.
FORWARDS = 32
DEPTH_REASON, UNRESOLVED, WALKED_PAST, OUTSIDE, NO_CALLER, REBOUND, SCOPE_NOT_READ = (
    "depth", "caller unresolved", "walked past", "outside", "no caller", "rebound elsewhere", "scope not read",
)  # fmt: skip


def kept_reason(reasons: Sequence[str]) -> Optional[str]:
    """The one reason a Logger's wraps keeps of the walk's (``Logger.unread`` holds one a field): the first met that
    names its cause, ``caller unresolved`` -- a callers list not whole, as every ``__init__``'s is (R844 / R845) --
    only where it is the only one, so a specific cause met beside it is not hidden by it (R855); None for none."""
    return next((one for one in reasons if one != UNRESOLVED), reasons[0] if reasons else None)


@dataclass
class Reached:
    """What a walk reached: the maker calls, in the order met, and why it may have missed one (empty: every path was
    followed and ended at a maker, or at no logger)."""

    makers: list[SiteKey] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    #: The stop function's own parameters the value is, by their place (a print's logger handed in: PrintSite's
    #: ``{parameter: i}``); empty without a stop.
    handed: list[int] = field(default_factory=list)
    #: Whether some path read a module global (its module bindings or another store's value): the answer is then
    #: complete only for the stores the module-stores census sees -- the record premise module-stores-seen (R532 3).
    through_global: bool = False
    #: Whether some path read a definition's callers (a parameter to the calls into its function): the answer is then
    #: complete only where every call is one the records list -- the record premise callers-seen (M1 step 5a-2, R580).
    through_callers: bool = False
    #: Whether some path bound ``<self>.<attr>`` to the stores it reads (an attribute step that did not stop): the
    #: answer is then complete only for the stores the instance-stores census sees -- the record premise
    #: instance-stores-seen (design_iss d4).
    through_attribute: bool = False
    #: The expressions a walk ended at that asks where a value was put and not who made it (panda.tagvalues).
    ends: list[Span] = field(default_factory=list)

    def add(self, other: Reached) -> None:
        self.makers.extend(one for one in other.makers if one not in self.makers)
        self.ends.extend(one for one in other.ends if one not in self.ends)
        self.reasons.extend(one for one in other.reasons if one not in self.reasons)
        self.handed.extend(one for one in other.handed if one not in self.handed)
        self.through_global = self.through_global or other.through_global
        self.through_callers = self.through_callers or other.through_callers
        self.through_attribute = self.through_attribute or other.through_attribute

    def stop(self, reason: str) -> Reached:
        if reason not in self.reasons:
            self.reasons.append(reason)
        return self


def maker_kind(call: E.Call) -> Optional[str]:
    """The kind a call makes a logger of, by the name it spells (today's rule): ``logging.getLogger`` the standard
    library's, a table maker's name its own; None for any other call."""
    func = call.func
    name = func.attr if isinstance(func, E.Attribute) else (func.id if isinstance(func, E.Name) else None)
    if name not in MAKERS:
        return None
    if name == "getLogger" and isinstance(func, E.Attribute) and isinstance(func.value, E.Name):
        if func.value.id == "logging":
            return KIND_STDLIB
    return name


class WrapsWalk:
    """The walk over one build's views.  *related*: the classes an object of a class may be, itself included (its
    order, and the classes whose order holds it); *walked_past*: whether a module is one the corpus walks past."""

    def __init__(
        self,
        flow: FlowView,
        sites: Sites,
        related: Callable[[DefKey], Sequence[DefKey]],
        walked_past: Callable[[Module], bool] = lambda module: False,
        stores: Sequence[ModuleStore] = (),
        unheld: Optional[Mapping[DefKey, Sequence[str]]] = None,
        instances: InstanceStores = NO_INSTANCE_STORES,
    ) -> None:
        """*stores*: :func:`module_stores` over the corpus and the walked-past files -- a module global another
        module stores is read with each such store as one more binding (the auditor's R512 / R513 / R514): a store
        the walk reads gives its value; one it cannot (a name not constant, a value in a file walked past) leaves
        every global of that module a stand-in, ``rebound elsewhere``.  A function's ``global`` store is one of them
        (R522 / R524).  The walk reads a global by its bare name in its own module only: a from-import copy of another
        module's global, or a member chain (``M._logger``, ``pkg.M._logger``), is a stand-in (OUTSIDE), with or
        without a store into it, so never a name set the store would widen (R525; planted).  *instances*: the census
        of the stores the walk does not read (core.instancestores; design_attrstop d2, design_iss d4) -- an
        attribute step whose object one may reach stops with the first cause's reason (InstanceStores.why) and
        reads no store."""
        self.flow, self.sites, self.related, self.walked_past = flow, sites, related, walked_past
        self.instances = instances
        #: the attribute steps the census stopped, by (the method's class, the attribute) -- the build log's count
        self.instance_stops: Counter = Counter()
        self._global_stores: dict[tuple[str, str], list[Span]] = {}
        self._rebound: set[str] = set()
        for one in stores:
            if one.name is None or one.value is None:
                self._rebound.add(one.target)
            else:
                self._global_stores.setdefault((one.target, one.name), []).append(one.value)
        self._stop: Optional[DefKey] = None
        self._by_span = {call.site.span: call for scope in sites.scopes() for call in sites.calls_from(scope)}
        # the census of references no site holds (core.unheld): a definition with a hit has callers the records may
        # not list, so a walk through its callers is unresolved (R580 3 (a)); the walk notes each definition whose
        # callers it read -- the census's population in the stamp
        self.unheld: Mapping[DefKey, Sequence[str]] = unheld or {}
        self.read_callers: set[DefKey] = set()
        #: the receiver of the ``self.<attr>`` read under way, with the depth its store is read at (M1 step 5a-4): a
        #: storing method's callers that run on another class's ``self`` are not this receiver's (R627: per branch --
        #: a forward past a caller that is no self-call clears it; a hop, at another depth, is past it)
        self._receiver: Optional[tuple[DefKey, int]] = None
        #: the callers dropped by it, by (receiver class, caller class) -- the step's count
        self.dropped: Counter = Counter()

    def of(self, value: Span, stop: Optional[DefKey] = None) -> Reached:
        """The makers of the logger the expression at *value* holds.  *stop*: a function whose own parameters end the
        walk, each as its place in :attr:`Reached.handed` (a print's logger handed in by its callers, PrintSite's
        ``{parameter: i}``, which a reader fills per caller)."""
        self._stop = stop
        watch = watch_of(self.sites)
        try:
            with watch.frame() as read:
                reached = self._value(value, 0, frozenset())
        finally:
            self._stop = None
        watch.check_walk(read, reached.through_callers, f"a logger walk from {value.module.path}:{value.line}")
        return reached

    # --- one expression ---

    def _value(self, span: Span, depth: int, seen: frozenset) -> Reached:
        reached = Reached()
        if span in seen:
            return reached
        seen = seen | {span}
        if self.walked_past(span.module):
            return reached.stop(WALKED_PAST)
        try:
            x = self.flow.expr_of(span)
        except ViewError:
            return reached.stop(OUTSIDE)
        if isinstance(x, E.Constant) and x.value is None:
            return reached  # no logger on this path: nothing printed through it
        if isinstance(x, E.Call):
            return self._call(x, span, depth, seen)
        if isinstance(x, E.Name):
            return self._name(x, span, depth, seen)
        if isinstance(x, E.Attribute):
            return self._attribute(x, span, depth, seen)
        sides = _sides(x)
        if sides is None:
            return reached.stop(OUTSIDE)
        for one in sides:
            if one.span is None:
                reached.stop(OUTSIDE)
            else:
                reached.add(self._value(one.span, depth, seen))
        return reached

    def _call(self, x: E.Call, span: Span, depth: int, seen: frozenset) -> Reached:
        reached = Reached()
        if maker_kind(x) is not None:
            reached.makers.append(SiteKey(span, "call"))
            return reached
        if depth >= DEPTH:
            return reached.stop(DEPTH_REASON)
        site = self._by_span.get(span)
        targets = [target.def_ for outcome in (site.outcomes if site else ()) for target in outcome.targets]
        if site is None or not targets or any(outcome.open or not outcome.targets for outcome in site.outcomes):
            reached.stop(UNRESOLVED)
        for def_ in dict.fromkeys(targets):
            try:
                returned = self.flow.returns_of(def_)
            except ViewError:
                reached.stop(OUTSIDE)
                continue
            for one in returned:
                if one.value is not None:
                    reached.add(self._value(one.value, depth + 1, seen))
        return reached

    def _name(self, x: E.Name, span: Span, depth: int, seen: frozenset) -> Reached:
        if self.flow.name_stop(span) is not None:
            # a read the flow view's binders leave out -- a lambda's or a comprehension's, a variable a nested scope
            # rebinds by nonlocal: neither the enclosing binding nor the module's (step 5a-3; R606 / R615 / R618)
            return Reached().stop(SCOPE_NOT_READ)
        if not x.bindings:
            enclosing = self._enclosing_bindings(span, x.id)
            if enclosing is not None:
                # a closure's free variable: the enclosing function's binding, never the module global (R601)
                reached = Reached()
                for binding in enclosing:
                    reached.add(self._binding(binding, depth, seen))
                return reached
        reached = Reached(through_global=not x.bindings)  # a module global: its bindings and the census's stores
        bindings = list(x.bindings) or self._module_bindings(span.module, x.id)
        stored = self._global_stores.get((span.module.path, x.id), []) if not x.bindings else []
        if not bindings and not stored:
            return reached.stop(OUTSIDE)  # a builtin, an import the walk does not read, a name set elsewhere
        for binding in bindings:
            reached.add(self._binding(binding, depth, seen))
        for value in stored:  # the global stored from another module: one more binding (R512)
            reached.add(self._value(value, depth, seen))
        if not x.bindings and span.module.path in self._rebound:
            reached.stop(REBOUND)
        return reached

    def _module_bindings(self, module: Module, name: str) -> list[Binding]:
        return [ref.binding for ref in self.flow.bindings_of(ModuleBody(module)) if ref.binding.name == name]

    def _binding(self, binding: Binding, depth: int, seen: frozenset) -> Reached:
        value = self.flow.value_of(binding)
        if isinstance(value, Span):
            return self._value(value, depth, seen)
        if value.kind == "parameter":
            if self._stop is not None and self._def_at(binding.stmt) == self._stop:
                names = [one.name for one in self.flow.params_of(self._stop)]
                return Reached(handed=[names.index(binding.name)]) if binding.name in names else Reached().stop(OUTSIDE)
            return self._parameter(binding, depth, seen)
        return Reached().stop(OUTSIDE)  # an import, a loop's target, an unpacked or augmented name

    def _parameter(self, binding: Binding, depth: int, seen: frozenset, forwards: int = 0) -> Reached:
        """What each call into the parameter's function hands it.  An argument that is the caller's own parameter,
        bare, is the same object handed on: followed at the same depth, counted against :data:`FORWARDS` (R495 A);
        any other argument is a hop."""
        reached = Reached()
        if depth >= DEPTH or forwards > FORWARDS:
            return reached.stop(DEPTH_REASON)
        def_ = self._def_at(binding.stmt)
        if def_ is None:
            return reached.stop(OUTSIDE)
        self.read_callers.add(def_)
        reached.through_callers = True
        callers = self.sites.callers_of(def_)
        if not callers.calls:
            return reached.stop(NO_CALLER)
        if not callers.complete or self.unheld.get(def_):
            reached.stop(UNRESOLVED)
        receiver = self._receiver[0] if self._receiver is not None and self._receiver[1] == depth else None
        kept = 0
        for caller in callers.calls:
            try:
                handed = self.flow.arguments_at(caller.site.site, def_, caller.via, launched=caller.launched)
            except ViewError:
                reached.stop(UNRESOLVED)
                kept += 1
                continue
            on_self = receiver is not None and self._on_own_self(caller, def_, handed)
            if on_self and receiver is not None:
                held_by = self._class_of(caller)
                if held_by is not None and held_by not in self.related(receiver):
                    # the call runs on its caller's self, a held_by object, which no class below the receiver's is:
                    # not this receiver's (M1 step 5a-4; R606 section 3, R627)
                    self.dropped[(receiver, held_by)] += 1
                    continue
            kept += 1
            arg = handed.get(binding.name)
            if arg is None or arg.expr is None:
                reached.stop(UNRESOLVED)  # a spread fills it, or nothing says what
                continue
            if arg.expr in seen:
                continue  # met again on this walk: a cycle of forwards adds nothing
            forwarded = self._bare_parameter(arg.expr)
            if forwarded is not None:
                outer = self._receiver
                if not on_self:
                    self._receiver = None  # past a call that is no self-call: another object's chain (R627)
                try:
                    reached.add(self._parameter(forwarded, depth, seen | {arg.expr}, forwards + 1))
                finally:
                    self._receiver = outer
            else:
                reached.add(self._value(arg.expr, depth + 1, seen))  # a default is the def's own expression: read it
        if not kept:
            reached.stop(NO_CALLER)  # every caller ran on another class's object
        return reached

    def _class_of(self, caller: Caller) -> Optional[DefKey]:
        def_ = self._def_around(caller.site.site.span)
        record = self.flow.index.records.get(def_) if def_ is not None else None
        return record.cls if record is not None else None

    def _on_own_self(self, caller: Caller, def_: DefKey, handed: Mapping[str, Any]) -> bool:
        """Whether *caller*'s call into *def_* runs on the caller's own ``self`` (M1 step 5a-4, R627 Q1): the caller is
        an instance method (no staticmethod / classmethod), and the call is ``B.f(self, ...)`` (via class: *def_*'s
        first parameter handed the bare first parameter of the caller), ``self.f(...)`` or ``super().f(...)`` /
        ``super(X, self).f(...)`` -- ``self`` read as the parameter itself, not rebound."""
        held_in = self._def_around(caller.site.site.span)
        if held_in is None or self._class_of(caller) is None:
            return False
        node = self.flow.node_of(held_in)
        if any(isinstance(one, ast.Name) and one.id in ("staticmethod", "classmethod")
               for one in getattr(node, "decorator_list", ())):  # fmt: skip
            return False
        own = self.flow.params_of(held_in)
        if not own:
            return False
        first = own[0].name

        def is_self(span: Optional[Span]) -> bool:
            bound = self._bare_parameter(span) if span is not None else None
            return bound is not None and bound.name == first and self._def_at(bound.stmt) == held_in

        if caller.via == "class":
            params = self.flow.params_of(def_)
            arg = handed.get(params[0].name) if params else None
            return arg is not None and is_self(arg.expr)
        try:
            call = self.flow.expr_of(caller.site.site.span)
        except ViewError:
            return False
        func = call.func if isinstance(call, E.Call) else None
        receiver = func.value if isinstance(func, E.Attribute) else None
        if isinstance(receiver, E.Name):
            return is_self(receiver.span)
        if (isinstance(receiver, E.Call) and isinstance(receiver.func, E.Name) and receiver.func.id == "super"
                and not receiver.func.bindings
                and (receiver.func.span is None or self.flow.name_stop(receiver.func.span) is None)):  # the builtin
            if not receiver.args:
                return True
            return len(receiver.args) == 2 and is_self(receiver.args[1].span)
        return False

    def _bare_parameter(self, span: Span) -> Optional[Binding]:
        """The caller's parameter the argument at *span* is, bare -- a name its one reaching binding binds as a
        parameter; None for any other argument."""
        try:
            x = self.flow.expr_of(span)
        except ViewError:
            return None
        if not isinstance(x, E.Name) or len(x.bindings) != 1:
            return None
        value = self.flow.value_of(x.bindings[0])
        return x.bindings[0] if not isinstance(value, Span) and value.kind == "parameter" else None

    def _attribute(self, x: E.Attribute, span: Span, depth: int, seen: frozenset) -> Reached:
        reached = Reached()
        if not isinstance(x.value, E.Name):
            return reached.stop(OUTSIDE)
        method = self._def_around(span)
        if method is None:
            return reached.stop(OUTSIDE)
        record = self.flow.index.records.get(method)
        params = self.flow.params_of(method) if record is not None and record.cls is not None else []
        if record is None or record.cls is None or not params or params[0].name != x.value.id:
            return reached.stop(OUTSIDE)  # a module's or another object's attribute: not read here
        family = self.related(record.cls)
        why = self.instances.why(family, x.attr)
        if why is not None:  # a store the walk does not read may set it (core.instancestores): the first cause's reason
            self.instance_stops[(record.cls, x.attr)] += 1
            return reached.stop(why)
        if depth >= DEPTH:
            return reached.stop(DEPTH_REASON)
        stores = [one for cls in family for one in self._stores(cls, x.attr)]
        if not stores:
            return reached.stop(OUTSIDE)  # set where the walk does not see it (setattr, a dict installed as fields)
        reached.through_attribute = True  # bound to the stores it reads: instance-stores-seen
        outer = self._receiver
        for store in stores:
            self._receiver = (record.cls, depth + 1)
            try:
                reached.add(self._value(store, depth + 1, seen))
            finally:
                self._receiver = outer
        return reached

    def _stores(self, cls: DefKey, attr: str) -> list[Span]:
        """The values assigned to ``<self>.<attr>`` in the methods *cls* defines, ``<self>`` each method's first
        parameter."""
        found: list[Span] = []
        for key, record in self.flow.index.records.items():
            if record.cls != cls or record.kind != "function":
                continue
            params = self.flow.params_of(key)
            if not params:
                continue
            for node in ast.walk(self.flow.node_of(key)):
                targets: list[ast.expr] = []
                value: Optional[ast.expr] = None
                if isinstance(node, ast.Assign):
                    targets, value = list(node.targets), node.value
                elif isinstance(node, ast.AnnAssign) and node.value is not None:
                    targets, value = [node.target], node.value
                for target in targets:
                    if (isinstance(target, ast.Attribute) and target.attr == attr and isinstance(target.value, ast.Name)
                            and target.value.id == params[0].name and value is not None):  # fmt: skip
                        found.append(span_of(key.module, value))
        return found

    def _def_at(self, stmt: Span) -> Optional[DefKey]:
        """The definition whose span is *stmt* (a parameter's binding statement is its def)."""
        for key, record in self.flow.index.records.items():
            if record.span == stmt:
                return key
        return None

    def _enclosing_bindings(self, span: Span, name: str) -> Optional[list[Binding]]:
        """The bindings of *name* in the nearest enclosing function that binds it, where the function reading it at
        *span* binds it not and does not declare it global (Python's closure: a class body encloses none); None where
        the read is at a module's top, declared global, or no enclosing function binds the name (a module global)."""
        def_ = self._def_around(span)
        if def_ is None:
            return None
        try:
            node = self.flow.node_of(def_)
        except ViewError:
            return None
        if any(isinstance(one, ast.Global) and name in one.names for one in _own_nodes(node)):
            return None
        if any(ref.binding.name == name for ref in self.flow.bindings_of(def_)):
            return None  # bound in its own scope, read where no binding reaches: not a closure
        scope = self.flow.index.records[def_].parent if def_ in self.flow.index.records else None
        while scope is not None:
            if isinstance(scope, ClassBody):
                record = self.flow.index.records.get(scope.cls)
                scope = record.parent if record is not None else None
                continue
            if not isinstance(scope, DefKey):
                return None  # the module: a global
            found = [ref.binding for ref in self.flow.bindings_of(scope) if ref.binding.name == name]
            if found:
                return found
            record = self.flow.index.records.get(scope)
            scope = record.parent if record is not None else None
        return None

    def _def_around(self, span: Span) -> Optional[DefKey]:
        try:
            return self.flow.function_of(self.flow.statement_of(span))
        except ViewError:
            return None


def _sides(x: E.Expr) -> Optional[Sequence[E.Expr]]:
    """The expressions *x* may take its value from where it chooses one: a conditional's two, a boolean's operands."""
    if isinstance(x, E.BoolOp):
        return x.values
    if isinstance(x, E.IfExp):
        return (x.body, x.orelse)
    return None


# --- the builder: one Logger per maker call (spec 11.1 v0.44.4) ----------------------------------------------------


_BLANK = " "


def _parts(*parts: object) -> tuple[E.Literal | E.Hole, ...]:
    """*parts* flattened, adjacent literals joined and empty ones dropped."""
    out: list[E.Literal | E.Hole] = []
    for part in parts:
        for one in part if isinstance(part, tuple) else (part,):
            if isinstance(one, E.Literal):
                if not one.text:
                    continue
                if out and isinstance(out[-1], E.Literal):
                    out[-1] = E.Literal(out[-1].text + one.text)
                    continue
            out.append(one)  # type: ignore[arg-type]
    return tuple(out)


def _template(parts: tuple) -> E.Template:
    return E.Template("concat", _parts(parts))


def _mark_parts(x: E.Expr) -> tuple[tuple, bool]:
    """A mark's parts as written at the maker call (N3 (d): a hole's value is the Expr there), and whether its text is
    known not to be empty: a str constant its text; an f-string its parts (not empty where a literal part is not);
    anything else one hole."""
    if isinstance(x, E.Constant) and isinstance(x.value, str):
        return (E.Literal(x.value),), bool(x.value)
    if isinstance(x, E.Template) and x.style == "fstring":
        return x.parts, any(isinstance(one, E.Literal) and one.text for one in x.parts)
    return (E.Hole(x),), False


def _with_blank(parts: tuple, known: bool) -> tuple:
    """LogWrapper's ``prefix + " "`` where the prefix is not "": the blank after a text known not empty; else the last
    hole stands for nothing, or its value and the blank (the hole's ``after``, spec 7.4 v0.44.4)."""
    if known:
        return (*parts, E.Literal(_BLANK))
    last = max(i for i, one in enumerate(parts) if isinstance(one, E.Hole))
    hole = parts[last]
    return (*parts[:last], E.Hole(hole.value, hole.conversion, hole.spec, hole.written, _BLANK), *parts[last + 1 :])


@dataclass(frozen=True)
class _TaggedBody:
    """create_tagged_logger's body, read by its shape: the method name's expression (``comment.split(...)...``) and
    the comment's parameter binding it reads, the f-string's literals around the tag, the clock a None tag takes, and
    the logger the inner LogWrapper wraps."""

    method: E.Expr
    comment: Binding
    before: str
    after: str
    clock: E.Expr
    logger: Span


@dataclass(frozen=True)
class _TokenBody:
    """MsgWrapper's body, read by its shape: the parts a None token takes (``<`` the clock ``>``)."""

    stamp: tuple


class _Bound(Env):
    """An Env knowing one binding's value: the comment a create_tagged_logger call hands."""

    def __init__(self, binding: Binding, value: object) -> None:
        self.binding, self.held = binding, value

    def value(self, key: object) -> object:
        return Known(self.held, "the caller's comment") if key == self.binding else NOT_KNOWN


class LoggerBuilder:
    """Every Logger the corpus makes (spec 11.1 v0.44.4): one per maker call by the called name, its name, its prefix
    composed by the maker's form (a table maker's from the table; an in-corpus maker's read from its body by shape,
    failing closed), the loggers it wraps by :class:`WrapsWalk`, a wrapper's prefix after the prefix of the loggers
    it wraps; its suffix (v0.44.7): its own -- LogWrapper's memory figure by its seeMem, make_logger's by the premise
    P -- then what it wraps appends.  :attr:`carried`, after build: the suffixes a chain may carry, for a
    logger not known (a stand-in's wrapped one, a print's ``unknown``) -- None where two or more distinct ones can
    be (R506 (a) / R508)."""

    def __init__(self, flow: FlowView, sites: Sites, walk: WrapsWalk, loaded_elsewhere: Collection[str] = (),
                 suffix_hits: Sequence[tuple[Module, int, str]] = (), profile_on: bool = False) -> None:  # fmt: skip
        """*loaded_elsewhere*: the corpus files loaded under a name not their import name (a WSGI script mod_wsgi
        loads; R497): a ``__name__`` maker there names no logger the set can say.  *suffix_hits*: :func:`suffix_makers`
        over the corpus and the walked-past files; *profile_on*: whether :func:`memory_profile_turns` found a form
        that may turn the memory flag on (P does not hold)."""
        self.flow, self.sites, self.walk = flow, sites, walk
        self.loaded_elsewhere = frozenset(loaded_elsewhere)
        self.suffix_hits, self.profile_on = tuple(suffix_hits), profile_on
        self._through_global: set[SiteKey] = set()  # the Logger sites whose wraps were read through a module global
        self._through_callers: set[SiteKey] = set()  # ... and through a definition's callers
        self._through_attribute: set[SiteKey] = set()  # ... and through an attribute step
        self._callers_read: dict[SiteKey, list[int]] = {}  # the callers reads each Logger's walks made (design d5)
        self._bodies: dict[DefKey, object] = {}
        self._own_suffix: dict[SiteKey, tuple[frozenset, Optional[str]]] = {}
        self.carried: Optional[tuple[tuple, ...]] = ()

    def build(self) -> list[L.Logger]:
        own: dict[SiteKey, tuple] = {}
        found: dict[SiteKey, L.Logger] = {}  # one per maker call, its own prefix; composed below
        for scope in self.sites.scopes():
            for site in self.sites.calls_from(scope):
                if site.site.kind != "call":
                    continue
                try:
                    x = self.flow.expr_of(site.site.span)
                except ViewError:
                    continue
                kind = maker_kind(x) if isinstance(x, E.Call) else None
                if kind is None:
                    continue
                logger, parts = self._logger(site.site, x, kind)  # type: ignore[arg-type]
                found[site.site] = logger
                if parts is not None:
                    own[site.site] = parts
                self._own_suffix[site.site] = self._own(x, kind)  # type: ignore[arg-type]
        self.suffix_makers_read = not self._unplaced_hits(found)
        self.carried = self._carried(found)
        if self.carried is not None and self._stacks(found):
            self.carried = None  # a chain may append two suffixes: no one set of choices (R508)
        return [self._composed(key, found, own, frozenset()) for key in found]

    # --- the suffix (v0.44.7) ---

    def _own(self, call: E.Call, kind: str) -> tuple[frozenset, Optional[str]]:
        """The suffixes a maker call's own methods may append, and why where some runs only: LogWrapper's memory
        figure where its seeMem is true, both where it is not a constant or a spread may hand it (R510 1: a ``*``
        also moves the 5th positional); make_logger's both where P does not hold."""
        memory = L.MEMORY_SUFFIX
        if kind == "LogWrapper":
            if any(isinstance(one, E.Other) and one.ast_type == "Starred" for one in call.args) or any(
                    one.arg is None for one in call.keywords):  # fmt: skip
                return frozenset({(), memory}), "seeMem not constant"
            given = self._argument(call, 4, "seeMem")
            if given is None or isinstance(given, E.Constant) and not given.value:
                return frozenset({()}), None
            if isinstance(given, E.Constant):
                return frozenset({memory}), None
            return frozenset({(), memory}), "seeMem not constant"
        if kind == "make_logger" and self.profile_on:
            return frozenset({(), memory}), "memory profiling may be on"
        return frozenset({()}), None

    def _carried(self, found: dict[SiteKey, L.Logger]) -> Optional[tuple[tuple, ...]]:
        """The suffixes the build's makers append, each once: their own where read; the memory figure for a census
        hit outside a read maker call -- make_logger's flag only where P does not hold.  None where a hit cannot be
        placed (a partial, a subclass, a reference handed on, a see_mem store, an alias called with seeMem)."""
        if self._unplaced_hits(found):
            return None  # a maker the build does not read: what it appends and wraps is not known
        sequences = {one for choices, _ in self._own_suffix.values() for one in choices if one}
        if self.profile_on and any(form == "seeMem: the memory flag" for _, _, form in self.suffix_hits):
            sequences.add(L.MEMORY_SUFFIX)  # make_logger's, read at its calls (_own)
        return tuple(sorted(sequences, key=repr))

    def _unplaced_hits(self, found: dict[SiteKey, L.Logger]) -> list[tuple[Module, int, str]]:
        """The suffix-maker census's hits the build does not read as a maker call (the premise (b) is broken by each):
        any form but "seeMem" at a call the build reads and "seeMem: the memory flag" (P's)."""
        read = {(key.span.module.path, key.span.line) for key in found}
        return [(module, line, form) for module, line, form in self.suffix_hits
                if form != "seeMem: the memory flag" and (form != "seeMem" or (module.path, line) not in read)]

    def _stacks(self, found: dict[SiteKey, L.Logger]) -> bool:
        """Whether a maker appending a suffix of its own may wrap a logger that appends one too."""
        for key, (choices, _) in self._own_suffix.items():
            if any(choices):
                wrapped, _why = self._wrapped_suffixes(found[key], found, frozenset({key}))
                if wrapped is None or any(wrapped):
                    return True
        return False

    def _suffixes(self, key: SiteKey, found: dict[SiteKey, L.Logger],
                  reading: frozenset) -> tuple[Optional[frozenset], Optional[str]]:  # fmt: skip
        """The suffixes a print through *key*'s logger may end with -- its own after each its wrapped ones may
        append -- and why where some runs only; None where no one set is known."""
        own, why = self._own_suffix.get(key, (frozenset({()}), None))
        wrapped, wrapped_why = self._wrapped_suffixes(found[key], found, reading | {key})
        if wrapped is None:
            return None, None
        return frozenset(mine + theirs for mine in own for theirs in wrapped), why or wrapped_why

    def _wrapped_suffixes(self, logger: L.Logger, found: dict[SiteKey, L.Logger],
                          reading: frozenset) -> tuple[Optional[frozenset], Optional[str]]:  # fmt: skip
        stand_in = (None, None) if self.carried is None else (frozenset({(), *self.carried}), "wraps a stand-in")
        if logger.why("wraps") is not None:
            return stand_in
        held: set = set() if logger.wraps else {()}
        why = None
        for wrapped in logger.wraps:
            if wrapped not in found or wrapped in reading:
                return stand_in
            choices, reason = self._suffixes(wrapped, found, reading)
            if choices is None:
                return None, None
            held |= choices
            why = why or reason
        return frozenset(held), why

    def _suffix_field(self, key: SiteKey, found: dict[SiteKey, L.Logger]) -> tuple[Optional[E.Template], Optional[str]]:
        choices, why = self._suffixes(key, found, frozenset())
        if choices is None:
            return None, L.SUFFIX_NOT_ONE
        if len(choices) == 1:
            return _template(next(iter(choices))), None
        written = [one for one in choices if one]
        if len(choices) == 2 and len(written) == 1:
            return _template(written[0]), why or "wraps a stand-in"
        return None, L.SUFFIX_NOT_ONE

    # --- one maker call ---

    def _logger(self, site: SiteKey, call: E.Call, kind: str) -> tuple[L.Logger, Optional[tuple]]:
        facts = L.MAKERS.get(kind if kind != L.KIND_STDLIB else "getLogger")
        assert facts is not None
        if any(isinstance(one, E.Other) and one.ast_type == "Starred" for one in call.args) or any(
            one.arg is None for one in call.keywords
        ):
            spread: tuple[tuple[str, str], ...] = (("name", "no name argument"), ("prefix", "spread arguments"))
            return L.Logger(site, kind, None, None, (), spread), None
        if facts.logger is None and kind != "create_tagged_logger":  # a maker that names a logger itself
            named = self._argument(call, 0, "log_name" if kind == "getLogger" else "name")  # PandaLogger's / stdlib's
            nameless: tuple[tuple[str, str], ...] = () if named is not None else (("name", "no name argument"),)
            if named is not None and self._unplaced_module_name(named):
                # a ``__name__`` the flow view cannot place (a lambda's / a comprehension's, a nonlocal rebind): not
                # the module's name -- the dump's readers take an unbound __name__ as it (step 5a-3; R618 Q2)
                named, nameless = None, (("name", SCOPE_NOT_READ),)
            elif named is not None and site.span.module.path in self.loaded_elsewhere and L._reads_module_name(named):
                named, nameless = None, (("name", "loaded under another name"),)
            return L.Logger(site, kind, named, E.Template("concat", ()), (), nameless), ()
        through = ("name", "through wraps")
        if kind == "create_tagged_logger":
            return self._tagged(site, call, through)
        assert facts.logger is not None
        handed = self._argument(call, facts.logger, "log" if kind == "LogWrapper" else "logger")
        wraps, why = self._wraps(handed, site)
        unread = (through, *((("wraps", why),) if why else ()))
        if kind == "LogWrapper":
            parts = self._wrapper_mark(site, self._argument(call, 1, "prefix"))
        elif kind == "MsgWrapper":
            body = self._token_body(site)
            if body is None:
                return L.Logger(site, kind, None, None, wraps, (*unread, ("prefix", "maker body not read"))), None
            given = self._argument(call, 1, "token")
            if given is None or (isinstance(given, E.Constant) and given.value is None):
                parts = (*body.stamp, E.Literal(_BLANK))
            else:
                parts = (*_mark_parts(given)[0], E.Literal(_BLANK))
        else:  # make_logger
            parts = self._made(site, call)
        return L.Logger(site, kind, None, _template(parts), wraps, unread), parts

    def _unplaced_module_name(self, x: object) -> bool:
        """Whether *x* reads a ``__name__`` with no binding that the flow view cannot place (step 5a-3): such a read
        is not the module's name, though a reader of the dump would take it as one (loggers._reads_module_name)."""
        if isinstance(x, E.Name):
            return (x.id == "__name__" and not x.bindings and x.span is not None
                    and self.flow.name_stop(x.span) is not None)  # fmt: skip
        return any(self._unplaced_module_name(one) for one in L._children(x))

    def _argument(self, call: E.Call, position: int, keyword: str) -> Optional[E.Expr]:
        if len(call.args) > position:
            return call.args[position]
        return next((one.value for one in call.keywords if one.arg == keyword), None)

    def _wraps(self, handed: Optional[E.Expr], site: SiteKey) -> tuple[tuple[SiteKey, ...], Optional[str]]:
        if handed is None or handed.span is None:  # type: ignore[union-attr]
            return (), OUTSIDE
        with watch_of(self.sites).record() as read:
            reached = self.walk.of(handed.span)  # type: ignore[union-attr]
        self._note_through(site, reached, read)
        return tuple(reached.makers), kept_reason(reached.reasons)

    def _note_through(self, site: SiteKey, reached: Reached, read: Sequence[int] = ()) -> None:
        """Note what the walk for the Logger at *site* read: a module global, a definition's callers (*read*: the
        callers reads its frame saw, checked against the record's premises when it is made, design d5)."""
        if reached.through_global:
            self._through_global.add(site)
        if reached.through_callers:
            self._through_callers.add(site)
        if reached.through_attribute:
            self._through_attribute.add(site)
        if read:
            self._callers_read.setdefault(site, []).extend(read)

    def _wrapper_mark(self, site: SiteKey, given: Optional[E.Expr]) -> tuple:
        """LogWrapper's: nothing for none or "", the time and the blank for None, else the mark and the blank."""
        if given is None or (isinstance(given, E.Constant) and given.value == ""):
            return ()
        if isinstance(given, E.Constant) and given.value is None:
            clock = E.Call(E.Attribute(E.Attribute(E.Name("datetime"), "datetime"), "now"), (), (), site=site)
            return (E.Hole(clock), E.Literal(_BLANK))  # a reader-built Call: span null, the maker call's site (7.2)
        parts, known = _mark_parts(given)
        return _with_blank(parts, known)

    def _made(self, site: SiteKey, call: E.Call) -> tuple:
        """make_logger's: (method_name, or the calling function's name: a table premise) + (" <token>" or " :"), then
        LogWrapper's blank (its prefix is never "")."""
        method = self._argument(call, 2, "method_name")
        if method is None or (isinstance(method, E.Constant) and method.value is None):
            caller = self.walk._def_around(site.span)
            name = caller.qualname.rsplit(".", 1)[-1] if caller is not None else "<module>"
            head: tuple = (E.Literal(name),)
        else:
            head = _mark_parts(method)[0]
        token = self._argument(call, 1, "token")
        if token is None or (isinstance(token, E.Constant) and token.value is None):
            tail: tuple = (E.Literal(" :"),)
        else:
            tail = (E.Literal(" <"), *_mark_parts(token)[0], E.Literal(">"))
        return (*head, *tail, E.Literal(_BLANK))

    # --- the in-corpus makers, read from their bodies by shape (failing closed) ---

    def _text(self, x: Optional[E.Expr]) -> Optional[str]:
        """A str constant, or a name one binding reaches that binds one (``comment = " /* DBProxy.f */"`` then
        ``self.create_tagged_logger(comment)``, as today's fold reads it); else None."""
        if isinstance(x, E.Name) and len(x.bindings) == 1:
            value = self.flow.value_of(x.bindings[0])
            x = self.flow.expr_of(value) if isinstance(value, Span) else None
        return x.value if isinstance(x, E.Constant) and isinstance(x.value, str) else None

    def _target(self, site: SiteKey) -> Optional[DefKey]:
        found = self.walk._by_span.get(site.span)
        targets = {target.def_ for outcome in (found.outcomes if found else ()) for target in outcome.targets}
        return next(iter(targets)) if len(targets) == 1 else None

    def _tagged(self, site: SiteKey, call: E.Call, through: tuple) -> tuple[L.Logger, Optional[tuple]]:
        target = self._target(site)
        body = self._tagged_body(target) if target is not None else None
        if target is None or body is None:
            unread = (through, ("prefix", "maker body not read"), ("wraps", OUTSIDE))
            return L.Logger(site, "create_tagged_logger", None, None, (), unread), None
        with watch_of(self.sites).record() as read:
            reached = self.walk.of(body.logger)
        self._note_through(site, reached, read)
        wraps, why = tuple(reached.makers), kept_reason(reached.reasons)
        unread = (through, *((("wraps", why),) if why else ()))
        comment = self._text(self._argument(call, 0, "comment"))
        method: tuple = (E.Hole(None),)  # the method name not read: any text
        if comment is not None:
            named = evaluate(body.method, _Bound(body.comment, comment)).value
            if isinstance(named, str):
                method = (E.Literal(named),)
        tag = self._argument(call, 1, "tag")
        if tag is None or (isinstance(tag, E.Constant) and tag.value is None):
            tagged: tuple = (E.Hole(body.clock),)
        else:
            tagged = _mark_parts(tag)[0]
        parts = (*method, E.Literal(body.before), *tagged, E.Literal(body.after), E.Literal(_BLANK))
        return L.Logger(site, "create_tagged_logger", None, _template(parts), wraps, unread), parts

    def _tagged_body(self, def_: DefKey) -> Optional[_TaggedBody]:
        if def_ in self._bodies:
            return self._bodies[def_]  # type: ignore[return-value]
        read = self._read_tagged(def_)
        self._bodies[def_] = read
        return read

    def _read_tagged(self, def_: DefKey) -> Optional[_TaggedBody]:
        """``method_name = <comment's expression>``, ``if tag is None: tag = <clock>``,
        ``method_name += f"<a>{tag}<b>"`` and one ``LogWrapper(<logger>, method_name)``, no keyword, so no memory
        suffix: the shape on the pins.  Anything else: None (fails closed)."""
        try:
            node = self.flow.node_of(def_)
            params = [one.name for one in self.flow.params_of(def_)]
        except ViewError:
            return None
        if len(params) < 3 or not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return None
        comment, tag = params[1], params[2]
        wrappers = [one for one in ast.walk(node)
                    if isinstance(one, ast.Call) and getattr(one.func, "id", "") == "LogWrapper"]  # fmt: skip
        if len(wrappers) != 1 or len(wrappers[0].args) != 2 or wrappers[0].keywords \
                or not isinstance(wrappers[0].args[1], ast.Name):  # fmt: skip
            return None  # a keyword (seeMem among them) is not the shape: the body is not read
        inner = wrappers[0]
        held = inner.args[1].id  # type: ignore[attr-defined]
        assigned = [one for one in node.body if isinstance(one, ast.Assign) and len(one.targets) == 1
                    and getattr(one.targets[0], "id", None) == held]  # fmt: skip
        added = [one for one in node.body if isinstance(one, ast.AugAssign) and getattr(one.target, "id", None) == held]
        guards = [one for one in node.body if isinstance(one, ast.If) and _is_none_test(one.test, tag)]
        if len(assigned) != 1 or len(added) != 1 or len(guards) != 1 or not isinstance(added[0].op, ast.Add):
            return None
        guard = guards[0]
        if guard.orelse or len(guard.body) != 1 or not isinstance(guard.body[0], ast.Assign):
            return None
        if getattr(guard.body[0].targets[0], "id", None) != tag:
            return None
        joined = added[0].value
        if not isinstance(joined, ast.JoinedStr) or len(joined.values) != 3:
            return None
        before, hole, after = joined.values
        if not (isinstance(before, ast.Constant) and isinstance(after, ast.Constant) and isinstance(before.value, str)
                and isinstance(after.value, str) and isinstance(hole, ast.FormattedValue)
                and getattr(hole.value, "id", None) == tag and hole.format_spec is None
                and hole.conversion == -1):  # fmt: skip
            return None
        method = self.flow.expr_of(span_of(def_.module, assigned[0].value))
        bindings = [one.binding for one in self.flow.bindings_of(def_) if one.binding.name == comment]
        if len(bindings) != 1 or not _reads(method, comment):
            return None
        clock = self.flow.expr_of(span_of(def_.module, guard.body[0].value))
        return _TaggedBody(method, bindings[0], before.value, after.value, clock, span_of(def_.module, inner.args[0]))

    def _token_body(self, site: SiteKey) -> Optional[_TokenBody]:
        init = self._target(site)
        if init is None:
            return None
        if init in self._bodies:
            return self._bodies[init]  # type: ignore[return-value]
        read = self._read_token(init)
        self._bodies[init] = read
        return read

    def _read_token(self, init: DefKey) -> Optional[_TokenBody]:
        """``if token is None: self.token = f"<...>" else: self.token = token`` in ``__init__``, and ``info`` writing
        ``self.token + " " + msg``: the shape on the pins.  Anything else: None (fails closed)."""
        try:
            node = self.flow.node_of(init)
            params = [one.name for one in self.flow.params_of(init)]
            record = self.flow.index.records[init]
        except (ViewError, KeyError):
            return None
        if len(params) < 3 or record.cls is None:
            return None
        me, token = params[0], params[2]
        guards = [one for one in ast.walk(node) if isinstance(one, ast.If) and _is_none_test(one.test, token)]
        if len(guards) != 1 or len(guards[0].body) != 1 or len(guards[0].orelse) != 1:
            return None
        stamp, given = guards[0].body[0], guards[0].orelse[0]
        if not (isinstance(stamp, ast.Assign) and isinstance(given, ast.Assign) and _stores(stamp, me, "token")
                and _stores(given, me, "token") and getattr(given.value, "id", None) == token
                and isinstance(stamp.value, ast.JoinedStr)):  # fmt: skip
            return None
        info = [key for key, one in self.flow.index.records.items() if one.cls == record.cls and one.name == "info"]
        if len(info) != 1 or not _writes_token_blank(self.flow.node_of(info[0]), "token"):
            return None
        template = self.flow.expr_of(span_of(init.module, stamp.value))  # type: ignore[attr-defined]
        if not isinstance(template, E.Template):
            return None
        return _TokenBody(template.parts)

    # --- a wrapper's prefix after the prefix of what it wraps ---

    def _composed(self, key: SiteKey, found: dict[SiteKey, L.Logger], own: dict[SiteKey, tuple],
                  reading: frozenset) -> L.Logger:  # fmt: skip
        logger = found[key]
        prefix = logger.prefix
        if prefix is not None and (logger.wraps or logger.why("wraps") is not None):
            prefix = _template((*self._wrapped(logger, found, own, reading | {key}), *own[key]))
        suffix, why = self._suffix_field(key, found)
        unread = (*logger.unread, *((("suffix", why),) if why else ()))
        premises = census.record_premises(key in self._through_global, key in self._through_callers,
                                          key in self._through_attribute)  # fmt: skip
        watch_of(self.sites).check_record(self._callers_read.get(key, ()), premises,
                                          f"the Logger at {key.span.module.path}:{key.span.line}")  # fmt: skip
        return L.Logger(logger.key, logger.kind, logger.name, prefix, logger.wraps, unread, suffix, premises)

    def _wrapped(self, logger: L.Logger, found: dict[SiteKey, L.Logger], own: dict[SiteKey, tuple],
                 reading: frozenset) -> tuple:  # fmt: skip
        """The prefix the loggers *logger* wraps write first: theirs where all are known and alike; one valueless hole
        where they differ, one is not known, or the list is a stand-in (spec 11.1 v0.44.4)."""
        if logger.why("wraps") is not None:
            return (E.Hole(None),)
        prefixes = set()
        for wrapped in logger.wraps:
            if wrapped not in found or wrapped in reading:
                return (E.Hole(None),)
            composed = self._composed(wrapped, found, own, reading).prefix
            if composed is None:
                return (E.Hole(None),)
            prefixes.add(composed.parts)
        return next(iter(prefixes)) if len(prefixes) == 1 else (E.Hole(None),)


def _is_none_test(test: ast.expr, name: str) -> bool:
    return (isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and test.left.id == name
            and len(test.ops) == 1 and isinstance(test.ops[0], ast.Is) and isinstance(test.comparators[0], ast.Constant)
            and test.comparators[0].value is None)  # fmt: skip


def _stores(node: ast.stmt, me: str, attr: str) -> bool:
    return (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Attribute)
            and node.targets[0].attr == attr and getattr(node.targets[0].value, "id", None) == me)  # fmt: skip


def _writes_token_blank(node: ast.AST, attr: str) -> bool:
    """Whether *node* calls ``<self>.logger.info(<self>.<attr> + " " + <msg>)``."""
    for call in ast.walk(node):
        if isinstance(call, ast.Call) and getattr(call.func, "attr", None) == "info" and len(call.args) == 1:
            text = call.args[0]
            if (isinstance(text, ast.BinOp) and isinstance(text.left, ast.BinOp)
                    and getattr(text.left.left, "attr", None) == attr and isinstance(text.left.right, ast.Constant)
                    and text.left.right.value == _BLANK):  # fmt: skip
                return True
    return False


def _reads(x: E.Expr, name: str) -> bool:
    """Whether *x* reads the name *name* somewhere."""
    if isinstance(x, E.Name):
        return x.id == name
    for field_name in getattr(x, "__slots__", ()):
        value = getattr(x, field_name)
        for one in value if isinstance(value, tuple) else (value,):
            if isinstance(one, E.NODES) and _reads(one, name):
                return True
    return False


# --- for the build -------------------------------------------------------------------------------------------------


def related_of(typed: object, index: object) -> Callable[[DefKey], Sequence[DefKey]]:
    """The classes whose methods may store an attribute of an object of a method's class: the orders (mypy's, core's
    types) of the class and of every corpus class below it, whose objects it may be."""
    mros: dict[DefKey, tuple[DefKey, ...]] = {}
    for key, record in index.records.items():  # type: ignore[attr-defined]
        if record.kind != "class":
            continue
        mro = typed.mro(key)  # type: ignore[attr-defined]
        mros[key] = tuple(one for one in mro if isinstance(one, DefKey)) if isinstance(mro, tuple) else (key,)
    below: dict[DefKey, list[DefKey]] = {}
    for cls, mro in mros.items():
        for above in mro:
            below.setdefault(above, []).append(cls)

    def related(cls: DefKey) -> Sequence[DefKey]:
        found: dict[DefKey, None] = {}
        for one in (cls, *below.get(cls, ())):
            found.update(dict.fromkeys(mros.get(one, (one,))))
        return tuple(found)

    return related


def build(flow: FlowView, sites: Sites, typed: object, index: object,
          loaded_elsewhere: Collection[str] = ()) -> list[L.Logger]:  # fmt: skip
    """Every Logger of one build (M1 step 2c)."""
    walk = WrapsWalk(flow, sites, related_of(typed, index))
    return LoggerBuilder(flow, sites, walk, loaded_elsewhere).build()


#: The calls that load a module under a chosen name (R496 / R497): its ``__name__`` is then not its import name,
#: ``__main__`` or ``__mp_main__``.  ``exec`` counts where a dict it is handed names ``__name__``.
CHOSEN_NAME_FORMS = ("spec_from_file_location", "module_from_spec", "SourceFileLoader", "SourcelessFileLoader",
                     "load_source", "run_path", "run_module")  # fmt: skip
#: chosen_name_loads' forms, every one it writes (the stamp's ``forms``, core.census).
CHOSEN_NAME_ALL_FORMS = (*CHOSEN_NAME_FORMS, "exec with __name__")


def chosen_name_loads(trees: Iterable[tuple[Module, ast.AST]]) -> list[tuple[Module, int, str]]:
    """The census of :data:`CHOSEN_NAME_FORMS` (and ``exec`` with a ``__name__``) over *trees*, by file and line:
    what the loading premise (loggers.PREMISE_MODULE_NAME) rests on."""
    found: list[tuple[Module, int, str]] = []
    for module, tree in trees:
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = _spelled(node.func) or ""  # a loader by a constant-name getattr too (R549)
            if name in CHOSEN_NAME_FORMS:
                found.append((module, node.lineno, name))
            elif name == "exec" and _names_module(node.args[1:]):
                found.append((module, node.lineno, "exec with __name__"))
    return found


#: The module whose flag turns LogWrapper's memory suffix on for make_logger's Loggers, and its two names.
PROFILE_MODULE = "pandacommon/pandalogger/logger_utils.py"
PROFILE_CALL = "enable_memory_profiling"
PROFILE_FLAG = "with_memory_profile"
#: memory_profile_turns' forms, every one it writes (the stamp's ``forms``, core.census).
PROFILE_FORMS = ("call", "import alias", "reference", "getattr", "setattr", "update", "attribute store",
                 "subscript store", "global in another function", "module-level store")  # fmt: skip


def memory_profile_turns(trees: Iterable[tuple[Module, ast.AST]]) -> list[tuple[Module, int, str]]:
    """The census of every form that may turn make_logger's memory flag on, over *trees* by file and line (the premise
    P, R505 2): a call of enable_memory_profiling by its name or an alias it is imported under, an import of it
    under another name, a reference to it not called there, getattr naming it or the flag; a store to the flag --
    an attribute store, setattr naming it, a subscript store or an update keyed by it (a module's __dict__,
    globals(), vars()); in logger_utils itself a function other than enable_memory_profiling declaring the flag
    global, or a module-level store after the first.
    By spelling, failing closed: a hit need not turn the flag on; no hit is what P says."""
    found: list[tuple[Module, int, str]] = []
    for module, tree in trees:
        own = module.path.endswith(PROFILE_MODULE)
        aliases = {PROFILE_CALL}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for one in node.names:
                    if one.name == PROFILE_CALL and one.asname not in (None, PROFILE_CALL):
                        aliases.add(one.asname)
                        found.append((module, node.lineno, "import alias"))  # the line names the alias
        stores_at_top = 0
        called = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
        for node in ast.walk(tree):
            if isinstance(node, (ast.Name, ast.Attribute)) and _spelled(node) in aliases \
                    and isinstance(node.ctx, ast.Load) and id(node) not in called:  # fmt: skip
                found.append((module, node.lineno, "reference"))  # handed on: called under another spelling
            if isinstance(node, ast.Call):
                name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
                if name in aliases:
                    found.append((module, node.lineno, "call"))
                elif name in ("getattr", "setattr") and len(node.args) >= 2:
                    key = node.args[1]
                    if isinstance(key, ast.Constant) and key.value in (PROFILE_CALL, PROFILE_FLAG):
                        found.append((module, node.lineno, name))
                elif name == "update" and any(one.arg == PROFILE_FLAG for one in node.keywords):
                    found.append((module, node.lineno, "update"))
                elif name == "update" and any(
                        isinstance(arg, ast.Dict) and any(isinstance(k, ast.Constant) and k.value == PROFILE_FLAG
                                                          for k in arg.keys)
                        for arg in node.args):  # fmt: skip
                    found.append((module, node.lineno, "update"))
            if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    if isinstance(target, ast.Attribute) and target.attr == PROFILE_FLAG:
                        found.append((module, node.lineno, "attribute store"))
                    elif isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant) \
                            and target.slice.value == PROFILE_FLAG:  # fmt: skip
                        found.append((module, node.lineno, "subscript store"))
            if own and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name != PROFILE_CALL:
                if any(isinstance(one, ast.Global) and PROFILE_FLAG in one.names for one in ast.walk(node)):
                    found.append((module, node.lineno, "global in another function"))
        if own:
            for node in getattr(tree, "body", ()):
                if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)) and any(
                        isinstance(t, ast.Name) and t.id == PROFILE_FLAG
                        for t in (node.targets if isinstance(node, ast.Assign) else [node.target])):
                    stores_at_top += 1
                    if stores_at_top > 1 or not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
                                                 and node.value.value is False):
                        found.append((module, node.lineno, "module-level store"))
    return found


#: The maker whose methods may write the memory suffix, and its flag.
SUFFIX_MAKER = "LogWrapper"
SUFFIX_ATTR = "see_mem"
#: suffix_makers' forms, every one it writes (the stamp's ``forms``, core.census).
SUFFIX_MAKER_FORMS = ("seeMem", "seeMem: the memory flag", "partial", "subclass", "handed on", "see_mem store")
#: Where a reference to the maker makes no Logger: a type test's argument, an annotation.
_TYPE_TESTS = ("isinstance", "issubclass")


def suffix_makers(trees: Iterable[tuple[Module, ast.AST]]) -> list[tuple[Module, int, str]]:
    """The census of every form that may make a Logger writing the memory suffix, over *trees* by file and line (the
    auditor's R506; the premise (b) rests on it: every such LogWrapper is made in code the map reads).  By spelling,
    the maker's name or an alias it is imported or bound under: a call handing seeMem (by keyword or as the 5th
    positional) anything but a false constant ("seeMem"); functools.partial of it ("partial"); a class deriving from it
    ("subclass"); a reference handed on otherwise -- an argument, a container, a return -- ("handed on"); a store to
    ``see_mem`` by attribute, setattr or a subscript keyed by it ("see_mem store").  A type test's argument and an
    annotation make no Logger; the maker's own class keeps its flag (its ``__init__``'s store is not counted).  A
    call handing seeMem the memory flag itself (make_logger's, in :data:`PROFILE_MODULE`) is "seeMem: the memory
    flag": the premise P governs it (:func:`memory_profile_turns`)."""
    found: list[tuple[Module, int, str]] = []
    for module, tree in trees:
        names = {SUFFIX_MAKER}
        own = {id(one) for node in ast.walk(tree) if isinstance(node, ast.ClassDef) and node.name == SUFFIX_MAKER
               for one in ast.walk(node)}  # fmt: skip
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                names.update(one.asname for one in node.names if one.name == SUFFIX_MAKER and one.asname)
            elif isinstance(node, ast.Assign) and _spells(node.value, names):
                names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        placed: set[int] = set()  # the references read where they stand
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                callee = _spelled(node.func)
                if _spells(node.func, names):
                    placed.add(id(node.func))
                    handed = [one.value for one in node.keywords if one.arg == "seeMem"] + node.args[4:5]
                    if any(one.arg is None for one in node.keywords) or any(
                            isinstance(one, ast.Starred) for one in node.args):  # fmt: skip
                        handed.append(ast.Name("spread"))
                    if any(not (isinstance(one, ast.Constant) and not one.value) for one in handed):
                        flag = module.path.endswith(PROFILE_MODULE) and all(
                            isinstance(one, ast.Name) and one.id == PROFILE_FLAG for one in handed)  # fmt: skip
                        found.append((module, node.lineno, "seeMem: the memory flag" if flag else "seeMem"))
                elif callee == "partial" and node.args and _spells(node.args[0], names):
                    placed.add(id(node.args[0]))
                    found.append((module, node.lineno, "partial"))
                elif callee in _TYPE_TESTS:
                    placed.update(id(one) for one in ast.walk(node) if _spells(one, names))
                elif callee == "setattr" and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) \
                        and node.args[1].value == SUFFIX_ATTR:
                    found.append((module, node.lineno, "see_mem store"))
            elif isinstance(node, ast.ClassDef):
                for base in node.bases:
                    if _spells(base, names):
                        placed.add(id(base))
                        found.append((module, node.lineno, "subclass"))
            elif isinstance(node, (ast.arg, ast.AnnAssign, ast.FunctionDef, ast.AsyncFunctionDef)):
                for held in (getattr(node, "annotation", None), getattr(node, "returns", None)):
                    if held is not None:
                        placed.update(id(one) for one in ast.walk(held))
            elif isinstance(node, ast.Assign):
                if _spells(node.value, names):
                    placed.add(id(node.value))  # an alias: its calls are read by the alias's name
                for target in node.targets if id(node) not in own else ():
                    if isinstance(target, ast.Attribute) and target.attr == SUFFIX_ATTR or (
                            isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant)
                            and target.slice.value == SUFFIX_ATTR):  # fmt: skip
                        found.append((module, node.lineno, "see_mem store"))
            elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Attribute) \
                    and node.target.attr == SUFFIX_ATTR and id(node) not in own:
                found.append((module, node.lineno, "see_mem store"))
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
        for node in ast.walk(tree):
            loaded = isinstance(node, ast.Call) or isinstance(getattr(node, "ctx", None), ast.Load)
            if isinstance(node, ast.expr) and _spells(node, names) and loaded and id(node) not in placed:
                found.append((module, node.lineno, "handed on"))
    return found


def _spelled(x: ast.AST) -> Optional[str]:
    """A name as written: a Name's id, an Attribute's attr, a constant-name getattr's name -- ``getattr(X, "c")`` reads
    as ``X.c`` wherever a census matches spellings (the auditor's R549)."""
    if isinstance(x, ast.Attribute):
        return x.attr
    if isinstance(x, ast.Name):
        return x.id
    return getattr_name(x)


def getattr_name(x: ast.AST) -> Optional[str]:
    """The name of ``getattr(X, "c")`` -- a getattr by a str constant --, else None."""
    if isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == "getattr" and len(x.args) >= 2 \
            and isinstance(x.args[1], ast.Constant) and isinstance(x.args[1].value, str):  # fmt: skip
        return x.args[1].value
    return None


def _spells(x: ast.AST, names: Collection[str]) -> bool:
    """Whether *x* is a load of one of *names*: bare, as an attribute (``LogWrapper.LogWrapper``) or by a constant-name
    getattr (``getattr(lw, "LogWrapper")``)."""
    return isinstance(x, (ast.Name, ast.Attribute, ast.Call)) and _spelled(x) in names


def counts(found: Sequence[L.Logger]) -> dict[str, int]:
    """What the build log says of the Loggers: by kind; a wrapper's wraps empty / one / several and stand-ins by their
    reason; prefixes not read by reason; names unknown (logger_names) by kind."""
    said: dict[str, int] = {}

    def add(key: str) -> None:
        said[key] = said.get(key, 0) + 1

    loggers = L.by_key(found)
    for one in found:
        add(f"kind {one.kind}")
        if one.why("name") == "through wraps":
            size = "0" if not one.wraps else ("1" if len(one.wraps) == 1 else "several")
            add(f"{one.kind} wraps {size}" + (f" stand-in {one.why('wraps')}" if one.why("wraps") else ""))
        if one.why("prefix"):
            add(f"{one.kind} prefix {one.why('prefix')}")
        if L.logger_names(one.key, loggers) is None:
            add(f"{one.kind} names unknown")
    return dict(sorted(said.items()))


def _names_module(handed: Sequence[ast.expr]) -> bool:
    """Whether a dict display among *handed* (exec's globals or locals) names ``__name__``."""
    return any(isinstance(key, ast.Constant) and key.value == "__name__"
               for one in handed if isinstance(one, ast.Dict) for key in one.keys)  # fmt: skip


def loaded_elsewhere(corpus_loads: Sequence[object], past_loads: Sequence[object], corpus: Iterable[str],
                     wsgi: Iterable[str]) -> set[str]:  # fmt: skip
    """The corpus files whose ``__name__`` is not their import name, ``__main__`` or ``__mp_main__``: every one where
    the census finds a chosen-name load in the corpus or in a file it walks past (pandacommon's: library code that
    runs in the services; the file it loads is not read, R501), else the WSGI scripts mod_wsgi loads (R497)."""
    return set(corpus) if corpus_loads or past_loads else set(wsgi)


#: The logger methods a value is handed to as a by-name consumer (panda.persisted.VALUE_CONSUMERS' logger part).
LOGGER_METHODS = frozenset({"debug", "info", "warning", "error", "exception", "critical"})


class LoggerConsumers:
    """Whether a logger-named call consumes what it is handed (the persisted_by wiring, R1088 4 / R1093 1): a call
    ``x.m(v)`` with *m* in :data:`LOGGER_METHODS` only logs *v* where mypy types *x* as ``logging.Logger`` (a), or
    the logger census (:class:`WrapsWalk`) reaches from *x* only calls of ``logging.getLogger`` (b).  Anything else is
    not read as a consumer: panda-common's makers (PandaLogger.getLogger, setup_logger, LogWrapper, make_logger) are
    outside the corpus's trees and mypy's reach (a missing import), and the corpus's wrappers (MsgWrapper,
    create_tagged_logger's LogWrapper) keep the message in a buffer a later call reads back (keepMsg / dumpToString),
    LogWrapper's methods hand it to a hook too.  *counts*: by verdict, for the build log."""

    def __init__(self, walk: WrapsWalk, flow: FlowView, receivers: Callable[[Span], Any]) -> None:
        self.walk, self.flow, self.receivers = walk, flow, receivers
        self.counts: Counter = Counter()

    def __call__(self, module: Module, call: ast.Call) -> Optional[str]:
        """None where the call only logs what it is handed; else why it is not read so."""
        receiver = call.func.value if isinstance(call.func, ast.Attribute) else None
        if receiver is None:
            return self._no("a call on no receiver")
        answer = self.receivers(span_of(module, receiver))
        if isinstance(answer, tuple) and answer and all(getattr(one, "fqname", None) == "logging.Logger"
                                                        for one in answer):  # fmt: skip
            self.counts["consumed: mypy's logging.Logger"] += 1
            return None
        reached = self.walk.of(span_of(module, receiver))
        if reached.reasons:
            return self._no(f"its logger not read ({reached.reasons[0]})")
        if not reached.makers:
            return self._no("no logger construction reached")
        for site in reached.makers:
            try:
                x = self.flow.expr_of(site.span)
            except ViewError:
                return self._no("a maker the view does not hold")
            kind = maker_kind(x) if isinstance(x, E.Call) else None
            if kind != KIND_STDLIB:
                return self._no(f"a {kind or 'maker'} logger (not logging's own)")
        self.counts["consumed: the logger census, logging.getLogger"] += 1
        return None

    def _no(self, why: str) -> str:
        self.counts[f"not a consumer: {why.split(' (')[0]}"] += 1
        return why
