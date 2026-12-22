"""Which attribute of its method's own object a print writes through, and where that attribute is stored (R1789 3; the
querier's ask on design_forward d3).

``updateTask_JEDI`` prints through ``tmp_log = self.create_tagged_logger(..)``, which gives
``LogWrapper(self._log_stream, ..)``; what it calls on ``self`` prints through the same ``self._log_stream``.  Which
logger that is, ten names or five, does not matter to a reader who asks whether the two go to one file: they are one
object's.

A print is held where its receiver is, on every way that reaches it,

- ``<self>.<attr>``, *self* the first parameter of its method, which the method binds nowhere else;
- a wrapper made on such a one (LogWrapper, MsgWrapper, make_logger: a print through it is the wrapped one's);
- what a method called on ``<self>`` gives, placed whole on methods of the corpus: the attribute is of the same object;

always of the one attribute.  And the attribute is **stored once**: over every class an object of the method's class may
be, and the classes above each, one plain ``<self>.<attr> = v``, with no store the instance-stores census marks
(core.instancestores).  Two prints with one store, in methods run on one object, write through one logger.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Optional

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.flowview import FlowView, ViewError
from bamboo.codemap.core.keys import DefKey, SiteKey, Span
from bamboo.codemap.core.view import Sites
from bamboo.codemap.panda import loggers as L
from bamboo.codemap.panda.loggerbuild import WrapsWalk, maker_kind

#: The makers whose logger is the one they are handed, and the keyword it goes by.
_WRAPPERS = {"LogWrapper": "log", "MsgWrapper": "logger", "make_logger": "logger"}
_DEPTH = 6
#: A way on which there is no logger: nothing is printed through None.
_NOTHING = ""


@dataclass(frozen=True)
class Held:
    """The prints that write through *attribute* of their method's own object, whose one store gives it the value at
    *store*."""

    attribute: str
    store: Span
    prints: tuple[SiteKey, ...]


class HeldReading:
    """The reading over one build's views.  *walk*: the walk backward, whose stores and instance-stores census it reads;
    *every*: every class an object of a class may be, with the classes above each."""

    def __init__(self, flow: FlowView, sites: Sites, walk: WrapsWalk,
                 every: Callable[[DefKey], Collection[DefKey]]) -> None:  # fmt: skip
        self.flow, self.walk, self.every = flow, walk, every
        self._calls = {one.site.span: one for scope in sites.scopes() for one in sites.calls_from(scope)}
        self._own: dict[DefKey, Optional[str]] = {}
        self._stores: dict[tuple[DefKey, str], Optional[Span]] = {}

    def of(self, prints: Iterable[SiteKey]) -> tuple[Held, ...]:
        """The calls *prints* by the store they write through; one that is not held is left out."""
        found: dict[tuple[str, Span], dict[SiteKey, None]] = {}
        for site in dict.fromkeys(prints):
            method, receiver = self._around(site.span), self._receiver(site.span)
            if receiver is None or method is None:
                continue
            attribute = self._attribute(receiver, method, 0, frozenset())
            store = self._store(self.flow.index.records[method].cls, attribute) if attribute else None
            if attribute and store is not None:
                found.setdefault((attribute, store), {})[site] = None
        return tuple(Held(attribute, store, tuple(some)) for (attribute, store), some in found.items())

    def _receiver(self, call: Span) -> Optional[Span]:
        try:
            x = self.flow.expr_of(call)
        except ViewError:
            return None
        return x.func.value.span if isinstance(x, E.Call) and isinstance(x.func, E.Attribute) else None

    def _around(self, span: Span) -> Optional[DefKey]:
        try:
            method = self.flow.function_of(self.flow.statement_of(span))
        except ViewError:
            return None
        return method if method is not None and self._first(method) is not None else None

    def _first(self, method: DefKey) -> Optional[str]:
        """The name *method* has its own object by; None for a function, a staticmethod or a classmethod, and where the
        method binds the name again."""
        if method not in self._own:
            self._own[method] = self._read_first(method)
        return self._own[method]

    def _read_first(self, method: DefKey) -> Optional[str]:
        record = self.flow.index.records.get(method)
        if record is None or record.kind != "function":
            return None
        node: Any = self.flow.node_of(method)
        params = self.flow.params_of(method)
        named = {getattr(one, "id", getattr(one, "attr", "")) for one in node.decorator_list}
        if not params or not params[0].kind.startswith("positional") or named & {"staticmethod", "classmethod"}:
            return None
        bound = [one for one in self.flow.bindings_of(method) if one.binding.name == params[0].name]
        return params[0].name if len(bound) == 1 else None

    def _is_own(self, x: object, method: DefKey) -> bool:
        return isinstance(x, E.Name) and x.id == self._first(method) and x.span is not None and (
            self.flow.name_stop(x.span) is None and len(x.bindings) == 1)  # fmt: skip

    def _attribute(self, span: Span, method: DefKey, depth: int, seen: frozenset[Span]) -> Optional[str]:
        """The attribute of *method*'s own object the value at *span* is, wrapped or not; :data:`_NOTHING` for None."""
        if span in seen or depth > _DEPTH or self._first(method) is None:
            return None
        try:
            x = self.flow.expr_of(span)
        except ViewError:
            return None
        seen = seen | {span}
        if isinstance(x, E.Constant) and x.value is None:
            return _NOTHING
        if isinstance(x, E.Attribute):
            return x.attr if self._is_own(x.value, method) else None
        if isinstance(x, E.Name):
            if self.flow.name_stop(span) is not None or not x.bindings:
                return None
            values = [self.flow.value_of(one) for one in x.bindings]
            return _one(self._attribute(one, method, depth, seen) if isinstance(one, Span) else None for one in values)
        if isinstance(x, (E.BoolOp, E.IfExp)):
            sides = x.values if isinstance(x, E.BoolOp) else (x.body, x.orelse)
            return _one(self._attribute(one.span, method, depth, seen) if one.span is not None else None
                        for one in sides)  # fmt: skip
        if not isinstance(x, E.Call):
            return None
        kind = maker_kind(x)
        if kind in _WRAPPERS:
            handed = _handed(x, kind)
            return self._attribute(handed, method, depth, seen) if handed is not None else None
        return self._given(x, span, method, depth)

    def _given(self, call: E.Call, span: Span, method: DefKey, depth: int) -> Optional[str]:
        """What a method called on *method*'s own object gives, in its own terms: the object is the same."""
        site = self._calls.get(span)
        if not isinstance(call.func, E.Attribute) or not self._is_own(call.func.value, method) or site is None:
            return None
        if not site.outcomes or any(one.open or not one.targets for one in site.outcomes):
            return None
        said: list[Optional[str]] = []
        for def_ in {target.def_ for outcome in site.outcomes for target in outcome.targets}:
            node: Any = self.flow.node_of(def_)
            if self._first(def_) is None or node.decorator_list:
                return None
            said += [self._attribute(one.value, def_, depth + 1, frozenset()) for one in self.flow.returns_of(def_)
                     if one.value is not None]  # fmt: skip
        return _one(said)

    def _store(self, cls: Optional[DefKey], attribute: str) -> Optional[Span]:
        """The value at the one store of *attribute* over every class an object of *cls* may be."""
        if cls is None:
            return None
        if (cls, attribute) not in self._stores:
            every = self.every(cls)
            stores = [one for key in every for one in self.walk._stores(key, attribute)]
            sure = len(stores) == 1 and self.walk.instances.why(every, attribute) is None
            self._stores[cls, attribute] = stores[0] if sure else None
        return self._stores[cls, attribute]


def _handed(call: E.Call, kind: str) -> Optional[Span]:
    facts = L.MAKERS[kind]
    spread = any(isinstance(one, E.Other) for one in call.args) or any(one.arg is None for one in call.keywords)
    if spread or facts.logger is None:
        return None
    given: Sequence[Any] = call.args[facts.logger : facts.logger + 1] or [
        one.value for one in call.keywords if one.arg == _WRAPPERS[kind]]  # fmt: skip
    return given[0].span if given else None


def _one(said: Iterable[Optional[str]]) -> Optional[str]:
    """The one attribute every way says, those with no logger apart."""
    every = set(said)
    named = every - {_NOTHING}
    return next(iter(named)) if len(named) == 1 else _NOTHING if every == {_NOTHING} else None
