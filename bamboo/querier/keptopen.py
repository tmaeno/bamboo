"""The print that says that a call which may end the transaction ended none (design 3.15.152).

A call between a write and its commit may roll the write back, there or deeper.  Where it ran, the write is held only by a
line that no run prints unless the call left the transaction as it was::

    done = self.record_period(job)
    if done is True:
        log.debug("recorded")

**In the def that calls** (:meth:`KeptOpen.of`): the statement binds one name to what the call returns, and no run comes to
it twice.  The print stands in the arm of ``<name> is True``, where nothing else can have bound the name.  ``if <name>:``
is not taken: a value that is not read may be true.

**In the def called** (:meth:`KeptOpen._keeps`): it returns the constants ``True``, ``False`` and ``None`` alone, and of each
statement that ends the transaction, or may by a call, one of these holds:

- no way leads from it to a ``return True``, once it ran or where it raised;
- it stands in an arm that a constant handed over shuts (``use_commit=False``);
- it binds one name to what its one call returns, every way on from it to a ``return True`` passes an ``if not <name>:`` whose
  body leads to none, and the same holds of the def it calls in turn.  One that comes back to a def above is not read.

What a ``finally`` holds runs after a ``return`` too, so an end there is taken for one that may stand."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.keys import DefKey, SiteKey, Span, StmtKey
from bamboo.codemap.core.view import ViewError
from bamboo.querier.path import leads, premises_of
from bamboo.querier.place import PremisePair

if TYPE_CHECKING:
    from bamboo.querier.pinviews import PinViews


@dataclass(frozen=True)
class Kept:
    """The print *site* that a run comes to only where the call ended no transaction, and what that *rests* on."""

    site: SiteKey
    rests: tuple[PremisePair, ...]


@dataclass(frozen=True)
class Ending:
    """The one call of a statement that may end the transaction, at *site*, with the one def it runs (*to*, a
    callsites.Target), and the *names* of the rules that closed the calls of the statement."""

    site: SiteKey
    to: Any
    names: frozenset[str]


def parts_of(test: Any) -> tuple[Any, ...]:
    """What must hold together for the expression *test* to hold."""
    return tuple(test.values) if isinstance(test, E.BoolOp) and test.op == "And" else (test,)


def ending_at(pin: PinViews, def_: DefKey, stmt: StmtKey) -> Optional[Ending]:
    """The one call at *stmt* of *def_* that may end the transaction; None for another number of them, for one that may run
    two defs, or where the target of a call there is not known.  One def that it runs for each of several classes of
    ``self`` is one."""
    found, names = dict[Any, Any](), set()
    for each in pin.sites.calls_from(def_):
        if pin.flow.statement_of(each.site.span) != stmt:
            continue
        for outcome in each.outcomes:
            if outcome.open:
                return None
            names |= {outcome.closed.name} if outcome.closed is not None else set()
            found |= {(each.site, to.def_, to.mode, to.via): to for to in outcome.targets if not pin.ends_none(to.def_)}
    if len(found) != 1:
        return None
    (((site, *_way), to),) = found.items()
    return Ending(site, to, frozenset(names))


def truth_of(pin: PinViews, def_: DefKey, test: Span, args: Mapping[str, Any]) -> Optional[bool]:
    """What a *test* of *def_* says of what a call hands it by *args*: of a parameter that nothing binds again, whether it
    is None, or true; None where not known."""
    flow = pin.flow
    said = flow.expr_of(test)
    asked = said.left if isinstance(said, E.Compare) and said.ops in (("IsNot",), ("Is",)) else said
    if not isinstance(asked, E.Name) or {one.stmt for one in asked.bindings} != {flow.index.records[def_].span}:
        return None
    arg = args.get(asked.id)
    if arg is None or arg.expr is None or arg.how not in ("filled", "default"):
        return None
    held = flow.expr_of(arg.expr)
    if not isinstance(held, (E.Constant, E.Container)):
        return None
    none = isinstance(held, E.Constant) and held.value is None
    if isinstance(said, E.Compare):
        to = said.comparators[0]
        return (none == (said.ops == ("Is",))) if isinstance(to, E.Constant) and to.value is None else None
    return bool(held.value) if isinstance(held, E.Constant) else None  # an empty display is false: not read


class KeptOpen:
    """See the module docstring; one per pin."""

    def __init__(self, pin: PinViews) -> None:
        self.pin = pin

    def of(self, def_: DefKey, stmt: StmtKey, prints: Sequence[tuple[SiteKey, StmtKey]]) -> Optional[Kept]:
        """The first of *prints*, sites of *def_* with their statements, that says that the call at *stmt* ended no
        transaction; None where none does."""
        try:
            return self._of(def_, stmt, prints)
        except ViewError:  # a call or a value that the views do not place
            return None

    def _of(self, def_: DefKey, stmt: StmtKey, prints: Sequence[tuple[SiteKey, StmtKey]]) -> Optional[Kept]:
        flow, call = self.pin.flow, ending_at(self.pin, def_, stmt)
        if call is None or leads(flow, stmt, stmt, None):
            return None
        for site, at in prints:
            if any(arm.kind == "if-body" and arm.test is not None and any(
                    self._is_true(part, def_, call) for part in parts_of(flow.expr_of(arm.test)))
                    for arm in flow.arms_of(at)):  # fmt: skip
                names = self._keeps(call, (def_,))
                return Kept(site, premises_of(names)) if names is not None else None
        return None

    def _is_true(self, part: Any, def_: DefKey, call: Ending) -> bool:
        """Whether *part* is ``<name> is True`` of the name that holds what *call* returned."""
        to = part.comparators[0] if isinstance(part, E.Compare) and part.ops == ("Is",) else None
        return isinstance(to, E.Constant) and to.value is True and self._holds(part.left, call)

    def _holds(self, name: Any, call: Ending) -> bool:
        """Whether *name* holds what *call* returned, and can hold nothing else."""
        bindings = name.bindings if isinstance(name, E.Name) else ()
        return bool(bindings) and all(self.pin.flow.value_of(one) == call.site.span for one in bindings)

    def _keeps(self, call: Ending, above: tuple[DefKey, ...]) -> Optional[frozenset[str]]:
        """The names of the rules by which every run of the def of *call* that returns ``True`` has ended no transaction;
        None where that is not shown.  *above*: the defs that called it."""
        flow, path, def_ = self.pin.flow, self.pin.path, call.to.def_
        if def_ in above or call.to.mode != "inline" or getattr(flow.node_of(def_), "decorator_list", ()):
            return None
        commits, rollbacks = self.pin.ends_of(def_)
        below = self.pin.may_end_of(def_)
        trues = self._trues(def_)
        if commits is None or below is None or trues is None:
            return None
        args, names = flow.arguments_at(call.site, def_, call.to.via), call.names
        for end in dict.fromkeys((*commits, *rollbacks, *below)):
            arms = flow.arms_of(end)
            if any(arm.kind in ("if-body", "if-else") and arm.test is not None and truth_of(
                    self.pin, def_, arm.test, args) is (arm.kind == "if-else") for arm in arms):  # fmt: skip
                continue
            if any(arm.kind == "finally" for arm in arms):
                return None
            after = [one for one in trues if path.comes(end, one)]
            if not after:
                continue
            under = ending_at(self.pin, def_, end) if end not in (*commits, *rollbacks) else None
            if under is None or not all(self._only_if_true(def_, end, under, one) for one in after):
                return None
            more = self._keeps(under, (*above, def_))
            if more is None:
                return None
            names |= more
        return names

    def _trues(self, def_: DefKey) -> Optional[list[StmtKey]]:
        """The ``return True`` of *def_*; None where it may return what is not ``True``, ``False`` or ``None`` as written."""
        trues = []
        for one in self.pin.flow.returns_of(def_):
            held = self.pin.flow.expr_of(one.value) if one.value is not None else None
            if held is not None and not (isinstance(held, E.Constant) and (held.value is None or isinstance(held.value, bool))):
                return None
            if held is not None and held.value is True:
                trues.append(one.at)
        return trues

    def _only_if_true(self, def_: DefKey, end: StmtKey, call: Ending, to: StmtKey) -> bool:
        """Whether a run that came to *end*, the statement of *call*, comes on to *to* only where the call returned what is
        true: it did not raise, and every way passes an ``if not <what it returned>:`` whose body does not lead there."""
        flow, path = self.pin.flow, self.pin.path
        if path.comes_raised(end, to):
            return False
        bodies: dict[StmtKey, StmtKey] = {}  # each such test, with its body's first statement
        for one in flow.stmts_of(def_):
            arm = next(iter(reversed(flow.arms_of(one.key))), None)
            if arm is None or arm.kind != "if-body" or arm.test is None or arm.key.stmt in bodies:
                continue
            test = flow.expr_of(arm.test)
            if isinstance(test, E.UnaryOp) and test.op == "Not" and self._holds(test.operand, call):
                bodies[arm.key.stmt] = one.key
        return any(first != to and not path.comes(first, to) and flow.must_pass([test], to=to, start=end)
                   for test, first in bodies.items())  # fmt: skip
