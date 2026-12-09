"""ENTRY, increment (ii): the routes of calls into a def -- composed from the map's views alone.

The querier's design draft 3.10, B.8 ENTRY, Out ``routes(def)`` (tmaeno 2026-12-09, increment (ii) Q-B), as
increment (ii)'s design builds it (querier-inc2-design.md draft 3, a32aa575; no port of today's querier, so no reader
of it switches to this module: it is checked by its tests, level 1 against every RunCall record, and the unseen
question):

- A route starts at a call placed at the def (2.3 ``callers``: a call that is no send, or a launch, the handed site
  whose target has rule ``python:launched``, tmaeno's (A)) and goes on outward while the caller hands the def one
  of its own parameters unchanged -- a forwarder -- so that the route's outermost call is where the values are
  written down, or where the caller's own callers are unknown.  The rule is today's ``Calls.routes`` / ``hands_on``
  (``codemap/core/calls.py``): a parameter the call fills holds a bare name of the caller's own parameters, and the
  caller binds that parameter nowhere again (``bindings_of``: any binding of the name but the parameter's own, a
  ``del`` among them).
- Capped by the map's ``route_hops()``: a tuning constant, the one exception to B.15 (tmaeno, increment (ii) Q-A),
  kept to match ``Waker.routes``, which today's ``Calls.routes`` builds with the same cap.  Read, never written here.
- No cycle cut while the cap stands (design section 3): today's routes follow a recursion of forwarders round to the
  cap (65 of lps's RunCall chains), and a visited set would change them.  The cut comes with the cap's removal.
- ``open`` keeps the open outcomes beside the placed ones at each caller's site (a call placed at the def and open
  beside it).  Not compared in (ii); Waker reads them at step 10.

Callees: 2.3's ``callers`` (:class:`~bamboo.codemap.core.view.Sites`), 8.3's ``bindings_of``, 11.3's ``params_of``,
``arguments_at`` and ``value_of``, and the map's stand-ins ``expr_facts`` and ``route_hops``.  No source is read
here (B.15 rule 6).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Optional

from bamboo.codemap.core.keys import DefKey
from bamboo.codemap.core.view import FlowView, Sites, ValueStop
from bamboo.codemap.panda.view import ValueStandIns, route_hops

#: arguments_at's how for a parameter the call leaves to its default, and for one a spread leaves unsaid
ARG_DEFAULT = "default"
ARG_UNKNOWN = "unknown"
#: expr_facts' kinds
KIND_CONSTANT = "constant"
KIND_NAME = "name"
#: value_of's stop for a parameter's own binding
STOP_PARAMETER = "parameter"
#: The site kind of a call (spec 2.1): a route is made of calls, not of a def handed as a value, a decorator or an
#: implicit dunder -- but for a launch (RULE_LAUNCHED)
SITE_CALL = "call"
#: The target mode of a send (spec 2.4): it hands the handler a request, not the call's arguments, and today's routes
#: follow calls, not sends
MODE_REQUEST = "request"
#: The rule of a launch's handed site (spec 2.2, tmaeno's (A)): ``Thread`` / ``Process`` / a class starting its target
#: called as ``target(*args, **kwargs)``, today's ``Calls.launched``, which ``Calls.callers`` draws in
RULE_LAUNCHED = "python:launched"


@dataclass(frozen=True)
class Chain:
    """One route of calls into a def (B.8's Chain with no entry): *calls* the call into the def first, then outward;
    *spelled* each as ``file:line`` (:meth:`Entry.spell`); *open* the open outcomes beside the placed ones at those
    calls."""

    calls: tuple[Any, ...]
    spelled: tuple[str, ...]
    open: tuple[Any, ...] = ()


def spell(site: Any) -> str:
    """A CallSite as ``file:line``: its module's path and its span's first line."""
    span = site.site.span
    return f"{span.module.path}:{span.line}"


def _holds(outer: Any, inner: Any) -> bool:
    """Whether the Span *outer* holds the Span *inner*."""
    return (
        outer.module == inner.module
        and (outer.line, outer.col) <= (inner.line, inner.col)
        and (inner.end_line, inner.end_col) <= (outer.end_line, outer.end_col)
    )


def stop_kind(value: Any) -> Optional[str]:
    """value_of's stop kind, or None for a value (a Span)."""
    return value.kind if isinstance(value, ValueStop) else None


class Entry:
    """ENTRY's ``routes`` over the map's views (*view*: core's 8.3 / 11.3 views; *sites*: 2.3's Sites; *stand_in*:
    panda.view's stand-ins)."""

    def __init__(self, view: FlowView, sites: Sites, stand_in: ValueStandIns) -> None:
        self.view = view
        self.sites = sites
        self.stand_in = stand_in

    # --- B.8 Out ---------------------------------------------------------------------------------------------

    def routes(self, def_: DefKey) -> list[Chain]:
        """Every route of calls into *def_* (draft 3.10 B.8, design section 3)."""
        return self._routes(def_, 0, route_hops())

    def _routes(self, def_: DefKey, depth: int, hops: int) -> list[Chain]:
        found: list[Chain] = []
        for site, via, launched, opened in self._callers(def_):
            at = self.spell(site)
            if self.forwards(site, def_, via, launched) and depth + 1 < hops:
                outer = self._routes(site.scope, depth + 1, hops)
                if outer:
                    found.extend(
                        Chain(
                            (site, *one.calls), (at, *one.spelled), (*opened, *one.open)
                        )
                        for one in outer
                    )
                    continue
            found.append(Chain((site,), (at,), opened))
        return found

    def spell(self, site: Any) -> str:
        """A step of a route as ``file:line``, RunCall.chain's spelling: the call's file and first line.  A launch's
        step (a handed site: _callers keeps no other) is its construction's, where v0.23 places the launch's call
        ``target(*args, **kwargs)``: the innermost call-kind site of ``calls_from`` its scope whose span holds the
        handed site's (``Process(`` at JediMaster 154, not its ``target=`` at 155)."""
        if site.site.kind == SITE_CALL:
            return spell(site)
        span = site.site.span
        holding = [
            one
            for one in self.sites.calls_from(site.scope)
            if one.site.kind == SITE_CALL and _holds(one.site.span, span)
        ]
        if not holding:
            raise LookupError(f"no call holds the launch at {spell(site)}")
        return spell(
            max(holding, key=lambda one: (one.site.span.line, one.site.span.col))
        )

    def _callers(self, def_: DefKey) -> list[tuple[Any, str, bool, tuple[Any, ...]]]:
        """Each call placed at *def_* once, with how it read the callee (the first target's ``via``: one call reads its
        callee one way), whether it is a launch (the target's rule, which arguments_at is told: v0.23), and its open
        outcomes.  Calls (kind ``call``) that are no send (mode ``request``), and launches (a handed site whose target
        has rule ``python:launched``): today's ``Calls.callers``, which a route is made of.  The step keeps its
        CallSite, whose target at *def_* holds the launch's mode (today's Placed.thread)."""
        seen: dict[Any, tuple[Any, str, bool, tuple[Any, ...]]] = {}
        for site, _outcome, target in self.sites.callers(def_):
            launched = target.rule == RULE_LAUNCHED
            called = site.site.kind == SITE_CALL and target.mode != MODE_REQUEST
            if not (called or launched):
                continue
            if site.site not in seen:
                seen[site.site] = (
                    site,
                    target.via,
                    launched,
                    tuple(one for one in site.outcomes if one.open is not None),
                )
        return list(seen.values())

    # --- the forwarder rule (today's hands_on, whole parameters only) ----------------------------------------

    def forwards(
        self, site: Any, def_: DefKey, via: str, launched: bool = False
    ) -> bool:
        """Whether *site* (read *via* its target's reading, as a launch where *launched*) hands *def_* one of its own
        def's parameters unchanged."""
        caller = site.scope
        if not isinstance(caller, DefKey):
            return False
        own = self.params(caller)
        arguments = self.view.arguments_at(site.site, def_, via, launched=launched)
        for _name, arg in arguments.items():
            if arg.how in (ARG_DEFAULT, ARG_UNKNOWN) or arg.expr is None:
                continue
            facts = self.stand_in.expr_facts(arg.expr)
            if (
                facts.kind == KIND_NAME
                and facts.name in own
                and not self.rebinds(caller, facts.name)
            ):
                return True
        return False

    def arguments(self, site: Any, def_: DefKey) -> dict[str, Any]:
        """What the call *site* hands each parameter of *def_* (11.3 ``arguments_at``), read *via* the reading of its
        target at *def_*, and as a launch where that target is one (v0.23)."""
        via, launched = self._reading(site, def_)
        return self.view.arguments_at(site.site, def_, via, launched=launched)

    def _reading(self, site: Any, def_: DefKey) -> tuple[str, bool]:
        """*site*'s via and whether it is a launch, as _callers took it for *def_*."""
        return next(
            (
                (via, launched)
                for one, via, launched, _open in self._callers(def_)
                if one.site == site.site
            ),
            ("instance", False),
        )

    def params(self, def_: DefKey) -> set[str]:
        return {param.name for param in self.view.params_of(def_)}

    def again(self, def_: DefKey, name: str) -> list[Any]:
        """The bindings of *name* in *def_*'s own scope but the parameter's own (a ``del`` among them)."""
        return [
            ref.binding
            for ref in self._bindings(def_, name)
            if stop_kind(self.view.value_of(ref.binding)) != STOP_PARAMETER
        ]

    def rebinds(self, def_: DefKey, name: str) -> bool:
        """Today's ``_rebinds``: *def_* binds *name* again anywhere in its own scope, or deletes it."""
        return bool(self.again(def_, name))

    def _bindings(self, def_: DefKey, name: str) -> Iterable[Any]:
        return [ref for ref in self.view.bindings_of(def_) if ref.binding.name == name]
