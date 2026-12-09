"""ENTRY, increment (ii): the routes of calls into a def -- composed from the map's views alone.

The querier's design draft 3.10, B.8 ENTRY, Out ``routes(def)`` (tmaeno 2026-12-09, increment (ii) Q-B), as
increment (ii)'s design builds it (querier-inc2-design.md draft 3, a32aa575; no port of today's querier, so no reader
of it switches to this module: it is checked by its tests, level 1 against every RunCall record, and the unseen
question):

- A route starts at a call placed at the def (2.3 ``callers``) and goes on outward while the caller hands the def one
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
#: implicit dunder (today's Calls.callers lists calls only)
SITE_CALL = "call"
#: The target mode of a send (spec 2.4): it hands the handler a request, not the call's arguments, and today's routes
#: follow calls, not sends
MODE_REQUEST = "request"


@dataclass(frozen=True)
class Chain:
    """One route of calls into a def (B.8's Chain with no entry): *calls* the call into the def first, then outward;
    *open* the open outcomes beside the placed ones at those calls."""

    calls: tuple[Any, ...]
    open: tuple[Any, ...] = ()

    @property
    def spelled(self) -> tuple[str, ...]:
        """Each call as ``file:line`` (RunCall.chain's spelling: the module's path and the call's first line)."""
        return tuple(spell(site) for site in self.calls)


def spell(site: Any) -> str:
    """A CallSite as ``file:line``."""
    span = site.site.span
    return f"{span.module.path}:{span.line}"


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
        for site, via, opened in self._callers(def_):
            if self.forwards(site, def_, via) and depth + 1 < hops:
                outer = self._routes(site.scope, depth + 1, hops)
                if outer:
                    found.extend(
                        Chain((site, *one.calls), (*opened, *one.open)) for one in outer
                    )
                    continue
            found.append(Chain((site,), opened))
        return found

    def _callers(self, def_: DefKey) -> list[tuple[Any, str, tuple[Any, ...]]]:
        """Each call placed at *def_* once, with how it read the callee (the first target's ``via``: one call reads its
        callee one way) and its open outcomes.  Only calls (kind ``call``) and not sends (mode ``request``): today's
        ``Calls.callers``, which a route is made of."""
        seen: dict[Any, tuple[Any, str, tuple[Any, ...]]] = {}
        for site, _outcome, target in self.sites.callers(def_):
            if site.site.kind != SITE_CALL or target.mode == MODE_REQUEST:
                continue
            if site.site not in seen:
                seen[site.site] = (
                    site,
                    target.via,
                    tuple(one for one in site.outcomes if one.open is not None),
                )
        return list(seen.values())

    # --- the forwarder rule (today's hands_on, whole parameters only) ----------------------------------------

    def forwards(self, site: Any, def_: DefKey, via: str) -> bool:
        """Whether *site* (read *via* its target's reading) hands *def_* one of its own def's parameters unchanged."""
        caller = site.scope
        if not isinstance(caller, DefKey):
            return False
        own = self.params(caller)
        for _name, arg in self.view.arguments_at(site.site, def_, via).items():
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
        target at *def_*."""
        return self.view.arguments_at(site.site, def_, self._via(site, def_))

    def _via(self, site: Any, def_: DefKey) -> str:
        return next(
            (via for one, via, _open in self._callers(def_) if one.site == site.site),
            "instance",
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
