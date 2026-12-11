"""ENTRY, increment (ii): the routes of calls into a def -- composed from the map's views alone.

The querier's design draft 3.10, B.8 ENTRY, Out ``routes(def)`` (tmaeno 2026-12-09, increment (ii) Q-B), as
increment (ii)'s design builds it (querier-inc2-design.md draft 3, a32aa575; no port of today's querier, so no reader
of it switches to this module: it is checked by its tests, level 1 against every RunCall record, and the unseen
question).

Since the switch onto the map's shared parts (querier-shared-parts-switch.draft2.md; the map's design draft 3,
x13_cx/p225/design.md, 2.1 and 2.3), the rules are the map's, read here, not written:

- A route starts at a call into the def (2.1 :meth:`~bamboo.codemap.core.view.Sites.callers_of`: a call-kind site
  that is no send, or a launch, the handed site whose target has rule ``python:launched``, tmaeno's (A)) and goes
  on outward while the caller hands the def one of its own parameters unchanged -- a forwarder -- so that the
  route's outermost call is where the values are written down, or where the caller's own callers are unknown
  (2.3 :func:`~bamboo.codemap.core.view.routes`, today's ``Calls.routes`` / ``hands_on`` with whole parameters).
- Capped by the map's ``route_hops()``: a tuning constant, the one exception to B.15 (tmaeno, increment (ii) Q-A),
  kept to match ``Waker.routes``, which today's ``Calls.routes`` builds with the same cap.  Read, never written here.
- No cycle cut while the cap stands (design section 3): today's routes follow a recursion of forwarders round to the
  cap (65 of lps's RunCall chains), and a visited set would change them.  The cut comes with the cap's removal.
- ``open`` keeps the open outcomes beside the placed ones at each caller's site (a call placed at the def and open
  beside it).  Not compared in (ii); Waker reads them at step 10.

ENTRY keeps the record's shape, :class:`Chain`, and its spelling, :meth:`Entry.spell`.

Callees: 2.1's ``callers_of`` and 2.3's ``routes`` (:mod:`bamboo.codemap.core.view`), 2.3's ``calls_from``, and
the map's stand-in ``route_hops``.  No source is read here (B.15 rule 6).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from bamboo.codemap.core.keys import DefKey
from bamboo.codemap.core.view import Caller, FlowView, Route, Sites, routes
from bamboo.codemap.panda.view import route_hops

#: arguments_at's how for a parameter the call leaves to its default, and for one a spread leaves unsaid
ARG_DEFAULT = "default"
ARG_UNKNOWN = "unknown"
#: expr_facts' kinds (core's PointStandIns' Facts, today's strings)
KIND_CONSTANT = "constant"
KIND_NAME = "name"
#: value_of's stop for a parameter's own binding
STOP_PARAMETER = "parameter"
#: The site kind of a call (spec 2.1): a route is made of calls, not of a def handed as a value, a decorator or an
#: implicit dunder -- but for a launch, whose step is spelled by its construction's call
SITE_CALL = "call"


@dataclass(frozen=True)
class Chain:
    """One route of calls into a def (B.8's Chain with no entry): *calls* the call into the def first, then outward,
    each a 2.1 :class:`~bamboo.codemap.core.view.Caller`; *spelled* each as ``file:line`` (:meth:`Entry.spell`);
    *open* the open outcomes beside the placed ones at those calls."""

    calls: tuple[Caller, ...]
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


class Entry:
    """ENTRY's ``routes`` over the map's views (*view*: core's 8.3 / 11.3 views; *sites*: 2.3's Sites).  It reads no
    stand-in: since 7.6a2's commit 4 ORIGIN reads core's PointStandIns through its Handed (one per view)."""

    def __init__(self, view: FlowView, sites: Sites) -> None:
        self.view = view
        self.sites = sites

    # --- B.8 Out ---------------------------------------------------------------------------------------------

    def routes(self, def_: DefKey) -> list[Chain]:
        """Every route of calls into *def_* (draft 3.10 B.8, design section 3): 2.3's, as Chains."""
        return [
            self._chain(route)
            for route in routes(self.view, self.sites, def_, hops=route_hops())
        ]

    def _chain(self, route: Route) -> Chain:
        """*route* as the record's Chain: each call spelled, and the open outcomes of each, innermost first."""
        return Chain(
            route.calls,
            tuple(self.spell(one.site) for one in route.calls),
            tuple(outcome for one in route.calls for outcome in one.open),
        )

    def spell(self, site: Any) -> str:
        """A step of a route as ``file:line``, RunCall.chain's spelling: the call's file and first line.  A launch's
        step (a handed site: 2.1 keeps no other) is its construction's, where v0.23 places the launch's call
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
