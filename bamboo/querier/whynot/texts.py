"""The texts a SELECT is sent with, for each way its def is called, and the values the map's own parts settle.

Reads the map through :class:`~bamboo.querier.pinviews.PinViews`.  A value is given only where it is whole: one that
hangs on a caller, a row or an unread piece is left out, and the condition it stands in is then left open.
"""

from __future__ import annotations

import ast
import functools
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, NamedTuple, Optional

from bamboo.codemap.core import expr as E
from bamboo.codemap.core import values as said_values
from bamboo.codemap.core.calls import Displayed
from bamboo.codemap.core.handed import UNSET
from bamboo.codemap.core.keys import DefKey, from_json
from bamboo.codemap.panda import settle
from bamboo.codemap.panda.bindfills import HOLE, BindFills
from bamboo.codemap.panda.bindvalues import BindConstants
from bamboo.codemap.panda.constvalues import UNRESOLVED, Constants
from bamboo.codemap.panda.inlists import InLists
from bamboo.codemap.panda.rundef import Corpus
from bamboo.codemap.panda.sqlruns import run_from_json

from .statement import NOW

#: How far a value handed over is followed from call to call.
MOST_CALLS = 6


class Clock(NamedTuple):
    """The time of the run and so many seconds."""

    seconds: float

    @property
    def day(self) -> float:
        return NOW + self.seconds / 86400


class Sent(NamedTuple):
    """One text on one way of being called.  *route* and *caller* are None where not every caller is known."""

    statement: Any
    route: Optional[tuple]
    caller: Optional[tuple[str, ...]]
    function: Any


class Texts:
    def __init__(self, pin: Any):
        fragment = pin.fragment
        self._fills = BindFills.of_fragment(fragment, pin.sites)
        calls = Corpus(pin.root).calls
        supplies = settle.Supplies(calls)
        self.lists = InLists(calls.types, pin.sites.index)
        view = self._fills.flow = settle.keyed_view(
            pin.sites.index,
            supplies,
            mapping_keys=self.lists.maps,
            keys_changed=self._fills._changed,
        )
        self.flow = view
        self._origin = pin.origin
        self._handed = pin.origin.handed
        self._reader = settle.bind_reader(
            view,
            supplies,
            pin.sites.callers_of,
            self.lists.spans,
            type(self._handed)(view),
            self._handed.points.display_element,
        )
        self._runs = {
            from_json(one["site"], "SiteKey"): one
            for one in map(_plain, fragment.statement_runs)
        }
        self._constants = BindConstants(self._fills)
        self._named = Constants(calls)
        self._ran: dict[tuple, list[Any]] = defaultdict(list)
        for site, statements in self._fills._statements.items():
            at = site.span.module.path, site.span.line
            for one in statements:
                self._ran[(at[0], at[1], one.op)].append(one)
        self._bound: dict[tuple, Optional[list]] = {}
        self._out: dict[tuple, bool] = {}
        self.sent = functools.lru_cache(maxsize=None)(self._sent)
        self._parts = functools.lru_cache(maxsize=None)(self._parts_of)
        self._run_at = functools.lru_cache(maxsize=None)(
            lambda site: run_from_json(self._runs[site])
        )

    # The texts

    def _sent(self, end: str, op: str = "select") -> list[Sent]:
        """The texts of a SELECT (or of another *op*), once for each way its def is called that can make them."""
        file, line = end.rsplit(":", 1)
        statements = self._ran.get((file, int(line), op))
        if not statements:
            return []
        at = self.flow.statement_of(statements[0].key.site.span)
        function = self.flow.function_of(at)
        if function is None:
            return [Sent(s, None, None, None) for s in statements]
        ways: list[tuple[Optional[tuple], Optional[tuple[str, ...]]]] = [
            (chain.calls, chain.spelled)
            for chain in self._origin.entry.routes(function)
            if not self._handed.rules_out(at, function, chain.calls)
        ]
        if not ways or not self._origin._callers_of(function).complete:
            ways.append((None, None))
        out = []
        for route, caller in ways:
            may = statements
            if route is not None:
                may = self._may_make(statements, function, route, caller)
            out += [Sent(s, route, caller or None, function) for s in may]
        return out

    def _parts_of(self, statement: Any) -> list[Any]:
        """The statements of the code that the text is put together in."""
        out: dict[Any, None] = {}
        for part in statement.text_spans:
            if part.span is not None:
                try:
                    out[self.flow.statement_of(part.span)] = None
                except Exception:  # a part outside every def the view holds
                    continue
        return list(out)

    def _ruled_out(self, at: Any, function: Any, route: tuple, caller: Any) -> bool:
        key = (at, caller)
        if key not in self._out:
            self._out[key] = self._handed.rules_out(at, function, route)
        return self._out[key]

    def _may_make(
        self, statements: Sequence[Any], function: Any, route: tuple, caller: Any
    ) -> list[Any]:
        """The texts the route can make: no part of one is ruled out, and none lacks a part added by ``+=`` that
        surely runs."""
        points = self._handed.points
        held = self._handed.binding_env(function, route)
        beginnings: dict[Any, set[Any]] = defaultdict(set)
        for one in statements:
            parts = self._parts(one)
            if parts:
                beginnings[parts[0]] |= set(parts)
        own = {
            p
            for parts in beginnings.values()
            for p in parts
            if self.flow.function_of(p) == function
        }
        dead = {p for p in own if self._ruled_out(p, function, route, caller)}
        sure = set()
        for part in own:
            if not isinstance(self.flow._stmt(part), ast.AugAssign):
                continue
            guards = points.guards(part, function)
            # in a loop or a try it is not sure to run
            if (
                guards
                and len(self.flow.arms_of(part)) == len(guards)
                and all(
                    points._truth(self.flow.expr_of(g.test), held) is g.runs_on
                    for g in guards
                )
            ):
                sure.add(part)
        out = []
        for one in statements:
            parts = self._parts(one)
            mine = set(parts)
            lacks = parts and (sure & beginnings[parts[0]]) - mine
            if not mine & dead and not lacks:
                out.append(one)
        return out

    # The values

    def known(self, sent: Iterable[Sent], text: str) -> dict[str, Any]:
        """bind -> value, for the binds of *text* that all of *sent* say the same of.  A time is a day of the clock
        :data:`~.statement.NOW` stands on."""
        out: dict[str, Any] = {}
        ways = list(sent)
        for name in sorted({n.lower() for n in _binds(text)}):
            values = []
            for one in ways:
                names = {n.lower(): n for n in _binds(one.statement.text)}
                if name not in names:
                    continue
                found = self._bind(one, ":" + names[name])
                same = found and all(repr(v) == repr(found[0]) for v in found)
                values.append((found[0],) if found and same else None)
            if not values or any(
                v is None or repr(v) != repr(values[0]) for v in values
            ):
                continue
            assert values[0] is not None  # none is
            value = values[0][0]
            if isinstance(value, Clock):
                out[name] = value.day
            elif isinstance(value, bool):
                out[name] = int(value)
            elif isinstance(value, (int, float, str)):
                out[name] = value
        return out

    def _bind(self, sent: Sent, bind: str) -> Optional[list[Any]]:
        """Every value the bind may hold on this way, or None."""
        key = (sent.statement.key, bind, sent.caller)
        if key not in self._bound:
            got = None
            if bind not in self.lists.spans(sent.statement.key.site.span):
                got = self._from_fills(sent, bind) or self._over_all(sent, bind)
            self._bound[key] = got
        return self._bound[key]

    def _over_all(self, sent: Sent, bind: str) -> Optional[list[Any]]:
        """What the map settles for the bind over all the callers at once."""
        site = sent.statement.key.site
        if site not in self._runs:
            return None
        try:
            got = self._reader.bound(self._run_at(site), sent.statement, bind)
        except Exception:  # what the reader cannot settle is not known
            return None
        if not got or not got.values:
            return None
        return [None if v == "None" else v for v in got.values]

    def _from_fills(self, sent: Sent, bind: str) -> Optional[list[Any]]:
        try:
            constants = self._constants.of(sent.statement, bind)
            fills = self._fills.of(sent.statement, bind)
        except Exception:  # as above; also a placeholder whose name holds a hole
            return None
        closed = None
        if constants.closed and constants.values:
            closed = [c.value for c in constants.values]
            if sent.route is None:
                return closed
        # a run whose bind is missing is refused by the driver: a hole takes nothing from what is said
        whole = all(why == HOLE for why in fills.why)
        values: list[Any] = []
        some = False
        for one in fills.fills:
            if sent.route is not None and self._ruled_out(
                one.at, sent.function, sent.route, sent.caller
            ):
                continue
            some = True
            got = self._worth(one.value, one.at, sent.function, sent.route)
            if got is None:
                whole = False
            else:
                values += got
        if not whole:
            return closed
        return values if some and values else None

    def _worth(
        self, span: Any, at: Any, function: Any, route: Optional[tuple], calls: int = 0
    ) -> Optional[list[Any]]:
        """What an expression of the code is worth on a route."""
        if calls > MOST_CALLS:
            return None
        node = self.flow._expr(span)
        if isinstance(node, ast.Constant):
            return [node.value]
        if calls and isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return None
        if (
            isinstance(node, ast.Name)
            and function is not None
            and node.id in self._handed.params(function)
        ):
            return self._parameter(node.id, at, function, route, calls)
        into: dict[Any, Any] = {}
        try:
            if self._constants._constants(span, into, frozenset()) and into:
                return [k.value for k in into]
        except Exception:  # not a set of constants
            pass
        code = self.flow.node_of(function) if function is not None else None
        try:
            value = self._named.value(span.module.path, code, node)
        except Exception:  # not a name of a constant
            value = UNRESOLVED
        if value is not UNRESOLVED and isinstance(value, (str, int, float)):
            return [value]
        return self._stated(node, code, function, route)

    def _parameter(
        self, name: str, at: Any, function: Any, route: Optional[tuple], calls: int
    ) -> Optional[list[Any]]:
        if route is None:
            return None
        constants = self._handed.handed_constants(function, [name], route, at=at)
        if name in constants:
            value = _unwrapped(constants[name])
            return None if isinstance(value, Displayed) else [value]
        if self._handed.bound_again(name, function, route, at=at):
            return None
        step = self._handed.handed_step(name, function, route)
        if (
            step.kind not in ("argument", "route-end")
            or step.expr is None
            or step.caller is None
            or not isinstance(step.caller.site.scope, DefKey)
        ):
            return None
        rest = tuple(route[step.index + 1 :]) or None
        caller = self._handed.statement_of(step.caller)
        return self._worth(step.expr, caller, step.caller.site.scope, rest, calls + 1)

    def _stated(
        self, node: ast.expr, code: Any, function: Any, route: Optional[tuple]
    ) -> Optional[list[Any]]:
        """An expression worked out with the constants the route hands over."""
        handed = {}
        if function is not None and route is not None:
            names = {n.id for n in ast.walk(code) if isinstance(n, ast.Name)}
            for name in names & set(self._handed.params(function)):
                value = self._handed.constant(name, function, route)
                if value is UNSET or isinstance(value, Displayed):
                    continue
                value = _unwrapped(value)
                if value is None or isinstance(value, (str, int, float)):
                    handed[name] = said_values.stated(ast.Constant(value), None)
        try:
            got = said_values.stated(node, code, handed=handed or None)
        except Exception:  # a form the map's reader does not take
            return None
        if got.said or got.needs and got.base:
            return None
        if got.base:
            if got.offset is None or not said_values.is_clock(got.base):
                return None
            return [Clock(got.offset)]
        if got.constant:
            return [None if got.constant == "None" else got.constant]
        if (
            got.numeric
            and got.offset is not None
            and not got.needs
            and not got.duration
        ):
            return [got.offset]
        return None


def _binds(text: str) -> list[str]:
    return re.findall(r":(\w+)", text)


def _unwrapped(value: Any) -> Any:
    return value.value if isinstance(value, E.Constant) else value


def _plain(record: Any) -> Mapping[str, Any]:
    return record if isinstance(record, dict) else record.model_dump()
