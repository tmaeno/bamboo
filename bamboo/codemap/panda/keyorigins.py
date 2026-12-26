"""What names the row a run writes or reads, as the run's own function has it (M9 stage 1c, the second half).

panda.moves asks whether a DELETE and an INSERT of one function name the same object: whether the column of the
identity comes from the same place in both.  :meth:`KeyOrigins.of` says where a run's value of a column comes from:

- a parameter of the function (``pandaID``), or a field of one (``job.PandaID``);
- a name that the function binds to something not read further, a ``for``'s target most of all: the binding.  Two runs
  that read one binding hold one value while it is not bound again: the reader of the loop has to ask that;
- the row an object was filled from: ``job.pack(res[0])`` after ``SELECT ... WHERE PandaID=:PandaID`` names the row by
  what that SELECT's own bind held, so the origin is the bind's.

A run gives the column by a bind of its WHERE that holds it to one value, or by an INSERT's set.  What stands under the
bind is panda.bindfills', and where the dict is what an object's ``valuesMap`` gives, the object's field of the bind's
name.  Every text of the run and every store that may fill the bind counts.  Nothing is said, None, where one of them is
not read: then the runs are not shown to name one object.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Optional

from bamboo.codemap.core.keys import Binding, DefKey, SiteKey, Span, StmtKey
from bamboo.codemap.panda import bindfills
from bamboo.codemap.panda.bindfills import BindFills, Fills
from bamboo.codemap.sql.statement import Statement

PARAMETER, BOUND = "parameter", "bound"
#: How many reads of a row are gone through: the run's object, the row it is of, and that row's.
HOPS = 2
#: Why no store under a bind is seen where the dict is a valuesMap's as it came: none of them says that the dict was
#: changed or handed on.
_AS_IT_CAME = frozenset({bindfills.NO_NAME, bindfills.NO_WRITE})


@dataclass(frozen=True, slots=True)
class Origin:
    """*kind* :data:`PARAMETER`: *name* is the function's parameter; :data:`BOUND`: *name* is bound at *at*.  *field*:
    the attribute read off it, or ""."""

    kind: str
    name: str
    field: str = ""
    at: Optional[StmtKey] = None


@dataclass(frozen=True, slots=True)
class Chain:
    """How a run comes by the value: its one *origin*; *steps*, the statements that read it on the way, off a name, a
    field, a bind or a row, the run among them; *objects*, the names off which a field is read on the way: a store on one of them between the first
    step and the last changes what is carried."""

    origin: Origin
    steps: frozenset[StmtKey]
    objects: frozenset[str]


@dataclass(slots=True)
class _Ways:
    """What one reading meets: the origins, the objects, and for each statement that reads a name or a bind the
    statements that may have put the value there."""

    origins: set[Origin] = field(default_factory=set)
    objects: set[str] = field(default_factory=set)
    steps: set[StmtKey] = field(default_factory=set)
    links: dict[tuple[StmtKey, str], set[StmtKey]] = field(default_factory=lambda: defaultdict(set))

    def link(self, to: StmtKey, read: str, via: StmtKey) -> None:
        self.steps.add(to)
        self.links[to, read].add(via)


class KeyOrigins:
    """The answers over one fragment's :class:`BindFills` and its fills (panda.fillrecords)."""

    def __init__(self, fills: BindFills, packed: Iterable[Any],
                 bound_to: Callable[[Statement, str, Optional[str]], Optional[str]],
                 columns_of: Callable[[DefKey], Optional[Mapping[str, str]]]) -> None:  # fmt: skip
        """*packed*: the Fill records; *bound_to*: the bind a statement's WHERE holds a column to, of the named table
        where one is given, None for none; *columns_of*: a spec class's attributes that its valuesMap gives, by their
        lowered names."""
        self.fills, self.flow = fills, fills.flow
        self.bound_to, self.columns_of = bound_to, columns_of
        self._packed: dict[tuple[DefKey, str], list[tuple[StmtKey, Any]]] = defaultdict(list)
        for one in packed:
            if isinstance(one.site, SiteKey):
                stmt = self.flow.statement_of(one.site.span)
                def_ = self.flow.function_of(stmt)
                if def_ is not None:
                    self._packed[def_, one.object].append((stmt, one))
        self._reads: dict[DefKey, dict[tuple[str, Span], list[Binding]]] = {}

    def of(self, run: SiteKey, column: str) -> Optional[Chain]:
        """How *run* comes by the value of *column*; None where that is not read, where the value may come from more
        than one place, or where a way from the origin to the run leaves a step of it out: the run may then hold what
        an earlier turn left."""
        ways = _Ways()
        if not self._run(run, lambda _one: (None, column.lower()), HOPS, ways) or len(ways.origins) != 1:
            return None
        origin = next(iter(ways.origins))
        for (to, _read), via in ways.links.items():
            if to not in via and not self.flow.must_pass(sorted(via, key=str), to, start=origin.at,
                                                                flags=True):  # fmt: skip
                return None
        return Chain(origin, frozenset(ways.steps), frozenset(ways.objects))

    def _run(self, run: SiteKey, named: Callable[[Statement], Optional[tuple[Optional[str], str]]], hops: int,
             ways: _Ways) -> bool:  # fmt: skip
        """Reads every text of *run*, each for the column that *named* gives for it, with its table where it is told."""
        statements = self.fills.statements_at(run)
        if run not in self.fills.whole_runs or not statements:
            return False
        for one in statements:
            wanted = named(one)
            if wanted is None or not self._statement(one, wanted[1], wanted[0], hops, ways):
                return False
        return True

    def _statement(self, statement: Statement, column: str, table: Optional[str], hops: int, ways: _Ways) -> bool:
        if statement.op == "insert":
            given = [one for one in statement.sets if one.column.column.lower() == column]
            if len(given) != 1 or given[0].kind != "bind" or given[0].may or given[0].value is None:
                return False
            bind: Optional[str] = ":" + statement.text[given[0].value.start : given[0].value.end].strip().lstrip(":")
        else:
            bind = self.bound_to(statement, column, table)
        if bind is None or bind not in self.fills.binds_of(statement):
            return False
        at = self.flow.statement_of(statement.key.site.span)
        held = self.fills.of(statement, bind)
        if not held.whole:
            return self._values_map(self.flow._expr(statement.key.site.span), at, bind, held, hops, ways)
        for one in held.fills:
            ways.link(at, bind, one.at)
        return bool(held.fills) and all(self._expression(one.value, hops, frozenset(), ways) for one in held.fills)

    # --- an object's valuesMap ---

    def _values_map(self, call: ast.AST, at: StmtKey, bind: str, held: Fills, hops: int, ways: _Ways) -> bool:
        """The object's field where the dict handed to the run is ``<name>.valuesMap(..)``, written there or by every
        binding of the name that reaches it, and nothing puts the key in after."""
        if held.fills or not _AS_IT_CAME.issuperset(held.why) or not isinstance(call, ast.Call) or len(call.args) < 2:
            return False
        given = call.args[1]
        dicts: list[Any] = [self.flow._span(given)]
        if isinstance(given, ast.Name):
            bindings = self._bindings(given, dicts[0])
            dicts = [self.flow.value_of(one) for one in bindings]
            for one in bindings:
                ways.link(at, bind, one.stmt)
        return bool(dicts) and all(isinstance(one, Span) and self._one_map(one, bind, hops, ways) for one in dicts)

    def _one_map(self, value: Span, bind: str, hops: int, ways: _Ways) -> bool:
        node, site = self.flow._expr(value), self.fills.site_at(value)
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "valuesMap"
                and isinstance(node.func.value, ast.Name)):  # fmt: skip
            return False
        if site is None or not site.outcomes or not all(one.targets for one in site.outcomes):
            return False
        targets = {target.def_ for one in site.outcomes for target in one.targets}
        fields = {(self.columns_of(one) or {}).get(bind[1:].lower()) for one in targets}
        named = fields.pop() if len(fields) == 1 else None
        return named is not None and self._field(node.func.value, named, hops, ways)

    # --- an expression ---

    def _expression(self, value: Span, hops: int, seen: frozenset[Span], ways: _Ways) -> bool:
        node = self.flow._expr(value)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            return self._field(node.value, node.attr, hops, ways)
        if not isinstance(node, ast.Name) or value in seen:
            return False
        at = self.flow.statement_of(value)
        bindings = self._bindings(node, value)
        for one in bindings:
            held = self.flow.value_of(one)
            if isinstance(held, Span) and isinstance(self.flow._expr(held), (ast.Name, ast.Attribute)):
                ways.link(at, node.id, one.stmt)
                if not self._expression(held, hops, seen | {value}, ways):
                    return False
            elif not isinstance(held, Span) and held.kind == "parameter":
                ways.origins.add(Origin(PARAMETER, node.id))
            else:  # an ``x += 1`` beside what x held before it: two origins
                ways.origins.add(Origin(BOUND, node.id, at=one.stmt))
        return bool(bindings)

    def _field(self, name: ast.Name, attribute: str, hops: int, ways: _Ways) -> bool:
        """*name*'s *attribute*, read where *name* stands: a parameter's own, a loop target's, or the column of the row
        that the object was filled from."""
        here = self.flow._span(name)
        at = self.flow.statement_of(here)
        def_ = self.flow.function_of(at)
        bindings = self._bindings(name, here)
        if def_ is None or not bindings:
            return False
        ways.steps.add(at)
        ways.objects.add(name.id)
        packed = self._packed.get((def_, name.id), [])
        for one in bindings:
            held = self.flow.value_of(one)
            if not isinstance(held, Span):
                if packed:
                    return False
                ways.origins.add(Origin(PARAMETER, name.id, attribute) if held.kind == "parameter"
                                 else Origin(BOUND, name.id, attribute, one.stmt))  # fmt: skip
                continue
            rows = [(stmt, two) for stmt, two in packed if self.flow.must_pass([stmt], at, start=one.stmt, flags=True)]
            if hops <= 0 or len(packed) != 1 or len(rows) != 1:
                return False
            stmt, fill = rows[0]
            if fill.read is None or fill.attributes != "all" or fill.store != "raw":
                return False
            ways.link(at, name.id, stmt)
            ways.link(stmt, "the row", self.flow.statement_of(fill.read.span))
            if not self._run(fill.read, lambda one: self._item(one, attribute.lower()), hops - 1, ways):
                return False
        return True

    @staticmethod
    def _item(read: Statement, attribute: str) -> Optional[tuple[str, str]]:
        """The table and column that *attribute* takes from a row of *read*: the select list gives each attribute the
        item of its own name (Fill.attributes "all"), of whichever table the item is."""
        held = [one.column for one in read.items or () if one.column is not None
                and one.column.column.lower() == attribute]  # fmt: skip
        return (held[0].table.name.lower(), attribute) if len(held) == 1 else None

    def _bindings(self, node: ast.Name, at: Span) -> list[Binding]:
        """The bindings of the name *node* that reach it; none where the name is not its function's own alone."""
        def_ = self.flow.function_of(self.flow.statement_of(at))
        if def_ is None or node.id in self.flow._nonlocal_names(self.flow.node_of(def_)):
            return []
        if def_ not in self._reads:
            held: dict[tuple[str, Span], list[Binding]] = {}
            for ref in self.flow.bindings_of(def_):
                for read in ref.reads:
                    held.setdefault((ref.binding.name, read), []).append(ref.binding)
            self._reads[def_] = held
        return self._reads[def_].get((node.id, at), [])
