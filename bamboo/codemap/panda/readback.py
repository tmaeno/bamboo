"""An SQL arm that writes back the column its row held when the pass read it: :attr:`Branch.read_back`.

The querier's BB-6 (P61, MT-ready-stuck 3): ``_check_task_with_unprocessed_inputs`` binds ``var_map[":status"] =
original_task_spec.status`` at 2306 for ``UPDATE JEDI_Tasks SET ...,status=:status,... WHERE jediTaskID=:jediTaskID``,
and ``original_task_spec`` is the task ``_read_task_with_unprocessed_inputs`` packed from its select of the same row
(2115 or 2119, ``FOR UPDATE NOWAIT``), handed on by their common caller ``getTasksToBeProcessed_JEDI`` (3340, 3360)
with no commit between.  The arm writes the status the row held: a reader of who wrote a value the row holds skips it
(:func:`bamboo.codemap.core.models.writes_its_value`) where the row was locked from the read to the arm and nothing of the
pass wrote the column between.

What is read, on the records once they settle (the value reader of :mod:`bamboo.codemap.panda.heldfrom`):

* the arm's value, its bind (:func:`_bound`), read to its ways -- at the arm, or, where it ends at a parameter,
  at each call handing it (the ParameterFrom's routes) with the parameter's steps after the handed expression.  Every
  way must end at the rows of read statements, at the arm's own column of its one table (a packed object's field
  read as the column of its name).  An arm binding a name is read the same where one bind store hands the name on to
  the write, the name bound again on no way between (:func:`_named_store`): the querier's HP-5 (5), updateJobStatus'
  ``jobStatus = oldJobStatus`` (227, pin s), its branch's outcome the literal its test decides, and
  ``varMap[":jobStatus"] = jobStatus`` (240).  What runs between is read up to the store;
* the key: each read names its row by the arm's key column, filled by what fills the arm's -- in one function the
  same expression, its names bound again on no way from the read to the arm; across a caller, each a parameter handed
  the same name of the caller at the two calls, bound again on no way between;
* the lock: every text of each read takes the row's lock (:func:`transactions.lock_of`), or the pieces a text lacking
  it lacks are put under a test on a ``bool`` parameter that, tied as the key is, rules the arm out wherever they do
  not run (``is_dry_run``);
* what may run between, on the pass: a commit or rollback, a statement writing the column, a call reaching the
  database -- in the read's function from the read to the return the way left by, in the caller between the two
  calls, in the arm's function up to the arm -- unless the literals a way holds decide an ``if`` holding the arm
  against it (``runs._decided_against``).

**Said of a statement** (:class:`WriteBack`; design_v45 D): a run that leaves the column as its row held it.  Every text
the run may have gives the column the one bind or leaves it alone, and every store that may fill the bind for it is
read back so, locked and with nothing between.  One store among others says nothing of the statement.  Neither the arms
nor the ParameterFroms are asked: the runs and the columns are the Statements', the calls that hand a parameter its
value the CallSites' (callers_of, every one), and the stores BindFills' (panda.bindfills): a map that comes from outside
the def, a key computed at run time, and a map another name holds or a call is handed between the store and the run
leave the bind open, and then nothing is said.
What the stores' being every one rests on is in the record (:attr:`WriteBack.premises`); what an arm read back rests on
-- the row by its key, the lock, no end and no write between -- is not.  And where a store reads the value off an object
(``original_task_spec.status``), the object is the run's own, so that nobody else changes it between the row's read and
the store (:mod:`bamboo.codemap.core.ownobject`): made in the run and kept nowhere, in the arm's def, or in every def
that hands it to the arm's, which keeps its parameter nowhere on the ways to the arm.  A def that is handed the object
on the way and changes the attribute is the value reader's to see (:meth:`_Judge._field_touched`).
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from bamboo.codemap.core import pathcond
from bamboo.codemap.core.astwalk import walk
from bamboo.codemap.core.census import ASSUMED, CALLERS_SEEN, HOLDS
from bamboo.codemap.core.classes import ClassIndex
from bamboo.codemap.core.closing import is_assumption, premise_key
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.flowview import FlowView, ViewError
from bamboo.codemap.core.keys import Module, SiteKey, Span, from_json, to_json
from bamboo.codemap.core.models import (
    KEY_PARAMETER,
    KEY_ROWS,
    Branch,
    HeldSource,
    JunctionNode,
    MapFragment,
    ReadBack,
)
from bamboo.codemap.core.ownobject import OwnObjects
from bamboo.codemap.core.reaching import reaching, reaching_from
from bamboo.codemap.core.view import Sites
from bamboo.codemap.panda import heldfrom, mustprints, sql, transactions
from bamboo.codemap.panda.bindfills import BindFills, Fill
from bamboo.codemap.panda.rowways import RowWays
from bamboo.codemap.sql import keys as sql_keys
from bamboo.codemap.sql import text as sqltext
from bamboo.codemap.sql.keys import ColumnKey, TableKey

_FOR_UPDATE = re.compile(r"\bFOR\s+UPDATE\b", re.I)


#: The keys-schema versions whose dumps say of a statement that it leaves a column as it was: an older one's silence
#: says nothing, one of 0.45.41 may say it where a store of the bind was not seen, and one of 0.45.42 or 0.45.43 where
#: something else holds the object that the value is read off.
WRITE_BACK_KEYS = ("0.45.45", "0.45.46", "0.45.47", "0.45.48", "0.45.49", "0.45.50", "0.45.51", "0.45.52", "0.45.53", "0.45.54", "0.45.55", "0.45.56", "0.45.57")


class WriteBacksMissing(ValueError):
    """A dump older than :data:`WRITE_BACK_KEYS`."""


@dataclass(frozen=True)
class WriteBack:
    """A run, *write*, that gives *column* the value its row held: *reads* read it in the same transaction, under the
    row's lock, with no other write of the column between.  *premises*, as (key, verdict): what it rests on that the
    stores of the bind are every one (:attr:`panda.bindfills.Fills.premises`)."""

    write: SiteKey
    column: ColumnKey
    reads: tuple[SiteKey, ...]
    premises: tuple[tuple[str, str], ...] = ()


def write_back_json(one: WriteBack) -> dict[str, Any]:
    return {"write": to_json(one.write), "column": sql_keys.to_json(one.column),
            "reads": [to_json(at) for at in one.reads],
            "premises": [{"key": key, "verdict": verdict} for key, verdict in one.premises]}  # fmt: skip


def write_backs_of(fragment: Any) -> dict[tuple[SiteKey, ColumnKey], WriteBack]:
    """The fragment's records, by the run and the column."""
    version = getattr(fragment, "keys_schema", None)
    if version not in WRITE_BACK_KEYS:
        raise WriteBacksMissing(f"keys schema {version!r} says of no statement that it writes back ({WRITE_BACK_KEYS})")
    found: dict[tuple[SiteKey, ColumnKey], WriteBack] = {}
    for one in fragment.write_backs:
        write, column = from_json(one["write"], "SiteKey"), sql_keys.from_json(one["column"], "ColumnKey")
        reads = tuple(from_json(at, "SiteKey") for at in one["reads"])
        assert isinstance(write, SiteKey) and isinstance(column, ColumnKey)
        found[write, column] = WriteBack(write, column, tuple(at for at in reads if isinstance(at, SiteKey)),
                                         tuple((two["key"], two["verdict"]) for two in one["premises"]))  # fmt: skip
    return found


def attach(fragment: MapFragment, modules: Iterable[Any], calls: Any, reader: Any, record: Any) -> int:
    """Set :attr:`Branch.read_back` on each SQL arm writing back its row's column, where there is a *reader* of the
    arms' values, and the fragment's ``write_backs``, which need none; the count of arms."""
    if calls is None or record is None:
        return 0
    trees = {module.rel_path: module.tree for module in modules}
    judge = _Judge(fragment, trees, calls, reader, record)
    count = 0
    for junction in fragment.junctions if reader is not None else ():
        for branch in junction.branches:
            found = judge.read_back(junction, branch)
            if found is not None:
                branch.read_back = found
                count += 1
    filling = BindFills.of_fragment(fragment, record.spelled.sites)
    fragment.write_backs = [write_back_json(one) for one in judge.write_backs(filling, record.spelled.sites)]
    return count


def _same_statement(flow: FlowView, module: Module, statement: ast.stmt) -> Optional[ast.stmt]:
    """The statement of *flow*'s own tree of *module* that stands where *statement* does."""
    try:
        return flow._stmt(span_of(module, statement))
    except ViewError:
        return None


def _given(filling: BindFills, site: SiteKey) -> list[tuple[ColumnKey, str]]:
    """Each column that the UPDATEs run at *site* give one bind, with the bind: every text of the run that writes the
    column gives it that one."""
    given: dict[ColumnKey, set[Optional[str]]] = {}
    for one in filling.statements_at(site):
        for item in one.sets:
            column = ColumnKey(TableKey(item.column.table.name.lower()), item.column.column.lower())
            text = one.text[item.value.start : item.value.end].strip() if item.value is not None else ""
            plain = one.op == "update" and item.kind == "bind" and not item.may
            given.setdefault(column, set()).add(text if plain else None)
    return [(column, bind) for column, binds in given.items() if len(binds) == 1 and (bind := next(iter(binds)))]


class _Point:
    """Where a way is read and what fills a key there: the function, the statement, the file."""

    def __init__(self, file: str, func: ast.FunctionDef | ast.AsyncFunctionDef, statement: ast.stmt) -> None:
        self.file, self.func, self.statement = file, func, statement


#: The ways of an expression at a point, under a parent given to one made here; None where they are not read, or where
#: something may have changed the value since its row.
_Read = Callable[[ast.expr, _Point, Optional[ast.AST]], Optional[list[HeldSource]]]


class _Judge:
    def __init__(self, fragment: MapFragment, trees: dict[str, ast.AST], calls: Any, reader: Any, record: Any) -> None:
        self.trees, self.calls, self.reader, self.record = trees, calls, reader, record
        #: The ParameterFrom records, which the arms' reading alone asks.
        self.parameters = {(one.owner, one.parameter): one for one in (() if reader is None else fragment.parameter_froms)}
        #: Each run whose text is every one it may have, by its place.
        self.whole_runs = {_at(site.span): site for one in fragment.statement_runs if one["complete"]
                           and isinstance(site := from_json(one["site"], "SiteKey"), SiteKey)}  # fmt: skip
        #: Each file's expressions and statements by their places.
        self._nodes: dict[str, dict[tuple[str, int, int, int, int], list[ast.AST]]] = {}

    # -- the arm ------------------------------------------------------------------------------------------------

    def read_back(self, junction: JunctionNode, branch: Branch) -> Optional[ReadBack]:
        if branch.other_lines:
            return None
        sites = mustprints._sites(junction, branch, self.trees)
        if isinstance(sites, str) or len(sites) != 1:
            return None
        (site,) = sites
        func, statement = site.func, site.statement
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)) or not isinstance(statement, ast.Assign):
            return None
        column = junction.subject.rpartition(".")[2].lower()
        file = junction.owner.partition("::")[0]
        # An SQL arm binding its value (its outcome that value), or a name arm whose name one bind store hands on:
        # updateJobStatus' ``jobStatus = oldJobStatus`` (227, pin s; its branch's outcome the literal its test
        # decides) and ``varMap[":jobStatus"] = jobStatus`` (240) for the UPDATE at 241.
        store: Optional[ast.Assign] = None
        value: Optional[ast.expr] = None
        arm_runs: list[tuple[sql.Execution, sqltext.SqlWrite]] = []
        bound = _bound(statement, branch.outcome)
        for bind, given in bound:
            value, arm_runs = given, _arm_runs(func, statement, bind, column)
            if arm_runs:
                break
        if value is None:
            named = _named_store(func, statement)
            if named is None:
                return None
            value, store, handed_on = named
            arm_runs = [run for bind in handed_on for run in _arm_runs(func, store, bind, column)]
        # The value read as it is: a name or a field of one, not something made of it (``','.join(newItems)``),
        # which the reader may read to the column again.
        if not _direct(value) or not arm_runs:
            return None
        arm = _Point(file, func, statement)
        # Read from the read to the statement handing the value to its run: the bind store, for a name arm.
        found = self._back(arm, arm if store is None else _Point(file, func, store), value, arm_runs, column,
                           self._routes_to, self._read_by_reader)  # fmt: skip
        return found[0] if found is not None else None

    def _back(self, arm: _Point, handing: _Point, value: ast.expr,
              arm_runs: list[tuple[sql.Execution, sqltext.SqlWrite]], column: str,
              calls_to: Callable[[_Point, str], Optional[list[str]]], read: _Read
              ) -> Optional[tuple[ReadBack, set[tuple[str, int]]]]:  # fmt: skip
        """Whether *arm*'s *value*, handed by the statement of *handing* to *arm_runs*, is what the row they write held
        in *column*, and the calls (file, line) at which it was read where its name is a parameter; *calls_to*: the
        places of the calls that hand a def's parameter its value, None where they may not be every one; *read*: the
        ways of a value where nothing may have changed it since."""
        tables = {write.table.rpartition(".")[2].lower() for _run, write in arm_runs}
        if len(tables) != 1:
            return None
        (table,) = tables
        # The one key every run's WHERE has: a condition only some runs add (updateJobStatus' ``AND
        # attemptNr=:attemptNr`` on the ways setting ``sql1W`` so, pin s) narrows the row that key names to it or none.
        keyed = set.intersection(*({key.lower() for key in write.keys} for _run, write in arm_runs))
        if len(keyed) != 1:
            return None
        (key,) = keyed
        readings = self._readings(arm, value, calls_to, read)
        if not readings:
            return None
        reads: set[str] = set()
        ties: set[str] = set()
        locked = True
        between: set[str] = set()
        for point, ways, handed in readings:
            for way in ways:
                if way.kind != KEY_ROWS or not way.column or way.steps or _computed(way):
                    return None
                if way.column != f"{table}.{column}":
                    return None
                found = self._judge_way(handing, arm_runs, key, handing if point is arm else point, handed, way)
                if found is None:
                    return None
                tie, way_locked, way_between = found
                reads.add(way.name.partition(":")[2])
                ties.add(tie)
                locked = locked and way_locked
                between |= way_between
        back = ReadBack(
            reads=sorted(reads), column=f"{table}.{column}", keys=sorted(ties), locked=locked, between=sorted(between)
        )
        return back, {(point.file, point.statement.lineno) for point, _ways, call in readings if call is not None}

    def write_backs(self, filling: BindFills, sites: Sites) -> list[WriteBack]:
        """The runs every store of whose bind, by *filling*, hands on the value the row held, locked and with nothing
        between, the value's object the run's own."""
        assert sites.index is not None
        self.ways = RowWays(self.calls, lambda file, call: [one.text for one in filling.statements_at(site)] if (
            site := self.whole_runs.get(_at_node(file, call))) is not None else [])  # fmt: skip
        owned = OwnObjects(sites, filling.flow, ClassIndex(sites.index, filling.flow, Path(), sites.found))
        found = [self._write_back(filling, owned, site, column, bind) for site in self.whole_runs.values()
                 for column, bind in _given(filling, site)]  # fmt: skip
        return sorted((one for one in found if one is not None), key=lambda one: (str(one.write), str(one.column)))

    def _write_back(self, filling: BindFills, owned: OwnObjects, site: SiteKey, column: ColumnKey, bind: str
                    ) -> Optional[WriteBack]:  # fmt: skip
        file, call = site.span.module.path, self._expr_at(site.span)
        func = pathcond.enclosing_function(call) if call is not None else None
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return None
        stores, premises = self._stores(filling, site, bind)
        if not stores:
            return None
        written = [(run, write) for run in sql.executions(func) if run.call is call for write in sqltext.writes(run.sql)
                   if (given := {name.lower(): one for name, one in write.columns.items()}.get(column.column)) is not None
                   and write.kind == "update" and given.kind == "bind" and given.text == bind]  # fmt: skip
        reads: set[Optional[SiteKey]] = set()
        rests = set(premises)
        for store in stores:
            statement, value = self._statement_at(store.at), self._expr_at(store.value)
            if store.key is not None or statement is None or value is None or not _direct(value) or not written:
                return None
            arm = _Point(file, func, statement)
            back = self._back(arm, arm, value, written, column.column,
                              lambda point, name: self._calls_to(owned, point, name), self._read_by_code)  # fmt: skip
            if back is None or not back[0].locked or back[0].between or back[0].column != (
                    f"{column.table.name}.{column.column}"):  # fmt: skip
                return None
            own = self._own(owned, arm, value, back[1])
            if own is None:
                return None
            rests |= own
            reads |= {self._read_site(name) for name in back[0].reads}
        if None in reads:
            return None
        return WriteBack(site, column, tuple(sorted((one for one in reads if one is not None), key=str)),
                         tuple(sorted(rests)))  # fmt: skip

    def _expr_at(self, span: Span) -> Optional[ast.expr]:
        """The build's expression at *span*."""
        return next((one for one in self._nodes_at(span) if isinstance(one, ast.expr)), None)

    def _statement_at(self, span: Span) -> Optional[ast.stmt]:
        """The build's statement at *span*."""
        return next((one for one in self._nodes_at(span) if isinstance(one, ast.stmt)), None)

    def _nodes_at(self, span: Span) -> list[ast.AST]:
        file = span.module.path
        if file not in self._nodes:
            held: dict[tuple[str, int, int, int, int], list[ast.AST]] = {}
            for one in walk(self.trees[file]) if file in self.trees else ():
                if isinstance(one, (ast.expr, ast.stmt)):
                    held.setdefault(_at_node(file, one), []).append(one)
            self._nodes[file] = held
        return self._nodes[file].get(_at(span), [])

    def _calls_to(self, owned: OwnObjects, point: _Point, name: str) -> Optional[list[str]]:
        """The places of the calls into the def of *point*, where they are every one."""
        def_ = self._def_of(owned.flow, point)
        callers = owned.sites.callers_of(def_) if def_ is not None else None
        if callers is None or not callers.complete or any(one.launched for one in callers.calls):
            return None
        return sorted({f"{one.site.site.span.module.path}:{one.site.site.span.line}" for one in callers.calls})

    def _routes_to(self, point: _Point, name: str) -> Optional[list[str]]:
        """The same off the ParameterFrom record, for the arms (:attr:`Branch.read_back`)."""
        found = self.parameters.get((heldfrom.owner_of(point.file, point.func), name))
        if found is None or any(not source.route for source in found.sources):
            return None
        return sorted({source.route[-1] for source in found.sources})

    @staticmethod
    def _def_of(flow: FlowView, point: _Point) -> Optional[Any]:
        modules = [module for module in flow.index.trees if module.path == point.file]
        same = (_same_statement(flow, module, point.statement) for module in modules)
        statement = next((one for one in same if one is not None), None)
        return flow.function_of(flow._span(statement)) if statement is not None else None

    def _own(self, owned: OwnObjects, point: _Point, value: ast.expr, calls: set[tuple[str, int]]
             ) -> Optional[set[tuple[str, str]]]:  # fmt: skip
        """What it rests on that nothing but the run reaches the object that *value*, stored by the statement of
        *point*, is read off, as (key, verdict); None where that is not shown.  A parameter's object is its caller's:
        every call into the def hands it a name whose object that caller made and kept nowhere, and the calls are every
        one (callers-seen).  A value in a name is the column's own, a string or a number, for its ways end at the column
        with no step: no object is asked for, but a parameter's rests on the calls being every one all the same."""
        if isinstance(value, ast.Name) and not calls:
            return set()
        root = value.value if isinstance(value, ast.Attribute) else value
        if not isinstance(root, ast.Name):
            return None  # an object of an object, an element: whose it is is not read
        name, flow = root.id, owned.flow
        modules = [module for module in flow.index.trees if module.path == point.file]
        same = (_same_statement(flow, module, point.statement) for module in modules)
        statement = next((one for one in same if one is not None), None)
        if statement is None:
            return None
        if not calls:
            return set() if owned.made_and_kept(name, statement) else None
        def_ = flow.function_of(flow._span(statement))
        if def_ is None or not isinstance(value, ast.Name) and not owned.kept_by_none(name, statement):
            return None
        callers = owned.sites.callers_of(def_)
        if not callers.complete:
            return None
        rests: set[tuple[str, str]] = {(CALLERS_SEEN, HOLDS)}
        for rule in callers.closed_by:
            if is_assumption(rule):
                key = premise_key(rule)
                if key is None:
                    return None  # an assumption that no reader could be told
                rests.add((key, ASSUMED))
        read = set()
        for call in callers.calls:
            at = flow._stmt(flow.statement_of(call.site.site.span))
            read.add((call.site.site.span.module.path, at.lineno))
            if isinstance(value, ast.Name) and not call.launched:
                continue
            given = flow.arguments_at(call.site.site, def_, call.via).get(name) if not call.launched else None
            handed = flow._expr(given.expr) if given is not None and given.expr is not None else None
            if not isinstance(handed, ast.Name) or not owned.made_and_kept(handed.id, at):
                return None
        return rests if read == calls and not callers.premises else None

    @staticmethod
    def _stores(filling: BindFills, site: SiteKey, bind: str
                ) -> tuple[Optional[list[Fill]], tuple[tuple[str, str], ...]]:  # fmt: skip
        """Each store that may fill *bind* when a statement runs at *site*, and what it rests on that they
        are every one; None where one may be missed."""
        stores: dict[Fill, None] = {}
        premises: set[tuple[str, str]] = set()
        for statement in filling.statements_at(site):
            if bind not in filling.binds_of(statement):
                continue  # a text that leaves the column alone
            fills = filling.of(statement, bind)
            if not fills.whole:
                return None, ()
            stores.update(dict.fromkeys(fills.fills))
            premises |= set(fills.premises)
        return list(stores), tuple(sorted(premises))

    def _read_site(self, name: str) -> Optional[SiteKey]:
        """The run a read's ``file::function@line`` names; None where the line has none, or several."""
        owner, _sep, line = name.rpartition("@")
        file = owner.partition("::")[0]
        func = self._function_at(file, int(line))
        runs = sql.executions(func) if func is not None else []
        calls = {run.call for run in runs if run.call.lineno == int(line)}
        return self.whole_runs.get(_at_node(file, next(iter(calls)))) if len(calls) == 1 else None

    def _readings(self, arm: _Point, value: ast.expr, calls_to: Callable[[_Point, str], Optional[list[str]]],
                  read: _Read) -> list[tuple[_Point, list[HeldSource], Optional[ast.Call]]]:  # fmt: skip
        """Where the arm's value is read to its ways: at the arm, or at each call handing the parameter it ends at
        (with that call); empty where a way ends elsewhere."""
        ways = read(value, arm, None)
        if not ways:
            return []
        if all(way.kind == KEY_ROWS for way in ways):
            return [(arm, ways, None)]
        if len(ways) != 1 or ways[0].kind != KEY_PARAMETER or _computed(ways[0]) or not _field_steps(ways[0].steps):
            return []
        parameter, steps = ways[0].name, "".join(ways[0].steps)
        places = calls_to(arm, parameter)
        if places is None:
            return []
        out: list[tuple[_Point, list[HeldSource], Optional[ast.Call]]] = []
        for place in places:
            call_file, _sep, line = place.rpartition(":")
            caller = self._function_at(call_file, int(line))
            if caller is None:
                return []
            call = _call_at(caller, int(line), arm.func.name)
            handed = _handed(call, arm.func, parameter) if call is not None else None
            if call is None or handed is None:
                return []
            statement = _statement_of(call)
            if statement is None:
                return []
            point = _Point(call_file, caller, statement)
            expr = ast.parse(ast.unparse(handed) + steps, mode="eval").body
            given = read(expr, point, statement)
            if not given:
                return []
            out.append((point, given, call))
        return out

    def _read_by_code(self, expr: ast.expr, point: _Point, parent: Optional[ast.AST]) -> Optional[list[HeldSource]]:
        """The ways of *expr* off the code alone (:mod:`bamboo.codemap.panda.rowways`), for the write-backs."""
        if parent is not None:
            pathcond.attach_parents(expr)
            expr.parent = parent  # type: ignore[attr-defined]
        return self.ways.of(expr, point.file, point.func)

    def _read_by_reader(self, expr: ast.expr, point: _Point, parent: Optional[ast.AST]) -> Optional[list[HeldSource]]:
        """The same by the value reader of the old records, for the arms."""
        ways = self._said(expr, point, parent=parent)
        return None if ways is None or self._field_touched(expr, point) else ways

    def _said(self, expr: ast.expr, point: _Point, parent: Optional[ast.AST] = None) -> Optional[list[HeldSource]]:
        if parent is not None:
            # Parent links as the build's are, none on the nodes every tree shares (pathcond.SHARED_NODES).
            pathcond.attach_parents(expr)
            expr.parent = parent  # type: ignore[attr-defined]
        ways = self.reader.read(expr, point.statement, point.file, point.func)
        sources, stops = self.reader.said(ways, ast.unparse(expr), f"{point.file}:{point.statement.lineno}")
        if stops:
            return None
        return list(sources)

    def _field_touched(self, expr: ast.expr, point: _Point) -> bool:
        """Whether a change after its row fill may reach the field *expr* reads off an object (``taskSpec.splitRule``):
        the object's ways, read at *point*, carry one past their last fill -- 4057's ``taskSpec.setPreProcessed()``
        stores ``self.splitRule`` (JediTaskSpec 723-731) after 3880's ``taskSpec.pack(resRT)``.  The field's own way
        may not show it: a value made of the field and stored back is read to the field again.  A name read whole
        has no field."""
        if not isinstance(expr, ast.Attribute):
            return False
        chain: list[str] = []
        node: ast.expr = expr
        while isinstance(node, ast.Attribute):
            chain.insert(0, f".{node.attr}")
            node = node.value
        # A name of its own, placed where the chain's is: a reader reads a line off it (``self``'s field ways).
        root = ast.copy_location(ast.Name(id=node.id, ctx=ast.Load()), node) if isinstance(node, ast.Name) else None
        if root is None:
            return True
        ways = self._said(root, point, parent=point.statement)
        if ways is None:
            return True
        for way in ways:
            filled = [index for index, change in enumerate(way.changes) if change.kind == "row"]
            after = way.changes[filled[-1] + 1 :] if filled else way.changes
            if any(heldfrom._touches_path(change, chain[0]) for change in after):  # type: ignore[arg-type]
                return True
        return False

    def _function_at(self, file: str, line: int) -> Optional[ast.FunctionDef | ast.AsyncFunctionDef]:
        tree = self.trees.get(file)
        if tree is None:
            return None
        found = mustprints._function_at(tree, line)
        return found if isinstance(found, (ast.FunctionDef, ast.AsyncFunctionDef)) else None

    # -- one way ------------------------------------------------------------------------------------------------

    def _judge_way(
        self,
        arm: _Point,
        arm_runs: list[tuple[sql.Execution, sqltext.SqlWrite]],
        key: str,
        point: _Point,
        handed: Optional[ast.Call],
        way: HeldSource,
    ) -> Optional[tuple[str, bool, set[str]]]:
        """``(the key tie, locked, what may run between)`` for one way of the arm's value, None where the read's
        row is not shown to be the arm's."""
        owner, _sep, line = way.name.partition(":")[2].rpartition("@")
        read_file = owner.partition("::")[0]
        read_func = self._function_at(read_file, int(line))
        if read_func is None:
            return None
        read_runs = [run for run in sql.executions(read_func) if run.call.lineno == int(line)]
        read_statement = _statement_of(read_runs[0].call) if read_runs else None
        if read_statement is None:
            return None
        # Where the read is met in the reading function: itself, or the call its way came back through.
        came = None
        if way.route:
            came_file, _sep, came_line = way.route[0].rpartition(":")
            if came_file != point.file:
                return None
            came = _call_at(point.func, int(came_line), read_func.name)
            if came is None:
                return None
        met = _statement_of(came) if came is not None else read_statement
        if met is None or (came is None and read_func is not point.func):
            return None
        # The key: what fills the read's and the arm's, as the reading function spells it.
        read_keys = {
            _read_key_fill(read_func, run, key, came) for run in read_runs
        }
        arm_keys = {_arm_key_fill(arm.func, run, write, key, handed) for run, write in arm_runs}
        if None in read_keys or None in arm_keys or len(read_keys | arm_keys) != 1:
            return None
        (tie,) = read_keys | arm_keys
        assert tie is not None
        root = pathcond.chain_root(ast.parse(tie, mode="eval").body)
        until = point.statement
        if root is None or _bound_between(point.func, root, met, until):
            return None
        locked = self._locked(read_func, read_runs, came, arm, handed, point, met)
        between = self._between(arm, arm_runs, read_func, read_statement, way, point, met, until, came)
        where = f"{point.file}:{met.lineno}" if came is not None else f"{read_file}:{read_statement.lineno}"
        return f"{tie} at {where} and {point.file}:{until.lineno}", locked, between

    def _locked(
        self,
        read_func: ast.FunctionDef | ast.AsyncFunctionDef,
        read_runs: list[sql.Execution],
        came: Optional[ast.Call],
        arm: _Point,
        handed: Optional[ast.Call],
        point: _Point,
        met: ast.stmt,
    ) -> bool:
        """Whether every text of the read that may run on the arm's pass takes the row's lock."""
        locking = [run for run in read_runs if transactions.lock_of(run.sql)[2]]
        if len(locking) == len(read_runs):
            return True
        if not locking:
            return False
        pieces: list[ast.stmt] = []
        for run in locking:
            held = _FOR_UPDATE.search(run.sql)
            if held is None:
                return False
            for start, end, way_of in run.pieces:
                if start <= held.start() < end:
                    pieces += [one for one in way_of if isinstance(one, ast.stmt) and pathcond.enclosing_function(one) is read_func]
        if not pieces:
            return False
        flags = _bool_parameters(read_func)
        tested = {
            one.id
            for piece in pieces
            for test, _keeps in pathcond._tests_on(piece, read_func)
            for one in walk(test)
            if isinstance(one, ast.Name) and one.id in flags
        }
        if len(tested) != 1:
            return False
        (flag,) = tested
        # The arm's flag: the same parameter where the read is the arm's function's own, else the one handed the
        # same name at the two calls.
        arm_flag = flag
        if read_func is not arm.func:
            name = _handed_name(came, read_func, flag) if came is not None else None
            if name is None or _bound_between(point.func, name, met, point.statement):
                return False
            arm_flag = next(
                (one for one in _bool_parameters(arm.func) if handed is not None and _handed_name(handed, arm.func, one) == name),
                "",
            )
            if not arm_flag:
                return False
        for value in (True, False):
            if pathcond.ruled_out_by(arm.statement, arm.func, {arm_flag: value}):
                continue
            if not all(pathcond.runs_by(piece, read_func, {flag: value}) for piece in pieces):
                return False
        return True

    def _between(
        self,
        arm: _Point,
        arm_runs: list[tuple[sql.Execution, sqltext.SqlWrite]],
        read_func: ast.FunctionDef | ast.AsyncFunctionDef,
        read_statement: ast.stmt,
        way: HeldSource,
        point: _Point,
        met: ast.stmt,
        until: ast.stmt,
        came: Optional[ast.Call],
    ) -> set[str]:
        """``file:line what`` of each commit, rollback, write of the column or call reaching the database that may
        run on the pass from the read to the arm."""
        column = way.column
        found: set[str] = set()
        arm_lines = {run.call.lineno for run, _write in arm_runs}
        stretches: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, ast.stmt, list[ast.stmt]]] = []
        if came is not None:
            returns: list[ast.stmt] = [
                one
                for one in walk(read_func)
                if isinstance(one, ast.Return)
                and pathcond.enclosing_function(one) is read_func
                and f"{_file_of(self.trees, read_func)}:{one.lineno}" in way.chosen
            ]
            stretches.append((_file_of(self.trees, read_func), read_func, read_statement, returns or [one for one in walk(read_func) if isinstance(one, ast.Return)]))
        stretches.append((point.file, point.func, met, [until]))
        if point.func is not arm.func:
            first = arm.func.body[0]
            stretches.append((arm.file, arm.func, first, [arm.statement]))
        for file, func, start, ends in stretches:
            if transactions.commits_below(func) is None:
                found.add(f"{file}:{func.lineno} commit")  # as a with is left: nothing says where
            for statement, what in self._may_change(file, func, column, arm_lines):
                if statement is start or any(statement is end for end in ends):
                    continue
                if not (reaching_from(start, statement, []) or statement is start):
                    continue
                if not any(reaching_from(statement, end, []) for end in ends):
                    continue
                if all(runs_decided_against(func, statement, end) for end in ends):
                    continue
                found.add(f"{file}:{statement.lineno} {what}")
        return found

    def _may_change(
        self, file: str, func: ast.FunctionDef | ast.AsyncFunctionDef, column: str, skip: set[int]
    ) -> list[tuple[ast.stmt, str]]:
        """The statements of *func* that may end the transaction or change *column* (``table.column``): a commit, its
        own or below a call (a statement runner's: ``querySQLS``), or a rollback, a run writing it, a call reaching the
        database that is no run, fetch or commit of its own."""
        table, _sep, field = column.partition(".")
        _begins, _commits, rollbacks = transactions._ends_of(func)
        commits = transactions.commit_statements(func)
        found: list[tuple[ast.stmt, str]] = [(one, "commit") for one in commits] + [(one, "rollback") for one in rollbacks]
        ended = {id(one) for one, _what in found}
        for run in sql.executions(func):
            if run.call.lineno in skip:
                continue
            if any(
                write.table.rpartition(".")[2].lower() == table and (not write.columns or field in {one.lower() for one in write.columns})
                for write in sqltext.writes(run.sql)
            ):
                statement = _statement_of(run.call)
                if statement is not None:
                    found.append((statement, "write"))
        for node in walk(func):
            if not isinstance(node, ast.Call) or pathcond.enclosing_function(node) is not func:
                continue
            statement = _statement_of(node)
            # The function's own statements and fetches (a write among them is read above) and its commits are no
            # call into another's.
            if statement is None or id(statement) in ended or self.record.is_database(file, node):
                continue
            if self._reaches_database(file, func, node):
                found.append((statement, "call"))
        return found

    def _reaches_database(self, file: str, func: ast.AST, call: ast.Call) -> bool:
        placed = self.calls.callees(file, func, call)
        # The reach record spells a method with its class (``file::Class.method``).
        owners = [f"{target.file}::{pathcond.qualified_name(target.func)}" for target in placed.targets]
        owners = [one for one in owners if one in self.record.rows]
        if not owners:
            return False
        return any(self.record.rows[owner].database for owner, _cls in self.record.closure(owners))


# -- helpers --------------------------------------------------------------------------------------------------------


def _at(span: Any) -> tuple[str, int, int, int, int]:
    return span.module.path, span.line, span.col, span.end_line, span.end_col


def _at_node(file: str, node: ast.expr | ast.stmt) -> tuple[str, int, int, int, int]:
    return file, node.lineno, node.col_offset, node.end_lineno or 0, node.end_col_offset or 0


def _binds(statement: ast.stmt) -> list[tuple[str, ast.expr]]:
    """What *statement* puts into a map of binds, by the bind: ``var_map[":status"] = v``, or each such entry of the
    display bound to the name (``var_map = {":jediTaskID": i, ":status": v}``) that no later one may write over: the
    last of a key, with no ``**`` and no key computed after it."""
    if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
        return []
    target, value = statement.targets[0], statement.value
    if isinstance(target, ast.Subscript):
        given: list[tuple[Optional[ast.expr], ast.expr]] = [(target.slice, value)]
    else:
        given = list(zip(value.keys, value.values, strict=True)) if isinstance(value, ast.Dict) else []
    found: dict[object, ast.expr] = {}
    for key, one in given:
        if not isinstance(key, ast.Constant):
            found.clear()  # it may be any of those before it
        else:
            found[key.value] = one
    return [(key, one) for key, one in found.items() if isinstance(key, str) and key.startswith(":")]


def _bound(statement: ast.stmt, outcome: str) -> list[tuple[str, ast.expr]]:
    """The binds of an SQL arm's statement whose value is the arm's runtime outcome, each with it: ``:status`` with
    ``original_task_spec.status`` where the outcome is ``runtime(original_task_spec.status)``."""
    return [(bind, value) for bind, value in _binds(statement) if outcome == f"runtime({ast.unparse(value)})"]


def runs_decided_against(func: ast.AST, point: ast.stmt, site: ast.stmt) -> bool:
    from bamboo.codemap.panda import runs

    return runs._decided_against(func, point, site)


def _file_of(trees: dict[str, ast.AST], func: ast.AST) -> str:
    root: Any = func
    while getattr(root, "parent", None) is not None:
        root = root.parent
    return next((file for file, tree in trees.items() if tree is root), "")


def _named_store(
    func: ast.FunctionDef | ast.AsyncFunctionDef, statement: ast.Assign
) -> Optional[tuple[ast.expr, ast.Assign, list[str]]]:
    """For an arm binding a name (``jobStatus = oldJobStatus``), its value, the one bind store of *func* handing
    the name on (``varMap[":jobStatus"] = jobStatus``) that the arm's binding reaches with the name bound again on no
    way between, and the binds it hands it on as; None where the arm binds no name or no such store, or several, is
    found."""
    if len(statement.targets) != 1 or not isinstance(statement.targets[0], ast.Name):
        return None
    name = statement.targets[0].id
    sites = [one.site for one in pathcond.bindings(func, name) if not one.nested]
    stores = [
        (node, binds)
        for node in walk(func)
        if isinstance(node, ast.Assign)
        and (binds := [bind for bind, value in _binds(node) if isinstance(value, ast.Name) and value.id == name])
        and pathcond.leads_to(statement, node)
        and all(one is statement for one in reaching_from(statement, node, sites))
    ]
    if len(stores) != 1:
        return None
    ((store, binds),) = stores
    return statement.value, store, binds


def _direct(value: ast.expr) -> bool:
    """Whether *value* is a name or a chain of fields off one (``original_task_spec.status``)."""
    while isinstance(value, ast.Attribute):
        value = value.value
    return isinstance(value, ast.Name)


def _computed(way: HeldSource) -> bool:
    """Whether *way*'s value is made from its end, not the end's own: through a call or an operator
    (``status_text = f"{original_task_spec.status}"``).  A change on the end's object is read apart
    (:meth:`_Judge._field_touched`)."""
    return bool(way.through)


def _field_steps(steps: Iterable[str]) -> bool:
    """Whether *steps* are fields alone (``.status``), as an object's field the arm writes back is read: an element
    (``[*]``) or an item is no one row's column."""
    return all(re.fullmatch(r"\.[A-Za-z_][A-Za-z0-9_]*", step) for step in steps)


def _statement_of(node: Optional[ast.AST]) -> Optional[ast.stmt]:
    if node is None:
        return None
    if isinstance(node, ast.stmt):
        return node
    return next((one for one in pathcond.ancestors(node) if isinstance(one, ast.stmt)), None)


def _arm_runs(
    func: ast.FunctionDef | ast.AsyncFunctionDef, statement: ast.Assign, bind: str, column: str
) -> list[tuple[sql.Execution, sqltext.SqlWrite]]:
    """Each run *statement* fills *bind* for (:func:`_binds`), with its write of *column*: the store reaching the run,
    the run's ``SET`` giving *column* that bind."""
    target = statement.targets[0]
    held = target.value if isinstance(target, ast.Subscript) else target
    if not isinstance(held, ast.Name):
        return []
    varmap = held.id
    found = []
    for run in sql.executions(func):
        if run.varmap != varmap:
            continue
        if not any(one.site is statement for one in sql.bound_values(func, varmap, bind, at=run.call)):
            continue
        for write in sqltext.writes(run.sql):
            given = {name.lower(): value for name, value in write.columns.items()}.get(column)
            if write.kind == "update" and given is not None and given.kind == "bind" and given.text == bind:
                found.append((run, write))
    return found


def _read_key_fill(
    func: ast.FunctionDef | ast.AsyncFunctionDef, run: sql.Execution, key: str, came: Optional[ast.Call]
) -> Optional[str]:
    """What fills the read's ``<key> = :bind``, as the reading function spells it: the expression in its own
    function, or -- read in a callee -- what the call it came back through hands the parameter filling it."""
    clauses = sqltext.where_clauses(run.sql)
    if not clauses or run.varmap is None:
        return None
    terms = sqltext._keys("WHERE " + clauses[0], set())
    bind = next((one for column, one in terms.items() if column.lower() == key), None)
    if bind is None:
        return None
    filled = sql.bound_values(func, run.varmap, bind, at=run)
    if len({ast.unparse(one.value) for one in filled}) != 1:
        return None
    value = filled[0].value
    if came is None:
        return ast.unparse(value) if pathcond.chain_root(value) is not None else None
    if not isinstance(value, ast.Name) or not _parameter_at(func, value):
        return None
    return _handed_name(came, func, value.id)


def _arm_key_fill(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
    run: sql.Execution,
    write: sqltext.SqlWrite,
    key: str,
    handed: Optional[ast.Call],
) -> Optional[str]:
    bind = next((one for column, one in write.keys.items() if column.lower() == key), None)
    if bind is None or run.varmap is None:
        return None
    filled = sql.bound_values(func, run.varmap, bind, at=run)
    if len({ast.unparse(one.value) for one in filled}) != 1:
        return None
    value = filled[0].value
    if handed is None:
        return ast.unparse(value) if pathcond.chain_root(value) is not None else None
    if not isinstance(value, ast.Name) or not _parameter_at(func, value):
        return None
    return _handed_name(handed, func, value.id)


def _parameter_at(func: ast.FunctionDef | ast.AsyncFunctionDef, name: ast.Name) -> bool:
    """Whether the bare *name* holds the parameter of its name where it is read: no binding of the function's but the
    parameter list reaches it."""
    sites = [one.site for one in pathcond.bindings(func, name.id) if not one.nested]
    return list(reaching(name, [func.args, *sites])) == [func.args]


def _bool_parameters(func: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    args = func.args
    return {
        one.arg
        for one in [*args.posonlyargs, *args.args, *args.kwonlyargs]
        if isinstance(one.annotation, ast.Name) and one.annotation.id == "bool"
    }


def _handed(call: ast.Call, callee: ast.FunctionDef | ast.AsyncFunctionDef, parameter: str) -> Optional[ast.expr]:
    """What *call* hands *callee*'s *parameter*: by keyword, or by position (``self`` not counted for a method called
    on a receiver); None where a star may move it or nothing is handed."""
    given = next((one.value for one in call.keywords if one.arg == parameter), None)
    if given is not None:
        return given
    names = [one.arg for one in [*callee.args.posonlyargs, *callee.args.args]]
    if names and names[0] in ("self", "cls") and isinstance(call.func, ast.Attribute):
        names = names[1:]
    if parameter not in names:
        return None
    index = names.index(parameter)
    if index >= len(call.args) or any(isinstance(one, ast.Starred) for one in call.args[: index + 1]):
        return None
    return call.args[index]


def _handed_name(call: ast.Call, callee: ast.FunctionDef | ast.AsyncFunctionDef, parameter: str) -> Optional[str]:
    given = _handed(call, callee, parameter)
    return given.id if isinstance(given, ast.Name) else None


def _call_at(func: ast.AST, line: int, name: str) -> Optional[ast.Call]:
    """The one call of *func*'s own on *line* (its first line) of a function named *name*."""
    found = [
        node
        for node in walk(func)
        if isinstance(node, ast.Call)
        and node.lineno == line
        and pathcond.enclosing_function(node) is func
        and (node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")) == name
    ]
    return found[0] if len(found) == 1 else None


def _bound_between(func: ast.AST, name: str, start: ast.stmt, end: ast.stmt) -> bool:
    """Whether a binding of *name* in *func* may run on a way from *start* to *end*, other than *start* itself."""
    sites = [one.site for one in pathcond.bindings(func, name) if not one.nested]
    return any(site is not start for site in reaching_from(start, end, sites))
