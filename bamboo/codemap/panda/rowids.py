"""Whether a call that records a status is handed the id of the row the status was written to (HistoryOf.recorded's
``row_not_shown``; R1929, R1935; design_v39 section 2).

``registerTaskInOneShot_JEDI`` runs ``UPDATE .. WHERE jediTaskID=:jediTaskID`` with its parameter ``jediTaskID``, and
hands the recorder ``taskSpec.jediTaskID``: that both name one task rests on its callers.  :meth:`RowIds.why` compares
the value the statement binds to the identity column with the value handed on, and shows them one by

- **one name**: ``jediTaskID`` in both places;
- **the object's identity**: the run is handed ``job.valuesMap(..)``, or a dict bound to it whose identity key, if
  stored again, is stored from ``job.PandaID``, and the recorder ``job.PandaID``; or both are ``job.PandaID``;
- **an object filled from the row the id names**: ``job.pack(row)``, *row* fetched from a statement that names its rows
  by ``n`` in every text it may run, no part of its WHERE filled in by the code; the one place is ``n``, the other
  ``job.PandaID``.

A value read in one place is that of another only where, on every way there, nothing of the def bound the name or the
object again, or stored its identity, since the last reading (:meth:`RowIds._kept`): a dict or an object filled in an
earlier turn of a loop does not pass, nor does a call after a loop each turn of which wrote another row.

Taken as it stands in PanDA: ``valuesMap`` gives a new dict that holds the identity under its own key, and the id is the
recorder's first argument; were it another, the values compared would be two and the pair not shown.  **Not read**, with
what the pairs shown on pins s and j have of it: a store of the identity by a function the object is handed to (81 / 81
calls hand it on, none stores it); a statement that a function called between a run and its fetch runs on that cursor
(3 / 3 fetches, no call between); a store through another name the def binds to the object (18 / 18 pairs have an
object, none has such a name).  All else is not shown, with why.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Optional

from bamboo.codemap.core import calls as C
from bamboo.codemap.core import pathcond
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.keys import Module, SiteKey, from_json
from bamboo.codemap.core.reaching import reaching
from bamboo.codemap.core.view import Sites
from bamboo.codemap.panda import flow, moves, transactions
from bamboo.codemap.panda.bindfills import HOLE, NO_WRITE, NOT_NEW, BindFills
from bamboo.codemap.sql.statement import Statement, statement_from_json, where_is_filled

#: Why a pair is not shown: two ids nothing ties; one id that may have changed between; what stands under the bind is
#: not read; the code fills a part of the WHERE (``updateTask_JEDI`` makes it of the *criteria* its caller hands); the
#: statement holds the id to no one bind (``RETURNING PandaID INTO``: the database gives it).
ANOTHER, AGAIN = "another id", "the id is bound or stored again"
VALUE_NOT_READ = "the value of the row's id is not read"
FILLED, NO_BIND = "the code fills a part of the WHERE", "the statement's id is no bind"
WHYS = (ANOTHER, AGAIN, VALUE_NOT_READ, FILLED, NO_BIND)

#: What a dict made by ``job.valuesMap(..)`` lacks to :mod:`panda.bindfills`, and nothing else may.
_OF_A_VALUES_MAP = {NOT_NEW, NO_WRITE, HOLE}

_READS_A_DICT = ("copy", "get", "items", "keys", "values")

#: What stores an attribute it is told the name of, of its first argument; and an object's own ways past its class.
_BY_NAME = ("setattr", "delattr", "vars", "__setattr__", "__delattr__")
_BY_THE_OBJECT = ("__dict__", "__setattr__", "__delattr__", "__setstate__")

_Function = ast.FunctionDef | ast.AsyncFunctionDef


@dataclass(frozen=True)
class _Id:
    """An id as the def has it: what the variable *name* holds, or the identity of the object it holds."""

    name: str
    of_object: bool


class RowIds:
    """The comparison over one build.  *statements*: every text a run may run, () where not every one is read.
    *ids*: the bind a text gives the identity column, or names its rows by; None where it is no one bind."""

    def __init__(self, fills: BindFills, attribute: str, statements: Callable[[SiteKey], Sequence[Statement]],
                 ids: Callable[[Statement], Optional[str]],
                 site_of: Callable[[ast.Call], SiteKey]) -> None:  # fmt: skip
        self.fills, self.attribute, self.statements = fills, attribute, statements
        self.ids, self.site_of = ids, site_of

    def why(self, func: _Function, run: ast.Call, record: ast.Call) -> str:
        """Why the row *record* is handed is not shown to be the one *run* writes; "" where it is."""
        handed, texts = self._read(record.args[0]) if record.args else None, self.statements(self.site_of(run))
        if not texts:
            return VALUE_NOT_READ
        for text in texts:
            written, why = self._written(func, run, text)
            if why:
                return why
            found = [self._compared(func, one, handed, _at(run), _at(record)) if handed is not None else ANOTHER
                     for one in written]  # fmt: skip
            if not found or any(found):
                return next(filter(None, found), VALUE_NOT_READ)
        return ""

    # --- the ids ---

    def _read(self, node: ast.expr) -> Optional[_Id]:
        if isinstance(node, ast.Name):
            return _Id(node.id, False)
        if isinstance(node, ast.Attribute) and node.attr == self.attribute and isinstance(node.value, ast.Name):
            return _Id(node.value.id, True)
        return None

    def _written(self, func: _Function, run: ast.Call, text: Statement) -> tuple[list[_Id], str]:
        """The ids, as the def has them at *run*, that *text* may name its row by; or why they are not read."""
        if where_is_filled(text.text):
            return [], FILLED
        bind = self.ids(text)
        if bind is None:
            return [], NO_BIND
        found = self._filled(func, run, text, bind)
        if found is None:
            return [], VALUE_NOT_READ
        ids, places = found
        return (ids, "") if all(self._kept(func, one, places, _at(run)) for one in ids) else ([], AGAIN)

    def _filled(self, func: _Function, run: ast.Call, text: Statement,
                bind: str) -> Optional[tuple[list[_Id], list[ast.stmt]]]:  # fmt: skip
        """What may stand under *bind* when *text* runs, and the statements that put it there; None where it is not
        read whole."""
        given = run.args[1] if len(run.args) > 1 else None
        whole = _values_map(given)
        if whole is not None:
            return [_Id(whole, True)], [_at(run)]
        got = self.fills.of(text, bind)
        # the value, and whether the key is this one for certain
        values = [(self.fills.flow._expr(one.value), one.key is None) for one in got.fills]
        read = [self._read(value) for value, _sure in values]
        ids, stores = [one for one in read if one is not None], [_at(value) for value, sure in values if sure]
        if len(ids) < len(read) or set(got.why) - _OF_A_VALUES_MAP:
            return None
        if got.whole:
            return ids, stores
        # a dict bound to ``job.valuesMap(..)`` alone: the object's own identity too where a way comes past no store.
        # A key no store of the def spells is no key to bindfills, so what may change it unseen is asked here.
        held = pathcond.bindings(func, given.id) if isinstance(given, ast.Name) else []
        if not isinstance(given, ast.Name) or reaching(
                _at(run), _any_key_changes(func, given.id), [one.site for one in held]):  # fmt: skip
            return None
        bound = [one for one in held if reaching(_at(run), [one.site], [two.site for two in held if two is not one])]
        owner, site = (_values_map(bound[0].value), bound[0].site) if len(bound) == 1 else (None, None)
        if owner is None or not isinstance(site, ast.stmt):
            return None
        own = [_Id(owner, True)] if reaching(_at(run), [site], stores) else []
        return [*ids, *own], [*stores, site]

    # --- whether two of them are one ---

    def _compared(self, func: _Function, written: _Id, handed: _Id, run: ast.stmt, record: ast.stmt) -> str:
        """Why *written*, as it is at *run*, is not shown to be *handed*, as it is at *record*; "" where it is: one of
        them is the other at one of the two places, and keeps its value to the other place."""
        if written == handed or self._of_one_row(func, written, handed, run):
            return AGAIN if self._moved_on(func, handed, run, record) else ""
        tied = self._of_one_row(func, written, handed, record) and not self._moved_on(func, written, run, record)
        return "" if tied else ANOTHER

    def _kept(self, func: _Function, one: _Id, places: Sequence[ast.stmt], at: ast.stmt) -> bool:
        """Whether *one* is at *at* what it was when the last of *places* ran, and every way there runs one."""
        changes = [site for site in self._changes(func, one) if all(site is not two for two in places)]
        return any(at is two for two in places) or not reaching(at, [func.args, *changes], places)

    def _moved_on(self, func: _Function, one: _Id, run: ast.stmt, record: ast.stmt) -> bool:
        """Whether *one* may be another value where *record* runs than where *run* did: changed between the two, or in a
        loop round the run alone that turns again after it: *record* behind the loop names the last turn's row."""
        changes, turns = self._changes(func, one), flow.turn_loops(run, record)
        again = [loop for loop in flow.loops_around(run)
                 if reaching(loop.body[0], [run], once=turns)]  # type: ignore[attr-defined]  # fmt: skip
        return flow.changed_between(run, record, changes) or any(
            loop is two for site in changes for loop in (site, *flow.loops_around(site)) for two in again)

    def _changes(self, func: _Function, one: _Id) -> list[ast.AST]:
        """The places of the def that may give *one* another value."""
        sites = [held.site for held in pathcond.bindings(func, one.name)]
        return [*sites, *(_at(node) for node in C.own_nodes(func) if self._stores(node, one.name))] if (
            one.of_object) else sites  # fmt: skip

    def _stores(self, node: ast.AST, name: str) -> bool:
        """Whether *node* stores the identity of the object *name*, or may: ``job.PandaID = ..``, ``job.pack(..)``,
        ``setattr(job, ..)``, ``object.__setattr__(job, ..)``, ``job.__dict__``."""
        if isinstance(node, ast.Attribute):
            if node.attr in _BY_THE_OBJECT and isinstance(node.value, ast.Name) and node.value.id == name:
                return True
            return isinstance(node.ctx, (ast.Store, ast.Del)) and self._read(node) == _Id(name, True)
        if not isinstance(node, ast.Call):
            return False
        called = node.func.id if isinstance(node.func, ast.Name) else (
            node.func.attr if isinstance(node.func, ast.Attribute) else "")  # fmt: skip
        by_name = called in _BY_NAME and bool(node.args) and self._read(node.args[0]) == _Id(name, False)
        return by_name or _packed(node) == name

    def _of_one_row(self, func: _Function, one: _Id, two: _Id, at: ast.stmt) -> bool:
        """Whether, where *at* reads them, one of the two is an object filled from the row that the other, a name,
        names.  A way on which the object is None does not run *at*: a constant has no identity to read."""
        if one.of_object == two.of_object:
            return False
        thing, name = (one, two) if one.of_object else (two, one)
        none = [held.site for held in pathcond.bindings(func, thing.name)
                if isinstance(held.site, ast.stmt) and isinstance(held.value, ast.Constant)]  # fmt: skip
        return any(all(self._kept(func, held, [_at(pack), *none], at) for held in (thing, name))
                   and self._fetched_by(func, pack, name)
                   for pack in _calls(func) if _packed(pack) == thing.name)  # fmt: skip

    def _fetched_by(self, func: _Function, pack: ast.Call, name: _Id) -> bool:
        """Whether the row *pack* is handed is one that a run names by *name*, as it is where *pack* runs: ``res``, or
        ``res[0]``, bound to what the run's fetch gave."""
        row = pack.args[0] if pack.args else None
        root = row.value if isinstance(row, ast.Subscript) else row
        bound = pathcond.bindings(func, root.id) if isinstance(root, ast.Name) else []
        near = [one for one in bound if reaching(_at(pack), [one.site], [x.site for x in bound if x is not one])]
        fetch = near[0].value if len(near) == 1 and not near[0].unpacked else None
        if not (isinstance(fetch, ast.Call) and isinstance(fetch.func, ast.Attribute)
                and fetch.func.attr in ("fetchone", "fetchall")):  # fmt: skip
            return False
        cursor = ast.dump(fetch.func.value)
        runs = {id(_at(one)): one for one in _calls(func) if isinstance(one.func, ast.Attribute)
                and one.func.attr in ("execute", "executemany") and ast.dump(one.func.value) == cursor}  # fmt: skip
        last = reaching(_at(fetch), [_at(one) for one in runs.values()])
        if len(last) != 1:
            return False
        run = runs[id(last[0])]
        texts = self.statements(self.site_of(run))
        return bool(texts) and self._kept(func, name, [_at(run)], _at(pack)) and all(
            set(self._written(func, run, one)[0]) == {name} for one in texts)  # fmt: skip


def _at(node: ast.AST) -> ast.stmt:
    """The statement of the def that *node* is in."""
    found = transactions._statement_of(node)
    assert found is not None  # every node handed here is of a def's body
    return found


def _calls(func: _Function) -> Iterator[ast.Call]:
    return (one for one in C.own_nodes(func) if isinstance(one, ast.Call))


def _any_key_changes(func: _Function, name: str) -> list[ast.stmt]:
    """Where the def may change a key it does not spell of the dict *name*: ``d[k] = ..``, ``d.update(..)``."""
    found = []
    for node in C.own_nodes(func):
        up = getattr(node, "parent", None)
        if isinstance(up, (ast.Subscript, ast.Attribute)) and isinstance(node, ast.Name) and node.id == name:
            by_key = isinstance(up, ast.Subscript) and not (
                isinstance(up.slice, ast.Constant) or isinstance(up.ctx, ast.Load))  # fmt: skip
            if by_key or (isinstance(up, ast.Attribute) and up.attr not in _READS_A_DICT):
                found.append(_at(node))
    return found


def _packed(call: ast.Call) -> Optional[str]:
    """The object of ``x.pack(..)``, which fills it from a row, by its name."""
    return call.func.value.id if isinstance(call.func, ast.Attribute) and call.func.attr == "pack" and (
        isinstance(call.func.value, ast.Name)) else None  # fmt: skip


def _values_map(node: Optional[ast.expr]) -> Optional[str]:
    """The object of ``x.valuesMap(..)``, by its name."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "valuesMap" and (
            isinstance(node.func.value, ast.Name)):  # fmt: skip
        return node.func.value.id
    return None


def of_build(fragment: Any, sites: Sites) -> Callable[[str], Optional[Callable[[_Function, ast.Call, ast.Call], str]]]:
    """For a build's *fragment*, by the class whose status is recorded: :meth:`RowIds.why`; None for a class whose rows
    are not named by one column, the same in each of its tables."""
    index = sites.index
    assert index is not None
    fills = BindFills.of_fragment(fragment, sites)
    held = {(one.key.site, one.key.text): one for one in map(statement_from_json, fragment.statements)}
    texts = {_site(run["site"]): [
        held[_site(one["statement"]["site"]), one["statement"]["text"]] for one in run["statements"]]
        for run in fragment.statement_runs if run["complete"]}  # fmt: skip
    wheres = {(_site(one["key"]["site"]), one["key"]["text"]): one["where"] for one in fragment.statements}
    given: dict[tuple[SiteKey, str, str], Optional[str]] = {
        (_site(one["statement"]["site"]), one["statement"]["text"], str(column["column"]).lower()):
        one["value"].get("bind") for one in fragment.writes if "statement" in one
        for column in one.get("columns") or ()}  # fmt: skip

    def of_class(cls: str) -> Optional[Callable[[_Function, ast.Call, ast.Call], str]]:
        named = {(tuple(one.identity), tuple(one.identity_attrs)) for one in fragment.tables
                 if one.rows_of == cls and one.identity}  # fmt: skip
        if len(named) != 1 or len(next(iter(named))[0]) != 1:
            return None
        identity, attributes = next(iter(named))
        column, attribute = identity[0], attributes[0].rpartition(".")[2]

        def bind_of(statement: Statement) -> Optional[str]:
            site, text = statement.key.site, statement.key.text
            if (site, text, column) in given:
                return given[site, text, column]
            return moves.bound_to(wheres[site, text], column, [one.table.name for one in statement.tables])

        def why(func: _Function, run: ast.Call, record: ast.Call) -> str:
            module = getattr(getattr(index.record_of(func), "key", None), "module", None)
            assert isinstance(module, Module)
            return RowIds(fills, attribute, lambda site: texts.get(site, ()), bind_of,
                          lambda call: SiteKey(span_of(module, call), "call")).why(func, run, record)  # fmt: skip

        return why

    return of_class


def _site(value: Any) -> SiteKey:
    site = from_json(value, "SiteKey")
    assert isinstance(site, SiteKey)
    return site
