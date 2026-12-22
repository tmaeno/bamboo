"""The statements where a function moves a row -- exitkeeps' arms under the home (M2a step 7 batch 1, items 84 + 85;
design_switch1 d3, the auditor's R1251 / R1255 - R1259 / R1285 - R1288).

An arm is where the row is written (the querier's answer to R1251: a pass that ran no arm did not move the row): for
every Write that may move a row, the statement it is written at -- its ``runs_at`` where it is set (a deferred put
runs at the bulk run), else its site.  "May move a row" is writers_of's own answer (panda.writes.writers_of), asked
for every column attribute of every class with columns, and every SQL Write of a row-writing kind:

- the classes with columns are the tables' ``rows_of`` and learned ``spec_class`` (writers_of's tables until M3, spec
  1275);
- a class's column attributes asked: every attribute name stored on its family (its MRO and the classes below it by
  the corpus's class order), the old junctions' subject attributes, the class's own declared ``_attributes``, and the
  names of class-less stores that are one of those or a column a Write names on its tables -- writers_of itself does
  not say which names are columns; this is the asker's rule (R1257 / R1259);
- an SQL Write of a :data:`~bamboo.codemap.panda.writes.ROW_WRITES` kind, a delete included: writers_of leaves a
  delete to moving_off (R760 8), but a delete moves the row, so it is an arm;
- a role in :data:`~bamboo.codemap.panda.writes.NOT_WRITERS` is no arm.

Each arm carries the keys it writes: ``table.column`` for an SQL Write (``table.open`` for an open column list, the
table alone for a delete), ``Class.attribute`` for a store, the class as writers_of was asked of it.  A Write record
the key reader refuses is no arm: its function is named, so exitkeeps stops it (``arm-record-unread``)."""

from __future__ import annotations

import ast
import json
from collections import defaultdict
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Optional, cast

from bamboo.codemap.core import keys as K
from bamboo.codemap.core.bases import ClassBases
from bamboo.codemap.core.calls import def_name
from bamboo.codemap.panda import mustprints
from bamboo.codemap.panda import writes as W


@dataclass
class Arm:
    """One statement of a function where a row is written: its lines (the Writes' lines at it) and its keys."""

    path: str
    func: ast.AST
    statement: ast.stmt
    lines: set[int] = field(default_factory=set)
    keys: dict[int, set[str]] = field(default_factory=dict)  # line -> the keys the Writes at that line write


@dataclass
class HomeArms:
    """Every function's arms (by ``id`` of the statement), and the functions holding a refused Write record."""

    arms: dict[int, Arm] = field(default_factory=dict)
    unread: dict[str, set[int]] = field(default_factory=dict)  # owner -> the refused records' lines


def statement_at(trees: dict[str, ast.AST], path: str, line: int) -> tuple[Optional[ast.AST], Optional[ast.stmt]]:
    """The function holding *line* of *path* and its statement there; (None, None) at module level or unread."""
    tree = trees.get(path)
    if tree is None:
        return None, None
    mustprints._parented(tree)
    func = mustprints._function_at(tree, line)
    if func is None:
        return None, None
    return func, mustprints._statement_at(func, line)


def owner_of(path: str, func: ast.AST) -> str:
    """exitkeeps' owner spelling: ``file::`` and the def's name (core.calls.def_name)."""
    return f"{path}::{def_name(func)}"


def _span(key: dict[str, Any]) -> Any:
    return key.get("span", key)


def declared_attributes(tree: Optional[ast.AST], qualname: str) -> set[str]:
    """The names a class declares in its own ``_attributes`` tuple or list; empty where it has none."""
    node: Optional[ast.AST] = tree
    for part in qualname.split("."):
        node = next((one for one in getattr(node, "body", []) if isinstance(one, ast.ClassDef) and one.name == part),
                    None)  # fmt: skip
        if node is None:
            return set()
    for one in node.body:  # type: ignore[union-attr]
        if isinstance(one, ast.Assign) and any(getattr(t, "id", None) == "_attributes" for t in one.targets):
            if isinstance(one.value, (ast.Tuple, ast.List)):
                return {e.value for e in one.value.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
    return set()


def home_arms(fragment: Any, trees: dict[str, ast.AST], bases: Optional[ClassBases]) -> HomeArms:
    """The arms of *fragment*'s Writes (the module docstring's rule), *bases* the build's class orders, the ones its
    Writes and class families were read by; without them each class is its own family."""
    mro: Callable[[K.DefKey], Optional[list[K.DefKey]]] = bases.order if bases is not None else lambda cls: None
    runs_as: Callable[[K.DefKey], tuple[list[K.DefKey], list[K.DefKey]]] = (
        bases.below if bases is not None else lambda cls: ([cls], []))  # fmt: skip
    found = HomeArms()
    stores: list[tuple[int, SimpleNamespace]] = []
    for index, row in enumerate(fragment.writes):
        if "statement" in row:
            continue
        try:
            attribute = K.from_json(row["attribute"], "AttributeKey") if row.get("attribute") else None
            owner = K.from_json(row["owner"], "Owner") if row.get("owner") else None
        except Exception:  # a record the key reader refuses: never an arm; its function is stopped
            span = _span(row["site"])
            func, _statement = statement_at(trees, span["module"]["path"], span["line"])
            if func is not None:
                found.unread.setdefault(owner_of(span["module"]["path"], func), set()).add(span["line"])
            continue
        stores.append((index, SimpleNamespace(role=row.get("role"), statement=None, kind=row.get("kind"), columns=[],
                                              attribute=attribute, name=row.get("name"), owner=owner, table=None)))
    classes_found = {o.attribute.owner for _i, o in stores if o.attribute is not None
                     and isinstance(o.attribute.owner, K.DefKey)} | {o.owner for _i, o in stores
                                                                      if isinstance(o.owner, K.DefKey)}
    tables_of: dict[str, set[str]] = defaultdict(set)
    for table in fragment.tables or []:
        for cls in (getattr(table, "rows_of", None), getattr(table, "spec_class", None)):
            if cls:
                tables_of[cls].add(table.name.lower())
    columns_of: dict[str, set[str]] = defaultdict(set)
    for row in fragment.writes:
        name = ((row.get("table") or {}).get("name") or "").lower()
        for cls, names in tables_of.items():
            if name in names:
                columns_of[cls] |= {str(one.get("column", "")).lower() for one in row.get("columns") or []}
    subject_attributes: dict[str, set[str]] = defaultdict(set)
    for junction in fragment.junctions:
        cls, _, attr = junction.subject.partition(".")
        subject_attributes[cls].add(attr)
        columns_of[cls].add(attr.lower())

    by_name: dict[str, list[tuple[int, SimpleNamespace]]] = defaultdict(list)
    loose: list[tuple[int, SimpleNamespace]] = []
    for index, one in stores:
        if one.attribute is not None:
            by_name[one.attribute.name].append((index, one))
        elif one.name is not None:
            by_name[one.name].append((index, one))
        elif one.role in (None, "open"):
            loose.append((index, one))
    store_keys: dict[int, set[str]] = defaultdict(set)  # Write index -> Class.attribute keys writers_of gave it
    for cls in sorted((one for one in classes_found if one.qualname.rsplit(".", 1)[-1] in tables_of),
                      key=lambda one: (one.module.path, one.qualname)):  # fmt: skip
        short = cls.qualname.rsplit(".", 1)[-1]
        family: set[Any] = set()
        for under in runs_as(cls)[0]:
            family |= set(mro(under) or [under])
        stored = {o.attribute.name for _i, o in stores if o.attribute is not None and o.attribute.owner in family}
        listed = declared_attributes(trees.get(cls.module.path), cls.qualname)
        names = stored | subject_attributes.get(short, set()) | listed
        names |= {o.name for _i, o in stores if o.attribute is None and o.name is not None
                  and (o.name in names or o.name.lower() in columns_of[short])}  # fmt: skip
        for name in sorted(names):
            candidates = by_name.get(name, []) + loose
            answer = W.writers_of(cast(list[W.Write], [o for _i, o in candidates]), K.AttributeKey(cls, name), mro,
                                  runs_as=runs_as)  # fmt: skip
            held = {id(one) for one in answer.writes}
            for index, one in candidates:
                if id(one) in held:
                    store_keys[index].add(f"{short}.{name}")
    for index, row in enumerate(fragment.writes):
        if row.get("role") in W.NOT_WRITERS:
            continue
        if "statement" in row:
            if row.get("kind") not in W.ROW_WRITES:
                continue
            table = ((row.get("table") or {}).get("name") or "?").lower()
            columns = [str(one.get("column", "")).lower() for one in row.get("columns") or []]
            keys = {table} if row.get("kind") == "delete" else ({f"{table}.{c}" for c in columns} or {f"{table}.open"})
        elif index in store_keys:
            keys = store_keys[index]
        else:
            continue
        span = _span(row.get("runs_at") or row["site"])
        path, line = span["module"]["path"], span["line"]
        func, statement = statement_at(trees, path, line)
        if func is None or statement is None:
            continue  # module level: exitkeeps reads functions only
        arm = found.arms.setdefault(id(statement), Arm(path, func, statement))
        arm.lines.add(line)
        arm.keys.setdefault(line, set()).update(keys)
    return found


def json_key(row: dict[str, Any]) -> str:
    """A Write's site, as the pairing and the probe key it."""
    return json.dumps(row["site"], sort_keys=True, default=str)
