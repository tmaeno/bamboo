"""Fixtures written before v0.45.18 name exitkeeps' arms by junction branches; under the home an arm is the statement
a Write that may move a row is written at (bamboo.codemap.panda.arms).  :func:`writes_at_junctions` gives each
junction branch line a Write record -- a store of the subject's attribute on the subject's class, the class given a
table -- so such a fixture's arms stand where they stood, and its tests keep reading what they were written for."""

from __future__ import annotations

from typing import Any

from bamboo.codemap.core.models import MapFragment, TableRecord

_CORPUS = {"system": "panda", "distribution": "panda-server"}


def writes_at_junctions(fragment: MapFragment) -> MapFragment:
    """Add, for every line of every junction branch of *fragment*, a store Write of the junction's subject (and a
    table for each subject class that has none); return *fragment*."""
    classes = {one.rows_of for one in fragment.tables} | {one.spec_class for one in fragment.tables}
    writes: list[Any] = list(fragment.writes or [])
    for junction in fragment.junctions:
        path = junction.owner.partition("::")[0]
        cls, _, attr = junction.subject.partition(".")
        if cls not in classes:
            fragment.tables.append(TableRecord(name=f"{cls.lower()}_rows", rows_of=cls))
            classes.add(cls)
        module = {"corpus": _CORPUS, "path": path}
        for branch in junction.branches:
            for line in [branch.line, *branch.other_lines]:
                if line is None:
                    continue
                writes.append({
                    "site": {"span": {"module": module, "line": line, "col": 0, "end_line": line, "end_col": 1},
                             "kind": "store"},
                    "kind": "assign",
                    "attribute": {"owner": {"module": module, "qualname": cls, "ordinal": 0}, "name": attr},
                })  # fmt: skip
    fragment.writes = writes
    return fragment
