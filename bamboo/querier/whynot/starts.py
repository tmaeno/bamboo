"""Where a status is written: the places the ways back begin from, by the map's records of the writes.

A place writes a status that the code spells out (it is a start of that status), one handed to it (a start of every
status: which one is not known there), or the status that the object it is written for already has.  The last is no
start: the place that gave the object its status is one of its own.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .entity import Entity
from .values import literal
from .walk import Place, place_of

Record = Mapping[str, Any]


@dataclass
class Starts:
    #: status -> the places that write it, spelled out in the code
    said: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    #: places that write a status handed to them
    handed: set[str] = field(default_factory=set)
    #: places that write the status the object already has
    by_value: set[str] = field(default_factory=set)
    #: places that write back the status just read from the row
    written_back: set[str] = field(default_factory=set)
    #: calls of a def that writes it; the write inside the def is a start
    calls: set[str] = field(default_factory=set)


def places(ats: Iterable[str]) -> list[Place]:
    out = []
    for at in sorted(ats):
        file, _, line = at.rpartition(":")
        out.append(Place("write", file, "", line))
    return out


def starts(records: Record, entity: Entity) -> Starts:
    out = Starts()
    attribute = entity.status.split(".")[-1]
    columns = {
        f"{table}.{entity.column}" for table in (*entity.tables, *entity.old_tables)
    }

    own_id = f"{entity.status.split('.')[0]}.{entity.id}"
    of_its_object = {
        f"{one['owner'].split('::')[0]}:{one['statement']}"
        for one in records["key_froms"]
        if any(source.get("attr") == own_id for source in one["sources"])
    }

    def sort(at: str, sources: Iterable[Record]) -> None:
        for source in sources:
            if source["kind"] == "constant":
                value = literal(source["name"])
                if isinstance(value, str):
                    out.said[value].add(at)
            elif at in of_its_object and source["steps"][-1:] == [f".{attribute}"]:
                # a status copied to another object is handed over like any other
                out.by_value.add(at)
            elif source["column"].lower() in columns:
                out.written_back.add(at)
            else:
                out.handed.add(at)

    for one in records["set_froms"]:
        table, column = one["table"].lower(), one["column"].split(".")[-1].lower()
        if f"{table}.{column}" not in columns:
            continue
        at = f"{one['owner'].split('::')[0]}:{one['statement']}"
        if one["value"] == "object":
            out.by_value.add(at)
        elif one["value"] == "literal":
            out.said[literal(one["text"])].add(at)
        elif one["sources"]:
            sort(at, one["sources"])
            if one["stops"]:
                out.handed.add(at)
        else:
            out.handed.add(at)

    written: dict[str, list[Record]] = defaultdict(list)
    for one in records["writes"]:
        named = one.get("attribute")
        # the map names no attribute where it does not know the object's class
        if one["kind"] in ("assign", "setattr") and (
            named is None or named["name"] == attribute
        ):
            written[place_of(one["site"])].append(one)
    froms: dict[str, list[Record]] = defaultdict(list)
    for one in records["write_froms"]:
        if one["subject"] == entity.status:
            froms[f"{one['owner'].split('::')[0]}:{one['line']}"].append(one)
    for at, found in froms.items():
        writes = written.get(at, [])
        writes = [w for w in writes if w.get("attribute")] or writes
        if not writes:
            out.calls.add(at)
            continue
        said = [w["value"]["value"] for w in writes if w["value"]["kind"] == "literal"]
        for value in said:
            if isinstance(value["value"], str):
                out.said[value["value"]].add(at)
        if len(said) == len(writes):
            continue
        values = [f for f in found if f["role"] != "object"]
        for one in values:
            sort(at, one["sources"])
        if not any(f["sources"] for f in values) or any(f["stops"] for f in values):
            out.handed.add(at)
    return out
