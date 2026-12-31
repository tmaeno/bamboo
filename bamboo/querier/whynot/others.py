"""What the map says of a SELECT beside its conditions: how other rows decide what it brings back, which statuses its
callers leave out, whether it waits for a locked row; and what kind of place a way back could not go on from.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

from .entity import ENTITIES, JOB, TASK
from .fit import Form
from .messages import Send
from .values import place_of as read_at
from .walk import Code, place_of

Record = Mapping[str, Any]

_AGGREGATE = re.compile(r"(?i)\b(MIN|MAX|SUM|COUNT|AVG|MEDIAN|LISTAGG|STATS_MODE)\s*\(")
_GROUPED = re.compile(r"(?i)\bGROUP\s+BY\b")
_GROUP_KEYS = re.compile(r"(?is)\bGROUP\s+BY\b(.*?)(\bHAVING\b|\bORDER\s+BY\b|$)")
_QUERY = re.compile(r"(?i)\s*(SELECT|WITH)\b")
_TESTS = re.compile(r"(^|/)tests?/|_test\.py$|/test_")
_STATUSES = tuple(e.status for e in ENTITIES.values())
_LESS = {"le": "<=", "lt": "<"}


def by_place(statements: Iterable[Record]) -> dict[str, dict[str, Record]]:
    """place -> text -> statement"""
    out: dict[str, dict[str, Record]] = defaultdict(dict)
    for one in statements:
        if one.get("text"):
            out[place_of(one["key"]["site"])][one["text"]] = one
    return out


def blocks(text: str) -> list[str]:
    """The query blocks of a text, outermost first.  A block inside is blanked in the one round it."""
    inner: list[tuple[int, str]] = []

    def read(i: int) -> tuple[int, str]:
        out = ""
        while i < len(text):
            if text[i] == "(":
                end, held = read(i + 1)
                if _QUERY.match(held):
                    inner.append((i, held))
                    held = " "
                out += f"({held})"
                i = end
            elif text[i] == ")":
                return i + 1, out
            else:
                out += text[i]
                i += 1
        return i, out

    outer = read(0)[1]
    return [outer, *(held for _, held in sorted(inner))]


def _keys(block: str) -> set[str]:
    found = _GROUP_KEYS.search(block)
    if not found:
        return set()
    return {k.strip().split(".")[-1].lower() for k in found[1].split(",")}


def other_rows(statements: Mapping[str, Record]) -> dict[str, dict[str, Any]]:
    """entity -> how rows other than the one asked of decide whether it comes back.

    group: a block puts rows together and no key of it says which row it is
    limit: only so many rows are taken"""
    out: dict[str, dict[str, Any]] = {}
    for entity in ENTITIES.values():
        said: dict[str, Any] = {}
        for text, statement in statements.items():
            tables = {
                (t["table"] or {}).get("name", "").lower()
                for t in statement["tables"]
                if isinstance(t, dict)
            }
            # a job's id says its task too, not the other way round
            needed = set(JOB.ids)
            if entity is not JOB or not any(map(JOB.has_rows_in, tables)):
                needed.add(TASK.id.lower())
            for depth, block in enumerate(blocks(text)):
                together = _AGGREGATE.search(block) or _GROUPED.search(block)
                keys = _keys(block)
                if together and not needed & keys:
                    said["group"] = (
                        "one value" if not keys else "inside FROM" if depth else "outer"
                    )
            if statement["limits"]:
                said["limit"] = {
                    "n": sorted(
                        {
                            f"{_LESS.get(one['op'], one['op'])} "
                            + text[one["value"]["start"] : one["value"]["end"]]
                            for one in statement["limits"]
                        }
                    ),
                    "order": statement["order_by"],
                }
        if said:
            out[entity.name] = said
    return out


def _of_status(conditions: Iterable[str]) -> dict[str, list[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    for one in conditions:
        subject, equals, value = one.partition("=")
        if equals and subject in _STATUSES:
            out[subject].add(value)
    return {s: sorted(out[s]) for s in _STATUSES if s in out}


class Unplaced:
    """Calls by a def's name that the map could not place.  Said only where the name is this SELECT's alone: every
    def of that name forwards to it by the map's own routes."""

    def __init__(self, defs: Iterable[Record]):
        self._defs: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
        for one in defs:
            file = one["span"]["module"]["path"]
            if one["kind"] != "lambda" and not _TESTS.search(file):
                name = one["key"]["qualname"].split(".")[-1]
                self._defs[name].append(
                    (file, one["span"]["line"], one["span"]["end_line"])
                )

    def of(self, site: Record) -> int:
        places = [
            (at.rpartition(":")[0], int(at.rpartition(":")[2]))
            for call in site["call_readings"]
            for at in call["chain"]
        ]
        places.append((site["anchor"]["file"], site["anchor"]["line_start"]))
        missing = 0
        for stop in site["callers_stop"]:
            found = re.match(r"(\w+): (\d+) call\(s\) by its name not placed", stop)
            defs = self._defs.get(found[1], []) if found else []
            if defs and all(
                any(f == file and first <= line <= last for f, line in places)
                for file, first, last in defs
            ):
                missing += int(found[2])
        return missing


def facts(
    site: Record, statements: Iterable[str], unplaced: Unplaced
) -> dict[str, Any]:
    """What the map says outright of the statuses of the rows a SELECT takes."""
    out: dict[str, Any] = {k: _of_status(site[k]) for k in ("restricts", "refuses")}
    out["nowait"] = any(re.search(r"(?i)\bNOWAIT\b", text) for text in statements)
    out["unplaced"] = unplaced.of(site)
    out = out if any(out.values()) else {}
    calls = [c for c in site["call_readings"] if not c["not_run"]]
    if (
        site["callers_complete"]
        and not site["callers_stop"]
        and calls
        and not any(c.get("open") for c in calls)
    ):
        by_caller = [
            {
                k: _of_status(call[k] or (site[k] if call["as_statement"] else []))
                for k in ("restricts", "refuses")
            }
            for call in calls
        ]
        if all(any(one.values()) for one in by_caller):
            out["callers"] = by_caller
    return out


def marks(
    whys: Iterable[str], code: Code, records: Record, sends: Iterable[Send]
) -> dict[str, dict[str, Any]]:
    """What a place that a way could not go on from is.

    column: the def is known, only the column of the id is not said
    rows: one value over many rows
    message: a def that takes messages, with its senders
    open: a way not followed"""
    senders: dict[str, set[str]] = defaultdict(set)
    for one in records["message_receivers"]:
        senders[one["receiver"]] |= set(one["senders"])
    for send in sends:
        if send.by_configuration:
            senders[send.receiver].add(
                f"{send.sender}:{send.line} (only where the configuration names it)"
            )
    out: dict[str, dict[str, Any]] = {}
    for why in whys:
        at = re.search(r"([\w/]+\.py):(\d+)$", why)
        taker = re.search(r"([\w/]+\.py::\w+)", why)
        out[why] = {"k": "open"}
        if why.startswith("column_unread not read") and at:
            out[why] = {"k": "column", "of": def_of(code, at[0])}
        elif why.startswith("a value over a group of rows") and at:
            out[why] = {"k": "rows"}
        elif (
            re.match(r"no caller found|may lack a way, the map says: missed", why)
            and taker
            and taker[1] in senders
        ):
            out[why] = {"k": "message", "senders": sorted(senders[taker[1]])}
    return out


def def_of(code: Code, at: str) -> str:
    return f"{at.rpartition(':')[0]}::{code.def_at(at)}"


def reads(sites: Iterable[Record]) -> dict[str, dict[str, Any]]:
    """SELECT -> the tables it reads, and whether the map found every caller"""
    out = {}
    for site in sites:
        at = read_at(site)
        if at is not None:
            out[at] = {
                "tables": sorted({t.lower() for t in site["tables"]}),
                "whole": bool(site["callers_complete"]),
            }
    return out


def own_writes(
    records: Record,
    statements: Mapping[str, Mapping[str, Record]],
    forms: Mapping[str, Iterable[Form]],
) -> dict[str, list[str]]:
    """SELECT -> the columns of its conditions that its def itself writes with the same bind.  Not an id, which says
    which row and not how it is, nor a value the code spells out, which does not hang on the write.
    """
    ids = frozenset().union(*(e.ids for e in ENTITIES.values()))
    written: dict[tuple[str, str], set[tuple[str, str, str]]] = defaultdict(set)
    for one in records["writes"]:
        bind = (one.get("value") or {}).get("bind")
        if bind and one["kind"] == "update":
            file = place_of(one["site"]).rpartition(":")[0]
            for column in one["columns"]:
                written[file, one["scope"]["qualname"].split(".")[-1]].add(
                    (
                        column["table"]["name"].lower(),
                        column["column"].lower(),
                        bind[1:].lower(),
                    )
                )
    out: dict[str, list[str]] = {}
    for site in records["read_sites"]:
        at = read_at(site)
        if at not in forms:
            continue
        file, name = site["owner"].split("::")[:2]
        mine = written.get((file, name.split(".")[-1]))
        if not mine:
            continue
        settled = set.intersection(*(set(f.known) for f in forms[at]))
        said = {
            (table, entity.column)
            for entity in ENTITIES.values()
            if entity.status in _of_status(site["restricts"])
            for table in entity.tables
        }
        for text in statements.get(at, ()):
            where = re.split(r"(?i)\bWHERE\b", text, maxsplit=1)[-1]
            for column, bind in re.findall(r"(\w+)\s*=\s*:(\w+)", where):
                if column.lower() in ids or bind.lower() in settled:
                    continue
                for table, name_, bind_ in sorted(mine):
                    if (table, name_) in said:
                        continue
                    if (name_, bind_) == (column.lower(), bind.lower()) and re.search(
                        rf"(?i)(FROM|,|JOIN)\s*(\S+\.)?{table}\b", text
                    ):
                        out.setdefault(at, [])
                        if f"{table}.{name_}" not in out[at]:
                            out[at].append(f"{table}.{name_}")
    return out


def schema(statements: Iterable[Record]) -> dict[str, list[str]]:
    """table -> the columns any statement names in it"""
    out: dict[str, set[str]] = defaultdict(set)

    def look(one: Any) -> None:
        if isinstance(one, dict):
            if set(one) == {"table", "column"} and isinstance(one["table"], dict):
                if isinstance(one["column"], str):
                    table = (one["table"].get("name") or "").lower()
                    out[table].add(one["column"].lower())
            for value in one.values():
                look(value)
        elif isinstance(one, list):
            for value in one:
                look(value)

    for statement in statements:
        for part in ("sets", "items", "where", "pairs", "order_by"):
            look(statement[part])
    return {table: sorted(columns) for table, columns in sorted(out.items())}
