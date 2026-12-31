"""What the map says of a SELECT beside its conditions: how other rows decide what it brings back, which statuses its
callers leave out, whether it waits for a locked row; and what kind of place a way back could not go on from.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

from .before import Write, write_of
from .entity import ENTITIES, JOB, LINKED, TASK, Link
from .fit import Form
from .forms import forms_of
from .messages import Send
from .texts import Texts
from .values import place_of as read_at
from .walk import Code, id_terms, place_of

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
            if not found:
                continue
            defs = self._defs.get(found[1], [])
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
    for why in sorted(whys):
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
    records: Record, forms: Mapping[str, Iterable[Form]], texts: Texts
) -> dict[str, list[Write]]:
    """SELECT -> the UPDATEs on earlier lines of its def that set a column its conditions name.  With one of them come
    all the others on its tables, as one may bring a row to where the next one takes it.  And those on later lines that
    set a column to the very value of the run the SELECT asks for, as a lock's owner: an earlier call may have.
    """
    ids = frozenset().union(*(e.ids for e in ENTITIES.values()))
    of_def: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)
    for one in records["writes"]:
        if one["kind"] == "update":
            at = place_of(one["site"])
            file, _, line = at.rpartition(":")
            # a SELECT's owner is said without its class
            name = one["scope"]["qualname"].split(".")[-1]
            of_def[file, name][at] = int(line)
    statements = by_place(s for s in records["statements"] if s["op"] == "update")
    made: dict[str, list[Write]] = {}
    out: dict[str, list[Write]] = {}
    handed = _handed_ids(records["key_froms"])
    for site in records["read_sites"]:
        read = read_at(site)
        if read is None or read not in forms:
            continue
        file, name = site["owner"].split("::")[:2]
        here = int(read.rpartition(":")[2])
        said = " ".join({f.text for f in forms[read]}).lower()
        words = set(re.findall(r"\w+", said))
        # a column named only in what a SELECT gives back hangs on nothing
        asked = set(re.findall(r"\w+", re.split(r"\bwhere\b", said, maxsplit=1)[-1]))
        # what is asked to be a value of the run that the code does not settle
        settled = set.intersection(*(set(f.known) for f in forms[read]))
        marks = {
            (column, f":{bind}")
            for column, bind in re.findall(r"(\w+)\s*=\s*:(\w+)", said)
            if column not in ids and bind not in settled
        }
        found = []
        for place, its in sorted(
            of_def.get((file, name.split(".")[-1]), {}).items(), key=lambda p: p[1]
        ):
            if place not in made:
                made[place] = [
                    w._replace(by=handed.get(place))
                    for w in _updates(place, statements.get(place, {}), texts)
                ]
            mine = [w for w in made[place] if w.table in words]
            if its < here:
                found += mine
            else:  # another call of the run may have put its own mark there
                found += [
                    w.cut({c: t for c, t in w.sets.items() if (c, t.lower()) in marks})
                    for w in mine
                ]
        if any(asked & set(w.sets) for w in found):
            # the columns no condition names, here or in another UPDATE, change nothing
            named = asked.union(
                *(re.findall(r"\w+", (w.takes or "").lower()) for w in found)
            )
            named |= {t.lower() for w in found for t in w.sets.values()}
            kept: list[Write] = []
            for one in found:
                sets = {c: t for c, t in one.sets.items() if c in named}
                if sets and (cut := one.cut(sets)) not in kept:
                    kept.append(cut)
            out[read] = kept
    return out


def _handed_ids(keys: Iterable[Record]) -> dict[str, tuple[str, tuple[str, ...]]]:
    """Statement -> the entity whose id fixes its rows, and the SELECTs on earlier lines of its own def that hand it
    that id; only where the id comes from nowhere else, as a row those SELECTs leave out is then never written.
    """
    of: dict[str, list[Record]] = defaultdict(list)
    for one in keys:
        of[f"{one['owner'].split('::')[0]}:{one['statement']}"].append(one)
    out = {}
    for at, its in of.items():
        for name, entity in ENTITIES.items():
            terms = id_terms(its, name)
            sources = [s for k in terms for s in k["sources"]]
            if sources and all(
                k["sources"]
                and not k["unread"]
                and all(_own_row(k, s, entity.ids) for s in k["sources"])
                for k in terms
            ):
                file = at.rpartition(":")[0]
                froms = sorted({f"{file}:{s['site_line']}" for s in sources})
                out[at] = (name, tuple(froms))
                break
    return out


def _own_row(key: Record, source: Record, ids: frozenset[str]) -> bool:
    """Whether the source is the id column of a row an earlier SELECT of the same def gave."""
    return (
        source["kind"] == "rows"
        and source["site_owner"] == key["owner"]
        and int(source["site_line"]) < int(key["statement"])
        and source["column"].split(".")[-1].lower() in ids
        and not any(
            source.get(k)
            for k in (
                "column_unread",
                "steps",
                "via",
                "through_hand_ons",
                "reaches_open",
            )
        )
    )


def _updates(at: str, statements: Mapping[str, Record], texts: Texts) -> list[Write]:
    out = []
    known: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for form in forms_of(at, texts, None, "update"):
        known[form.text].append(form.known)
    for text, statement in statements.items():
        for values in known.get(text) or [{}]:
            one = write_of(at, statement, values)
            if one is not None and one not in out:
                out.append(one)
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


def unlinked(
    forms: Mapping[str, Iterable[Form]], reads: Mapping[str, Record]
) -> dict[str, list[str]]:
    """SELECT -> its tables that are read by what other rows hold (:data:`~.entity.LINKED`), where a text of it does not
    join them so: rows read for that join do not show what this SELECT finds."""
    out: dict[str, list[str]] = {}
    for end, its in forms.items():
        for table in reads.get(end, {}).get("tables", ()):
            link = LINKED.get(table)
            if link and link.of and not all(_joins(f.text, table, link) for f in its):
                out.setdefault(end, []).append(table)
    return out


def _joins(text: str, table: str, link: Link) -> bool:
    said = " ".join(text.lower().split())
    if not re.search(rf"\b{table}\b", said):
        return True
    key = rf"(?:\w+\.)?{link.column}"
    for column in {c for _, c in link.of}:
        other = rf"(?:\w+\.)?{column}"
        inner = rf"{other} (?:not )?in \(select {key} from [\w{{}}.]*\b{table}\b"
        if re.search(rf"\b{key} ?= ?{other}\b|\b{other} ?= ?{key}\b|\b{inner}", said):
            return True
    return False
