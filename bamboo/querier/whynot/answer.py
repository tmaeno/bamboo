"""Why a task or a job does not go on to a status, as data.

The ways back from the places that write the status end at SELECTs, calls from outside, and places the walk could not
go on from.  Each SELECT is laid on the rows read (:mod:`.fit`).  Where that leaves it open, the SELECTs its id comes
from are laid on them too (the *tie*): a row the earlier one does not pick is not handed on.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .before import Write, changed, states
from .book import ANY, Book
from .conditions import CHANGED, Rows
from .entity import ENTITIES, Entity
from .fit import CANNOT_SAY, DEPENDS, NO_ROW, NOT_PICKED, PICKED, Fit, Way, fit
from .statement import NOW, Reader

#: The conditions fit, but other rows decide whether this one comes back.
FITS_OTHERS_DECIDE = "fits-others-decide"

#: What the SELECTs an id comes from do with the row.
PICKS, PICKS_NONE, WAITS, OTHER_ROWS, UNSETTLED, NOT_FOUND = (
    "earlier-picks",
    "earlier-picks-none",
    "waits",
    "comes-with-other-rows",
    "earlier-unsettled",
    "not-found",
)

#: Values of one column, and sets of values it was compared with, that an answer shows.
MOST_SHOWN = 10
#: The kinds of ends that are SELECTs.
SELECTS = ("select", "by id")

_IS_VALUE = re.compile(
    r"([\w.]+) (?:= :\w+|IN \(:\w+\))"
)  # any other comparison does not pick by the value


@dataclass
class Question:
    """Why does this *entity* not go on to status *to*.  *rows* as in :class:`.conditions.Rows`; *asked* the
    ``(table, "task" or "job")`` pairs of which ALL rows of that id were asked for."""

    entity: str
    to: str
    rows: Mapping[str, Sequence[Mapping[str, Any]]]
    asked: frozenset[tuple[str, str]]


def _last(column: str) -> str:
    return column.split(".")[-1].lower()


@dataclass
class Answerer:
    """Answers questions from one map's book."""

    book: Book
    reader: Reader = field(init=False)
    #: entity -> SELECT -> the statuses spelled at the writes its rows may come to
    leads: dict[str, dict[str, set[str]]] = field(init=False)

    def __post_init__(self) -> None:
        self.leads = {}
        for entity, ways in self.book.ways.items():
            to: dict[str, set[str]] = defaultdict(set)
            for status, ends in ways.items():
                for end in ends:
                    if end["end"] in SELECTS and end.get("src", "const") == "const":
                        to[end["why"]].add(status)
            self.leads[entity] = to
        self.reader = Reader({t: set(c) for t, c in self.book.schema.items()})

    def answer(self, question: Question) -> dict[str, Any]:
        leads = self.leads[question.entity]
        return _Asked(self.book, self.reader, question, leads).answer()


def _kinds(got: Fit) -> set[str]:
    """What kinds of things leave the SELECT open."""
    return {o.kind for w in got.ways for o in w.open}


class _Asked:
    """One question being answered: each SELECT is laid on the rows once."""

    def __init__(
        self,
        book: Book,
        reader: Reader,
        question: Question,
        leads: Mapping[str, set[str]],
    ):
        self.book, self.reader, self.question = book, reader, question
        self.leads = leads
        #: the SELECTs whose rows come to a write of a status handed to it
        self.handed = {
            e["why"]
            for e in book.ways[question.entity].get(ANY, [])
            if e["end"] in SELECTS
        }
        self.entity: Entity = ENTITIES[question.entity]
        self.rows = Rows(question.rows)
        self._fits: dict[tuple[str, int | None], Fit] = {}
        self._states: dict[str, list[Rows]] = {}
        given = {t.lower().split(".")[-1] for t in question.rows}
        lack = sorted({t for t, _ in question.asked if t not in given})
        if lack:
            raise ValueError(f"asked for, but no rows given: {', '.join(lack)}")

    def states(self, end: str) -> list[Rows]:
        """The rows as they are now, first, and as the SELECT's own def may leave them before it."""
        if end not in self._states:
            writes = [
                w for w in self.book.own_writes.get(end, []) if not self._never(w)
            ]
            self._states[end] = states(self._rows_for(end), writes, self.reader)
        return self._states[end]

    def _rows_for(self, end: str) -> Rows:
        lacks = self.book.unlinked.get(end)
        if not lacks:
            return self.rows
        given = self.rows.given
        return Rows({t: rows for t, rows in given.items() if t not in lacks})

    def _never(self, write: Write) -> bool:
        """Whether the SELECTs the write takes its id from all leave this entity out, so that it does not run for it.
        Said only where nothing of their def changes the rows before them, and of tables read whole for the entity.
        """
        if write.by is None:
            return False
        name, froms = write.by
        return all(self._leaves_out(at, name) for at in froms)

    def _leaves_out(self, at: str, name: str) -> bool:
        tables = self.book.reads.get(at, {}).get("tables")
        if not tables or any((t, name) not in self.question.asked for t in tables):
            return False
        writes = self.book.own_writes.get(at, [])
        # only to earlier lines, so that this comes to an end
        if not all(_line(w.at) < _line(at) and self._never(w) for w in writes):
            return False
        return self.fit(at).says in (NOT_PICKED, NO_ROW)

    def fit(self, end: str, state: int | None = None) -> Fit:
        """On one state of the rows, or over all of them."""
        held = self.states(end)
        key = end, state if len(held) > 1 else None
        if key not in self._fits:
            self._fits[key] = fit(
                end,
                self.book.forms.get(end, []),
                self.reader,
                held if key[1] is None else [held[key[1]]],
                ", ".join(changed(held)),
            )
        return self._fits[key]

    # ------------------------------------------------------------------------------------------- what the map says

    def _status_of(self, end: str, entity: Entity, state: int) -> str | None:
        """The one status of the entity's own row; None where the run writes one that is not known."""
        rows = [
            row
            for table, held in self.states(end)[state].given.items()
            if table.split(".")[-1] in entity.tables
            for row in held
        ]
        held = [row[entity.column] for row in rows if entity.column in row]
        if CHANGED in held or len(set(map(str, held))) != 1:
            return None
        if entity is not self.entity:
            ids = {str(row.get(entity.id.lower())) for row in rows}
            if len(ids) != 1 or self._twice(end, entity):
                return None
        return str(held[0])

    def _twice(self, end: str, entity: Entity) -> bool:
        """Whether a text names the entity's tables more than once: a status it asks for may be another row's."""
        names = "|".join(entity.tables)
        return any(
            len(re.findall(rf"(?i)\b({names})\b", form.text)) > 1
            for form in self.book.forms.get(end, [])
        )

    def _status_shuts(
        self, end: str, state: int = 0, entity: Entity | None = None
    ) -> dict[str, Any] | None:
        """The map's word that no row of this status comes back from the SELECT."""
        entity = entity or self.entity
        facts = self.book.facts.get(end, {})
        status = self._status_of(end, entity, state)
        if status is None:
            return None

        def shuts(facts: Mapping[str, Any]) -> bool:
            only = facts.get("restricts", {}).get(entity.status)
            outside = bool(only) and "{}" not in only and status not in only
            return outside or status in facts.get("refuses", {}).get(entity.status, [])

        only = facts.get("restricts", {}).get(entity.status)
        if only and "{}" not in only and status not in only:
            return {"column": entity.column, "value": status, "only": only}
        callers = facts.get("callers") or []
        if shuts(facts) or callers and all(shuts(c) for c in callers):
            return {"column": entity.column, "value": status, "callers": len(callers)}
        return None

    def _said(self, end: str, handed: Entity | None = None) -> str:
        """What is said of the SELECT, by its conditions and by the map's word on the status.

        handed: the entity whose own id the SELECT hands on, where that is known; its status counts too
        """
        states = range(len(self.states(end)))
        says = {self._said_of(end, state, handed) for state in states}
        if len(says) == 1:
            return says.pop()
        if says == {NOT_PICKED, NO_ROW}:
            return NOT_PICKED
        return CANNOT_SAY if CANNOT_SAY in says else DEPENDS

    def _said_of(self, end: str, state: int, handed: Entity | None) -> str:
        got = self.fit(end, state)
        may = got.says in (PICKED, DEPENDS) or got.says == CANNOT_SAY and got.unread
        if may and (
            self._status_shuts(end, state)
            or handed
            and self._status_shuts(end, state, handed)
        ):
            return NOT_PICKED
        return got.says

    # ------------------------------------------------------------------------------------- the callers and their ids

    def _when_called(self, end: str) -> list[dict[str, Any]]:
        """The callers for whom all that is open is ``column = :value`` with the row's own value known: called with
        that value, the row is picked."""
        by = defaultdict(list)
        ways = self.fit(end).ways
        for way in ways:
            if (
                way.state != "open"
                or set(way.states) - {"open", "picked"}
                or not way.open
            ):
                continue
            values: dict[str, Any] = {}
            for one in way.open:
                m, now = _IS_VALUE.fullmatch(one.text), list(one.now.values())
                known = (
                    len(now) == 1
                    and len(now[0]) == 1
                    and now[0][0] is not None
                    and not isinstance(now[0][0], dict)
                )
                if one.kind != "value" or not m or not known:
                    values = {}
                    break
                values[m[1]] = now[0][0]
            if values:
                by[json.dumps(values, sort_keys=True)].append(way.caller)
        return [
            {"values": json.loads(v), "callers": callers, "of": len(ways)}
            for v, callers in by.items()
        ]

    def _by_id(
        self, ways: Sequence[Way]
    ) -> tuple[dict[str, list[str]], list[str], list[str]]:
        """Whose id the open callers hand over, the callers open without one, and the other conditions still open."""
        handing: dict[str, list[str]] = defaultdict(list)
        without: list[str] = []
        more: set[str] = set()
        for way in ways:
            if way.state != "open":
                if way.state == "picked":
                    without.append(way.caller)
                continue
            hit = False
            for one in way.open:
                columns = {_last(c) for c in one.now}
                of = None
                if one.kind == "value" and _IS_VALUE.fullmatch(one.text) and columns:
                    of = next(
                        (e.name for e in ENTITIES.values() if columns <= e.ids), None
                    )
                if of:
                    handing[of].append(way.caller)
                    hit = True
                else:
                    more.add(one.text)
            if not hit:
                without.append(way.caller)
        return handing, without, sorted(more)

    def _tie(self, end: str, whose: Iterable[str]) -> dict[str, Any]:
        """What the SELECTs the id comes from do with the rows."""
        froms = [
            (n, self.book.earlier[end][n])
            for n in whose
            if self.book.earlier.get(end, {}).get(n)
        ]
        if not froms:
            return {"kind": NOT_FOUND}
        held: dict[str, set[str]] = defaultdict(set)
        says: dict[str, str] = {}
        for name, source in froms:
            columns = {k: {c.lower() for c in v} for k, v in source["cols"].items()}
            parent = any("parent" in c for cs in columns.values() for c in cs)
            for one in source["select"]:
                tables = self.book.reads.get(one, {}).get("tables", [])
                lack = {
                    f"{t} by {name} id"
                    for t in tables
                    if (t, name) not in self.question.asked
                }
                held["not_asked"] |= lack
                from_own = columns.get(one) and all(
                    c.rsplit(".", 1)[-1] in ENTITIES[name].ids for c in columns[one]
                )
                same = bool(from_own) and not parent
                says[one] = said = self._said(one, ENTITIES[name] if same else None)
                if not same and not parent:
                    held["column_not_read"].add(one)
                if said == PICKED:
                    held[
                        "picks" if same and not self._others_decide(one) else "open"
                    ].add(one)
                elif said in (NOT_PICKED, NO_ROW):
                    held["none" if same and tables and not lack else "other"].add(one)
                else:
                    held["open"].add(one)
            for kind in ("message", "API", "newrow"):
                held["waits_for"] |= {f"{kind}: {w}" for w in source[kind]}
            held["stops"] |= set(source["stop"])
            held["missed"] |= set(source["missed"])
        if not self.book.reads.get(end, {}).get("whole", True):
            held["missed"].add(end)
        order = (
            ("picks", PICKS),
            ("open", UNSETTLED),
            ("other", OTHER_ROWS),
            ("none", PICKS_NONE),
        )
        kind = next((k for of, k in order if held[of]), WAITS)
        shown = ("waits_for", "stops", "missed", "not_asked", "column_not_read")
        out: dict[str, Any] = {
            "kind": kind,
            "earlier": says,
            **{k: sorted(held[k]) for k in shown if held[k]},
        }
        if kind == PICKS:
            out["between"] = {
                s: self.book.between.get(s, {"whole": False})
                for s in sorted(held["picks"])
            }
        return out

    def _others_decide(self, end: str) -> dict[str, Any] | None:
        return self.book.other_rows.get(end, {}).get(self.entity.name)

    # -------------------------------------------------------------------------------------------------- the answer

    def _select(self, end: dict[str, Any]) -> dict[str, Any]:
        at = end["why"]
        got = self.fit(at)
        fails, opens = _failed(got), _opened(got)
        first = changed(self.states(at))
        out = {
            "kind": end["end"],
            "src": end.get("src", "const"),
            "at": at,
            "def": self.book.defs.get(at),
            "says": got.says,
        }
        out |= {"fails": fails, "open": opens}
        out["leads_to"] = {
            "also": sorted(self.leads.get(at, set()) - {self.question.to}),
            "handed": at in self.handed,
        }
        if end.get("may_set"):
            out["may_set"] = end["may_set"]
        if got.says == NO_ROW:
            out["no_row"] = sorted({t for w in got.ways for t in w.no_row})
        if got.unread:
            out["not_read"] = got.unread
        says = self._said(at)
        if says == CANNOT_SAY:
            return out
        written = _kinds(got) & {"written"}
        if first:
            out["written_first"] = first
        if says == DEPENDS and not opens:
            why = (
                f"the same run writes {', '.join(first)} before it"
                if first
                else "a caller sends one of several texts, and not all of them fit"
            )
            out["open"] = [{"text": "", "now": {}, "kind": "texts", "why": why}]
            if first:
                out["open"][0]["kind"] = "written"
        if says != got.says and says == NOT_PICKED:
            states = range(len(self.states(at)))
            out["map_says"] = next(
                filter(None, (self._status_shuts(at, i) for i in states))
            )
        out["says"] = says
        facts = self.book.facts.get(at, {})
        if says in (PICKED, DEPENDS) and not written and facts.get("nowait"):
            out["nowait"] = True
        if facts.get("unplaced"):
            out["callers_missing"] = facts["unplaced"]
        others = self._others_decide(at)
        if others:
            out["other_rows"] = others
            if says == PICKED:
                out["says"] = FITS_OTHERS_DECIDE
        return out if out["says"] != DEPENDS else out | self._depends(at, got)

    def _depends(self, at: str, got: Fit) -> dict[str, Any]:
        out: dict[str, Any] = {}
        handing, without, more = self._by_id(got.ways)
        if handing:
            out["tie"] = tie = self._tie(at, sorted(handing))
            shut = sorted(
                {w.caller for w in got.ways if w.state not in ("open", "picked")}
            )
            if tie["kind"] == PICKS and shut:
                tie["closed_callers"] = shut
            if more:
                tie["also_open"] = more
            if without:
                tie["only_for"] = sorted(
                    {c for callers in handing.values() for c in callers}
                )
                tie["other_callers"] = without
        elif _kinds(got) == {"written"}:
            out["no_tie"] = "written-first"
        else:
            out["no_tie"] = "not-by-id" if _kinds(got) else "not-read"
        calls = self._when_called(at)
        if calls and (without or not handing):
            out["when_called"] = [
                c for c in calls if not handing or set(c["callers"]) & set(without)
            ]
        return out

    def answer(self) -> dict[str, Any]:
        question, book = self.question, self.book
        ways_to = book.ways[question.entity]
        ends = [
            e
            for e in ways_to.get(question.to) or ways_to[ANY]
            if e["end"] != "not a path"
        ]
        ends.sort(
            key=lambda e: (e.get("src", "const") != "const", e["end"] != "select")
        )
        ways: list[dict[str, Any]] = []
        seen: set[str] = set()
        for end in ends:
            if end["end"] in SELECTS:
                if end["why"] not in seen:
                    seen.add(end["why"])
                    ways.append(self._select(end))
                continue
            kind = {"API": "call", "new row": "new-row"}.get(end["end"], "mark")
            ways.append(
                {"kind": kind, "src": end.get("src", "const"), "at": end["why"]}
            )
        defs = {book.defs.get(at) for at in seen}
        for way in ways:
            if way["kind"] == "mark":
                mark = book.marks.get(way["at"], {})
                kind = mark.get("k", "open")
                way["mark"] = (
                    "open" if kind == "column" and mark["of"] not in defs else kind
                )
                if kind == "message":
                    way["senders"] = mark["senders"]
        out = {
            "entity": question.entity,
            "to": question.to,
            "to_known": question.to in ways_to,
            "says": _whole(ways),
            "ways": ways,
        }
        out["by_value"] = book.by_value.get(question.entity, [])
        sends = book.messages["by"].get(
            f"{question.entity} {question.to if question.to in ways_to else ANY}", []
        )
        if sends:
            out["messages"] = [self._message(m) for m in sends]
        return out

    def _message(self, message: Mapping[str, Any]) -> dict[str, Any]:
        at = message["why"].split(" from ")[-1]
        place = f"{at.split('::')[0]}:{at.rsplit(':', 1)[1]}"
        sent = self.book.messages["sends"].get(place, {})
        return {
            "sender": at,
            "type": sent.get("type"),
            "src": message["src"],
            "ifs": sent.get("ifs"),
        }


def _failed(got: Fit) -> list[dict[str, Any]]:
    """Each condition the rows do not meet, with what they hold and what that was compared with."""
    out: dict[str, dict[str, Any]] = {}
    for one in (f for w in got.ways for f in w.fails):
        said = out.setdefault(
            one.text, {"text": one.text, "now": _few(one.now), "against": []}
        )
        said["against"] += [
            a for a in map(_said_values, one.against) if a and a not in said["against"]
        ]
    return [_cut(out[text]) for text in sorted(out)]


def _opened(got: Fit) -> list[dict[str, Any]]:
    """Each condition that is not known to be met, with what the rows hold and why."""
    out: dict[str, dict[str, Any]] = {}
    for one in (o for w in got.ways for o in w.open):
        text = _unread_column(one.text)
        said = {"text": text, "now": _few(one.now), "kind": one.kind, "why": one.why}
        out.setdefault(text, said)
    return [out[text] for text in sorted(out)]


def _few(now: Mapping[str, Sequence[Any]]) -> dict[str, list[Any]]:
    """What the rows hold in each column, each value once, and no more than :data:`MOST_SHOWN`."""
    out = {}
    for column, held in now.items():
        once = list({repr(v): v for v in held}.values())
        more = len(once) - MOST_SHOWN
        out[column] = once[:MOST_SHOWN] + ([f"({more} more)"] if more > 0 else [])
    return out


def _cut(said: dict[str, Any]) -> dict[str, Any]:
    more = len(said["against"]) - MOST_SHOWN
    if more > 0:
        said["against"] = said["against"][:MOST_SHOWN]
        said["more"] = more
    return said


def _said_values(binds: Mapping[str, Any]) -> dict[str, Any]:
    """The values with each time, which is a day of the clock, said as minutes before now."""
    return {
        name: {"ago": round((NOW - v) * 1440, 3)} if isinstance(v, float) else v
        for name, v in binds.items()
    }


def _line(at: str) -> int:
    return int(at.rpartition(":")[2])


def _unread_column(text: str) -> str:
    return re.sub(
        r":column_unread_\d+ = 1", "(a condition whose column the caller names)", text
    )


def _whole(ways: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """What is said of the status as a whole.  Counted are the ways from places that write it by a constant; where no
    place does, those from places that are handed a status, as the caller decides which.
    """
    said_by = "const" if any(w["src"] == "const" for w in ways) else "handed"
    mine = [w for w in ways if w["src"] == said_by]
    selects = [w for w in mine if w["kind"] in ("select", "by id")]
    said = Counter(w["says"] for w in selects if w["kind"] == "select")
    not_read = (
        sum(w["kind"] == "mark" and w["mark"] == "open" for w in mine)
        + said[CANNOT_SAY]
    )
    return {
        "status_from": "the code" if said_by == "const" else "the caller",
        "open": bool(said[PICKED] + said[DEPENDS] + said[FITS_OTHERS_DECIDE]),
        "selects": sum(said.values()),
        "not_read": not_read,
        "waits_for_calls": sum(w["kind"] == "call" for w in mine),
    }
