"""Makes the :class:`~.book.Book` of a pin from the map's dump and the pin's code."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from bamboo.codemap.core.models import dump_parts

from . import others
from .between import Between
from .book import ANY, Book, BookMismatch
from .entity import ENTITIES, Entity
from .forms import forms_of
from .starts import places, starts
from .texts import Texts
from .values import read
from .walk import Place, Reached, Walk, id_terms

Record = Mapping[str, Any]

#: The records with the sources of a value.
FROMS = ("write_froms", "key_froms", "parameter_froms", "field_froms", "set_froms")
PARTS = (
    *FROMS,
    "defs",
    "endpoints",
    "fills",
    "message_edges",
    "message_receivers",
    "plugin_choices",
    "plugin_factories",
    "read_sites",
    "statements",
    "writes",
)

_SELECTS = ("select", "by id")


def records_of(dump: dict[str, Any]) -> Record:
    """The dump as its JSON holds it, with each value that stands once in ``puts`` put back where it is referred to.

    A part the dump leaves out holds nothing.  A dump made without the older records is refused: the ways back stand on
    them."""
    dump, beside = dump_parts(dump)
    if "map_id" not in dump:
        raise BookMismatch("this is no dump of a map")
    lacks = sorted({*PARTS} & {*dump.get("not_made", ())})
    if lacks:
        raise BookMismatch(f"the dump was made without {', '.join(lacks)}")
    for name in PARTS:
        dump.setdefault(name, [])
    puts = beside or dump.get("puts") or {}
    todo: list[Any] = [dump[part] for part in FROMS]
    seen = set()
    while todo:
        one = todo.pop()
        if isinstance(one, list):
            todo += one
        elif isinstance(one, dict) and id(one) not in seen:
            seen.add(id(one))
            if one.get("value_ref"):
                one["value"] = puts[one["value_ref"]]
            todo += one.values()
    return dump


def made(records: Record, pin: Any, dump: str, commit: str) -> Book:
    """records: :func:`records_of` a dump that holds the older records; pin: the same pin opened by pinviews"""
    walk = Walk(records, Path(pin.root))
    by_name = {name: _Entity(walk, records, e) for name, e in ENTITIES.items()}
    ways = {name: one.ways for name, one in by_name.items()}
    reached = {
        end["why"]
        for one in by_name.values()
        for ends in one.ways.values()
        for end in ends
        if end["end"] in _SELECTS
    }
    earlier, puts = _earlier(walk, records, reached)
    before = {
        s for by in earlier.values() for one in by.values() for s in one["select"]
    }
    wanted = sorted(reached | before)
    statements = others.by_place(records["statements"])
    unplaced = others.Unplaced(records["defs"])
    facts = {}
    for site in records["read_sites"]:
        at = others.read_at(site)
        if at and (at in reached or at in before):
            said = others.facts(site, statements.get(at, ()), unplaced)
            if said:
                facts[at] = said
    texts = Texts(pin)
    forms = _forms(records, texts, wanted)
    own_writes = others.own_writes(records, forms, texts)
    # the SELECTs that hand those UPDATEs their ids are laid on the rows too
    more = {
        at for writes in own_writes.values() for w in writes if w.by for at in w.by[1]
    }
    added = _forms(records, texts, sorted(more - {*forms}))
    own_writes |= others.own_writes(records, added, texts)
    forms |= added
    reads = others.reads(records["read_sites"])
    return Book(
        dump=dump,
        pin=commit,
        ways=ways,
        forms=forms,
        earlier=earlier,
        between={at: Between(walk.code, at, puts[at]).to_json() for at in sorted(puts)},
        own_writes=own_writes,
        reads=reads,
        unlinked=others.unlinked(forms, reads),
        other_rows={
            at: said
            for at in wanted
            if (said := others.other_rows(statements.get(at, {})))
        },
        facts=facts,
        marks=others.marks(
            {
                end["why"]
                for by in ways.values()
                for ends in by.values()
                for end in ends
                if end["end"] in ("stop", "mark")
            },
            walk.code,
            records,
            walk.sends,
        ),
        defs={at: others.def_of(walk.code, at) for at in sorted(reached)},
        messages={
            "sends": {
                send.at: {"type": send.type, "ifs": walk.code.tests(send.at)}
                for send in walk.sends
            },
            "by": {
                f"{name} {status}": sent
                for name, one in by_name.items()
                for status, sent in one.messages.items()
            },
        },
        by_value={name: one.by_value for name, one in by_name.items()},
        dropped={name: one.dropped for name, one in by_name.items()},
        schema=others.schema(records["statements"]),
    )


class _Entity:
    """The ways back from every status an entity can be given."""

    def __init__(self, walk: Walk, records: Record, entity: Entity):
        self.walk, self.entity = walk, entity
        self._dropped: dict[str, set[str]] = defaultdict(set)
        found = starts(records, entity)
        handed = self._ends(places(found.handed), "handed")  # the same for each status
        self.by_value = sorted(found.handed | found.by_value)
        self.ways: dict[str, list[dict[str, Any]]] = {}
        self.messages: dict[str, list[dict[str, Any]]] = {}
        of: dict[str, set[str]] = defaultdict(set)
        for status, ats in found.said.items():
            for at in ats:
                of[at].add(status)
        unsaid = found.handed | found.by_value | found.written_back
        for status, ats in sorted(found.said.items()):
            ends = self._ends(places(ats), "const")
            # the write a way starts at may set one of several statuses, as the code between decides
            alone = {at for at in ats if len(of[at]) == 1 and at not in unsaid}
            sure = {(e["end"], e["why"]) for e in self._ends(places(alone), "const")}
            for end in ends:
                start = ":".join(end["way"][0].split("|")[1:3]) if end["way"] else None
                if start and start not in alone:
                    end["may_set"] = {
                        "at": start,
                        "also": sorted(of[start] - {status}),
                        "any": start in unsaid,
                        "only": (end["end"], end["why"]) not in sure,
                    }
            have = {(e["end"], e["why"]) for e in ends}
            ends += [e for e in handed if (e["end"], e["why"]) not in have]
            self.ways[status] = [e for e in ends if e["end"] != "message"]
            self.messages[status] = [
                {"why": e["why"], "src": e["src"]}
                for e in ends
                if e["end"] == "message"
            ]
        self.ways[ANY] = [e for e in handed if e["end"] != "message"]
        self.messages[ANY] = [
            {"why": e["why"], "src": e["src"]} for e in handed if e["end"] == "message"
        ]
        self.dropped = {why: len(at) for why, at in sorted(self._dropped.items())}

    def _ends(self, begin: list[Place], src: str) -> list[dict[str, Any]]:
        reached, _ = self.walk.walk(begin, self.entity.name)
        for why, at in self.walk.dropped.items():
            self._dropped[why] |= at
        out = [
            {"end": kind, "why": why, "src": src, "way": reached.way(place)}
            for (kind, why), place in sorted(reached.ends.items())
        ]
        out += [
            {"end": "stop", "why": f"{why} {at}", "src": src, "way": reached.way(place)}
            for (why, at), place in sorted(reached.stops.items(), key=lambda s: s[0])
        ]
        out += [
            {"end": "mark", "why": f"{why} {at}", "src": src, "way": []}
            for why, at in sorted(self.walk.marks)
        ]
        return out


def _earlier(
    walk: Walk, records: Record, reached: Iterable[str]
) -> tuple[dict[str, dict[str, Any]], dict[str, set[str]]]:
    """Where the id each SELECT takes comes from; and the lines the rows of the SELECTs it comes from are put at."""
    keys: dict[str, list[Record]] = defaultdict(list)
    for one in records["key_froms"]:
        keys[f"{one['owner'].split('::')[0]}:{one['statement']}"].append(one)
    out: dict[str, dict[str, Any]] = {}
    puts: dict[str, set[str]] = defaultdict(set)
    for at in sorted(reached):
        out[at] = {}
        file, _, line = at.rpartition(":")
        for name in ENTITIES:
            if not id_terms(keys.get(at, ()), name):
                continue
            found, _ = walk.walk([Place("select", file, "", line)], name)
            out[at][name] = said = _said(at, found)
            said["cols"] = {s: sorted(c) for s, c in walk.columns.items()}
            said["missed"] = sorted(
                {of for why, of in walk.marks if why.startswith("may lack")}
            )
            for select in (*said["select"], *said["byid"]):
                puts[select] |= walk.put_at.get(select, set())
    return out, puts


def _said(at: str, found: Reached) -> dict[str, Any]:
    names = {"by id": "byid", "new row": "newrow"}
    out: dict[str, Any] = {
        k: set() for k in ("select", "byid", "message", "API", "newrow", "stop")
    }
    for kind, why in found.ends:
        if why != at or kind not in _SELECTS:
            out[names.get(kind, kind)].add(why)
    out["stop"] |= {f"{why} {of}" for why, of in found.stops}
    return {k: sorted(v) for k, v in out.items()}


def _forms(records: Record, texts: Texts, wanted: Iterable[str]) -> dict[str, Any]:
    sent = {at: texts.sent(at) for at in wanted}
    one_list = {
        at: {
            bind[1:].lower()
            for bind in texts.lists.spans(ways[0].statement.key.site.span)
        }
        for at, ways in sent.items()
        if ways
    }
    by = read(records, one_list)
    return {at: forms_of(at, texts, by.get(at)) for at, ways in sent.items() if ways}
