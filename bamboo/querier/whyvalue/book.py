"""What is made once per pin: the lines that put each column, the calls between defs, and the tables of items."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, Optional

from .calls import Calls
from .pin import Sent
from .place import Place
from .source import Source

#: Moves when what the book holds, or how it is made, changes.
VERSION = "1"


class BookMismatch(ValueError):
    """The book was not made by this code, or not of this source."""


class NoSuchColumn(ValueError):
    """No line of the code puts a column of this name."""


class ItemTable(NamedTuple):
    """items: item -> the calls that put it (where, the def called); any: calls that may have put any; taken_away: item ->
    the calls that take it away; whole: lines that put the whole text

    A line that puts an item into a thing the map knows no class of is in none of them.
    """

    items: dict[str, list[list[str]]]
    any: list[list[str]]
    taken_away: dict[str, list[list[str]]]
    whole: list[list[str]]


@dataclass
class Book:
    """dump: the sha256 of the map's dump it was made from
    commit: the pin's
    source: the sha256 of the pin's files
    places: entity -> column -> its places
    open_names: the places whose column is named at run time, with the column, or None where it may be any
    """

    dump: str
    commit: str
    source: str
    places: dict[str, dict[str, list[Place]]]
    open_names: list[tuple[Optional[str], Place]]
    calls: dict[str, Any]
    sent: list[tuple[str, int, str, str, str]]
    items: dict[str, dict[str, ItemTable]]

    def of(self, entity: str, column: str, declared: bool = True) -> list[Place]:
        """Every place that puts the column, or may.

        declared: whether the Spec has a column of this name; where not, a place that may put any column says nothing
        """
        found = list(self.places[entity].get(column, ()))
        found += [
            p
            for named, p in self.open_names
            if p.entity == entity and named in (None, column)
        ]
        if not found or not declared and all(p.any_column for p in found):
            raise NoSuchColumn(f"{entity}.{column}")
        return found

    def items_of(self, entity: str, column: str) -> Optional[ItemTable]:
        return self.items.get(entity, {}).get(column)

    def calls_in(self, source: Source) -> Calls:
        return Calls.from_json(source, self.calls)

    def sent_by(self) -> dict[tuple[str, int, str], list[Sent]]:
        found: dict[tuple[str, int, str], list[Sent]] = defaultdict(list)
        for path, line, column, value, text in self.sent:
            found[(path, line, column)].append(Sent(value, text))
        return dict(found)

    def write(self, path: Path) -> None:
        held = {
            **vars(self),
            "version": VERSION,
            "places": {
                e: {
                    c: [p.to_json() for p in places]
                    for c, places in sorted(columns.items())
                }
                for e, columns in self.places.items()
            },
            "open_names": [[column, p.to_json()] for column, p in self.open_names],
            "items": {
                e: {c: t._asdict() for c, t in tables.items()}
                for e, tables in self.items.items()
            },
        }
        path.write_text(json.dumps(held, indent=0) + "\n")

    @classmethod
    def read(cls, path: Path) -> Book:
        held: Mapping[str, Any] = json.loads(path.read_text())
        if held.get("version") != VERSION:
            raise BookMismatch(
                f"the book is version {held.get('version')}, this code reads {VERSION}"
            )
        places = {
            e: {
                c: [Place.from_json(p) for p in places] for c, places in columns.items()
            }
            for e, columns in held["places"].items()
        }
        return cls(
            dump=held["dump"],
            commit=held["commit"],
            source=held["source"],
            places=places,
            open_names=[
                (column, Place.from_json(p)) for column, p in held["open_names"]
            ],
            calls=held["calls"],
            sent=[(*one,) for one in held["sent"]],  # type: ignore[misc]
            items={
                e: {c: ItemTable(**t) for c, t in tables.items()}
                for e, tables in held["items"].items()
            },
        )
