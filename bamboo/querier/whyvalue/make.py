"""Makes the :class:`~.book.Book` of a pin from the map's dump and the pin's code."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

from .book import Book, BookMismatch, ItemTable
from .calls import Calls
from .makeitems import MakeItems
from .makeplaces import MakePlaces, calls_of, typed_puts
from .opennames import OpenNames
from .panda import OF_ITEMS, Panda
from .source import Source

#: The parts of the dump that are read.
PARTS = ("call_sites", "defs", "set_froms", "write_froms", "writes")


def records_of(dump: Mapping[str, Any]) -> Mapping[str, Any]:
    """The parts read, out of a dump as its JSON holds it: its records alone, or beside their values."""
    records: Mapping[str, Any] = dump.get("fragment", dump)
    lacks = [
        name
        for name in PARTS
        if name not in records or name in records.get("not_made", ())
    ]
    if lacks:
        raise BookMismatch(f"the dump was made without {', '.join(lacks)}")
    return records


def sha256_of(source: Source) -> str:
    """Of every file of the source, with its name."""
    whole = hashlib.sha256()
    for path in source.paths:
        whole.update(f"{path}\n".encode())
        whole.update((source.root / path).read_bytes())
    return whole.hexdigest()


def made(
    records: Mapping[str, Any], source: Source, panda: Panda, dump: str, commit: str
) -> Book:
    """records: :func:`records_of` a dump; dump: its sha256"""
    calls: Calls = calls_of(records, source, panda)
    makes = MakePlaces(records, source, panda, calls)
    places = makes.all()
    typed = typed_puts(records, calls)
    items: dict[str, dict[str, ItemTable]] = {}
    for entity, column in OF_ITEMS:
        table = MakeItems(
            source, panda, calls, typed, entity, column, places[entity][column]
        ).made()
        items.setdefault(entity, {})[column] = ItemTable(**table)
    return Book(
        dump=dump,
        commit=commit,
        source=sha256_of(source),
        places=places,
        open_names=OpenNames(source, panda, calls, makes.written_by).all(),
        calls=calls.to_json(),
        sent=sorted(
            {
                (
                    r["owner"].split("::")[0],
                    r["statement"],
                    r["column"].split(".")[1].lower(),
                    r["value"],
                    str(r["text"]),
                )
                for r in records["set_froms"]
                if r["value"] in ("literal", "column", "expression")
            }
        ),
        items=items,
    )
