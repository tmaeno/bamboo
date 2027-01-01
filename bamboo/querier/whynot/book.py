"""What the map fixes once per dump for "why does it not go to B": the ways back from each status write, the texts
each SELECT is sent with, and where the ids they take come from.  Nothing here hangs on a row.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .before import Write
from .fit import Form

#: Moves when what the book holds, or how it is made, changes.
VERSION = "5"


#: The status that stands for every status no place spells out: only the writes that are handed one can write it.
ANY = "(any other)"


class BookMismatch(ValueError):
    """The book was not made from this dump, or not by this code."""


def _write(*held: Any) -> Write:
    one = Write(*held)
    return one._replace(by=(one.by[0], tuple(one.by[1]))) if one.by else one


@dataclass
class Book:
    """Every place is ``path.py:line``.

    ways: entity -> status (or :data:`ANY`) -> the ends of the ways back from the places that write it, as the walk found them;
        ``may_set`` on an end whose way starts at a write that may set another status too: the write (``at``), the other
        statuses it spells (``also``), whether it may set one handed to it (``any``), and whether no write that sets this
        status alone was come to from the end (``only``)
    forms: SELECT -> the texts its callers send, with the values known
    earlier: SELECT -> entity -> where the id it takes comes from (SELECTs, messages, API calls, stops)
    between: SELECT -> the ifs between a row picked and the row handed on
    own_writes: SELECT -> the UPDATEs its def may have run on the same rows before it
    reads: SELECT -> the tables it reads, and whether the map read it whole
    other_rows: SELECT -> entity -> how rows other than this one decide whether it comes back
    facts: SELECT -> the statuses its rows can hold, NOWAIT, callers the map could not place
    marks: a place the walk could not go on from -> what kind of place it is
    defs: SELECT -> its def
    messages: ``sends`` (place -> type, ifs) and ``by`` ("entity status" -> the sends on its ways)
    by_value: entity -> places that write a status handed to them, or the one their object has
    dropped: entity -> reason -> the number of places the walk left out on purpose
    unlinked: SELECT -> its tables read by what other rows hold, which it does not join so: not read, for it
    schema: table -> its columns
    dump, pin: the sha256 of the map's dump, and the commit it was made of"""

    dump: str
    pin: str
    ways: dict[str, dict[str, list[dict[str, Any]]]]
    forms: dict[str, list[Form]]
    earlier: dict[str, dict[str, dict[str, Any]]]
    between: dict[str, dict[str, Any]]
    own_writes: dict[str, list[Write]]
    reads: dict[str, dict[str, Any]]
    other_rows: dict[str, dict[str, dict[str, Any]]]
    facts: dict[str, dict[str, Any]]
    marks: dict[str, dict[str, Any]]
    defs: dict[str, str]
    messages: dict[str, dict[str, Any]]
    by_value: dict[str, list[str]]
    dropped: dict[str, dict[str, int]]
    unlinked: dict[str, list[str]]
    schema: dict[str, list[str]]
    version: str = field(default=VERSION)

    def to_json(self) -> dict[str, Any]:
        out = dict(vars(self))
        out["forms"] = {
            end: [list(f) for f in forms] for end, forms in self.forms.items()
        }
        out["own_writes"] = {
            end: [list(w) for w in writes] for end, writes in self.own_writes.items()
        }
        return out

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Book:
        if data.get("version") != VERSION:
            raise BookMismatch(
                f"the book is version {data.get('version')}, this code reads {VERSION}"
            )
        forms = {end: [Form(*f) for f in forms] for end, forms in data["forms"].items()}
        writes = {
            end: [_write(*w) for w in ws] for end, ws in data["own_writes"].items()
        }
        return cls(**{**data, "forms": forms, "own_writes": writes})

    @classmethod
    def opened(cls, path: Path, dump: str) -> Book:
        """The book at *path*, refused where it was not made from the dump whose sha256 is *dump*."""
        book = cls.from_json(json.loads(Path(path).read_text()))
        if book.dump != dump:
            raise BookMismatch(
                f"the book was made from the dump {book.dump}, not {dump}"
            )
        return book
