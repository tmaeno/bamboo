"""What changed between two builds in the records keyed by places in the source: the Writes, the Statements, the prints
and their like (M9 stage 4b).

:mod:`bamboo.codemap.core.diff` matches the old map's nodes by a signature with no line in it.  A record here is keyed by
a span, which moves with any line added above it, so two records are held to each other with every span said as the
definition it stands in (``file::qualname``).  What is left of a record is what it says:

- the same on both sides: unchanged, however many lines it moved;
- else, of the records of one identity (:data:`RECORDS`), one left on each side are one record that changed, and the
  fields that differ are said; more are told as gone and come, for nothing says which became which.

Not told: that two calls of one def changed places, and at which lines a move's transaction begins, ends and is open
(:data:`_LINES`); how many ends it has and why it is open are told.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from typing import Any, Optional

from pydantic import BaseModel, Field

#: Each part of a fragment compared here, and the fields that say which thing of a definition a record is about.  A name
#: with dots goes down the record.
RECORDS: Mapping[str, tuple[str, ...]] = {
    "defs": ("key",),
    "call_sites": ("scope", "site"),
    "statements": ("key.site",),
    "statement_runs": ("site",),
    "writes": ("scope", "attribute", "name", "columns", "kind"),
    "write_backs": ("write", "column"),
    "new_rows": ("statement.site", "table"),
    "fills": ("site", "object"),
    "moves": ("owner", "class"),
    "move_strays": (),
    "histories": ("attribute", "table"),
    "spec_columns": ("attribute", "column"),
    "class_families": ("cls",),
    "changed_sets": ("cls",),
    "copies_unread": ("site",),
    "def_ends": ("def",),
    "loggers": ("key", "kind"),
    "print_sites": ("site", "template"),
    "handed_loggers": ("def", "param"),
    "unread_writers": ("site", "form"),
}  # fmt: skip
#: The fields that hold lines as numbers, by part.
_LINES: Mapping[str, frozenset[str]] = {"moves": frozenset({"begin", "ends", "open"})}
_SPAN = frozenset({"module", "line", "col", "end_line", "end_col"})


class RecordChange(BaseModel):
    """One record that says something else: the fields that differ, each before and after."""

    record: str
    fields: dict[str, tuple[str, str]] = Field(default_factory=dict)


class PartDiff(BaseModel):
    """What changed in one part of the fragment."""

    part: str
    unchanged: int = 0
    changed: list[RecordChange] = Field(default_factory=list)
    added: list[str] = Field(default_factory=list)
    removed: list[str] = Field(default_factory=list)

    @property
    def identical(self) -> bool:
        return not (self.changed or self.added or self.removed)


class _Places:
    """The definition that a span of one fragment stands in."""

    def __init__(self, defs: Iterable[Mapping[str, Any]]) -> None:
        self._defs: dict[str, list[tuple[tuple[int, int], tuple[int, int], str]]] = defaultdict(list)
        for one in defs:
            span = one["span"]
            self._defs[span["module"]["path"]].append((*_ends(span), one["key"]["qualname"]))
        self._said: dict[tuple[str, tuple[int, int], tuple[int, int]], str] = {}

    def of(self, span: Mapping[str, Any]) -> str:
        path, (start, end) = span["module"]["path"], _ends(span)
        key = (path, start, end)
        if key not in self._said:
            held = [(first, name) for first, last, name in self._defs.get(path, ()) if first <= start and end <= last]
            self._said[key] = f"{path}::{max(held)[1] if held else '<module>'}"
        return self._said[key]


def _ends(span: Mapping[str, Any]) -> tuple[tuple[int, int], tuple[int, int]]:
    return (span["line"], span["col"]), (span["end_line"], span["end_col"])


def _placed(value: Any, places: _Places) -> Any:
    """*value* with every span said as the definition it stands in."""
    if isinstance(value, list):
        return [_placed(one, places) for one in value]
    if not isinstance(value, dict):
        return value
    if value.keys() == _SPAN:
        return places.of(value)
    return {name: _placed(one, places) for name, one in value.items()}


def _text(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _unlined(value: Any) -> Any:
    """*value* with every number, a line, put out of it."""
    if isinstance(value, list):
        return [_unlined(one) for one in value]
    return None if isinstance(value, int) else value


def _down(record: Any, name: str) -> Any:
    for step in name.split("."):
        record = record.get(step) if isinstance(record, dict) else None
    return record


def compare_part(part: str, old: Iterable[Any], new: Iterable[Any], before: _Places, after: _Places) -> PartDiff:
    """*part*'s records of two fragments held to each other."""
    found = PartDiff(part=part)
    lines = _LINES.get(part, frozenset())
    sides: list[Counter[str]] = []
    for records, places in ((old, before), (new, after)):
        sides.append(Counter(_text({name: _unlined(one) if name in lines else _placed(one, places)
                                    for name, one in record.items()}) for record in records))  # fmt: skip
    found.unchanged = (sides[0] & sides[1]).total()
    left: dict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
    for side, only in enumerate((sides[0] - sides[1], sides[1] - sides[0])):
        for text in only.elements():
            record = json.loads(text)
            left[_text([_down(record, name) for name in RECORDS[part]])][side].append(text)
    for identity, (gone, come) in sorted(left.items()):
        if len(gone) == len(come) == 1:
            one, two = json.loads(gone[0]), json.loads(come[0])
            differ = [name for name in sorted({*one, *two}) if one.get(name) != two.get(name)]
            found.changed.append(RecordChange(record=identity, fields={
                name: (_text(one.get(name)), _text(two.get(name))) for name in differ}))  # fmt: skip
        else:
            found.removed += sorted(gone)
            found.added += sorted(come)
    return found


def compare(old: Any, new: Any, parts: Optional[Iterable[str]] = None) -> list[PartDiff]:
    """Each part of :data:`RECORDS`, or of *parts*, in two fragments."""
    before, after = _Places(old.defs), _Places(new.defs)
    return [compare_part(part, getattr(old, part) or (), getattr(new, part) or (), before, after)
            for part in (RECORDS if parts is None else parts)]  # fmt: skip
