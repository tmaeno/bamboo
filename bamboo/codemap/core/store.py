"""Read a Code Map's dump.

The map is kept as dumps (``build-map --dump``), one per source version, and is
read from the dump itself (:func:`load_dump`, handed to ``lookup.CodeMap``).  No
database holds it: Neo4j holds the incident graph only.  While the map was stored
there, beside the incident graph under labels of its own, every reading was a
lookup by label and property; a dump is read as it is.
"""

from __future__ import annotations

import io
import json
import shutil
import tempfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import IO, Any, Optional

from bamboo.codemap.core import models
from bamboo.codemap.core.models import MapFragment

#: A reader finds a dump's ``derived_from`` in its first bytes without reading the whole (B1; the querier's map_rows
#: reads 4,096): the fragment keeps it ahead of every long part -- the stamp's censuses and the deployment premises
#: come after it.  The build driver's ``built_from`` goes ahead of the fragment (about 600 bytes on pin s).
DERIVED_FROM_HEAD = 4096


def require_fragment(fragment: Any, reader: str) -> None:
    """Refuse a Mapping where a reader takes a dump fragment: the readers read fields by attribute, with a default
    for a field an older dump lacks, so a dict -- json's own fragment -- would read as "no field" with no error (the
    querier's R587 trap: forms_of read a dict as no census, and every def stopped reference:no-census).  R608: a
    TypeError naming the expected type; pass a MapFragment or an attribute namespace."""
    if isinstance(fragment, Mapping):
        raise TypeError(f"{reader} takes the fragment as an object with attributes (a MapFragment or a namespace), "
                        f"not a {type(fragment).__name__}")  # fmt: skip


def head_offset(text: str, key: str) -> int:
    """The byte offset of the first ``"<key>"`` in a dump's *text*; ValueError where it holds none."""
    at = text.find(f'"{key}"')
    if at < 0:
        raise ValueError(f"the dump holds no {key}")
    return len(text[:at].encode())


def derived_from_offset(text: str) -> int:
    """The byte offset of the ``"derived_from"`` key in a dump's *text*; ValueError where it holds none."""
    return head_offset(text, "derived_from")


#: How many of a list's records one piece of a dump holds (:func:`_dump_pieces`): the fragment is as large in memory
#: as its records make it, so what a dump adds to that is a piece, not the whole text.
RECORDS_A_PIECE = 200


def _field_json(fragment: MapFragment, name: str, part: Any) -> str:
    """The text of field *name* holding *part*, as the whole fragment's dump writes it; empty where it leaves the
    field out."""
    return fragment.model_copy(update={name: part}).model_dump_json(include={name})[1:-1]


def _dump_pieces(fragment: MapFragment) -> Iterator[str]:
    """``fragment.model_dump_json()`` in pieces: field by field, a list :data:`RECORDS_A_PIECE` records at a time."""
    before = "{"
    for name in MapFragment.model_fields:
        if name in fragment.not_made:
            if name in fragment.__dict__:
                raise ValueError(f"the map says it was built without {name}, and holds it")
            continue
        value = getattr(fragment, name)
        if not isinstance(value, list) or len(value) <= RECORDS_A_PIECE:
            if text := _field_json(fragment, name, value):
                yield before + text
                before = ","
            continue
        opening = f'"{name}":['
        for at in range(0, len(value), RECORDS_A_PIECE):
            text = _field_json(fragment, name, value[at : at + RECORDS_A_PIECE])
            if not (text.startswith(opening) and text.endswith("]")):
                raise ValueError(f"{name} is not written as a list of records")
            yield (before + opening if at == 0 else ",") + text[len(opening) : -1]
        yield "]"
        before = ","
    yield "}" if before == "," else "{}"


def _check_head(fragment: MapFragment, head: str) -> None:
    """B1: a reader takes the stamp from the head -- derived_from, and the keys-schema version where the build wrote
    one (R888: a dump-reading check reads it there, not through a whole parse)."""
    for key in ("derived_from", "keys_schema") if fragment.keys_schema else ("derived_from",):
        if f'"{key}"' not in head or head_offset(head, key) >= DERIVED_FROM_HEAD:
            raise ValueError(f"{key} begins past the dump's first {DERIVED_FROM_HEAD} bytes (B1)")


def write_factored(fragment: MapFragment, out: IO[str], folder: Optional[Path] = None) -> None:
    """Write *fragment* to *out* as a dump: ``{"dump_format": 2, "fragment": {records}, "puts": {id: value}}``
    (:data:`models.DUMP_FORMAT_PUTS`) -- each put's value written once, under an id of its site and its content
    (:func:`models.put_id`), and each change naming its value's id (``value_ref``) where it held a copy.  On pin s a
    value is held on 33 ways in the mean, by 1,630 at most (JediTaskSpec 920's ``errorDialog`` store).  Read through
    :class:`MapFragment` the dump is the fragment again; a reader without that reading fails on it.  A fragment no
    change of which holds a value is written as its records alone.

    Written in pieces: the text of a whole map is some gigabytes, more than a build has left beside the map.  Whether
    any change holds a value is known only once the records are read, so they go to a temporary file first: one in
    *folder*, or where the system keeps them -- in memory on some machines, which a large map should not go to."""
    with tempfile.TemporaryFile("w+", encoding="utf-8", newline="", dir=folder) as records:
        token = models._PUTS_OUT.set({})
        try:
            for piece in _dump_pieces(fragment):
                records.write(piece)
            puts = models._PUTS_OUT.get() or {}
        finally:
            models._PUTS_OUT.reset(token)
        opening = f'{{"dump_format":{models.DUMP_FORMAT_PUTS},"fragment":' if puts else ""
        records.seek(0)
        # a character is a byte or more: a key past as many characters is past the head's bytes
        _check_head(fragment, opening + records.read(DERIVED_FROM_HEAD + len('"derived_from"')))
        records.seek(0)
        out.write(opening)
        shutil.copyfileobj(records, out, 1 << 20)
    if puts:
        before = ',"puts":{'
        for ref, value in puts.items():
            out.write(before + json.dumps(ref, ensure_ascii=False) + ":")
            out.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")))
            before = ","
        out.write("}}")


def factored_json(fragment: MapFragment) -> str:
    """The text :func:`write_factored` writes."""
    out = io.StringIO()
    write_factored(fragment, out)
    return out.getvalue()


class _NewerRecords(dict[str, Any]):
    """The records of a dump built without its older parts, read as JSON: each of those parts is refused where it is
    asked (:class:`models.NotMade`), as a :class:`MapFragment` refuses it, not read as holding nothing.  A plain copy
    of it (``dict(..)``, ``.copy()``) cannot refuse."""

    def _asked(self, name: object) -> None:
        if name in self["not_made"]:
            raise models.NotMade(f"this map was built without its older records, {name} among them")

    def __missing__(self, name: str) -> Any:
        self._asked(name)
        raise KeyError(name)

    def __contains__(self, name: object) -> bool:
        self._asked(name)
        return super().__contains__(name)

    def get(self, name: str, default: Any = None) -> Any:
        self._asked(name)
        return super().get(name, default)

    def setdefault(self, name: str, default: Any = None) -> Any:
        self._asked(name)
        return super().setdefault(name, default)


def resolve_puts(raw: dict[str, Any]) -> dict[str, Any]:
    """The records of *raw*, a dump as ``json.load`` reads it, each change's value put back from its puts: the
    fragment as built, for a reader of the JSON itself.  Each entry is put back once and its object shared by the
    changes naming it.  A dump of the records alone is returned as it is."""
    records, puts = models.dump_parts(raw)
    if records.get("not_made"):
        records = _NewerRecords(records)
    if puts is None:
        return records
    done: set[str] = set()

    def fill(node: Any) -> None:
        stack = [node]
        while stack:
            here = stack.pop()
            if isinstance(here, dict):
                ref = here.pop("value_ref", None)
                if ref is not None:
                    if ref not in puts:
                        raise ValueError(f"{here.get('at')}: the dump's puts hold no value {ref}")
                    if ref not in done:
                        done.add(ref)
                        fill(puts[ref])
                    here["value"] = puts[ref]
                stack.extend(value for key, value in here.items() if key != "value" or ref is None)
            elif isinstance(here, list):
                stack.extend(here)

    fill(records)
    return records


def load_dump(path: Path, source_root: Optional[Path] = None) -> MapFragment:
    """The map ``build-map --dump`` wrote at *path*, for ``lookup.CodeMap``.

    Where *source_root* is given and the dump names the tree it was built from,
    a dump of another tree is refused -- the readers walk *source_root* beside
    the map, and a map of a different corpus answers about lines that are not
    there.  A build of a git checkout is stamped with its description instead
    (``git:...``), which says no path to compare, and is taken as it is.
    """
    # Parsed first, then validated: MapFragment reads a dump's puts in a validator of its own, before which pydantic
    # parses JSON into Python anyway -- through model_validate_json the parse is held twice (x55s: 7.7 GB at the
    # peak, 3.8 GB so).
    fragment = MapFragment.model_validate(json.loads(Path(path).read_bytes()))
    built_on = fragment.derived_from.removeprefix("source-root:")
    if (
        source_root is not None
        and built_on != fragment.derived_from
        and Path(built_on).resolve() != Path(source_root).resolve()
    ):
        raise ValueError(
            f"the map dump {path} was built on {built_on}, not on {source_root}"
        )
    return fragment
