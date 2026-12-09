"""The sql layer's keys: tables, columns, statements, a statement's table uses and condition leaves (spec 1.1; design
p216 section 6).

As :mod:`bamboo.codemap.core.keys`: a key is a JSON object in the dump and a frozen dataclass here, equal when every
field is, and its two strings are :func:`display` for a person and :func:`node_id` for an outside store, neither read
back.

- **A statement** (:class:`StatementKey`) is a call that runs SQL and one text it can run: one call that assembles its
  text two ways runs two statements.  The text is named by the blake2b-128 digest of its normalized form
  (:func:`normalized`), not by an index, so a variant added does not shift the others.  The statement record holds the
  normalized text once.  Two different texts with one digest fail the build (:class:`Digests`): a gate, not an
  assumption.
- **Names are lowered** (:class:`TableKey`, :class:`ColumnKey`): the statement's spelling sits in the table record.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Optional, Union

from bamboo.codemap.core import keys as core_keys
from bamboo.codemap.core.keys import Corpus, KeyFormError, ModuleTable, SiteKey

_DIGEST = re.compile(r"^[0-9a-f]{32}$")
_BLANKS = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class TableKey:
    """A table, by its name lowered, with no schema: ``jobsactive4``."""

    name: str

    def __post_init__(self) -> None:
        if not self.name or self.name != self.name.lower() or "." in self.name:
            raise KeyFormError(f"not a table key: {self.name!r}")


@dataclass(frozen=True, slots=True)
class ColumnKey:
    """A column of a table, by its name lowered: ``jobsactive4.jobstatus``."""

    table: TableKey
    column: str

    def __post_init__(self) -> None:
        if not self.column or self.column != self.column.lower():
            raise KeyFormError(f"not a column key: {self.column!r}")


@dataclass(frozen=True, slots=True)
class StatementKey:
    """A call that runs SQL (*site*) and one text it can run, by the digest of the normalized text (*text*)."""

    site: SiteKey
    text: str

    def __post_init__(self) -> None:
        if not _DIGEST.match(self.text):
            raise KeyFormError(f"not a statement text digest: {self.text!r}")


@dataclass(frozen=True, slots=True)
class TableUse:
    """The *index*-th table reference of a statement, from 0 -- in FROM, a JOIN or a subquery: a table read twice is
    two uses."""

    statement: StatementKey
    index: int

    def __post_init__(self) -> None:
        if self.index < 0:
            raise KeyFormError(f"not a table use: {self.index}")


@dataclass(frozen=True, slots=True)
class CondKey:
    """A node of a statement's condition tree, by the child numbers from the root (*path*; the root is ``()``)."""

    statement: StatementKey
    path: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if any(step < 0 for step in self.path):
            raise KeyFormError(f"not a condition path: {self.path}")


SqlKey = Union[TableKey, ColumnKey, StatementKey, TableUse, CondKey]
SqlKindName = Literal["TableKey", "ColumnKey", "StatementKey", "TableUse", "CondKey"]


def normalized(text: str) -> str:
    """*text* as a statement is named by: whitespace runs collapsed to one space, the ends stripped.  Binds and literals
    are kept, and nothing is case-folded: a string literal is case-sensitive (design p216 6)."""
    return _BLANKS.sub(" ", text).strip()


def digest(text: str) -> str:
    """The blake2b-128 hex digest of *text*'s normalized form: :attr:`StatementKey.text`."""
    return _digest_of(normalized(text))


def _digest_of(norm: str) -> str:
    return hashlib.blake2b(norm.encode(), digest_size=16).hexdigest()


class Digests:
    """The normalized texts a build has named, by digest: a second text under a digest already taken fails the build
    (spec 1.1: the build fails where two texts share a digest)."""

    def __init__(self) -> None:
        self._texts: dict[str, str] = {}

    def key(self, site: SiteKey, text: str) -> StatementKey:
        """The key of *text* run at *site*; raises :class:`KeyFormError` where another text took its digest."""
        norm = normalized(text)
        name = _digest_of(norm)
        held = self._texts.setdefault(name, norm)
        if held != norm:
            raise KeyFormError(f"two statement texts share the digest {name}: {held!r} and {norm!r}")
        return StatementKey(site, name)


# --- JSON ---------------------------------------------------------------------------------------------------------


def to_json(key: SqlKey, table: Optional[ModuleTable] = None) -> dict[str, Any]:
    """*key* as the dump writes it; a module as its number in *table* where one is given."""
    if isinstance(key, TableKey):
        return {"name": key.name}
    if isinstance(key, ColumnKey):
        return {"table": to_json(key.table), "column": key.column}
    if isinstance(key, StatementKey):
        return {"site": core_keys.to_json(key.site, table), "text": key.text}
    if isinstance(key, TableUse):
        return {"statement": to_json(key.statement, table), "index": key.index}
    if isinstance(key, CondKey):
        return {"statement": to_json(key.statement, table), "path": list(key.path)}
    raise KeyFormError(f"not a sql key: {type(key).__name__}")


def from_json(value: Any, kind: SqlKindName, table: Optional[ModuleTable] = None) -> SqlKey:
    """The key *value* writes, read as *kind*.  Raises :class:`KeyFormError` on anything else."""
    if kind == "TableKey":
        _fields(value, {"name"})
        return TableKey(_string(value["name"]))
    if kind == "ColumnKey":
        _fields(value, {"table", "column"})
        found = from_json(value["table"], "TableKey")
        assert isinstance(found, TableKey)
        return ColumnKey(found, _string(value["column"]))
    if kind == "StatementKey":
        _fields(value, {"site", "text"})
        site = core_keys.from_json(value["site"], "SiteKey", table)
        assert isinstance(site, SiteKey)
        return StatementKey(site, _string(value["text"]))
    if kind == "TableUse":
        _fields(value, {"statement", "index"})
        return TableUse(_statement_from(value["statement"], table), _int(value["index"]))
    if kind == "CondKey":
        _fields(value, {"statement", "path"})
        path = value["path"]
        if not isinstance(path, list):
            raise KeyFormError(f"expected a list, got {type(path).__name__}")
        return CondKey(_statement_from(value["statement"], table), tuple(_int(step) for step in path))
    raise KeyFormError(f"not a sql key kind: {kind!r}")


def _statement_from(value: Any, table: Optional[ModuleTable]) -> StatementKey:
    found = from_json(value, "StatementKey", table)
    assert isinstance(found, StatementKey)
    return found


def _fields(value: Any, names: set[str]) -> None:
    if not isinstance(value, dict) or set(value) != names:
        got = sorted(value) if isinstance(value, dict) else type(value).__name__
        raise KeyFormError(f"expected the fields {sorted(names)}, got {got}")


def _string(value: Any) -> str:
    if not isinstance(value, str):
        raise KeyFormError(f"expected a string, got {type(value).__name__}")
    return value


def _int(value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise KeyFormError(f"expected an integer, got {type(value).__name__}")
    return value


# --- the two strings ----------------------------------------------------------------------------------------------


def display(key: SqlKey, form: str = "full") -> str:
    """*key* for a person to read (design p216 3.4): ``full`` names it uniquely within one dump, ``short`` need not be
    unique.  Never parsed back."""
    if form not in core_keys.FORMS:
        raise KeyFormError(f"not a display form: {form!r}")
    if isinstance(key, TableKey):
        return key.name
    if isinstance(key, ColumnKey):
        return f"{key.table.name}.{key.column}"
    if isinstance(key, StatementKey):
        if form == "full":
            return f"{core_keys.display(key.site, 'full')}#{key.text}"
        return f"{core_keys.display(key.site.span, 'short')}#{key.text[:8]}"
    if isinstance(key, TableUse):
        return f"{display(key.statement, form)}@{key.index}"
    if isinstance(key, CondKey):
        return f"{display(key.statement, form)}#{'.'.join(map(str, key.path))}"
    raise KeyFormError(f"not a sql key: {type(key).__name__}")


def canonical(key: SqlKey) -> str:
    """*key*'s JSON with sorted fields, no blanks and every module written out: the same text for equal keys."""
    return json.dumps(to_json(key), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _corpora(key: SqlKey) -> frozenset[Corpus]:
    """The corpora *key* names: its statement's site's."""
    found: frozenset[Corpus] = frozenset()
    for field in key.__dataclass_fields__:
        here = getattr(key, field)
        if isinstance(here, SiteKey):
            found |= core_keys.corpora(here)
        elif isinstance(here, (StatementKey, TableUse, CondKey, ColumnKey)):
            found |= _corpora(here)
    return found


def node_id(key: SqlKey, versions: Optional[Mapping[Corpus, str]] = None) -> str:
    """*key*'s id in an outside store, as :func:`bamboo.codemap.core.keys.node_id` makes one: ``cm:<kind>:<digest>``,
    with the version of each corpus the key names where *versions* is given."""
    text = canonical(key)
    named = sorted(_corpora(key) & set(versions or {}), key=lambda c: (c.system, c.distribution))
    if named:
        assert versions is not None
        text += "|" + ",".join(f"{c.system}:{c.distribution}@{versions[c]}" for c in named)
    return f"cm:{type(key).__name__}:{hashlib.blake2b(text.encode(), digest_size=16).hexdigest()}"
