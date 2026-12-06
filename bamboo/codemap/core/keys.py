"""The map's keys: what a record names a place of the corpus by (spec v0.6 section 1; design p216 section 3).

A key is a JSON object in the dump and a frozen dataclass here: two keys are equal when every field is.  A reader
never cuts a string to find a key's parts: the strings a key gives are two, each made by one function --
:func:`display` for a person and :func:`node_id` for an outside store -- and neither is read back.

- **Positions** (:class:`Span`): ``line`` / ``end_line`` count from 1; ``col`` / ``end_col`` are UTF-8 byte offsets
  from 0, ``end_col`` past the end -- Python's ``ast`` ``col_offset`` / ``end_col_offset``.
- **Not identity**: a definition's lines, whether a name is bound to it, a property accessor's role.  Those are
  fields of the record (``DefRecord``), not of the key.
- **No version**: the same definition has the same key on every pin; the versions sit in the dump's stamp, and
  :func:`node_id` adds one where a store holds several pins (spec 1.5).
- **The modules table**: a dump may write a key's module as its number in the dump's ``modules`` table
  (:class:`ModuleTable`); :func:`from_json` expands it, so a reader never sees the number.

The SQL keys (``TableKey``, ``ColumnKey``, ``StatementKey``, ``TableUse``, ``CondKey``) are the sql layer's.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Optional, Union

#: The forms :func:`display` gives (spec 1.2): adding one is a change of the spec.
FORMS = ("full", "short")

#: A CallSite's kinds (spec v0.6 2.1; the schema's ``SiteKind``).
SITE_KIND = re.compile(
    r"^(call|decorate|handed|setattr|delattr|getitem|setitem|delitem|enter|exit|iter|next|operator:__[a-z0-9_]+__"
    r"|getattr|compare:__[a-z0-9_]+__|contains|truth|format|pickle|post_init|del)$"
)

ARM_PARTS = ("body", "orelse", "handler", "finally", "case")
EXIT_KINDS = ("return", "raise", "fall_off")


class KeyFormError(ValueError):
    """A key's JSON that is not one of the key forms, or a field out of its range."""


@dataclass(frozen=True, slots=True)
class Corpus:
    """A distribution of one system the map reads: ``panda`` / ``panda-server``, ``panda`` / ``panda-common``."""

    system: str
    distribution: str


@dataclass(frozen=True, slots=True)
class Module:
    """A file of a corpus, by its ``/``-separated path from the distribution's root."""

    corpus: Corpus
    path: str


@dataclass(frozen=True, slots=True)
class Span:
    """A stretch of a module's text, as Python's ``ast`` places a node.  A statement's key is its Span."""

    module: Module
    line: int
    col: int
    end_line: int
    end_col: int

    def __post_init__(self) -> None:
        if self.line < 1 or self.end_line < self.line or self.col < 0 or self.end_col < 0:
            raise KeyFormError(f"not a span: {self.line}:{self.col}-{self.end_line}:{self.end_col}")
        if self.end_line == self.line and self.end_col < self.col:
            raise KeyFormError(f"not a span: {self.line}:{self.col}-{self.end_line}:{self.end_col}")


#: A statement's key: the statement's Span (spec 1.1; the schema's ``StmtKey`` is a Span).
StmtKey = Span


@dataclass(frozen=True, slots=True)
class DefKey:
    """A function, class or lambda: its module, its PEP 3155 qualified name (``f.<locals>.g``, ``C.m``,
    ``f.<locals>.<lambda>``), and its place among the definitions of that module and name in source order, from 0."""

    module: Module
    qualname: str
    ordinal: int = 0

    def __post_init__(self) -> None:
        if self.ordinal < 0 or not self.qualname:
            raise KeyFormError(f"not a definition key: {self.qualname!r} #{self.ordinal}")


@dataclass(frozen=True, slots=True)
class ModuleBody:
    """A module's own statements, the scope the module runs at import."""

    module: Module


@dataclass(frozen=True, slots=True)
class ClassBody:
    """A class's own statements, the scope its ``class`` statement runs."""

    cls: DefKey


@dataclass(frozen=True, slots=True)
class SiteKey:
    """A place Python may call code from, and how (spec 2.1): a call, a decorator, an implicit dunder's syntax."""

    span: Span
    kind: str

    def __post_init__(self) -> None:
        if not SITE_KIND.match(self.kind):
            raise KeyFormError(f"not a site kind: {self.kind!r}")


@dataclass(frozen=True, slots=True)
class ArmKey:
    """One way through a compound statement (spec v0.6 1.1): an ``if``'s body or ``orelse``, a loop's body or
    ``orelse``, a ``try``'s body, n-th handler, ``orelse`` or ``finally``, a ``with``'s body, a ``match``'s n-th case.
    An ``orelse`` has a key with no ``else`` written: an ``if`` whose test is false, a loop that ended with no
    ``break``, a ``try`` whose body raised nothing (design p217 5)."""

    stmt: StmtKey
    part: str
    index: int = 0

    def __post_init__(self) -> None:
        if self.part not in ARM_PARTS or self.index < 0:
            raise KeyFormError(f"not an arm: {self.part!r} {self.index}")


@dataclass(frozen=True, slots=True)
class Binding:
    """A name bound by a statement."""

    stmt: StmtKey
    name: str


@dataclass(frozen=True, slots=True)
class Exit:
    """A way out of a function: a ``return`` or ``raise`` statement (*stmt*), or falling off its body's end
    (*def_*, kind ``fall_off``)."""

    kind: str
    stmt: Optional[StmtKey] = None
    def_: Optional[DefKey] = None

    def __post_init__(self) -> None:
        if self.kind == "fall_off":
            if self.def_ is None or self.stmt is not None:
                raise KeyFormError("a fall_off exit names its function and no statement")
        elif self.kind in ("return", "raise"):
            if self.stmt is None or self.def_ is not None:
                raise KeyFormError(f"a {self.kind} exit names its statement and no function")
        else:
            raise KeyFormError(f"not an exit kind: {self.kind!r}")


@dataclass(frozen=True, slots=True)
class OutsideType:
    """A class outside the corpus, by its fully qualified name: ``builtins.dict``, ``logging.Logger``."""

    fqname: str


@dataclass(frozen=True, slots=True)
class AttributeKey:
    """An attribute, by what declares it -- a class of the corpus, a module, a class outside -- and its name."""

    owner: Union[DefKey, Module, OutsideType]
    name: str


@dataclass(frozen=True, slots=True)
class FileLine:
    """A line of a file of a corpus that is not Python: a service unit, a configuration file."""

    corpus: Corpus
    path: str
    line: int


Key = Union[
    Corpus, Module, Span, DefKey, ModuleBody, ClassBody, SiteKey, ArmKey, Binding, Exit, OutsideType, AttributeKey,
    FileLine,
]  # fmt: skip
Scope = Union[DefKey, ModuleBody, ClassBody]


class ModuleTable:
    """The dump's ``modules`` table: each module once, a key's module written as its number (spec 0.5).  The numbers
    hold in one dump only; :func:`from_json` turns them back into modules."""

    def __init__(self, modules: tuple[Module, ...] = ()) -> None:
        self._modules: list[Module] = list(modules)
        self._numbers: dict[Module, int] = {module: n for n, module in enumerate(self._modules)}

    def number(self, module: Module) -> int:
        found = self._numbers.get(module)
        if found is None:
            found = self._numbers[module] = len(self._modules)
            self._modules.append(module)
        return found

    def module(self, number: int) -> Module:
        if not 0 <= number < len(self._modules):
            raise KeyFormError(f"no module {number} in the table")
        return self._modules[number]

    def to_json(self) -> list[dict[str, Any]]:
        return [_module_json(module) for module in self._modules]

    @classmethod
    def from_json(cls, rows: list[dict[str, Any]]) -> "ModuleTable":
        return cls(tuple(_module_from(row, None) for row in rows))


# --- JSON ---------------------------------------------------------------------------------------------------------


def _corpus_json(corpus: Corpus) -> dict[str, Any]:
    return {"system": corpus.system, "distribution": corpus.distribution}


def _module_json(module: Module) -> dict[str, Any]:
    return {"corpus": _corpus_json(module.corpus), "path": module.path}


def _module_ref(module: Module, table: Optional[ModuleTable]) -> Any:
    return table.number(module) if table is not None else _module_json(module)


def _span_json(span: Span, table: Optional[ModuleTable]) -> dict[str, Any]:
    return {
        "module": _module_ref(span.module, table),
        "line": span.line,
        "col": span.col,
        "end_line": span.end_line,
        "end_col": span.end_col,
    }


def _def_json(key: DefKey, table: Optional[ModuleTable]) -> dict[str, Any]:
    return {"module": _module_ref(key.module, table), "qualname": key.qualname, "ordinal": key.ordinal}


def to_json(key: Key, table: Optional[ModuleTable] = None) -> dict[str, Any]:
    """*key* as the dump writes it (the schema's field names); a module as its number in *table* where one is given."""
    if isinstance(key, Corpus):
        return _corpus_json(key)
    if isinstance(key, Module):
        return _module_json(key)
    if isinstance(key, Span):
        return _span_json(key, table)
    if isinstance(key, DefKey):
        return _def_json(key, table)
    if isinstance(key, ModuleBody):
        return {"module_body": _module_ref(key.module, table)}
    if isinstance(key, ClassBody):
        return {"class_body": _def_json(key.cls, table)}
    if isinstance(key, SiteKey):
        return {"span": _span_json(key.span, table), "kind": key.kind}
    if isinstance(key, ArmKey):
        return {"stmt": _span_json(key.stmt, table), "part": key.part, "index": key.index}
    if isinstance(key, Binding):
        return {"stmt": _span_json(key.stmt, table), "name": key.name}
    if isinstance(key, Exit):
        if key.kind == "fall_off":
            assert key.def_ is not None
            return {"def": _def_json(key.def_, table), "kind": key.kind}
        assert key.stmt is not None
        return {"stmt": _span_json(key.stmt, table), "kind": key.kind}
    if isinstance(key, OutsideType):
        return {"fqname": key.fqname}
    if isinstance(key, AttributeKey):
        return {"owner": to_json(key.owner, table), "name": key.name}
    if isinstance(key, FileLine):
        return {"corpus": _corpus_json(key.corpus), "path": key.path, "line": key.line}
    raise KeyFormError(f"not a key: {type(key).__name__}")


KindName = Literal[
    "Corpus", "Module", "Span", "StmtKey", "DefKey", "ModuleBody", "ClassBody", "SiteKey", "ArmKey", "Binding", "Exit",
    "OutsideType", "AttributeKey", "FileLine", "Scope", "Owner",
]  # fmt: skip


def _module_from(value: Any, table: Optional[ModuleTable]) -> Module:
    if isinstance(value, int) and not isinstance(value, bool):
        if table is None:
            raise KeyFormError("a module by number with no modules table")
        return table.module(value)
    _fields(value, {"corpus", "path"})
    return Module(_corpus_from(value["corpus"]), _string(value["path"]))


def _corpus_from(value: Any) -> Corpus:
    _fields(value, {"system", "distribution"})
    return Corpus(_string(value["system"]), _string(value["distribution"]))


def _span_from(value: Any, table: Optional[ModuleTable]) -> Span:
    _fields(value, {"module", "line", "col", "end_line", "end_col"})
    return Span(
        _module_from(value["module"], table),
        _int(value["line"]),
        _int(value["col"]),
        _int(value["end_line"]),
        _int(value["end_col"]),
    )


def _def_from(value: Any, table: Optional[ModuleTable]) -> DefKey:
    _fields(value, {"module", "qualname", "ordinal"})
    return DefKey(_module_from(value["module"], table), _string(value["qualname"]), _int(value["ordinal"]))


def from_json(value: Any, kind: KindName, table: Optional[ModuleTable] = None) -> Key:
    """The key *value* writes, read as *kind* -- the field's type in the record says which; ``Scope`` is a DefKey, a
    ModuleBody or a ClassBody and ``Owner`` an AttributeKey's owner, told apart by their fields.  Raises
    :class:`KeyFormError` on anything else: a dump the schema refuses is not read on."""
    if kind == "Corpus":
        return _corpus_from(value)
    if kind == "Module":
        return _module_from(value, table)
    if kind in ("Span", "StmtKey"):
        return _span_from(value, table)
    if kind == "DefKey":
        return _def_from(value, table)
    if kind == "ModuleBody":
        _fields(value, {"module_body"})
        return ModuleBody(_module_from(value["module_body"], table))
    if kind == "ClassBody":
        _fields(value, {"class_body"})
        return ClassBody(_def_from(value["class_body"], table))
    if kind == "Scope":
        if isinstance(value, dict) and "module_body" in value:
            return from_json(value, "ModuleBody", table)
        if isinstance(value, dict) and "class_body" in value:
            return from_json(value, "ClassBody", table)
        return _def_from(value, table)
    if kind == "SiteKey":
        _fields(value, {"span", "kind"})
        return SiteKey(_span_from(value["span"], table), _string(value["kind"]))
    if kind == "ArmKey":
        _fields(value, {"stmt", "part", "index"})
        return ArmKey(_span_from(value["stmt"], table), _string(value["part"]), _int(value["index"]))
    if kind == "Binding":
        _fields(value, {"stmt", "name"})
        return Binding(_span_from(value["stmt"], table), _string(value["name"]))
    if kind == "Exit":
        if isinstance(value, dict) and "def" in value:
            _fields(value, {"def", "kind"})
            return Exit(_string(value["kind"]), def_=_def_from(value["def"], table))
        _fields(value, {"stmt", "kind"})
        return Exit(_string(value["kind"]), stmt=_span_from(value["stmt"], table))
    if kind == "OutsideType":
        _fields(value, {"fqname"})
        return OutsideType(_string(value["fqname"]))
    if kind == "Owner":
        if isinstance(value, dict) and set(value) == {"fqname"}:
            return from_json(value, "OutsideType", table)
        if isinstance(value, dict) and "qualname" in value:
            return _def_from(value, table)
        return _module_from(value, table)
    if kind == "AttributeKey":
        _fields(value, {"owner", "name"})
        owner = from_json(value["owner"], "Owner", table)
        assert isinstance(owner, (DefKey, Module, OutsideType))
        return AttributeKey(owner, _string(value["name"]))
    if kind == "FileLine":
        _fields(value, {"corpus", "path", "line"})
        return FileLine(_corpus_from(value["corpus"]), _string(value["path"]), _int(value["line"]))
    raise KeyFormError(f"not a key kind: {kind!r}")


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


def _file(path: str) -> str:
    return path.rpartition("/")[2]


def _def_short(key: DefKey) -> str:
    """``C.m`` for a method -- the qualified name's last two parts where the part before the name is a class's --,
    the name alone otherwise; ``#n`` added where the ordinal is not 0 (the querier's design draft 3.3, C.4.3)."""
    parts = key.qualname.split(".")
    name = parts[-1]
    if len(parts) >= 2 and parts[-2] != "<locals>":
        name = f"{parts[-2]}.{name}"
    return name + (f"#{key.ordinal}" if key.ordinal else "")


def _def_full(key: DefKey) -> str:
    return f"{key.module.path}::{key.qualname}" + (f"#{key.ordinal}" if key.ordinal else "")


def _owner_display(owner: Union[DefKey, Module, OutsideType], form: str) -> str:
    if isinstance(owner, DefKey):
        return _def_full(owner) if form == "full" else _def_short(owner).rpartition(".")[2]
    if isinstance(owner, Module):
        return owner.path if form == "full" else _file(owner.path)
    return owner.fqname if form == "full" else owner.fqname.rpartition(".")[2]


def display(key: Key, form: str = "full") -> str:
    """*key* for a person to read: ``full`` names it uniquely within one dump, ``short`` is for output and need not
    be unique (spec 1.2; design p216 3.4, the querier's C.4.3 for ``short``).  Never parsed back."""
    if form not in FORMS:
        raise KeyFormError(f"not a display form: {form!r}")
    full = form == "full"
    if isinstance(key, Corpus):
        return f"{key.system}:{key.distribution}" if full else key.distribution
    if isinstance(key, Module):
        return key.path if full else _file(key.path)
    if isinstance(key, Span):
        if full:
            return f"{key.module.path}:{key.line}:{key.col}-{key.end_line}:{key.end_col}"
        return f"{_file(key.module.path)}:{key.line}"
    if isinstance(key, DefKey):
        return _def_full(key) if full else _def_short(key)
    if isinstance(key, ModuleBody):
        return f"{key.module.path if full else _file(key.module.path)}::<module>"
    if isinstance(key, ClassBody):
        return f"{display(key.cls, form)}::<body>"
    if isinstance(key, SiteKey):
        return f"{display(key.span, form)}/{key.kind}" if full else f"{display(key.span, form)} {key.kind}"
    if isinstance(key, ArmKey):
        return f"{display(key.stmt, form)}/{key.part}" + (f"[{key.index}]" if key.part in ("handler", "case") else "")
    if isinstance(key, Binding):
        return f"{key.name}@{display(key.stmt, form)}" if full else f"{key.name}@{key.stmt.line}"
    if isinstance(key, Exit):
        if key.kind == "fall_off":
            assert key.def_ is not None
            return f"fall_off@{display(key.def_, form)}"
        assert key.stmt is not None
        return f"{key.kind}@{display(key.stmt, form)}" if full else f"{key.kind}@{key.stmt.line}"
    if isinstance(key, OutsideType):
        return key.fqname if full else key.fqname.rpartition(".")[2]
    if isinstance(key, AttributeKey):
        return f"{_owner_display(key.owner, form)}.{key.name}"
    if isinstance(key, FileLine):
        return f"{key.path}:{key.line}" if full else f"{_file(key.path)}:{key.line}"
    raise KeyFormError(f"not a key: {type(key).__name__}")


def canonical(key: Key) -> str:
    """*key*'s JSON with sorted fields, no blanks and every module written out: the same text for equal keys."""
    return json.dumps(to_json(key), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def corpora(key: Key) -> frozenset[Corpus]:
    """The corpora *key* names, read off its fields."""
    found: set[Corpus] = set()
    pending: list[Any] = [key]
    while pending:
        here = pending.pop()
        if isinstance(here, Corpus):
            found.add(here)
        elif here is not None and hasattr(here, "__dataclass_fields__"):
            pending.extend(getattr(here, name) for name in here.__dataclass_fields__)
    return frozenset(found)


def node_id(key: Key, versions: Optional[Mapping[Corpus, str]] = None) -> str:
    """*key*'s id in an outside store: ``cm:<kind>:<blake2b-128 of its canonical JSON>``, opaque on purpose.  A store
    holding several pins passes the stamp's versions (spec 1.5): the version of each corpus the key names is added."""
    text = canonical(key)
    named = sorted(corpora(key) & set(versions or {}), key=lambda c: (c.system, c.distribution))
    if named:
        assert versions is not None
        text += "|" + ",".join(f"{c.system}:{c.distribution}@{versions[c]}" for c in named)
    digest = hashlib.blake2b(text.encode(), digest_size=16).hexdigest()
    return f"cm:{type(key).__name__}:{digest}"
