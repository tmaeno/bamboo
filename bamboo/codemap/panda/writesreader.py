"""writers_of and moving_off asked of a fragment, a build's or a dump's (spec 11.3; M3 row 2): :class:`WritesReader`
reads back what the build handed the two views -- the Writes, the statements, the write premises -- and the one thing no
other record holds, each class's order and the classes below it (:class:`ClassFamily`), and gives the build's own
answers.

A class with no record is refused (:class:`ClassFamilyMissing`), never read by its name: writers_of would call a list
complete that the build does not.  *mro* None says the order is not read, which writers_of keeps open; it is not "no
bases".
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Optional, cast

from bamboo.codemap.core.keys import AttributeKey, DefKey, KeyFormError, ModuleTable
from bamboo.codemap.core.keys import from_json as key_from_json
from bamboo.codemap.core.keys import to_json as key_json
from bamboo.codemap.panda import ddlwriters, movers
from bamboo.codemap.panda import writes as W
from bamboo.codemap.panda.premises import Premise, premise_from_json
from bamboo.codemap.panda.speccolumns import SpecColumns
from bamboo.codemap.sql.keys import StatementKey
from bamboo.codemap.sql.statement import Statement, statement_from_json

#: The keys-schema versions whose fragments carry the class families as core.bases reads them.  0.45.27 and 0.45.28
#: carry families read by the bases' names, which can miss a class below with nothing in *unresolved*: refused.
#: Those of 0.45.29 - 0.45.31 name the write premises as before v0.45.32: refused too.
FAMILY_KEYS = ("0.45.32", "0.45.33", "0.45.34", "0.45.35", "0.45.36", "0.45.37", "0.45.38", "0.45.39", "0.45.41",
               "0.45.42", "0.45.43", "0.45.45", "0.45.46", "0.45.47", "0.45.48", "0.45.49", "0.45.50", "0.45.51", "0.45.52", "0.45.53", "0.45.54", "0.45.55", "0.45.56", "0.45.57")  # fmt: skip


@dataclass(frozen=True)
class ClassFamily:
    """What the build read of *cls* (core.bases.ClassBases): its order when Python runs it (*mro*, itself first; None:
    not read, a base outside the corpus or not surely one class), the classes one of its methods may run as (*below*,
    itself first), and those that may be below it (*unresolved*)."""

    cls: DefKey
    mro: Optional[tuple[DefKey, ...]] = field()  # field(): dataclass would else read type.mro as its default
    below: tuple[DefKey, ...]
    unresolved: tuple[DefKey, ...] = ()


class FamiliesMissing(LookupError):
    """The fragment's keys schema carries no class families (an older or unstamped dump)."""


class ClassFamilyMissing(LookupError):
    """No record of the class asked about: the build did not read its family."""


def families(classes: Iterable[Any], mro: Optional[Callable[[DefKey], Optional[list[DefKey]]]],
             runs_as: Callable[[DefKey], tuple[list[DefKey], list[DefKey]]]) -> list[ClassFamily]:  # fmt: skip
    """The records of *classes* and of every class below one of them."""
    asked = [one for one in classes if isinstance(one, DefKey)]
    found: dict[DefKey, ClassFamily] = {}
    while asked:
        cls = asked.pop()
        if cls in found:
            continue
        order = mro(cls) if mro is not None else None
        below, unresolved = runs_as(cls)
        found[cls] = ClassFamily(cls, tuple(order) if order is not None else None, tuple(below), tuple(unresolved))
        asked.extend(below)
    return sorted(found.values(), key=lambda one: (one.cls.module.path, one.cls.qualname, one.cls.ordinal))


class WritesReader:
    """The two views over one fragment's records.  *view*: a FlowView over the pin's sources, for the Python conditions
    a store runs under; without one :attr:`conditions_read` is False, and a store's empty ``conditions`` says
    nothing."""

    def __init__(self, writes: Iterable[W.Write], premises: Iterable[Premise], columns: SpecColumns,
                 class_families: Iterable[ClassFamily], statements: Mapping[StatementKey, Statement],
                 view: Any = None, archived: Optional[Mapping[str, Any]] = None,
                 facts: Optional[Mapping[str, Any]] = None, tables: Iterable[Any] = ()) -> None:  # fmt: skip
        self.writes = tuple(writes)
        #: the facts of the database's own writers, None where the fragment holds none
        self.facts = facts or None
        self.premises = tuple(premises)
        self.columns = columns
        self.statements = statements
        self.view = view
        #: the tables some other client writes, or may, and those the DDL does not create (ddlwriters.Outside);
        #: *tables*: the TableRecords, with none of which no table is known to be the DDL's
        self.written_outside = ddlwriters.written_outside(self.writes, statements.values(), columns, archived, tables)
        self._families = {one.cls: one for one in class_families}
        self._answers: dict[AttributeKey, W.Writers] = {}

    @classmethod
    def of_fragment(cls, fragment: Any, view: Any = None) -> WritesReader:
        """The reader over *fragment*, a build's or a dump's.  Raises :class:`FamiliesMissing` on one whose keys schema
        does not carry the class families."""
        version = getattr(fragment, "keys_schema", None)
        if version not in FAMILY_KEYS:
            raise FamiliesMissing(f"keys schema {version!r} carries no class families ({FAMILY_KEYS})")
        statements = [statement_from_json(one) for one in fragment.statements]
        return cls((W.write_from_json(one) for one in fragment.writes),
                   (premise_from_json(one) for one in fragment.write_premises), SpecColumns.of_fragment(fragment),
                   (family_from_json(one) for one in fragment.class_families),
                   {one.key: one for one in statements}, view, getattr(fragment, "archive", None),
                   getattr(fragment, "ddl_writers", None), getattr(fragment, "tables", None) or ())  # fmt: skip

    @property
    def conditions_read(self) -> bool:
        """Whether a store's Python conditions were read (a FlowView was given)."""
        return self.view is not None

    def writers_of(self, attribute: AttributeKey) -> W.Writers:
        """:func:`bamboo.codemap.panda.writes.writers_of`'s answer for *attribute*, as the build gives it."""
        if attribute not in self._answers:
            self._answers[attribute] = W.writers_of(self.writes, attribute, self._mro, self._runs_as, self.premises,
                                                    self.columns, self.written_outside)  # fmt: skip
        return self._answers[attribute]

    def moving_off(self, attribute: AttributeKey, value: object) -> movers.Movers:
        """:func:`bamboo.codemap.panda.movers.moving_off`'s answer: what may move *attribute* off *value*."""
        return movers.moving_off(self.writers_of(attribute), self.writes, attribute, value, self.statements, self.view,
                                 self.facts)  # fmt: skip

    def values_of(self, write: W.Write, table: Optional[str] = None) -> movers.WriteValues:
        """:func:`bamboo.codemap.panda.movers.values_of`'s answer for one of the Writes."""
        return movers.values_of(write, table, self.statements)

    def _family(self, cls: DefKey) -> ClassFamily:
        if cls not in self._families:
            raise ClassFamilyMissing(f"{cls.module.path}::{cls.qualname}: the build recorded no family of this class")
        return self._families[cls]

    def _mro(self, cls: DefKey) -> Optional[list[DefKey]]:
        order = self._family(cls).mro
        return list(order) if order is not None else None

    def _runs_as(self, cls: DefKey) -> tuple[list[DefKey], list[DefKey]]:
        one = self._family(cls)
        return list(one.below), list(one.unresolved)


# --- JSON ---


def family_json(one: ClassFamily, table: Optional[ModuleTable] = None) -> dict[str, Any]:
    return {"cls": key_json(one.cls, table),
            "mro": [key_json(c, table) for c in one.mro] if one.mro is not None else None,
            "below": [key_json(c, table) for c in one.below],
            "unresolved": [key_json(c, table) for c in one.unresolved]}  # fmt: skip


def family_from_json(value: Mapping[str, Any], table: Optional[ModuleTable] = None) -> ClassFamily:
    if set(value) != {"cls", "mro", "below", "unresolved"}:
        raise KeyFormError(f"a ClassFamily's fields: {sorted(value)}")

    def defs(rows: Iterable[Any]) -> tuple[DefKey, ...]:
        return tuple(cast(DefKey, key_from_json(one, "DefKey", table)) for one in rows)

    (cls,) = defs([value["cls"]])
    return ClassFamily(cls, defs(value["mro"]) if value["mro"] is not None else None, defs(value["below"]),
                       defs(value["unresolved"]))  # fmt: skip
