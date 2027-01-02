"""A line of PanDA's code that puts a column."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Optional

#: How a line puts it: into the thing's attribute; into the binds of a statement (one by one, or as a dict); as the
#: statement's own text; by a call of a method that puts it; under a name worked out at run time, into the binds or by
#: ``setattr``.
ATTRIBUTE, BIND, DICT, SQL, METHOD, OPEN_BIND, SETATTR = (
    "attribute",
    "bind",
    "dict",
    "sql",
    "method",
    "open bind",
    "setattr",
)
#: The ways that one statement's own line settles.
OF_STATEMENT = (BIND, DICT, SQL, OPEN_BIND)


@dataclass(frozen=True)
class Place:
    """statements: lines of the statement that the bind goes to
    bind: the bind's name in the statement
    written_by: the defs (``path::name``) that write the thing out and may come after this line
    constant: ``("=", v)``, or ``("^", head)`` of a text
    name, how_named, callers, statement_of: of a column named at run time: the open name, how its value was found, who
        may name it, and the def the statement stands in"""

    entity: str
    path: str
    line: int
    of: Optional[str]
    how: str
    formula: str
    constant: Optional[tuple[str, Any]] = None
    statements: tuple[int, ...] = ()
    bind: Optional[str] = None
    written_by: tuple[str, ...] = ()
    any_column: bool = False
    name: Optional[str] = None
    how_named: Optional[str] = None
    callers: tuple[str, ...] = ()
    statement_of: Optional[str] = None

    @property
    def at(self) -> tuple[str, int]:
        return self.path, self.line

    @property
    def last(self) -> str:
        return (self.of or "").split(".")[-1]

    @property
    def id(self) -> str:
        return f"{self.path.split('/')[-1]}:{self.line}"

    def to_json(self) -> dict[str, Any]:
        """Without what is not set."""
        return {k: v for k, v in asdict(self).items() if v not in (None, (), False)}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Place:
        lists = ("constant", "statements", "written_by", "callers")
        held: dict[str, Any] = {
            k: tuple(v) if k in lists else v for k, v in data.items()
        }
        return cls(**{"of": None, **held})
