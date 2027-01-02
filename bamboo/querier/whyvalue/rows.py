"""The rows at hand: the row as it was written, and the task, the site and the parameters as they are today."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

from . import stored
from .panda import SITE, TASK, Told
from .pin import Pin


def as_thing(spec: Any, held: Optional[Mapping[str, Any]]) -> Any:
    """A thing of this class that holds these columns."""
    if held is None:
        return None
    one = spec.__new__(spec)
    for name, value in held.items():
        try:
            object.__setattr__(one, name, value)
        except AttributeError:
            pass
    return one


class Rows:
    """What is today's drops no line: it is told only where :attr:`today` is set, to mark the lines that are left."""

    def __init__(
        self,
        pin: Pin,
        spec: type,
        row: Mapping[str, Any],
        task: Optional[Mapping[str, Any]] = None,
        site: Optional[Mapping[str, Any]] = None,
        parameters: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.pin, self.spec, self.row, self.parameters = pin, spec, row, parameters
        self._names = {name.lower(): name for name in row}
        self._declared = {a.lower(): a for a in pin.panda.columns(spec)}
        self.of_today = {
            TASK.spec: as_thing(pin.panda.specs[TASK.spec], task),
            SITE: as_thing(pin.panda.specs[SITE], site),
        }
        self.today = False

    def __contains__(self, column: str) -> bool:
        return column.lower() in self._names

    def shown(self, column: str) -> Any:
        return self.row[self._names[column.lower()]]

    def name(self, column: str) -> str:
        """As the class spells it."""
        return self._declared.get(column.lower(), column)

    def held(self, column: str) -> list[Any]:
        """All that the thing may have held for the row to show this."""
        name = self.name(column)
        whole = stored.types_of(self.spec).get(name) == "int"
        level = self.pin.whole.level(name, self.spec.__name__) if whole else 0
        found = stored.held(self.spec, name, self.shown(column), level)
        if any(one is stored.OPEN for one in found):
            raise Told("cut or kept in another form")
        return [_plain(one) for one in found]

    def fits(self, column: str, value: Any) -> bool:
        return not stored.differs(
            self.spec, self.name(column), value, self.shown(column)
        )

    def cut_at(self, column: str) -> Optional[int]:
        """The length the class cuts the column at."""
        found: Optional[int] = (getattr(self.spec, "_limitLength", None) or {}).get(
            self.name(column)
        )
        return found

    def use_today(self) -> None:
        if not self.today:
            raise Told("a value of today")


def _plain(one: Any) -> Any:
    if isinstance(one, stored.Near):
        return one.value
    return str(one.value) if isinstance(one, stored.AsText) else one
