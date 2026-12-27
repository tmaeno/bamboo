"""The places a line names of the frames above the def that printed it (design "written-value", d3).

What a hole of a print holds is read off the code, and :meth:`CallerLines.places_said` reads it off a held line: of each
frame it shows, the file's last name, the line and the def's name.

**The elements** are the standard library's and the language's, and no name of a corpus's:

- a frame: ``sys._getframe(n)``, *n* a constant, ``inspect.currentframe()`` and ``.f_back`` of one;
- what a frame says: ``.f_lineno``, ``.f_code.co_name``, ``.f_code.co_filename``, and ``os.path.basename`` of the last;
- how a value comes to the hole: a name with one binding, a call of a def that returns one value (its frames are one
  nearer), what is handed to its parameter, an f-string's hole with nothing written beside its value, and ``+``.

Any other form is not read, and the hole says nothing.  Which frame is meant is counted from the print's own def: 1 is its
caller.  A miscounted one (a decorator that stands between) names a place where no call is, and so none.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Union

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.keys import DefKey, ModuleBody, Span
from bamboo.codemap.core.view import ViewError
from bamboo.querier.tieholds import hole_expr

if TYPE_CHECKING:
    from bamboo.querier.pinviews import PinViews
    from bamboo.querier.place import Placed

NAME, PATH, FILE, LINE = "name", "path", "file", "line"
#: what the attribute of a frame's code, or of the frame, says
_OF_CODE = {"co_name": NAME, "co_filename": PATH}
_PATTERNS = {NAME: r"<?\w+>?", PATH: r"[^\s:]+", FILE: r"[^\s:/]+", LINE: r"\d+"}
#: how many steps a value is followed: past any that is written, so that one that comes round to itself ends
_DEPTH = 60


@dataclass(frozen=True)
class Part:
    """What a value shows of the frame *up* above the def that reads it: NAME, PATH, FILE or LINE."""

    kind: str
    up: int


@dataclass(frozen=True)
class _Frame:
    up: int


@dataclass(frozen=True)
class _Code:
    up: int


#: a text's parts in order: written ones and those of a frame
Parts = tuple[Union[str, Part], ...]
_Got = Union[_Frame, _Code, Parts, None]


@dataclass(frozen=True)
class Place:
    """A place a line names: the *file*'s last name and the *line*, and the *name* of the def, None where it shows none."""

    file: str
    line: int
    name: Optional[str]


class CallerLines:
    """See the module docstring; one per pin."""

    def __init__(self, pin: PinViews) -> None:
        self.pin = pin
        self._parts: dict[Any, Optional[Parts]] = {}

    def places_said(self, placed: Placed) -> dict[int, Place]:
        """The places that a line, *placed* at a print, names, by how many frames above the print's def each is; none of a
        frame it shows no file and no line of, or two ways."""
        said: dict[tuple[int, str], Optional[str]] = {}
        for hole, text in placed.captures.items():
            parts = self._read(hole_expr(placed, hole)) if hole in placed.sole else None
            for at, one in (_taken(parts, text) if parts is not None else {}).items():
                said[at] = one if said.get(at, one) == one else None
        found = {}
        for up in {up for up, _kind in said}:
            file, line = said.get((up, FILE)) or (said.get((up, PATH)) or "").rpartition("/")[2], said.get((up, LINE))
            if file and line and None not in (said.get((up, kind), "") for kind in (FILE, PATH, NAME)):
                found[up] = Place(file, int(line), said.get((up, NAME)))
        return found

    def as_shown(self, value: Any, up: int, place: Place) -> Optional[str]:
        """The text that *value*, a hole's, holds where the frame *up* above the print's def is at *place*; None where it
        shows another frame as well, or not the file and the line."""
        parts = self._read(value) or ()
        said = {NAME: place.name, FILE: place.file, LINE: str(place.line)}
        shown = [one if isinstance(one, str) else said.get(one.kind) if one.up == up else None for one in parts]
        kinds = {one.kind for one in parts if isinstance(one, Part)}
        return "".join(map(str, shown)) if {FILE, LINE} <= kinds and None not in shown else None

    def _read(self, value: Any) -> Optional[Parts]:
        """The parts of *value*, a hole's; None where it shows no frame."""
        span = getattr(value, "span", None)
        if span is None:
            return None
        if span not in self._parts:
            try:
                got = self._value(value, self._def_at(span), {}, _DEPTH)
            except ViewError:
                got = None
            self._parts[span] = got if isinstance(got, tuple) and any(isinstance(one, Part) for one in got) else None
        return self._parts[span]

    def _def_at(self, span: Span) -> Optional[DefKey]:
        return self.pin.flow.function_of(self.pin.flow.statement_of(span))

    def _value(self, value: Any, def_: Optional[DefKey], given: Mapping[str, _Got], left: int) -> _Got:
        """What *value* holds in a run of *def_*, whose parameters hold *given*."""
        if left == 0 or def_ is None:
            return None
        if isinstance(value, E.Constant):
            return (value.value,) if isinstance(value.value, str) else None
        if isinstance(value, E.Name):
            return self._bound(value, def_, given, left)
        if isinstance(value, E.Attribute):
            base = self._value(value.value, def_, given, left - 1)
            if isinstance(base, _Frame):
                said: dict[str, _Got] = {"f_back": _Frame(base.up + 1), "f_code": _Code(base.up), "f_lineno": (Part(LINE, base.up),)}
                return said.get(value.attr)
            return (Part(_OF_CODE[value.attr], base.up),) if isinstance(base, _Code) and value.attr in _OF_CODE else None
        if isinstance(value, E.Template):
            return self._joined([(one.text,) if isinstance(one, E.Literal) else self._value(one.value, def_, given, left - 1)
                                 if one.spec is None and one.conversion in (None, "s") and one.written in (None, "%s", "{}")
                                 and one.after is None else None for one in value.parts])  # fmt: skip
        if isinstance(value, E.BinOp) and value.op == "Add":
            return self._joined([self._value(one, def_, given, left - 1) for one in (value.left, value.right)])
        return self._called(value, def_, given, left) if isinstance(value, E.Call) else None

    @staticmethod
    def _joined(parts: Sequence[_Got]) -> _Got:
        return None if any(not isinstance(one, tuple) for one in parts) else tuple(
            each for one in parts if isinstance(one, tuple) for each in one)  # fmt: skip

    def _bound(self, name: E.Name, def_: DefKey, given: Mapping[str, _Got], left: int) -> _Got:
        flow = self.pin.flow
        if name.binding is None:
            return None
        if name.binding.stmt == flow.index.records[def_].span:
            return given.get(name.id)
        value = flow.value_of(name.binding)
        return self._value(flow.expr_of(value), def_, given, left - 1) if isinstance(value, Span) else None

    def _called(self, call: E.Call, def_: DefKey, given: Mapping[str, _Got], left: int) -> _Got:
        dotted = self._dotted(call.func, def_)
        if dotted == "sys._getframe":
            up = call.args[0].value if len(call.args) == 1 and isinstance(call.args[0], E.Constant) else None if call.args else 0
            return _Frame(up) if type(up) is int and up >= 0 and not call.keywords else None
        if dotted == "inspect.currentframe":
            return None if call.args or call.keywords else _Frame(0)
        if dotted == "os.path.basename":
            got = self._value(call.args[0], def_, given, left - 1) if len(call.args) == 1 and not call.keywords else None
            return (Part(FILE, got[0].up),) if isinstance(got, tuple) and len(got) == 1 and isinstance(
                got[0], Part) and got[0].kind in (PATH, FILE) else None  # fmt: skip
        return self._returned(call, def_, given, left)

    def _returned(self, call: E.Call, def_: DefKey, given: Mapping[str, _Got], left: int) -> _Got:
        """What the one def that *call* runs returns, its frames counted from *def_*."""
        flow = self.pin.flow
        outcomes = [out for one in self.pin.sites.calls_from(def_) if one.site.span == call.span for out in one.outcomes]
        targets = {(to.def_, to.mode, to.via) for out in outcomes for to in out.targets}
        if len(targets) != 1 or any(out.open for out in outcomes):
            return None
        ((to, mode, via),) = targets
        exits = flow.exits_of(to) if mode == "inline" and not flow.index.records[to].is_async else ()
        returned = flow.returns_of(to)
        if len(returned) != 1 or returned[0].value is None or any(way.exit.kind == "fall_off" for way in exits) or not exits:
            return None
        site = next(one.site for one in self.pin.sites.calls_from(def_) if one.site.span == call.span)
        handed = {name: self._value(flow.expr_of(arg.expr), def_, given, left - 1)
                  for name, arg in flow.arguments_at(site, to, via).items() if arg.expr is not None and arg.how == "filled"}
        got = self._value(flow.expr_of(returned[0].value), to, {name: _moved(one, 1) for name, one in handed.items()}, left - 1)
        return _moved(got, -1)

    def _dotted(self, func: Any, def_: DefKey) -> Optional[str]:
        """The standard library's name for *func*, by the imports that bind its first name."""
        names: list[str] = []
        while isinstance(func, E.Attribute):
            names.insert(0, func.attr)
            func = func.value
        if not isinstance(func, E.Name) or func.span is None or self.pin.flow.name_stop(func.span) is not None:
            return None
        flow, module = self.pin.flow, def_.module
        bound = list(func.bindings) or [one.binding for one in flow.bindings_of(ModuleBody(module)) if one.binding.name == func.id]
        if len(bound) != 1:
            return None
        for node in ast.walk(flow.index.trees[module]):
            if isinstance(node, (ast.Import, ast.ImportFrom)) and (node.lineno, node.col_offset) == (
                    bound[0].stmt.line, bound[0].stmt.col):  # fmt: skip
                for one in node.names:
                    if (one.asname or one.name.partition(".")[0]) == func.id:
                        if isinstance(node, ast.Import):
                            return ".".join((one.name if one.asname else func.id, *names))
                        return ".".join((node.module or "", one.name, *names)) if node.level == 0 else None
        return None


def _moved(got: _Got, by: int) -> _Got:
    """*got*, its frames counted from a def *by* calls deeper; None where one is then the reading def's callee."""
    if isinstance(got, (_Frame, _Code)):
        return type(got)(got.up + by) if got.up + by >= 0 else None
    if got is None or any(isinstance(one, Part) and one.up + by < 0 for one in got):
        return None
    return tuple(Part(one.kind, one.up + by) if isinstance(one, Part) else one for one in got)


def _taken(parts: Parts, text: str) -> dict[tuple[int, str], Optional[str]]:
    """What *text*, written of *parts*, shows of each frame, by how far up it is and by kind; None for what it shows in
    two ways, and nothing where the text is not so written."""
    asked = [one for one in parts if isinstance(one, Part)]
    found = re.fullmatch("".join(re.escape(one) if isinstance(one, str) else f"({_PATTERNS[one.kind]})" for one in parts), text)
    said: dict[tuple[int, str], Optional[str]] = {}
    for part, one in zip(asked, found.groups() if found is not None else (), strict=False):
        at = (part.up, part.kind)
        said[at] = one if said.get(at, one) == one else None
    return said
