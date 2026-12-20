"""The outside-call lock's stops (design x13_cx/p228/M2/step7/design_outside_lock.d5.md, agreed R1353): the corpus
definitions code outside the corpus may call with no call site the records hold, each stopped in
:meth:`Sites.callers_of <bamboo.codemap.core.view.Sites.callers_of>` by a rule the build computes per pin.

A definition in several parts takes the first, in this order:

- A, an override: a method an object of a corpus class runs whose name a class outside the corpus later in its order
  defines too (mypy's :meth:`~bamboo.codemap.core.types_mypy.Types.overrides`: a ``logging.Handler`` subclass's
  ``emit``) -- that class's own code may call it.  ``implicit:called back: overrides <module>.<Class>.<method>``, one
  per outside class.
- R, a starter's run: the ``run`` a ``threading.Thread`` or ``multiprocessing.Process`` subclass's ``start()`` runs
  (:meth:`~bamboo.codemap.core.calls.Calls.starts_run`).  ``implicit:called back: run of a starter``.
- U, a base not read: every non-dunder method an object of a class runs where a base in the class's order is no
  builtin, no corpus class and no import the map reads (:meth:`~bamboo.codemap.core.calls.Types.outside_bases_read`).
  ``implicit:called back: a base not read``.
- B, a class over an outside base: every non-dunder method an object of a class runs where the class's order holds a
  base outside the corpus other than a builtin -- outside code may call it by a computed name (``cmd.Cmd``'s
  ``do_<x>``; no table of such callers, R1330 1).  ``implicit:called back: a method of a class over
  <module>.<Class>``, one per outside base.
- P, an accessor: a property's getter, setter or deleter (the index record's accessor), which attribute access runs.
  ``implicit:accessor``.

The methods an object of a class runs are, per name, those of the first corpus class in its order defining it (every
definition of the name there, alternatives too).  Dunders are left out: :meth:`Sites.callers_of` stops each with
``implicit:<name>`` already.  None of the stops starts with the MCP request stop, so a dump reader's premise_drop keeps
them.
"""

from __future__ import annotations

import ast
from collections import Counter
from typing import Optional

from bamboo.codemap.core.calls import Calls
from bamboo.codemap.core.corpus import KEY_ATTRIBUTE
from bamboo.codemap.core.keys import ClassBody, DefKey

OVERRIDES = "implicit:called back: overrides "
STARTER_RUN = "implicit:called back: run of a starter"
BASE_NOT_READ = "implicit:called back: a base not read"
OVER = "implicit:called back: a method of a class over "
ACCESSOR = "implicit:accessor"
#: The parts in the order a definition takes the first of.
PARTS = ("A", "R", "U", "B", "P")
_RUN = "run"


def _dunder(name: str) -> bool:
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


class Callbacks:
    """The parts over one corpus's :class:`Calls`, each definition's stops and each part's count."""

    def __init__(self, calls: Calls) -> None:
        self.calls = calls
        self.index = calls.index
        #: Each corpus class's own methods, by name: every function record whose scope is the class's body.
        self.methods: dict[DefKey, dict[str, list[DefKey]]] = {}
        for key, record in self.index.records.items():
            if record.kind == "function" and isinstance(record.parent, ClassBody):
                self.methods.setdefault(record.parent.cls, {}).setdefault(record.name, []).append(key)
        self.parts: dict[str, dict[DefKey, list[str]]] = {part: {} for part in PARTS}

    def stops(self) -> dict[DefKey, list[str]]:
        """Each definition in the set -> its part's stops (the first part only), in the index's order."""
        for key, record in self.index.records.items():
            if record.kind == "class":
                self._class(key)
            elif record.kind == "function" and record.accessor not in ("none", ""):
                self._add("P", key, ACCESSOR)
        found: dict[DefKey, list[str]] = {}
        for part in PARTS:
            for key, held in self.parts[part].items():
                if key not in found:
                    found[key] = held
        return {key: found[key] for key in self.index.records if key in found}

    def counts(self) -> dict[str, int]:
        """Each part's definitions, before the first-part rule, and the set's size after it (the build log)."""
        taken: set[DefKey] = set()
        counted: Counter[str] = Counter()
        for part in PARTS:
            counted[part] = len(self.parts[part])
            counted[f"{part} (first)"] = len(set(self.parts[part]) - taken)
            taken |= set(self.parts[part])
        counted["set"] = len(taken)
        return dict(counted)

    def _add(self, part: str, key: DefKey, stop: str) -> None:
        held = self.parts[part].setdefault(key, [])
        if stop not in held:
            held.append(stop)

    def _class(self, key: DefKey) -> None:
        held = self.calls.definition(key)
        if held is None:
            return
        file, cls = held
        if not isinstance(cls, ast.ClassDef):
            return
        for method in self.calls.typed.overrides(key):
            for owner in self.calls.typed.overridden(method):
                self._add("A", method, f"{OVERRIDES}{owner}.{method.qualname.rpartition('.')[2]}")
        runs = self._runs(file, cls)
        if self.calls.starts_run((file, cls)):
            for method in runs.get(_RUN, ()):
                self._add("R", method, STARTER_RUN)
        bases, unread = self.calls.types.outside_bases_read(file, cls)
        over = sorted(f"{module}.{name}" for module, name in bases if module != "builtins")
        for name, methods in runs.items():
            if _dunder(name):
                continue
            for method in methods:
                if unread:
                    self._add("U", method, BASE_NOT_READ)
                for base in over:
                    self._add("B", method, f"{OVER}{base}")

    def _runs(self, file: str, cls: ast.ClassDef) -> dict[str, list[DefKey]]:
        """The methods an object of *cls* runs: per name, every definition of the first corpus class in its order
        (:meth:`Types.mro`) that defines the name."""
        found: dict[str, list[DefKey]] = {}
        for _where, holder in self.calls.types.mro(file, cls):
            holder_key: Optional[DefKey] = getattr(holder, KEY_ATTRIBUTE, None)
            if holder_key is None:
                continue
            for name, methods in self.methods.get(holder_key, {}).items():
                found.setdefault(name, list(methods))
        return found


def stops(calls: Calls) -> tuple[dict[DefKey, list[str]], dict[str, int]]:
    """(each definition in the lock's set -> its stops, each part's count): :class:`Callbacks` over *calls*."""
    held = Callbacks(calls)
    return held.stops(), held.counts()
