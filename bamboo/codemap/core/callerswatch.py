"""The build guard of the outside-call lock (design x13_cx/p228/M2/step7/design_outside_lock.d5.md, the harness's
condition 1, agreed R1353): while the tie, print, handed and unread builds run, every read of a definition's callers
(:meth:`Sites.callers_of <bamboo.codemap.core.view.Sites.callers_of>`) must show in the record built on it as the
premise callers-seen, so a reader that will not stand on callers-seen (the querier's outside-corpus) sees it.

A :class:`CallersWatch` installed on the build's :class:`~bamboo.codemap.core.view.Sites` notes each read in every
frame open at the time.  The builds open frames where a record's inputs are computed and check each when the record
is made:

- a walk (``WrapsWalk.of``) that read callers must say so (``Reached.through_callers``);
- a record made under a frame that read callers must hold callers-seen among its premises (:meth:`check_record`);
- a handed record reads only its own definition's callers, and its reader names callers-seen (:meth:`check_own`);
- at the end, every read was inside some record's frame (:meth:`check_attributed`) and every definition read is one
  the unheld census checks (:meth:`check_census`).

Each failure refuses the build (:class:`CallersRefused`).  With no watch installed, :func:`watch_of` gives one that
sees nothing, so a builder run alone (a test's) is unchanged.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Collection, Iterable, Iterator, Optional

from bamboo.codemap.core.census import CALLERS_SEEN
from bamboo.codemap.core.keys import DefKey

_ATTRIBUTE = "callers_watch"


class CallersRefused(RuntimeError):
    """A build read a definition's callers and the record built on it does not name callers-seen."""


class CallersWatch:
    """The reads of one :class:`Sites`'s callers_of while installed, and the frames open over them."""

    def __init__(self, sites: Any) -> None:
        self.sites = sites
        #: Every read, in order; a frame holds the positions of the reads made while it was open.
        self.reads: list[DefKey] = []
        self._frames: list[list[int]] = []
        #: The reads some record's frame took.
        self.attributed: set[int] = set()
        self._original: Optional[Callable[[DefKey], Any]] = None

    # --- install ---

    def install(self) -> "CallersWatch":
        if getattr(self.sites, _ATTRIBUTE, None) is not None:
            raise RuntimeError("a CallersWatch is installed on these Sites already")
        original = self.sites.callers_of

        def watched(key: DefKey) -> Any:
            self.reads.append(key)
            place = len(self.reads) - 1
            for frame in self._frames:
                frame.append(place)
            return original(key)

        self._original = original
        self.sites.callers_of = watched
        setattr(self.sites, _ATTRIBUTE, self)
        return self

    def uninstall(self) -> None:
        if getattr(self.sites, _ATTRIBUTE, None) is self:
            del self.sites.callers_of  # the instance's wrapper; the class's method shows again
            delattr(self.sites, _ATTRIBUTE)

    # --- frames ---

    @contextmanager
    def frame(self) -> Iterator[list[int]]:
        """A frame over what runs inside: the positions of the callers reads made there."""
        held: list[int] = []
        self._frames.append(held)
        try:
            yield held
        finally:
            # by identity: a walk's frame opens as empty as the record's around it, and lists compare by contents
            self._frames[:] = [one for one in self._frames if one is not held]

    @contextmanager
    def record(self) -> Iterator[list[int]]:
        """A record's frame: as :meth:`frame`, and its reads are attributed to a record (:meth:`check_attributed`)."""
        with self.frame() as held:
            try:
                yield held
            finally:
                self.attributed.update(held)

    def keys(self, held: Iterable[int]) -> list[DefKey]:
        return list(dict.fromkeys(self.reads[one] for one in held))

    # --- checks ---

    def check_walk(self, held: Collection[int], through_callers: bool, what: str) -> None:
        """A walk that read callers (*held*) must return through_callers."""
        if held and not through_callers:
            self._refuse(f"{what}: a walk read callers and does not say so (through_callers)", held)

    def check_record(self, held: Collection[int], premises: Iterable[str], what: str) -> None:
        """A record made under a frame that read callers (*held*) must hold callers-seen among *premises*."""
        if held and CALLERS_SEEN not in premises:
            self._refuse(f"{what}: built on a callers read and names no {CALLERS_SEEN}", held)

    def check_own(self, held: Collection[int], key: DefKey, what: str) -> None:
        """A record that is a definition's callers list (a handed record) reads only that definition's callers."""
        others = [one for one in held if self.reads[one] != key]
        if others:
            self._refuse(f"{what}: reads callers of definitions besides its own {key}", others)

    def check_attributed(self, held: Collection[int], what: str) -> None:
        """Every read in *held* (an outer frame) was inside some record's frame."""
        loose = [one for one in held if one not in self.attributed]
        if loose:
            self._refuse(f"{what}: callers read outside any record's frame", loose)

    def check_census(self, read_callers: Collection[DefKey], what: str) -> None:
        """Every definition read is one the unheld census checks (the walk's read_callers)."""
        missing = [one for one, key in enumerate(self.reads) if key not in read_callers]
        if missing:
            self._refuse(f"{what}: callers read of definitions the unheld census does not check", missing)

    def _refuse(self, why: str, held: Iterable[int]) -> None:
        keys = self.keys(held)
        named = ", ".join(f"{one.module.path}::{one.qualname}" for one in keys[:5])
        more = f" and {len(keys) - 5} more" if len(keys) > 5 else ""
        raise CallersRefused(f"{why} ({named}{more})")


class _Off:
    """The watch of Sites none is installed on: it sees no read, so every check passes."""

    @contextmanager
    def frame(self) -> Iterator[list[int]]:
        yield []

    record = frame

    def check_walk(self, held: Collection[int], through_callers: bool, what: str) -> None:
        return None

    def check_record(self, held: Collection[int], premises: Iterable[str], what: str) -> None:
        return None

    def check_own(self, held: Collection[int], key: DefKey, what: str) -> None:
        return None


OFF = _Off()


def watch_of(sites: Any) -> Any:
    """The :class:`CallersWatch` installed on *sites*, else one that sees nothing."""
    found = getattr(sites, _ATTRIBUTE, None)
    return found if found is not None else OFF
