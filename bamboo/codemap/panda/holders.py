"""Which def holds a print, and which a write, by the PrintSites and the Writes (M9 stage 3): what
:class:`bamboo.codemap.panda.standin.StandIn` answers from the old records, behind the same two calls.

Each record names its scope by its key, so no def is looked for by a line or a spelling.  A record of a module's or a
class's body has no def.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

from bamboo.codemap.core.keys import DefKey, SiteKey, from_json


#: The keys-schema versions this reads.  An older dump's reader is StandIn.
HOLDERS_KEYS = ("0.45.53", "0.45.54", "0.45.55", "0.45.56", "0.45.57")


class HoldersMissing(ValueError):
    """A dump of another version, or of a build that read no def: its silence says of no def that it prints or writes
    nothing."""


class Holders:
    """The print sites of each def, and the defs that write: *prints* and *writes*, records as the dump holds them."""

    def __init__(self, prints: Iterable[dict[str, Any]], writes: Iterable[dict[str, Any]]) -> None:
        sites: dict[DefKey, set[SiteKey]] = defaultdict(set)
        for one in prints:
            if _of_a_def(one["scope"]):
                site, scope = from_json(one["site"], "SiteKey"), from_json(one["scope"], "DefKey")
                assert isinstance(site, SiteKey) and isinstance(scope, DefKey)
                sites[scope].add(site)
        self._prints = {scope: sorted(held, key=_place) for scope, held in sites.items()}
        found = {from_json(one["scope"], "DefKey") for one in writes if _of_a_def(one["scope"])}
        self._writers = frozenset(one for one in found if isinstance(one, DefKey))

    @classmethod
    def of_fragment(cls, fragment: Any) -> Holders:
        version = getattr(fragment, "keys_schema", None)
        if version not in HOLDERS_KEYS:
            raise HoldersMissing(f"keys schema {version!r}: the defs that print and write are read here of {HOLDERS_KEYS}")
        if not fragment.defs:
            raise HoldersMissing("the build read no def: which prints or writes is not said")
        return cls(fragment.print_sites, fragment.writes)

    def prints_of(self, def_: DefKey) -> list[SiteKey]:
        """The calls of *def_*'s own body that print, in source order; a call with a record for each of its loggers is
        here once."""
        return list(self._prints.get(def_, ()))

    def write_holders(self) -> set[DefKey]:
        """The defs in whose own body a Write record stands: an attribute's assignment or a ``setattr``, whether or not a row
        is written of it, and a statement's.  Wider than StandIn's, which held the defs with an arm that writes a row
        or with a table's write."""
        return set(self._writers)


def _of_a_def(scope: dict[str, Any]) -> bool:
    return "qualname" in scope


def _place(site: SiteKey) -> tuple[int, int, int, int]:
    return (site.span.line, site.span.col, site.span.end_line, site.span.end_col)
