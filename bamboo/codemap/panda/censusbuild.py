"""The stamp's censuses for a PanDA build (core.census; spec 1.5 / 11.1, M1 step 4a; the auditor's R530 / R532 / R533):
the five censuses the logger stage already runs, each with its forms, boundary, hits and the verdicts of the premises
resting on it.  No census runs here: :func:`stamps` records what the build read."""

from __future__ import annotations

from collections import Counter
from typing import Collection, Sequence

from bamboo.codemap.core import census as C
from bamboo.codemap.core import prints as P
from bamboo.codemap.core.keys import Module
from bamboo.codemap.core.rebound import MODULE_STORE_FORMS, ModuleStore
from bamboo.codemap.panda.loggerbuild import (
    CHOSEN_NAME_ALL_FORMS,
    PROFILE_FORMS,
    SUFFIX_MAKER_FORMS,
)

Hit = tuple[Module, int, str]


def _hits(found: Sequence[Hit]) -> tuple[dict[str, object], ...]:
    return tuple({"module": module.path, "line": line, "form": form} for module, line, form in found)


def _verdict(key: str, broken: bool) -> C.Verdict:
    return C.Verdict(key, C.BROKEN if broken else C.HOLDS)


def stamps(profile_turns: Sequence[Hit], suffix_hits: Sequence[Hit], suffix_makers_read: bool,
           corpus_loads: Sequence[Hit], past_loads: Sequence[Hit], wsgi: Collection[str],
           module_stores: Sequence[ModuleStore], writers: Sequence[P.UnreadWriter]) -> list[C.CensusStamp]:  # fmt: skip
    """The five censuses of one build, in :data:`core.census.NAMES`' order.

    - memory-profile-turns (P: memory-profiling-off, broken by any hit);
    - suffix-makers ((b): suffix-makers-read, broken by a hit the build does not read as a maker call --
      LoggerBuilder.suffix_makers_read);
    - chosen-name-loads (module-name, broken by any hit in the corpus or a walked-past file; the WSGI scripts are its
      named exception, written as ``named``);
    - module-stores (no verdict: each store is read as a binding, an unread one a stand-in where read), each hit with
      its target, name and whether its value is read;
    - unread-writers (counted by form; the records are the dump's unread_writers), no premise: step 5 counts a file
      write to a path it does not know for every file (the harness's E1, R539)."""
    loads = [*corpus_loads, *past_loads]
    stores = tuple({"module": one.module.path, "line": one.line, "form": one.form, "target": one.target,
                    "name": one.name, "value_read": one.value is not None} for one in module_stores)  # fmt: skip
    by_form = dict(sorted(Counter(one.form for one in writers).items()))
    return [
        C.CensusStamp(C.MEMORY_PROFILE_TURNS, C.OVER[C.MEMORY_PROFILE_TURNS], PROFILE_FORMS,
                      C.BOUNDARIES[C.MEMORY_PROFILE_TURNS], len(profile_turns), _hits(profile_turns),
                      premises=(_verdict(C.MEMORY_PROFILING_OFF, bool(profile_turns)),)),
        C.CensusStamp(C.SUFFIX_MAKERS, C.OVER[C.SUFFIX_MAKERS], SUFFIX_MAKER_FORMS, C.BOUNDARIES[C.SUFFIX_MAKERS],
                      len(suffix_hits), _hits(suffix_hits),
                      premises=(_verdict(C.SUFFIX_MAKERS_READ, not suffix_makers_read),)),
        C.CensusStamp(C.CHOSEN_NAME_LOADS, C.OVER[C.CHOSEN_NAME_LOADS], CHOSEN_NAME_ALL_FORMS,
                      C.BOUNDARIES[C.CHOSEN_NAME_LOADS], len(loads), _hits(loads), named=tuple(sorted(wsgi)),
                      premises=(_verdict(C.MODULE_NAME, bool(loads)),)),
        C.CensusStamp(C.MODULE_STORES, C.OVER[C.MODULE_STORES], MODULE_STORE_FORMS, C.BOUNDARIES[C.MODULE_STORES],
                      len(stores), stores),
        C.CensusStamp(C.UNREAD_WRITERS, C.OVER[C.UNREAD_WRITERS], P.UNREAD_FORMS, C.BOUNDARIES[C.UNREAD_WRITERS],
                      len(writers), by_form=by_form),
    ]  # fmt: skip
