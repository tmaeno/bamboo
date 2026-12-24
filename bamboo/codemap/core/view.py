"""The CallSite records read (spec 2.3; design p216 5.7 and x13_cx/p219/design_step5.md).

The dump holds one :class:`~bamboo.codemap.core.callsites.CallSite` per site and one ``DefRecord`` per definition;
what the map's readers ask of them is computed here, not stored: :class:`Sites` answers spec 2.3's views in keys.

:class:`Spelled` is interim (tmaeno, 2026-12-06): today's ``ReachCall`` / ``ReachHole`` meaning over the same
records, with today's owner spellings, for the readers that compare owner strings until step 9 gives every record its
keys.  It is deleted at step 9 (a strict xfail test holds that).
"""

from __future__ import annotations

import ast
import json
import re
from collections import Counter, deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Iterable,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Union,
    cast,
)

from bamboo.codemap.core import calls as C
from bamboo.codemap.core import census as _census
from bamboo.codemap.core import classes as _classes
from bamboo.codemap.core import frames as _frames
from bamboo.codemap.core import keys as K
from bamboo.codemap.core import reach
from bamboo.codemap.core import unheld as _unheld
from bamboo.codemap.core.callfacts import may_bind
from bamboo.codemap.core.callsites import (
    BUILDER_PLACING,
    PLACING,
    CallSite,
    Closed,
    Outcome,
    Target,
)
from bamboo.codemap.core.classes import (
    ClassAnswer as ClassAnswer,  # the class of a value (v0.45.17, P-d2)
)
from bamboo.codemap.core.classes import ClassIndex as ClassIndex
from bamboo.codemap.core.classes import NotAClass as NotAClass
from bamboo.codemap.core.classes import ReadChange as ReadChange
from bamboo.codemap.core.closing import (
    PREMISE_KEYS as CLOSING_PREMISE_KEYS,  # noqa: F401  (published)
)
from bamboo.codemap.core.closing import is_assumption as is_assumption
from bamboo.codemap.core.closing import premise_key as premise_key
from bamboo.codemap.core.corpus import (
    KEY_ATTRIBUTE,
    DefIndex,
    DefRecord,
    base_name,
    span_of,
)
from bamboo.codemap.core.flowview import END as END
from bamboo.codemap.core.flowview import UNSET as UNSET
from bamboo.codemap.core.flowview import Arg as Arg
from bamboo.codemap.core.flowview import Arm as Arm
from bamboo.codemap.core.flowview import ArmsInconsistent as ArmsInconsistent
from bamboo.codemap.core.flowview import AttrStep as AttrStep
from bamboo.codemap.core.flowview import BindingRef as BindingRef
from bamboo.codemap.core.flowview import ChainKey as ChainKey
from bamboo.codemap.core.flowview import ExitRef as ExitRef
from bamboo.codemap.core.flowview import FlowView as FlowView
from bamboo.codemap.core.flowview import Param as Param
from bamboo.codemap.core.flowview import Reached as Reached
from bamboo.codemap.core.flowview import Returned as Returned
from bamboo.codemap.core.flowview import StmtRef as StmtRef
from bamboo.codemap.core.flowview import ValueStop as ValueStop
from bamboo.codemap.core.flowview import ViewError as ViewError
from bamboo.codemap.core.flowview import read_pin as read_pin
from bamboo.codemap.core.frames import (
    FrameIndex as FrameIndex,  # a traceback frame placed (v0.45.16, the querier's P-c)
)
from bamboo.codemap.core.frames import FrameNotPlaced as FrameNotPlaced
from bamboo.codemap.core.frames import FramePlaced as FramePlaced
from bamboo.codemap.core.keys import (
    ClassBody,
    DefKey,
    Module,
    ModuleBody,
    SiteKey,
    Span,
)
from bamboo.codemap.core.prints import PrintSite as PrintSite
from bamboo.codemap.core.prints import carried_from_json as carried_from_json
from bamboo.codemap.core.prints import filled as filled
from bamboo.codemap.core.prints import print_site_from_json as print_site_from_json
from bamboo.codemap.core.texts import (
    Cut as Cut,  # a log line's cuts, for readers (v0.45.13)
)
from bamboo.codemap.core.texts import HoleKey as HoleKey
from bamboo.codemap.core.texts import LineForm as LineForm
from bamboo.codemap.core.texts import cuts as cuts
from bamboo.codemap.core.texts import (
    match as match,  # PLACE's views (the querier's ask, R1162)
)
from bamboo.codemap.core.texts import (
    may_fit as may_fit,  # the pre-test, for readers (3.15.79)
)
from bamboo.codemap.core.texts import may_overlap as may_overlap
from bamboo.codemap.core.texts import sole_holes as sole_holes

if TYPE_CHECKING:
    from bamboo.codemap.core.models import MapFragment, ReachNode

Scope = Union[DefKey, ModuleBody, ClassBody]

#: A frame's reasons and details (v0.45.17) and a census premise's verdicts, for readers (the querier's P-c / P-e),
#: prefixed so a public view's names say whose they are (R1223 3).
FRAME_AMBIGUOUS, FRAME_DETAILS, FRAME_LIBRARY = _frames.AMBIGUOUS, _frames.DETAILS, _frames.LIBRARY
FRAME_NO_SOURCE, FRAME_OTHER, FRAME_OTHER_VERSION = _frames.NO_SOURCE, _frames.OTHER, _frames.OTHER_VERSION
FRAME_UNREAD_IN_PACKAGE = _frames.UNREAD_IN_PACKAGE
CENSUS_HOLDS, CENSUS_BROKEN, CENSUS_ASSUMED, CENSUS_VERDICTS = (_census.HOLDS, _census.BROKEN, _census.ASSUMED,
                                                               _census.VERDICTS)  # fmt: skip
#: The premise a walk that read a definition's callers names, its census's boundary keys and their texts (design d5;
#: the querier's P-e census-boundary, contract v0.10.5, and DRIVER): census_boundary_of is None where the stamp
#: lacks the census.
CENSUS_CALLERS_SEEN, CENSUS_BOUNDARY_TEXTS = _census.CALLERS_SEEN, _census.BOUNDARY_TEXTS
census_boundary_of = _census.boundary_of
#: DRIVER's positive list (the querier's 3.15.81 / 3.15.85, contract v0.10.6): the census premise keys a reader may
#: ask of, and each one's verdict on the stamp -- holds, broken or assumed; None where the census it rests on is not
#: recorded; ValueError on a key outside the list, as census_boundary_of.
CENSUS_PREMISE_KEYS = _census.PREMISE_KEYS
census_premise_of = _census.premise_of


class StatedFact(NamedTuple):
    """One premise-facts entry as the dump's stamp holds it (MapFragment.premise_facts; contract v0.10.6 T3): its
    *source* (A / T), its *as_of*, and the *answers* it rests on, (name, sha256) each, in the stamp's order; *since*:
    from when on it holds for the dump's pin, ``""`` where its answers name no start, None in a dump older than
    KEYS_SCHEMA 0.45.45, which says nothing of a start."""

    source: str
    as_of: str
    answers: tuple[tuple[str, str], ...]
    since: Optional[str] = None


def premise_facts_of(fragment: Any) -> Optional[dict[str, StatedFact]]:
    """The premise facts the build was handed, by key, as the stamp holds them -- what a result's stated-fact item
    copies and is checked against (contract v0.10.6 T3 (a), the querier's DRIVER); None where the dump holds none.
    Each entry is checked as the build checked its input (core.bounds.premise_entry: known fields, a key, a source A /
    T, an as_of, at least one answer, the sha256 forms, the unresolved names) and a key twice is refused: a breaking
    entry raises ValueError, so no reader copies one.  Whether a key is held is the build's status,
    hand_ins.premise_status (:data:`HELD`), not this."""
    from bamboo.codemap.core import bounds, store

    store.require_fragment(fragment, "premise_facts_of")
    held: Optional[Mapping[str, Any]] = getattr(fragment, "premise_facts", None)
    if held is None:
        return None
    found: dict[str, StatedFact] = {}
    for i, one in enumerate(held.get("premises", ())):
        where = f"premise_facts entry {i}"
        try:
            made = bounds.premise_entry(one, where)
        except (KeyError, TypeError) as error:
            raise ValueError(f"{where}: {error!r}") from error
        if made.key in found:
            raise ValueError(f"{where}: key {made.key!r} twice")
        found[made.key] = StatedFact(made.source, made.as_of, made.answers, made.since)
    return found
#: class_of's read-change kinds and forms and its NotAClass reasons (the querier's TieHolds, R1235 2), prefixed alike.
CLASS_BINDS, CLASS_HOOK, CLASS_NONE_AS_NULL, CLASS_UNREAD = (_classes.BINDS, _classes.HOOK, _classes.NONE_AS_NULL,
                                                             _classes.UNREAD)  # fmt: skip
CLASS_NOT_ON_LIST, CLASS_NO_CORPUS_CLASS, CLASS_AMBIGUOUS_CLASS = (_classes.NOT_ON_LIST, _classes.NO_CORPUS_CLASS,
                                                                   _classes.AMBIGUOUS_CLASS)  # fmt: skip
CLASS_SEVERAL_FORMS, CLASS_ANNOTATION_ANY, CLASS_TYPE_IGNORE = (_classes.SEVERAL_FORMS, _classes.ANNOTATION_ANY,
                                                                _classes.TYPE_IGNORE)  # fmt: skip
CLASS_CUSTOM_NEW, CLASS_OPEN_CALL, CLASS_REASONS = _classes.CUSTOM_NEW, _classes.OPEN_CALL, _classes.REASONS


class SourceMismatch(ValueError):
    """A dump's definitions are not those of the pin tree a reader read (spec 8.5's ``source-mismatch``)."""


def def_record_from_json(value: Mapping[str, Any]) -> DefRecord:
    """A dump's ``defs`` row read back (the inverse of :func:`bamboo.codemap.core.callsites.def_json`)."""
    cls = value.get("cls")
    return DefRecord(
        key=cast(DefKey, K.from_json(value["key"], "DefKey")),
        kind=value["kind"],
        span=cast(K.Span, K.from_json(value["span"], "Span")),
        name=value["name"],
        parent=cast(Scope, K.from_json(value["parent"], "Scope")),
        cls=cast(DefKey, K.from_json(cls, "DefKey")) if cls is not None else None,
        accessor=value["accessor"],
        binding=value["binding"],
        is_async=bool(value["is_async"]),
    )


def call_site_from_json(value: Mapping[str, Any]) -> CallSite:
    """A dump's ``call_sites`` row read back (the inverse of :func:`bamboo.codemap.core.callsites.site_json`)."""
    outcomes = []
    for one in value["outcomes"]:
        placing = one.get("placing")
        closed = one.get("closed")
        outcomes.append(
            Outcome(
                for_classes=tuple(cast(DefKey, K.from_json(cls, "DefKey")) for cls in one.get("for_classes") or []),
                targets=tuple(
                    Target(
                        def_=cast(DefKey, K.from_json(target["def"], "DefKey")),
                        runs_as=tuple(cast(DefKey, K.from_json(cls, "DefKey")) for cls in target.get("runs_as") or []),
                        mode=target["mode"],
                        rule=target.get("rule"),
                        via=target.get("via", "instance"),
                    )
                    for target in one.get("targets") or []
                ),
                placing=placing["reason"] if placing is not None else None,
                typed=placing.get("typed") if placing is not None else None,
                closed=_closed_from_json(closed) if closed is not None else None,
                open=one["open"]["reason"] if one.get("open") is not None else None,
                raised=one["raised"]["type"] if one.get("raised") is not None else None,
            )
        )
    return CallSite(
        site=cast(K.SiteKey, K.from_json(value["site"], "SiteKey")),
        scope=cast(Scope, K.from_json(value["scope"], "Scope")),
        outcomes=tuple(outcomes),
        callee=value.get("callee"),
    )


def _closed_from_json(value: Mapping[str, Any]) -> Closed:
    # The fields first: a row lacking one is a malformed row (KeyError), not an unregistered rule.
    by, name, rule = value["by"], value["name"], value["rule"]
    try:
        return Closed(by, name, rule)
    except KeyError as error:
        raise LookupError(
            f"a site is closed by the unregistered rule {value.get('name')!r}: a reader of a PanDA dump imports "
            "bamboo.codemap.panda.view, which registers PanDA's closing rules"
        ) from error


def sites_from_dump(
    call_sites: Iterable[Mapping[str, Any]],
    defs: Optional[Iterable[Mapping[str, Any]]] = None,
    index: Optional[DefIndex] = None,
    *,
    unheld: Optional[Mapping[DefKey, Sequence[str]]],
    hand_ins: Optional[Mapping[str, Any]] = None,
) -> "Sites":
    """Spec 2.3's views over a dump read: its ``call_sites`` read back, with *index* -- the reader's, from the pin tree
    (:func:`read_pin`).  With *index*, the dump's *defs* are required and checked both ways: each must be the index's
    record of its key, and the index must hold no key the dump's defs lack; otherwise :class:`SourceMismatch`.  A
    raise proves the dump and the tree differ; a pass does not prove they are one build's (a body edit that changes
    calls but no definition passes it): the pin check (``check_pin``), and later spec 8.5's stamp, do that.  A closing
    rule a site names must be registered first: a reader of a PanDA dump imports :mod:`bamboo.codemap.panda.view`,
    which registers PanDA's.  *defs* are read only to check them against *index*: without one they are refused
    (ValueError), not silently ignored.  *hand_ins* is the dump's ``hand_ins`` part (KEYS_SCHEMA 0.45.10,
    :func:`hand_ins_json`): the stops, relay marks and premise status the build handed its own view, read back here
    (design hand-ins d2), so callers_of is the build's -- with each held premise applied (:func:`premise_drop`).  An
    older dump has none (None): the view says so in :attr:`Sites.hand_ins_missing`, and every list it gives stops on it
    (design hand-ins d1 step A; R1033)."""
    if index is None and defs is not None:
        raise ValueError("a dump's defs are read only to check them against an index: pass the index")
    if index is not None:
        if defs is None:
            raise ValueError("an index is checked against the dump's defs: pass them")
        seen: set[DefKey] = set()
        for row in defs:
            record = def_record_from_json(row)
            seen.add(record.key)
            if index.records.get(record.key) != record:
                raise SourceMismatch(f"{K.display(record.key)}: the dump's definition is not the tree's")
        extra = set(index.records) - seen
        if extra:
            first = min(extra, key=lambda key: (key.module.path, key.qualname, key.ordinal))
            raise SourceMismatch(f"{len(extra)} definition(s) of the tree are not the dump's, first {K.display(first)}")
    sites = Sites([call_site_from_json(row) for row in call_sites], index, unheld=unheld)
    if hand_ins is None:
        sites.hand_ins_missing = HAND_INS_MISSING
    else:
        read = hand_ins_from_json(hand_ins)
        sites.unnamed, sites.relays, sites.relayed_sites = read.unnamed, read.relays, read.relayed_sites
        sites.premise_status = read.premise_status
    return sites


def sites_of_dump(fragment: "MapFragment", root: Path) -> "Sites":
    """The views over a dump as a reader loads it -- spec 0.5's public read path,
    :func:`bamboo.codemap.core.dump.load_dump` -> here -> :meth:`Sites.callers_of` (R1043, R1044):
    :func:`sites_from_dump` on *fragment*'s call_sites and defs, with the index :func:`read_pin` makes from the pin tree
    at *root* for the dump's distributions, the stamp's unheld references
    (:func:`bamboo.codemap.core.unheld.forms_of`) and the dump's hand_ins.  It adds no rule:
    each refusal stays its part's -- :class:`SourceMismatch`, ``reference:no-census`` where the stamp holds no census,
    ``hand-ins:not-in-dump`` where the dump holds no hand_ins (an older dump).  A dump that names no distributions is
    refused (ValueError): no index can be read for it.  A reader of a PanDA dump imports
    :mod:`bamboo.codemap.panda.view` first, for PanDA's closing and premise rules: without it a closed site raises
    LookupError, and no premise drops a stop."""
    if fragment.distributions is None:
        raise ValueError("the dump names no distributions: no pin index can be read for it (spec 1.5)")
    index = read_pin(root, fragment.distributions)
    return sites_from_dump(fragment.call_sites, fragment.defs, index, unheld=_unheld.forms_of(fragment),
                           hand_ins=fragment.hand_ins)  # fmt: skip


#: A Target's mode for a send: an HTTP request whose handler runs in another process (spec 2.2); a send is no caller.
MODE_REQUEST = "request"


@dataclass(frozen=True, slots=True)
class Caller:
    """One call into a definition (the shared parts' 2.1, x13_cx/p225/design.md): its site, how it read the callee (the
    first target's *via*: one call reads its callee one way), whether it is a launch (a handed site whose target's
    rule is ``python:launched``), and its open outcomes.  *relayed* (R869 / R873): where the call crosses to another
    process before it runs the definition, the relay's rule and the far end's site, as the build hands it in
    (:attr:`Sites.relays` by the target's rule, :attr:`Sites.relayed_sites` by the call site; panda.relay): the
    definition gets the call's argument values, not its objects.  None: no relay known -- not "the same process"."""

    site: CallSite
    via: str
    launched: bool
    open: tuple[Outcome, ...]
    relayed: Optional[str] = None


@dataclass(frozen=True, slots=True)
class Callers:
    """The calls into a definition and whether they are every one (the shared parts' 2.1, R94 r2).  *stops* names each
    cause that may leave a caller out, empty where the list is whole: ``missed:<name>`` (a call spelled with the
    definition's name placed nowhere, or open beside other targets: today's ``Calls.missed``), ``no-caller`` (no call
    at all: reached from outside the corpus, or not read), ``site:<kind>`` (a site reaching it otherwise than a call
    or a launch), ``request`` (a send reaches it: its values come over HTTP from another process), ``reference:<form>``
    (a load of its name no site holds, by the census core.unheld: a call under another spelling may reach it; R586),
    ``reference:no-census`` (no such census recorded: every list stops, R597), ``implicit:<name>`` (a dunder,
    ``__new__`` included: Python may call it with no call written -- an instance called, iterated, hashed, printed,
    unpickled ... -- by ways the call sites do not all record; R833 / R844); for ``__init__``, by cause (R845 /
    R846): ``implicit:__init__ via a dynamic lookup`` (always: a class read through strings may be any class),
    ``implicit:__init__ via a class value`` (where a class handed on as a value resolves to it, upward) and
    ``implicit:__init__ via the pickle / copy protocol`` (an exception class's, R861); and the stops a build hands in
    (:attr:`Sites.unnamed`), each naming its cause: ``request:dispatched by name at <path>:<line>`` (the server's
    request dispatch, panda.dispatch; R860) and ``implicit:called by name at <path>:<line>, ...`` (a method a corpus
    call reaches by a name computed at run time, core.byname; R864 2 / R865); ``hand-ins:not-in-dump`` (a view made
    from a dump, which holds none of those hand-ins: every list stops; R1033)."""

    calls: tuple[Caller, ...]
    complete: bool
    stops: tuple[str, ...]
    #: The premise keys a complete list rests on: where the dynamic-lookup stop was lifted from an ``__init__`` (design
    #: d1 section 3, d2 section 6), or, on a view made from a dump, a held premise's rule dropped one of its stops
    #: (MCP's request stops under mcp-dated, s7 ask 1; design hand-ins d2).  A reader whose answer rests on the
    #: list names them.  Empty where no premise did either, on a list still stopped, and on every view a build makes.
    premises: tuple[str, ...] = ()
    #: The closing rules (core.closing) by which a call spelled with the definition's name, handing what it takes, goes
    #: elsewhere and so is no caller, sorted: ``rucio.get_metadata(..)`` beside ``RucioAPI.get_metadata`` is closed by
    #: ``outside_returns_outside``.  The list rests on each: :func:`is_assumption` says which are assumptions, and
    #: :func:`premise_key` which of those have a premise key.
    closed_by: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Lift:
    """The dynamic-lookup stop's lift, as a build hands it in with the switch on (design d1 section 3, d2 sections 5-6):
    *unbound* -- the stop every ``__init__`` keeps while any census site has no bound (its text lists them, with their
    causes), empty when every site is bound; *stops* -- then, by ``__init__``, the stop each bound class that resolves
    to it puts back, naming the site and its premise key; *premises* -- every premise key a bound rests on."""

    unbound: str
    stops: Mapping[DefKey, tuple[str, ...]]
    premises: tuple[str, ...]


#: callers_of's stop where the view was built with no census of unheld references (R597).
NO_CENSUS = "reference:no-census"
#: callers_of's stop on a view made from a dump (:func:`sites_from_dump`): the stops a build hands its own view
#: (Sites.unnamed: R860's dispatch, R864's by-name), its relay marks and its premise status are in no dump, so no list
#: there reads complete (design hand-ins d1 step A; R1033).
HAND_INS_MISSING = "hand-ins:not-in-dump"
#: The status under which a premise's rule drops stops: the build's pin check held (panda.dispatch.mcp_status).
HELD = "held"
#: The premise rules a reader of a PanDA dump registers by importing bamboo.codemap.panda.view, as it registers
#: PanDA's closing rules: a premise key -> whether a stop is one that key drops.  A key with no rule here drops nothing,
#: whatever its status (design hand-ins d2 section 2; R1035 5).
_PREMISE_RULES: dict[str, Callable[[str], bool]] = {}
#: The dump's ``hand_ins`` part's fields (KEYS_SCHEMA 0.45.10).
HAND_INS_FIELDS = frozenset({"unnamed", "relays", "relayed_sites", "premise_status"})


def register_premise_rule(key: str, drops: Callable[[str], bool]) -> None:
    """Register *key*'s rule: which stops a held *key* drops (design hand-ins d2 section 2).  Registering another
    rule under a key already held is refused."""
    held = _PREMISE_RULES.get(key)
    if held is not None and held is not drops:
        raise ValueError(f"a premise rule for {key!r} is registered already")
    _PREMISE_RULES[key] = drops


def premise_drop(stops: Sequence[str], status: Mapping[str, str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """*stops* with each premise applied whose *status* is :data:`HELD` and whose rule is registered, and the keys a
    list then rests on: those that dropped a stop, named only where no stop is left (a list still stopped rests on
    none).  The one rule both a dump-made view's callers_of and :func:`handed_loggers_of` apply (design hand-ins d2;
    the querier's condition 2), so they agree on which lists rest on a premise."""
    kept = list(stops)
    named: list[str] = []
    for key in sorted(status):
        drops = _PREMISE_RULES.get(key)
        if status[key] != HELD or drops is None:
            continue
        rest = [one for one in kept if not drops(one)]
        if len(rest) != len(kept):
            named.append(key)
            kept = rest
    return tuple(kept), (tuple(named) if not kept else ())


@dataclass(frozen=True)
class HandIns:
    """The dump's ``hand_ins`` part, read (:func:`hand_ins_from_json`)."""

    unnamed: Mapping[DefKey, tuple[str, ...]]
    relays: Mapping[str, str]
    relayed_sites: Mapping[SiteKey, str]
    premise_status: Mapping[str, str]


def _key_order(key: Any) -> str:
    return json.dumps(K.to_json(key), sort_keys=True)


def hand_ins_json(sites: "Sites", status: Mapping[str, str]) -> dict[str, Any]:
    """What a build hands its view, as the dump's ``hand_ins`` part holds it (design hand-ins d2 section 1): the
    unnamed stops before any premise is applied, the relay marks by rule and by site, and *status* -- each premise
    key the build checks the pins of, with a rule or none, and its status (held / pin changed: ... / not given).  Every
    list sorted."""
    return {
        "unnamed": [{"def": K.to_json(key), "stops": list(sites.unnamed[key])}
                    for key in sorted(sites.unnamed, key=_key_order)],
        "relays": [{"rule": rule, "mark": sites.relays[rule]} for rule in sorted(sites.relays)],
        "relayed_sites": [{"site": K.to_json(site), "mark": sites.relayed_sites[site]}
                          for site in sorted(sites.relayed_sites, key=_key_order)],
        "premise_status": [{"key": key, "status": status[key]} for key in sorted(status)],
    }  # fmt: skip


def hand_ins_from_json(value: Any) -> HandIns:
    """The part :func:`hand_ins_json` writes; raises ValueError on another form: a dump the schema refuses is not read
    on."""
    if not isinstance(value, Mapping) or set(value) != HAND_INS_FIELDS:
        raise ValueError(f"not a hand_ins part's fields {sorted(HAND_INS_FIELDS)}")

    def rows(name: str, fields: frozenset[str]) -> list[Mapping[str, Any]]:
        held = value[name]
        if not isinstance(held, list) or not all(isinstance(row, Mapping) and set(row) == fields for row in held):
            raise ValueError(f"hand_ins {name}: rows of fields {sorted(fields)}")
        return held

    def text(*values: Any) -> bool:
        return all(isinstance(one, str) for one in values)

    unnamed: dict[DefKey, tuple[str, ...]] = {}
    for row in rows("unnamed", frozenset({"def", "stops"})):
        key = K.from_json(row["def"], "DefKey")
        if not isinstance(key, DefKey) or not isinstance(row["stops"], list) or not text(*row["stops"]):
            raise ValueError("hand_ins unnamed: a DefKey and its stops, strs")
        unnamed[key] = tuple(row["stops"])
    relays: dict[str, str] = {}
    for row in rows("relays", frozenset({"rule", "mark"})):
        if not text(row["rule"], row["mark"]):
            raise ValueError("hand_ins relays: a rule and its mark, strs")
        relays[row["rule"]] = row["mark"]
    relayed: dict[SiteKey, str] = {}
    for row in rows("relayed_sites", frozenset({"site", "mark"})):
        site = K.from_json(row["site"], "SiteKey")
        if not isinstance(site, SiteKey) or not text(row["mark"]):
            raise ValueError("hand_ins relayed_sites: a SiteKey and its mark, a str")
        relayed[site] = row["mark"]
    status: dict[str, str] = {}
    for row in rows("premise_status", frozenset({"key", "status"})):
        if not text(row["key"], row["status"]):
            raise ValueError("hand_ins premise_status: a key and its status, strs")
        status[row["key"]] = row["status"]
    return HandIns(unnamed, relays, relayed, status)


def handed_loggers_of(fragment: "MapFragment", def_: DefKey, param: int) -> Any:
    """The reader's handed_loggers_of (spec 11.3; a public module's, R1038 3): the dump's record
    (core.prints.handed_loggers_of), with the dump's held premises applied to its stops by :func:`premise_drop` -- the
    rule callers_of applies on a view made from that dump -- and the keys named where the list turns complete.  The
    record itself never rests on a premise; an in-build reader reads core.prints' (no premise applied).  A dump with no
    ``hand_ins`` (older) applies none."""
    return HandedLoggersReader(fragment).of(def_, param)


class HandedLoggersReader:
    """:func:`handed_loggers_of` over one fragment (R1241 / R1242): core.prints.HandedLoggersReader's records, and the
    dump's ``hand_ins`` read once, at the first ask that needs them (an incomplete record), as the function read them
    then -- so every answer is the function's."""

    def __init__(self, fragment: "MapFragment") -> None:
        from bamboo.codemap.core import prints as P

        self.records = P.HandedLoggersReader(fragment)
        self.fragment = fragment
        self.status: Optional[Mapping[str, str]] = None

    def of(self, def_: DefKey, param: int) -> Any:
        from dataclasses import replace

        record = self.records.of(def_, param)
        held = self.fragment.hand_ins
        if record is None or record.complete or held is None:
            return record
        if self.status is None:
            self.status = hand_ins_from_json(held).premise_status
        kept, named = premise_drop(record.stops, self.status)
        if kept == record.stops:
            return record
        return replace(record, complete=not kept, stops=kept, premises=named)
#: A dunder's name: Python may call such a def with no call written (Callers.stops' ``implicit:<name>``).
_DUNDER = re.compile(r"__\w+__")
#: ``__init__``'s stops, by cause (R845 / R846): a class read through strings (``__import__`` / getattr / a registry
#: of names) may be any class -- on every ``__init__``; a class handed on as a value runs, when called, the
#: ``__init__`` its MRO resolves upward.
INIT_DYNAMIC = "implicit:__init__ via a dynamic lookup"
INIT_VALUE = "implicit:__init__ via a class value"
#: A third cause (R861, R946 / R947): unpickling, copy / deepcopy and multiprocessing's pipes and queues rebuild an
#: object through its reducer, and where the reducer hands back the class (or a callable) the class is called, so its
#: ``__init__`` runs with no call written and no name read -- an exception (``BaseException.__reduce__`` returns
#: ``(type(self), self.args)``), and a subclass of set, frozenset, bytearray, zip, enumerate, filter, map, OrderedDict,
#: defaultdict, Counter or deque.  No premise lifts it.
INIT_PICKLE = "implicit:__init__ via the pickle / copy protocol"
_CHECKS = frozenset({"isinstance", "issubclass", "super", "type"})
#: The builtin bases whose subclass a copy or an unpickle rebuilds with no ``__init__`` run (copyreg's ``__newobj__``,
#: a class handed back by reference, or no class call), probed on the build venv's Python 3.11.2 (R946 / R947; a venv
#: change re-probes it): a base named so cannot make a class "may have a reducer that calls it".  Every other base name
#: may -- a builtin off this list, an exception, an outside import, an unread name -- fail-closed.  Only ``__init__``:
#: a dict or list subclass's copy still refills through its ``__setitem__`` / ``append``.
_PICKLE_SAFE = frozenset({"object", "dict", "list", "tuple", "int", "float", "complex", "str", "bytes", "reversed",
                          "type"})  # fmt: skip
_REDUCERS = frozenset({"__reduce__", "__reduce_ex__"})
#: The pickler's own reducer hooks: ``copyreg.dispatch_table`` / a Pickler's ``dispatch_table``, and a Pickler
#: subclass's ``reducer_override`` (R992 3, R994).
_REDUCER_HOOKS = frozenset({"dispatch_table", "reducer_override"})


def _defines_reducer(statement: ast.stmt) -> bool:
    """Whether a class body statement gives the class a reducer: a def named ``__reduce__`` / ``__reduce_ex__``, or an
    assignment to one of those names (``__reduce__ = f``; R991)."""
    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return statement.name in _REDUCERS
    targets = statement.targets if isinstance(statement, ast.Assign) else \
        [statement.target] if isinstance(statement, ast.AnnAssign) else []  # fmt: skip
    return any(isinstance(one, ast.Name) and one.id in _REDUCERS for one in targets)


def _registers_reducer(tree: ast.Module) -> bool:
    """Whether a module registers a reducer for a class through ``copyreg.pickle`` (or the old ``copy_reg``), by any
    import name of the module or of the function (R991), or names a pickler's reducer hook at all -- ``dispatch_table``
    or ``reducer_override`` as a name, an attribute or a def, or a ``setattr`` of one of those or of ``__reduce__`` /
    ``__reduce_ex__`` by a constant (R992 3, R994): the callable it registers is not read, so any ``__init__`` may run.
    A ``setattr`` by a name not a constant is not read for this (a limit)."""
    origins: dict[str, str] = {}
    for node in ast.walk(tree):  # the import names first, wherever they sit
        if isinstance(node, ast.Import):
            for alias in node.names:
                origins[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module in ("copyreg", "copy_reg", "builtins"):
            for alias in node.names:
                origins[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    hooks = _REDUCER_HOOKS | _REDUCERS
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in _REDUCER_HOOKS or \
                isinstance(node, ast.Attribute) and node.attr in _REDUCER_HOOKS or \
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in _REDUCER_HOOKS:  # fmt: skip
            return True
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        named = isinstance(func, ast.Name) and origins.get(func.id, func.id) in ("setattr", "builtins.setattr") or \
            isinstance(func, ast.Attribute) and func.attr == "setattr" and isinstance(func.value, ast.Name) and \
            origins.get(func.value.id, func.value.id) == "builtins"  # fmt: skip
        if named and len(node.args) > 1 and isinstance(node.args[1], ast.Constant) and node.args[1].value in hooks:
            return True
        if isinstance(func, ast.Attribute) and func.attr == "pickle" and isinstance(func.value, ast.Name) and \
                origins.get(func.value.id, func.value.id) in ("copyreg", "copy_reg"):  # fmt: skip
            return True
        if isinstance(func, ast.Name) and origins.get(func.id) in ("copyreg.pickle", "copy_reg.pickle"):
            return True
    return False


_IMPORTS = frozenset({"__import__", "import_module"})
_LOADERS = frozenset({"spec_from_file_location", "module_from_spec", "exec_module", "run_path", "run_module"})


def lookup_sites(trees: Mapping[Module, ast.Module]) -> list[str]:
    """The sites (``path:line``, sorted) where the corpus may reach a class without naming it (R849), test modules
    left out as the build leaves them: an import by a name not a string constant (``__import__`` / ``import_module``);
    ``getattr(m, n)`` with *n* not a constant and *m* a module (bound by ``import``, or a local assigned from an import
    call, ``sys.modules[...]`` or such a getattr) or a class (a corpus class's name, a classmethod's first parameter,
    ``x.__class__``, ``type(x)``); a non-constant subscript of ``globals()`` / ``locals()`` / ``vars(...)`` /
    ``X.__dict__`` / ``sys.modules``; an importlib.util / runpy loader, or ``exec`` / ``eval`` / ``compile`` on text not
    a constant; ``entry_points`` / ``iter_entry_points``; ``__subclasses__()``.  The module and class tests read the
    source alone: they keep every receiver they name, some that hold no class, but they do not name a module or a class
    reached otherwise -- a dict's value (panda.py's ``getattr(module, method_name)`` over ``module_mapping``), an
    instance's attribute -- so the list is the census's forms, not every way; the stop stands for the rest, as it
    stands with no site listed (R850 (b), R857).  *trees* are the corpus's own modules: a file the build walks past
    is not read, though one may construct a corpus class (pandacommon's PluginFactory loads the message processors'
    classes); the stop stands for it too."""
    classes = {n.name for tree in trees.values() for n in tree.body if isinstance(n, ast.ClassDef)}
    found: set[str] = set()

    def callee(node: ast.Call) -> Optional[str]:
        f = node.func
        return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None

    def text(node: ast.AST) -> bool:
        return isinstance(node, ast.Constant) and isinstance(node.value, str)

    for module, tree in trees.items():
        if C.is_test_module(module.path):
            continue
        moduleish = {(a.asname or a.name).split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)
                     for a in n.names}  # fmt: skip
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                v = n.value
                if (isinstance(v, ast.Call) and callee(v) in _IMPORTS) or \
                        (isinstance(v, ast.Subscript) and ast.unparse(v.value) == "sys.modules") or \
                        (isinstance(v, ast.Call) and callee(v) == "getattr" and v.args and
                         isinstance(v.args[0], ast.Name) and v.args[0].id in moduleish):  # fmt: skip
                    moduleish.add(n.targets[0].id)
        firsts = {n.args.args[0].arg for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.args.args
                  and any(ast.unparse(d) == "classmethod" for d in n.decorator_list)}  # fmt: skip
        for n in ast.walk(tree):
            hit = False
            if isinstance(n, ast.Call):
                name = callee(n)
                if name in _IMPORTS:
                    hit = bool(n.args) and not text(n.args[0])
                elif name == "getattr" and len(n.args) > 1 and not text(n.args[1]):
                    held = n.args[0]
                    hit = (isinstance(held, ast.Name) and held.id in moduleish | classes | firsts) or \
                        ast.unparse(held).endswith(".__class__") or \
                        (isinstance(held, ast.Call) and callee(held) == "type")  # fmt: skip
                elif name in _LOADERS or name in ("entry_points", "iter_entry_points", "__subclasses__"):
                    hit = True
                elif name in ("exec", "eval", "compile") and isinstance(n.func, ast.Name):
                    hit = bool(n.args) and not text(n.args[0])
            elif isinstance(n, ast.Subscript) and not text(n.slice):
                base = ast.unparse(n.value)
                hit = base in ("globals()", "locals()", "sys.modules") or base.startswith("vars(") or \
                    base.endswith(".__dict__")  # fmt: skip
            if hit:
                found.add(f"{module.path}:{getattr(n, 'lineno', 0)}")
    return sorted(found, key=lambda one: (one.rsplit(":", 1)[0], int(one.rsplit(":", 1)[1])))


def _names_held(trees: Iterable[ast.Module], names: set[str]) -> set[str]:
    """The names of *names* loaded where a class is handed on as a value (see Sites._value_inits)."""
    held: set[str] = set()
    for tree in trees:
        parents = {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        annotations: set[int] = set()
        for node in ast.walk(tree):
            for ann in (getattr(node, "annotation", None), getattr(node, "returns", None)):
                if isinstance(ann, ast.AST):
                    annotations.update(id(one) for one in ast.walk(ann))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in names):
                continue
            if id(node) in annotations or node.id in held:
                continue
            up = parents.get(id(node))
            if isinstance(up, ast.Call) and (up.func is node or getattr(up.func, "id", None) in _CHECKS):
                continue
            if isinstance(up, ast.Attribute) and up.value is node:
                continue
            if isinstance(up, (ast.Compare, ast.ExceptHandler, ast.ClassDef)):
                continue
            outer = parents.get(id(up))
            if isinstance(up, ast.Tuple) and (isinstance(outer, ast.ExceptHandler) or (
                    isinstance(outer, ast.Call) and getattr(outer.func, "id", None) in _CHECKS)):  # fmt: skip
                continue
            held.add(node.id)
    return held


class Sites:
    """The CallSite records with the definitions' index: spec 2.3's views."""

    def __init__(self, found: Iterable[CallSite], index: Optional[DefIndex] = None, *,
                 unheld: Optional[Mapping[DefKey, Sequence[str]]]) -> None:  # fmt: skip
        """*unheld* (required, R597): each definition's forms of a load its name has that no site holds
        (core.unheld.forms_of, the stamp's census) -- :meth:`callers_of` stops a definition's list on each (R586); an
        empty mapping where the census ran and found none; None where no census is recorded, and every list is then
        stopped with ``reference:no-census`` (fail closed).  Kept as an attribute, so a filtered copy hands it on."""
        self.found = list(found)
        self.index = index
        self.unheld = unheld
        #: Stops a build hands in for definitions run by a caller no call names, each by its cause (the PanDA server's
        #: request dispatch by name, panda.dispatch; R860): :meth:`callers_of` appends them.  Kept as an attribute,
        #: set by the build as *unheld* is.
        self.unnamed: Mapping[DefKey, Sequence[str]] = {}
        #: The relay marks a build hands in (Caller.relayed): by a target's rule, and by a call site.
        self.relays: Mapping[str, str] = {}
        self.relayed_sites: Mapping[SiteKey, str] = {}
        self._by_scope: dict[Scope, list[CallSite]] = {}
        self._callers: dict[DefKey, list[tuple[CallSite, Outcome, Target]]] = {}
        self._by_name: Optional[dict[str, list[CallSite]]] = None
        self._nodes: Optional[dict[Union[Span, DefKey], ast.AST]] = None
        self._held_inits: Optional[set[DefKey]] = None
        self._pickled: Optional[set[DefKey]] = None
        self._pickle_every = False
        self._lookup_stop: Optional[str] = None
        self._constructors: Optional[dict[DefKey, list[str]]] = None
        #: The lift a build hands in with the switch on (:class:`Lift`); None: the stop is today's on every
        #: ``__init__``.
        self.lift: Optional[Lift] = None
        #: The build's status of each premise key with a rule (the dump's hand_ins.premise_status; design hand-ins d2):
        #: set only on a view made from a dump, where :meth:`callers_of` applies each held key's registered rule
        #: (:func:`premise_drop`) and names the key on a list that turns complete.  Empty on a view the build makes, so
        #: no record rests on a premise.
        self.premise_status: Mapping[str, str] = {}
        #: Why the build's hand-ins above are missing: set by :func:`sites_from_dump`, as no dump holds them
        #: (HAND_INS_MISSING); :meth:`callers_of` then stops every list.  None on a view the build makes.
        self.hand_ins_missing: Optional[str] = None
        for one in self.found:
            self._by_scope.setdefault(one.scope, []).append(one)
            for outcome in one.outcomes:
                for target in outcome.targets:
                    self._callers.setdefault(target.def_, []).append((one, outcome, target))

    def scopes(self) -> list[Scope]:
        """Every scope holding a site."""
        return list(self._by_scope)

    def calls_from(self, scope: Scope) -> list[CallSite]:
        """The sites *scope* runs (``ReachNode.calls`` today)."""
        return list(self._by_scope.get(scope, ()))

    def holes_of(self, scope: Scope) -> list[tuple[CallSite, Outcome]]:
        """Each open outcome of *scope*'s sites (``ReachNode.holes`` today)."""
        return [(one, outcome) for one in self._by_scope.get(scope, ()) for outcome in one.outcomes if outcome.open]

    def closed_counts(self, by: Optional[str] = None, name: Optional[str] = None) -> Counter[tuple[str, str]]:
        """``(by, name)`` -> how many outcomes a rule closed, of *by* (premise / assumption) and *name* where given
        (``ReachNode.settled`` today)."""
        counts: Counter[tuple[str, str]] = Counter()
        for one in self.found:
            for outcome in one.outcomes:
                held = outcome.closed
                if held is not None and by in (None, held.by) and name in (None, held.name):
                    counts[(held.by, held.name)] += 1
        return counts

    def resolver_stops(self) -> list[tuple[CallSite, Outcome]]:
        """Each outcome the resolver placed nowhere, before any closing rule: its placing code and no target
        (``call_stops`` today, without today's name-based filter)."""
        return [
            (one, outcome)
            for one in self.found
            for outcome in one.outcomes
            if outcome.placing is not None and not outcome.targets
        ]

    def open_calls(self) -> list[tuple[CallSite, Outcome]]:
        """Each outcome placed at targets that may also land somewhere unnamed (``open_calls`` today; design 5.2)."""
        return [
            (one, outcome)
            for one in self.found
            for outcome in one.outcomes
            if outcome.targets and outcome.open == "may-land-elsewhere"
        ]

    def callers(self, key: DefKey) -> list[tuple[CallSite, Outcome, Target]]:
        """Each site, outcome and target naming *key*."""
        return list(self._callers.get(key, ()))

    def callers_of(self, key: DefKey) -> Callers:
        """The calls into *key* and whether they are every one (the shared parts' 2.1; today's ``Calls.callers`` and
        ``Calls.missed``, read off the records).  A caller is a call-kind site with a target at *key* whose mode is not
        ``request``, or a handed site whose target's rule is ``python:launched``: each site once, with the first
        target's *via*.  Every other site naming *key* -- a send, a handed definition that is no launch -- is no
        caller and stops the list (:class:`Callers`), as does a call by *key*'s name that may reach it unplaced, and
        each form of a load of *key*'s name no site holds (``reference:<form>``, the census of :attr:`unheld`; R586);
        a stop can only call a whole list incomplete, never the other way round."""
        found: dict[SiteKey, Caller] = {}
        stops: list[str] = []
        for site, _outcome, target in self._callers.get(key, ()):
            launched = target.rule == C.RULE_LAUNCHED
            if site.site.kind == "handed" and target.rule == C.RULE_BUILT_INTO:
                continue  # run by the calls on the object it is built into, each a caller here, and by nothing else
            if site.site.kind == "call" and target.mode == MODE_REQUEST:
                stop = "request"
            elif site.site.kind != "call" and not launched:
                stop = f"site:{site.site.kind}"
            else:
                if site.site not in found:
                    relayed = self.relayed_sites.get(site.site)
                    if relayed is None and target.rule is not None:
                        relayed = self.relays.get(target.rule)
                    found[site.site] = Caller(
                        site, target.via, launched, tuple(one for one in site.outcomes if one.open is not None), relayed
                    )
                continue
            if stop not in stops:
                stops.append(stop)
        name = key.qualname.rsplit(".", 1)[-1]
        if name == "__init__":  # never every one, by its causes (R844 / R845 / R846)
            if self.lift is None:
                stops.append(self._dynamic_stop())
            elif self.lift.unbound:
                stops.append(self.lift.unbound)
            else:
                stops.extend(one for one in self.lift.stops.get(key, ()) if one not in stops)
            held = self._value_inits()
            if held is None or key in held:  # no index to read: any __init__ may be held (fail-closed)
                stops.append(INIT_VALUE)
            pickled = self._pickle_inits()
            if pickled is None or key in pickled:  # no index, or a reducer not read: any __init__ (fail-closed)
                stops.append(INIT_PICKLE)
        elif _DUNDER.fullmatch(name):
            stops.append(f"implicit:{name}")  # Python calls it by ways the sites miss (R844)
        missed = self._missed_name(key)
        if missed is not None:
            stops.append(f"missed:{missed}")
        if not found:
            stops.append("no-caller")
        if self.unheld is None:
            stops.append(NO_CENSUS)  # no census recorded: no list reads complete (R597)
        else:
            stops.extend(f"reference:{form}" for form in self.unheld.get(key, ()))  # a load no site holds (R586)
        stops.extend(one for one in self.unnamed.get(key, ()) if one not in stops)  # a caller no call names (R860)
        if self.hand_ins_missing is not None:
            stops.append(self.hand_ins_missing)  # a dump-made view: the build's hand-ins are not here (R1033)
        named: tuple[str, ...] = ()
        if self.premise_status:  # a dump-made view: each held premise's rule (design hand-ins d2; R848: named)
            kept, named = premise_drop(stops, self.premise_status)
            stops = list(kept)
        lifted = name == "__init__" and self.lift is not None and not self.lift.unbound and not stops
        premises = self.lift.premises if lifted and self.lift is not None else ()
        premises = (*premises, *(one for one in named if one not in premises))
        return Callers(tuple(found.values()), not stops, tuple(stops), premises, self._closed_beside(key))

    def _dynamic_stop(self) -> str:
        """``implicit:__init__ via a dynamic lookup: <path>:<line>, ...`` -- the corpus's ways of reaching a class
        without naming it (:func:`lookup_sites`), sorted, built once (R848 / R849): a premise lifts the stop only where
        it covers every site listed.  It stands with no site found too, as a way outside the census may reach a
        class."""
        if self._lookup_stop is None:
            found = lookup_sites(self.index.trees) if self.index is not None else None
            listed = "not read (no index)" if found is None else (", ".join(found) or "no site found")
            self._lookup_stop = f"{INIT_DYNAMIC}: {listed}"
        return self._lookup_stop

    def _value_inits(self) -> Optional[set[DefKey]]:
        """The ``__init__`` defs a class used as a value may run (R838 / R846): for each module-level corpus class whose
        name is loaded where it is handed on rather than called or tested -- an argument, a display's item, a dict's
        value, an assign, a return ... (not a call's callee, not isinstance / issubclass / super / type's argument, not
        ``C.attr``, a comparison, an except clause, a base, an annotation) --, the ``__init__`` its construction
        resolves to upward: its own, else each base's (bases by name, every class of the name: a superset).  None with
        no index (not read)."""
        if self.index is None:
            return None
        index = self.index
        if self._held_inits is None:
            classes: dict[str, list[DefKey]] = {}
            nodes: dict[DefKey, ast.ClassDef] = {}
            for module, tree in index.trees.items():
                for node in tree.body:
                    if isinstance(node, ast.ClassDef):
                        key = DefKey(module, node.name)
                        classes.setdefault(node.name, []).append(key)
                        nodes[key] = node
            held: set[DefKey] = set()
            for name in _names_held(index.trees.values(), set(classes)):
                for key in classes[name]:
                    held |= self._init_up(key, classes, nodes, ())
            self._held_inits = held
        return self._held_inits

    def _pickle_inits(self) -> Optional[set[DefKey]]:
        """The ``__init__`` defs the pickle / copy protocol may run (R861, widened by R946 / R947): for each corpus
        class, nested ones included, that may have a reducer that calls the class -- a base named off the probed safe
        list (:data:`_PICKLE_SAFE`: an exception, a builtin such as set or zip, an outside import, an unread name;
        fail-closed), or a corpus class (by name, every class of the name) that may --, the ``__init__`` its
        construction resolves to upward.  None with no index (not read), or where a corpus class defines or assigns
        ``__reduce__`` / ``__reduce_ex__``, or a corpus module registers a reducer through ``copyreg.pickle`` or names a
        pickler's reducer hook (``dispatch_table`` / ``reducer_override``): the callable is not read, so any
        ``__init__`` may run."""
        if self.index is None:
            return None
        if self._pickled is None and not self._pickle_every:
            classes: dict[str, list[DefKey]] = {}
            nodes: dict[DefKey, ast.ClassDef] = {}
            for tree in self.index.trees.values():
                for node in ast.walk(tree):
                    key = getattr(node, KEY_ATTRIBUTE, None) if isinstance(node, ast.ClassDef) else None
                    if isinstance(node, ast.ClassDef) and isinstance(key, DefKey):
                        classes.setdefault(node.name, []).append(key)
                        nodes[key] = node
            if any(_defines_reducer(one) for node in nodes.values() for one in node.body) or \
                    any(_registers_reducer(tree) for tree in self.index.trees.values()):  # fmt: skip
                self._pickle_every = True
            else:
                reducing: dict[DefKey, bool] = {}
                found: set[DefKey] = set()
                for key in nodes:
                    if self._may_reduce_to_class(key, classes, nodes, reducing, ()):
                        found |= self._init_up(key, classes, nodes, ())
                self._pickled = found
        return None if self._pickle_every else self._pickled

    def _may_reduce_to_class(self, key: DefKey, classes: dict[str, list[DefKey]], nodes: dict[DefKey, ast.ClassDef],
                             known: dict[DefKey, bool], seen: tuple[DefKey, ...]) -> bool:  # fmt: skip
        """Whether the class at *key* may have a reducer that calls the class, its bases read by name (see
        :meth:`_pickle_inits`)."""
        if key in known:
            return known[key]
        if key in seen:
            return False
        found = False
        for base in nodes[key].bases:
            name = base_name(base)
            if name in classes:
                found = any(self._may_reduce_to_class(other, classes, nodes, known, (*seen, key))
                            for other in classes[name])  # fmt: skip
            else:
                found = name not in _PICKLE_SAFE
            if found:
                break
        known[key] = found
        return found

    def _init_up(self, key: DefKey, classes: dict[str, list[DefKey]], nodes: dict[DefKey, ast.ClassDef],
                 seen: tuple[DefKey, ...]) -> set[DefKey]:  # fmt: skip
        if key in seen:
            return set()
        init = DefKey(key.module, f"{key.qualname}.__init__")
        if self.index is not None and init in self.index.records:
            return {init}
        found: set[DefKey] = set()
        for base in nodes[key].bases:
            for other in classes.get(base_name(base), ()):
                found |= self._init_up(other, classes, nodes, (*seen, key))
        return found

    def _missed_name(self, key: DefKey) -> Optional[str]:
        """The name a call spelled with *key*'s name (a constructor's: its class's) may reach it by unplaced, as today's
        ``Calls.missed`` reads it, else None: such a call placed nowhere, or placed at other definitions with a way open
        beside them.  A call placed outside the corpus is none (``tmp_list.append``), and so is a way a rule closes with
        no corpus target (a dict's ``get``, a builtin run on its own dunder); a call inside *key* itself is left out.

        An ``__init__`` is matched by the name of every class whose construction resolves to it (the owning class, and
        each subclass by base names that defines no ``__init__`` of its own: ``MsgProcAgent(...)`` runs
        ``MsgProcAgentBase.__init__``), and by a call spelled ``__init__`` (``Base.__init__(self, ...)``, the auditor's
        Q332 2) whose receiver is one of those names or is not a name (``super()``, ``self``): a superset, so a lifted
        dynamic stop never leaves such a call out (design d2 problem 1 / section 6)."""
        return next((name for name, one in self._spelled_with(key) if self._unplaced_beside(one, key)), None)

    def _closed_beside(self, key: DefKey) -> tuple[str, ...]:
        """:attr:`Callers.closed_by`: the rules that close a way of such a call with no corpus target."""
        return tuple(sorted({
            outcome.closed.name for _name, one in self._spelled_with(key) if self._may_enter(one, key)
            for outcome in one.outcomes if outcome.closed is not None}))  # fmt: skip

    def _spelled_with(self, key: DefKey) -> Iterator[tuple[str, CallSite]]:
        """Each call spelled with *key*'s name, or an ``__init__``'s classes' (:meth:`_missed_name`), and the name."""
        if self._by_name is None:
            by_name: dict[str, list[CallSite]] = {}
            for one in self.found:
                callee = one.callee or {}
                name = callee.get("attr") if callee.get("node") == "Attribute" else callee.get("id")
                if isinstance(name, str):
                    by_name.setdefault(name, []).append(one)
            self._by_name = by_name
        parts = key.qualname.split(".")
        constructor = parts[-1] == "__init__" and len(parts) >= 2
        names = self._construction_names(key) if constructor else [parts[-1]]
        for name in names:
            yield from ((name, one) for one in self._by_name.get(name, ()))
        if constructor:
            for one in self._by_name.get("__init__", ()):
                receiver = (one.callee or {}).get("value") or {}
                spelled = receiver.get("id") if receiver.get("node") == "Name" else None
                if spelled is None or spelled in names:
                    yield "__init__", one

    def _unplaced_beside(self, one: CallSite, key: DefKey) -> bool:
        """Whether *one* may reach *key* unplaced: it may enter it (:meth:`_may_enter`), with a way placed nowhere."""
        return any(
            not outcome.targets and outcome.closed is None and outcome.placing != "outside" for outcome in one.outcomes
        ) and self._may_enter(one, key)

    def _may_enter(self, one: CallSite, key: DefKey) -> bool:
        """Whether *one*, spelled with *key*'s name, is not inside *key*, not placed at it, and hands what *key*'s
        parameters take (:func:`callfacts.may_bind`): a call that does not raises before the def runs.  A
        constructor's call is not asked: a metaclass may hand on other arguments."""
        if one.scope == key or any(target.def_ == key for outcome in one.outcomes for target in outcome.targets):
            return False
        call, node = self._nodes_of(one.site.span), self._nodes_of(key)
        if not isinstance(call, ast.Call) or not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return True
        return node.name == "__init__" or may_bind(call, node)

    def _nodes_of(self, key: Union[Span, DefKey]) -> Optional[ast.AST]:
        """The call at a span, the def of a key; None with no index, or for a site that is no call."""
        if self._nodes is None:
            self._nodes = {}
            for module, tree in self.index.trees.items() if self.index is not None else ():
                for node in ast.walk(tree):
                    held = getattr(node, KEY_ATTRIBUTE, None)
                    if isinstance(node, ast.Call):
                        self._nodes[span_of(module, node)] = node
                    elif isinstance(held, DefKey) and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        self._nodes[held] = node
        return self._nodes.get(key)

    def _construction_names(self, key: DefKey) -> list[str]:
        """The names of the classes whose construction resolves to the ``__init__`` *key*, upward by base names (the
        owning class first); only the owner's without an index."""
        owner = key.qualname.split(".")[-2]
        if self.index is None:
            return [owner]
        if self._constructors is None:
            classes: dict[str, list[DefKey]] = {}
            nodes: dict[DefKey, ast.ClassDef] = {}
            for tree in self.index.trees.values():
                for node in ast.walk(tree):
                    held = getattr(node, KEY_ATTRIBUTE, None) if isinstance(node, ast.ClassDef) else None
                    if isinstance(node, ast.ClassDef) and isinstance(held, DefKey):
                        classes.setdefault(node.name, []).append(held)
                        nodes[held] = node
            constructors: dict[DefKey, list[str]] = {}
            for cls in nodes:
                for init in self._init_up(cls, classes, nodes, ()):
                    constructors.setdefault(init, []).append(cls.qualname.rsplit(".", 1)[-1])
            self._constructors = constructors
        found = self._constructors.get(key, [])
        return [owner, *dict.fromkeys(name for name in found if name != owner)]

    def named(self, module: Module, name: str) -> list[DefKey]:
        """The definitions *name* may be bound to at *module*'s top (binding ``bound`` or ``alternative``)."""
        top = ModuleBody(module)
        return [
            record.key
            for record in (self.index.records.values() if self.index is not None else ())
            if record.parent == top and record.name == name and record.binding in ("bound", "alternative")
        ]

    def selves(self, key: DefKey) -> set[Optional[DefKey]]:
        """The classes ``self`` can be in *key* as its records say: every class one of its outcomes is grouped for, or
        none."""
        found = {cls for one in self._by_scope.get(key, ()) for outcome in one.outcomes for cls in outcome.for_classes}
        return set(found) or {None}

    def closure(
        self,
        starts: Iterable[DefKey],
        stop: Optional[Callable[[CallSite, Outcome, Target], bool]] = None,
    ) -> dict[DefKey, tuple[frozenset[Optional[DefKey]], int]]:
        """Every definition *starts* reach through the targets, with the classes ``self`` is there and the fewest calls
        (today's ``ReachGraph.closure``: path-insensitive, ``runs_as`` carried).  From a definition as a class, every
        outcome grouped for that class or for none; into a target as its ``runs_as``, else as each class its records
        group it for.  A target *stop* says yes to is not followed."""
        reached: dict[tuple[DefKey, Optional[DefKey]], int] = {}
        pending: deque[tuple[DefKey, Optional[DefKey]]] = deque()
        for start in starts:
            for cls in self.selves(start):
                if (start, cls) not in reached:
                    reached[(start, cls)] = 0
                    pending.append((start, cls))
        while pending:
            here, cls = pending.popleft()
            steps = reached[(here, cls)]
            for one in self._by_scope.get(here, ()):
                for outcome in one.outcomes:
                    if outcome.for_classes and cls not in outcome.for_classes:
                        continue
                    for target in outcome.targets:
                        if stop is not None and stop(one, outcome, target):
                            continue
                        entered = target.def_
                        classes: Iterable[Optional[DefKey]] = target.runs_as or tuple(self.selves(entered))
                        for as_class in classes:
                            if (entered, as_class) not in reached:
                                reached[(entered, as_class)] = steps + 1
                                pending.append((entered, as_class))
        found: dict[DefKey, tuple[set[Optional[DefKey]], int]] = {}
        for (key, cls), steps in reached.items():
            classes, fewest = found.get(key, (set(), steps))
            classes.add(cls)
            found[key] = (classes, min(fewest, steps))
        return {key: (frozenset(classes), fewest) for key, (classes, fewest) in found.items()}


# --- interim: today's spellings, deleted at step 9 -------------------------------------------------------------------

#: The open reason -> today's hole text before its ``:`` (``ReachHole.why``); the detail after it is not recorded.
_WHY = {
    **{code: text for text, code in PLACING.items() if code != "open"},
    **BUILDER_PLACING,
    "may-land-elsewhere": C.UNPLACED_OPEN,
    "local-called": reach.HOLE_LOCAL_CALLED,
    "queue-may-carry-work": reach.HOLE_QUEUE,
    "outside-start": reach.HOLE_OUTSIDE_START,
    "statement-not-read": reach.HOLE_STATEMENT_NOT_READ,
    "handed-mode-unread": "a callable handed to a corpus function that uses the parameter in no way the map reads",
}


@dataclass(frozen=True, slots=True)
class Route:
    """A route of calls into a definition (the shared parts' 2.3): its calls innermost first -- a caller of the
    definition, then a caller of that caller's function while the function hands the definition one of its own
    parameters unchanged, and so on -- as today's ``Calls.routes`` builds it with whole parameters."""

    calls: tuple[Caller, ...]


def routes(
    view: FlowView, sites: Sites, key: DefKey, *, hops: int = C.Calls.ROUTE_HOPS
) -> list[Route]:
    """Every route of calls into *key* (the shared parts' 2.3; today's ``Calls.routes`` without parts, the querier's
    ENTRY ``routes``): from each of :meth:`Sites.callers_of`'s calls, outward through the callers of its function
    while that call hands *key* one of the function's own parameters unchanged (:func:`forwards`), up to *hops* calls
    (today's ``Calls.ROUTE_HOPS``).  A forwarder no caller reaches ends its routes: its call is the outermost.  Under
    the cap a route may pass a function again, as today's routes keep such chains (B.8: 65 of lps's 1,164 RunCall
    chains).  The stops of each step's callers are :meth:`Sites.callers_of`'s, read where a reader needs them."""
    return _routes(view, sites, key, 0, hops)


def _routes(
    view: FlowView, sites: Sites, key: DefKey, depth: int, hops: int
) -> list[Route]:
    found: list[Route] = []
    for caller in sites.callers_of(key).calls:
        scope = caller.site.scope
        if (
            isinstance(scope, DefKey)
            and depth + 1 < hops
            and forwards(view, caller, key)
        ):
            outer = _routes(view, sites, scope, depth + 1, hops)
            if outer:
                found.extend(Route((caller, *one.calls)) for one in outer)
                continue
        found.append(Route((caller,)))
    return found


def forwards(view: FlowView, caller: Caller, key: DefKey) -> bool:
    """Whether *caller* hands *key* one of its own function's parameters unchanged: an argument that is a bare name of
    a parameter the function never binds again (today's ``hands_on`` with whole parameters, ENTRY's ``forwards``)."""
    scope = caller.site.scope
    if not isinstance(scope, DefKey):
        return False
    try:
        own = {param.name for param in view.params_of(scope)}
        handed = view.arguments_at(caller.site.site, key, caller.via, launched=caller.launched)
    except ViewError:
        return False
    for arg in handed.values():
        if arg.how in ("default", "unknown") or arg.expr is None:
            continue
        node = view._expr(arg.expr)
        if isinstance(node, ast.Name) and node.id in own and not rebinds(view, scope, node.id):
            return True
    return False


def rebinds(view: FlowView, key: DefKey, name: str) -> bool:
    """Whether *key*'s own scope binds *name* other than as its parameter, or deletes it (today's ``_rebinds``)."""
    for ref in view.bindings_of(key):
        if ref.binding.name != name:
            continue
        value = view.value_of(ref.binding)
        if not (isinstance(value, ValueStop) and value.kind == "parameter"):
            return True
    return False


#: A site's kind -> today's ``ReachCall.how``.
_HOW = {"call": "call", "handed": "handed", "setattr": reach.HOW_SETATTR, "enter": reach.HOW_WITH,
        "exit": reach.HOW_WITH, "decorate": "decorate"}  # fmt: skip

#: The site kinds today's record met in its call walk, depth first from the function's last statement back
#: (``reach._calls_in``).  An edge's ``line`` and ``callee`` are today's first met: for these the site ending last
#: (the outer one where two end together), for the rest -- stores, operations and withs, walked forward
#: (``own_nodes``), and sends, placed in their order -- the site starting first (the outer one where two start
#: together).  On build b (rb4bs) every edge of several lines agrees: call, handed and lambda the last 1,364,
#: setattr the first 173 (x13_cx/p219).
_MET_BACK = frozenset({"call", "handed", "decorate"})


def _met_first(how: str, kind: str, span: Span) -> tuple[int, int, int, int]:
    """The order today's record met *span*'s site in among the sites of one edge: the least is met first."""
    if how != "sent" and kind in _MET_BACK:
        return (-span.end_line, -span.end_col, span.line, span.col)
    return (span.line, span.col, -span.end_line, -span.end_col)


@dataclass
class Edge:
    """Today's ``ReachCall`` meaning, without ``conditions`` (9b's ``path_conditions``); lists, as today's fields."""

    line: int
    lines: list[int]
    callee: str
    to: str
    how: str
    for_classes: list[str]
    runs_as: list[str]
    thread: bool


@dataclass
class Hole:
    """Today's ``ReachHole`` meaning: ``why`` is the reason's text before today's ``:``.  *held_by* is the owner of the
    scope whose site it is -- a lambda's, for a hole a row holds of a lambda in its function (:meth:`Spelled.row_holes`)
    --: a reader collecting holes over a closure counts one once by it (not compared).

    *called* is what the hole's sites call where its text is no call's callee -- a store's ``__setattr__``, an
    operation's or a ``with``'s dunders, a class-K site's names (``callsites._called``) --, and ``()`` for a call, a
    value handed or a decorator, whose text says it: a reader taking a hole's name reads *called* where there is one,
    and one matching a hole to a call written in the source reads only holes with none (tmaeno 2026-12-08, F2)."""

    line: int
    callee: str
    why: str
    for_classes: list[str]
    held_by: str = field(default="", compare=False)
    called: tuple[str, ...] = ()


@dataclass(frozen=True)
class Stop:
    """Today's ``CallStop`` meaning."""

    reason: str
    file: str
    line: int
    owner: str
    callee: str


class Spelled:
    """:class:`Sites` with today's spellings: *spell* names a scope as today's owner string (``reach._Names``, else
    ``keys.display``), *texts* each site's callee as today's record cut it, *routes* each send's
    ``"<version> <route>"`` by its call's Span and handler (today's sent edge's callee), *database_names* the rules
    the build read a call as the database by (``ReachNode.database``'s), *called* what each site whose text names no
    call calls (:attr:`Hole.called`)."""

    def __init__(
        self,
        sites: Sites,
        spell: Callable[[Scope], str],
        texts: Mapping[SiteKey, str],
        rebuild: Optional[Callable[[dict[tuple[str, int], str]], "Spelled"]] = None,
        routes: Optional[Mapping[tuple[Span, DefKey], str]] = None,
        database_names: Iterable[str] = (),
        called: Optional[Mapping[SiteKey, tuple[str, ...]]] = None,
    ) -> None:
        self.sites = sites
        self.spell = spell
        self.texts = texts
        self.called = dict(called or {})
        self.routes = dict(routes or {})
        self.database_names = frozenset(database_names)
        self._rebuild = rebuild
        self._scopes: dict[str, Scope] = {}
        for scope in sites.scopes():
            self._scopes.setdefault(spell(scope), scope)
        self._edges: dict[str, list[Edge]] = {}
        self._holes: dict[str, list[Hole]] = {}
        self._lambdas: Optional[dict[Scope, list[DefKey]]] = None

    def owners(self) -> list[str]:
        """Every owner holding a site."""
        return list(self._scopes)

    def has(self, owner: str) -> bool:
        """Whether *owner* holds a site."""
        return owner in self._scopes

    def reclosed(self, late: dict[tuple[str, int], str]) -> "Spelled":
        """This view with the calls on *late*'s lines built again under its rules (``Builder.reclose``)."""
        if self._rebuild is None:
            raise LookupError("this view was not built from a builder: nothing can build its calls again")
        return self._rebuild(late)

    def settled(self, owner: str) -> Counter[str]:
        """Rule name -> how many of *owner*'s closes it made, one per ``(line, column, rule)`` as today's
        ``ReachNode.settled`` counted them."""
        scope = self._scopes.get(owner)
        held = {
            (one.site.span.line, one.site.span.col, outcome.closed.name)
            for one in (self.sites.calls_from(scope) if scope is not None else ())
            for outcome in one.outcomes
            if outcome.closed is not None
        }
        return Counter(name for _line, _col, name in held)

    def _text(self, site: SiteKey) -> str:
        """*site*'s callee as today's record cut it; a site the build kept no text for is a view of another build's
        records, which would spell it wrong (auditor A41 d): raised, not spelled empty."""
        try:
            return self.texts[site]
        except KeyError:
            raise LookupError(f"no callee text for {site.kind} at {site.span.module.path}:{site.span.line}") from None

    def _route(self, span: Span, handler: DefKey) -> str:
        """The route of the send at *span* to *handler* (today's sent edge's callee); none is raised, as a text is."""
        try:
            return self.routes[(span, handler)]
        except KeyError:
            where = f"{span.module.path}:{span.line}"
            raise LookupError(f"no route for the send at {where} to {handler.qualname}") from None

    def _classes(self, keys: Iterable[DefKey]) -> tuple[str, ...]:
        return tuple(self.spell(one) for one in keys)

    def edges(self, owner: str) -> list[Edge]:
        """*owner*'s edges, grouped as today by ``(to, how, for_classes, runs_as, thread)`` with their lines."""
        if owner in self._edges:
            return self._edges[owner]
        held: dict[tuple, list] = {}
        scope = self._scopes.get(owner)
        for one in self.sites.calls_from(scope) if scope is not None else ():
            kind = one.site.kind
            how = "operator" if kind.startswith("operator:") else _HOW.get(kind, kind)
            span = one.site.span
            for outcome in one.outcomes:
                for target in outcome.targets:
                    edge_how = "sent" if target.rule == "panda:sent" else how
                    thread = target.mode in ("thread", "process")
                    key = (self.spell(target.def_), edge_how, self._classes(outcome.for_classes),
                           self._classes(target.runs_as), thread)  # fmt: skip
                    text = self._route(span, target.def_) if edge_how == "sent" else self._text(one.site)
                    met = _met_first(edge_how, kind, span)
                    found = held.get(key)
                    if found is None:
                        held[key] = [met, span.line, {span.line}, text]
                        continue
                    found[2].add(span.line)
                    if met < found[0]:
                        found[0], found[1], found[3] = met, span.line, text
        edges = [
            Edge(line, sorted(lines), text, to, how, list(for_classes), list(runs_as), thread)
            for (to, how, for_classes, runs_as, thread), (_met, line, lines, text) in held.items()
        ]
        edges.sort(key=lambda one: (one.line, one.to, one.how, one.for_classes))
        self._edges[owner] = edges
        return edges

    def holes(self, owner: str) -> list[Hole]:
        """*owner*'s open outcomes, one per ``(line, callee, why, for_classes)`` as today, and apart by whether its
        text names its call (:attr:`Hole.called`, the union of its sites': a ``with`` item's enter and exit are one
        hole); a raised outcome is today's ``placing it failed`` hole."""
        if owner in self._holes:
            return self._holes[owner]
        held: dict[tuple, Hole] = {}
        scope = self._scopes.get(owner)
        for one in self.sites.calls_from(scope) if scope is not None else ():
            for outcome in one.outcomes:
                if outcome.open:
                    why = _WHY.get(outcome.open, outcome.open)
                elif outcome.raised:
                    why = f"{reach.HOLE_FAILED}: {outcome.raised}"
                else:
                    continue
                classes = self._classes(outcome.for_classes)
                called = self.called.get(one.site, ())
                hole = Hole(one.site.span.line, self._text(one.site), why, list(classes), owner, called)
                found = held.setdefault((hole.line, hole.callee, hole.why, classes, bool(called)), hole)
                if found is not hole:
                    found.called = tuple(sorted({*found.called, *called}))
        holes = sorted(held.values(), key=lambda one: (one.line, one.callee, one.why, one.for_classes, one.called))
        self._holes[owner] = holes
        return holes

    def nested_holes(self, owner: str) -> list[Hole]:
        """The holes of the lambdas in *owner*'s scope (through lambdas in them, not through a ``def``, which has its
        own row): a lambda is a scope of the records with no row of its own."""
        scope = self._scopes.get(owner)
        if not isinstance(scope, DefKey) or self.sites.index is None:
            return []
        if self._lambdas is None:
            self._lambdas = {}
            for key, record in self.sites.index.records.items():
                if record.kind == "lambda":
                    self._lambdas.setdefault(record.parent, []).append(key)
        found: list[Hole] = []
        todo = list(self._lambdas.get(scope, ()))
        while todo:
            inner = todo.pop(0)
            found += self.holes(self.spell(inner))
            todo += self._lambdas.get(inner, [])
        return found

    def row_holes(self, owner: str) -> list[Hole]:
        """*owner*'s holes and those of the lambdas in its function (:meth:`nested_holes`): a row's holes as its
        readers by line read them -- a lambda's line is read as the function's around it (tmaeno 2026-12-07, Q2; until
        step 9 asks a call's own scope)."""
        return [*self.holes(owner), *self.nested_holes(owner)]

    def lines_closed_by(self, owner: str, names: Iterable[str]) -> list[int]:
        """The lines of *owner*'s sites an outcome of which a rule of *names* closed (``ReachNode.database`` for
        PanDA's database rules)."""
        wanted = set(names)
        scope = self._scopes.get(owner)
        return sorted(
            {
                one.site.span.line
                for one in (self.sites.calls_from(scope) if scope is not None else ())
                for outcome in one.outcomes
                if outcome.closed is not None and outcome.closed.name in wanted
            }
        )

    def _stop(self, one: CallSite, reason: str) -> Stop:
        span = one.site.span
        return Stop(reason, span.module.path, span.line, self.spell(one.scope), self._text(one.site))

    def stops(self) -> list[Stop]:
        """The resolver's stops (:meth:`Sites.resolver_stops`), as today's ``CallStop``."""
        return [
            self._stop(one, C.UNPLACED_OPEN if outcome.placing == "open" else _WHY.get(outcome.placing or "", ""))
            for one, outcome in self.sites.resolver_stops()
        ]

    def open_calls(self) -> list[Stop]:
        """The open calls (:meth:`Sites.open_calls`), as today's ``CallStop`` with reason ``open``."""
        return [self._stop(one, C.UNPLACED_OPEN) for one, _outcome in self.sites.open_calls()]


# --- interim: where a build's rows find their view (deleted at step 9) ----------------------------------------------


def attach(fragment: "MapFragment", spelled: Spelled) -> None:
    """Bind *fragment* and its rows (``reach_graph``) to *spelled*, in memory: what :func:`of`, :func:`edges_of`,
    :func:`holes_in` and :func:`settled_of` read."""
    fragment._spelled = spelled
    for row in fragment.reach_graph:
        row._spelled = spelled


def of(fragment: "MapFragment") -> Spelled:
    """The view :func:`attach` bound *fragment* to, else the one its rows share; an empty one for no rows."""
    if fragment._spelled is not None:
        return cast(Spelled, fragment._spelled)
    held = {id(row._spelled): row._spelled for row in fragment.reach_graph}
    if not held:
        return empty()
    if len(held) > 1 or None in held.values():
        raise LookupError(
            "the fragment has no CallSite view: a build binds one (core.view.attach); a dump read has none"
        )
    return cast(Spelled, next(iter(held.values())))


def _held(spelled: Optional[Spelled], what: str) -> Spelled:
    if spelled is None:
        raise LookupError(f"{what} has no CallSite view: a build binds one (core.view.attach); a dump read has none")
    return spelled


def edges_of(row: "ReachNode") -> list[Edge]:
    """*row*'s edges (today's ``row.calls``)."""
    return _held(row._spelled, row.owner).edges(row.owner)


def holes_in(row: "ReachNode") -> list[Hole]:
    """*row*'s holes (today's ``row.holes``), the holes of the lambdas in its function with them
    (:meth:`Spelled.row_holes`)."""
    return _held(row._spelled, row.owner).row_holes(row.owner)


def settled_of(row: "ReachNode") -> Counter[str]:
    """*row*'s closes by rule (today's ``row.settled``)."""
    return _held(row._spelled, row.owner).settled(row.owner)


class _Edited:
    """A view in which one owner's edges and holes are filtered, and edges added: a reader's copy of a row with lines
    it ruled out (rewrites' dead lines), a row whose holes a later reading closed (objects' deferred runners), or a
    test's edge."""

    def __init__(
        self,
        spelled: Spelled,
        owner: str,
        keep_edge: Callable[[Edge], bool],
        keep_hole: Callable[[Hole], bool],
        extra: tuple[Edge, ...],
        extra_holes: tuple[Hole, ...] = (),
    ) -> None:
        self.spelled, self.owner = spelled, owner
        self.keep_edge, self.keep_hole, self.extra, self.extra_holes = keep_edge, keep_hole, extra, extra_holes

    def edges(self, owner: str) -> list[Edge]:
        found = self.spelled.edges(owner)
        return [*(one for one in found if self.keep_edge(one)), *self.extra] if owner == self.owner else found

    def holes(self, owner: str) -> list[Hole]:
        found = self.spelled.holes(owner)
        return [*(one for one in found if self.keep_hole(one)), *self.extra_holes] if owner == self.owner else found

    def row_holes(self, owner: str) -> list[Hole]:
        if owner != self.owner:
            return self.spelled.row_holes(owner)
        return [*self.holes(owner), *(one for one in self.spelled.nested_holes(owner) if self.keep_hole(one))]

    def __getattr__(self, name: str) -> object:
        return getattr(self.spelled, name)


def edited(
    spelled: Spelled,
    owner: str,
    keep_edge: Callable[[Edge], bool] = lambda _one: True,
    keep_hole: Callable[[Hole], bool] = lambda _one: True,
    extra: Iterable[Edge] = (),
    extra_holes: Iterable[Hole] = (),
) -> Spelled:
    """*spelled* with *owner*'s edges and holes filtered by *keep_edge* / *keep_hole*, *extra* edges and *extra_holes*
    added."""
    return cast(Spelled, _Edited(spelled, owner, keep_edge, keep_hole, tuple(extra), tuple(extra_holes)))


def empty() -> Spelled:
    """A view of no site."""
    return Spelled(Sites([], unheld={}), lambda _scope: "", {})


def pruned(
    row: "ReachNode",
    keep_edge: Callable[[Edge], bool] = lambda _one: True,
    keep_hole: Callable[[Hole], bool] = lambda _one: True,
) -> Spelled:
    """*row*'s view with its edges and holes filtered: set it on a copy of the row (``copy._spelled = ...``)."""
    return edited(_held(row._spelled, row.owner), row.owner, keep_edge, keep_hole)


def bind(rows: Iterable["ReachNode"], spelled: Spelled) -> None:
    """Bind each of *rows* to *spelled*."""
    for row in rows:
        row._spelled = spelled


def _base(spelled: object) -> Spelled:
    while isinstance(spelled, _Edited):
        spelled = spelled.spelled
    return cast(Spelled, spelled)


def reclose(fragment: "MapFragment", late: dict[tuple[str, int], str]) -> None:
    """Build again the calls on *late*'s lines (``(file, line)`` -> the rule a layer above reads them by) and bind
    *fragment* and its rows to the view they make: what objects' deferred runners need once every function's records
    are (``panda.objects.close_deferred``)."""
    bases = {id(base): base for base in (_base(row._spelled) for row in fragment.reach_graph) if base is not None}
    if fragment._spelled is not None:
        bases = {id(_base(fragment._spelled)): _base(fragment._spelled)}
    if len(bases) != 1:
        raise LookupError("the fragment's rows share no one CallSite view to build again")
    attach(fragment, next(iter(bases.values())).reclosed(late))


def spell_for(types: C.Types) -> Callable[[Scope], str]:
    """Today's owner spelling of a scope: a definition as ``reach._Names`` spells it on *types*' trees (the keys the
    index set on them), else as ``keys.display`` does (lambdas, module and class bodies)."""
    from bamboo.codemap.core.astwalk import walk
    from bamboo.codemap.core.corpus import KEY_ATTRIBUTE
    from bamboo.codemap.core.keys import display

    names = reach._Names(types)
    spellings: dict[object, str] = {}
    for file in types.corpus_files():
        tree = types.tree(file)
        for node in walk(tree) if tree is not None else ():
            key = getattr(node, KEY_ATTRIBUTE, None)
            spelled = names.of(node) if key is not None else None
            if spelled is not None:
                spellings[key] = spelled

    def spell(scope: Scope) -> str:
        return spellings.get(scope) or display(scope, "full")

    return spell


def built_view(builder: object, found: list[CallSite], index: DefIndex, spell: Callable[[Scope], str]) -> Spelled:
    """The interim view of *builder*'s records *found*, able to build calls again (:meth:`Spelled.reclosed`)."""

    def rebuild(late: dict[tuple[str, int], str]) -> Spelled:
        return built_view(builder, builder.reclose(found, late), index, spell)  # type: ignore[attr-defined]

    return Spelled(
        Sites(found, index, unheld=None),  # no census yet: the build sets it after the census runs (R586, R597)
        spell,
        builder.texts,  # type: ignore[attr-defined]
        rebuild,
        builder.routes,  # type: ignore[attr-defined]
        builder.database_names,  # type: ignore[attr-defined]
        builder.called,  # type: ignore[attr-defined]
    )


def reach_rows(
    calls: C.Calls,
    map_id: str = "m",
    derived_from: str = "v",
    leaves: Optional[Callable[..., object]] = None,
    database_rule: Optional[Callable[..., str]] = None,
    sends: Iterable[tuple[str, object, object, str]] = (),
    shas: Optional[dict[str, str]] = None,
) -> list["ReachNode"]:
    """The rows of *calls*' corpus, each bound to the CallSite view of the same build: the CallSite records on
    *calls*' resolver with *leaves*' database reading, the view with today's spellings, the rows on it (what the
    plugin does, for the readers and tests that build a record from a resolver)."""
    from bamboo.codemap.core.callsites import Builder

    index = calls.index  # the build's index: each module named by the corpus its root names, as the plugin's
    builder = Builder(calls, index, leaves, database_rule, sends)  # type: ignore[arg-type]
    spelled = built_view(builder, builder.build(), index, spell_for(calls.types))
    rows = reach.graph(calls, map_id, derived_from, spelled, builder.database_names, shas)
    for row in rows:
        row._spelled = spelled
    return rows


def reach_record(
    calls: C.Calls,
    map_id: str = "m",
    derived_from: str = "v",
    leaves: Optional[Callable[..., object]] = None,
    database_rule: Optional[Callable[..., str]] = None,
    sends: Iterable[tuple[str, object, object, str]] = (),
) -> "reach.ReachGraph":
    """:func:`reach_rows` read as a :class:`~bamboo.codemap.core.reach.ReachGraph`."""
    return reach.ReachGraph(reach_rows(calls, map_id, derived_from, leaves, database_rule, sends))
