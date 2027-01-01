"""DRIVER's positive list (the querier's designs 3.15.81 and 3.15.85; the output contract v0.10.6, T3, and v0.10.10
(2)): the keys an END may stand on, per declared contract version, the one rule that lets a claim stand, names what it
rests on, or withholds it, and the stop of a step whose claim is withheld.

A claim stands only where every key it rests on does.  Which list the declared version holds the key in is read first,
its verdict after (v0.10.10 (2)):

* a premise_facts key it lists: where the dump holds it (its status in ``hand_ins.premise_status``) and it covers what
  the claim reads.  The END names it ``stated-fact`` with the stamp's source, as_of and answers (T3 (a), the querier's
  and the harness's form 7d908200).  T (tmaeno's word) covers every time while held.  A (a W3 read) covers only the
  window design 3.15.86 reads from its answers; until that reading is built here, an A key withholds (fail-closed; no
  version lists one);
* an assumed key it lists: on the verdict holds, or assumed, and then the END names it ``closed-by-assumption``;
* a key it lists nowhere: on a census's verdict holds alone.  A key the dump has as a fact is read as one, whatever
  verdict it is handed: its truth is tmaeno's word, never a producer's (R1747).

A key listed with a start stands only for what is read from it on, whatever its verdict: *read_from* gives per key the
earliest time, naive UTC, the claim reads under it -- for a fact about log lines the log times read, never the subject's
birth; for the archive's the row's making; for the status log the time of the row before the one that begins the stay,
or the birth.  A stated fact starts at the later of the version's start and of the one its answers name for the dump's
pin (its ``since``; v0.10.17 (3)), a pin's code being what it speaks of; one that names none leaves the version's.

Any other key withholds the claim, and why is kept per key.  ``stop`` makes the step's stop of them: premise-not-listed
where listing the key would lift it (an assumed key, or a fact the dump holds, not listed), else premise-not-held.

The listed keys are data keyed by contract version, written from each fixed contract's T3 and checked against it by
hand, as the KEYS check is (3.15.81); there is no per-key code, and a declared version with no entry is refused.  The
readers -- census verdicts, the stamp's premise_facts entries and their status -- are the map's views, handed in by
DRIVER.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Protocol, Sequence

from bamboo.codemap.core.view import CENSUS_ASSUMED, CENSUS_BROKEN, CENSUS_HOLDS, HELD
from bamboo.querier.assumed import (
    ID_DIGITS,
    LINES_IN_ORDER,
    LINES_KEPT,
    MACHINES_LISTED,
    ONE_RUN,
    RAISED_DID_NOTHING,
    RECORDING_ON,
)
from bamboo.querier.contract import (
    CONTRACT,
    OPEN_REASONS,
    PREMISE_NOT_HELD,
    PREMISE_NOT_LISTED,
    PREMISE_PARTS,
    WRITE_PREMISES,
    WRITERS_OPEN,
    UnknownCause,
)
from bamboo.querier.laidrows import when


@dataclass(frozen=True)
class Listed:
    """A contract version's listed keys: the assumed keys (T3's ``assumed`` item) and the premise_facts keys (T3's
    third kind), with from when a key holds where the version says so (*starts*, naive UTC)."""

    assumed: frozenset[str]
    facts: frozenset[str] = field(default_factory=frozenset)
    starts: Mapping[str, datetime.datetime] = field(default_factory=dict)


#: v0.10.10 (5)'s one start: tmaeno's "from long ago", read as before this day
_LOG_FACTS_START = datetime.datetime(2026, 9, 28)
#: v0.10.16's: the start of pin b, as the contract's item (3) reads it
_FILES_START = datetime.datetime(2026, 12, 14)
_LOG_FACTS = ("log-times-utc", "log-level-debug", "logging-set-by-code-only", "log-dir-no-links")
_ARCHIVE_FACTS = ("archive-as-stamped-ddl", "archive-copies-keep-values")


#: The listed keys per contract version, each written from that version's T3 and checked against it by hand.  Only
#: DECLARED's entry is read; "0.10.3" and "0.10.5" are history, never a result's contract value (no rebuilt result was
#: written under them).
LISTED: Mapping[str, Listed] = {
    "0.10.3": Listed(frozenset({"handlers-read", "stream-process"})),
    "0.10.5": Listed(frozenset({"handlers-read", "stream-process", "outside-calls-back-only-handed"})),
    # v0.10.6 (fixed 2026-12-21, tmaeno's "both OK" 07:25:30Z): T3 lists mcp-dated as its one premise_facts key
    "0.10.6": Listed(frozenset({"handlers-read", "stream-process", "outside-calls-back-only-handed"}),
                     frozenset({"mcp-dated"})),
    # v0.10.8 (fixed 2026-12-21, R1541; tmaeno's yes to item 6, 18:58:07Z / 19:16:38Z, and to the view premises,
    # 19:49:02Z): T3 lists five more assumed keys -- schema-is-stamped-ddl and identity-names-one-object
    # (identity_unique_answer, keys spec v0.45.24 11.3), annotation-holds, self-is-its-class and subclasses-in-corpus
    # (class_of, v0.45.17 11.3, pairs from v0.45.24); the frame keys stay out (a stated fact read per case is their
    # home); the facts list is unchanged
    "0.10.8": Listed(frozenset({"handlers-read", "stream-process", "outside-calls-back-only-handed",
                                "schema-is-stamped-ddl", "identity-names-one-object",
                                "annotation-holds", "self-is-its-class", "subclasses-in-corpus"}),
                     frozenset({"mcp-dated"})),
    # v0.10.9 (live 2026-12-22 08:34Z, R1703; tmaeno's answers to db6bc13f, 01:34:55Z, and adce6788, 08:09:11Z -
    # 08:14:03Z): one more assumed key, bind-runner-reads-only (the map's values_of and moving_off), and two more
    # stated facts, archive-as-stamped-ddl and archive-copies-keep-values.  The three write premises are census keys,
    # so they need no entry; status-log-records-commits is named there and not listed
    "0.10.9": Listed(frozenset({"handlers-read", "stream-process", "outside-calls-back-only-handed",
                                "schema-is-stamped-ddl", "identity-names-one-object",
                                "annotation-holds", "self-is-its-class", "subclasses-in-corpus",
                                "bind-runner-reads-only"}),
                     frozenset({"mcp-dated", "archive-as-stamped-ddl", "archive-copies-keep-values"})),
    # v0.10.10 (live 2026-12-22 10:17Z, R1744; tmaeno's answers to eae417ad, 08:43:22Z, and 1ce3083c, 09:43:10Z): three
    # more assumed keys and the four facts about log lines, from their start on.  log-level-debug speaks of three
    # services' processes: which service a print's process is of is asked with the map's ``landing`` (M1b), not here.
    # status-log-records-commits is named there and not listed
    "0.10.10": Listed(frozenset({"handlers-read", "stream-process", "outside-calls-back-only-handed",
                                 "schema-is-stamped-ddl", "identity-names-one-object",
                                 "annotation-holds", "self-is-its-class", "subclasses-in-corpus",
                                 "bind-runner-reads-only", "rows-written-by-corpus", "store-object-as-typed",
                                 "host-clocks-in-step"}),
                      frozenset({"mcp-dated", "archive-as-stamped-ddl", "archive-copies-keep-values", *_LOG_FACTS}),
                      dict.fromkeys(_LOG_FACTS, _LOG_FACTS_START)),
    # v0.10.11 (R1753; tmaeno's answers 2026-12-22 10:43:45Z and 10:47:20Z): one more assumed key, from when pin s's
    # code ran on every machine that writes the two status logs; and the two archive facts' start
    "0.10.11": Listed(frozenset({"handlers-read", "stream-process", "outside-calls-back-only-handed",
                                 "schema-is-stamped-ddl", "identity-names-one-object",
                                 "annotation-holds", "self-is-its-class", "subclasses-in-corpus",
                                 "bind-runner-reads-only", "rows-written-by-corpus", "store-object-as-typed",
                                 "host-clocks-in-step", "status-log-records-commits"}),
                      frozenset({"mcp-dated", *_ARCHIVE_FACTS, *_LOG_FACTS}),
                      {**dict.fromkeys(_LOG_FACTS, _LOG_FACTS_START),
                       **dict.fromkeys(_ARCHIVE_FACTS, datetime.datetime(2026, 4, 30)),
                       "status-log-records-commits": datetime.datetime(2026, 11, 12, 20, 20)}),
    # v0.10.12 (R1852; tmaeno's answers 2026-12-22 18:35:34Z): one more assumed key, with no start: it speaks of the
    # pin's code and of the schemas' names, which have been so for longer than any case reads
    "0.10.12": Listed(frozenset({"handlers-read", "stream-process", "outside-calls-back-only-handed",
                                 "schema-is-stamped-ddl", "identity-names-one-object",
                                 "annotation-holds", "self-is-its-class", "subclasses-in-corpus",
                                 "bind-runner-reads-only", "rows-written-by-corpus", "store-object-as-typed",
                                 "host-clocks-in-step", "status-log-records-commits", "filled-part-stays-in-place"}),
                      frozenset({"mcp-dated", *_ARCHIVE_FACTS, *_LOG_FACTS}),
                      {**dict.fromkeys(_LOG_FACTS, _LOG_FACTS_START),
                       **dict.fromkeys(_ARCHIVE_FACTS, datetime.datetime(2026, 4, 30)),
                       "status-log-records-commits": datetime.datetime(2026, 11, 12, 20, 20)}),
    # v0.10.13 (R1890; tmaeno's answer 2026-12-23 01:58:30Z): one more assumed key, with no start: neither the text nor
    # the answer names one
    "0.10.13": Listed(frozenset({"handlers-read", "stream-process", "outside-calls-back-only-handed",
                                 "schema-is-stamped-ddl", "identity-names-one-object",
                                 "annotation-holds", "self-is-its-class", "subclasses-in-corpus",
                                 "bind-runner-reads-only", "rows-written-by-corpus", "store-object-as-typed",
                                 "host-clocks-in-step", "status-log-records-commits", "filled-part-stays-in-place",
                                 "history-rows-written-by-corpus"}),
                      frozenset({"mcp-dated", *_ARCHIVE_FACTS, *_LOG_FACTS}),
                      {**dict.fromkeys(_LOG_FACTS, _LOG_FACTS_START),
                       **dict.fromkeys(_ARCHIVE_FACTS, datetime.datetime(2026, 4, 30)),
                       "status-log-records-commits": datetime.datetime(2026, 11, 12, 20, 20)}),
    # v0.10.14 (tmaeno's answer 2026-12-23 05:39:33Z): no key and no start moves.  The text of
    # status-log-records-commits is narrowed, and what reads it gives the verdict (PinViews.record_holds)
    "0.10.14": Listed(frozenset({"handlers-read", "stream-process", "outside-calls-back-only-handed",
                                 "schema-is-stamped-ddl", "identity-names-one-object",
                                 "annotation-holds", "self-is-its-class", "subclasses-in-corpus",
                                 "bind-runner-reads-only", "rows-written-by-corpus", "store-object-as-typed",
                                 "host-clocks-in-step", "status-log-records-commits", "filled-part-stays-in-place",
                                 "history-rows-written-by-corpus"}),
                      frozenset({"mcp-dated", *_ARCHIVE_FACTS, *_LOG_FACTS}),
                      {**dict.fromkeys(_LOG_FACTS, _LOG_FACTS_START),
                       **dict.fromkeys(_ARCHIVE_FACTS, datetime.datetime(2026, 4, 30)),
                       "status-log-records-commits": datetime.datetime(2026, 11, 12, 20, 20)}),
    # v0.10.15 (tmaeno's answers 2026-12-23 08:48:46Z, to 36fc5d0d's 3 to 5): three more assumed keys, closing rules of
    # the map's, with no start: they speak of the pin's code, of the libraries and of the database's driver
    "0.10.15": Listed(frozenset({"handlers-read", "stream-process", "outside-calls-back-only-handed",
                                 "schema-is-stamped-ddl", "identity-names-one-object",
                                 "annotation-holds", "self-is-its-class", "subclasses-in-corpus",
                                 "bind-runner-reads-only", "rows-written-by-corpus", "store-object-as-typed",
                                 "host-clocks-in-step", "status-log-records-commits", "filled-part-stays-in-place",
                                 "history-rows-written-by-corpus", "outside-returns-outside",
                                 "runner-runs-only-sql", "driver-talks-only-to-db"}),
                      frozenset({"mcp-dated", *_ARCHIVE_FACTS, *_LOG_FACTS}),
                      {**dict.fromkeys(_LOG_FACTS, _LOG_FACTS_START),
                       **dict.fromkeys(_ARCHIVE_FACTS, datetime.datetime(2026, 4, 30)),
                       "status-log-records-commits": datetime.datetime(2026, 11, 12, 20, 20)}),
    # v0.10.16 (tmaeno's answer 2026-12-24 02:40:57Z to cacabbcc's 1): the four assumptions of assumed.TEXTS.  The two
    # on the log files have a start, since what was read of the files and the machines speaks of these days: it is pin
    # b's, as notice c6ee8d71 reads the answer to 3.  The two on the values and the connections have none.  A start is
    # a key's and not a pin's: a claim on a pin whose code runs since a later day reads nothing from before that day
    # (byhistory's *stands_from*), so nothing opens by an earlier one
    "0.10.16": Listed(frozenset({"handlers-read", "stream-process", "outside-calls-back-only-handed",
                                 "schema-is-stamped-ddl", "identity-names-one-object",
                                 "annotation-holds", "self-is-its-class", "subclasses-in-corpus",
                                 "bind-runner-reads-only", "rows-written-by-corpus", "store-object-as-typed",
                                 "host-clocks-in-step", "status-log-records-commits", "filled-part-stays-in-place",
                                 "history-rows-written-by-corpus", "outside-returns-outside",
                                 "runner-runs-only-sql", "driver-talks-only-to-db", LINES_KEPT, MACHINES_LISTED,
                                 ID_DIGITS, ONE_RUN}),
                      frozenset({"mcp-dated", *_ARCHIVE_FACTS, *_LOG_FACTS}),
                      {**dict.fromkeys(_LOG_FACTS, _LOG_FACTS_START),
                       **dict.fromkeys(_ARCHIVE_FACTS, datetime.datetime(2026, 4, 30)),
                       "status-log-records-commits": datetime.datetime(2026, 11, 12, 20, 20),
                       **dict.fromkeys((LINES_KEPT, MACHINES_LISTED), _FILES_START)}),
    # v0.10.17 (tmaeno's answer 2026-12-24 11:53:15Z to b05a3592's 1): the fifth assumption of assumed.TEXTS, on the
    # log files as two of the others and from their start on
    "0.10.17": Listed(frozenset({"handlers-read", "stream-process", "outside-calls-back-only-handed",
                                 "schema-is-stamped-ddl", "identity-names-one-object",
                                 "annotation-holds", "self-is-its-class", "subclasses-in-corpus",
                                 "bind-runner-reads-only", "rows-written-by-corpus", "store-object-as-typed",
                                 "host-clocks-in-step", "status-log-records-commits", "filled-part-stays-in-place",
                                 "history-rows-written-by-corpus", "outside-returns-outside",
                                 "runner-runs-only-sql", "driver-talks-only-to-db", LINES_KEPT, MACHINES_LISTED,
                                 ID_DIGITS, ONE_RUN, LINES_IN_ORDER}),
                      frozenset({"mcp-dated", *_ARCHIVE_FACTS, *_LOG_FACTS}),
                      {**dict.fromkeys(_LOG_FACTS, _LOG_FACTS_START),
                       **dict.fromkeys(_ARCHIVE_FACTS, datetime.datetime(2026, 4, 30)),
                       "status-log-records-commits": datetime.datetime(2026, 11, 12, 20, 20),
                       **dict.fromkeys((LINES_KEPT, MACHINES_LISTED, LINES_IN_ORDER), _FILES_START)}),
    # v0.10.18 (tmaeno's answer 2026-12-25 08:46:17Z): the sixth assumption of assumed.TEXTS, with no start: it speaks
    # of the database, of its driver and of the connections' settings, and neither the text nor the answer names a day
    "0.10.18": Listed(frozenset({"handlers-read", "stream-process", "outside-calls-back-only-handed",
                                 "schema-is-stamped-ddl", "identity-names-one-object",
                                 "annotation-holds", "self-is-its-class", "subclasses-in-corpus",
                                 "bind-runner-reads-only", "rows-written-by-corpus", "store-object-as-typed",
                                 "host-clocks-in-step", "status-log-records-commits", "filled-part-stays-in-place",
                                 "history-rows-written-by-corpus", "outside-returns-outside",
                                 "runner-runs-only-sql", "driver-talks-only-to-db", LINES_KEPT, MACHINES_LISTED,
                                 ID_DIGITS, ONE_RUN, LINES_IN_ORDER, RAISED_DID_NOTHING}),
                      frozenset({"mcp-dated", *_ARCHIVE_FACTS, *_LOG_FACTS}),
                      {**dict.fromkeys(_LOG_FACTS, _LOG_FACTS_START),
                       **dict.fromkeys(_ARCHIVE_FACTS, datetime.datetime(2026, 4, 30)),
                       "status-log-records-commits": datetime.datetime(2026, 11, 12, 20, 20),
                       **dict.fromkeys((LINES_KEPT, MACHINES_LISTED, LINES_IN_ORDER), _FILES_START)}),
    # v0.10.19 (tmaeno's answer 2026-12-26 15:50:15Z): the seventh assumption of assumed.TEXTS, from the time
    # that its words name
    "0.10.19": Listed(frozenset({"handlers-read", "stream-process", "outside-calls-back-only-handed",
                                 "schema-is-stamped-ddl", "identity-names-one-object",
                                 "annotation-holds", "self-is-its-class", "subclasses-in-corpus",
                                 "bind-runner-reads-only", "rows-written-by-corpus", "store-object-as-typed",
                                 "host-clocks-in-step", "status-log-records-commits", "filled-part-stays-in-place",
                                 "history-rows-written-by-corpus", "outside-returns-outside",
                                 "runner-runs-only-sql", "driver-talks-only-to-db", LINES_KEPT, MACHINES_LISTED,
                                 ID_DIGITS, ONE_RUN, LINES_IN_ORDER, RAISED_DID_NOTHING, RECORDING_ON}),
                      frozenset({"mcp-dated", *_ARCHIVE_FACTS, *_LOG_FACTS}),
                      {**dict.fromkeys(_LOG_FACTS, _LOG_FACTS_START),
                       **dict.fromkeys(_ARCHIVE_FACTS, datetime.datetime(2026, 4, 30)),
                       "status-log-records-commits": datetime.datetime(2026, 11, 12, 20, 20),
                       **dict.fromkeys((LINES_KEPT, MACHINES_LISTED, LINES_IN_ORDER), _FILES_START),
                       RECORDING_ON: datetime.datetime(2026, 12, 23)}),
}
# v0.10.21 adds the answer to where a row should have gone, and lists the keys v0.10.19 does; v0.10.20 is kept free
# v0.10.22 adds to that answer what else the write after a way may set, and no key
LISTED = {**LISTED, "0.10.21": LISTED["0.10.19"], "0.10.22": LISTED["0.10.19"]}
#: The contract version DRIVER declares: result.json's ``contract`` itself (R1429 2).  The listed keys decide which
#: ENDs stand -- a reading rule -- so a revision that moves them moves ``contract`` too (R1417), and the two are one.
DECLARED = CONTRACT

#: Why a key withholds its claim (kept for the measure).
NO_VERDICT, BROKEN, UNLISTED_ASSUMED = "no verdict", "broken", "assumed key not listed"
UNLISTED_FACT, NOT_HELD, A_NOT_READ = "fact not listed", "fact not held", "A coverage not read"
BEFORE_START, NO_WINDOW = "read before the key's start", "from when the claim reads under the key is not given"
#: the whys a key would no longer give once it is listed; every other is premise-not-held
_LIFTED_BY_LISTING = frozenset({UNLISTED_ASSUMED, UNLISTED_FACT})


class UnknownVersion(ValueError):
    """A declared contract version with no listed keys: DRIVER refuses it (3.15.81)."""


def listed(version: str) -> Listed:
    """*version*'s listed keys; :class:`UnknownVersion` where the data holds none."""
    try:
        return LISTED[version]
    except KeyError:
        raise UnknownVersion(f"contract {version!r} has no listed keys; the data holds {sorted(LISTED)}") from None


class Fact(Protocol):
    """A premise_facts entry as the build stamped it -- core.view's premise_facts_of gives StatedFact(source, as_of,
    answers, since) -- its source (A / T), as_of and answers as (name, sha256) pairs in the stamp's order, and from when
    on it holds for the dump's pin: an ISO time, "" where its answers name none, None in a dump that does not say."""

    @property
    def source(self) -> str: ...
    @property
    def as_of(self) -> str: ...
    @property
    def answers(self) -> Sequence[tuple[str, str]]: ...
    @property
    def since(self) -> Optional[str]: ...


@dataclass(frozen=True)
class Standing:
    """What a claim's keys allow: *stands*, the assumed keys the END names (``closed-by-assumption``), the stated-fact
    items it names, and the keys that withhold it with why, each once in the order read."""

    stands: bool
    assumed: tuple[str, ...]
    facts: tuple[Mapping[str, Any], ...]
    withheld: tuple[tuple[str, str], ...]


def stated_fact_item(key: str, fact: Fact, covers: Optional[Mapping[str, str]] = None) -> dict[str, Any]:
    """The END's premises item for a stated fact (T3 (a)): the stamp's source, as_of and answers, and *covers* -- A's
    window, None for T."""
    return {"kind": "stated-fact", "key": {"fact": key}, "source": fact.source, "as_of": fact.as_of,
            "answers": [{"name": name, "sha256": sha256} for name, sha256 in fact.answers],
            "covers": None if covers is None else dict(covers), "asks": []}  # fmt: skip


def _start(entry: Listed, key: str, fact: Optional[Fact]) -> Optional[datetime.datetime]:
    """From when on *key* holds, by *entry* and by the *fact* the dump holds of it; None where neither names a start."""
    said = when(fact.since) if fact is not None else None
    return max((one for one in (entry.starts.get(key), said) if one is not None), default=None)


def stand(premises: Sequence[tuple[str, Optional[str]]], facts: Optional[Mapping[str, Fact]],
          status: Mapping[str, str], version: str = DECLARED, *,
          read_from: Optional[Mapping[str, datetime.datetime]] = None) -> Standing:
    """Whether a claim resting on *premises* -- (key, verdict) pairs, the verdict None where none is known -- stands
    under *version*'s listed keys (module docstring).  *facts* is the stamp's premise_facts entries (None: the dump
    holds none), *status* each premise key's build status (held or not) and *read_from* the earliest time (naive UTC)
    the claim reads under a key listed with a start; one not given withholds."""
    entry = listed(version)
    assumed: list[str] = []
    items: list[Mapping[str, Any]] = []
    withheld: list[tuple[str, str]] = []
    for key, verdict in dict.fromkeys((str(k), v) for k, v in premises):
        fact = None if facts is None or status.get(key) != HELD else facts.get(key)
        start, read = _start(entry, key, fact), (read_from or {}).get(key)
        late = None if start is None else NO_WINDOW if read is None else BEFORE_START if read < start else None
        why: Optional[str] = None
        if key in entry.facts:
            why = NOT_HELD if fact is None else A_NOT_READ if fact.source != "T" else late
            if fact is not None and why is None and not any(item["key"]["fact"] == key for item in items):
                items.append(stated_fact_item(key, fact))
        elif facts is not None and key in facts:
            why = NOT_HELD if fact is None else UNLISTED_FACT
        elif late is not None and verdict in (CENSUS_HOLDS, CENSUS_ASSUMED):
            why = late
        elif verdict == CENSUS_HOLDS:
            continue
        elif verdict == CENSUS_ASSUMED and key in entry.assumed:
            assumed.append(key)
        else:
            why = {CENSUS_ASSUMED: UNLISTED_ASSUMED, CENSUS_BROKEN: BROKEN}.get(verdict or "", NO_VERDICT)
        if why is not None:
            withheld.append((key, why))
    return Standing(not withheld, tuple(dict.fromkeys(assumed)), tuple(items), tuple(dict.fromkeys(withheld)))


def stop(part: str, opened: Sequence[str], withheld: Sequence[tuple[str, str]],
         asks: Sequence[str] = ()) -> Optional[dict[str, Any]]:
    """The ``unknown`` of the step the outcome names (contract v0.10.10 (1) - (3)), None where nothing stops it.
    *opened* is why the writers list the claim reads is not whole, by the map's names: writers-open, WRITES' wherever
    the list is read.  *withheld* is ``stand``'s, and *part* the withheld claim's.  The first form that applies is the
    stop, with its first name; the causes hold every one.  A cause the contract does not name raises: that run
    writes no result ((6)).  A write premise is writers-open's cause and never a premise form's: one withheld while the
    list is whole is a fault of what was handed in."""
    unknown = [one for one in opened if one not in OPEN_REASONS]
    if unknown:
        raise UnknownCause(f"writers-open names no cause {', '.join(unknown)}")
    if not opened and any(key in WRITE_PREMISES for key, _ in withheld):
        raise ValueError("a write premise is withheld and the list of writers is whole")
    lifted = {key for key, why in withheld if why in _LIFTED_BY_LISTING}
    names = {
        WRITERS_OPEN: [one for one in OPEN_REASONS if one in opened],
        PREMISE_NOT_HELD: sorted({key for key, _ in withheld} - lifted - set(WRITE_PREMISES)),
        PREMISE_NOT_LISTED: sorted(lifted - set(WRITE_PREMISES)),
    }
    causes = [{"form": form, "names": held} for form, held in names.items() if held]
    if not causes:
        return None
    form, first = causes[0]["form"], causes[0]["names"][0]
    if form != WRITERS_OPEN and part not in PREMISE_PARTS:
        raise ValueError(f"{part} holds no {form}")
    code = {"part": "WRITES" if form == WRITERS_OPEN else part, "form": form, "reason": first}
    return {"asks": list(asks), "stop": code, "causes": causes}
