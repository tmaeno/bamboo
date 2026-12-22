"""DRIVER's positive list (the querier's designs 3.15.81 and 3.15.85; the output contract v0.10.6, T3): the keys an
END may stand on, per declared contract version, and the one rule that lets a claim stand, names what it rests on,
or withholds it.

A claim stands only where every key it rests on is one of:

* a census or fact key whose verdict is holds (core.census's verdicts, the table-facts census's keys among them);
* an assumed key the declared version lists (T3's ``assumed`` item): the END names it ``closed-by-assumption``;
* a premise_facts key the declared version lists, whose status is held (the dump's ``hand_ins.premise_status``) and
  which covers the claim's window: the END names it ``stated-fact`` with the stamp's source, as_of and answers
  (T3 (a), the querier's and the harness's form 7d908200).  T (tmaeno's word) covers every window while held.  A (a
  W3 read) covers only the window design 3.15.86 reads from its answers; until that reading is built here, an A key
  withholds (fail-closed; v0.10.6 lists no A key).

Any other key withholds the claim: a key with no verdict (one DRIVER has never seen, or a premise_facts key the dump
does not hold), a broken one, an assumed key the version does not list, a premise_facts key not listed or not held.
The reason is kept per key for the measure.  The listed keys are data keyed by contract version, written from each
fixed contract's T3 and checked against it by hand, as the KEYS check is (3.15.81); there is no per-key code, and a
declared version with no entry is refused.  The readers -- census verdicts, the stamp's premise_facts entries and
their status -- are the map's views, handed in by DRIVER.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Protocol, Sequence

from bamboo.codemap.core.view import CENSUS_ASSUMED, CENSUS_BROKEN, CENSUS_HOLDS, HELD
from bamboo.querier.contract import CONTRACT


@dataclass(frozen=True)
class Listed:
    """A contract version's listed keys: the assumed keys (T3's ``assumed`` item) and the premise_facts keys (T3's
    third kind)."""

    assumed: frozenset[str]
    facts: frozenset[str] = field(default_factory=frozenset)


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
}
#: The contract version DRIVER declares: result.json's ``contract`` itself (R1429 2).  The listed keys decide which
#: ENDs stand -- a reading rule -- so a revision that moves them moves ``contract`` too (R1417), and the two are one.
DECLARED = CONTRACT

#: Why a key withholds its claim (kept for the measure).
NO_VERDICT, BROKEN, UNLISTED_ASSUMED = "no verdict", "broken", "assumed key not listed"
UNLISTED_FACT, NOT_HELD, A_NOT_READ = "fact not listed", "fact not held", "A coverage not read"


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
    answers) -- its source (A / T), as_of and answers as (name, sha256) pairs in the stamp's order."""

    @property
    def source(self) -> str: ...
    @property
    def as_of(self) -> str: ...
    @property
    def answers(self) -> Sequence[tuple[str, str]]: ...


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


def stand(premises: Sequence[tuple[str, Optional[str]]], facts: Optional[Mapping[str, Fact]],
          status: Mapping[str, str], version: str = DECLARED) -> Standing:
    """Whether a claim resting on *premises* -- (key, verdict) pairs, the verdict None where none is known -- stands
    under *version*'s listed keys.  *facts* is the stamp's premise_facts entries (None: the dump holds none) and
    *status* each premise key's build status (held or not).  A premise_facts key is read by its entry, whatever
    verdict it is handed; every other key by its verdict."""
    entry = listed(version)
    assumed: list[str] = []
    items: list[Mapping[str, Any]] = []
    withheld: list[tuple[str, str]] = []
    for key, verdict in dict.fromkeys((str(k), v) for k, v in premises):
        if facts is not None and key in facts:
            fact = facts[key]
            if key not in entry.facts:
                withheld.append((key, UNLISTED_FACT))
            elif status.get(key) != HELD:
                withheld.append((key, NOT_HELD))
            elif fact.source != "T":
                withheld.append((key, A_NOT_READ))
            elif not any(item["key"]["fact"] == key for item in items):
                items.append(stated_fact_item(key, fact))
        elif verdict == CENSUS_HOLDS:
            continue
        elif verdict == CENSUS_ASSUMED:
            if key in entry.assumed:
                if key not in assumed:
                    assumed.append(key)
            else:
                withheld.append((key, UNLISTED_ASSUMED))
        elif verdict == CENSUS_BROKEN:
            withheld.append((key, BROKEN))
        else:
            withheld.append((key, NO_VERDICT))
    withheld = list(dict.fromkeys(withheld))
    return Standing(not withheld, tuple(assumed), tuple(items), tuple(withheld))
