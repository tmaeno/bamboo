"""DRIVER's positive list (designs 3.15.81, 3.15.85 and 3.15.91; contract v0.10.9 T3): the listed keys per contract
version and the rule that lets a claim stand, names what it rests on, or withholds it."""

from __future__ import annotations

from typing import NamedTuple, Optional

import pytest

from bamboo.codemap.core import view as CV
from bamboo.querier import positive as POS


class StatedFact(NamedTuple):
    """The shape of the map's core.view StatedFact (source, as_of, answers)."""

    source: str
    as_of: str
    answers: tuple[tuple[str, str], ...]


MCP = StatedFact("T", "2026-12-18T12:17:00Z", (("r1.json", "1" * 64), ("r2.json", "2" * 64)))
A_FACT = StatedFact("A", "2026-12-20T10:00:00Z", (("w3.json", "3" * 64),))
HELD = {"mcp-dated": CV.HELD, "a-read": CV.HELD}


def _stand(*premises: tuple[str, Optional[str]], facts: Optional[dict] = None, status: Optional[dict] = None,
           version: str = POS.DECLARED) -> POS.Standing:
    return POS.stand(premises, facts, HELD if status is None else status, version)


def test_the_declared_version_has_an_entry_and_an_unknown_version_is_refused() -> None:
    """DECLARED is result.json's contract itself (R1429 2): the listed keys are a reading rule, so the two move
    together."""
    from bamboo.querier import contract as CT

    assert POS.DECLARED is CT.CONTRACT == "0.10.9" and POS.listed(POS.DECLARED) is POS.LISTED["0.10.9"]
    with pytest.raises(POS.UnknownVersion):
        POS.listed("0.10.4")


def test_the_listed_keys_are_the_fixed_contracts_t3() -> None:
    """Written from each fixed contract's T3 and checked by hand: v0.10.6 lists mcp-dated as its one premise_facts
    key, beside v0.10.5's three assumed keys."""
    assert POS.LISTED["0.10.6"] == POS.Listed(
        frozenset({"handlers-read", "stream-process", "outside-calls-back-only-handed"}), frozenset({"mcp-dated"}))
    assert POS.LISTED["0.10.5"].facts == frozenset() and POS.LISTED["0.10.3"].assumed == frozenset(
        {"handlers-read", "stream-process"})
    # v0.10.8 (R1541): five more assumed keys, the identity pair and class_of's three; the frame keys stay out
    assert POS.LISTED["0.10.8"] == POS.Listed(
        frozenset({"handlers-read", "stream-process", "outside-calls-back-only-handed", "schema-is-stamped-ddl",
                   "identity-names-one-object", "annotation-holds", "self-is-its-class", "subclasses-in-corpus"}),
        frozenset({"mcp-dated"}))
    # v0.10.9 (R1703): one more assumed key and two more facts; what it names without listing stays out
    new, old = POS.LISTED["0.10.9"], POS.LISTED["0.10.8"]
    assert new == POS.Listed(old.assumed | {"bind-runner-reads-only"},
                             frozenset({"mcp-dated", "archive-as-stamped-ddl", "archive-copies-keep-values"}))
    unlisted = {"cpython311-frame-form", "frame-code-on-disk", "sqlplus-db-is-service-db", "status-log-records-commits",
                "host-clocks-in-step", "level-logged", "rows-written-by-corpus", "store-object-as-typed"}
    assert not (new.assumed | new.facts) & unlisted


def test_0_10_9_lets_the_archive_facts_stand_only_where_the_dump_holds_them() -> None:
    """v0.10.9 T3 (1) and (2): life_of names archive-as-stamped-ddl with the producer's verdict assumed, and the held
    fact of that name decides it, so an END names it once, as the stated fact.  A dump from before the facts are stamped
    (keys v0.45.32) holds none: the assumed verdict then lists nothing and withholds."""
    pairs = (("archive-as-stamped-ddl", CV.CENSUS_ASSUMED), ("bind-runner-reads-only", CV.CENSUS_ASSUMED))
    fact = MCP._replace(as_of="2026-12-22T01:34:55Z")
    got = _stand(*pairs, facts={"archive-as-stamped-ddl": fact}, status={"archive-as-stamped-ddl": CV.HELD})
    assert got.stands and got.assumed == ("bind-runner-reads-only",)
    assert [one["key"] for one in got.facts] == [{"fact": "archive-as-stamped-ddl"}]
    assert _stand(*pairs, facts={"mcp-dated": MCP}).withheld == (("archive-as-stamped-ddl", POS.UNLISTED_ASSUMED),)
    assert _stand(*pairs, facts={"archive-as-stamped-ddl": fact}, version="0.10.8").withheld == (
        ("archive-as-stamped-ddl", POS.UNLISTED_FACT), ("bind-runner-reads-only", POS.UNLISTED_ASSUMED))


def test_0_10_8_lets_a_claim_on_the_identity_keys_stand_and_0_10_6_withholds_it() -> None:
    """3.15.91: a tie resting on identity_unique_answer's two assumed keys stands under 0.10.8 as
    closed-by-assumption; under 0.10.6 the same keys are assumed keys not listed."""
    pairs = (("schema-is-stamped-ddl", CV.CENSUS_ASSUMED), ("identity-names-one-object", CV.CENSUS_ASSUMED))
    assert _stand(*pairs, version="0.10.8") == POS.Standing(
        True, ("schema-is-stamped-ddl", "identity-names-one-object"), (), ())
    assert _stand(*pairs, version="0.10.6").withheld == (
        ("schema-is-stamped-ddl", POS.UNLISTED_ASSUMED), ("identity-names-one-object", POS.UNLISTED_ASSUMED))


def test_holds_stands_and_names_nothing() -> None:
    got = _stand(("module-stores-seen", CV.CENSUS_HOLDS), ("callers-seen", CV.CENSUS_HOLDS))
    assert got == POS.Standing(True, (), (), ())


def test_a_key_never_seen_or_with_no_verdict_withholds() -> None:
    got = _stand(("module-stores-seen", CV.CENSUS_HOLDS), ("instance-stores-seen", None))
    assert not got.stands and got.withheld == (("instance-stores-seen", POS.NO_VERDICT),)


def test_a_listed_assumed_key_is_named_and_an_unlisted_one_withholds() -> None:
    named = _stand(("handlers-read", CV.CENSUS_ASSUMED), ("handlers-read", CV.CENSUS_ASSUMED))
    assert named == POS.Standing(True, ("handlers-read",), (), ())
    old = _stand(("outside-calls-back-only-handed", CV.CENSUS_ASSUMED), version="0.10.3")
    assert not old.stands and old.withheld == (("outside-calls-back-only-handed", POS.UNLISTED_ASSUMED),)


def test_a_broken_key_withholds() -> None:
    got = _stand(("callers-seen", CV.CENSUS_BROKEN))
    assert not got.stands and got.withheld == (("callers-seen", POS.BROKEN),)


def test_a_held_listed_t_fact_stands_and_is_named_from_the_stamp() -> None:
    """T3 (a): the END names mcp-dated with the stamp's source, as_of and answers, covers None for T; the key is read
    by its entry whatever verdict it is handed, and is named once."""
    got = _stand(("mcp-dated", None), ("module-stores-seen", CV.CENSUS_HOLDS), ("mcp-dated", None),
                 facts={"mcp-dated": MCP})
    assert got.stands and got.assumed == () and got.withheld == ()
    assert got.facts == ({"kind": "stated-fact", "key": {"fact": "mcp-dated"}, "source": "T",
                          "as_of": "2026-12-18T12:17:00Z",
                          "answers": [{"name": "r1.json", "sha256": "1" * 64}, {"name": "r2.json", "sha256": "2" * 64}],
                          "covers": None, "asks": []},)


def test_a_fact_not_held_not_listed_or_absent_from_the_dump_withholds() -> None:
    not_held = _stand(("mcp-dated", None), facts={"mcp-dated": MCP}, status={"mcp-dated": "closed"})
    assert not_held.withheld == (("mcp-dated", POS.NOT_HELD),)
    unlisted = _stand(("mcp-dated", None), facts={"mcp-dated": MCP}, version="0.10.5")
    assert unlisted.withheld == (("mcp-dated", POS.UNLISTED_FACT),)
    absent = _stand(("mcp-dated", None), facts=None)  # a dump with no premise_facts: no verdict
    assert absent.withheld == (("mcp-dated", POS.NO_VERDICT),)


def test_an_a_fact_withholds_until_its_coverage_is_read() -> None:
    """3.15.86's A coverage is not built here: a listed, held A key withholds (fail-closed; v0.10.6 lists none)."""
    with_a = POS.Listed(frozenset(), frozenset({"a-read"}))
    POS.LISTED["test-a"] = with_a  # type: ignore[index]
    try:
        got = _stand(("a-read", None), facts={"a-read": A_FACT}, version="test-a")
    finally:
        del POS.LISTED["test-a"]  # type: ignore[attr-defined]
    assert not got.stands and got.withheld == (("a-read", POS.A_NOT_READ),)


def test_every_withholding_key_is_kept_once_in_order() -> None:
    got = _stand(("a", None), ("callers-seen", CV.CENSUS_BROKEN), ("a", None), ("stream-process", CV.CENSUS_ASSUMED))
    assert got.withheld == (("a", POS.NO_VERDICT), ("callers-seen", POS.BROKEN))
    assert got.assumed == ("stream-process",) and not got.stands
