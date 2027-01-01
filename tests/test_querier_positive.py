"""DRIVER's positive list (designs 3.15.81, 3.15.85 and 3.15.91; contract v0.10.10): the listed keys per contract
version and the rule that lets a claim stand, names what it rests on, or withholds it."""

from __future__ import annotations

import datetime
from typing import NamedTuple, Optional

import pytest

from bamboo.codemap.core import view as CV
from bamboo.codemap.panda import view as PV
from bamboo.querier import contract as CT
from bamboo.querier import positive as POS
from bamboo.querier import stayed


class StatedFact(NamedTuple):
    """The shape of the map's core.view StatedFact (source, as_of, answers, since)."""

    source: str
    as_of: str
    answers: tuple[tuple[str, str], ...]
    since: Optional[str] = None


MCP = StatedFact("T", "2026-12-18T12:17:00Z", (("r1.json", "1" * 64), ("r2.json", "2" * 64)))
A_FACT = StatedFact("A", "2026-12-20T10:00:00Z", (("w3.json", "3" * 64),))
HELD = {"mcp-dated": CV.HELD, "a-read": CV.HELD}


#: the keys the map gives the three closing rules v0.10.15 lists
CLOSING = [str(CV.premise_key(rule)) for rule in (
    "outside_returns_outside", "runner_runs_only_sql", "driver_talks_only_to_db")]


def _stand(*premises: tuple[str, Optional[str]], facts: Optional[dict] = None, status: Optional[dict] = None,
           version: str = POS.DECLARED, read_from: Optional[dict] = None) -> POS.Standing:
    return POS.stand(premises, facts, HELD if status is None else status, version, read_from=read_from)


def test_the_declared_version_has_an_entry_and_an_unknown_version_is_refused() -> None:
    """DECLARED is result.json's contract itself (R1429 2): the listed keys are a reading rule, so the two move
    together."""
    assert POS.DECLARED is CT.CONTRACT == "0.10.22" and POS.listed(POS.DECLARED) is POS.LISTED["0.10.22"]
    # v0.10.21 and v0.10.22 add a form of answer and no key; v0.10.20 was never declared
    assert POS.LISTED["0.10.22"] == POS.LISTED["0.10.21"] == POS.LISTED["0.10.19"] and "0.10.20" not in POS.LISTED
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
    # v0.10.10 (R1744): three more assumed keys, and the four facts about log lines from their start on
    newest = POS.LISTED["0.10.10"]
    log_facts = {"log-times-utc", "log-level-debug", "logging-set-by-code-only", "log-dir-no-links"}
    assert newest.assumed == new.assumed | {"rows-written-by-corpus", "store-object-as-typed", "host-clocks-in-step"}
    assert newest.facts == new.facts | log_facts and set(newest.starts) == log_facts
    assert set(newest.starts.values()) == {datetime.datetime(2026, 9, 28)}
    assert not (newest.assumed | newest.facts) & {
        "cpython311-frame-form", "frame-code-on-disk", "handler-settings-read", "sqlplus-db-is-service-db",
        "status-log-records-commits"}  # fmt: skip
    assert {version for version, one in POS.LISTED.items() if one.starts} == {
        "0.10.10", "0.10.11", "0.10.12", "0.10.13", "0.10.14", "0.10.15", "0.10.16", "0.10.17",
        "0.10.18", "0.10.19", "0.10.21", "0.10.22"}  # fmt: skip
    # v0.10.11 (R1753): the status log's key, and a start for it and for the archive facts
    last, log = POS.LISTED["0.10.11"], "status-log-records-commits"
    assert (last.assumed, last.facts) == (newest.assumed | {log}, newest.facts)
    archive = dict.fromkeys(("archive-as-stamped-ddl", "archive-copies-keep-values"), datetime.datetime(2026, 4, 30))
    assert last.starts == {**newest.starts, **archive, log: datetime.datetime(2026, 11, 12, 20, 20)}
    # v0.10.12 (R1852) and v0.10.13 (R1890): one more assumed key each, with no start; every other as it was
    filled, rows = POS.LISTED["0.10.12"], POS.LISTED["0.10.13"]
    assert filled == POS.Listed(last.assumed | {PV.FILLED_STAYS}, last.facts, last.starts)
    assert rows == POS.Listed(filled.assumed | {stayed.HISTORY_ROWS}, filled.facts, filled.starts)
    # v0.10.14: a key's text is narrowed, and none is added or taken
    assert POS.LISTED["0.10.14"] == rows
    # v0.10.15: three closing rules, each by the key the map gives it
    assert CLOSING == ["outside-returns-outside", "runner-runs-only-sql", "driver-talks-only-to-db"]
    closed = POS.LISTED["0.10.15"]
    assert closed == POS.Listed(rows.assumed | set(CLOSING), rows.facts, rows.starts)
    # v0.10.16: the querier's own four, the two on the log files from a day on; no other key or start moves
    own = {"log-lines-not-lost", "log-machines-listed", "row-ids-as-digits", "one-run-a-connection"}
    files = dict.fromkeys(("log-lines-not-lost", "log-machines-listed"), datetime.datetime(2026, 12, 14))
    owned = POS.LISTED["0.10.16"]
    assert owned == POS.Listed(closed.assumed | own, closed.facts, {**closed.starts, **files})
    # v0.10.17: the order of a file's lines, from the same day on; no other key or start moves
    order = "log-lines-in-order"
    ordered = POS.LISTED["0.10.17"]
    assert ordered == POS.Listed(owned.assumed | {order}, owned.facts, {
        **owned.starts, order: datetime.datetime(2026, 12, 14)})  # fmt: skip
    # v0.10.18: a write that raised, with no start; no other key and no start moves
    raised = POS.LISTED["0.10.18"]
    assert raised == POS.Listed(ordered.assumed | {"failed-statement-changes-nothing"}, ordered.facts, ordered.starts)
    # v0.10.19: the recording of a job's status, from the time its words name on; no other key or start moves
    switch = "job-status-recording-on"
    assert POS.LISTED["0.10.19"] == POS.Listed(raised.assumed | {switch}, raised.facts, {
        **raised.starts, switch: datetime.datetime(2026, 12, 23)})  # fmt: skip
    assert PV.FILLED_STAYS == "filled-part-stays-in-place" and stayed.HISTORY_ROWS == "history-rows-written-by-corpus"


@pytest.mark.parametrize(("key", "last"), [(PV.FILLED_STAYS, "0.10.11"), (stayed.HISTORY_ROWS, "0.10.12"),
                                          *((key, "0.10.14") for key in CLOSING)])  # fmt: skip
def test_a_version_lets_a_claim_on_the_key_it_lists_stand_and_the_one_before_withholds_it(key: str, last: str) -> None:
    """v0.10.12 (1) and (3), v0.10.13, v0.10.15: named as any assumed key; the version before withholds the whole claim."""
    pair = (key, CV.CENSUS_ASSUMED)
    assert _stand(pair) == POS.Standing(True, (key,), (), ())
    before = _stand(pair, version=last)
    assert before.withheld == ((key, POS.UNLISTED_ASSUMED),)
    found = POS.stop("WRITES", (), before.withheld)
    assert found is not None and found["stop"]["form"] == CT.PREMISE_NOT_LISTED


def test_0_10_9_lets_the_archive_facts_stand_only_where_the_dump_holds_them() -> None:
    """v0.10.9 T3 (1) and (2): life_of names archive-as-stamped-ddl with the producer's verdict assumed, and the held
    fact of that name decides it, so an END names it once, as the stated fact.  A dump from before the facts are stamped
    (keys v0.45.32) holds none, and the listed fact is then not held, whatever verdict it is handed (R1704 1)."""
    pairs = (("archive-as-stamped-ddl", CV.CENSUS_ASSUMED), ("bind-runner-reads-only", CV.CENSUS_ASSUMED))
    fact = MCP._replace(as_of="2026-12-22T01:34:55Z")
    got = _stand(*pairs, facts={"archive-as-stamped-ddl": fact}, status={"archive-as-stamped-ddl": CV.HELD},
                 read_from={"archive-as-stamped-ddl": datetime.datetime(2026, 4, 30)})  # its start, from v0.10.11 on
    assert got.stands and got.assumed == ("bind-runner-reads-only",)
    assert [one["key"] for one in got.facts] == [{"fact": "archive-as-stamped-ddl"}]
    assert _stand(*pairs, facts={"mcp-dated": MCP}).withheld == (("archive-as-stamped-ddl", POS.NOT_HELD),)
    assert _stand(*pairs, facts={"archive-as-stamped-ddl": fact}, status={"archive-as-stamped-ddl": CV.HELD},
                  version="0.10.8").withheld == (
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
    absent = _stand(("mcp-dated", None), facts=None)  # a dump with no premise_facts: a listed fact it does not hold
    assert absent.withheld == (("mcp-dated", POS.NOT_HELD),)


def test_the_list_a_key_stands_in_is_read_before_its_verdict() -> None:
    """v0.10.10 (2), every line of it: a key by its list, its verdict and what the dump holds, and the form it gives."""
    T, held, moved = MCP, {"k": CV.HELD}, {"k": "closed"}
    lists = {"fact": POS.Listed(frozenset(), frozenset({"k"})), "assumed": POS.Listed(frozenset({"k"})),
             "none": POS.Listed(frozenset())}  # fmt: skip
    rows: list[tuple[str, Optional[str], Optional[dict], dict, Optional[str]]] = [
        ("fact", None, {"k": T}, held, None),
        ("fact", CV.CENSUS_ASSUMED, {"k": T}, held, None),
        ("fact", CV.CENSUS_ASSUMED, {"k": T}, moved, CT.PREMISE_NOT_HELD),
        ("fact", CV.CENSUS_ASSUMED, {}, held, CT.PREMISE_NOT_HELD),
        ("fact", CV.CENSUS_HOLDS, None, held, CT.PREMISE_NOT_HELD),
        ("assumed", CV.CENSUS_ASSUMED, None, {}, None),
        ("assumed", CV.CENSUS_HOLDS, None, {}, None),
        ("assumed", CV.CENSUS_BROKEN, None, {}, CT.PREMISE_NOT_HELD),
        ("assumed", None, None, {}, CT.PREMISE_NOT_HELD),
        ("none", CV.CENSUS_HOLDS, None, {}, None),
        ("none", CV.CENSUS_ASSUMED, None, {}, CT.PREMISE_NOT_LISTED),
        ("none", None, {"k": T}, held, CT.PREMISE_NOT_LISTED),
        ("none", CV.CENSUS_HOLDS, {"k": T}, held, CT.PREMISE_NOT_LISTED),  # a producer's word does not settle a fact
        ("none", CV.CENSUS_HOLDS, {"k": T}, moved, CT.PREMISE_NOT_HELD),
        ("assumed", CV.CENSUS_ASSUMED, {"k": T}, held, CT.PREMISE_NOT_LISTED),
        ("none", None, {"k": T}, moved, CT.PREMISE_NOT_HELD),  # its pin moved: listing it would lift nothing
        ("none", CV.CENSUS_ASSUMED, {"k": T}, moved, CT.PREMISE_NOT_HELD),
        ("none", CV.CENSUS_BROKEN, None, {}, CT.PREMISE_NOT_HELD),
        ("none", None, None, {}, CT.PREMISE_NOT_HELD),
    ]
    for name, verdict, facts, status, form in rows:
        POS.LISTED["test"] = lists[name]  # type: ignore[index]
        try:
            got = _stand(("k", verdict), facts=facts, status=status, version="test")
        finally:
            del POS.LISTED["test"]  # type: ignore[attr-defined]
        stopped = POS.stop("ROWS", (), got.withheld)
        assert got.stands == (form is None), (name, verdict, facts, status)
        assert (stopped and stopped["stop"]["form"]) == form, (name, verdict, facts, status)


def test_a_fact_listed_with_a_start_covers_what_is_read_from_it_on() -> None:
    """v0.10.10 (5): the time compared is the log time the claim reads, and one not given withholds."""
    key, start = "log-times-utc", datetime.datetime(2026, 9, 28)

    def got(read_from: Optional[dict]) -> POS.Standing:
        return _stand((key, None), facts={key: MCP}, status={key: CV.HELD}, read_from=read_from)

    assert got({key: start}).stands and [one["covers"] for one in got({key: start}).facts] == [None]
    early = got({key: start - datetime.timedelta(seconds=1)})
    assert early == POS.Standing(False, (), (), ((key, POS.BEFORE_START),))
    assert got(None).withheld == got({"log-level-debug": start}).withheld == ((key, POS.NO_WINDOW),)
    for one in (got(None), got({key: datetime.datetime(2026, 9, 1)})):
        found = POS.stop("RAN", (), one.withheld)
        assert found is not None and found["stop"]["form"] == CT.PREMISE_NOT_HELD


@pytest.mark.parametrize(("key", "since", "start"), [
    ("log-times-utc", None, datetime.datetime(2026, 9, 28)),  # a dump that says nothing of a start
    ("log-times-utc", "", datetime.datetime(2026, 9, 28)),  # an answer that names none
    ("log-times-utc", "2026-09-01T00:00:00Z", datetime.datetime(2026, 9, 28)),
    ("log-times-utc", "2026-09-28T00:00:00Z", datetime.datetime(2026, 9, 28)),
    ("log-times-utc", "2026-12-14T00:00:00Z", datetime.datetime(2026, 12, 14)),  # pin b's
    ("mcp-dated", "2026-12-14T00:00:00Z", datetime.datetime(2026, 12, 14)),  # one listed with no start
    ("mcp-dated", "", None), ("mcp-dated", None, None)])  # fmt: skip
def test_a_fact_starts_at_the_later_of_the_listed_start_and_of_the_one_its_answers_name(
        key: str, since: Optional[str], start: Optional[datetime.datetime]) -> None:  # fmt: skip
    """v0.10.17 (3): what an answer says of a pin's code holds from when that code runs."""
    def got(read: Optional[datetime.datetime], held: str = CV.HELD) -> POS.Standing:
        return _stand((key, None), facts={key: MCP._replace(since=since)}, status={key: held},
                      read_from=None if read is None else {key: read})  # fmt: skip

    if start is None:
        assert got(None).stands and got(datetime.datetime(2000, 1, 1)).stands
        return
    assert got(start).stands and [one["key"] for one in got(start).facts] == [{"fact": key}]
    assert got(start - datetime.timedelta(seconds=1)).withheld == ((key, POS.BEFORE_START),)
    assert got(None).withheld == ((key, POS.NO_WINDOW),)
    assert got(start, "not-held").withheld == ((key, POS.NOT_HELD),)


def test_an_assumed_key_listed_with_a_start_is_named_only_for_what_is_read_from_it_on() -> None:
    """v0.10.11 (1): the time is the history's, from the row before the one that begins the stay (stays.Beginning)."""
    key, start = "status-log-records-commits", datetime.datetime(2026, 11, 12, 20, 20)

    def got(read_from: Optional[dict], verdict: Optional[str] = CV.CENSUS_ASSUMED, version: str = "0.10.11"
            ) -> POS.Standing:  # fmt: skip
        return _stand((key, verdict), read_from=read_from, version=version)

    assert got({key: start}) == POS.Standing(True, (key,), (), ())
    early = got({key: start - datetime.timedelta(seconds=1)})
    assert early == POS.Standing(False, (), (), ((key, POS.BEFORE_START),))
    assert got(None).withheld == ((key, POS.NO_WINDOW),)
    assert got({key: start}, None).withheld == ((key, POS.NO_VERDICT),)
    # the start is the key's, not the verdict's: a "holds" no census gives does not pass it (R1758)
    before = {key: start - datetime.timedelta(seconds=1)}
    assert got({key: start}, CV.CENSUS_HOLDS) == POS.Standing(True, (), (), ())
    assert got(before, CV.CENSUS_HOLDS).withheld == ((key, POS.BEFORE_START),)
    assert got(None, CV.CENSUS_HOLDS).withheld == ((key, POS.NO_WINDOW),)
    assert got(before, CV.CENSUS_BROKEN).withheld == ((key, POS.BROKEN),)
    assert got({key: start}, version="0.10.10").withheld == ((key, POS.UNLISTED_ASSUMED),)


def test_the_stop_takes_the_first_form_and_name_and_keeps_every_cause() -> None:
    withheld = (("rows-kept", POS.UNLISTED_ASSUMED), ("b-key", POS.BROKEN), ("no-walked-past-sql", POS.NO_VERDICT),
                ("a-key", POS.NO_VERDICT), ("plugin-interface", POS.UNLISTED_ASSUMED))  # fmt: skip
    got = POS.stop("RAN", ("no-walked-past-sql", "open-sql-write"), withheld, asks=("f" * 32,))
    assert got == {
        "asks": ["f" * 32], "stop": {"part": "WRITES", "form": "writers-open", "reason": "open-sql-write"},
        "causes": [{"form": "writers-open", "names": ["open-sql-write", "no-walked-past-sql"]},
                   {"form": "premise-not-held", "names": ["a-key", "b-key"]},
                   {"form": "premise-not-listed", "names": ["rows-kept"]}]}  # fmt: skip
    CT.check_causes({"steps": [{"unknown": got}, {"unknown": None}]})
    less = POS.stop("RAN", (), withheld[:2])
    assert less is not None and less["stop"] == {"part": "RAN", "form": "premise-not-held", "reason": "b-key"}
    CT.check_causes({"steps": [{"unknown": less}]})
    assert POS.stop("RAN", (), ()) is None


def test_a_cause_outside_the_closed_list_is_a_contract_error() -> None:
    """v0.10.10 (6): it writes no result, and is folded into no other name, whatever else applies.  The names before
    keys v0.45.32 are such causes: a dump before it gives no writers answer under this contract."""
    for name in ("sql-not-read", "walked-past-sql"):
        with pytest.raises(CT.UnknownCause, match=name):
            POS.stop("WRITES", ("open-sql-write", name), (("a-key", POS.BROKEN),))
    with pytest.raises(ValueError, match="list of writers is whole"):
        POS.stop("WRITES", (), (("no-walked-past-sql", POS.BROKEN),))
    for part in ("INTAKE", "PLACE", "ASK", "ANSWER", "DRIVER"):
        with pytest.raises(ValueError, match=part):
            POS.stop(part, (), (("a-key", POS.BROKEN),))
        assert POS.stop(part, ("open-store",), ()) is not None  # writers-open is WRITES' wherever the list is read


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
