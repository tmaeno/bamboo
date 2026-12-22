"""The persisted_by wiring (panda/persisted.py, panda/columnmethods.py, panda/writes.py; spec 11.1 Write.persisted_by /
persisted_open v0.45.12; the auditor's R1066 / R1088 / R1089, the querier's 3e1d7bd5): each attribute store's record
-- one entry per statement with its own hops, value and may -- over the real views; a construction's first __init__
along the MRO, a store's own hooks and a bulk put the census changed read before a store is called empty or found."""

from __future__ import annotations

import ast
import dataclasses
from types import SimpleNamespace

import pytest

from bamboo.codemap.core.keys import (
    AttributeKey,
    Corpus,
    DefKey,
    Module,
    OutsideType,
    SiteKey,
    Span,
)
from bamboo.codemap.panda import columnmethods as CM
from bamboo.codemap.panda import persisted as P
from bamboo.codemap.panda import speccolumns as SC
from bamboo.codemap.panda import writes as W
from bamboo.codemap.sql import keys as K

_SOURCE = """\
REG = []
SQL_INSERT = "INSERT INTO jobsActive4 (VO) VALUES (:VO)"


class JobSpec:
    def valuesMap(self, useSeq=False, onlyChanged=False):
        return {}

    def set_late(self):
        self.VO = "c"  # callee after the flush


class Other:
    def valuesMap(self, useSeq=False, onlyChanged=False):
        return {}


class Registers(Other):
    def __init__(self):
        REG.append(self)


class SubRegisters(Registers):
    pass


class Quiet(Other):
    def __init__(self):
        self.count = 0


class SubQuiet(Quiet):
    pass


class Hooked(Other):
    def __setattr__(self, name, value):
        REG.append(self)
        object.__setattr__(self, name, value)


class Prop(Other):
    @property
    def status(self):
        return self._status

    @status.setter
    def status(self, value):
        REG.append(self)
        self._status = value


class Plain(Other):
    status = None


class Proxy:
    def two_ways(self, extracted_sqls):
        job = JobSpec()
        job.VO = "a"  # two ways
        varMap = job.valuesMap()
        self.cur.execute(SQL_INSERT, varMap)
        extracted_sqls["job"] = {"sql": SQL_INSERT, "vars": [job.valuesMap(useSeq=False)]}

    def after_put(self, extracted_sqls):
        job = JobSpec()
        extracted_sqls["job"] = {"sql": SQL_INSERT, "vars": [job.valuesMap(useSeq=False)]}
        job.VO = "late"  # after the put

    def made(self):
        job = JobSpec()
        job.VO = "e"  # made, empty

    def inherited(self):
        job = SubRegisters()
        job.VO = "i"  # inherited init

    def own(self):
        job = Registers()
        job.VO = "o"  # own init

    def quiet(self):
        job = SubQuiet()
        job.VO = "q"  # quiet init

    def hooked(self):
        job = Hooked()
        job.VO = "h"  # hooked

    def prop(self):
        job = Prop()
        job.status = "p"  # property

    def plain(self):
        job = Plain()
        job.status = "p"  # plain value

    def logged(self, log):
        job = JobSpec()
        job.VO = "v"  # logged
        log.debug(job.VO)

    def flush_then_call(self):
        job = JobSpec()
        varMap = job.valuesMap()
        self.cur.execute(SQL_INSERT, varMap)
        job.set_late()

    def give(self):
        job = JobSpec()
        job.VO = "g"  # returned
        return job

    def boxed(self):
        job = JobSpec()
        job.VO = "b"  # boxed
        return [job]

    def cycle_one(self):
        job = JobSpec()
        job.VO = "1"  # cycle one
        again(job)

    def cycle_two(self):
        job = JobSpec()
        job.VO = "2"  # cycle two
        again(job)


def again(job):
    again(job)
"""
#: The class each marked store's receiver is of (the Write's attribute owner).
_OWNERS = {"inherited init": "SubRegisters", "own init": "Registers", "quiet init": "SubQuiet", "hooked": "Hooked",
           "property": "Prop", "plain value": "Plain"}  # fmt: skip
#: The two hand-ins the fixture leaves out by default, as the plugin hands them where nothing changes: no put the
#: census changed, and a consumer reading every logger-named call as logging (the name alone).
_WIRED = {"changed_puts": {}, "consumer": lambda module, call: None}


@pytest.fixture(scope="module")
def wired(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    from bamboo.codemap.core import calls as calls_mod
    from bamboo.codemap.core import view
    from bamboo.codemap.core.callsites import Builder
    from bamboo.codemap.core.corpus import span_of
    from bamboo.codemap.panda.renderedtexts import classes_by_name
    from tests.codemap_roots import FIXTURE, fixture_roots

    root = tmp_path_factory.mktemp("wiring") / "pkg"
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(_SOURCE)
    module = Module(FIXTURE, "pkg/m.py")
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": root}), {}))
    sites = view.Sites(Builder(calls, calls.index).build(), calls.index, unheld={})
    flow = view.FlowView(calls.index)
    tree = calls.index.trees[module]
    sql, runs, puts = [], [], {}
    for func in ast.walk(tree):
        if not isinstance(func, ast.FunctionDef):
            continue
        for node in ast.walk(func):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "execute":
                site = SiteKey(span_of(module, node), "call")
                runs.append(SimpleNamespace(site=site, complete=True))
                sql.append(SimpleNamespace(statement=K.StatementKey(site, "1" * 32), site=site, kind="insert",
                                           value=SimpleNamespace(bind=":VO"), role=None,
                                           columns=(SimpleNamespace(column="vo"),),
                                           table=SimpleNamespace(name="jobsactive4")))  # fmt: skip
            if isinstance(node, ast.Dict) and any(getattr(one, "value", None) == "vars" for one in node.keys):
                site = SiteKey(span_of(module, node), "call")  # the deferred run stands at its put (DeferredCall)
                sql.append(SimpleNamespace(statement=K.StatementKey(site, "2" * 32), site=site, kind="insert"))
                puts[func.name] = site
    lines = _SOURCE.splitlines()
    stores = {}
    for func in ast.walk(tree):
        if not isinstance(func, ast.FunctionDef):
            continue
        for stmt in ast.walk(func):
            if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Attribute) and \
                    "  # " in lines[stmt.lineno - 1]:  # fmt: skip
                mark = lines[stmt.lineno - 1].rsplit("# ", 1)[-1]
                held = next((c.name for c in tree.body if isinstance(c, ast.ClassDef) and func in c.body), None)
                scope = DefKey(module, f"{held}.{func.name}" if held else func.name)
                owner = DefKey(module, _OWNERS.get(mark, "JobSpec"))
                stores[mark] = W.Write(span_of(module, stmt), scope, AttributeKey(owner, stmt.targets[0].attr), None,
                                       "assign", W.WriteValue("literal"))  # fmt: skip
    trees = calls.index.trees
    columns = CM.ColumnMethods(flow.node_of, trees.get, classes_by_name(trees), lambda _site: [], trees=trees)

    def make(hooks: bool = True, **given):  # type: ignore[no-untyped-def]
        if hooks:
            given.setdefault("store_plain", lambda owner, attr: columns.store_plain(owner, attr))
            given.setdefault("construction", lambda cls: columns.construction(cls))
        given.setdefault("callers_of", sites.callers_of)
        return P.Persisted(flow, sites.calls_from, sql, statement_runs=runs,
                           tables_of=lambda owner, attr: ["jobsactive4"], **given)  # fmt: skip

    return SimpleNamespace(make=make, stores=stores, puts=puts, module=module, columns=columns, lines=lines)


def test_a_store_s_entries_are_one_per_statement_with_their_own_hops_and_its_record_form(wired) -> None:  # type: ignore
    outcome, reached = wired.make().of(wired.stores["two ways"])
    assert outcome == P.FOUND
    by, causes = P.record(reached)
    assert causes == ()
    assert sorted(one.hops for one in by) == [("bulk-put",), ("in-function",)]  # each statement its own way (R1088)
    # no values-map read in the fixture: the value is unknown, and a flush whose carrying is not decided is kept on
    # doubt (may, 1b) -- the bulk put's useSeq=False as well
    assert all(one.kind == P.UNKNOWN and one.transforms == () for one in by)
    assert {one.may for one in by} == {True}
    shown = W.write_json(dataclasses.replace(wired.stores["two ways"], persisted_by=by, persisted_open=causes))
    entry = shown["persisted_by"][0]
    assert set(entry) == {"statement", "hops", "value", "may"} and set(entry["value"]) == {"kind", "transforms"}
    assert shown["persisted_open"] == []


def test_no_entry_after_the_capture_point(wired) -> None:  # type: ignore[no-untyped-def]
    # the querier's condition for dropping v0.45's caller (3e1d7bd5, R1088 1 (a)): a store after the put's snapshot,
    # or a callee's self-store called after the caller's flush, reaches no statement
    for mark in ("after the put", "callee after the flush"):
        _outcome, reached = wired.make().of(wired.stores[mark])
        assert reached.statements == set(), mark


@pytest.mark.parametrize(
    ("mark", "cause"),
    [
        # R1089 1 (G-a): a construction runs the first __init__ along the MRO; one letting the object out shares it
        ("inherited init", P.SHARED),
        ("own init", P.SHARED),
        # R1089 2 (G-b, G-c): a store runs a __setattr__ or a property's setter not read
        ("hooked", "the store may run code beside setting it (a __setattr__ not read in Hooked)"),
        ("property", "the store may run code beside setting it (status bound in Prop by a form that may run code on a "
                     "store)"),
    ],
)
def test_a_construction_or_a_store_letting_the_object_out_is_never_empty(wired, mark, cause) -> None:  # type: ignore
    outcome, reached = wired.make().of(wired.stores[mark])
    assert outcome == P.OPEN and cause in reached.causes
    before, _reached = wired.make(hooks=False).of(wired.stores[mark])
    assert before == P.EMPTY  # 89cb3349's reading: the gap


@pytest.mark.parametrize("mark", ["made, empty", "quiet init", "plain value"])
def test_a_quiet_construction_and_a_plain_store_stay_empty(wired, mark) -> None:  # type: ignore[no-untyped-def]
    assert wired.make().of(wired.stores[mark])[0] == P.EMPTY


@pytest.mark.parametrize("why", ["rewritten before the run at runner:9", "possibly changed before the run at runner:9",
                                 "(c) the put function two_ways is referenced other than by a call"])
def test_a_bulk_put_the_census_changed_reads_unknown_with_its_cause(wired, why) -> None:  # type: ignore
    # R1088 2.5: the rule keys on the census's rewritten (both stop texts) and opened puts
    changed = {wired.puts["two_ways"]: why}
    outcome, reached = wired.make(changed_puts=changed).of(wired.stores["two ways"])
    assert outcome == P.FOUND_OPEN
    assert f"the put rewritten or opened before its run ({why})" in reached.causes
    (name, at), = reached.opens  # deferred-put, at the put's valuesMap call
    assert name == P.CAUSE_DEFERRED_PUT and wired.lines[at.line - 1][at.col:].startswith("job.valuesMap(useSeq=False)")
    bulk = [one for one in reached.statements if one.text == "2" * 32]
    assert bulk and all(reached.values[one] == (P.UNKNOWN, ()) for one in bulk)


def test_with_persisted_writes_every_attribute_store_and_states_why_where_it_reads_none(wired) -> None:  # type: ignore
    found = wired.stores["two ways"]
    fill = dataclasses.replace(wired.stores["made, empty"], role="fill")
    nameless = dataclasses.replace(wired.stores["made, empty"], attribute=None, name=None)
    sql = dataclasses.replace(found, statement=K.StatementKey(found.site if isinstance(found.site, SiteKey) else
                                                              SiteKey(found.site, "call"), "3" * 32))  # fmt: skip
    out, counts = P.with_persisted([found, fill, nameless, sql], wired.make(**_WIRED))
    assert counts == {P.FOUND: 1, "no attribute": 1, "not a writer": 1}
    assert len(out[0].persisted_by) == 2 and out[0].persisted_open == ()
    # outside the population: a closed name at the store (R1096 2, R1101 / R1102), never an empty persisted_open
    assert out[1].persisted_open == ({"cause": P.CAUSE_ROLE_UNREAD, "at": fill.site},) and out[1].persisted_by == ()
    assert out[2].persisted_open == ({"cause": P.CAUSE_WALK_STOPPED, "at": nameless.site},)
    assert out[3] is sql  # an SQL Write is its own flush


@pytest.mark.parametrize("lacking", ["callers_of", "store_plain", "construction", "changed_puts", "consumer"])
def test_with_persisted_refuses_a_persisted_without_a_hand_in_the_wiring_needs(wired, lacking) -> None:  # type: ignore
    # R1095: built without one, a Persisted reads a self store, or a shape R1089 / R1093 / R1088 2.5 opens, closer than
    # the wiring does -- the path that writes persisted_by refuses it; an empty changed_puts is a hand-in, not a lack
    persisted = wired.make(**{**_WIRED, lacking: None})
    assert persisted.missing == (lacking,)
    with pytest.raises(ValueError, match=lacking):
        P.with_persisted([wired.stores["two ways"]], persisted)
    assert wired.make(**_WIRED).missing == ()


def test_every_open_is_a_closed_name_at_a_span_and_goes_with_its_reading(wired) -> None:  # type: ignore
    # spec v0.45.12 PersistedOpen (R1096 - R1102): each cause a closed name with the Span it opens at; the reading
    # beside it is the build log's, and the one never comes without the other
    for mark, store in wired.stores.items():
        _outcome, reached = wired.make(**_WIRED).of(store)
        assert bool(reached.causes) == bool(reached.opens), mark
        assert all(name in P.CAUSE_NAMES and isinstance(at, Span) for name, at in reached.opens), mark


@pytest.mark.parametrize(
    ("mark", "name", "starts"),
    [
        ("returned", P.CAUSE_ESCAPE, "return job"),  # the use: the Return
        ("boxed", P.CAUSE_CONTAINER, "[job]"),  # the use: the display
        ("hooked", P.CAUSE_UNRESOLVED_CALL, 'job.VO = "h"'),  # the store's own unread __setattr__: the store
        ("own init", P.CAUSE_SHARED, 'job.VO = "o"'),  # the store's object, made by a construction that lets it out
    ],
)
def test_each_cause_opens_at_its_own_place(wired, mark, name, starts) -> None:  # type: ignore[no-untyped-def]
    _outcome, reached = wired.make(**_WIRED).of(wired.stores[mark])
    (got, at), = reached.opens
    assert got == name and wired.lines[at.line - 1][at.col:].startswith(starts)


def test_a_memoised_summary_s_cycle_is_at_the_summarised_def_for_every_store(wired) -> None:  # type: ignore
    # R1100 (1): a cut inside a summary is at the def it summarises -- the summary is shared by every store reaching
    # it, so the second store reads the same place, never the first store's
    persisted = wired.make(**_WIRED)
    cuts = [{at for name, at in persisted.of(wired.stores[mark])[1].opens if name == P.CAUSE_WALK_STOPPED}
            for mark in ("cycle one", "cycle two")]  # fmt: skip
    assert cuts[0] == cuts[1] and len(cuts[0]) == 1
    (at,) = cuts[0]
    assert wired.lines[at.line - 1].startswith("def again(job):")


def test_persisted_open_s_json_is_the_v0_45_12_form(wired) -> None:  # type: ignore[no-untyped-def]
    # spec v0.45.12 PersistedOpen, from its text: cause not-read-yet or one of the ten names; `at` a Span, required
    # for every cause but not-read-yet, which has none; nothing else
    fill = dataclasses.replace(wired.stores["made, empty"], role="fill")
    out, _counts = P.with_persisted([wired.stores["returned"], wired.stores["hooked"], fill], wired.make(**_WIRED))
    entries = [one for write in out for one in W.write_json(write)["persisted_open"]]
    entries += W.write_json(wired.stores["made, empty"])["persisted_open"]  # not wired: before the wiring's mark
    assert {one["cause"] for one in entries} == {P.CAUSE_ESCAPE, P.CAUSE_UNRESOLVED_CALL, P.CAUSE_ROLE_UNREAD,
                                                 W.NOT_READ_YET}  # fmt: skip
    for one in entries:
        assert one["cause"] in (W.NOT_READ_YET, *P.CAUSE_NAMES)
        if one["cause"] == W.NOT_READ_YET:
            assert set(one) == {"cause"}
        else:
            assert set(one) == {"cause", "at"} and set(one["at"]) == {"module", "line", "col", "end_line", "end_col"}


def test_construction_and_store_plain_read_the_class_set(wired) -> None:  # type: ignore[no-untyped-def]
    columns, module = wired.columns, wired.module
    init, why = columns.construction(DefKey(module, "SubRegisters"))
    assert init == DefKey(module, "Registers.__init__") and why is None  # the first __init__ along the MRO
    assert columns.construction(DefKey(module, "JobSpec")) == (None, None)  # object's: runs nothing
    assert columns.store_plain(DefKey(module, "Plain"), "status") is None
    assert columns.store_plain(DefKey(module, "JobSpec"), "VO") is None
    assert "Prop" in (columns.store_plain(DefKey(module, "Prop"), "status") or "")
    assert "Hooked" in (columns.store_plain(DefKey(module, "Hooked"), "VO") or "")


def test_family_tables_adds_a_side_table_for_an_overridden_attribute_only() -> None:
    module = Module(Corpus("panda", "panda-server"), "pkg/spec.py")
    job, pickled = DefKey(module, "JobSpec"), DefKey(module, "PickleJobSpec")

    def at(name: str, table: str, role: str) -> SC.SpecColumn:
        return SC.SpecColumn(AttributeKey(job, name), K.ColumnKey(K.TableKey(table), name.lower()), role)

    columns = SC.SpecColumns([
        *(at(name, "jobsactive4", SC.ROW) for name in ("PandaID", "VO", "jobParameters")),
        at("jobParameters", "jobparamstable", SC.SIDE), at("PandaID", "jobparamstable", SC.KEY),
    ])  # fmt: skip
    tables_of = P.family_tables(lambda owner: ([owner], []), lambda one: [one, job], columns)
    assert tables_of(job, "jobParameters") == ["jobparamstable", "jobsactive4"]
    assert tables_of(job, "VO") == tables_of(job, "PandaID") == ["jobsactive4"]  # a key column holds no attribute
    assert tables_of(pickled, "VO") == ["jobsactive4"]  # a class below reaches the rows of its base
    assert tables_of(OutsideType("logging.Logger"), "VO") == []

def test_a_logger_named_call_consumes_only_where_the_consumer_hand_in_says_it_logs(wired) -> None:  # type: ignore
    # R1093 1: without the hand-in the name alone ends the read-back (made here, so empty); with one that does not read
    # the receiver as a logger, the read-back is unknown -- the store opens
    assert wired.make().of(wired.stores["logged"])[0] == P.EMPTY
    assert wired.make(consumer=lambda module, call: None).of(wired.stores["logged"])[0] == P.EMPTY
    outcome, reached = wired.make(consumer=lambda module, call: "a LogWrapper logger").of(wired.stores["logged"])
    assert outcome == P.OPEN and P.READ_BACK in reached.causes
    (name, at), = reached.opens  # read-back, at the call its end is not read past
    assert name == P.CAUSE_READ_BACK and wired.lines[at.line - 1][at.col:].startswith("log.debug(job.VO)")
    assert any("handed to debug on a LogWrapper logger" in end[2] for end in reached.ends)


def test_logger_consumers_reads_the_receiver_s_type_then_the_logger_census() -> None:
    from bamboo.codemap.core import expr as E
    from bamboo.codemap.core.keys import Corpus, OutsideType, Span
    from bamboo.codemap.core.types_mypy import Unknown
    from bamboo.codemap.panda import loggerbuild as LB

    module = Module(Corpus("panda", "panda-server"), "pkg/m.py")
    call = ast.parse("log.debug(x)").body[0].value  # type: ignore[attr-defined]
    maker_site = SiteKey(Span(module, 9, 0, 9, 10), "call")
    makers = {"stdlib": E.Call(E.Attribute(E.Name("logging"), "getLogger"), (), ()),
              "panda": E.Call(E.Attribute(E.Call(E.Name("PandaLogger"), (), ()), "getLogger"), (), ()),
              "wrapper": E.Call(E.Name("LogWrapper"), (), ())}  # fmt: skip

    def consumers(typed, reached, maker):  # type: ignore[no-untyped-def]
        walk = SimpleNamespace(of=lambda span: reached)
        flow = SimpleNamespace(expr_of=lambda span: makers[maker])
        return LB.LoggerConsumers(walk, flow, lambda span: typed)  # type: ignore[arg-type]

    logger = (OutsideType("logging.Logger"),)
    assert consumers(logger, LB.Reached(), "wrapper")(module, call) is None  # (a) mypy's logging.Logger
    untyped = Unknown("missing-import")
    assert consumers(untyped, LB.Reached(makers=[maker_site]), "stdlib")(module, call) is None  # (b) logging's own
    for maker in ("panda", "wrapper"):  # panda-common's and the wrappers': not read as consumers (R1093 1)
        assert "not logging's own" in (consumers(untyped, LB.Reached(makers=[maker_site]), maker)(module, call) or "")
    assert "not read" in (consumers(untyped, LB.Reached(reasons=["depth"]), "stdlib")(module, call) or "")
    assert consumers(untyped, LB.Reached(), "stdlib")(module, call) == "no logger construction reached"
