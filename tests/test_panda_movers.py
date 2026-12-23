"""panda.movers (M2 step 6, design_step6 d3; the auditor's R1114 / R1115 / R1124 / R1126 / R1131, the querier's
3.15.72 / 3.15.73): values_of with may_write / only_writes, chain_truth on the root AND chain with its Env rule, and
moving_off's candidates, verbs, drops and can_run -- each on SQL the real reader reads."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.census import ASSUMED
from bamboo.codemap.core.keys import AttributeKey, Corpus, DefKey, Module, SiteKey, Span
from bamboo.codemap.panda import movers as MV
from bamboo.codemap.panda import persisted as PR
from bamboo.codemap.panda import writes as W
from bamboo.codemap.sql import keys as K
from bamboo.codemap.sql.statement import read_statement

_M = Module(Corpus("panda", "panda-server"), "pandaserver/taskbuffer/m.py")
_JOBSPEC = DefKey(Module(Corpus("panda", "panda-server"), "pandaserver/taskbuffer/JobSpec.py"), "JobSpec")
_A = AttributeKey(_JOBSPEC, "jobStatus")


def _site(line: int) -> SiteKey:
    return SiteKey(Span(_M, line, 8, line, 60), "call")


def _statement(text: str, line: int = 10):  # type: ignore[no-untyped-def]
    return read_statement(K.StatementKey(_site(line), K.digest(text)), text, (), lambda column: None)


def _env(statement, value):  # type: ignore[no-untyped-def]
    return dict.fromkeys(MV.columns_of(statement, "jobstatus"), value)


def _verdict(text: str, value: object, binds=None):  # type: ignore[no-untyped-def]
    statement = _statement(text)
    return MV.chain_truth(statement, _env(statement, value), binds)


# --- values_of -----------------------------------------------------------------------------------------------------


def _store(value: W.WriteValue, persisted_by=(), persisted_open=()) -> W.Write:  # type: ignore[no-untyped-def]
    return W.Write(Span(_M, 5, 4, 5, 30), _JOBSPEC, _A, "jobStatus", "assign", value,
                   persisted_by=persisted_by, persisted_open=persisted_open)  # fmt: skip


def _literal(constant: E.ConstantValue) -> W.WriteValue:
    return W.WriteValue("literal", E.Constant(constant, type(constant).__name__))


def test_a_literal_store_is_its_value_as_each_flush_writes_it():
    flushed = W.PersistedEntry("s1", kind=PR.AS_STORED)
    nulled = W.PersistedEntry("s2", kind=PR.TRANSFORMED, transforms=("null-sentinel:none",))
    held = MV.values_of(_store(_literal("NULL"), (flushed, nulled)))
    assert held.closed and set(held.values) == {"NULL", None}
    assert held.only_writes("NULL") is False and held.may_write(None) is True and held.may_write("x") is False
    cut = MV.values_of(_store(_literal("abcdef"), (W.PersistedEntry("s", kind=PR.TRANSFORMED,
                                                                     transforms=("truncate:3",)),)))  # fmt: skip
    assert cut.values == ("abc",) and cut.only_writes("abc") is True


def test_an_open_cause_a_flush_not_read_or_a_transform_not_read_opens_the_set():
    opened = MV.values_of(_store(_literal("sent"), (W.PersistedEntry("s", kind=PR.AS_STORED),),
                                 ({"cause": "escape", "at": None},)))  # fmt: skip
    assert not opened.closed and opened.reasons == ("escape",)
    unread = MV.values_of(_store(_literal("sent"), (W.PersistedEntry("s", kind="unknown"),)))
    assert not unread.closed and unread.only_writes("sent") is None
    strange = MV.values_of(_store(_literal(5), (W.PersistedEntry("s", kind=PR.TRANSFORMED,
                                                                  transforms=("truncate:2",)),)))  # fmt: skip
    assert not strange.closed


def test_the_empty_outcome_and_no_transition_are_closed_with_no_values():
    assert MV.values_of(_store(_literal("sent"))) == MV.WriteValues((), True)
    same = MV.values_of(_store(W.WriteValue("no_transition"), (W.PersistedEntry("s"),)))
    assert same.closed and same.only_writes("sent") is True


def test_only_writes_is_three_valued_and_a_backend_pair_decides_nothing():
    sql = W.Write(_site(9), _JOBSPEC, None, None, "update", _literal("sent"), statement="k")
    assert MV.values_of(sql).only_writes("sent") is True
    assert MV.values_of(sql).only_writes("running") is False
    one = replace(sql, value=_literal("1"))
    assert MV.values_of(one).only_writes(1) is None and MV.values_of(one).may_write(1) is None
    empty = replace(sql, value=_literal(""))
    assert MV.values_of(empty).only_writes(None) is None
    flag = replace(sql, value=_literal(True))
    assert MV.values_of(flag).only_writes(1) is None


def _bound(*values, closed=True):
    """An SQL Write of a bind with *values*, as the build makes it: its list goes through a dump and back the same."""
    typed = tuple(E.Constant(one, "none" if one is None else type(one).__name__) for one in values)
    listed = W.BindValues(typed, closed)
    made = W.Write(_site(9), _JOBSPEC, None, None, "update", W.WriteValue("runtime", bind=":s", bind_values=listed),
                   statement=K.StatementKey(_site(9), K.digest("UPDATE")))  # fmt: skip
    assert W.write_from_json(json.loads(json.dumps(W.write_json(made)))) == made
    return made


def test_a_bind_list_closed_rests_on_the_runner_premise_and_an_open_one_never_closes():
    held = MV.values_of(_bound("sent"))
    assert held.only_writes("sent") is True and held.premises == ((MV.RUNNER_READS_ONLY, ASSUMED),)
    opened = MV.values_of(_bound("sent", closed=False))
    assert opened.only_writes("sent") is None and opened.may_write("sent") is True
    unread = replace(_bound("sent"), value=W.WriteValue("runtime"))
    assert MV.values_of(unread).only_writes("sent") is None


def test_a_bind_s_values_are_read_out_of_their_constants():
    """The querier's find: the build holds each value in its Constant, and values_of tested the Constant's type."""
    held = MV.values_of(_bound("failed", "done"))
    assert held.values == ("failed", "done") and held.closed
    assert held.may_write("failed") is True and held.may_write("running") is False
    assert held.only_writes("failed") is False
    assert MV.values_of(_bound("a", None, 0)).values == ("a", None, 0)
    with pytest.raises(TypeError):
        W.BindValues(("failed",), True)


def test_the_five_type_lock_opens_a_set_holding_another_type():
    odd = W.Write(_site(9), _JOBSPEC, None, None, "update", _literal(b"x"), statement="k")
    assert not MV.values_of(odd).closed
    listed = MV.values_of(replace(odd, value=W.WriteValue("runtime", bind=":s", bind_values=W.BindValues(
        (E.Constant("sent", "str"), E.Constant(b"x", "bytes")), True))))  # fmt: skip
    assert not listed.closed and listed.only_writes("sent") is None and listed.may_write("sent") is True


# --- chain_truth ---------------------------------------------------------------------------------------------------

_TABLE = "UPDATE ATLAS_PANDA.jobsActive4 SET jobStatus='holding' WHERE PandaID=:id AND "


@pytest.mark.parametrize("where, value, expected", [
    ("jobStatus='sent'", "sent", True),
    ("jobStatus='sent'", "running", False),
    ("jobStatus IN ('sent','starting')", "starting", True),
    ("jobStatus IN ('sent','starting')", "running", False),
    ("jobStatus<>'sent'", "sent", False),
    ("jobStatus NOT IN ('sent','starting')", "starting", False),
    ("jobStatus NOT IN ('sent','starting')", "running", True),
])
def test_a_pair_on_the_and_chain_decides_with_a_constant(where, value, expected):  # type: ignore[no-untyped-def]
    got = _verdict(_TABLE + where, value)
    assert got.value is (False if expected is False else None)  # PandaID=:id stays undecided: True never comes alone
    if expected is False:
        assert got.reasons and "jobstatus" in got.reasons[0]


def test_every_pair_decided_true_with_nothing_else_on_the_chain_is_true():
    statement = _statement("UPDATE ATLAS_PANDA.jobsActive4 SET jobStatus='holding' WHERE jobStatus='sent'")
    assert MV.chain_truth(statement, _env(statement, "sent")).value is True


def test_a_pair_under_an_or_never_decides():
    got = _verdict(_TABLE + "(jobStatus='sent' OR modificationTime<:t)", "running")
    assert got.value is None


def test_null_compares_as_unknown_so_no_row_is_taken():
    """R1114 2: a value None is NULL -- = / IN / <> / NOT IN take no row; IS NULL True, IS NOT NULL False."""
    for where in ("jobStatus='sent'", "jobStatus IN ('a','b')", "jobStatus<>'sent'", "jobStatus NOT IN ('a')"):
        assert _verdict(_TABLE + where, None).value is False, where
    assert _verdict(_TABLE + "jobStatus=:s", None).value is False  # a bind too: NULL = anything is unknown
    assert "compared with NULL" in _verdict(_TABLE + "jobStatus=:s", None).reasons[0]


def test_an_empty_text_decides_only_where_both_readings_say_false():
    """R1124 2 and the querier's d3 note: '' is NULL on one backend and a text on others."""
    assert _verdict(_TABLE + "jobStatus='sent'", "").value is False  # NULL: no row; '': not 'sent'
    assert _verdict(_TABLE + "jobStatus<>'sent'", "").value is None  # NULL: no row; '': passes
    assert _verdict(_TABLE + "jobStatus IS NULL", "").value is None
    assert _verdict(_TABLE + "jobStatus IS NOT NULL", "").value is None


def test_is_null_decides_for_a_value_given():
    assert _verdict(_TABLE + "jobStatus IS NULL", "sent").value is False  # R1124 7
    assert _verdict(_TABLE + "jobStatus IS NOT NULL", None).value is False


def test_a_column_absent_from_the_env_is_unknown_never_null():
    """R1126 2: Env {A: V} does not decide on another column's IS NULL / IS NOT NULL / =."""
    for where in ("lockedBy IS NULL", "lockedBy IS NOT NULL", "computingSite='x'"):
        assert _verdict(_TABLE + where, "sent").value is None, where


def test_an_env_holding_another_column_s_null_decides_on_it():
    statement = _statement(_TABLE + "computingSite IS NOT NULL")
    env = dict.fromkeys(MV.columns_of(statement, "computingsite"))
    assert env and MV.chain_truth(statement, env).value is False


def test_a_backend_pair_decides_nothing():
    assert _verdict(_TABLE + "jobStatus='1'", 1).value is None
    assert _verdict(_TABLE + "jobStatus=1", True).value is None


def test_a_bind_decides_only_with_its_closed_list_and_names_the_runner_premise():
    assert _verdict(_TABLE + "jobStatus=:s", "running").value is None
    got = _verdict(_TABLE + "jobStatus=:s", "running", {":s": W.BindValues((E.Constant("sent", "str"),), True)})
    assert got.value is False and got.premises == ((MV.RUNNER_READS_ONLY, ASSUMED),)
    opened = W.BindValues((E.Constant("sent", "str"),), False)
    assert _verdict(_TABLE + "jobStatus=:s", "running", {":s": opened}).value is None
    odd = W.BindValues((E.Constant("sent", "str"), E.Constant(b"x", "bytes")), True)
    assert _verdict(_TABLE + "jobStatus=:s", "running", {":s": odd}).value is None


def test_a_number_asked_against_a_closed_bind_list_holding_it_is_not_false():
    """R1640: compared with the Constant itself, a number was surely none of the list, and the chain read False."""
    statement = _statement(_TABLE + "relocationFlag=:r")
    env = dict.fromkeys(MV.columns_of(statement, "relocationflag"), 2)
    binds = {":r": W.BindValues((E.Constant(2, "int"),), True)}
    assert env and MV.chain_truth(statement, env, binds).value is not False
    alone = _statement("UPDATE ATLAS_PANDA.jobsActive4 SET jobStatus='holding' WHERE relocationFlag=:r")
    assert MV.chain_truth(alone, env, binds).value is True
    other = {":r": W.BindValues((E.Constant(1, "int"),), True)}
    assert MV.chain_truth(alone, env, other).value is False


def test_a_part_the_code_fills_in_the_where_leaves_a_false_term_undecided():
    """R1797 1: ``AND`` binds tighter than ``OR``: what fills the part may let in a row the term does not."""
    for where in ("jobStatus='sent' AND {}", "{} AND jobStatus='sent'", "jobStatus='sent' AND a=:a_{}",
                  "(jobStatus='sent') AND ({})", "jobStatus='sent' {}", "jobStatus IS NULL AND {}"):  # fmt: skip
        got = _verdict(_TABLE + where, "running")
        assert got.value is None and any(MV.FILLED in one for one in got.reasons), where
    where = "jobStatus='sent' AND a IN (SELECT a FROM {}.JEDI_Tasks WHERE b=:b)"
    got = _verdict(_TABLE + where, "running")
    assert got.value is False and got.premises == ((MV.FILLED_STAYS, ASSUMED),)  # a schema's name
    set_ = _statement("UPDATE ATLAS_PANDA.jobsActive4 SET {}=:x WHERE jobStatus='sent'")
    assert MV.chain_truth(set_, _env(set_, "running")).premises == ((MV.FILLED_STAYS, ASSUMED),)
    assert _verdict(_TABLE + "jobStatus='sent'", "running").premises == ()  # nothing filled


def test_a_true_of_a_text_the_code_fills_rests_on_the_part_staying_in_place():
    """R1843: as a False does."""
    filled = _statement("UPDATE {}.jobsActive4 SET jobStatus='holding' WHERE jobStatus='sent'")
    got = MV.chain_truth(filled, _env(filled, "sent"))
    assert got.value is True and got.premises == ((MV.FILLED_STAYS, ASSUMED),)
    plain = _statement("UPDATE ATLAS_PANDA.jobsActive4 SET jobStatus='holding' WHERE jobStatus='sent'")
    assert MV.chain_truth(plain, _env(plain, "sent")).premises == ()


def test_a_part_left_out_never_reads_true():
    """0.45.35: the chain held no trace of it, and a term true alone read as the statement."""
    for where in ("jobStatus='sent' AND {}", "jobStatus='sent' {}", "jobStatus='sent' AND rownum<2"):
        assert _verdict(f"UPDATE ATLAS_PANDA.jobsActive4 SET jobStatus='holding' WHERE {where}", "sent").value is None


def test_a_null_literal_never_reads_true():
    """`A <> NULL` takes no row in SQL; the reader gives it no value, so it is not decided -- never True."""
    assert _verdict(_TABLE + "jobStatus<>NULL", "sent").value is not True


# --- moving_off ----------------------------------------------------------------------------------------------------


#: The tables writers_of read A's SQL Writes on: moving_off reads the DELETEs on them.
_ACTIVE = frozenset({"jobsactive4"})


def test_moving_off_keeps_inserts_with_their_verb_drops_only_writes_v_and_reads_can_run():
    text = "UPDATE ATLAS_PANDA.jobsActive4 SET jobStatus=:new WHERE jobStatus='running'"
    statement = _statement(text, 20)
    update = W.Write(_site(20), _JOBSPEC, None, None, "update", W.WriteValue("runtime", bind=":new"),
                     statement=statement.key, table=K.TableKey("jobsactive4"))  # fmt: skip
    insert = replace(update, kind="insert", statement=None)
    same = _store(_literal("sent"), (W.PersistedEntry("s", kind=PR.AS_STORED),))
    other = _store(_literal("failed"), (W.PersistedEntry("s", kind=PR.AS_STORED),))
    writers = W.Writers((update, insert, same, other), False, ("p",), tables=_ACTIVE)
    got = MV.moving_off(writers, (), _A, "sent", {statement.key: statement})
    assert [one.verb for one in got.movers] == ["update", "insert", "store"]
    assert got.dropped == (same,)
    by_verb = {one.verb: one for one in got.movers}
    assert by_verb["update"].can_run.value is False  # WHERE jobStatus='running' takes no 'sent' row
    assert by_verb["store"].can_run.value is True
    assert not got.complete and got.premises == ("p",)


def test_what_moving_off_assumes_is_apart_from_what_a_census_judges():
    """R1658 3: writers_of's assumptions, and the runner's where a drop or a False can_run rests on it; a census's keys
    stay in premises."""
    runner = (MV.RUNNER_READS_ONLY, ASSUMED)
    text = "UPDATE ATLAS_PANDA.jobsActive4 SET jobStatus=:new WHERE PandaID=:id"
    statement = _statement(text, 20)
    sent = W.BindValues((E.Constant("sent", "str"),), True)
    update = W.Write(_site(20), _JOBSPEC, None, None, "update", W.WriteValue("runtime", bind=":new", bind_values=sent),
                     statement=statement.key, table=K.TableKey("jobsactive4"))  # fmt: skip
    writers = W.Writers((update,), True, ("p",), tables=_ACTIVE, assumed=(("k", ASSUMED),))
    dropped = MV.moving_off(writers, (), _A, "sent", {statement.key: statement})
    assert dropped.dropped == (update,) and dropped.premises == ("p",)
    assert dropped.assumed == (("k", ASSUMED), runner)
    kept = MV.moving_off(writers, (), _A, "failed", {statement.key: statement})
    assert kept.dropped == () and kept.assumed == (("k", ASSUMED),)


def test_a_delete_on_a_table_not_read_makes_moving_off_not_complete():
    text = "DELETE FROM ATLAS_PANDA.jobsActive4 WHERE PandaID=:id"
    statement = _statement(text, 30)
    read = W.Write(_site(30), _JOBSPEC, None, None, "delete", W.WriteValue("runtime"), statement=statement.key,
                   table=K.TableKey("jobsactive4"))  # fmt: skip
    unread = replace(read, table=None)
    writers = W.Writers((), True, (), tables=_ACTIVE)
    got = MV.moving_off(writers, (read,), _A, "sent", {statement.key: statement})
    assert got.complete and got.open_writes == () and [one.verb for one in got.movers] == ["delete"]
    # the Writes that keep it open are named: writers_of's, and the DELETE
    held = replace(writers, writes=(read,), complete=False, open_writes=(read,))
    got = MV.moving_off(held, (unread,), _A, "sent", {statement.key: statement})
    assert not got.complete and got.open_writes == (read, unread)
    assert not MV.moving_off(writers, (unread,), _A, "sent", {statement.key: statement}).complete


def test_a_term_not_fully_read_decides_only_where_v_is_among_the_values_read():
    """R1143 3 (b): a bind with no closed list beside a literal -- V found among those read decides (False for NOT IN
    / <>); V not found leaves it undecided, since the bind may hold it."""
    assert _verdict(_TABLE + "jobStatus NOT IN ('sent', :other)", "sent").value is False
    assert _verdict(_TABLE + "jobStatus NOT IN ('sent', :other)", "running").value is None
    assert _verdict(_TABLE + "jobStatus IN ('sent', :other)", "running").value is None


def test_a_null_literal_inside_not_in_takes_no_row():
    """R1143 3 (b): NOT IN with a NULL among its values passes no row in SQL.  The reader gives that term no decided
    pair, so through a statement it stays undecided -- never True; the term rule itself reads it False."""
    assert _verdict(_TABLE + "jobStatus NOT IN ('a', NULL)", "sent").value is not True
    assert MV._term_verdict("sent", True, ["a", None]) is False
    assert MV._term_verdict("a", False, ["a", None]) is True  # = NULL takes no row; the other value decides


def test_the_parts_a_reader_calls_are_published_through_panda_view_alone():
    """The querier's ask, R1147: a reader imports only public modules (test_codemap_layers.PUBLIC) -- every view
    RECORDS and B.5 call comes from panda.view alone."""
    from bamboo.codemap.panda.view import (  # noqa: F401 -- each import is the test
        Condition,
        Cut,
        LineForm,
        LineFormAnswer,
        Mover,
        Movers,
        Verdict,
        WriteValues,
        chain_truth,
        columns_of,
        cuts,
        line_form_of,
        moving_off,
        values_of,
    )

    assert moving_off is MV.moving_off and values_of is MV.values_of and chain_truth is MV.chain_truth
    assert columns_of is MV.columns_of and Movers is MV.Movers and Verdict is MV.Verdict


def test_place_s_views_are_published_through_panda_view_alone():
    """R1162: every view PLACE reads, from panda.view alone (handed_loggers_of is core.view's already); stmt_at /
    def_at and returns_of are methods of the published DefIndex and FlowView."""
    from bamboo.codemap.core import prints, texts
    from bamboo.codemap.panda import logfiles, loggers
    from bamboo.codemap.panda.view import (
        DefIndex,
        FlowView,
        Logger,
        PrintSite,
        carried_from_json,
        filled,
        log_files_of,
        logger_from_json,
        logger_names,
        match,
        may_overlap,
        print_site_from_json,
        unread_writers_of,
    )

    assert log_files_of is logfiles.log_files_of and unread_writers_of is logfiles.unread_writers_of
    assert logger_names is loggers.logger_names and Logger is loggers.Logger
    assert PrintSite is prints.PrintSite and filled is prints.filled
    assert carried_from_json is prints.carried_from_json  # P-b: the dump's carried_suffixes for filled
    assert print_site_from_json is prints.print_site_from_json and logger_from_json is loggers.logger_from_json
    from bamboo.codemap.panda import view as panda_view

    assert panda_view.sole_holes is texts.sole_holes and panda_view.HoleKey is texts.HoleKey  # P-d
    assert panda_view.writers_of is W.writers_of and panda_view.Writers is W.Writers  # B.5's INTO
    assert panda_view.on_tables is W.on_tables
    assert match is texts.match and may_overlap is texts.may_overlap
    assert panda_view.may_fit is texts.may_fit  # the pre-test, for the querier's 3.15.79
    assert callable(DefIndex.stmt_at) and callable(DefIndex.def_at) and callable(FlowView.returns_of)


def test_a_false_names_only_the_premises_of_the_terms_deciding_it():
    """R1149 2: a literal deciding False beside a closed bind's term carries no runner premise."""
    binds = {":s": W.BindValues((E.Constant("running", "str"),), True)}
    got = _verdict(_TABLE + "computingSite=:s AND jobStatus='sent'", "running", binds)
    assert got.value is False and got.premises == ()
    assert MV.PREMISE_TEXTS[MV.RUNNER_READS_ONLY].startswith("the driver, handed the bind dict")


def test_an_identity_is_unique_only_where_the_key_is_the_identity():
    """d3 1.4 as corrected (R1156): the DDL's uniqueness is over key; a partition column in it lets a second row with
    the same identity stand."""
    from bamboo.codemap.core.models import TableRecord
    from bamboo.codemap.panda.view import identity_unique

    assert identity_unique(TableRecord(name="jobsactive4", key=["pandaid"], identity=["pandaid"])) is True
    archived = TableRecord(name="jobsarchived4", key=["modificationtime", "pandaid"], identity=["pandaid"])
    assert identity_unique(archived) is False
    assert identity_unique(TableRecord(name="jobsarchived", key=[], identity=[])) is None
    reordered = TableRecord(name="jedi_dataset_contents", key=["datasetid", "jeditaskid", "fileid"],
                            identity=["jeditaskid", "datasetid", "fileid"])  # fmt: skip
    assert identity_unique(reordered) is True  # R1157: compared as sets


def test_the_identity_answer_names_its_premises_as_assumed_pairs():
    """R1501 / R1517 / R1519: (a) schema-is-stamped-ddl where the table has a key; (b) identity-names-one-object where
    the key is not the identity, there is no key, or the table has a family -- a family of tables each keyed by the
    identity may hold copies of one object at once.  (key, "assumed") pairs, (a) before (b), for DRIVER's union."""
    from bamboo.codemap.core.census import ASSUMED
    from bamboo.codemap.core.models import TableRecord
    from bamboo.codemap.panda.view import identity_unique_answer

    a, b = (MV.SCHEMA_IS_STAMPED_DDL, ASSUMED), (MV.IDENTITY_NAMES_ONE_OBJECT, ASSUMED)
    tasks = TableRecord(name="jedi_tasks", key=["jeditaskid"], identity=["jeditaskid"])
    assert identity_unique_answer(tasks) == (True, (a,))
    active = TableRecord(name="jobsactive4", key=["pandaid"], identity=["pandaid"], family=["jobsarchived4"])
    assert identity_unique_answer(active) == (True, (a, b))
    archived = TableRecord(name="jobsarchived4", key=["modificationtime", "pandaid"], identity=["pandaid"])
    assert identity_unique_answer(archived) == (False, (a, b))
    assert identity_unique_answer(TableRecord(name="jobsarchived", key=[], identity=[])) == (None, (b,))
    assert ASSUMED == "assumed"
    for key in (MV.SCHEMA_IS_STAMPED_DDL, MV.IDENTITY_NAMES_ONE_OBJECT):
        assert MV.PREMISE_TEXTS[key].endswith("(assumed)")
    assert "its own family" in MV.PREMISE_TEXTS[MV.IDENTITY_NAMES_ONE_OBJECT]

