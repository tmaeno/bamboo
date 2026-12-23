"""writers_of and moving_off asked of a dump (panda/writesreader.py; M3 row 2, plan_row2 d1, the auditor's R1636, the
querier's xfail in test_querier_writes): the answers off the JSON are the build's, whole; a class the build recorded no
family of is refused; what was not read is said."""

from __future__ import annotations

import dataclasses
import json
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

import bamboo.codemap.panda  # noqa: F401  -- sets the SQL dialect, as the build does
from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core.bases import ClassBases
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import (
    AttributeKey,
    DefKey,
    KeyFormError,
    Module,
    SiteKey,
    Span,
)
from bamboo.codemap.core.models import KEYS_SCHEMA
from bamboo.codemap.panda import columnmethods as CM
from bamboo.codemap.panda import ddlwriters as D
from bamboo.codemap.panda import movers as MV
from bamboo.codemap.panda import premises as P
from bamboo.codemap.panda import speccolumns as SC
from bamboo.codemap.panda import view
from bamboo.codemap.panda import writes as W
from bamboo.codemap.panda import writesreader as R
from bamboo.codemap.panda.renderedtexts import classes_by_name
from bamboo.codemap.sql import keys as K
from bamboo.codemap.sql.statement import read_statement, statement_json
from tests.codemap_roots import FIXTURE, fixture_roots, write_pin_pyproject

PACKAGE = "wpkg"
MODULE = Module(FIXTURE, f"{PACKAGE}/m.py")

_SOURCE = """\
import outside


class Spec:
    def __init__(self):
        self.status = "new"

    def fail(self, ok):
        if ok:
            return
        self.status = "failed"


class Child(Spec):
    def late(self):
        self.status = "late"


class Unread(outside.Base):
    def set(self):
        self.status = "x"


class Below(Unread, Spec):
    def put(self):
        self.status = "y"


def anywhere(s, k):
    setattr(s, k, 1)
"""
_SPEC, _CHILD = DefKey(MODULE, "Spec"), DefKey(MODULE, "Child")
_STATUS = AttributeKey(_SPEC, "status")
_TABLE = K.TableKey("specs")


#: Archive facts that name no table of the corpus here: whether a table is written from outside is then known.
_ARCHIVED = {"tables": [{"source": "x.live", "target": "ARCH.other"}]}


class _Built:
    """A corpus's Writes, two SQL Writes on its rows' table, and what the build hands the views."""

    def __init__(self, root: Path) -> None:
        root.mkdir(parents=True)
        (root / "__init__.py").write_text("")
        (root / "m.py").write_text(textwrap.dedent(_SOURCE))
        calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
        self.flow = FlowView(calls.index)
        trees = calls.index.trees
        census = CM.ColumnMethods(self.flow.node_of, trees.get, classes_by_name(trees), lambda site: [], trees=trees,
                                  types=calls.typed.receiver_classes)  # fmt: skip
        self.builder = W.WriteBuilder(self.flow, trees, classes_by_name(trees), calls.typed.store_classes,
                                      ClassBases(calls.index), census.constant, census.read_only)  # fmt: skip
        self.statements = []
        sql = []
        for line, text, kind, names in ((89, "INSERT INTO specs (id) VALUES (:id)", "insert", ("id",)),
                                        (90, "UPDATE specs SET status=:s WHERE status='new'", "update", ("status",)),
                                        (91, "DELETE FROM specs WHERE id=:id", "delete", ())):  # fmt: skip
            site = SiteKey(Span(MODULE, line, 0, line, 9), "call")
            read = read_statement(K.StatementKey(site, K.digest(text)), text, (), lambda column: None)
            self.statements.append(read)
            columns = tuple(K.ColumnKey(_TABLE, name) for name in names)
            sql.append(W.Write(site, DefKey(MODULE, "anywhere"), None, None, kind, W.WriteValue("runtime", bind=":s"),
                               columns=columns, table=_TABLE, statement=read.key, persisted_open=()))  # fmt: skip
        self.writes = [*self.builder.writes(), *sql]
        hit = P.Hit("p.py", 3, "assign", "w", "class", "status", (_SPEC,))
        self.premises = [P.Premise(P.NO_WALKED_PAST_STORES, "fails", 1, (hit,)),
                         P.Premise(P.NO_WALKED_PAST_SQL, "holds", 1),
                         P.Premise(P.PLUGIN_INTERFACE, "holds", 0)]  # fmt: skip
        self.tables = [SimpleNamespace(name="specs", schema_names=["S"])]
        self.columns = SC.SpecColumns([SC.SpecColumn(_STATUS, K.ColumnKey(_TABLE, "status"), SC.ROW)])
        self.asked = [one.attribute.owner for one in self.writes if one.attribute is not None]
        self.families = R.families(self.asked, self.builder.mro, self.builder.runs_as)

    def fragment(self, **more: Any) -> SimpleNamespace:
        """What a dump of it holds, through JSON's text, and its TableRecords."""
        tables = more.pop("tables", self.tables)
        held = {
            "writes": [W.write_json(one) for one in self.writes],
            "write_premises": [P.premise_json(one) for one in self.premises],
            "spec_columns": [SC.spec_column_json(one) for one in self.columns.records],
            "class_families": [R.family_json(one) for one in self.families],
            "statements": [statement_json(one) for one in self.statements], "archive": _ARCHIVED, **more,
        }  # fmt: skip
        return SimpleNamespace(keys_schema=KEYS_SCHEMA, tables=tables, **json.loads(json.dumps(held)))

    def writers_of(self, attribute: AttributeKey) -> W.Writers:
        assert self.builder.mro is not None
        outside = D.written_outside(self.writes, self.statements, self.columns, _ARCHIVED, self.tables)
        return W.writers_of(self.writes, attribute, self.builder.mro, self.builder.runs_as, self.premises, self.columns,
                            outside)  # fmt: skip


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> _Built:
    return _Built(tmp_path_factory.mktemp("corpus") / PACKAGE)


def _attributes(built: _Built) -> list[AttributeKey]:
    return sorted({one.attribute for one in built.writes if one.attribute is not None}, key=repr)


def test_every_write_and_premise_comes_back_equal(built: _Built) -> None:
    fragment = built.fragment()
    assert [W.write_from_json(one) for one in fragment.writes] == built.writes
    assert [P.premise_from_json(one) for one in fragment.write_premises] == built.premises
    for broken in ({**fragment.writes[0], "extra": 1}, {k: v for k, v in fragment.writes[0].items() if k != "many"}):
        with pytest.raises(KeyFormError):
            W.write_from_json(broken)
    with pytest.raises(KeyFormError):
        P.premise_from_json({**fragment.write_premises[0], "extra": 1})


def test_the_answers_off_a_dump_are_the_builds_whole(built: _Built) -> None:
    reader = view.WritesReader.of_fragment(built.fragment(), built.flow)
    statements = {one.key: one for one in built.statements}
    assert len(_attributes(built)) >= 3
    for attribute in _attributes(built):
        mine, theirs = reader.writers_of(attribute), built.writers_of(attribute)
        # the completeness verdicts apart from the lists (R1636)
        assert (mine.complete, mine.opened, mine.unresolved) == (theirs.complete, theirs.opened, theirs.unresolved)
        assert mine == theirs
        for value in ("new", "failed", "other"):
            want = MV.moving_off(theirs, built.writes, attribute, value, statements, built.flow)
            assert reader.moving_off(attribute, value) == want and want.conditions_read
    status = reader.writers_of(_STATUS)
    assert any(one.statement is not None for one in status.writes) and status.opened == (P.NO_WALKED_PAST_STORES,)
    assert status.unresolved == (DefKey(MODULE, "Below"),)  # its order is not read, and a base's name leads to Spec
    assert reader.writers_of(_STATUS) is status  # read once


def test_a_list_not_complete_names_each_write_that_makes_it_so(built: _Built) -> None:
    """The querier's writers-open: *complete* is false exactly where a Write, a premise or a class order says why."""
    site = SiteKey(Span(MODULE, 95, 0, 95, 9), "call")
    scope, runtime = DefKey(MODULE, "anywhere"), W.WriteValue("runtime")
    a_table_not_read = W.Write(site, scope, None, None, "update", runtime, statement=built.statements[0].key)
    no_column = dataclasses.replace(a_table_not_read, table=_TABLE)
    name_only = W.Write(site, scope, None, "status", "assign", runtime)
    computed_name = W.Write(site, scope, None, None, "setattr", runtime, role="open")
    another_table = dataclasses.replace(no_column, table=K.TableKey("others"))
    known = [one for one in built.writes if one.attribute is not None or one.columns]
    own, mro = AttributeKey(_CHILD, "status"), built.builder.mro
    assert mro is not None
    held = [P.Premise(key, "holds", 0) for key in W.PREMISES]
    for more in ((), (a_table_not_read,), (no_column,), (name_only,), (computed_name,), (another_table,)):
        got = W.writers_of([*known, *more], own, mro, lambda cls: ([cls], []), held, built.columns, D.Outside())
        assert got.open_writes == (more if more != (another_table,) else ())
        assert all(one in got.writes for one in got.open_writes) and got.complete == (not got.open_writes)
    reader = view.WritesReader.of_fragment(built.fragment(), built.flow)
    for attribute in _attributes(built):
        for answer in (reader.writers_of(attribute), reader.moving_off(attribute, "new")):
            causes = (answer.open_writes, answer.opened, answer.unresolved, answer.written_outside)
            assert answer.complete == (not any(causes))


def test_a_table_no_corpus_statement_inserts_into_is_written_from_outside(built: _Built) -> None:
    """GLOBAL_SHARES: the corpus reads its rows and writes none, so its statements are not every writer (R1668 1)."""
    whole = view.WritesReader.of_fragment(built.fragment())
    assert whole.writers_of(_STATUS).written_outside == () and whole.written_outside == D.Outside()
    writes = [W.write_json(one) for one in built.writes if one.kind != "insert"]
    outside = view.WritesReader.of_fragment(built.fragment(writes=writes))
    answer = outside.writers_of(_STATUS)
    assert answer.written_outside == ("specs",) and not answer.complete
    assert answer.statements_open[0] == W.WRITTEN_OUTSIDE and not answer.statements_complete
    assert outside.moving_off(_STATUS, "new").written_outside == ("specs",)
    archived = {"tables": [{"source": "x.live", "target": "ARCH.Specs"}]}
    kept = view.WritesReader.of_fragment(built.fragment(writes=writes, archive=archived))
    assert kept.writers_of(_STATUS).written_outside == ()  # an archive target: the stamped jobs copy into it
    blind = view.WritesReader.of_fragment(built.fragment(writes=writes, archive={})).writers_of(_STATUS)
    assert blind.written_outside == () and not blind.complete  # no archive facts: not known who makes its rows
    assert blind.statements_open[0] == W.OUTSIDE_UNKNOWN and W.OUTSIDE_NOT_READ in blind.opened
    unnamed = view.WritesReader.of_fragment(built.fragment(writes=writes, statements=[]))
    assert unnamed.writers_of(_STATUS).written_outside == ()  # no corpus statement reads a row of it


def test_a_write_on_a_table_the_ddl_does_not_create_may_be_of_any_class(built: _Built) -> None:
    """TASKS_COMMANDLOG on pin j: the DDL of the stamp is older than the code, so which class's rows the table keeps is
    not known.  The write is named where it sets a column of the attribute's name, or none that is read."""
    site = SiteKey(Span(MODULE, 95, 0, 95, 9), "call")
    log = K.TableKey("commandlog")
    of_status = W.Write(site, DefKey(MODULE, "anywhere"), None, None, "update", W.WriteValue("runtime", bind=":s"),
                        columns=(K.ColumnKey(log, "status"),), table=log, statement=built.statements[0].key,
                        persisted_open=())  # fmt: skip
    of_both = dataclasses.replace(of_status, columns=(K.ColumnKey(log, "note"), *of_status.columns))
    not_read = dataclasses.replace(of_status, columns=())
    ends = dataclasses.replace(not_read, kind="delete")
    late = AttributeKey(_SPEC, "id")
    created = [*built.tables, SimpleNamespace(name="CommandLog", schema_names=["S"])]
    empty = [*built.tables, SimpleNamespace(name="commandlog", schema_names=[])]

    def asked(write: W.Write, attribute: AttributeKey, tables: list[Any]) -> tuple[W.Writers, MV.Movers]:
        rows = [W.write_json(one) for one in (*built.writes, write)]
        reader = view.WritesReader.of_fragment(built.fragment(writes=rows, tables=tables))
        return reader.writers_of(attribute), reader.moving_off(attribute, "new")

    for tables in (built.tables, empty):
        for write, opens in ((of_status, (_STATUS,)), (of_both, (_STATUS,)), (not_read, (_STATUS, late))):
            for attribute in (_STATUS, late):
                known, moved = asked(write, attribute, created)
                got, moving = asked(write, attribute, tables)
                assert write not in known.open_writes and not known.undeclared and got.undeclared == {"commandlog"}
                if attribute in opens:
                    assert write in got.writes and got.open_writes == (*known.open_writes, write)
                    assert W.OPEN_SQL_WRITE in got.statements_open and not got.complete
                    assert write in moving.open_writes and W.OPEN_SQL_WRITE in moving.statements_open
                else:
                    assert dataclasses.replace(got, undeclared=frozenset()) == known and moving == moved
        # a DELETE writes no value, and may end the row
        known, moved = asked(ends, _STATUS, created)
        got, moving = asked(ends, _STATUS, tables)
        assert dataclasses.replace(got, undeclared=frozenset()) == known
        assert ends in moving.open_writes and ends not in moved.open_writes and not moving.complete
        assert W.OPEN_SQL_WRITE in moving.statements_open and W.OPEN_SQL_WRITE not in moved.statements_open


def test_a_planted_difference_is_seen_in_the_answer(built: _Built) -> None:
    fragment, want = built.fragment(), built.writers_of(_STATUS)
    late = next(i for i, one in enumerate(built.writes) if one.scope == DefKey(MODULE, "Child.late"))
    families = [{**one, "below": [c for c in one["below"] if c["qualname"] != "Child"]}
                for one in fragment.class_families]  # fmt: skip
    premises = [{**one, "hits": []} for one in fragment.write_premises]
    for more in ({"writes": fragment.writes[:late] + fragment.writes[late + 1:]}, {"class_families": families},
                 {"write_premises": premises}):  # fmt: skip
        assert view.WritesReader.of_fragment(built.fragment(**more)).writers_of(_STATUS) != want


def test_without_the_sources_the_reader_says_the_conditions_are_not_read(built: _Built) -> None:
    blind, seeing = (R.WritesReader.of_fragment(built.fragment(), one) for one in (None, built.flow))
    assert (blind.conditions_read, seeing.conditions_read) == (False, True)
    mine, theirs = blind.moving_off(_STATUS, "new"), seeing.moving_off(_STATUS, "new")
    assert not mine.conditions_read and theirs.conditions_read
    # the movers, their verdicts and the completeness are the same; only the stores' conditions are missing
    assert [(one.write, one.verb, one.can_run) for one in mine.movers] == [
        (one.write, one.verb, one.can_run) for one in theirs.movers]  # fmt: skip
    assert (mine.complete, mine.dropped) == (theirs.complete, theirs.dropped)
    fail = DefKey(MODULE, "Spec.fail")
    failing = [[one for one in held.movers if one.write.scope == fail] for held in (mine, theirs)]
    assert failing[0][0].conditions == () and failing[1][0].conditions != ()


def test_the_recorded_classes_are_closed_under_the_classes_below(built: _Built) -> None:
    held = {one.cls for one in built.families}
    assert {_SPEC, _CHILD} <= held
    assert all(set(one.below) <= held for one in built.families)
    # Child is asked for by Spec's record alone
    assert {one.cls for one in R.families([_SPEC], built.builder.mro, built.builder.runs_as)} >= {_SPEC, _CHILD}
    unread = next(one for one in built.families if one.cls == DefKey(MODULE, "Unread"))
    assert unread.mro is None  # not read, never "no bases"


def test_a_class_with_no_record_is_refused_not_read_by_its_name(built: _Built) -> None:
    fragment = built.fragment()
    other = AttributeKey(DefKey(MODULE, "Nowhere"), "status")
    with pytest.raises(R.ClassFamilyMissing):
        R.WritesReader.of_fragment(fragment).writers_of(other)
    # a class below a recorded one whose own record is missing: refused too, no answer from half a family
    fragment.class_families = [one for one in fragment.class_families if one["cls"]["qualname"] != "Child"]
    with pytest.raises(R.ClassFamilyMissing):
        R.WritesReader.of_fragment(fragment).writers_of(_STATUS)


def test_a_dump_of_an_older_keys_schema_is_refused(built: _Built) -> None:
    fragment = built.fragment()
    assert KEYS_SCHEMA in R.FAMILY_KEYS
    for stamp in ("0.45.26", "0.45.27", "0.45.28", None):  # 0.45.27 / 0.45.28: read by the bases' names
        fragment.keys_schema = stamp
        with pytest.raises(R.FamiliesMissing):
            R.WritesReader.of_fragment(fragment)
    first = R.family_json(next(one for one in built.families if one.mro is not None))
    assert R.family_from_json(json.loads(json.dumps(first))).mro is not None
    for broken in ({"cls": first["cls"]}, {**first, "below": [{"fqname": "outside.Base"}]}, {**first, "extra": 1}):
        with pytest.raises(KeyFormError):
            R.family_from_json(broken)


def test_values_of_reads_the_reader_s_own_statements(built: _Built) -> None:
    reader = R.WritesReader.of_fragment(built.fragment())
    write: Optional[W.Write] = next(one for one in reader.writes if one.statement is not None and one.kind == "update")
    assert write is not None
    bound = dataclasses.replace(write, value=W.WriteValue("runtime", bind=":s", bind_values=W.BindValues((), False)))
    assert reader.values_of(bound).closed is False


def test_the_build_writes_the_families_its_views_are_handed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Through the plugin on a small pin: the reader's answers off the fragment's JSON are the answers over the Writes,
    the premises and the class readings the build held."""
    from bamboo.codemap.panda.plugin import PandaCodeMapPlugin

    (tmp_path / "pandaserver").mkdir()
    (tmp_path / "pandaserver" / "__init__.py").write_text("")
    (tmp_path / "pandaserver" / "m.py").write_text(_SOURCE)
    write_pin_pyproject(tmp_path)
    held: dict[str, Any] = {"writes": []}
    real_families, real_json = R.families, W.write_json

    def families(classes: Any, mro: Any, runs_as: Any) -> list[R.ClassFamily]:
        held.update(mro=mro, runs_as=runs_as)
        return real_families(classes, mro, runs_as)

    def write_json(write: W.Write, table: Any = None) -> dict[str, Any]:
        held["writes"].append(write)
        return real_json(write, table)

    monkeypatch.setattr(R, "families", families)
    monkeypatch.setattr(W, "write_json", write_json)
    plugin = PandaCodeMapPlugin()
    plugin.prepare(tmp_path)
    fragment = type(built := plugin.run()).model_validate_json(built.model_dump_json())
    premises = [P.premise_from_json(one) for one in built.write_premises]
    reader = R.WritesReader.of_fragment(fragment)
    assert list(reader.writes) == held["writes"] and {one.premise for one in premises} >= {P.NO_WALKED_PAST_STORES}
    asked = {one.attribute for one in held["writes"] if one.attribute is not None}
    status = next(one for one in asked if one.owner.qualname == "Spec" and one.name == "status")
    for attribute in asked:
        want = W.writers_of(held["writes"], attribute, held["mro"], held["runs_as"], premises,
                            SC.SpecColumns.of_fragment(built))  # fmt: skip
        assert reader.writers_of(attribute) == want
    scopes = {one.scope.qualname for one in reader.writers_of(status).writes if isinstance(one.scope, DefKey)}
    assert {"Spec.__init__", "Spec.fail", "Child.late"} <= scopes


def test_the_view_hands_on_the_write_premises_keys(built: _Built) -> None:
    """The querier tells an answer's own premises from the ones moving_off adds."""
    answer = view.WritesReader.of_fragment(built.fragment()).writers_of(_STATUS)
    assert view.WRITE_PREMISES == W.PREMISES == answer.premises
