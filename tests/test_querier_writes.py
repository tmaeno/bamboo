"""WRITES (bamboo.querier.writes), increment W-a: the candidates of both readings and their value fit (design
3.15.100; R1565 - R1569).

The unit tests hand in fakes of the map's answers (Writers, Movers, WriteValues); the Template tests run the map's real
core.texts.match on real core.expr Templates.  The wiring tests go through the map's reader (panda.view.WritesReader,
M3 row 2) over a small fragment written to JSON and read back, as a dump is.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from bamboo.codemap.core import expr as E
from bamboo.codemap.core import keys as K
from bamboo.codemap.core.models import KEYS_SCHEMA
from bamboo.codemap.panda import movers as MV
from bamboo.codemap.panda import premises as P
from bamboo.codemap.panda import speccolumns as SC
from bamboo.codemap.panda import view as PV
from bamboo.codemap.panda import writes as MW
from bamboo.codemap.panda import writesreader as WR
from bamboo.codemap.sql import keys as SK
from bamboo.codemap.sql.statement import read_statement, statement_json
from bamboo.querier import contract as CT
from bamboo.querier import writes as W

A = "assumed"

TEMPLATE = E.Template("fstring", (E.Literal("failed: "), E.Hole(E.Name("why"))), None, ())


@dataclass(frozen=True)
class WriteValue:
    kind: str
    value: Any = None
    attr: Any = None


@dataclass(frozen=True)
class Entry:
    statement: Any
    kind: str = "as-stored"
    transforms: tuple[str, ...] = ()


@dataclass(frozen=True)
class Write:
    site: str
    value: WriteValue
    kind: str = "assign"
    statement: Any = None
    persisted_by: tuple[Entry, ...] = (Entry("s1"),)
    persisted_open: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class Values:
    may: Optional[bool]
    reasons: tuple[str, ...] = ()
    premises: tuple[tuple[str, str], ...] = ()

    def may_write(self, value: object) -> Optional[bool]:
        return self.may


@dataclass(frozen=True)
class Writers:
    writes: tuple[Write, ...]
    complete: bool = True
    premises: tuple[str, ...] = ("walked-past-stores",)
    assumed: tuple[tuple[str, str], ...] = (("subclasses-in-corpus", A),)
    opened: tuple[str, ...] = ()
    unresolved: tuple[Any, ...] = ()
    statements_open: tuple[str, ...] = ()
    statements_assumed: tuple[tuple[str, str], ...] = (("rows-written-by-corpus", A),)
    values_open: tuple[str, ...] = ("open-store",)


@dataclass(frozen=True)
class Verdict:
    value: Optional[bool]
    reasons: tuple[str, ...] = ()
    premises: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Mover:
    write: Write
    verb: str
    can_run: Verdict
    conditions: tuple[Any, ...] = ()


@dataclass(frozen=True)
class Movers:
    movers: tuple[Mover, ...]
    complete: bool = False
    premises: tuple[str, ...] = ("walked-past-sql",)
    assumed: tuple[tuple[str, str], ...] = (("subclasses-in-corpus", A),)
    opened: tuple[str, ...] = ("sql writes not read",)
    unresolved: tuple[Any, ...] = ()
    statements_open: tuple[str, ...] = ()
    statements_assumed: tuple[tuple[str, str], ...] = (("rows-written-by-corpus", A),)
    values_open: tuple[str, ...] = ("open-store",)
    dropped: tuple[Write, ...] = field(default=())
    conditions_read: bool = True


def _match(template: Any, text: str) -> Optional[dict]:
    from bamboo.codemap.core.texts import match

    return match(template, text, "owner")


def _into(*writes: Write, values: dict[str, Values], **more: Any) -> W.WritesAnswer:
    return W.into(Writers(writes, **more), "failed", values_of=lambda write: values[write.site], match=_match)


def _sites(candidates: tuple[W.Candidate, ...]) -> list[str]:
    return [one.write.site for one in candidates]


def test_into_reads_the_maps_value_fit_as_given():
    lit, closed, other = (Write("w1", WriteValue("literal")), Write("w2", WriteValue("runtime", E.Name("x"))),
                          Write("w3", WriteValue("runtime", E.Name("y"))))
    got = _into(lit, closed, other, values={"w1": Values(True, (), (("p1", A),)),
                                            "w2": Values(False, (), (("bind-runner-reads-only", A),)),
                                            "w3": Values(None, ("value runtime",))})
    assert _sites(got.fits) == ["w1"] and got.fits[0].premises == (("p1", A),)
    assert _sites(got.ruled_out) == ["w2"] and got.ruled_out[0].premises == (("bind-runner-reads-only", A),)
    assert _sites(got.unknown) == ["w3"] and got.unknown[0].reasons == ("value runtime",)


def test_a_passthrough_is_unknown_naming_its_attribute_for_origin():
    got = _into(Write("w1", WriteValue("passthrough", attr="JobSpec.jobStatus")), values={"w1": Values(None)})
    assert got.unknown[0].reasons == (W.PASSTHROUGH, "JobSpec.jobStatus")


def test_a_template_that_gives_v_fits_and_one_that_cannot_is_ruled_out_where_stored_as_rendered():
    """The real core.texts.match on a real f-string Template: "failed: {why}" cannot give "failed" (no ': '), so with
    every flush as-stored the Write is ruled out; "failed: disk" would match."""
    plain = Write("w1", WriteValue("runtime", TEMPLATE))
    got = _into(plain, values={"w1": Values(None)})
    assert _sites(got.ruled_out) == ["w1"] and got.ruled_out[0].reasons == (W.TEMPLATE_CANNOT_GIVE,)
    fits = W.into(Writers((plain,)), "failed: disk", values_of=lambda write: Values(None), match=_match)
    assert _sites(fits.fits) == ["w1"]
    # a line break inside a hole's text still matches (re.S, R1568)
    breaks = W.into(Writers((plain,)), "failed: a\nb", values_of=lambda write: Values(None), match=_match)
    assert _sites(breaks.fits) == ["w1"]


def test_a_hole_less_template_that_matches_fits():
    """match gives {} for a hole-less Template that matches: tested by `is None`, never by truthiness."""
    whole = Write("w1", WriteValue("runtime", E.Template("fstring", (E.Literal("failed"),), None, ())))
    assert _sites(_into(whole, values={"w1": Values(None)}).fits) == ["w1"]


def test_a_no_match_through_a_transforming_or_unread_flush_is_unknown_never_ruled_out():
    """R1567 1: a truncating flush stores a prefix of the rendered template, so V can fail the whole-template match
    though this Write wrote it; the Write stays unknown, naming the transform or the cause."""
    truncated = Write("w1", WriteValue("runtime", TEMPLATE), persisted_by=(Entry("s1", "transformed",
                                                                               ("truncate:6",)),))
    unread = Write("w2", WriteValue("runtime", TEMPLATE), persisted_by=(Entry("s1", "unknown"),))
    opened = Write("w3", WriteValue("runtime", TEMPLATE), persisted_open=({"cause": "not-read-yet"},))
    none = Write("w4", WriteValue("runtime", TEMPLATE), persisted_by=())
    got = _into(truncated, unread, opened, none, values={one: Values(None) for one in ("w1", "w2", "w3", "w4")})
    assert got.ruled_out == ()
    assert [one.reasons for one in got.unknown] == [
        (W.TEMPLATE_CANNOT_GIVE, W.FLUSH_TRANSFORMED, "truncate:6"), (W.TEMPLATE_CANNOT_GIVE, W.FLUSH_UNKNOWN),
        (W.TEMPLATE_CANNOT_GIVE, W.FLUSH_OPEN, "not-read-yet"), (W.TEMPLATE_CANNOT_GIVE, W.NO_FLUSH)]
    # R1571: an SQL Write is never taken as stored as rendered (a bind may be truncated on its way): unknown, never
    # ruled out
    sql = Write("w5", WriteValue("runtime", TEMPLATE), kind="update", statement="st1", persisted_by=())
    got = _into(sql, values={"w5": Values(None)})
    assert got.ruled_out == () and got.unknown[0].reasons == (W.TEMPLATE_CANNOT_GIVE, W.SQL_BIND_NOT_TRACED)


def test_the_lists_completeness_and_census_premises_ride_apart_from_a_candidates_own():
    """R1569 1: the answer's premises, and its assumptions beside them, back the list's completeness; a Candidate
    carries its own Write's."""
    got = _into(Write("w1", WriteValue("literal")), values={"w1": Values(True, (), (("p1", A),))}, complete=False,
                premises=("walked-past-stores",), opened=("an open store",), unresolved=("C",))
    assert (got.complete, got.premises, got.opened, got.unresolved) == (
        False, ("walked-past-stores",), ("an open store",), ("C",))
    assert got.fits[0].premises == (("p1", A),) and got.assumed == (("subclasses-in-corpus", A),)


def test_the_statement_half_rests_on_no_store():
    """R1666, R1693: which statement wrote the row reads its own causes and its own assumptions."""
    def answer(**more: Any) -> W.WritesAnswer:
        return _into(Write("w1", WriteValue("literal")), values={"w1": Values(True)}, **more)

    whole = answer(complete=False, opened=(P.WALKED_PAST_STORES,))
    assert whole.values_open == ("open-store",) and not whole.complete
    got = W.statement_list(whole)
    assert got.statements_complete and got.premises == ((P.WALKED_PAST_SQL, "holds"), ("rows-written-by-corpus", A))
    broken = W.statement_list(answer(opened=(P.WALKED_PAST_SQL,), statements_open=(P.WALKED_PAST_SQL,)))
    assert not broken.statements_complete and broken.premises[0] == (P.WALKED_PAST_SQL, "broken")
    # nothing checked the premise: the map names the cause and no census says broken
    unchecked = W.statement_list(answer(opened=("premises not checked",), statements_open=(P.WALKED_PAST_SQL,)))
    assert unchecked.premises[0] == (P.WALKED_PAST_SQL, None)
    # a class not resolved: a hit on it may write the attribute after all, so no verdict, never holds (R1719 1)
    unsure = W.statement_list(answer(unresolved=("C",), statements_open=("unresolved-class",)))
    assert unsure.premises[0] == (P.WALKED_PAST_SQL, None)


def test_not_out_takes_the_movers_as_given_and_rules_out_those_that_cannot_run():
    a, b, c, d = (Write(s, WriteValue("literal"), kind="update", statement=s) for s in ("m1", "m2", "m3", "d1"))
    movers = Movers((Mover(a, "updates", Verdict(True)), Mover(b, "updates", Verdict(False, ("where",), (("k", A),))),
                     Mover(c, "deletes", Verdict(None, ("its statement is not held",)), ("cond",))), dropped=(d,))
    got = W.not_out(movers)
    assert _sites(got.fits) == ["m1"] and _sites(got.unknown) == ["m3"] and _sites(got.ruled_out) == ["m2"]
    assert got.ruled_out[0].reasons == (W.CANNOT_RUN, "where") and got.ruled_out[0].premises == (("k", A),)
    assert got.unknown[0].verb == "deletes" and got.unknown[0].conditions == ("cond",)
    assert (got.reading, got.complete, got.opened, got.dropped) == (W.NOT_OUT, False, ("sql writes not read",), (d,))
    assert got.assumed == (("subclasses-in-corpus", A),)  # with those a drop and a mover that cannot run rest on
    half = W.not_out(Movers((), statements_open=("open-sql-write",)))  # a DELETE on a table not read
    assert (half.statements_open, half.values_open) == (("open-sql-write",), ("open-store",))
    assert half.statements_assumed == (("rows-written-by-corpus", A),)
    assert W.writes_of([got]) == (a, c)
    # an empty condition list says "none" only where the map read the conditions
    assert got.conditions_read and not W.not_out(Movers((), conditions_read=False)).conditions_read
    assert not _into(values={}).conditions_read


@pytest.mark.xfail(strict=True, reason="keys v0.45.32 renames walked-past-* to no-walked-past-* (the map's next build)")
def test_the_maps_causes_are_the_contracts_closed_list_in_its_order():
    """Contract v0.10.10 (1) names writers-open's reasons as the map's lists do, sql-not-read apart, which a reader over
    a dump never gives.  Under the older names every open list is a contract error (positive.stop), so no result."""
    statements = tuple(one for one in MW.STATEMENT_CAUSES if one != MW.SQL_UNREAD)
    store = Write("w1", WriteValue("runtime"))
    assert MW.values_open(statements, [store], MW.PREMISES) == CT.OPEN_REASONS
    assert set(MW.PREMISES) == set(CT.WRITE_PREMISES)


# --- through the map's reader over a dump (R1566; M3 row 2) -----------------------------------------------------------

_MODULE = K.Module(K.Corpus("fixture", "wpkg"), "wpkg/m.py")
_SPEC, _CHILD = K.DefKey(_MODULE, "Spec"), K.DefKey(_MODULE, "Child")
_STATUS, _NOTE = K.AttributeKey(_SPEC, "status"), K.AttributeKey(_SPEC, "note")
_TABLE = SK.TableKey("specs")
_COLUMN = SK.ColumnKey(_TABLE, "status")


def _span(line: int) -> K.Span:
    return K.Span(_MODULE, line, 0, line, 9)


def _fragment() -> SimpleNamespace:
    """What a dump holds of a class, its child, the stores on them and two statements on their table, by JSON's text:

    3 self.status = "failed"; 4 self.status = f"failed: {why}"; 5 (Child) self.status = "late"; 6 self.note = "failed";
    20 UPDATE specs SET status=:s WHERE status='new', :s one of failed / done; 21 DELETE FROM specs WHERE id=:id."""
    flush = SK.StatementKey(K.SiteKey(_span(9), "call"), SK.digest("flush"))

    def store(line: int, scope: K.DefKey, attribute: K.AttributeKey, value: MW.WriteValue) -> MW.Write:
        return MW.Write(_span(line), scope, attribute, None, "assign", value,
                        persisted_by=(MW.PersistedEntry(flush, kind="as-stored"),), persisted_open=())  # fmt: skip

    def literal(text: str) -> MW.WriteValue:
        return MW.WriteValue("literal", E.Constant(text, "str"))

    writes = [store(3, K.DefKey(_MODULE, "Spec.fail"), _STATUS, literal("failed")),
              store(4, K.DefKey(_MODULE, "Spec.why"), _STATUS, MW.WriteValue("runtime", TEMPLATE)),
              store(5, K.DefKey(_MODULE, "Child.late"), K.AttributeKey(_CHILD, "status"), literal("late")),
              store(6, K.DefKey(_MODULE, "Spec.fail"), _NOTE, literal("failed"))]  # fmt: skip
    statements = []
    for line, text, kind in ((20, "UPDATE specs SET status=:s WHERE status='new'", "update"),
                             (21, "DELETE FROM specs WHERE id=:id", "delete")):  # fmt: skip
        site = K.SiteKey(_span(line), "call")
        read = read_statement(SK.StatementKey(site, SK.digest(text)), text, (), lambda column: None)
        statements.append(read)
        value = MW.WriteValue("runtime", bind=":s", bind_values=MW.BindValues((E.Constant("failed", "str"),
                                                                          E.Constant("done", "str")), True))
        writes.append(MW.Write(site, K.DefKey(_MODULE, "anywhere"), None, None, kind,
                               value if kind == "update" else MW.WriteValue("runtime"),
                               columns=(_COLUMN,) if kind == "update" else (), table=_TABLE, statement=read.key,
                               persisted_open=()))  # fmt: skip
    premises = [P.Premise(P.WALKED_PAST_STORES, "fails", 1, (P.Hit("p.py", 3, "assign", "w", "class", "status",
                                                                   (_SPEC,)),)),
                P.Premise(P.WALKED_PAST_SQL, "holds", 1)]  # fmt: skip
    families = [WR.ClassFamily(_SPEC, (_SPEC,), (_SPEC, _CHILD)), WR.ClassFamily(_CHILD, (_CHILD, _SPEC), (_CHILD,))]
    held = {"writes": [MW.write_json(one) for one in writes],
            "write_premises": [P.premise_json(one) for one in premises],
            "spec_columns": [SC.spec_column_json(SC.SpecColumn(_STATUS, _COLUMN, SC.ROW))],
            "class_families": [WR.family_json(one) for one in families],
            "statements": [statement_json(one) for one in statements]}  # fmt: skip
    return SimpleNamespace(keys_schema=KEYS_SCHEMA, **json.loads(json.dumps(held)))


def _lines(candidates: tuple[W.Candidate, ...]) -> list[int]:
    return sorted(getattr(one.write.site, "span", one.write.site).line for one in candidates)


def test_into_through_the_maps_reader_over_a_dump():
    reader = PV.WritesReader.of_fragment(_fragment())
    got = W.into(reader.writers_of(_STATUS), "failed", values_of=reader.values_of, match=_match)
    assert (_lines(got.fits), _lines(got.unknown), _lines(got.ruled_out)) == ([3, 20], [], [4, 5])  # 6 is note's
    by_line = {getattr(one.write.site, "span", one.write.site).line: one for one in (*got.fits, *got.ruled_out)}
    assert by_line[20].premises == (("bind-runner-reads-only", A),) and by_line[3].premises == ()
    assert by_line[4].reasons == (W.TEMPLATE_CANNOT_GIVE,)
    # the walked-past store keeps the list open, and that stays the list's, never a candidate's
    assert not got.complete and P.WALKED_PAST_STORES in got.opened and P.WALKED_PAST_STORES in got.premises
    # the two halves as the map gives them: the fragment holds no archive facts, so who else writes is not known
    said = reader.writers_of(_STATUS)
    assert (got.statements_open, got.values_open) == (said.statements_open, said.values_open)
    assert got.statements_open == ("outside-not-read",) and got.values_open[-1] == P.WALKED_PAST_STORES
    assert W.statement_list(got).premises == ((P.WALKED_PAST_SQL, "holds"), *said.statements_assumed)
    late = W.into(reader.writers_of(_STATUS), "failed: disk", values_of=reader.values_of, match=_match)
    assert _lines(late.fits) == [4]


def test_not_out_through_the_maps_reader_over_a_dump():
    reader = PV.WritesReader.of_fragment(_fragment())
    got = W.not_out(reader.moving_off(_STATUS, "failed"))
    # 3 writes only V, so the map drops it; 20 runs on a row at 'new' alone, so it cannot move one at V
    assert [one.site.line for one in got.dropped] == [3] and _lines(got.ruled_out) == [20]
    assert _lines(got.fits + got.unknown) == [4, 5, 21]
    assert {one.verb for one in got.fits + got.unknown if one.write.kind == "delete"} == {MV.VERBS["delete"]}
    assert not got.conditions_read and all(not one.conditions for one in got.fits)  # not read, so not "none"
    held = PV.WritesReader.of_fragment(_fragment(), view=SimpleNamespace())
    assert W.not_out(held.moving_off(_STATUS, "failed")).conditions_read
    at_new = W.not_out(reader.moving_off(_STATUS, "new"))
    assert 20 in _lines(at_new.fits + at_new.unknown) and _lines(at_new.ruled_out) == []


def test_a_class_the_build_read_no_family_of_is_refused_not_answered():
    reader = PV.WritesReader.of_fragment(_fragment())
    with pytest.raises(LookupError):
        reader.writers_of(K.AttributeKey(K.DefKey(_MODULE, "Other"), "status"))
