"""WRITES (bamboo.querier.writes), increment W-a: the candidates of both readings and their value fit (design
3.15.100; R1565 - R1569).

The unit tests hand in fakes of the map's answers (Writers, Movers, WriteValues); the Template tests run the map's real
core.texts.match on real core.expr Templates.  The wiring test through the map's reader over a dump waits for that
reader, M3's first item (R1566), and is held as a strict xfail.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import pytest

from bamboo.codemap.core import expr as E
from bamboo.querier import writes as W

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
    premises: tuple[str, ...] = ()

    def may_write(self, value: object) -> Optional[bool]:
        return self.may


@dataclass(frozen=True)
class Writers:
    writes: tuple[Write, ...]
    complete: bool = True
    premises: tuple[str, ...] = ("walked-past-stores",)
    opened: tuple[str, ...] = ()
    unresolved: tuple[Any, ...] = ()


@dataclass(frozen=True)
class Verdict:
    value: Optional[bool]
    reasons: tuple[str, ...] = ()
    premises: tuple[str, ...] = ()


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
    opened: tuple[str, ...] = ("sql writes not read",)
    unresolved: tuple[Any, ...] = ()
    dropped: tuple[Write, ...] = field(default=())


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
    got = _into(lit, closed, other, values={"w1": Values(True, (), ("p1",)),
                                            "w2": Values(False, (), ("bind-runner-reads-only",)),
                                            "w3": Values(None, ("value runtime",))})
    assert _sites(got.fits) == ["w1"] and got.fits[0].premises == ("p1",)
    assert _sites(got.ruled_out) == ["w2"] and got.ruled_out[0].premises == ("bind-runner-reads-only",)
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
    """R1569 1: the answer's premises back the list's completeness; a Candidate carries its own Write's."""
    got = _into(Write("w1", WriteValue("literal")), values={"w1": Values(True, (), ("p1",))}, complete=False,
                premises=("walked-past-stores",), opened=("an open store",), unresolved=("C",))
    assert (got.complete, got.premises, got.opened, got.unresolved) == (
        False, ("walked-past-stores",), ("an open store",), ("C",))
    assert got.fits[0].premises == ("p1",)


def test_not_out_takes_the_movers_as_given_and_rules_out_those_that_cannot_run():
    a, b, c, d = (Write(s, WriteValue("literal"), kind="update", statement=s) for s in ("m1", "m2", "m3", "d1"))
    movers = Movers((Mover(a, "updates", Verdict(True)), Mover(b, "updates", Verdict(False, ("where",), ("k",))),
                     Mover(c, "deletes", Verdict(None, ("its statement is not held",)), ("cond",))), dropped=(d,))
    got = W.not_out(movers)
    assert _sites(got.fits) == ["m1"] and _sites(got.unknown) == ["m3"] and _sites(got.ruled_out) == ["m2"]
    assert got.ruled_out[0].reasons == (W.CANNOT_RUN, "where") and got.ruled_out[0].premises == ("k",)
    assert got.unknown[0].verb == "deletes" and got.unknown[0].conditions == ("cond",)
    assert (got.reading, got.complete, got.opened, got.dropped) == (W.NOT_OUT, False, ("sql writes not read",), (d,))
    assert W.writes_of([got]) == (a, c)


@pytest.mark.xfail(strict=True, reason="R1566: the reader of writers_of / moving_off over a dump is M3's first item")
def test_wiring_through_the_maps_reader_over_a_dump():
    from bamboo.codemap.panda import view as PV

    PV.WritesReader  # noqa: B018 -- the reader M3 publishes; absent until then
