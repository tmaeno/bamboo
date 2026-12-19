"""PLACE (bamboo.querier.place), increment P-a: candidates by file, logger name and level (B.6 (i-a)).

The fixtures mirror the map's records at 25bf4467 (PrintKey, PrintSite, LogFile, LogFiles, Names) so mypy holds them
to P-a's Protocols; no real print, file or name.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Optional, Union

from bamboo.querier import logrecords as L
from bamboo.querier import place as P


@dataclass(frozen=True)
class PrintKey:
    site: str
    logger: Union[str, int, None]
    template: int = 0


@dataclass(frozen=True)
class PrintSite:
    key: PrintKey
    level: str
    template: Any = None
    premises: tuple[str, ...] = ()


@dataclass(frozen=True)
class LogFile:
    file: str
    how: str


@dataclass(frozen=True)
class LogFiles:
    files: tuple[LogFile, ...]
    premises: tuple[tuple[str, str], ...] = ()
    reasons: tuple[str, ...] = ()


class Names(NamedTuple):
    names: frozenset[str]
    premises: tuple[str, ...] = ()


def _record(cuts=(("panda.log.X", "INFO", "m"),), log: str = "panda-x.log", kind: str = "formed") -> L.Record:
    return L.Record(L.Token("q0", 1, "records-r1.jsonl", 1), "m1", log, log, 0, "head", (), False, kind,
                    datetime.datetime(2026, 12, 1, 10) if cuts else None, tuple(cuts), (), None)


@dataclass
class Map:
    files: dict[str, Optional[LogFiles]] = field(default_factory=dict)
    names: dict[str, Optional[Names]] = field(default_factory=dict)

    def files_of(self, site: Any) -> Optional[LogFiles]:
        return self.files.get(site)

    def line_names_of(self, key: Any) -> Optional[Names]:
        return self.names.get(key.logger)


def _p(site: str = "s1", logger: Union[str, int, None] = "lg", level: str = "INFO") -> PrintSite:
    return PrintSite(PrintKey(site, logger), level)


FOLLOWED = LogFiles((LogFile("panda-x.log", "followed"),), (("handlers-read", "assumed"),))


def test_a_followed_file_list_filters_and_names_its_premise():
    m = Map({"s1": FOLLOWED, "s2": LogFiles((LogFile("panda-y.log", "followed"),))},
            {"lg": Names(frozenset({"panda.log.X"}))})
    got = P.candidates(_record(), [_p("s1"), _p("s2")], m.files_of, m.line_names_of)
    assert [c.print.key.site for c in got] == ["s1"]
    assert got[0].premises == (("handlers-read", "assumed"),) and got[0].widenings == ()


def test_a_partly_found_list_keeps_the_print_for_any_file_and_says_so():
    m = Map({"s1": LogFiles((LogFile("panda-y.log", "partly"),), reasons=("a path not followed",))},
            {"lg": Names(frozenset({"panda.log.X"}))})
    (c,) = P.candidates(_record(), [_p()], m.files_of, m.line_names_of)
    assert c.widenings == ("files: partly", "files reason: a path not followed")


def test_a_logger_handed_in_keeps_every_cut():
    rec = _record(cuts=(("panda.log.X", "INFO", "x: INFO     y"), ("panda.log.X: INFO     x", "INFO", "y")))
    (c,) = P.candidates(rec, [_p(logger=0)], Map({"s1": FOLLOWED}).files_of, Map().line_names_of)
    assert len(c.cuts) == 2 and c.widenings == ("logger: parameter",)


def test_the_names_narrow_the_cuts_and_a_print_no_cut_names_is_no_candidate():
    rec = _record(cuts=(("panda.log.X", "INFO", "x: INFO     y"), ("panda.log.X: INFO     x", "INFO", "y")))
    m = Map({"s1": FOLLOWED, "s2": FOLLOWED},
            {"lg": Names(frozenset({"panda.log.X"})), "other": Names(frozenset({"c"}))})
    got = P.candidates(rec, [_p("s1"), _p("s2", logger="other")], m.files_of, m.line_names_of)
    assert [c.print.key.site for c in got] == ["s1"] and got[0].cuts == (("panda.log.X", "INFO", "x: INFO     y"),)


def test_names_not_known_filter_nothing():
    (c,) = P.candidates(_record(), [_p()], Map({"s1": FOLLOWED}, {"lg": None}).files_of,
                        Map({"s1": FOLLOWED}, {"lg": None}).line_names_of)
    assert c.widenings == ("names: not known",)


def test_the_level_filters_and_unknown_filters_nothing():
    m = Map({"s1": FOLLOWED}, {"lg": Names(frozenset({"panda.log.X"}))})
    assert P.candidates(_record(), [_p(level="ERROR")], m.files_of, m.line_names_of) == ()
    (c,) = P.candidates(_record(), [_p(level="unknown")], m.files_of, m.line_names_of)
    assert c.cuts == (("panda.log.X", "INFO", "m"),)


def test_a_record_with_no_cut_is_filtered_by_file_only():
    m = Map({"s1": FOLLOWED}, {"lg": Names(frozenset({"zzz"}))})
    (c,) = P.candidates(_record(cuts=(), kind="stream"), [_p(level="ERROR")], m.files_of, m.line_names_of)
    assert c.cuts == ()


def test_no_file_answer_keeps_the_print_and_says_so():
    names = Map({}, {"lg": Names(frozenset({"panda.log.X"}))})
    (c,) = P.candidates(_record(), [_p()], Map().files_of, names.line_names_of)
    assert c.widenings[0] == "files: not known"


def test_a_makers_name_set_would_drop_every_pandalogger_line():
    # the names a line carries are "panda.log.<name>"; logger_names' maker-name set ({"X"}) holds none of them, so
    # P-a must be handed the map's line_names, never logger_names (R1164)
    maker_names = Map({"s1": FOLLOWED}, {"lg": Names(frozenset({"X"}))})
    assert P.candidates(_record(), [_p()], maker_names.files_of, maker_names.line_names_of) == ()
    line_names = Map({"s1": FOLLOWED}, {"lg": Names(frozenset({"panda.log.X"}))})
    assert len(P.candidates(_record(), [_p()], line_names.files_of, line_names.line_names_of)) == 1
