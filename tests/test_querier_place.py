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
    scope: Any = None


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


def test_the_print_index_keeps_what_candidates_keep_and_names_what_it_left_out():
    """R1272 1: the index's pool gives candidates() the same candidates as the whole list, in the dump's order; its
    removed premises (file bucket, then each cut name's) together with candidates()' own give the same keys as the
    whole list's removed -- the planted print whose files exclude the record among them."""
    m = Map({"s1": FOLLOWED, "s2": FOLLOWED,
             "s3": LogFiles((LogFile("panda-y.log", "followed"),), (("stream-process", "assumed"),)),
             "s4": LogFiles((LogFile("panda-y.log", "partly"),), reasons=("a path not followed",)),
             "s5": FOLLOWED, "s6": FOLLOWED},
            {"lg": Names(frozenset({"panda.log.X"}), ("pandalogger-logger-names",)),
             "other": Names(frozenset({"panda.log.Z"}), ("module-name",)), "none": None})
    prints = [_p("s1"), _p("s2", logger="other"), _p("s3"), _p("s4"), _p("s5", logger=0),
              _p("s6", logger="none", level="unknown"), _p("s1", level="ERROR")]
    index = P.PrintIndex(prints, m.files_of, m.line_names_of)
    for rec in (_record(), _record(cuts=(("panda.log.X", "INFO", "a"), ("panda.log.Y", "INFO", "b"))),
                _record(cuts=(), kind="stream"), _record(log="panda-y.log")):
        whole: list[tuple[str, Optional[str]]] = []
        want = P.candidates(rec, prints, m.files_of, m.line_names_of, removed=whole)
        pooled = index.pool(rec)
        assert [prints.index(p) for p in pooled] == sorted(prints.index(p) for p in pooled)  # the dump's order
        left: list[tuple[str, Optional[str]]] = index.removed(rec)
        got = P.candidates(rec, pooled, m.files_of, m.line_names_of, removed=left)
        assert [c.print for c in got] == [c.print for c in want]
        assert {k for k, _ in left} == {k for k, _ in whole}
    # the planted print (s3: files panda-y.log only) is left out of panda-x.log's pool and named
    assert _p("s3") not in index.pool(_record())
    assert ("stream-process", "assumed") in index.removed(_record())
    assert ("stream-process", "assumed") not in index.removed(_record(log="panda-y.log"))


# P-b1: match on each candidate's template; the fixtures' templates are regexes standing for the map's Templates,
# and match / filled mirror core/texts.py:424 and core/prints.py:418 in what they take and give

import re  # noqa: E402
from typing import Mapping, Sequence  # noqa: E402


def _match(template: Any, line: str, owner: Any) -> Optional[Mapping[Any, str]]:
    found = re.fullmatch(template, line, re.S)  # core.texts.match: a fullmatch under re.S
    return None if found is None else {(owner.site, i): v for i, v in enumerate(found.groups())}


def _fill(template: Any, logger: Any, carried: Optional[Sequence[Sequence[Any]]]) -> list[Any]:
    return [template] + [template + str(s[0]) for s in (carried or [])]


def _cand(site: str = "s1", logger: Union[str, int, None] = "lg", template: str = r"<jediTaskID=(\d+)> done",
          cuts=(("panda.log.X", "INFO", "<jediTaskID=1> done"),)) -> P.Candidate:
    return P.Candidate(PrintSite(PrintKey(site, logger), "INFO", template), tuple(cuts), (), ())


def test_a_kept_cuts_message_is_matched_against_the_print_as_built():
    (pl,) = P.placings(_record(), [_cand()], _match, _fill, None)
    assert pl.captures == {("s1", 0): "1"} and pl.how == "as built" and pl.template_index == 0


def test_only_the_cut_whose_message_matches_is_placed():
    cuts = (("panda.log.X", "INFO", "x: INFO     <jediTaskID=1> done"), ("panda.log.X: INFO     x", "INFO",
                                                                         "<jediTaskID=2> done"))
    (pl,) = P.placings(_record(), [_cand(cuts=cuts)], _match, _fill, None)
    assert pl.cut == cuts[1] and pl.captures == {("s1", 0): "2"}


def _no_fill(template: Any, logger: Any, carried: Optional[Sequence[Sequence[Any]]]) -> list[Any]:
    raise AssertionError("filled must not be called here")


def test_a_logger_not_known_is_read_as_the_dump_holds_it_never_filled_again():
    cand = _cand(logger="unknown")  # the dump's record: the valueless prefix hole and its twins, already filled
    (pl,) = P.placings(_record(), [cand], _match, _no_fill, [[r" \(retry\)"]])
    assert pl.template_index == 0 and pl.how == "as built: logger not known"


def test_a_parameter_logger_with_no_handed_record_gets_one_fill_named():
    (pl,) = P.placings(_record(), [_cand(logger=0)], _match, _fill, None)
    assert pl.how == "parameter: no handed record, one fill with no logger"


def test_a_record_with_no_cut_is_matched_by_its_head():
    rec = L.Record(L.Token("q0", 1, "r", 1), "m1", "panda_x_stdout.log", "panda_x_stdout.log", 0, "plain 7", (),
                   False, "stream", None, (), (), "stream file")
    (pl,) = P.placings(rec, [_cand(template=r"plain (\d+)", cuts=())], _match, _fill, None)
    assert pl.cut is None and pl.captures == {("s1", 0): "7"}


def test_every_print_a_record_matches_is_kept():
    got = P.placings(_record(), [_cand("s1"), _cand("s2"), _cand("s3", template="other")], _match, _fill, None)
    assert [p.print.key.site for p in got] == ["s1", "s2"]



def _rec_lines(first: str, *continuation: str) -> L.Record:
    return L.Record(L.Token("q0", 1, "r", 1), "m1", "panda-x.log", "panda-x.log", 0, "head", tuple(continuation),
                    False, "formed", None, (("panda.log.X", "ERROR", first),), (), None)


TRACE = ("Traceback (most recent call last):", '  File "/x.py", line 1, in f', "    g()", "ValueError: bad")


def test_a_format_exc_hole_spanning_lines_matches_the_whole_message():
    rec = _rec_lines("failed: Traceback (most recent call last):", *TRACE[1:])
    cand = _cand(template=r"failed: (.*)", cuts=rec.cuts)
    (pl,) = P.placings(rec, [cand], _match, _fill, None)
    assert pl.captures[("s1", 0)].endswith("ValueError: bad") and "\n" in pl.captures[("s1", 0)]


def test_an_exception_appended_traceback_matches_the_message_before_it():
    rec = _rec_lines("<jediTaskID=1> done", *TRACE)
    (pl,) = P.placings(rec, [_cand(cuts=rec.cuts)], _match, _fill, None)
    assert pl.captures == {("s1", 0): "1"}


def test_a_one_line_message_with_a_traceback_does_not_place_on_another_print():
    rec = _rec_lines("<jediTaskID=1> done", *TRACE)
    assert P.placings(rec, [_cand(template=r"other (\d+)", cuts=rec.cuts)], _match, _fill, None) == ()



# P-b2: a parameter logger filled per caller; the fixtures mirror core/prints.py:651 HandedCaller, :676 HandedLoggers
# and a Logger as filled takes it (prefix; core/prints.py:408 LoggerTexts)

@dataclass(frozen=True)
class HandedCaller:
    caller_site: str
    loggers: Optional[tuple[str, ...]]
    reasons: tuple[str, ...] = ()
    premises: tuple[str, ...] = ()


@dataclass(frozen=True)
class HandedLoggers:
    callers: tuple[HandedCaller, ...]
    complete: bool = True
    stops: tuple[str, ...] = ()
    premises: tuple[str, ...] = ()


@dataclass(frozen=True)
class MadeLogger:
    prefix: str


def _fill_prefix(template: Any, logger: Any, carried: Optional[Sequence[Sequence[Any]]]) -> list[Any]:
    # the dump's parameter record has a valueless prefix hole; filled puts the handed Logger's prefix in its place
    return [(logger.prefix if logger is not None else r"(?:.*?)") + template]


MADE = {"w1": MadeLogger(r"<jediTaskID=(\d+)> "), "w2": MadeLogger(r"<PandaID=(\d+)> ")}


def _param_cand(message: str) -> P.Candidate:
    return _cand(logger=1, template="done", cuts=(("panda.log.X", "INFO", message),))


def test_a_parameter_print_is_filled_per_caller_and_matches_the_logger_it_was_handed():
    handed = HandedLoggers((HandedCaller("c1", ("w1",)), HandedCaller("c2", ("w2",), premises=("callers-seen",))))
    got = P.placings(_record(), [_param_cand("<PandaID=7> done")], _match, _fill_prefix, None,
                     handed_of=lambda p, i: handed, logger_of=MADE.get)
    # the caller and the Logger key it hands are keys on the placement; how holds no key's text
    assert [(pl.captures, pl.how, pl.caller, pl.handed) for pl in got] == [
        ({("s1", 0): "7"}, "parameter: caller (premises callers-seen)", "c2", "w2")]


def test_a_caller_whose_loggers_are_not_known_gives_one_fill_named_by_its_reasons():
    handed = HandedLoggers((HandedCaller("c1", None, ("argument-not-followed",)),))
    (pl,) = P.placings(_record(), [_param_cand("<PandaID=7> done")], _match, _fill_prefix, None,
                       handed_of=lambda p, i: handed, logger_of=MADE.get)
    assert pl.how == "parameter: caller's loggers not known (argument-not-followed)"


def test_callers_not_complete_add_one_fill_named_by_their_stops():
    handed = HandedLoggers((HandedCaller("c1", ("w1",)),), complete=False, stops=("callers-unread",))
    got = P.placings(_record(), [_param_cand("<PandaID=7> done")], _match, _fill_prefix, None,
                     handed_of=lambda p, i: handed, logger_of=MADE.get)
    assert [pl.how for pl in got] == ["parameter: callers not complete (callers-unread)"]



def test_a_list_complete_through_a_premise_names_it_on_every_placement():
    handed = HandedLoggers((HandedCaller("c1", ("w2",)),), complete=True, premises=("callers-seen",))
    (pl,) = P.placings(_record(), [_param_cand("<PandaID=7> done")], _match, _fill_prefix, None,
                       handed_of=lambda p, i: handed, logger_of=MADE.get)
    assert pl.how == "parameter: caller (list complete through callers-seen)" and (pl.caller, pl.handed) == ("c1", "w2")


# line_names_of_logger answers the same Names as line_names (the NamedTuple fixture above, panda/loggers.py:348)
NAMES: dict[str, Optional[Names]] = {"w1": Names(frozenset({"panda.log.X"}), ("pandalogger-logger-names",)),
                                     "w2": None}
TWO = HandedLoggers((HandedCaller("c1", ("w1",)), HandedCaller("c2", ("w2",))))


def _pb2(cand: P.Candidate, rec: Optional[L.Record] = None, names: bool = True) -> tuple[P.Placed, ...]:
    return P.placings(rec or _record(), [cand], _match, _fill_prefix, None, handed_of=lambda p, i: TWO,
                      logger_of=MADE.get, names_of_logger=NAMES.get if names else None)


def _cut(name: str, message: str) -> P.Candidate:
    return _cand(logger=1, template="done", cuts=((name, "INFO", message),))


def test_a_handed_loggers_line_names_narrow_its_fill_to_the_cuts_that_carry_one():
    """P-b2 (B.6 (i-a), 3.15.74): a per-caller fill is matched only on the cuts whose name its handed Logger's lines
    carry, the placement naming the names' premises; names not known, or a record with no cut, narrow nothing.  TWO's
    list is complete, so every fill drawn from it also names callers-seen (its binding, 3.15.87)."""
    (pl,) = _pb2(_cut("panda.log.X", "<jediTaskID=7> done"))
    assert (pl.handed, pl.captures, pl.premises) == ("w1", {("s1", 0): "7"}, ("callers-seen",
                                                                             "pandalogger-logger-names"))
    # a cut w1's lines do not carry: w1's fill is not tried there (with no names asked it places)
    assert _pb2(_cut("panda.log.Y", "<jediTaskID=7> done")) == ()
    assert [pl.handed for pl in _pb2(_cut("panda.log.Y", "<jediTaskID=7> done"), names=False)] == ["w1"]
    # w2's names are not known: its fill is matched on any cut and names no names premise, only its binding
    (pl,) = _pb2(_cut("panda.log.Y", "<PandaID=8> done"))
    assert (pl.handed, pl.premises) == ("w2", ("callers-seen",))
    # a record with no cut (its head matched whole) narrows nothing
    head = L.Record(L.Token("q0", 1, "records-r1.jsonl", 1), "m1", "panda-x.log", "panda-x.log", 0,
                    "<jediTaskID=7> done", (), False, "formed", None, (), (), None)
    (pl,) = _pb2(_cand(logger=1, template="done", cuts=()), rec=head)
    assert (pl.handed, pl.cut, pl.premises) == ("w1", None, ("callers-seen",))


def _sole_all(template: Any, line: str, owner: Any) -> frozenset[Any]:
    return frozenset(_match(template, line, owner) or {})


def test_a_fill_the_names_emptied_puts_their_premise_on_the_tie_and_the_run():
    """R1266 1: A's fill is not tried on a cut its names lack, B places alone, and the tie and the run resting on B's
    placement name A's names premise and A's binding (callers-seen: TWO is complete, 3.15.87); Placed.premises stays
    the survivor's own (B was not narrowed: its binding only)."""
    rec = _record()
    removed: list[tuple[str, Optional[str]]] = []
    placed = P.placings(rec, [_cut("panda.log.Y", "<PandaID=7> done")], _match, _fill_prefix, None,
                        handed_of=lambda p, i: TWO, logger_of=MADE.get, sole=_sole_all, names_of_logger=NAMES.get,
                        removed=removed)
    assert [(pl.handed, pl.premises) for pl in placed] == [("w2", ("callers-seen",))]
    keys = tuple(dict.fromkeys(k for k, _ in removed))
    assert keys == ("callers-seen", "pandalogger-logger-names")
    held = P.tie(rec, placed, [TASK], _laid(jeditaskid=7), lambda pl, hole, column: (("held-b", None),),
                 narrowed=tuple(dict.fromkeys(removed)), key_premises=())
    assert held.tied and held.premises == ("held-b", "callers-seen", "pandalogger-logger-names")
    (run,) = P.runs([(rec, placed)], narrowed={rec: keys})
    assert run.premises == keys
    # nothing dropped names only what the fills' being every one rests on (TWO complete: callers-seen, R1383 B);
    # the defaults collect and carry nothing
    kept: list[tuple[str, Optional[str]]] = []
    P.placings(rec, [_cut("panda.log.X", "<jediTaskID=7> done")], _match, _fill_prefix, None,
               handed_of=lambda p, i: TWO, logger_of=MADE.get, names_of_logger=NAMES.get, removed=kept)
    assert kept == [("callers-seen", None)]
    assert P.tie(rec, placed, [TASK], _laid(jeditaskid=7), lambda pl, hole, column: (("held-b", None),),
                 key_premises=()).premises == (
        "held-b", "callers-seen")
    assert P.runs([(rec, placed)])[0].premises == ("callers-seen",)


def test_a_candidate_dropped_by_names_or_by_files_puts_their_premises_in_removed():
    """R1266 1, P-a: a print the names drop gives their premises, one the filtering files drop gives the files
    answer's premises; a tie on the placements left names them."""
    m = Map({"s1": FOLLOWED, "s2": FOLLOWED,
             "s3": LogFiles((LogFile("panda-y.log", "followed"),), (("stream-process", "assumed"),))},
            {"lg": Names(frozenset({"panda.log.X"}), ("pandalogger-logger-names",)),
             "other": Names(frozenset({"panda.log.Z"}), ("pandalogger-logger-names",))})
    removed: list[tuple[str, Optional[str]]] = []
    got = P.candidates(_record(), [_p("s1"), _p("s2", logger="other"), _p("s3")], m.files_of, m.line_names_of,
                       removed=removed)
    assert [c.print.key.site for c in got] == ["s1"]
    assert removed == [("pandalogger-logger-names", None), ("stream-process", "assumed")]
    tied = P.tie(_at(1), [_two()], [TASK, DATASET], _laid(jeditaskid=7, datasetid=3), _holds_by_place,
                 narrowed=tuple(dict.fromkeys(removed)), key_premises=())
    assert tied.premises == ("held-0", "held-1", "pandalogger-logger-names", "stream-process")
    # 3.15.97: the narrowing's "assumed" reaches Tie.verdicts; the census key and the bare holds keys do not
    assert tied.verdicts == (("stream-process", "assumed"),)
    none: list[tuple[str, Optional[str]]] = []
    P.candidates(_record(), [_p("s1")], m.files_of, m.line_names_of, removed=none)
    assert none == []


def test_a_tie_names_the_premises_its_one_placement_rests_on():
    """R1268 2: the print's own premise (module-stores-seen) rides its placement into the tie, after the holds'."""
    base = _cand(cuts=(("panda.log.X", "INFO", "<jediTaskID=7> done"),))
    cand = P.Candidate(base.print, base.cuts, (), (("module-stores-seen", None),))
    (pl,) = P.placings(_record(), [cand], _match, _fill, None, sole=_sole_all)
    assert pl.premises == ("module-stores-seen",)
    got = P.tie(_record(), [pl], [TASK], _laid(jeditaskid=7), lambda pl, hole, column: (("held", None),),
                key_premises=())
    assert got.tied and got.premises == ("held", "module-stores-seen")


# Designs 3.15.91, 3.15.96 and 3.15.97: key_premises, Tie.verdicts and the conflict rule.

from bamboo.codemap.core import view as CV  # noqa: E402
from bamboo.querier import positive as POS  # noqa: E402

AS = CV.CENSUS_ASSUMED
IDENTITY_PAIRS = (("schema-is-stamped-ddl", AS), ("identity-names-one-object", AS))


def _driver_pairs(tie: P.Tie) -> tuple[tuple[str, Optional[str]], ...]:
    """positive.stand's pairs as DRIVER builds them (3.15.92), for a tie resting on no census and no premise_facts
    key (DRIVER is not built): each key's verdict from Tie.verdicts, else None."""
    assert not set(tie.premises) & set(CV.CENSUS_PREMISE_KEYS)
    verdicts = dict(tie.verdicts)
    return tuple((key, verdicts.get(key)) for key in tie.premises)


def _marked(*premises: tuple[str, Optional[str]], files: Optional[LogFiles] = None) -> P.Placed:
    """The one placement of a <jediTaskID=7> line, its candidate resting on *premises* and, with *files*, on that
    files answer as candidates() reads it."""
    cuts = (("panda.log.X", "INFO", "<jediTaskID=7> done"),)
    rec, base = _record(cuts), _cand(cuts=cuts)
    if files is not None:
        m = Map({"s1": files})
        (base,) = P.candidates(rec, [base.print], m.files_of, m.line_names_of)
    cand = P.Candidate(base.print, base.cuts, base.widenings, (*base.premises, *premises))
    (pl,) = P.placings(rec, [cand], _match, _fill, None, sole=_sole_all)
    return pl


def test_a_tie_carries_key_premises_after_the_others_each_once_and_a_refused_tie_none():
    """3.15.91 / 3.15.96: key_premises' keys come after the holds', the placement's and the narrowings', each once;
    every producer verdict reaches Tie.verdicts in Tie.premises' order; a refused tie names neither key_premises'
    keys nor their verdicts."""
    pl = _marked(("module-stores-seen", None))

    def holds(pl: Any, hole: Any, column: Any) -> tuple[tuple[str, Optional[str]], ...]:
        return (("annotation-holds", AS),)

    got = P.tie(_record(), [pl], [TASK], _laid(jeditaskid=7), holds, narrowed=(("stream-process", AS),),
                key_premises=(*IDENTITY_PAIRS, ("annotation-holds", AS)))
    assert got.tied and got.premises == ("annotation-holds", "module-stores-seen", "stream-process",
                                         "schema-is-stamped-ddl", "identity-names-one-object")
    assert got.verdicts == (("annotation-holds", AS), ("stream-process", AS), *IDENTITY_PAIRS)
    refused = P.tie(_record(), [pl], [TASK], _laid(jeditaskid=8), holds, narrowed=(("stream-process", AS),),
                    key_premises=IDENTITY_PAIRS)
    assert (refused.tied, refused.why) == (False, P.NOT_COVERED)
    assert refused.premises == ("module-stores-seen", "stream-process")
    assert refused.verdicts == (("stream-process", AS),)


def test_a_tie_on_a_followed_files_placement_carries_its_verdict_and_stands_under_0_10_8():
    """3.15.97 1: the followed-files answer's handlers-read "assumed" rides the placement (Placed.verdicts) into
    Tie.verdicts, so DRIVER's pairs (3.15.92) stand under 0.10.8 as closed-by-assumption; under 0.10.6 the identity
    keys are not listed and withhold."""
    pl = _marked(files=FOLLOWED)
    assert pl.premises == ("handlers-read",) and pl.verdicts == (("handlers-read", AS),)
    got = P.tie(_record(), [pl], [TASK], _laid(jeditaskid=7), lambda pl, hole, column: (("annotation-holds", AS),),
                key_premises=IDENTITY_PAIRS[:1])
    assert got.verdicts == (("annotation-holds", AS), ("handlers-read", AS), ("schema-is-stamped-ddl", AS))
    pairs = _driver_pairs(got)
    assert POS.stand(pairs, None, {}, "0.10.8") == POS.Standing(
        True, ("annotation-holds", "handlers-read", "schema-is-stamped-ddl"), (), ())
    assert POS.stand(pairs, None, {}, "0.10.6").withheld == (
        ("annotation-holds", POS.UNLISTED_ASSUMED), ("schema-is-stamped-ddl", POS.UNLISTED_ASSUMED))


def test_a_non_census_key_bare_in_one_source_and_assumed_in_another_raises():
    """3.15.97 2: a key a source names bare counts as None, never as no opinion; premise_facts keys (mcp-dated) stay
    under the rule -- only census keys are exempt (R1544 2)."""
    import pytest

    pl = _marked(("annotation-holds", None))
    with pytest.raises(P.VerdictConflict):
        P.tie(_record(), [pl], [TASK], _laid(jeditaskid=7), lambda pl, hole, column: (("annotation-holds", AS),),
              key_premises=())
    with pytest.raises(P.VerdictConflict):
        P.tie(_record(), [_marked(("mcp-dated", None))], [TASK], _laid(jeditaskid=7), _no_premises,
              narrowed=(("mcp-dated", AS),), key_premises=())
    with pytest.raises(P.VerdictConflict):  # a refused tie unions its sources by the same rule
        P.tie(_record(), [pl], [TASK], _laid(jeditaskid=8), _no_premises, narrowed=(("annotation-holds", AS),),
              key_premises=())
    assert P.union_verdicts((("k", AS),), (("k", AS), ("j", None))) == (("k", AS), ("j", None))


def _no_premises(pl: Any, hole: Any, column: Any) -> tuple[tuple[str, Optional[str]], ...]:
    return ()


def test_no_census_key_conflicts_or_reaches_the_verdicts():
    """3.15.97 2 (R1544 1): a census key's producer verdict is never read (DRIVER takes census_premise_of), so every
    key of the imported CENSUS_PREMISE_KEYS -- "holds" in one source, bare in another -- neither raises nor reaches
    Tie.verdicts, and stays in Tie.premises."""
    assert len(CV.CENSUS_PREMISE_KEYS) >= 14
    for key in sorted(CV.CENSUS_PREMISE_KEYS):
        assert P.union_verdicts(((key, CV.CENSUS_HOLDS),), ((key, None),), ((key, CV.CENSUS_BROKEN),)) == ()
        pl = _marked((key, CV.CENSUS_HOLDS))
        assert pl.premises == (key,) and pl.verdicts == ()
        got = P.tie(_record(), [pl], [TASK], _laid(jeditaskid=7), lambda pl, hole, column, key=key: ((key, None),),
                    narrowed=((key, AS),), key_premises=())
        assert got.tied and got.premises == (key,) and got.verdicts == ()


# P-d1: runs.  Placed records are made directly; a template's prefix holds core.expr's real Literal / Hole (runs
# tells them apart by isinstance, R1195), and the HoleKey fake mirrors core/texts.py's (only what runs reads).

from bamboo.codemap.core import expr as E  # noqa: E402


def Lit(text: str) -> E.Literal:
    return E.Literal(text)


def Hole(value: Any) -> E.Hole:
    return E.Hole(None if value is None else E.Name(value))


@dataclass(frozen=True)
class Tpl:
    prefix: tuple[Any, ...] = ()


@dataclass(frozen=True)
class HK:
    template: Any
    in_prefix: bool
    index: int


MARKED_T = Tpl((Lit("<jediTaskID="), Hole("tid"), Lit("> ")))


def _placed(logger: Union[str, int, None] = "lg", tid: str = "1", sole: bool = True, template: Any = MARKED_T,
            handed: Any = None, site: str = "s1") -> P.Placed:
    key = PrintKey(site, logger)
    hole = HK(key, True, 0)
    return P.Placed(PrintSite(key, "INFO", None), None, {hole: tid}, 0, "as built", None, handed, template,
                    frozenset({hole}) if sole else frozenset())


def _at(minute: int, machine: str = "m1", log: str = "panda-x.log", offset: int = 0) -> L.Record:
    return L.Record(L.Token("q0", 1, "records-r1.jsonl", 1), machine, log, log, offset, "head", (), False, "formed",
                    datetime.datetime(2026, 12, 1, 10, minute), (), (), None)


def test_lines_sharing_a_loggers_mark_on_one_machine_and_file_are_one_run_resting_on_f39():
    got = P.runs([(_at(5), [_placed(tid="1")]), (_at(1), [_placed(tid="1")]), (_at(3), [_placed(tid="2")])])
    assert [(r.mark, [rec.time.minute for rec, _ in r.lines]) for r in got] == [
        (((0, "1"),), [1, 5]), (((0, "2"),), [3])]
    one = got[0]
    assert one.rules == (P.F39,) and one.passes == P.ONE_OR_MORE and one.alone is None and one.logger == "lg"
    assert one.span == (datetime.datetime(2026, 12, 1, 10, 1), datetime.datetime(2026, 12, 1, 10, 5))


def test_a_mark_groups_by_its_logger_machine_and_file_never_by_its_spelling():
    got = P.runs([(_at(1), [_placed(logger="lg")]), (_at(2), [_placed(logger="other")]),
                  (_at(3, machine="m2"), [_placed()]), (_at(4, log="panda-y.log"), [_placed()])])
    assert len(got) == 4 and all(len(r.lines) == 1 and r.alone is None for r in got)


def test_a_line_with_no_sole_mark_is_a_run_of_its_own_saying_why():
    got = P.runs([(_at(1), [_placed(sole=False)]), (_at(2), [_placed(tid="")]),
                  (_at(3), [_placed(template=Tpl((Hole(None),)))]), (_at(4), [_placed(logger=None)]),
                  (_at(5), [_placed(template=Tpl((Lit("x "),)))])])
    assert [r.alone for r in got] == [P.NOT_SOLE, P.EMPTY_MARK, P.NO_MARK, P.NO_LOGGER, P.NO_MARK]
    assert all(r.rules == () and r.passes is None for r in got)


def test_a_mark_with_any_capture_empty_or_none_is_no_mark():
    two = Tpl((Lit("<jediTaskID="), Hole("tid"), Lit(" PandaID="), Hole("pid"), Lit("> ")))

    def placed(tid: str, pid: str) -> P.Placed:
        key = PrintKey("s1", "lg")
        holes = {HK(key, True, 0): tid, HK(key, True, 1): pid}
        return P.Placed(PrintSite(key, "INFO", None), None, holes, 0, "as built", None, None, two,
                        frozenset(holes))

    # an f-string hole whose value is None prints "None"; one empty hole beside a valued one would merge two jobs of
    # task 7 (R1194)
    got = P.runs([(_at(1), [placed("7", "")]), (_at(2), [placed("7", "")]), (_at(3), [_placed(tid="None")]),
                  (_at(4), [placed("7", "11")]), (_at(5), [placed("7", "11")])])
    assert [(r.alone, len(r.lines)) for r in got] == [(P.EMPTY_MARK, 1), (P.EMPTY_MARK, 1), (P.EMPTY_MARK, 1),
                                                     (None, 2)]
    # a spec class's __getattribute__ prints None as "NULL" (R1217): two jobs printing <PandaID=NULL> never merge
    nulls = P.runs([(_at(1), [_placed(tid="NULL")]), (_at(2), [_placed(tid="NULL")])])
    assert [(r.alone, len(r.lines)) for r in nulls] == [(P.EMPTY_MARK, 1), (P.EMPTY_MARK, 1)]


def test_a_line_placed_more_than_one_way_groups_only_where_every_placement_gives_one_mark():
    same = [_placed(site="s1"), _placed(site="s2")]
    differ = [_placed(site="s1", tid="1"), _placed(site="s2", tid="2")]
    partly = [_placed(), _placed(logger=1, handed=None)]  # a parameter fill with no Logger: no mark
    got = P.runs([(_at(1), same), (_at(2), differ), (_at(3), partly), (_at(4), [_placed()])])
    grouped = [r for r in got if r.alone is None]
    assert [[rec.time.minute for rec, _ in r.lines] for r in grouped] == [[1, 4]]
    assert sorted(r.alone or "" for r in got if r.alone) == [P.DISAGREE, P.DISAGREE]


def test_a_parameter_print_filled_with_a_handed_logger_groups_with_that_loggers_prints():
    got = P.runs([(_at(1), [_placed(logger="w1")]), (_at(2), [_placed(logger=0, handed="w1", site="s9")])])
    (run,) = got
    assert run.logger == "w1" and len(run.lines) == 2


# P-d2: the key tie.  Laid values through R0's real KeyValues / Laid and sql.keys' ColumnKey; condition (1) is a
# fake `holds` naming which hole holds which column.

from bamboo.codemap.sql.keys import ColumnKey, TableKey  # noqa: E402
from bamboo.querier import laidrows as R  # noqa: E402

TASK = ColumnKey(TableKey("jedi_datasets"), "jeditaskid")
DATASET = ColumnKey(TableKey("jedi_datasets"), "datasetid")


def _laid(**values: Any) -> R.KeyValues:
    keys = {"jeditaskid": TASK, "datasetid": DATASET}
    return R.KeyValues({keys[k]: R.Laid(v, R.RowsToken(1, "rows.json", "/x")) for k, v in values.items()})


def _two(tid: str = "7", did: str = "3", sole: bool = True) -> P.Placed:
    key = PrintKey("s1", "lg")
    holes = {HK(key, True, 0): tid, HK(key, True, 1): did}
    template = Tpl((Lit("<"), Hole("t"), Lit(" "), Hole("d"), Lit("> ")))
    return P.Placed(PrintSite(key, "INFO", None), None, holes, 0, "as built", None, None, template,
                    frozenset(holes) if sole else frozenset())


def _holds_by_place(pl: Any, hole: Any, column: Any) -> tuple[tuple[str, Optional[str]], ...] | None:
    # held: the (key, verdict) pairs it rests on (here one per column, bare); not held: None (R1233 1, 3.15.96)
    return ((f"held-{hole.index}", None),) if (hole.index, column) in {(0, TASK), (1, DATASET)} else None


def test_a_line_ties_only_where_every_identity_column_is_held_by_a_sole_hole_meeting_both_conditions():
    both = P.tie(_at(1), [_two()], [TASK, DATASET], _laid(jeditaskid=7, datasetid=3), _holds_by_place, key_premises=())
    assert both.tied and both.why is None and [sorted(h, key=str) for h in both.holes] == [[DATASET, TASK]]
    assert both.premises == ("held-0", "held-1")  # each column's condition (1) premises, once, in order
    # a hole holding the task id only: part of the identity ties no row (R1193 3)
    part = P.tie(_at(1), [_placed(tid="7")], [TASK, DATASET], _laid(jeditaskid=7, datasetid=3), _holds_by_place,
                 key_premises=())
    assert (part.tied, part.why) == (False, P.NOT_COVERED)
    assert P.tie(_at(1), [_two(did="4")], [TASK, DATASET], _laid(jeditaskid=7, datasetid=3), _holds_by_place,
                 key_premises=()).why == P.NOT_COVERED
    assert P.tie(_at(1), [_two(sole=False)], [TASK, DATASET], _laid(jeditaskid=7, datasetid=3),
                 _holds_by_place, key_premises=()).why == P.NOT_COVERED
    # condition (1) says no: the equal capture ties nothing
    assert P.tie(_at(1), [_two()], [TASK, DATASET], _laid(jeditaskid=7, datasetid=3),
                 lambda pl, hole, column: None, key_premises=()).why == P.NOT_COVERED


def test_every_placement_must_tie_and_each_missing_input_says_why():
    laid = _laid(jeditaskid=7, datasetid=3)
    assert P.tie(_at(1), [_two(), _two(did="9")], [TASK, DATASET], laid, _holds_by_place,
                 key_premises=()).why == P.NOT_COVERED
    assert P.tie(_at(1), [_two()], [TASK, DATASET], laid, None, key_premises=()).why == P.NO_HOLDS
    assert P.tie(_at(1), [_two()], [TASK, DATASET], _laid(jeditaskid=7), _holds_by_place,
                 key_premises=()).why == P.NOT_LAID
    assert P.tie(_at(1), [_two()], [TASK, DATASET], _laid(jeditaskid=7.0, datasetid=3), _holds_by_place,
                 key_premises=()).why == P.UNPRINTABLE
    assert P.tie(_at(1), [_two()], [], laid, _holds_by_place, key_premises=()).why == P.NO_IDENTITY
    assert P.tie(_at(1), [], [TASK, DATASET], laid, _holds_by_place, key_premises=()).why == P.NOT_PLACED
    # a print shows an int's text: "07" is not 7
    assert P.tie(_at(1), [_two(tid="07")], [TASK, DATASET], laid, _holds_by_place, key_premises=()).why == P.NOT_COVERED


ONE = ColumnKey(TableKey("jedi_tasks"), "jeditaskid")


def _all(pl: Any, hole: Any, column: Any) -> tuple[tuple[str, Optional[str]], ...] | None:
    return ()


def _unsigned(logger: Union[str, None], capture: str, site: str = "s2") -> P.Placed:
    """A line of *logger* whose mark is not signed sole, its message hole (sole) holding *capture*: no mark."""
    key = PrintKey(site, logger)
    mark, message = HK(key, True, 0), HK(key, False, 0)
    return P.Placed(PrintSite(key, "INFO", None), None, {mark: capture, message: capture}, 0, "as built", None, None,
                    MARKED_T, frozenset({message}))


def _tie_all(placed: Any) -> dict[Any, P.Tie]:
    laid = R.KeyValues({ONE: R.Laid(7, R.RowsToken(1, "rows.json", "/x"))})
    return {rec: P.tie(rec, pls, [ONE], laid, _all, key_premises=()) for rec, pls in placed}


def test_a_tied_line_with_no_mark_joins_the_one_tied_run_of_its_own_logger_on_its_machine_and_file():
    placed = [(_at(1), [_placed(tid="7")]), (_at(2), [_unsigned("lg", "7")]), (_at(3), [_placed(tid="7")]),
              (_at(4), [_unsigned("lg", "8")]), (_at(5, log="panda-y.log"), [_unsigned("lg", "7")])]
    got = P.join_tied(P.runs(placed), _tie_all(placed))
    joined = [r for r in got if r.alone is None]
    assert [[rec.time.minute for rec, _ in r.lines] for r in joined] == [[1, 2, 3]]
    assert joined[0].rules == (P.F39, P.KEY_TIE)
    alone = {rec.time.minute: r.alone for r in got if r.alone for rec, _ in r.lines}
    # the untied line keeps its own reason; the tied line in another file names the missing home
    assert alone == {4: P.NOT_SOLE, 5: f"{P.NOT_SOLE}; {P.JOIN_NO_HOME}"}


def test_a_joined_run_keeps_the_premises_of_both_sides():
    """R1268 1: join_tied rebuilds its runs; the home run keeps its own premises and gains the joined line's
    (its placements' own and its record's narrowed keys), and a line kept alone keeps its run's."""
    from dataclasses import replace

    home1, joined, home3 = _at(1), _at(2), _at(3)
    lonely = _at(5, log="panda-y.log")
    placed = [(home1, [replace(_placed(tid="7"), premises=("p-home",))]),
              (joined, [replace(_unsigned("lg", "7"), premises=("p-joined",))]),
              (home3, [_placed(tid="7")]), (lonely, [_unsigned("lg", "7")])]
    found = P.runs(placed, narrowed={joined: ("n-joined",), lonely: ("n-lonely",)})
    got = P.join_tied(found, _tie_all(placed))
    (run,) = [r for r in got if r.alone is None]
    assert run.premises == ("p-home", "p-joined", "n-joined")
    (alone,) = [r for r in got if r.alone]
    assert alone.premises == ("n-lonely",)


def test_a_tied_line_of_another_logger_in_the_same_file_stays_alone():
    placed = [(_at(1), [_placed(tid="7")]), (_at(2), [_unsigned("other", "7")]), (_at(3), [_unsigned(None, "7")]),
              (_at(4), [_unsigned("lg", "7"), _unsigned("other", "7", site="s3")])]
    got = P.join_tied(P.runs(placed), _tie_all(placed))
    alone = {rec.time.minute: r.alone for r in got if r.alone for rec, _ in r.lines}
    assert alone == {2: f"{P.NOT_SOLE}; {P.JOIN_NO_HOME}", 3: f"{P.NO_LOGGER}; {P.JOIN_LOGGERS}",
                     4: f"{P.NOT_SOLE}; {P.JOIN_LOGGERS}"}
    assert [len(r.lines) for r in got if r.alone is None] == [1]


def test_a_tied_line_with_two_homes_of_its_logger_stays_alone():
    wide = Tpl((Lit("<"), Hole("t"), Lit(" "), Hole("x"), Lit("> ")))

    def marked(x: str) -> P.Placed:
        key = PrintKey("s1", "lg")
        holes = {HK(key, True, 0): "7", HK(key, True, 1): x}
        return P.Placed(PrintSite(key, "INFO", None), None, holes, 0, "as built", None, None, wide, frozenset(holes))

    placed = [(_at(1), [marked("a")]), (_at(2), [marked("b")]), (_at(3), [_unsigned("lg", "7")])]
    got = P.join_tied(P.runs(placed), _tie_all(placed))
    assert [r.alone for r in got if r.alone] == [f"{P.NOT_SOLE}; {P.JOIN_SEVERAL}"]


def test_one_hole_never_holds_two_identity_columns_of_a_placement():
    got = P.tie(_at(1), [_placed(tid="7")], [TASK, DATASET], _laid(jeditaskid=7, datasetid=7), _all, key_premises=())
    assert (got.tied, got.why) == (False, P.NOT_COVERED)


# P-c: traceback frames.  The fake index answers with core.view's real FramePlaced / FrameNotPlaced.

from bamboo.codemap.core import keys as K  # noqa: E402
from bamboo.codemap.core.view import FrameNotPlaced, FramePlaced  # noqa: E402

_MODULE = K.Module(K.Corpus("panda", "panda-server"), "pkg/x.py")
PLACED = FramePlaced(K.Span(_MODULE, 3, 4, 3, 7), K.DefKey(_MODULE, "f", 0), (),
                     ("frame-code-on-disk", "cpython311-frame-form"))


class FakeFrames:
    def __init__(self, answers: dict[str, Any]) -> None:
        self.answers = answers

    def place(self, path: str, line: int, name: str, source: str) -> Any:
        return self.answers[path]


def _with_traceback(*blocks: tuple[tuple[str, str], ...], cut: bool = False) -> L.Record:
    lines: list[str] = []
    for i, frames in enumerate(blocks):
        if i:
            lines += ["", "During handling of the above exception, another exception occurred:", ""]
        lines.append("Traceback (most recent call last):")
        for path, source in frames:
            lines += [f'  File "{path}", line 3, in f', f"    {source}"]
        lines.append("ValueError: x")
    return L.Record(L.Token("q0", 1, "records-r1.jsonl", 1), "m1", "panda-x.log", "panda-x.log", 0,
                    "2026-12-01 10:00:00,000 panda.log.X: ERROR    failed", tuple(lines), cut, "formed",
                    datetime.datetime(2026, 12, 1, 10), (("panda.log.X", "ERROR", "failed"),), (), None)


def test_every_frame_of_each_block_is_kept_in_order_placed_or_named():
    index = FakeFrames({"/a/pkg/x.py": PLACED, "/a/site-packages/lib/y.py": FrameNotPlaced("library", "site-packages"),
                        "/a/pkg/z.py": PLACED})
    got = P.frames_of(_with_traceback((("/a/pkg/x.py", "y()"), ("/a/site-packages/lib/y.py", "z()"),
                                       ("/a/pkg/z.py", "raise ValueError"))), index)
    (block,) = got.blocks
    assert [(fr.frame.path, fr.placed) for fr in block.frames] == [
        ("/a/pkg/x.py", True), ("/a/site-packages/lib/y.py", False), ("/a/pkg/z.py", True)]
    assert block.frames[1].answer == FrameNotPlaced("library", "site-packages")
    assert not got.other_version and got.premises == ("frame-code-on-disk", "cpython311-frame-form")


def test_one_frame_of_another_version_places_no_frame_of_the_record():
    index = FakeFrames({"/a/pkg/x.py": PLACED, "/a/pkg/old.py": FrameNotPlaced("other-version", "text")})
    got = P.frames_of(_with_traceback((("/a/pkg/x.py", "y()"),), (("/a/pkg/old.py", "w()"),)), index)
    assert got.other_version and len(got.blocks) == 2
    assert [fr.placed for b in got.blocks for fr in b.frames] == [False, False]
    assert got.blocks[0].frames[0].answer is PLACED and got.premises == ()


def test_a_cut_record_or_one_with_no_traceback_has_no_blocks():
    index = FakeFrames({"/a/pkg/x.py": PLACED})
    assert P.frames_of(_with_traceback((("/a/pkg/x.py", "y()"),), cut=True), index).blocks == ()
    plain = L.Record(L.Token("q0", 1, "records-r1.jsonl", 1), "m1", "f", "f", 0, "head", ("more",), False, "formed",
                     None, (), (), None)
    assert P.frames_of(plain, index) == P.RecordFrames(plain, (), False, ())


# P-e: the stops.  unread_writers_of's answers are the map's real UnreadWriters / UnreadEntry (their checks run).

from bamboo.codemap.panda.logfiles import UnreadEntry, UnreadWriters  # noqa: E402

HELD = (("memory-profiling-off", "holds"), ("module-name", "holds"))


def _answer(*entries: UnreadEntry, premises: tuple[tuple[str, str], ...] = HELD) -> UnreadWriters:
    return UnreadWriters("panda-x.log", tuple(entries), premises)


def test_line_unplaced_takes_its_key_from_the_unread_writers_answer() -> None:
    rec = _at(1)
    assert P.line_unplaced(rec, [_placed()], lambda log: None) is None  # placed: no stop
    keys = {
        "none": P.line_unplaced(rec, [], lambda log: None),
        "held": P.line_unplaced(rec, [], lambda log: _answer()),
        "assumed": P.line_unplaced(rec, [], lambda log: _answer(premises=HELD + (("module-name", "assumed"),))),
        "broken": P.line_unplaced(rec, [], lambda log: _answer(premises=(("a", "assumed"), ("b", "broken")))),
    }
    assert {k: (v.code["reason"] if v else None) for k, v in keys.items()} == {
        "none": P.NO_MAP_ANSWER, "held": P.CENSUS_BOUNDARY, "assumed": P.ASSUMED_PREMISE,
        "broken": P.BROKEN_PREMISE}
    held = keys["held"]
    assert held is not None and held.code == {"part": "PLACE", "form": "line-unplaced",
                                              "reason": "census-boundary"} and held.premises == HELD


def test_census_boundary_names_every_premise_of_the_union_with_its_census_boundary() -> None:
    """3.15.88 (contract v0.10.5 draft 5 S14 / S15): no writers and every premise holding gives census-boundary, never
    outside-corpus or callers-boundary; each premise of the union is named with its census's boundary keys, None
    where no boundary is handed or the census is not recorded -- unknown, never ()."""
    rec = _at(1)
    seen = HELD + (("callers-seen", "holds"), ("module-stores-seen", "holds"))
    bounds = {"callers-seen": ("outside-the-pin", "test-modules"), "module-name": ("exec-eval",),
              "module-stores-seen": ("outside-the-pin",), "memory-profiling-off": ()}
    got = P.line_unplaced(rec, [], lambda log: _answer(premises=seen), bounds.get)
    assert got is not None and got.code == {"part": "PLACE", "form": "line-unplaced", "reason": "census-boundary"}
    assert got.premises == seen
    assert got.bounds == (("memory-profiling-off", None), ("module-name", ("exec-eval",)),
                          ("callers-seen", ("outside-the-pin", "test-modules")),
                          ("module-stores-seen", ("outside-the-pin",)))
    unknown = P.line_unplaced(rec, [], lambda log: _answer(premises=seen))  # no boundary handed: unknown, not empty
    assert unknown is not None and unknown.code["reason"] == P.CENSUS_BOUNDARY
    assert unknown.bounds == tuple((k, None) for k, _ in seen)
    # a removal key the union holds is named too, each once
    removal = P.line_unplaced(rec, [], lambda log: _answer(), bounds.get, removed=(("callers-seen", "holds"),))
    assert removal is not None and [k for k, _ in removal.bounds] == ["memory-profiling-off", "module-name",
                                                                      "callers-seen"]


def test_broken_and_assumed_premises_come_before_census_boundary_and_writers_before_all() -> None:
    rec = _at(1)
    reasons = {
        "broken": P.line_unplaced(rec, [], lambda log: _answer(premises=HELD + (("callers-seen", "broken"),))),
        "assumed": P.line_unplaced(rec, [], lambda log: _answer(
            premises=(("callers-seen", "holds"), ("module-name", "assumed")))),
        "writers": P.line_unplaced(rec, [], lambda log: _answer(
            UnreadEntry("logger.info", (), ("s1",), 1), premises=HELD + (("callers-seen", "holds"),))),
    }
    assert {k: (v.code["reason"] if v else None) for k, v in reasons.items()} == {
        "broken": P.BROKEN_PREMISE, "assumed": P.ASSUMED_PREMISE, "writers": P.UNREAD_WRITERS}
    assert all(v is not None and v.bounds == () for v in reasons.values())


def test_p_e_writes_census_boundary_never_outside_corpus_or_callers_boundary() -> None:
    """The lock 3.15.87 set for 3.15.88 (the harness's R1380 3), now passing: an all-holds union and one naming
    callers-seen both give census-boundary; outside-corpus and callers-boundary are never written."""
    rec = _at(1)
    seen = HELD + (("callers-seen", "holds"),)
    held = P.line_unplaced(rec, [], lambda log: _answer(), lambda key: ("outside-the-pin",))
    callers = P.line_unplaced(rec, [], lambda log: _answer(premises=seen), lambda key: ("outside-the-pin",))
    assert held is not None and held.code["reason"] == "census-boundary"
    assert callers is not None and callers.code["reason"] == "census-boundary"


def test_the_stop_rests_on_the_removal_premises_too() -> None:
    """3.15.84 (R1353, R1354), under 3.15.88: the stop rests on the answer and on the narrowings that ruled read prints
    out; P-e reads the record's removal premises with the answer's, over the union, and names the union."""
    rec = _at(1)

    def stop(removed: tuple[tuple[str, str | None], ...]) -> P.Unplaced:
        got = P.line_unplaced(rec, [], lambda log: _answer(), removed=removed)
        assert got is not None
        return got

    assumed = stop((("handlers-read", "assumed"),))
    assert assumed.code["reason"] == P.ASSUMED_PREMISE and ("handlers-read", "assumed") in assumed.premises
    callers = stop((("callers-seen", "holds"),))  # the answer's premises all hold
    assert callers.code["reason"] == P.CENSUS_BOUNDARY and ("callers-seen", None) in callers.bounds
    holds = stop((("module-name", "holds"), ("pandalogger-logger-names", "holds")))
    assert holds.code["reason"] == P.CENSUS_BOUNDARY
    assert holds.premises == HELD + (("pandalogger-logger-names", "holds"),)  # the union, each once, in order
    assert stop((("pandalogger-logger-names", None),)).code["reason"] == P.ASSUMED_PREMISE  # no verdict: not holds
    assert stop((("handlers-read", "broken"),)).code["reason"] == P.BROKEN_PREMISE
    unchanged = stop(())
    assert unchanged.code["reason"] == P.CENSUS_BOUNDARY and unchanged.premises == HELD


def test_callers_seen_is_the_maps_published_premise_key() -> None:
    from bamboo.codemap.core import view as CV

    assert P.CALLERS_SEEN is CV.CENSUS_CALLERS_SEEN and P.CALLERS_SEEN == "callers-seen"


def test_unread_writers_are_named_by_form_and_count_and_by_their_why_classes() -> None:
    got = P.line_unplaced(_at(1), [], lambda log: _answer(
        UnreadEntry("logger.info", (), ("s1", "s2"), 2),
        UnreadEntry("logger.info", ("path-unknown",), ("s3",), 1),
        UnreadEntry("print", ("path-unknown", "assumed:stream-process"), ("s4",), 1)))
    assert got is not None and got.code["reason"] == P.UNREAD_WRITERS
    assert got.writers == (("logger.info", 3), ("print", 1))
    assert got.classes == (("path-unknown", 2), ("assumed:stream-process", 1))


def test_write_not_tied_run_ambiguous_and_frame_stops() -> None:
    assert P.write_not_tied(P.Tie(_at(1), True, None, ())) is None
    assert P.write_not_tied(P.Tie(_at(1), False, P.NOT_COVERED, ())) == {
        "part": "PLACE", "form": "write-not-tied", "reason": P.NOT_COVERED}
    found = P.runs([(_at(1), [_placed()]), (_at(2, log="panda-y.log"), [_placed()]), (_at(3), [_placed(tid="9")]),
                    (_at(4), [_placed(sole=False)])])
    assert P.run_for(found, "lg", ((0, "1"),)) == {"part": "PLACE", "form": "run-ambiguous",
                                                    "reason": P.SEVERAL_RUNS}
    one = P.run_for(found, "lg", ((0, "9"),))
    assert isinstance(one, P.Run) and len(one.lines) == 1 and P.run_for(found, "lg", ((0, "5"),)) is None
    index = FakeFrames({"/a/pkg/x.py": PLACED, "/a/pkg/gone.py": FrameNotPlaced("unread-in-package", "not-in-pin"),
                        "/a/site-packages/lib/y.py": FrameNotPlaced("library", "site-packages")})
    rf = P.frames_of(_with_traceback((("/a/pkg/x.py", "a()"), ("/a/pkg/gone.py", "b()"),
                                      ("/a/site-packages/lib/y.py", "c()"))), index)
    placed, gone, lib = rf.blocks[0].frames
    assert P.frame_stop(placed, rf) is None and P.frame_stop(lib, rf) is None
    assert P.frame_stop(gone, rf) == {"part": "PLACE", "form": "frame-outside-corpus", "reason": "not-in-pin"}
    old = FakeFrames({"/a/pkg/x.py": PLACED, "/a/pkg/old.py": FrameNotPlaced("other-version", "name")})
    ro = P.frames_of(_with_traceback((("/a/pkg/x.py", "a()"), ("/a/pkg/old.py", "b()"))), old)
    assert P.frame_stop(ro.blocks[0].frames[0], ro) == {"part": "RECORDS", "form": "other-version", "reason": "name"}


# 3.15.87: every placement and every removal names the print's binding -- the PrintSite's own premises, its Logger
# chain's (the map's panda.view logger_premises), and for a fill drawn from the handed list the caller's, the list's
# and callers-seen where the list is complete.  CHAIN stands for logger_premises; a key it lacks answers None.
CHAIN: dict[Any, tuple[str, ...]] = {"lg": ("module-stores-seen",), "other": ("callers-seen", "module-stores-seen"),
                                     "unnamed": ("module-stores-seen",), "unknown": ("never-read",),
                                     "w1": ("w1-chain",), "w2": ("w2-chain",)}


def _own(site: str, logger: Union[str, int, None]) -> PrintSite:
    return PrintSite(PrintKey(site, logger), "INFO", premises=("callers-seen",))


def test_p_a_removals_and_survivors_name_the_prints_binding():
    """P-a: a names removal names the print's own premises, then its chain's, then the names' keys; a files removal
    names the files answer's premises alone (log_files_of's answer already unions the PrintSite's and the chain's);
    a survivor's premises start with its binding, also where the files answer does not filter and its line names are
    not known; a parameter or unknown logger's binding is the print's own; the index's name bucket says the same."""
    m = Map({"s1": FOLLOWED, "s2": FOLLOWED,
             "s3": LogFiles((LogFile("panda-y.log", "followed"),), (("stream-process", "assumed"),)),
             "s4": LogFiles((LogFile("panda-y.log", "partly"),), reasons=("a path not followed",))},
            {"lg": Names(frozenset({"panda.log.X"}), ("pandalogger-logger-names",)),
             "other": Names(frozenset({"panda.log.Z"}), ("pandalogger-logger-names",)), "unnamed": None})
    prints = [_own("s1", "lg"), _own("s2", "other"), _own("s3", "lg"), _own("s4", "unnamed"), _own("s5", "unknown"),
              _own("s6", 0)]
    removed: list[tuple[str, Optional[str]]] = []
    got = P.candidates(_record(), prints, m.files_of, m.line_names_of, removed=removed, logger_premises=CHAIN.get)
    assert [c.print.key.site for c in got] == ["s1", "s4", "s5", "s6"]
    assert removed == [("callers-seen", None), ("module-stores-seen", None), ("pandalogger-logger-names", None),
                       ("stream-process", "assumed")]
    assert [[k for k, _ in c.premises] for c in got] == [
        ["callers-seen", "module-stores-seen", "handlers-read", "pandalogger-logger-names"],
        ["callers-seen", "module-stores-seen"], ["callers-seen"], ["callers-seen"]]
    # the index's buckets name what candidates() names for the prints it leaves out
    index = P.PrintIndex(prints, m.files_of, m.line_names_of, logger_premises=CHAIN.get)
    assert index.removed(_record()) == [("stream-process", "assumed"), ("callers-seen", None),
                                        ("module-stores-seen", None), ("pandalogger-logger-names", None)]
    # with no view the chain's keys are not named: the print's own only (tests' default)
    plain: list[tuple[str, Optional[str]]] = []
    bare = P.candidates(_record(), prints, m.files_of, m.line_names_of, removed=plain)
    assert plain[:2] == [("callers-seen", None), ("pandalogger-logger-names", None)]
    assert [k for k, _ in bare[1].premises] == ["callers-seen"]


def _param(premises: tuple[str, ...] = ("own-key",)) -> P.Candidate:
    return P.Candidate(PrintSite(PrintKey("s1", 1), "INFO", "done", premises=premises),
                       (("panda.log.Y", "INFO", "<PandaID=7> done"),), (), tuple((k, None) for k in premises))


def test_p_b2_fills_from_the_handed_list_name_their_binding():
    """P-b2: a fill drawn from the handed list names the handed Logger's chain, the caller's premises, the list's and
    callers-seen where the list is complete -- on the placement after the candidate's keys, and after the print's own
    premises in *removed* where the fill's names drop it."""
    handed = HandedLoggers((HandedCaller("c1", ("w1",), premises=("mcp-dated",)), HandedCaller("c2", ("w2",))),
                           premises=("module-name",))
    removed: list[tuple[str, Optional[str]]] = []
    placed = P.placings(_record(), [_param()], _match, _fill_prefix, None, handed_of=lambda p, i: handed,
                        logger_of=MADE.get, names_of_logger=NAMES.get, removed=removed, logger_premises=CHAIN.get)
    # the record first names what the fills' being every one rests on (the list's premises, callers-seen: R1383 B);
    # then w1's lines carry panda.log.X only: its fill is dropped on the panda.log.Y cut and names its binding
    assert [k for k, _ in removed] == ["module-name", "callers-seen", "own-key", "w1-chain", "mcp-dated",
                                       "module-name", "callers-seen", "pandalogger-logger-names"]
    assert [(pl.handed, pl.premises) for pl in placed] == [("w2", ("own-key", "w2-chain", "module-name",
                                                                   "callers-seen"))]


def test_p_b2_every_record_with_a_parameter_candidate_names_the_lists_completeness() -> None:
    """R1383 B: wherever a parameter print is a candidate, the record's *removed* names what its fills' being every
    one rests on -- the list's premises and callers-seen where the list is complete -- whether or not a fill is
    dropped (a fill never tried rests on it as much as one dropped); a list not complete names its premises only (its
    none fill stands for the rest); no handed record names nothing."""
    def removed_with(handed: Any) -> list[tuple[str, Optional[str]]]:
        out: list[tuple[str, Optional[str]]] = []
        P.placings(_record(), [_param()], _match, _fill_prefix, None, handed_of=lambda p, i: handed,
                   logger_of=MADE.get, removed=out)
        return out
    listed = HandedLoggers((HandedCaller("c2", ("w2",)),), premises=("mcp-dated",))
    assert removed_with(listed) == [("mcp-dated", None), ("callers-seen", None)]
    partial = HandedLoggers((HandedCaller("c2", ("w2",)),), complete=False, stops=("callers-unread",),
                            premises=("mcp-dated",))
    assert removed_with(partial) == [("mcp-dated", None)]
    assert removed_with(None) == []


def test_p_b2_a_list_not_complete_names_no_callers_seen_and_none_fills_name_what_they_rest_on():
    """P-b2: a list not complete names no callers-seen; its own none fill names the print's keys only; a caller whose
    loggers are not known gives a none fill naming the caller's and the list's keys; no handed record, the print's
    only; with no view, a keyed fill names no chain key."""
    partial = HandedLoggers((HandedCaller("c2", ("w2",)),), complete=False, stops=("callers-unread",))
    got = P.placings(_record(), [_param()], _match, _fill_prefix, None, handed_of=lambda p, i: partial,
                     logger_of=MADE.get, logger_premises=CHAIN.get)
    assert [(pl.how.split(" (")[0], pl.premises) for pl in got] == [
        ("parameter: caller", ("own-key", "w2-chain")), ("parameter: callers not complete", ("own-key",))]
    unknown = HandedLoggers((HandedCaller("c3", None, ("argument-not-followed",), premises=("callers-seen",)),),
                            premises=("module-name",))
    (pl,) = P.placings(_record(), [_param()], _match, _fill_prefix, None, handed_of=lambda p, i: unknown,
                       logger_of=MADE.get, logger_premises=CHAIN.get)
    assert pl.premises == ("own-key", "callers-seen", "module-name")
    (pl,) = P.placings(_record(), [_param()], _match, _fill_prefix, None, handed_of=lambda p, i: None,
                       logger_of=MADE.get, logger_premises=CHAIN.get)
    assert pl.premises == ("own-key",)
    (pl,) = P.placings(_record(), [_param()], _match, _fill_prefix, None,
                       handed_of=lambda p, i: HandedLoggers((HandedCaller("c2", ("w2",)),)), logger_of=MADE.get)
    assert pl.premises == ("own-key", "callers-seen")


def test_census_bounds_asks_only_listed_keys_and_lets_a_listed_keys_error_through() -> None:
    """R1408 note / R1413 B: census_bounds asks census_boundary_of only for a key core.view's CENSUS_PREMISE_KEYS
    lists; an unlisted key is None without a call, and a listed key's error (a malformed stamp census) is not
    swallowed into an unknown."""
    asked: list[str] = []

    def boundary_of(key: str) -> tuple[str, ...]:
        asked.append(key)
        if key == "callers-seen":
            raise ValueError("a malformed census")
        return ("outside-the-pin",)

    of = P.census_bounds(boundary_of)
    assert of("no-such-premise") is None and asked == []
    assert of("module-stores-seen") == ("outside-the-pin",)
    try:
        of("callers-seen")
    except ValueError:
        pass
    else:
        raise AssertionError("a listed key's error was swallowed")


def test_a_mark_prefix_only_print_ties_only_through_its_sole_prefix_hole():
    """R1576: a print whose only identity hole is the Logger's mark (13 of 3.15.101's 32) ties as any hole does: only
    where that prefix hole is sole.  A prefix hole not signed sole (several marks, a mark "" possible) ties nothing,
    and RAN-a reads the refusal as unknown, never as this row's run."""
    sole = P.tie(_at(1), [_placed(tid="7")], [TASK], _laid(jeditaskid=7), _all, key_premises=())
    assert sole.tied and list(sole.holes[0].values())[0].in_prefix
    not_sole = P.tie(_at(1), [_placed(tid="7", sole=False)], [TASK], _laid(jeditaskid=7), _all, key_premises=())
    assert (not_sole.tied, not_sole.why) == (False, P.NOT_COVERED)
