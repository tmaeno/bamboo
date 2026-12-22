"""The owed wiring tests (R1152, R1162): RECORDS and PLACE run with the map's real names, imported from the public
views (panda.view, core.view) as DRIVER will hand them in -- so a Protocol that mirrors a field's type but not its
meaning (R1152's Cut.time, R1164's names) fails here, not in a case.

Part 1, on the map's step 6 commit (4b4f7d83): RECORDS R-b through line_form_of / cuts; PLACE P-b1 and P-b2 on
PrintSite, Logger and handed_loggers records cut from the std13s dump (fixtures/querier_wiring_std13s.json, read by
print_site_from_json / logger_from_json / handed_loggers_of, as DRIVER hands them in) through match / filled.  Still
owed: log_files_of on a dump-shaped fragment, and line_names (spec v0.45.15).  The fragments' censuses are built as
the map's own tests build them; the record lines are written here.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any

from bamboo.codemap.core import census as C
from bamboo.codemap.core import keys as K
from bamboo.codemap.core import view as CV
from bamboo.codemap.core.instancestores import NONE as NO_INSTANCES
from bamboo.codemap.core.models import MapFragment
from bamboo.codemap.panda import censusbuild as CB
from bamboo.codemap.panda import view as PV
from bamboo.querier import laidrows as R
from bamboo.querier import logrecords as L
from bamboo.querier import place as P


def _fragment(**more: Any) -> MapFragment:
    stamps = CB.stamps((), (), True, (), (), (), (), (), (), (), nonlocal_stores=(), level_names=(),
                       instances=NO_INSTANCES, write_premises=(), handlers=None, sources=None)
    return MapFragment(map_id="panda", derived_from="source-root:/pin",
                       censuses=[C.census_json(one) for one in stamps], **more)


def _line(head: str, name: str = "panda-DBProxy.log", *rest: str) -> L.RecordLine:
    ask = {"machine": None, "name": name, "service": "server", "strings": ["x"], "whole_records": True,
           "window": ["2026-12-19 17:00:00", "2026-12-19 18:00:00"]}
    files = [{"file": name, "status": "answered", "truncated": False, "fragments": 0,
              "records": [{"offset": 10, "head": True, "lines": [head, *rest], "cut": False}]}]
    record = {"ask": ask, "round": 1, "machines": {"m1": {"status": "listed", "files": files}}}
    return L.RecordLine(L.Token("q0", 1, "records-r1.jsonl", 1), record)


LINE = "2026-12-19 17:13:53,183 panda.log.DBProxy: INFO     <jediTaskID=1> done"


def test_records_reads_a_pandalogger_head_through_the_real_line_form() -> None:
    frag = _fragment()
    (rec,) = L.records(_line(LINE), lambda name: PV.line_form_of(frag, name), PV.cuts)
    assert rec.kind == "formed" and rec.time_text == "2026-12-19 17:13:53,183"
    assert rec.time == datetime.datetime(2026, 12, 19, 17, 13, 53, 183000)  # Cut.time is a text; R-b parses it
    assert rec.cuts == (("panda.log.DBProxy", "INFO", "<jediTaskID=1> done"),)
    assert rec.premises == ((C.PANDALOGGER_LINE_FORM, C.HOLDS), (C.STANDARD_LEVEL_NAMES, C.HOLDS))


def test_records_reads_a_stream_file_through_the_real_stream_answer() -> None:
    redirect = {"template": "templates/init.d/panda_daemon.exe.template", "line": 77,
                "entry": "pandaserver/daemons/master.py", "stream": "stdout", "file": "panda_daemon_stdout.log",
                "path": "/var/log/panda/panda_daemon_stdout.log", "at": [24, 36]}
    frag = _fragment(stream_redirects=[redirect])
    (rec,) = L.records(_line("2026-12-19 17:13:53 started", "panda_daemon_stdout.log"),
                       lambda name: PV.line_form_of(frag, name), PV.cuts)
    assert rec.kind == "stream" and rec.reason == "stream file" and rec.cuts == ()
    assert rec.sources == ("templates/init.d/panda_daemon.exe.template:77",)
    assert [k for k, _ in rec.premises] == ["stream-process"]


#: PrintSite / Logger / handed_loggers records as the std13s dump writes them (the file's "about" says which)
REAL = json.loads((Path(__file__).parent / "fixtures" / "querier_wiring_std13s.json").read_text())
MARKED_AT = ("pandajedi/jedigen/AtlasTaskGenerator.py", 107)  # Logger key, prefix "<jediTaskID=" hole "> ", "done"
PARAMETER_AT = ("pandacommon/pandautils/PandaUtils.py", 183)  # {parameter: 0}, try_malloc_trim, DEBUG
TRIM = "called malloc_trim to release free heap pages to OS"
TRIM_LINE = f"2026-12-19 17:13:53,183 panda.log.JobGenerator: DEBUG    process <w1> {TRIM}"


def _print_at(where: tuple[str, int]) -> PV.PrintSite:
    (one,) = [PV.print_site_from_json(r) for r in REAL["print_sites"]
              if (r["site"]["span"]["module"]["path"], r["site"]["span"]["line"]) == where]
    return one


def _formed(head: str = LINE) -> L.Record:
    frag = _fragment()
    (rec,) = L.records(_line(head), lambda name: PV.line_form_of(frag, name), PV.cuts)
    return rec


def test_placings_match_a_real_marked_print_through_the_real_match() -> None:
    printed = _print_at(MARKED_AT)
    assert isinstance(printed.key.logger, K.SiteKey) and printed.level == "INFO"
    rec = _formed()  # P-b reads the message only; the line's name is P-a's
    (pl,) = P.placings(rec, [P.Candidate(printed, rec.cuts, (), ())], PV.match, PV.filled, None)
    assert pl.captures == {PV.HoleKey(printed.key, True, 0): "1"} and pl.how == "as built"


def test_a_real_parameter_print_with_no_handed_record_reads_any_mark() -> None:
    printed = _print_at(PARAMETER_AT)
    assert printed.key.logger == 0 and printed.level == "DEBUG"
    rec = _formed(TRIM_LINE)
    (pl,) = P.placings(rec, [P.Candidate(printed, rec.cuts, (), ())], PV.match, PV.filled, None)
    # filled with no logger keeps the record's one valueless prefix hole and, with no carried suffixes, adds one
    # valueless suffix hole (core/prints.py:418): the prefix hole reads whatever mark the line carries
    assert pl.captures[PV.HoleKey(printed.key, True, 0)] == "process <w1> "
    assert pl.how == "parameter: no handed record, one fill with no logger" and pl.caller is None


def test_a_real_parameter_print_is_filled_per_caller_through_the_real_handed_loggers_of() -> None:
    printed = _print_at(PARAMETER_AT)
    frag = _fragment(handed_loggers=REAL["handed_loggers"], hand_ins=REAL["hand_ins"])
    made = {one.key: one for one in (PV.logger_from_json(r) for r in REAL["loggers"])}
    # a print's scope is a Scope; only a function has parameters, so a {parameter: i} print's is a DefKey, which
    # handed_loggers_of takes (DRIVER's handed_of narrows the same way)
    assert isinstance(printed.scope, K.DefKey)
    handed = CV.handed_loggers_of(frag, printed.scope, 0)
    assert handed is not None and not handed.complete and handed.stops == ("reference:walked-past",)
    (caller,) = handed.callers
    (key,) = caller.loggers
    assert key in made  # the dump holds the Logger the caller hands: prefix "process <" hole "> "
    rec = _formed(TRIM_LINE)
    got = P.placings(rec, [P.Candidate(printed, rec.cuts, (), ())], PV.match, PV.filled, None,
                     handed_of=lambda p, i: CV.handed_loggers_of(frag, p.scope, i) if isinstance(p.scope, K.DefKey)
                     else None, logger_of=made.get)
    by_how = {pl.how: pl for pl in got}
    assert sorted(by_how) == ["parameter: caller", "parameter: callers not complete (reference:walked-past)"]
    filled = by_how["parameter: caller"]
    assert (filled.caller, filled.handed) == (caller.caller_site, key)
    assert filled.captures[PV.HoleKey(printed.key, True, 0)] == "w1"  # the handed Logger's mark hole
    assert by_how["parameter: callers not complete (reference:walked-past)"].caller is None


def test_a_handed_logger_whose_real_line_names_are_not_read_narrows_nothing() -> None:
    """P-b2 through the real line_names_of_logger (panda.view, spec v0.45.15): the fixture's one Logger
    (jedi_job_generator_msg_processor.py:78) wraps a Logger the std13s cut does not hold, so its line names are None
    and its fill is tried on every cut, naming no premise and removing nothing.  The narrowed case through the real
    view is the next test, on std15s records that hold the Logger it wraps."""
    printed = _print_at(PARAMETER_AT)
    frag = _fragment(handed_loggers=REAL["handed_loggers"], hand_ins=REAL["hand_ins"])
    made = {one.key: one for one in (PV.logger_from_json(r) for r in REAL["loggers"])}
    (key,) = made
    assert PV.line_names_of_logger(key, made) is None
    rec = _formed(TRIM_LINE)
    removed: list[tuple[str, str | None]] = []
    got = P.placings(rec, [P.Candidate(printed, rec.cuts, (), ())], PV.match, PV.filled, None,
                     handed_of=lambda p, i: CV.handed_loggers_of(frag, p.scope, i) if isinstance(p.scope, K.DefKey)
                     else None, logger_of=made.get, names_of_logger=lambda k: PV.line_names_of_logger(k, made),
                     removed=removed)
    assert sorted(pl.how for pl in got) == ["parameter: caller",
                                            "parameter: callers not complete (reference:walked-past)"]
    assert all(pl.premises == () for pl in got) and removed == []


#: the same print, its handed record and the Logger its caller hands with the Logger that one wraps, cut from std15s
REAL15 = json.loads((Path(__file__).parent / "fixtures" / "querier_wiring_std15s.json").read_text())
OWN_LINE = f"2026-12-19 17:13:53,183 panda.log.jedi_job_generator_msg_processor: DEBUG    process <w1> {TRIM}"


def test_a_handed_loggers_real_line_names_narrow_its_fill_and_the_removal_names_their_premises() -> None:
    """P-b2 through the real line_names_of_logger on std15s records (R1266 / R1268): the caller hands the
    make_logger Logger at jedi_job_generator_msg_processor.py:78, which wraps the module's setup_logger Logger (:19);
    its lines carry the module's name.  A JobGenerator line is not tried on that fill, and the removal names the
    names' premises; a line of the module's own name places through it, carrying them."""
    (printed,) = [PV.print_site_from_json(r) for r in REAL15["print_sites"]]
    frag = _fragment(handed_loggers=REAL15["handed_loggers"], hand_ins=REAL15["hand_ins"])
    made = {one.key: one for one in (PV.logger_from_json(r) for r in REAL15["loggers"])}
    assert isinstance(printed.scope, K.DefKey)
    handed = CV.handed_loggers_of(frag, printed.scope, 0)
    assert handed is not None
    (caller,) = handed.callers
    (key,) = caller.loggers
    names = PV.line_names_of_logger(key, made)
    assert names is not None and names.names == frozenset(
        {"panda.log.jedi_job_generator_msg_processor", "panda.log.__main__", "panda.log.__mp_main__"})
    assert "pandalogger-logger-names" in names.premises

    def place(line: str) -> tuple[tuple[P.Placed, ...], list[tuple[str, str | None]]]:
        rec = _formed(line)
        removed: list[tuple[str, str | None]] = []
        got = P.placings(rec, [P.Candidate(printed, rec.cuts, (), ())], PV.match, PV.filled, None,
                         handed_of=lambda p, i: CV.handed_loggers_of(frag, p.scope, i)
                         if isinstance(p.scope, K.DefKey) else None, logger_of=made.get,
                         names_of_logger=lambda k: PV.line_names_of_logger(k, made), removed=removed)
        return got, removed

    other, removed = place(TRIM_LINE)  # panda.log.JobGenerator
    assert all(pl.handed != key for pl in other)
    assert {k for k, _ in removed} == set(names.premises)
    own, kept = place(OWN_LINE)
    (filled,) = [pl for pl in own if pl.handed == key]
    assert set(names.premises) <= set(filled.premises) and kept == []


def test_runs_group_real_marked_lines_by_the_real_sole_holes() -> None:
    printed = _print_at(MARKED_AT)
    heads = [f"2026-12-19 17:13:5{s},183 panda.log.DBProxy: INFO     <jediTaskID={tid}> done"
             for s, tid in ((1, 7), (3, 8), (5, 7))]
    placed = []
    for head in heads:
        rec = _formed(head)
        placed.append((rec, P.placings(rec, [P.Candidate(printed, rec.cuts, (), ())], PV.match, PV.filled, None,
                                       sole=PV.sole_holes)))
    got = P.runs(placed)
    assert [(r.logger == printed.key.logger, r.mark, len(r.lines)) for r in got] == [
        (True, ((0, "7"),), 2), (True, ((0, "8"),), 1)]
    assert all(r.rules == (P.F39,) and r.passes == P.ONE_OR_MORE for r in got)
    # with no sole function handed in, no hole is signed sole, so nothing groups (fail-closed)
    unsigned = [(rec, P.placings(rec, [P.Candidate(printed, rec.cuts, (), ())], PV.match, PV.filled, None))
                for rec, _ in placed]
    assert [r.alone for r in P.runs(unsigned)] == [P.NOT_SOLE] * 3


def test_a_real_marked_line_ties_to_its_task_row_through_r0_and_the_real_sole_holes() -> None:
    printed = _print_at(MARKED_AT)
    tables = _fragment(tables=REAL["tables"]).tables  # the std13s jedi_tasks TableRecord, read by the model
    rows = {"classes": {"task": "JediTaskSpec"}, "spellings": {"task": []},
            "rows": {"task": {"jediTaskID": {"value": 7, "source": "s", "as_of": "t", "clock": "db"}}}}
    laid = R.key_values(rows, tables, 1, "rows.json")
    (column,) = laid.values  # jedi_tasks.jeditaskid, by identity_attrs JediTaskSpec.jediTaskID
    heads = [f"2026-12-19 17:13:5{s},183 panda.log.DBProxy: INFO     <jediTaskID={tid}> done" for s, tid in ((1, 7),
                                                                                                         (3, 8))]
    got = []
    for head in heads:
        rec = _formed(head)
        pls = P.placings(rec, [P.Candidate(printed, rec.cuts, (), ())], PV.match, PV.filled, None, sole=PV.sole_holes)
    # the map's real identity_unique_answer on the jedi_tasks TableRecord: (a) alone (3.15.91)
    (table,) = [t for t in tables if t.name == "jedi_tasks"]
    _, key_premises = PV.identity_unique_answer(table)
    for head in heads:
        rec = _formed(head)
        pls = P.placings(rec, [P.Candidate(printed, rec.cuts, (), ())], PV.match, PV.filled, None, sole=PV.sole_holes)
        # condition (1) stands in as "the mark's one hole holds the column" until the map's class answer (R1193)
        got.append(P.tie(rec, pls, [column], laid,
                         lambda pl, hole, col: () if hole.in_prefix and col == column else None,
                         key_premises=key_premises))
    assert [(t.tied, t.why) for t in got] == [(True, None), (False, P.NOT_COVERED)]
    assert got[0].holes == ({column: PV.HoleKey(printed.key, True, 0)},)
    assert got[0].premises == ("schema-is-stamped-ddl",) and got[0].verdicts == (("schema-is-stamped-ddl", AS),)
    assert got[1].premises == () and got[1].verdicts == ()  # a refused tie carries no key_premises
    # with no sources rule handed in, nothing ties (fail-closed)
    rec = _formed(heads[0])
    pls = P.placings(rec, [P.Candidate(printed, rec.cuts, (), ())], PV.match, PV.filled, None, sole=PV.sole_holes)
    assert P.tie(rec, pls, [column], laid, None, key_premises=key_premises).why == P.NO_HOLDS


AS = CV.CENSUS_ASSUMED
E6S = json.loads((Path(__file__).parent / "fixtures" / "querier_wiring_e6s_tables.json").read_text())
SCHEMA, ONE_OBJECT = ("schema-is-stamped-ddl", AS), ("identity-names-one-object", AS)


def test_the_real_identity_answer_unions_to_both_keys_over_the_job_family_and_to_one_for_jedi_tasks() -> None:
    """3.15.91: DRIVER hands tie() the union of identity_unique_answer's pairs over the row's family (the table and
    TableRecord.family), by place's union_verdicts.  On the e6s TableRecords the job family gives (a) and (b), from
    any of its tables; jedi_tasks, keyed by its identity with no family, gives (a) alone."""
    tables = {t.name: t for t in _fragment(tables=E6S["tables"]).tables}
    jobs = ("jobsactive4", "jobsarchived", "jobsarchived4", "jobsdefined4")
    for name in jobs:
        family = (name, *tables[name].family)
        assert sorted(family) == sorted(jobs)
        # each key once; the order follows the tables read (the row's own first), so it is compared as a set
        got = P.union_verdicts(*(PV.identity_unique_answer(tables[n])[1] for n in family))
        assert len(got) == 2 and set(got) == {SCHEMA, ONE_OBJECT}
    # jobsarchived, keyless, rests on (b) alone; the union over its family adds (a) from the keyed tables
    assert PV.identity_unique_answer(tables["jobsarchived"]) == (None, (ONE_OBJECT,))
    assert PV.identity_unique_answer(tables["jedi_tasks"]) == (True, (SCHEMA,))
    assert tables["jedi_tasks"].family == []


def test_frames_of_reads_a_real_traceback_through_the_real_frame_view(tmp_path: Path) -> None:
    from bamboo.codemap.core.flowview import read_pin

    pin = tmp_path / "pin"
    (pin / "pandaserver").mkdir(parents=True)
    (pin / "pandaserver" / "__init__.py").write_text("")
    (pin / "pandaserver" / "work.py").write_text(
        "def run(x):\n    return step(x)\n\n\ndef step(x):\n    raise ValueError(x)\n")
    distributions = [{"system": "panda", "distribution": "panda-server", "packages": ["pandaserver"]}]
    index = PV.FrameIndex.of(read_pin(pin, distributions), pin, distributions)
    prefix = "/opt/panda/lib/python3.11/site-packages"
    block = ["Traceback (most recent call last):",
             f'  File "{prefix}/pandaserver/work.py", line 2, in run', "    return step(x)",
             f'  File "{prefix}/requests/api.py", line 59, in request', "    return session.request(method=method)",
             f'  File "{prefix}/pandaserver/work.py", line 6, in step', "    raise ValueError(x)",
             "ValueError: 1"]
    rec = _formed()
    real = L.Record(rec.token, rec.machine, rec.file, rec.log, rec.offset, rec.head, tuple(block), False, rec.kind,
                    rec.time, rec.cuts, rec.premises, rec.reason)
    got = P.frames_of(real, index)
    (b,) = got.blocks
    assert [(fr.placed, type(fr.answer).__name__) for fr in b.frames] == [
        (True, "FramePlaced"), (False, "FrameNotPlaced"), (True, "FramePlaced")]
    assert b.frames[1].answer == PV.FrameNotPlaced("library", "site-packages")
    assert not got.other_version and set(got.premises) == {"frame-code-on-disk", "cpython311-frame-form"}
    # the deployed file holds other code at line 6: the whole record places no frame
    moved = tuple(line.replace("raise ValueError(x)", "raise KeyError(x)") for line in block)
    other = P.frames_of(L.Record(rec.token, rec.machine, rec.file, rec.log, rec.offset, rec.head, moved, False,
                                 rec.kind, rec.time, rec.cuts, rec.premises, rec.reason), index)
    assert other.other_version and not any(fr.placed for blk in other.blocks for fr in blk.frames)


def test_a_real_handed_fill_names_its_loggers_chain_through_the_real_logger_premises() -> None:
    """3.15.87 through the map's real panda.view logger_premises, as DRIVER hands it (v0.45.20): the std15s caller
    hands the make_logger Logger at jedi_job_generator_msg_processor.py:78, whose record rests on module-stores-seen.
    A JobGenerator line drops that fill by its names and the removal names the chain's key beside the names'; a line
    of the module's own name places through it, carrying the chain's key.  With no view, neither names it."""
    (printed,) = [PV.print_site_from_json(r) for r in REAL15["print_sites"]]
    frag = _fragment(handed_loggers=REAL15["handed_loggers"], hand_ins=REAL15["hand_ins"])
    made = {one.key: one for one in (PV.logger_from_json(r) for r in REAL15["loggers"])}
    assert isinstance(printed.scope, K.DefKey)
    handed = CV.handed_loggers_of(frag, printed.scope, 0)
    assert handed is not None
    (caller,) = handed.callers
    (key,) = caller.loggers
    chain = PV.logger_premises(key, made)
    assert chain == ("module-stores-seen",)

    def place(line: str, view: bool) -> tuple[tuple[P.Placed, ...], list[tuple[str, str | None]]]:
        rec = _formed(line)
        removed: list[tuple[str, str | None]] = []
        got = P.placings(rec, [P.Candidate(printed, rec.cuts, (), ())], PV.match, PV.filled, None,
                         handed_of=lambda p, i: CV.handed_loggers_of(frag, p.scope, i)
                         if isinstance(p.scope, K.DefKey) else None, logger_of=made.get,
                         names_of_logger=lambda k: PV.line_names_of_logger(k, made), removed=removed,
                         logger_premises=(lambda k: PV.logger_premises(k, made)) if view else None)
        return got, removed

    _, removed = place(TRIM_LINE, True)  # panda.log.JobGenerator: the fill is dropped by its names
    assert "module-stores-seen" in {k for k, _ in removed}
    own, _ = place(OWN_LINE, True)
    (filled,) = [pl for pl in own if pl.handed == key]
    assert "module-stores-seen" in filled.premises
    _, bare = place(TRIM_LINE, False)
    assert "module-stores-seen" not in {k for k, _ in bare}


def test_driver_hands_census_boundary_of_through_census_bounds_a_key_with_no_census_is_unknown() -> None:
    """3.15.88 (R1386 1), DRIVER's side: line_unplaced reads core.view's census_boundary_of through place.census_bounds.
    The real view raises on a key outside the census premise list; the adapter answers None for it (unknown, never ()
    and never an error), and a census key gets its stamp's boundary keys -- so census-boundary names each union key."""
    from bamboo.codemap.panda.logfiles import UnreadWriters

    frag = _fragment()

    def raw(key: str) -> Any:
        return CV.census_boundary_of(frag, key)

    try:
        raw("no-such-premise")
        raised = False
    except ValueError:
        raised = True
    assert raised  # the view refuses a key it has no census for; the adapter must not pass that on
    of = P.census_bounds(raw)
    assert of("no-such-premise") is None
    seen = of(CV.CENSUS_CALLERS_SEEN)
    assert seen is not None and "outside-the-pin" in seen
    rec = L.Record(L.Token("q0", 1, "records-r1.jsonl", 1), "m1", "panda-DBProxy.log", "panda-DBProxy.log", 0,
                   "head", (), False, "formed", None, (), (), None)
    answer = UnreadWriters("panda-DBProxy.log", (), ((CV.CENSUS_CALLERS_SEEN, "holds"), ("no-such-premise", "holds")))
    got = P.line_unplaced(rec, [], lambda log: answer, of)
    assert got is not None and got.code["reason"] == P.CENSUS_BOUNDARY
    assert got.bounds == ((CV.CENSUS_CALLERS_SEEN, seen), ("no-such-premise", None))


def test_the_positive_list_reads_the_real_premise_facts_and_census_views() -> None:
    """3.15.85 through the map's real views (core.view premise_facts_of / census_premise_of, as DRIVER hands them):
    a claim resting on the stamped mcp-dated (T, held) and on callers-seen (holds) stands and names mcp-dated as a
    stated-fact item copied from the stamp; contract.check_stated_facts accepts it against the same entries and
    refuses a changed one; not held, or a dump with no premise_facts, withholds."""
    from bamboo.codemap.core import census as CC
    from bamboo.codemap.core import unheld as U
    from bamboo.querier import contract as CT
    from bamboo.querier import positive as POS

    entry = {"key": "mcp-dated", "source": "T", "as_of": "2026-12-18T12:17:00Z", "agrees_with": [],
             "answers": [{"name": "relayed-1.md", "sha256": "a" * 64}, {"name": "relayed-2.md", "sha256": "b" * 64}],
             "classes": [], "unresolved": [], "pins": []}  # fmt: skip
    stamp = CC.CensusStamp(CC.UNHELD_REFERENCES, CC.OVER[CC.UNHELD_REFERENCES], U.FORMS,
                           CC.BOUNDARIES[CC.UNHELD_REFERENCES], 0, hits=(),
                           premises=(CC.Verdict(CC.CALLERS_SEEN, CC.HOLDS),))  # fmt: skip
    frag = MapFragment(map_id="panda", derived_from="source-root:/pin", censuses=[CC.census_json(stamp)],
                       premise_facts={"file": "facts.json", "sha256": "1" * 64, "premises": [entry]})
    facts = PV.premise_facts_of(frag)
    assert facts is not None
    premises = [("mcp-dated", None), (CV.CENSUS_CALLERS_SEEN, PV.census_premise_of(frag, CV.CENSUS_CALLERS_SEEN))]
    got = POS.stand(premises, facts, {"mcp-dated": CV.HELD})
    assert got.stands and got.withheld == () and len(got.facts) == 1
    item = got.facts[0]
    assert item["source"] == "T" and item["as_of"] == "2026-12-18T12:17:00Z" and item["covers"] is None
    result = {"steps": [{"premises": [item]}]}
    listed = POS.listed(POS.DECLARED).facts
    CT.check_stated_facts(result, facts, listed, {"mcp-dated"})
    changed = {"steps": [{"premises": [{**item, "answers": item["answers"][:1]}]}]}
    try:
        CT.check_stated_facts(changed, facts, listed, {"mcp-dated"})
    except CT.StatedFactMismatch:
        pass
    else:
        raise AssertionError("a changed item was accepted")
    assert POS.stand(premises, facts, {}).withheld == (("mcp-dated", POS.NOT_HELD),)
    bare = MapFragment(map_id="panda", derived_from="source-root:/pin", censuses=[CC.census_json(stamp)])
    assert PV.premise_facts_of(bare) is None
    assert POS.stand(premises, PV.premise_facts_of(bare), {"mcp-dated": CV.HELD}).withheld == (
        ("mcp-dated", POS.NOT_HELD),)
