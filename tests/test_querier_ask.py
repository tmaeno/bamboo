"""ASK (bamboo.querier.ask), increment A1: the log asks for expected prints (designs 3.15.99, 3.15.14; R1558).

The unit tests hand in fakes of the map's views (templates as lists of literal texts); the wiring tests run the
map's real print_site_from_json, core.texts.literals, LogFilesReader and core.deployment.rows_of over records cut
from the e6s dump and the std13s wiring fixture, and check each body against the harness's own reader of asks.
"""

from __future__ import annotations

import datetime
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import pytest

from bamboo.codemap.core import expr as E
from bamboo.querier import ask as A
from bamboo.scripts.panda.fieldtest import record as R

T0 = datetime.datetime(2026, 12, 19, 17, 0, 0, 250000)
T1 = datetime.datetime(2026, 12, 19, 18, 0, 0, 1)


@dataclass(frozen=True)
class LogFile:
    file: str
    how: str


@dataclass(frozen=True)
class LogFiles:
    files: tuple[LogFile, ...]
    premises: tuple[tuple[str, str], ...] = ()
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class Row:
    file: str
    group: str
    state: str
    date_taken: str = "2026-12-04T10:00:00Z"


FOLLOWED = LogFiles((LogFile("panda-x.log", "followed"),), (("handlers-read", "assumed"),))
ROWS = {"panda-x.log": [Row("panda-x.log", "jedi", "listed-nonempty"), Row("panda-x.log", "server", "not-listed")]}


def _asks(sites: dict[str, list[list[str]]], files: Optional[dict[str, Optional[LogFiles]]] = None,
          rows: Optional[dict[str, list[Row]]] = ROWS, start: datetime.datetime = T0,
          end: datetime.datetime = T1) -> A.Asks:
    answers: dict[str, Optional[LogFiles]] = dict.fromkeys(sites, FOLLOWED) if files is None else files
    return A.log_asks(list(sites), start, end, templates_of=lambda site: sites[site],
                      literals=lambda template: template, files_of=answers.get,
                      rows_of=lambda file: None if rows is None else rows.get(file, []))


def test_a_templates_string_is_its_longest_non_blank_segment_within_one_line():
    """R1558 1: record.py greps line by line, so a string never holds a line break; the longest segment of the
    literals split at their breaks is taken, the first of equal length."""
    assert A.one_line_string(["ab\nthe longest segment\nc", "short"]) == "the longest segment"
    assert A.one_line_string(["xy\nzw"]) == "xy"
    # a template whose only non-blank text lies across a break still has a one-line segment: no site moves to
    # "no literal" by the split
    assert A.one_line_string(["\n  done\n"]) == "  done"
    assert A.one_line_string(["  ", "\n", ""]) is None


def test_the_segment_is_chosen_by_its_stripped_text_and_sent_as_written():
    """R1560: "    a" says less than "abcd" though it is longer; the chosen segment keeps its whitespace, since it
    stands verbatim in the printed line and the stripped text would match more lines ("done" in "undone")."""
    assert A.one_line_string(["    a", "abcd"]) == "abcd"
    assert A.one_line_string(["x", " done "]) == " done "
    assert A.one_line_string([" ab ", "cd"]) == " ab "


def test_the_strings_are_one_per_template_unioned_sorted_and_the_shortest_is_carried():
    (one,) = _asks({"s1": [["<jediTaskID=", "> ", "done"], ["failed to read\nthe spec", "x"], ["<jediTaskID="]]}).asks
    assert one.body["strings"] == ["<jediTaskID=", "failed to read"]
    assert one.shortest == len("<jediTaskID=")
    assert all("\n" not in s for s in one.body["strings"])


def test_the_body_is_the_harness_ask_form_and_passes_its_reader(tmp_path: Path):
    got = _asks({"s1": [["<jediTaskID=", "> done"]], "s2": [["a"]]})
    assert [one.body for one in got.asks][0] == {
        "name": "panda-x.log", "service": "unsettled", "machine": None, "strings": ["<jediTaskID="],
        "window": ["2026-12-19 17:00:00", "2026-12-19 18:00:01"], "whole_records": True}
    path = tmp_path / "asks.jsonl"
    path.write_text("".join(json.dumps({"ask": one.body, "step": "s", "why": "w"}) + "\n" for one in got.asks))
    assert [entry["ask"] for entry in R.read_asks(path)] == [one.body for one in got.asks]
    # no minimum length: a one-character string is asked, and its length is carried for the harness's price
    assert got.asks[1].body["strings"] == ["a"] and got.asks[1].shortest == 1


def test_the_window_covers_the_askers_to_the_second():
    assert A.window_of(T0, T1) == ["2026-12-19 17:00:00", "2026-12-19 18:00:01"]
    whole = datetime.datetime(2026, 12, 19, 18, 0, 0)
    assert A.window_of(whole, whole) == ["2026-12-19 18:00:00", "2026-12-19 18:00:00"]
    with pytest.raises(ValueError):
        A.window_of(T1, T0)


def test_one_ask_per_file_carries_the_answers_premises_reasons_and_the_files_table_rows():
    two = LogFiles((LogFile("panda-x.log", "module"), LogFile("panda-y.log", "module"),
                    LogFile("panda-x.log", "module")), (), ("module only",))
    got = _asks({"s1": [["done"]]}, files={"s1": two}).asks
    assert [(one.file, one.reasons, one.rows) for one in got] == [
        ("panda-x.log", ("module only",), tuple(ROWS["panda-x.log"])), ("panda-y.log", ("module only",), A.NO_ROW)]
    (one,) = _asks({"s1": [["done"]]}).asks
    assert one.premises == (("handlers-read", "assumed"),) and one.reasons == ()
    # no table recorded: rows None, never "no row"
    (none,) = _asks({"s1": [["done"]]}, rows=None).asks
    assert none.rows is None


def test_a_site_with_nothing_to_ask_by_is_not_asked_and_says_why():
    files = {"s1": FOLLOWED, "s2": None, "s3": LogFiles((), (), ("logger not held",)), "s4": FOLLOWED}
    got = _asks({"s1": [["  ", "\n"]], "s2": [["done"]], "s3": [["done"]], "s4": [["done"]]}, files=files)
    assert [(one.site, one.why, one.reasons) for one in got.not_asked] == [
        ("s1", A.NO_LITERAL, ()), ("s2", A.NO_FILES_ANSWER, ()), ("s3", A.NO_FILES, ("logger not held",))]
    assert [one.site for one in got.asks] == ["s4"]


def test_each_site_is_asked_once_in_the_order_handed():
    got = A.log_asks(["s2", "s1", "s2"], T0, T1, templates_of=lambda site: [["done"]], literals=lambda t: t,
                     files_of=lambda site: FOLLOWED, rows_of=lambda file: [])
    assert [one.site for one in got.asks] == ["s2", "s1"]


# Wiring: the map's real views over records cut from the e6s dump (fixture about), and the std13s wiring fixture.

FIXTURES = Path(__file__).parent / "fixtures"


def _fragment(**more: Any) -> Any:
    from bamboo.codemap.core import census as C
    from bamboo.codemap.core.instancestores import NONE as NO_INSTANCES
    from bamboo.codemap.core.models import MapFragment
    from bamboo.codemap.panda import censusbuild as CB

    stamps = CB.stamps((), (), True, (), (), (), (), (), (), (), nonlocal_stores=(), level_names=(),
                       instances=NO_INSTANCES, write_premises=(), handlers=None, sources=None)
    return MapFragment(map_id="panda", derived_from="source-root:/pin",
                       censuses=[C.census_json(one) for one in stamps], **more)


def _real(fragment: Any, sites: list[Any]) -> A.Asks:
    from bamboo.codemap.core import deployment as D
    from bamboo.codemap.core.texts import literals
    from bamboo.codemap.panda import view as PV

    reader = PV.LogFilesReader(fragment)
    return A.log_asks(sites, T0, T1, templates_of=lambda site: [one.template for one in reader.records[site]],
                      literals=literals, files_of=reader.of, rows_of=lambda file: D.rows_of(fragment, file))


def test_a_real_followed_print_gives_one_ask_its_harness_reader_takes(tmp_path: Path):
    from bamboo.codemap.panda import view as PV

    cut = json.loads((FIXTURES / "querier_ask_e6s.json").read_text())
    fragment = _fragment(print_sites=cut["print_sites"], loggers=cut["loggers"],
                         stream_redirects=cut["stream_redirects"], deployment=cut["deployment"])
    (site,) = {PV.print_site_from_json(row).key.site for row in cut["print_sites"]}
    got = _real(fragment, [site])
    assert got.not_asked == ()
    (one,) = got.asks
    assert one.file == "panda-api_job.log" and ("handlers-read", "assumed") in one.premises and one.reasons == ()
    assert sorted((row.group, row.state) for row in one.rows or ()) == sorted(
        (row["group"], row["state"]) for row in cut["deployment"]["rows"])
    assert one.body["strings"] and all("\n" not in s for s in one.body["strings"])
    assert one.shortest == min(map(len, one.body["strings"]))
    path = tmp_path / "asks.jsonl"
    path.write_text(json.dumps({"ask": one.body, "step": "s", "why": "w"}) + "\n")
    assert R.read_asks(path)[0]["ask"] == one.body


def test_a_real_print_whose_logger_is_not_held_is_not_asked_with_the_maps_reasons():
    from bamboo.codemap.panda import view as PV

    real = json.loads((FIXTURES / "querier_wiring_std13s.json").read_text())
    fragment = _fragment(print_sites=real["print_sites"], loggers=real["loggers"], hand_ins=real["hand_ins"],
                         handed_loggers=real["handed_loggers"])
    sites = list(dict.fromkeys(PV.print_site_from_json(row).key.site for row in real["print_sites"]))
    got = _real(fragment, sites)
    assert got.asks == ()
    assert [(one.why, "logger not held" in one.reasons) for one in got.not_asked] == [(A.NO_FILES, True)] * 2


# --- a print's text beside the row's id (design 3.15.143) ---------------------------------------------------------------


def _hole(**more: Any) -> E.Hole:
    return E.Hole(None, **more)


@pytest.mark.parametrize(("parts", "prefix", "text"), [
    (["start"], ["f < id=", "ID", " > "], "f < id=7"), (["done id=", "ID", " of ", "X"], (), "done id=7"),
    # from the last hole or line break on, with no blank at its head, and nothing past the id
    (["X", " on id=", "ID"], (), "on id=7"), (["a line\n  id=", "ID", "\nmore"], (), "id=7"),
    (["start id=", "ID"], ["X", " > "], "> start id=7"),
    # the longest, where the id stands twice
    (["id=", "ID", " again by id=", "ID"], (), "again by id=7"),
    # none with no text before it
    (["ID", " is done"], (), None), (["X", "ID"], (), None), (["a\n", "ID"], (), None), (["start"], (), None),
])  # fmt: skip
def test_a_prints_text_is_what_stands_before_the_id_with_the_id(parts: Any, prefix: Any, text: Optional[str]) -> None:
    named: list[E.Hole] = []

    def read(each: Any) -> tuple[Any, ...]:
        out: list[Any] = [_hole() if one in ("ID", "X") else E.Literal(one) for one in each]
        named.extend(hole for one, hole in zip(each, out, strict=True) if one == "ID")
        return tuple(out)

    template = E.Template("fstring", read(parts), None, read(prefix))
    assert A.row_string(template, named, "7") == text


@pytest.mark.parametrize(("hole", "text"), [
    (_hole(conversion="s"), "id=7"), (_hole(written="%s"), "id=7"), (_hole(written="%d"), "id=7"), (_hole(written="{}"), "id=7"),
    (_hole(conversion="r"), None), (_hole(spec=E.Template("fstring", (E.Literal(">9"),))), None), (_hole(written="%05d"), None),
    (_hole(after=" "), None)])  # fmt: skip
def test_a_hole_that_may_print_the_id_in_another_form_gives_no_text(hole: E.Hole, text: Optional[str]) -> None:
    assert A.row_string(E.Template("fstring", (E.Literal("id="), hole)), [hole], "7") == text
