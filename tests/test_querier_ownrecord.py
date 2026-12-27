"""The run that made a history row, by its own lines (design 3.15.149, A), over a small pin whose recorder prints nothing:
what the code must show of a call's def, and what the held lines must show of one run."""

from __future__ import annotations

import datetime
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.texts import HoleKey
from bamboo.codemap.sql import keys as SK
from bamboo.querier import ownrecord, ownwrite, positive, stayed, stays
from bamboo.querier.assumed import LINES_IN_ORDER, RECORDING_ON
from bamboo.querier.laidrows import HistoryRow, RowsToken
from bamboo.querier.ownrecord import OwnRecords
from bamboo.querier.ran import MAY_BE_THIS_ROW, THIS_ROW
from tests import test_querier_stayed as small
from tests.test_querier_stayed import LOG, STATUS, TASKS, Ends, Pin

RECORD = """\
        def record(self, key, state, info=None, now=True, queue=None):
            if not hasattr(cfg, "record_statuschange") or cfg.record_statuschange is not True:
                return
            given = {":id": key, ":s": state}
            if info is None:
                return
            try:
                if now:
                    self.cur.execute("COPY", given)
                elif queue is not None:
                    self.cur.execute("COPY2", queue)
            except Exception:
                raise RuntimeError("failed")
            return
"""
SAID = """\
        def said(self, task, state, was):
            log.info(f"{task} begins")
            changed = False
            for turn in range(1):
                try:
                    self.conn.begin()
                    if state == "none":
                        state = "nothing"
                    self.cur.execute("STRAIGHT", {":id": task, ":s": state})
                    count = self.cur.rowcount
                    log.info(f"{task} n={count} old={was} new={state}")
                    if count == 1:
                        changed = True
                    if was in ("sent", "starting") and state == "running":
                        self.measure(task)
                    if changed and was is not None and was != state:
                        self.record(task, state, info={"a": was})
                    self.conn.commit()
                    log.info(f"{task} done")
                    return True
                except Exception:
                    self.conn.rollback()
                    if turn < 1:
                        continue
                    return False

        def measure(self, job):
            log.info(f"measure {job}")
            self.conn.rollback()
"""
HISTORY = SimpleNamespace(table=LOG, row_key=(SK.ColumnKey(LOG, "id"),), value=SK.ColumnKey(LOG, "status"))
AT = datetime.datetime(2026, 12, 1, 12)
SKEW = datetime.timedelta(seconds=1)


@pytest.fixture(autouse=True)
def _whole(monkeypatch: pytest.MonkeyPatch) -> None:
    """The texts of the small pin are whole as they stand."""
    monkeypatch.setattr(stayed, "shows_the_value", ownrecord.shows_the_value)


def _recorders(at: Path, said: str = SAID, record: str = RECORD, commit: str = "commit()", **parts: Any) -> stayed.Recorders:
    """The recorders of a pin of *said* and *record*, whose prints are had as the source writes them."""
    made = Pin(at, record, said)

    def lines(word: str, name: str) -> list[int]:
        start = made.line(f"def {name}(")
        ends = [n for n, line in enumerate(made.lines, 1) if n > start and line.lstrip().startswith("def ")]
        return [n for n, line in enumerate(made.lines, 1) if word in line and start < n < min(ends, default=10**6)]

    told = [Ends(name, lines(commit, name), lines("rollback()", name),
                 [(one, ("rollback",), False)
                  for one in [*lines("self.measure(", name), *lines("self.undo(", name), *lines("self.store(", name)]])
            for name in ("said", "measure", "store") if f"def {name}(" in said]  # fmt: skip
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(small.TEXTS, "COPY2", (small.VALUES, LOG))
        views = made.views(copy=small.VALUES, through=told, aside="COPY2", **parts)
    for def_ in views.flow.index.records:
        if def_.qualname in ("Proxy.said", "Proxy.measure", "Proxy.record"):
            for site in views.path.stand_in.prints_of(def_):
                call: Any = views.flow.expr_of(site.span)
                text = call.args[0]
                views.logs.records[site] = [SimpleNamespace(  # type: ignore[index]
                    key=SimpleNamespace(site=site, logger=None),
                    template=text if isinstance(text, E.Template) else E.Template("plain", (E.Literal(text.value),)))]
    got = stayed.Recorders(views, STATUS, HISTORY)
    got.pin.__dict__["small"] = made
    return got


def _own(got: stayed.Recorders) -> Optional[ownrecord.Own]:
    return next(iter(got._says.values()), None)


def _without(text: str, of: str = SAID) -> str:
    assert of.count(text) == 1, text
    return of.replace(text, "")


def _put(old: str, new: str, of: str = SAID) -> str:
    assert of.count(old) == 1, old
    return of.replace(old, new)


# --- what the code shows ----------------------------------------------------------------------------------------------


def test_a_def_that_prints_what_it_changed_and_that_it_ended_says_that_it_recorded(tmp_path: Path) -> None:
    own = _own(got := _recorders(tmp_path))
    assert own is not None and got.recordings[0].alone is None
    line = got.pin.__dict__["small"].line
    assert [site.span.line for site in (own.begins, own.says, own.ends)] == [line("begins"), line("n={count}"), line("done")]
    assert (own.old.name, own.new.name) == ("was", "state") and own.rests == ((RECORDING_ON, "assumed"),)
    (undoes,) = own.undoes
    assert undoes.at.line == line("self.measure(") and undoes.first is not None
    assert undoes.first.span.line == line('f"measure') and [(value.name, texts) for value, texts in undoes.asks] == [
        ("was", {"sent", "starting"}), ("state", {"running"})]  # fmt: skip
    # its lines are among those a round asks for, each with what names the row
    (wanted,) = [one for one in got.looked_for() if own.says in one.holds]
    assert set(wanted.holds) == {own.begins, own.says, own.ends, undoes.first} and not wanted.needed
    # the setting is a fact of the machines that nobody has answered for: a claim on it is withheld
    assert positive.stand(own.rests, None, {}).withheld


SAYS = '                    log.info(f"{task} n={count} old={was} new={state}")\n'
DONE = '                    log.info(f"{task} done")\n'
COMMIT = "                    self.conn.commit()\n"
FLAG = "if changed and was is not None and was != state:"


@pytest.mark.parametrize("said", [
    _without('            log.info(f"{task} begins")\n'),
    _without(SAYS),
    _without(DONE),
    _put(SAYS, SAYS.replace("n={count} ", "")),  # no row count
    _put(SAYS, SAYS.replace(" old={was}", "")),
    _put(SAYS, SAYS.replace(" new={state}", "")),
    _put(SAYS, SAYS.replace("{task}", "one")),  # it names no row
    _put(SAYS, SAYS + '                    state = "other"\n'),  # the call hands over another value than it shows
    _put(SAYS, SAYS + '                    was = "other"\n'),
    _put(SAYS, "                    if turn:\n    " + SAYS),  # a run that changed a row may print none
    _put(DONE, "").replace(COMMIT, DONE + COMMIT),  # it does not show that the commit ran
    _put("range(1)", "range(2)"),  # another turn may come to the commit without the write
    _put(FLAG, "if changed and was != state and self.mood:"),  # a part that is not read
    _put(FLAG, "if changed and was is not None:"),  # no two values are compared
    _put(FLAG, "if changed and was != self.old:"),
    _put("changed = True", "changed = self.sure"),
    _put("                    if changed and", "                    changed = self.sure\n                    if changed and"),
    _put(COMMIT, "                    if turn:\n                        self.conn.rollback()\n" + COMMIT),
    _put('":s": state}', '":s": was}'),  # the statement gives another value than the call hands over
    _put(SAYS, SAYS + '                    if turn:\n                        self.conn.commit()\n                        return\n'),
    SAID.replace("{task}", "{task.id}").replace('":id": task', '":id": task.id').replace("record(task", "record(task.id"),
    *(_put(SAYS, "                    while True:\n    " + SAYS + f"                        if self.a:\n"
           f'                            {name} = "other"\n                        if self.b:\n                            break\n')
      for name in ("was", "state")),  # by the same bindings, and by another turn's
    _put('            log.info(f"{task} begins")\n', '            while True:\n                log.info(f"{task} begins")\n'
         "                if self.a:\n                    break\n"),  # fmt: skip
    _put('            log.info(f"{task} begins")\n', '            if self.a:\n                log.info(f"{task} begins")\n'),
    _put(DONE, "                    while True:\n    " + DONE + "                        if self.a:\n                            break\n"),
    _put("range(1)", "range(2)").replace(SAYS, "").replace("                        changed = True\n",
                                                           "                        changed = True\n    " + SAYS),  # fmt: skip
    _put("range(1)", "range(2)").replace("                    self.conn.rollback()\n                    if turn", "                    if turn"),
    _put(FLAG, "if changed:\n                      if was is not None and was != state:"),
    _put(FLAG, "if changed and task is not None and was != state:"),
    _put("changed = True", "changed = None"),
    _put("                    if changed and", "                    if turn:\n                        changed = self.sure\n"
         "                    if changed and"),  # fmt: skip
], ids=["begins", "says", "ends", "count", "old", "new", "no-row", "new-again", "old-again", "may-not-say", "before-the-commit",
        "turns", "a-part", "no-two", "another-old", "flag", "flag-again", "rollback", "another-value", "no-call", "an-attribute", "old-in-turns", "new-in-turns",
        "begins-in-turns", "may-not-begin", "ends-in-turns", "says-of-one-turn", "turns-with-no-rollback", "two-tests", "another-asked", "no-flag", "may-be-another-flag"])  # fmt: skip
def test_a_def_that_leaves_one_of_these_out_does_not_say_it(tmp_path: Path, said: str) -> None:
    assert _own(_recorders(tmp_path, said)) is None


@pytest.mark.parametrize(("record", "said", "shown"), [
    (RECORD, SAID, [(RECORDING_ON, "assumed")]),
    (_put('if not hasattr(cfg, "record_statuschange") or cfg.record_statuschange is not True:', "if self.off:", RECORD), SAID,
     None),  # a way out that nothing says of
    (_put("cfg.record_statuschange is not True", "cfg.another is not True", RECORD), SAID, None),
    (_put("cfg.record_statuschange is not True", "self.off", RECORD), SAID, None),
    (RECORD, _put(', info={"a": was})', ")"), None),  # it returns with no row
    (RECORD, _put(', info={"a": was})', ', info={"a": was}, now=False)'), None),  # it is put aside
    (RECORD, _put(', info={"a": was})', ", info=was)"), None),  # not known
    (RECORD, _put(', info={"a": was})', ', info={"a": was}, now=was)'), None),  # it may be put aside
    (_put("elif queue is not None:", "else:", RECORD), _put(', info={"a": was})', ', info={"a": was}, now=was)'), None),
    (_put("            if info is None:\n                return\n", "", RECORD), SAID, [(RECORDING_ON, "assumed")]),
    (RECORD.split("            given")[0].rsplit("            if not", 1)[0] + "            given" + RECORD.split("            given")[1],
     SAID, []),  # no setting
    # an INSERT that failed left no row, and the recorder came back all the same
    (_put('raise RuntimeError("failed")', "pass", RECORD), SAID, None),
    (_put('raise RuntimeError("failed")', "return", RECORD), SAID, None),
    (_put('raise RuntimeError("failed")', 'self.a = 1\n                raise RuntimeError("failed")', RECORD),
     SAID, [(RECORDING_ON, "assumed")]),
    (_put("            except Exception:\n                raise RuntimeError(\"failed\")\n",
          "            except KeyError:\n                pass\n", RECORD), SAID, None),
    (_put("            except Exception:\n                raise RuntimeError(\"failed\")\n",
          "            finally:\n                self.a = 1\n", RECORD), SAID, None),
], ids=["as-is", "another-test", "another-setting", "half", "no-info", "aside", "info", "may-be-aside", "or-aside", "no-test", "no-setting",
        "swallowed", "returned", "said-and-raised", "one-swallowed", "in-the-end"])  # fmt: skip
def test_the_recorder_wrote_its_row_on_every_way_out_of_it(
        tmp_path: Path, record: str, said: str, shown: Optional[list[Any]]) -> None:  # fmt: skip
    own = _own(_recorders(tmp_path, said, record))
    assert (None if own is None else list(own.rests)) == shown


@pytest.mark.parametrize(("commit", "shown"), [
    ("if not self._commit():\n                        raise RuntimeError(\"no commit\")", True),
    ("if not self._commit():\n                        log.info(\"no commit\")\n                        return False", True),
    ("self._commit()", False),  # it says that it failed by what it returns, which nothing asks
    ("held = self._commit()", False),
    ("if not self._commit():\n                        log.info(\"no commit\")", False),
    ("if self._commit():\n                        raise RuntimeError(\"no commit\")", False),
    ("if not self._commit():\n                        if turn:\n                            raise RuntimeError(\"no commit\")", False),
    ("if not self._commit():\n                        raise RuntimeError(\"no commit\")\n                    else:\n"
     "                        self.a = 1", True),
    ("if -self._commit():\n                        raise RuntimeError(\"no commit\")", False),
], ids=["raises", "returns", "not-asked", "kept", "goes-on", "the-other-way", "may-go-on", "with-else", "another-sign"])
def test_a_commit_that_may_have_failed_does_not_show_that_the_row_stands(tmp_path: Path, commit: str, shown: bool) -> None:
    said = _put(COMMIT, f"                    {commit}\n")
    own = _own(_recorders(tmp_path, said, commit="_commit()"))
    assert (own is not None) == shown


def test_a_call_that_may_undo_the_write_is_shown_away_by_its_first_line_only_where_every_run_prints_it(tmp_path: Path) -> None:
    late = _put('            log.info(f"measure {job}")\n            self.conn.rollback()\n',
                '            self.conn.rollback()\n            log.info(f"measure {job}")\n')  # fmt: skip
    for number, (said, first) in enumerate(((SAID, True), (late, False), (_put('f"measure {job}"', '"measure"'), False),
                                            (_put("self.measure(task)", "self.measure(was)"), False))):
        own = _own(_recorders(tmp_path / str(number), said))
        assert own is not None and [one.first is not None for one in own.undoes] == [first]
    # it ends the transaction by a def of its own
    below = _put(
        'log.info(f"measure {job}")\n            self.conn.rollback()', 'log.info(f"measure {job}")\n            self.undo()')
    own = _own(_recorders(tmp_path / "below", below + "\n        def undo(self):\n            self.conn.rollback()\n"))
    assert own is not None and own.undoes[0].first is not None
    # which calls may end the transaction is not known
    lost = _recorders(tmp_path / "lost")
    lost.pin.__dict__["may_end_of"] = lambda def_: None
    assert stayed.Recorders(lost.pin, STATUS, HISTORY)._says == {}


#: the recorder tells what it did: before its INSERT, past it, and where it only put the row aside
PUT = '                    self.cur.execute("COPY", given)\n'
ASIDE = '                    self.cur.execute("COPY2", queue)\n'
INSERTED = _put(PUT, PUT + '                    log.info(f"{key} inserted {state}")\n', _put(
    ASIDE, ASIDE + '                    log.info(f"{key} queued {state}")\n', RECORD))  # fmt: skip
STARTED = _put("            given = ", '            log.info(f"{key} records")\n            given = ', INSERTED)


def test_a_def_says_that_it_recorded_whatever_its_recorder_prints(tmp_path: Path) -> None:
    for n, record in enumerate((INSERTED, STARTED, _put("            given = ", '            log.info("R1")\n            given = ', RECORD))):
        got = _recorders(tmp_path / str(n), SAID, record)
        assert (own := _own(got)) is not None and got.says_itself(own.one.statements[0]) == own


# --- what the lines show ----------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def got(tmp_path_factory: pytest.TempPathFactory) -> stayed.Recorders:
    return _recorders(tmp_path_factory.mktemp("ownrecord"))


B, S, D = "begins", "says", "ends"


class _Sites(frozenset[Any]):
    """The prints of a line, handed in one order in every process: the last given is the last to come."""

    def __new__(cls, given: Any) -> Any:
        held = tuple(given)
        made = super().__new__(cls, held)
        made.held = held  # type: ignore[attr-defined]
        return made

    def __iter__(self) -> Any:
        return iter(self.held)  # type: ignore[attr-defined]


def _text(got: stayed.Recorders, site: Any) -> str:
    return "".join(part.text for part in got.pin.logs.records[site][0].template.parts if isinstance(part, E.Literal))


class _Lines:
    """HeldLines' face over (print, second, what its message shows, and what else is said of it)."""

    identity, laid = (SK.ColumnKey(TASKS, "id"),), "the laid rows"

    def __init__(self, got: stayed.Recorders, monkeypatch: pytest.MonkeyPatch, *lines: tuple[Any, ...]) -> None:
        own = _own(got)
        assert own is not None
        sites = {B: own.begins, S: own.says, D: own.ends, "measure": own.undoes[0].first}
        for def_ in got.pin.flow.index.records:
            if def_.qualname == "Proxy.record":
                for site in got.pin.path.stand_in.prints_of(def_):
                    sites[next(word for word in ("records", "inserted", "queued", "R1") if word in _text(got, site))] = site
        sites |= {f"kept{n or ''}": one.kept.site for n, one in enumerate(own.undoes) if one.kept is not None}
        self._held, said, places = [], {}, dict[str, int]()
        for number, (word, second, shown, *more) in enumerate(lines):
            where: dict[str, Any] = {"file": "f", "machine": "host", "row": THIS_ROW, **(more[0] if more else {})}
            offset = places[where["file"]] = places.get(where["file"], 0) + 1
            record = small._Record(machine=where["machine"], file=where["file"], offset=offset, token=number,
                                   time=AT + datetime.timedelta(seconds=second))  # fmt: skip
            placed = []
            for one in (word, *where.get("also", ())):
                print_ = got.pin.logs.records[sites[one]][0]
                holes = [HoleKey("m", False, n) for n in range(sum(isinstance(part, E.Hole) for part in print_.template.parts))]
                captures = dict(zip(holes, ("7", *shown), strict=one == word))
                placed.append(SimpleNamespace(print=print_, template=print_.template, captures=captures,
                                              sole=frozenset(captures) - {holes[n] for n in where.get("open", ())}))  # fmt: skip
            self._held.append(SimpleNamespace(sites=_Sites(sites[one] for one in (word, *where.get("also", ()))), placed=tuple(placed),
                                              removed=(), record=record))  # fmt: skip
            said[id(record)] = where["row"]
        for reader in (ownrecord, stayed):
            monkeypatch.setattr(reader, "row_said", lambda record, *args, **more: (
                said[id(record)], SimpleNamespace(premises=("tied",), verdicts=(("tied", "assumed"),))))  # fmt: skip

    def at(self, sites: Any) -> list[Any]:
        return [one for one in self._held if not one.sites.isdisjoint(sites)]


def _begins(value: str = "running", *more: tuple[str, float, str], second: float = 0.5,
            read: Optional[float] = 60) -> stays.Beginning:  # fmt: skip
    """R says *value* and was made at *second* by the host "host"; *more*: other rows of the history, *read* then."""
    def row(value: str, second: float, host: str) -> HistoryRow:
        return HistoryRow(value, AT + datetime.timedelta(seconds=second), RowsToken(1, "rows.json", f"/{second}"), host)

    begins = row(value, second, "host")
    rows = tuple(sorted((begins, *(row(*one) for one in more)), key=lambda one: one.time))
    return stays.Beginning(begins, rows.index(begins), rows, (("log", "assumed"),),
                           None if read is None else AT + datetime.timedelta(seconds=read))  # fmt: skip


def _of_row(got: stayed.Recorders, lines: _Lines, begins: Optional[stays.Beginning] = None,
            missing: Any = lambda *_asked: ()) -> stayed.Stayed:  # fmt: skip
    return got.of_row(begins or _begins(), lines, SKEW, (), ruled_out={}, missing=missing)  # type: ignore[arg-type]


def _run(at: float = 0, old: str = "holding", new: str = "running", count: str = "1", **more: Any) -> list[tuple[Any, ...]]:
    return [(B, at, (), more), (S, at + 0.4, (count, old, new), more), (D, at + 0.6, (), more)]


def test_the_run_that_says_it_recorded_the_value_made_the_row(got: stayed.Recorders, monkeypatch: pytest.MonkeyPatch) -> None:
    answer = _of_row(got, _Lines(got, monkeypatch, *_run()))
    made: Any = answer.recorded.made
    assert answer.recorded.one == got.recordings[0].statements[0] and made.matched == ownwrite.COUNTED and answer.match is None
    assert (made.by.first, made.by.after, made.by.by) == tuple(AT + datetime.timedelta(seconds=one) for one in (0, 0.4, 0.6))
    assert {RECORDING_ON, LINES_IN_ORDER, "tied"} <= {key for key, _verdict in answer.premises}
    assert (RECORDING_ON, "assumed") in answer.premises  # so it stands where the contract lists it


LONG_AGO, LATER, OTHER = -9.0, 9.0, {"file": "g"}


@pytest.mark.parametrize("lines", [
    [],
    _run()[1:], [_run()[0], _run()[2]], _run()[:2],  # each of the three missing
    _run(count="0"), _run(count="2"), _run(old="running"), _run(old="None"),  # the call did not run, or it is not known
    _run(new="holding", old="running"),  # it recorded another value
    _run(old="sent"),  # with the line of the call that may undo it, below
    [_run()[0], *_run()],  # another that began and is not seen to end
    [_run()[0], _run()[1], *_run()[1:]],
    [*_run(), *_run(1)[1:]],  # one after it whose beginning is not held may be any time old
    [_run()[1], *_run()[1:]],  # the line before is no beginning
    [*_run()[:2], (D, 0.6, (), {"also": (B,)})],  # a line of two prints
    [*_run()[:2], (D, 0.6, (), {"also": (B,)}), (D, 0.7, ())],
    [*_run(LONG_AGO)[:2], *_run()],  # one long ago that failed: no line of it shows that
    [*_run(LONG_AGO)[1:], *_run()],  # an end that none began
    [(B, 0, ()), (S, 0.4, ("1", "holding", "running")), (D, 0.6, (), OTHER)],  # three lines in two files
    [*_run(), *_run(0.2, file="g")], [*_run(), (B, 1.0, (), OTHER)],  # one beside it in another file
    _run(row=MAY_BE_THIS_ROW), _run(row="another"), _run(machine="another"),
    [*_run(), (S, 0.5, ("1", "x", "y"), {**OTHER, "row": "another"})],
    [(B, 0, ()), (S, 0.4, ("1", "holding", "running"), {"open": (1,)}), (D, 0.6, ())],  # a text that may be cut otherwise
    [(B, 0, ()), (S, 0.4, ("1", "holding", "running"), {"open": (2,)}), (D, 0.6, ())],
    [(B, 0, ()), (S, 0.4, ("1", "holding", "running"), {"open": (3,)}), (D, 0.6, ())],
    _run(LONG_AGO), _run(LATER),  # not in the row's time
], ids=["none", "no-begin", "no-says", "no-end", "count-0", "count-2", "no-change", "old-none", "another-value", "may-undo",
        "two-begin", "two-say", "ends-again", "two-say-no-begin", "two-prints", "two-prints-between",
        "failed", "ends-first", "two-files", "beside", "begins-beside", "may-be", "another-row",
        "another-host", "loose", "count-open", "old-open", "new-open", "before", "after"])  # fmt: skip
def test_no_run_is_said_to_have_made_it_where_the_lines_leave_it_open(
        got: stayed.Recorders, monkeypatch: pytest.MonkeyPatch, lines: list[Any]) -> None:  # fmt: skip
    if [one[2][1:2] for one in lines[1:2]] == [("sent",)]:
        lines = [*lines, ("measure", 0.5, (), OTHER)]
    answer = _of_row(got, _Lines(got, monkeypatch, *lines))
    assert isinstance(answer.recorded.made, str) and answer.recorded.one is None
    assert RECORDING_ON not in {key for key, _verdict in answer.premises}


@pytest.mark.parametrize("lines", [
    [*_run(LONG_AGO, "sent", "starting"), *_run(), *_run(LATER, "running", "running")],  # a heartbeat after it
    [*_run(LONG_AGO, file="g"), *_run(), *_run(LATER, file="h")],
    _run(old="sent"),  # the call that may undo it is not come to: its first line is not there
    [*_run(old="sent"), ("measure", LATER, (), OTHER)],  # nor in its time
    [*_run(old="sent"), ("measure", 0.5, (), {**OTHER, "machine": "another"})],
    [*_run(), ("measure", 0.5, (), OTHER)],  # the old value keeps the run from it
    [*_run(), *_run(0.1, machine="another")],  # another host's
    [*_run(), (B, 0.65, (), {"also": (D,)})],  # a line of two prints that stands after it
], ids=["others-far", "other-files", "not-undone", "far", "another-hosts", "guarded", "another-host", "two-prints-after"])  # fmt: skip
def test_what_is_surely_of_another_run_does_not_matter(
        got: stayed.Recorders, monkeypatch: pytest.MonkeyPatch, lines: list[Any]) -> None:  # fmt: skip
    assert _of_row(got, _Lines(got, monkeypatch, *lines)).recorded.one is not None


@pytest.mark.parametrize(("more", "named"), [
    ((), True),
    ((("holding", -60, "host"), ("running", 0.5, "another")), True),
    ((("holding", 0.4, "host"),), False),  # the run may have made it: another statement wrote past its own
    ((("running", 1.5, "host"),), False),
    ((("running", 1.7, "host"),), True),  # past the end and the skew
    ((("holding", -0.61, "host"),), True),
    ((("holding", -0.59, "host"),), False),
    ((("holding", -1, "host"),), False),  # a time with no fraction is any of its second
    ((("holding", -2, "host"),), True),
], ids=["one", "far", "before-it", "after-it", "past", "just-before", "within", "whole-second", "whole-far"])  # fmt: skip
def test_the_host_made_no_other_row_in_its_time(got: stayed.Recorders, monkeypatch: pytest.MonkeyPatch,
                                                more: tuple[Any, ...], named: bool) -> None:  # fmt: skip
    answer = _of_row(got, _Lines(got, monkeypatch, *_run()), _begins("running", *more))
    assert (answer.recorded.one is not None) == named


@pytest.mark.parametrize(("read", "named"), [(1.6, True), (1.59, False), (0.5, False), (None, False)],
                         ids=["the-skew-past-the-end", "within", "before-the-end", "not-said"])  # fmt: skip
def test_the_history_was_read_after_the_run_ended(got: stayed.Recorders, monkeypatch: pytest.MonkeyPatch,
                                                  read: Optional[float], named: bool) -> None:  # fmt: skip
    """Read earlier, it may lack the run's own row, and R be another run's."""
    answer = _of_row(got, _Lines(got, monkeypatch, *_run()), _begins(read=read))
    assert (answer.recorded.one is not None) == named


def test_the_row_before_is_shown_by_its_own_run_where_the_history_was_read_since(
        got: stayed.Recorders, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    lines = _Lines(got, monkeypatch, *_run(-60, "sent", "holding"), *_run())
    for read, shown in ((60, True), (-59, False)):
        begins = _begins("running", ("holding", -59.5, "host"), read=read)
        known = got.newest_shown(begins, lines, SKEW, (), lambda *_asked: ())  # type: ignore[arg-type]
        assert (known is not None and known[0] == begins.rows[0]) == shown


def test_two_runs_that_may_have_made_it_leave_it_open(got: stayed.Recorders, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _of_row(got, _Lines(got, monkeypatch, *_run(), *_run(1))).recorded.one is None
    assert _of_row(got, _Lines(got, monkeypatch, *_run(), *_run(1, "running", "holding"))).recorded.one is not None


def test_a_line_that_may_be_missing_leaves_the_statement_open(got: stayed.Recorders, monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[Any] = []

    def missing(sites: Any, until: datetime.datetime) -> tuple[str, ...]:
        asked.append((sites, until))
        return ("a file is not read",)

    answer = _of_row(got, _Lines(got, monkeypatch, *_run()), missing=missing)
    own = _own(got)
    assert own is not None and not isinstance(answer.recorded.made, str) and answer.recorded.one is None
    assert asked == [(frozenset(own.prints), AT + datetime.timedelta(seconds=0.6) + SKEW)]


def test_the_statement_takes_the_row_the_lines_name(got: stayed.Recorders, monkeypatch: pytest.MonkeyPatch) -> None:
    lines = _Lines(got, monkeypatch, *_run())
    lines.identity = (SK.ColumnKey(TASKS, "another"),)  # type: ignore[misc]
    assert _of_row(got, lines).recorded.one is None


def test_a_call_whose_first_line_is_not_known_may_have_undone_the_write(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    got = _recorders(tmp_path, _put('            log.info(f"measure {job}")\n', "") + '            log.info("measured")\n')
    assert _of_row(got, _Lines(got, monkeypatch, *_run(old="sent"))).recorded.one is None
    assert _of_row(got, _Lines(got, monkeypatch, *_run())).recorded.one is not None


# --- each run the def says of (B1) ------------------------------------------------------------------------------------


def test_the_def_says_of_every_run_what_it_changed(got: stayed.Recorders, monkeypatch: pytest.MonkeyPatch) -> None:
    own = _own(got)
    assert own is not None
    lines = _Lines(got, monkeypatch, *_run(), *_run(10, "None", "failed", "0", machine="another", file="g"),
                   *_run(20, row=MAY_BE_THIS_ROW), *_run(30, row="another"),
                   (S, 40, ("1", "holding", "running"), {"open": (1, 2, 3)}),
                   (S, 50, ("1", "holding", "running"), {"also": (D,)}))  # fmt: skip
    found, rests = OwnRecords(got.pin).writes(own, lines, ())  # type: ignore[arg-type]
    said = [((one.at - AT).total_seconds(), one.host, one.rows, one.old, one.new) for one in found]
    assert said == [(0.4, "host", "1", "holding", "running"), (10.4, "another", "0", "None", "failed"),
                    (20.4, "host", None, None, None), (30.4, "host", None, None, None),
                    (40, "host", None, None, None), (50, "host", None, None, None)]  # fmt: skip
    assert found[0].place == ("f", 2) and found[1].place == ("g", 2) and ("tied", "assumed") in rests
    assert [one.recorded for one in found[:2]] == [True, False]
    assert not ownrecord.Wrote(AT, ("f", 1), "host", "1", "running", "running").recorded


def test_the_def_says_it_of_the_statement_that_one_call_records(got: stayed.Recorders) -> None:
    (one,) = (each for each in got.recordings if each.site in got._says)
    assert got.says_itself(one.statements[0]) is got._says[one.site]
    assert got.says_itself(one.target.statement) is None
    twice = object.__new__(stayed.Recorders)
    twice.__dict__.update(got.__dict__, recordings=[*got.recordings, one])
    assert twice.says_itself(one.statements[0]) is None


def test_the_run_that_says_it_made_the_row_is_the_rows_maker(got: stayed.Recorders, monkeypatch: pytest.MonkeyPatch) -> None:
    answer = _of_row(got, _Lines(got, monkeypatch, *_run()))
    made: Any = answer.recorded.made
    assert got.made_after(answer, lambda *_asked: ()) == (made.by, answer.premises)
    gaps = _of_row(got, _Lines(got, monkeypatch, *_run()), missing=lambda *_asked: ("a file is not read",))
    assert got.made_after(gaps, lambda *_asked: ()) is None
    assert got.made_after(_of_row(got, _Lines(got, monkeypatch)), lambda *_asked: ()) is None


@pytest.fixture(scope="module")
def told(tmp_path_factory: pytest.TempPathFactory) -> stayed.Recorders:
    """The recorder prints before its INSERT and past it."""
    return _recorders(tmp_path_factory.mktemp("told"), SAID, STARTED)


def _told(*recorder: tuple[Any, ...], at: float = 0) -> list[tuple[Any, ...]]:
    first, said, last = _run(at)
    return [first, said, *recorder, last]


WENT, IN = ("records", 0.45, ()), ("inserted", 0.5, ("running",))


@pytest.mark.parametrize("lines, made", [
    ([WENT, IN], True),
    ([WENT, (*IN, {"row": MAY_BE_THIS_ROW})], True),  # it takes no name from them, so that will do
    ([(*WENT, {"row": MAY_BE_THIS_ROW}), IN], True),
    ([], False),  # its lines are lost
    ([WENT], False),
    ([IN], False),
    ([WENT, ("queued", 0.5, ("running",))], False),  # the row was put aside, and not made in the run
    ([WENT, (*IN, {"row": "another"})], False),
    ([WENT, *[("queued", 0.5, ("running",), {"file": "g"})] * 2, (*IN, {"file": "g"})], False),  # as far on in its own
    ([(*WENT, {"machine": "other"}), (*IN, {"machine": "other"})], False),  # each machine has a file of that name
], ids=["both", "may-be", "may-be-before", "none", "not-past", "not-before", "queued", "another-row", "another-file",
        "another-machine"])  # fmt: skip
def test_a_run_that_says_itself_that_it_recorded_holds_its_recorders_lines(
        told: stayed.Recorders, monkeypatch: pytest.MonkeyPatch, lines: list[tuple[Any, ...]], made: bool) -> None:  # fmt: skip
    # no pass is matched: the job's id may be the text the recorder stores as None, so its lines only may be the row's
    monkeypatch.setattr(told, "_passes", lambda *_asked: ((), (), [AT]))
    answer = _of_row(told, _Lines(told, monkeypatch, *_told(*lines)))
    assert answer.match is not None and answer.match.one is None
    assert isinstance(answer.recorded.made, str) is not made
    if made:
        maker = told.made_after(answer, lambda *_asked: ())
        assert maker is not None and maker[0] == answer.recorded.made.by and len(maker[0].places) == 3  # type: ignore[union-attr]


def test_whose_the_recorders_lines_are_is_rested_on_too(told: stayed.Recorders, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(told, "_passes", lambda *_asked: ((), (), [AT]))
    lines = _Lines(told, monkeypatch, *_told(WENT, IN))
    monkeypatch.setattr(stayed, "row_said", lambda *_asked, **_more: (
        THIS_ROW, SimpleNamespace(premises=("the recorder's",), verdicts=(("the recorder's", "assumed"),))))  # fmt: skip
    assert ("the recorder's", "assumed") in _of_row(told, lines).premises


def test_lines_of_the_recorder_outside_the_run_are_not_the_runs(told: stayed.Recorders, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(told, "_passes", lambda *_asked: ((), (), [AT]))
    first, said, last = _run()
    for lines in ([WENT, IN, *_run()], [*_run(), WENT, IN], [first, WENT, IN, said, last]):
        assert isinstance(_of_row(told, _Lines(told, monkeypatch, *lines)).recorded.made, str)


def test_a_print_of_the_recorder_that_does_not_name_the_row_is_not_looked_for(
        told: stayed.Recorders, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    monkeypatch.setattr(told, "_passes", lambda *_asked: ((), (), [AT]))
    (target,) = told.own_targets
    monkeypatch.setattr(told, "own_targets", [replace(target, named=target.named - target.before)])
    assert not isinstance(_of_row(told, _Lines(told, monkeypatch, *_told(IN))).recorded.made, str)


def test_another_recorder_that_prints_nothing_does_not_stand_in_for_the_calls_own(
        told: stayed.Recorders, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    monkeypatch.setattr(told, "_passes", lambda *_asked: ((), (), [AT]))
    silent = replace(told.own_targets[0], statement=told.recordings[0].statements[0], named=frozenset())
    monkeypatch.setattr(told, "own_targets", [silent, *told.own_targets])
    assert isinstance(_of_row(told, _Lines(told, monkeypatch, *_run())).recorded.made, str)


def test_a_recorders_pass_that_is_matched_says_itself_who_made_the_row(
        told: stayed.Recorders, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """The lines that say themselves that they recorded are not asked against it."""
    monkeypatch.setattr(stays, "made", lambda *_asked: stays.NOT_RUN)
    answer = _of_row(told, _Lines(told, monkeypatch, *_told(WENT, IN)))
    assert answer.match is not None and answer.match.one is not None and answer.recorded.made == stays.NOT_RUN


def test_a_recorder_that_prints_gives_its_own_pass_and_not_the_makers() -> None:
    """The run that made the row is of the def that called it; whether each is seen is asked of their own lines."""
    recorders: Any = object.__new__(stayed.Recorders)
    recorders.__dict__["own_targets"] = [SimpleNamespace(named=frozenset({"p"}), before=frozenset({"p"}))]
    match, made = SimpleNamespace(one="the recorder's", until=AT), SimpleNamespace(by="the maker's")
    answer: Any = SimpleNamespace(match=match, recorded=SimpleNamespace(made=made, gaps=()), premises=(("p", None),))
    own, rests = recorders.made_after(answer, lambda *_asked: ())
    assert own == "the recorder's" and rests[0] == ("p", None)
    assert recorders.made_after(answer, lambda *_asked: ("a file is not read",)) is None


def test_a_changed_row_is_not_committed_without_the_line(tmp_path: Path) -> None:
    """Else a run that kept the value may have written it, and no line says so."""
    line = '                    if changed and was is not None and was != state:\n                        log.info'
    late = _put(SAYS, "").replace("                    if changed and was is not None and was != state:\n", line + SAYS.strip()[len("log.info"):] + "\n")
    assert SAYS.strip() in late and _own(_recorders(tmp_path, late)) is None


def test_the_line_stands_before_the_call_on_every_way(tmp_path: Path) -> None:
    after = _put(COMMIT, SAYS + COMMIT, _without(SAYS))
    assert _own(_recorders(tmp_path, after)) is None
