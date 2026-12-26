"""The print that says that a call which may end the transaction ended none (design 3.15.152): what the code of the call and
of the defs below it must show, and which line of a run says it."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from bamboo.codemap.panda.view import closing
from bamboo.querier import keptopen, ownrecord, stayed
from bamboo.querier.ownrecord import MIXED, UNDONE, OwnRecords
from bamboo.querier.path import premises_of
from bamboo.querier.ran import MAY_BE_THIS_ROW
from tests.test_querier_ownrecord import (
    AT,
    SAID,
    SKEW,
    B,
    _begins,
    _Lines,
    _of_row,
    _own,
    _put,
    _recorders,
    _run,
)
from tests.test_querier_ownrecord import _whole as _whole

CALL = "                        self.measure(task)\n"
MARK = """\
                        done = self.measure(task)
                        if done is True:
                            log.info(f"{task} measured")
"""
MEASURE = """\
        def measure(self, job):
            log.info(f"measure {job}")
            got = self.store(job, False)
            if not got:
                self.a = job
                return False
            return True

        def store(self, job, commit=True):
            try:
                if commit:
                    self.conn.begin()
                self.b = job
                if commit:
                    self.conn.commit()
                return True
            except Exception:
                self.conn.rollback()
                return False
"""
KEPT = _put(CALL, MARK).split("        def measure(")[0] + MEASURE


def _k(old: str, new: str, of: str = KEPT) -> str:
    return _put(old, new, of)


def _kept(at: Path, said: str) -> list[Optional[keptopen.Kept]]:
    own = _own(_recorders(at, said))
    assert own is not None
    return [one.kept for one in own.undoes]


def test_a_print_under_what_the_call_returned_says_that_it_ended_none(tmp_path: Path) -> None:
    got = _recorders(tmp_path, KEPT)
    own = _own(got)
    assert own is not None
    (undoes,) = own.undoes
    assert undoes.kept is not None and undoes.first is not None
    assert undoes.kept.site.span.line == got.pin.__dict__["small"].line("{task} measured")
    assert set(own.prints) == {own.begins, own.says, own.ends, undoes.first, undoes.kept.site}


BEFORE = "            got = self.store(job, False)\n"
FAILED = "            if not got:\n                self.a = job\n                return False\n"


@pytest.mark.parametrize("said", [
    _k("if done is True:", "if self.a and done is True:"),
    _k("            return True\n\n", "            if self.a:\n                return True\n            return None\n\n"),
    _k(BEFORE, "            if self.a:\n                self.conn.rollback()\n                return None\n" + BEFORE),
    _k(BEFORE, BEFORE.replace("False", "commit=False")),
    _k(FAILED, FAILED.replace("return False", "return")),
    _k("                if commit:\n                    self.conn.commit()\n",
       "                if commit:\n                    self.a = 1\n                    self.conn.commit()\n"),
    _k("                if commit:\n                    self.conn.commit()\n",
       "                if commit is None:\n                    self.a = 1\n                elif commit:\n                    self.conn.commit()\n"),
    _k("commit=True", "commit=False").replace("self.store(job, False)", "self.store(job)"),
    _k("                self.conn.rollback()\n                return False\n", "                self.conn.rollback()\n"),  # it falls off
    _k("done = self.measure(task)", "done = self.measure(self.same(task))") + "\n        def same(self, job):\n            return job\n",
], ids=["a-part", "may-be-none", "undone-and-none", "by-name", "returns-nothing", "in-the-arm", "two-arms", "by-default", "falls-off", "a-call-beside"])  # fmt: skip
def test_these_are_still_shown(tmp_path: Path, said: str) -> None:
    assert None not in _kept(tmp_path, said)


STORE_TRUE = "                return True\n            except"


@pytest.mark.parametrize("said", [
    # --- the def that calls
    _k("if done is True:", "if done:"),
    _k("if done is True:", "if done is not None:"),
    _k("if done is True:", "if done is False:"),
    _k("if done is True:", "if done == True:"),
    _k("if done is True:", "if done is 'yes':"),
    _k("if done is True:", "if done is True or self.a:"),
    _k("if done is True:", "if self.a is True:"),
    _k('                        if done is True:\n                            log.info(f"{task} measured")\n',
       '                        if done is True:\n                            self.a = 1\n                        else:\n'
       '                            log.info(f"{task} measured")\n'),
    _k('f"{task} measured"', '"measured"'),  # it names no row
    _k("                        if done is True:", "                        if self.a:\n                            done = True\n"
       "                        if done is True:"),
    _k("done = self.measure(task)", "done = not self.measure(task)"),
    _k("done = self.measure(task)", "done, _ = self.measure(task)"),
    _k("done = self.measure(task)", "done = self.measure(task) if self.a else True"),
    _k("                        done = self.measure(task)\n",
       "                        for _ in self.a:\n                            done = self.measure(task)\n"),
    # --- the def called: it ended the transaction and returns True
    _k(BEFORE, "            self.conn.rollback()\n" + BEFORE),
    _k(BEFORE, "            self.conn.commit()\n" + BEFORE),
    _k("            return True\n\n", "            self.conn.commit()\n            return True\n\n"),
    _k(BEFORE, "            if self.a:\n                self.conn.rollback()\n" + BEFORE),
    _k("                self.conn.rollback()\n                return False\n", "                self.conn.rollback()\n                return True\n"),
    _k("                self.conn.rollback()\n                return False\n",
       "                self.conn.rollback()\n            return True\n"),  # the exception swallowed
    _k(STORE_TRUE, "                self.conn.rollback()\n" + STORE_TRUE),
    _k("            except Exception:\n                self.conn.rollback()\n                return False\n",
       "            finally:\n                self.conn.rollback()\n"),
    _k("            except Exception:\n                self.conn.rollback()\n                return False\n",
       "            except Exception:\n                self.conn.rollback()\n            finally:\n                return True\n"),
    # --- what it is handed does not shut the arm
    _k("self.store(job, False)", "self.store(job)"),
    _k("self.store(job, False)", "self.store(job, True)"),
    _k("self.store(job, False)", "self.store(job, self.a)"),
    _k("            try:\n                if commit:", "            commit = self.a\n            try:\n                if commit:"),
    _k("            try:\n                if commit:", "            if self.a:\n                commit = True\n            try:\n                if commit:"),
    _k("                if commit:\n                    self.conn.commit()", "                if commit or self.a:\n                    self.conn.commit()"),
    _k("                if commit:\n                    self.conn.commit()", "                if not commit:\n                    self.conn.commit()"),
    _k("                if commit:\n                    self.conn.commit()",
       "                if commit:\n                    self.a = 1\n                else:\n                    self.conn.commit()"),
    # --- what it returns is not written as True, False or None
    _k("            return True\n\n", "            return got\n\n"),
    _k("            return True\n\n", "            return 1\n\n"),
    _k("                return False\n            return True\n\n", "                return self.a\n            return True\n\n"),
    _k(STORE_TRUE, STORE_TRUE.replace("True", "self.a")),
    # --- what the def below returned is not asked
    _k(FAILED, ""),
    _k(FAILED, "            if not got:\n                self.a = job\n"),
    _k(FAILED, "            if got:\n                return False\n"),
    _k(FAILED, "            if not got:\n                if self.a:\n                    return False\n"),
    _k(FAILED, "            if self.a:\n" + "".join(f"    {one}\n" for one in FAILED.splitlines())),
    _k(FAILED, "            if self.a:\n                got = True\n" + FAILED),
    _k(BEFORE, "            got = self.store(job, False) or self.a\n"),
    _k(BEFORE + FAILED, "            try:\n    " + BEFORE + "            except Exception:\n                return True\n" + FAILED),
    _k(BEFORE + FAILED, "            try:\n    " + BEFORE + "".join(f"    {one}\n" for one in FAILED.splitlines())
       + "            except Exception:\n                self.a = 1\n"),
    _k(BEFORE + FAILED, "            try:\n    " + BEFORE + "                if not got:\n                    return False\n"
       "            except Exception:\n                self.a = 1\n"),  # the call itself raised
    _k(FAILED, FAILED.replace("not got", "-got")),
    _k(FAILED + "            return True\n", "            if not got:\n                return True\n            return False\n"),
    _k(FAILED, "            if not got:\n                if self.a:\n                    return True\n                return False\n"),
    _k(FAILED, "            if self.a:\n" + "".join(f"    {one}\n" for one in FAILED.splitlines()) + "                return True\n"),
    _k("                self.b = job\n", "                self.store(job, False)\n"),
    _k("                self.b = job\n", "                got = self.store(job, False)\n                if not got:\n                    return False\n"),
    _k(BEFORE, "            got = self.measure(job)\n"),
], ids=["true-like", "not-none", "false", "equal", "another-constant", "or", "another-name", "else", "no-row", "bound-again", "not", "unpacked", "either",
        "in-turns",
        "rolled-back", "committed", "commit-at-the-end", "may-roll-back", "rolled-back-true", "swallowed", "below-rolled-back", "finally",
        "finally-true",
        "by-default", "true", "unknown", "rebound", "may-be-rebound", "or-else", "shut-the-other-way", "in-the-else",
        "a-name", "one", "another-return", "below-a-name",
        "not-asked", "goes-on", "asked-the-other-way", "may-go-on", "may-not-ask", "below-bound-again", "below-or", "raised-true",
        "raised-swallowed", "only-the-call-raised", "another-sign", "true-where-false", "may-be-true-where-false",
        "one-of-two-returns",
        "comes-back-unbound", "comes-back", "itself"])  # fmt: skip
def test_a_call_that_may_have_ended_it_and_returned_true_is_not_shown(tmp_path: Path, said: str) -> None:
    assert _kept(tmp_path, said) == [None]


def test_the_def_called_is_the_one_that_runs(tmp_path: Path) -> None:
    """What a decorator hands back is not read, and nor is a call that may run another def, or whose records are not read."""
    around = "        def around(func):\n            return func\n\n"
    said = _k("        def measure(", around + "        @around\n        def measure(")
    assert _kept(tmp_path / "decorated", said) == [None]
    got = _recorders(tmp_path / "pin", KEPT)
    own = _own(got)
    assert own is not None
    at, prints = own.undoes[0].at, [(one.kept.site, got.pin.flow.statement_of(one.kept.site.span)) for one in own.undoes if one.kept]
    reads = keptopen.KeptOpen(got.pin)
    assert reads.of(own.one.target.def_, at, prints) is not None and reads.of(own.one.target.def_, at, []) is None
    for name, answer in (("ends_of", (None, [])), ("may_end_of", None)):
        with pytest.MonkeyPatch.context() as patch:
            patch.setitem(got.pin.__dict__, name, lambda def_, answer=answer: answer)
            assert reads.of(own.one.target.def_, at, prints) is None
    # an end of its own is no call that may be asked what it returned
    ends, line = got.pin.ends_of, got.pin.__dict__["small"].line("got = self.store(")
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(got.pin.__dict__, "ends_of", lambda def_: (ends(def_)[0], [
            *ends(def_)[1], *(one.key for one in got.pin.flow.stmts_of(def_) if one.key.line == line)]))
        assert reads.of(own.one.target.def_, at, prints) is None
    calls = got.pin.sites.calls_from
    other = next(key for key in got.pin.flow.index.records if key.qualname == "Proxy.store")
    for change in ({"open": "x"}, {"mode": "thread"}, {"beside": other}, {"twice": True}):
        def changed(def_: Any, change: Any = change) -> list[Any]:
            out = []
            for one in calls(def_):
                outcomes = []
                for each in one.outcomes:
                    to = [SimpleNamespace(def_=t.def_, via=t.via, mode=change.get("mode", t.mode)) for t in each.targets]
                    beside = [SimpleNamespace(def_=change["beside"], via="instance", mode="inline")] if to and "beside" in change else []
                    one_group = SimpleNamespace(open=change.get("open"), closed=each.closed, targets=(*to, *beside))
                    outcomes += [one_group] * (2 if "twice" in change else 1)  # the same def for two classes of self
                out.append(SimpleNamespace(site=one.site, outcomes=outcomes))
            return out

        with pytest.MonkeyPatch.context() as patch:
            patch.setitem(got.pin.sites.__dict__, "calls_from", changed)
            assert (reads.of(own.one.target.def_, at, prints) is None) == ("twice" not in change)


def test_the_rules_that_closed_a_call_beside_it_are_what_it_rests_on(tmp_path: Path) -> None:
    got = _recorders(tmp_path, KEPT)
    own = _own(got)
    assert own is not None and own.undoes[0].kept is not None
    kept, calls = own.undoes[0].kept, got.pin.sites.calls_from
    closed = SimpleNamespace(open=None, targets=(), closed=SimpleNamespace(name=closing.DRIVER_TALKS_ONLY_TO_DB))
    for word in ("measure", "store"):  # at the call itself, and at the one below it
        line = got.pin.__dict__["small"].line(f"= self.{word}(")
        with pytest.MonkeyPatch.context() as patch:
            patch.setitem(got.pin.sites.__dict__, "calls_from", lambda def_, line=line: [SimpleNamespace(
                site=one.site, outcomes=(*one.outcomes, *([closed] if one.site.span.line == line else ()))) for one in calls(def_)])
            again = keptopen.KeptOpen(got.pin).of(
                own.one.target.def_, own.undoes[0].at, [(kept.site, got.pin.flow.statement_of(kept.site.span))])
        assert again is not None and set(premises_of([closing.DRIVER_TALKS_ONLY_TO_DB])) <= set(again.rests) and again.rests


# --- what the lines show ----------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def got(tmp_path_factory: pytest.TempPathFactory) -> stayed.Recorders:
    return _recorders(tmp_path_factory.mktemp("keptopen"), KEPT)


OTHER = {"file": "g"}
BEGAN, SAYS, DONE = _run(old="sent")
RAN = ("measure", 0.5, (), OTHER)
SHOWN = ("kept", 0.5, ())


def _made(got: stayed.Recorders, monkeypatch: pytest.MonkeyPatch, *lines: Any) -> Any:
    """What the def's own lines say of the run that made the row, or why they do not; the reader over them agrees."""
    own, held = _own(got), _Lines(got, monkeypatch, *lines)
    assert own is not None
    texts = got._texts[own.one.statements[0]]
    made = OwnRecords(got.pin).made(own, _begins(), held, SKEW, (), texts, lambda *_asked: ())  # type: ignore[arg-type]
    assert isinstance(made, str) == isinstance(_of_row(got, held).recorded.made, str)
    return made


@pytest.mark.parametrize(("lines", "why"), [
    ([BEGAN, SAYS, SHOWN, DONE, RAN], None),
    ([BEGAN, SAYS, SHOWN, DONE], None),
    ([BEGAN, SAYS, DONE], None),  # the call did not run
    ([BEGAN, SAYS, DONE, RAN], UNDONE),
    ([BEGAN, SAYS, SHOWN, SHOWN, DONE, RAN], UNDONE),
    ([BEGAN, SHOWN, SAYS, DONE, RAN], UNDONE),
    ([SHOWN, BEGAN, SAYS, DONE, RAN], UNDONE),
    ([BEGAN, SAYS, DONE, SHOWN, RAN], UNDONE),
    # the third of the other file stands where one between the two would, but for the file
    ([BEGAN, SAYS, ("kept", 0.5, (), {"row": "another"}), *[("kept", 0.5, (), {"file": "h"})] * 3, DONE, RAN], UNDONE),
    ([BEGAN, SAYS, ("kept", 0.5, (), {"machine": "another"}), DONE, RAN], UNDONE),
    ([BEGAN, SAYS, ("kept", 0.5, (), {"row": "another"}), DONE, RAN], UNDONE),
    ([BEGAN, SAYS, ("kept", 0.5, (), {"row": MAY_BE_THIS_ROW}), DONE, RAN], UNDONE),
    ([BEGAN, SAYS, ("kept", 0.5, (), {"also": ("measure",)}), DONE], UNDONE),  # it may be the other print's
    ([BEGAN, SAYS, ("kept", 0.5, (), {"row": "another"}), SHOWN, DONE, RAN], None),  # another job's, in the same file
    ([BEGAN, SAYS, SHOWN, DONE, RAN, *_run(0.3, "running", file="h")], MIXED),
    ([BEGAN, SAYS, SHOWN, DONE, RAN, (B, 0.5, (), OTHER)], MIXED),
], ids=["kept", "no-first", "not-run", "no-mark", "two", "before-says", "before-begins", "after-ends", "another-file", "another-machine",
        "another-row", "may-be", "two-prints", "beside-another-row", "beside-another-run", "beside-one-open"])  # fmt: skip
def test_the_line_stands_in_the_run(got: stayed.Recorders, monkeypatch: pytest.MonkeyPatch, lines: list[Any],
                                    why: Optional[str]) -> None:  # fmt: skip
    made = _made(got, monkeypatch, *lines)
    assert made == why if why is not None else not isinstance(made, str)


def test_each_call_that_may_have_undone_it_has_its_own_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The one line says nothing of the other call."""
    second = MARK.replace("done", "both").replace("measured", "measured again")
    pin = _recorders(tmp_path / "two", _k(MARK, MARK + second))
    own = _own(pin)
    assert own is not None and [one.kept is not None for one in own.undoes] == [True, True]
    assert own.undoes[0].kept != own.undoes[1].kept
    for lines, named in (((SHOWN, ("kept1", 0.5, ())), True), ((SHOWN,), False), ((("kept1", 0.5, ()),), False)):
        made = _made(pin, monkeypatch, BEGAN, SAYS, *lines, DONE, RAN)
        assert (made != UNDONE) == named and (not named or not isinstance(made, str))
    # one with no print of its own
    alone = _recorders(tmp_path / "one", _k(MARK, MARK + CALL))
    assert _made(alone, monkeypatch, BEGAN, SAYS, SHOWN, DONE, RAN) == UNDONE


def test_the_line_s_tie_is_what_the_answer_rests_on(got: stayed.Recorders, monkeypatch: pytest.MonkeyPatch) -> None:
    lines, own, keys = _Lines(got, monkeypatch, BEGAN, SAYS, SHOWN, DONE, RAN), _own(got), (("one row", "holds"),)
    assert own is not None
    said, lines._held[2].removed = ownrecord.row_said, ("dropped",)

    def tied(record: Any, placed: Any, sites: Any, *args: Any, **more: Any) -> Any:
        row, _tie = said(record, placed, sites, *args, **more)
        mark = record.offset == 3 and record.file == "f"
        assert more == {"narrowed": ("dropped",) if mark else (), "key_premises": keys}
        key = "the mark's" if mark else "tied"
        return row, SimpleNamespace(premises=(key,), verdicts=((key, "assumed"),))

    monkeypatch.setattr(ownrecord, "row_said", tied)
    made = OwnRecords(got.pin).made(own, _begins(), lines, SKEW, keys, got._texts[own.one.statements[0]], lambda *_asked: ())  # type: ignore[arg-type]
    assert not isinstance(made, str) and "the mark's" in {key for key, _verdict in made[1]}


def test_what_the_def_says_of_every_run_does_not_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The writes that a reader sets aside (aside.Asides) are read by the def's line alone: neither the mark's lines nor the
    call's first take one away or add one, and a run that may have been undone still makes no row."""
    pins = [_recorders(tmp_path / str(n), said) for n, said in enumerate((SAID, KEPT))]
    runs = [*_run(-20, "sent"), *_run(old="sent"), *_run(20, "None", "failed", "0"), RAN]
    found = []
    for pin in pins:
        own = _own(pin)
        assert own is not None
        found.append(OwnRecords(pin.pin).writes(own, _Lines(pin, monkeypatch, *runs), ()))  # type: ignore[arg-type]
        assert _made(pin, monkeypatch, *runs) == UNDONE
    assert found[0] == found[1] and [(one.at - AT).total_seconds() for one in found[0][0]] == [-19.6, 0.4, 20.4]
    # the mark's own line makes it a row's maker, and is no write
    mine = [*runs[3:5], SHOWN, *runs[5:6], RAN]
    assert not isinstance(_made(pins[1], monkeypatch, *mine), str)
    own, marked = _own(pins[1]), _Lines(pins[1], monkeypatch, *mine)
    assert own is not None
    said, _rests = OwnRecords(pins[1].pin).writes(own, marked, ())  # type: ignore[arg-type]
    assert [(one.rows, one.old, one.new) for one in said] == [("1", "sent", "running")]
