"""Why a column holds its value: the lines that may have put it, each with its formula, conditions and inputs.

PanDA's classes are loaded by what is tested, and a process that has loaded them refuses connections: so each run is a
process of its own."""

import json
import subprocess
import sys

import pytest

from bamboo.querier.whyvalue.book import VERSION, Book, BookMismatch

from . import whyvalue_panda as P


def run(*given):
    return subprocess.run(
        [sys.executable, "-m", "bamboo.querier.whyvalue", *map(str, given)],
        capture_output=True,
        text=True,
        timeout=60,
    )


class Pin:
    def __init__(self, root):
        self.root, self.pin = root, root / "pin"
        self.texts = P.written(self.pin)
        self.work = self.texts[P.AT]
        self.book = root / "book.json"
        dump = P.dumped(self.texts, root / "dump.json")
        done = run(
            "make", dump, "--pin", self.pin, "--commit", "c0", "--out", self.book
        )
        assert done.returncode == 0, done.stderr
        self.asked = []

    def ask(self, of, column, entity="job", **more):
        """The number of the question."""
        shown = dict.fromkeys(P.JOB if entity == "job" else P.TASK)
        shown |= more.pop("row", {})
        self.asked.append(
            {
                "entity": entity,
                "column": column,
                "row": shown,
                "path": P.AT,
                "of": f"Maker.{of}",
                **more,
            }
        )
        return len(self.asked) - 1

    def at(self):
        return "--pin", self.pin, "--book", self.book

    def answers(self):
        questions, out = self.root / "q.json", self.root / "a.json"
        questions.write_text(json.dumps(self.asked))
        done = run("answer", questions, *self.at(), "--out", out)
        assert done.returncode == 0, done.stderr
        return json.loads(out.read_text())


BUILD = {
    "PandaID": 1,
    "processingType": "build",
    "attemptNr": 3,
    "maxAttempt": 1,
    "coreCount": 8,
    "jobName": "big",
}
RUN = {**BUILD, "processingType": "run", "maxAttempt": 5}
LOST = {
    "PandaID": 1,
    "attemptNr": 3,
    "coreCount": 1,
    "jobStatus": "failed",
    "errorDiag": "lost: no hea",
}
TODAY = {"jediTaskID": 7, "coreCount": 4, "ramCount": 5}


@pytest.fixture(scope="module")
def said(tmp_path_factory):
    """Every question of this file, asked of one process."""
    pin = Pin(tmp_path_factory.mktemp("whyvalue"))
    kill = P.line_of(pin.work, "self.cur.execute(sql, varMap)")
    scouts = P.line_of(pin.work, "self.cur.execute(sql, varMap)", 1)
    numbers = {
        "attempts of a build": pin.ask("store", "maxAttempt", row=BUILD),
        "attempts of a run": pin.ask("store", "maxAttempt", row=RUN),
        "cores of a build": pin.ask("store", "coreCount", row=BUILD, task=TODAY),
        "cores of a run": pin.ask(
            "store", "coreCount", row=RUN, parameters={"cores": 6}
        ),
        "name": pin.ask(
            "store",
            "jobName",
            row={**RUN, "jobName": "n5"},
            task={**TODAY, "ramCount": 50},
        ),
        "big name": pin.ask("store", "jobName", row=RUN, task=TODAY),
        "diag": pin.ask(
            "update",
            "errorDiag",
            row=LOST,
            before={**LOST, "jobStatus": "running", "errorDiag": None},
        ),
        "put over": pin.ask(
            "update", "maxAttempt", row={**LOST, "attemptNr": 4, "maxAttempt": 8}
        ),
        "shared": pin.ask("update", "coreCount", row=LOST, task=TODAY),
        "either": pin.ask("update", "attemptNr", row=LOST),
        "bind": pin.ask("kill", "jobStatus", row={"jobStatus": "cancelled"}, line=kill),
        "sql": pin.ask("kill", "coreCount", row={"coreCount": 3}, line=kill),
        "open": pin.ask(
            "scouts", "ramCount", "task", row={"ramCount": 20}, line=scouts
        ),
        "other line": pin.ask(
            "scouts", "ramCount", "task", row={"ramCount": 20}, line=1
        ),
        "item": pin.ask(
            "store",
            "specialHandling",
            row={**RUN, "specialHandling": "sc=1,zz"},
            before={"specialHandling": "zz"},
        ),
        "no column": pin.ask("store", "nothing", row=RUN),
        "no task column": pin.ask("scouts", "nothing", "task", line=scouts),
        "no entity": pin.ask("store", "maxAttempt", "file", row=RUN),
    }
    answers = pin.answers()
    return pin, {name: answers[n] for name, n in numbers.items()}


def lines(answer):
    return [
        one
        for a in answer["answers"]
        for several in [a["lines"], *a["same"]]
        for one in several
    ]


def formulas(answer):
    return sorted(one["formula"] for one in lines(answer))


def marks(one):
    return {what: (mark, value) for what, mark, value, _ in one["inputs"]}


def test_the_row_says_which_way_a_condition_went(said):
    _, answers = said
    (build,) = lines(answers["attempts of a build"])
    assert (build["formula"], build["def"]) == ("1", "Maker.generate")
    assert build["conditions"][0][1:] == ["build", True, "fits the row"]
    # the arm of the other way comes after: whether it put over this one's column is not followed
    (run,) = lines(answers["attempts of a run"])
    assert run["formula"] == "job.attemptNr + 2"
    assert run["conditions"][0][1:] == ["build", False, "not told"]


def test_an_input_that_the_row_shows_is_of_then(said):
    _, answers = said
    assert marks(lines(answers["attempts of a run"])[0]) == {
        "job.attemptNr": ("then", 3)
    }


def test_inputs_of_the_task_and_its_parameters_are_of_today(said):
    _, answers = said
    (build,) = lines(answers["cores of a build"])
    assert marks(build) == {"taskSpec.coreCount": ("today", 4)}
    run = {x["formula"]: marks(x) for x in lines(answers["cores of a run"])}
    asked = "taskParamMap['cores']"
    assert run[asked] == {asked: ("today", 6)}


def test_a_value_of_today_marks_a_line_and_drops_none(said):
    pin, answers = said
    (one,) = [
        x
        for x in lines(answers["name"])
        if x["line"] == P.line_of(pin.work, "self.named(job)")
    ]
    assert one["conditions"][0][3] == "does NOT fit the values of today"
    assert one["today"]
    (big,) = [x for x in lines(answers["big name"]) if x["formula"] == "'big'"]
    assert big["conditions"][0][3] == "does NOT fit the values of today"


def test_what_is_not_at_hand_says_where_to_look(said):
    _, answers = said
    (one,) = lines(answers["diag"])
    assert one["formula"] == "'lost: ' + why"
    ((what, mark, value, more),) = one["inputs"]
    assert (what, mark, value) == ("why", "no", "handed by the caller")
    assert more[0].startswith("callers: ") and "'no heartbeat'" in more[0]


def test_what_this_write_changed_is_beside_the_answer(said):
    _, answers = said
    assert answers["diag"]["changed"] == {
        "jobStatus": ["running", "failed"],
        "errorDiag": [None, "lost: no hea"],
    }


def test_a_column_put_again_after_the_line_is_not_said_to_be_of_then(said):
    _, answers = said
    (one,) = [
        x for x in lines(answers["put over"]) if x["formula"] == "job.attemptNr + 5"
    ]
    assert marks(one)["job.attemptNr"][0] == "no"
    assert "ErrorCode.EC_Most" not in formulas(answers["put over"])


def test_a_line_that_reads_the_same_column_of_another_thing_is_not_lost(said):
    """It stands before the other line, so it goes on from none."""
    _, answers = said
    assert formulas(answers["shared"]) == ["self.number()", "taskSpec.coreCount"]


def test_only_a_line_that_reads_what_its_own_thing_held_goes_on_from_another(said):
    """The two arms are two answers, each with the line after them; reading it of another thing goes on from nothing."""
    _, answers = said
    found = [
        [x["formula"] for x in several]
        for a in answers["either"]["answers"]
        for several in [a["lines"], *a["same"]]
    ]
    for first in ("self.number()", "other.attemptNr"):
        assert [first, "job.attemptNr + 1"] in found


def test_the_binds_and_the_text_of_the_statement_say_it_by_themselves(said):
    _, answers = said
    (bind,), (sql,) = lines(answers["bind"]), lines(answers["sql"])
    assert bind["formula"] == "'cancelled' if code else 'closed'"
    assert marks(bind) == {"code": ("no", "handed by the caller")}
    assert list(marks(sql).values()) == [("no", "worked out by the DB")]


def test_a_column_named_at_run_time_is_found(said):
    _, answers = said
    (one,) = lines(answers["open"])
    assert one["formula"] == "found * 2"
    assert answers["other line"]["line_not_matched"] == 1
    assert formulas(answers["other line"]) == ["found * 2"]


def test_each_item_of_a_joined_column_is_said_for_itself(said):
    pin, answers = said
    scout, other = answers["item"]["items"]
    assert (scout["item"], scout["since"], scout["known"]) == (
        "sc=1",
        "this write",
        True,
    )
    assert str(P.line_of(pin.work, "job.setScout()")) in str(scout["lines"])
    assert (other["item"], other["since"], other["known"]) == (
        "zz",
        "before this write",
        False,
    )
    assert answers["item"]["not_found"] == []


def test_a_column_that_no_line_puts_stops(said):
    """Also where a line may put any column of the Spec: this is none of them."""
    _, answers = said
    for asked in ("no column", "no task column"):
        said_of_it = answers[asked]["stopped"]
        assert said_of_it.startswith("no line puts a column of this name")


def test_a_question_that_fails_takes_no_other_with_it(said):
    _, answers = said
    assert answers["no entity"]["failed"] == "KeyError: 'file'"
    assert lines(answers["attempts of a run"])


def test_the_right_line_is_always_among_those_left(said):
    """Each way of PanDA's def is run, and the row it gives is asked about: what really put the value is never lost."""
    pin, _ = said
    pin.asked.clear()
    sys.path.insert(0, str(pin.pin))
    try:
        from pandaserver.taskbuffer import work
        from pandaserver.taskbuffer.JediTaskSpec import JediTaskSpec
        from pandaserver.taskbuffer.JobSpec import JobSpec
    finally:
        sys.path.remove(str(pin.pin))
        here = [name for name in sys.modules if name.partition(".")[0] == "pandaserver"]
        for name in here:
            del sys.modules[name]
    work.panda_config.width = 5
    real = {}

    class Seen(JobSpec):
        def __setattr__(self, name, value):
            at = sys._getframe(1)
            while at and not at.f_code.co_filename.endswith("work.py"):
                at = at.f_back
            self.__dict__.setdefault("put", {})[name] = at.f_lineno if at else None
            object.__setattr__(self, name, value)

    class Maker(work.Maker):
        def store(self, job):
            self.keep("store", job)

        def update(self, job):
            self.keep("update", job)

        def keep(self, of, job):
            row = {c: getattr(job, c) for c in P.JOB}
            row["errorDiag"] = row["errorDiag"] and row["errorDiag"][:12]
            for column in (
                "attemptNr",
                "maxAttempt",
                "coreCount",
                "jobName",
                "errorDiag",
                "jobStatus",
            ):
                if job.put.get(column):
                    real[
                        pin.ask(
                            of, column, row=row, task=TODAY, parameters={"cores": 6}
                        )
                    ] = job.put[column]

    work.JobSpec = Seen
    for build in (True, False):
        for ram in (5, 50):
            task = JediTaskSpec()
            task.coreCount, task.ramCount = 8, ram
            Maker().generate(task, {"cores": 2}, build)
    for cores in (1, 8):
        for call in ("lost", "again"):
            job = Seen()
            job.coreCount, job.attemptNr = cores, 2
            job.__dict__["put"] = {}
            getattr(Maker(), call)(job)
    answers = pin.answers()
    assert len(real) > 20
    missed = [
        (pin.asked[n], at)
        for n, at in real.items()
        if at not in [x["line"] for x in lines(answers[n])]
    ]
    assert missed == []


def test_a_book_of_another_source_or_version_is_refused(said, tmp_path):
    pin, _ = said
    questions = tmp_path / "q.json"
    questions.write_text("[]")
    P.written(tmp_path / "other", P.WORK + "\n# changed\n")
    done = run(
        "answer",
        questions,
        "--pin",
        tmp_path / "other",
        "--book",
        pin.book,
        "--out",
        tmp_path / "a.json",
    )
    assert done.returncode != 0 and "BookMismatch" in done.stderr
    held = json.loads(pin.book.read_text())
    (tmp_path / "book.json").write_text(json.dumps({**held, "version": VERSION + "x"}))
    with pytest.raises(BookMismatch):
        Book.read(tmp_path / "book.json")


def test_a_book_is_read_back_as_it_was_written(said, tmp_path):
    pin, _ = said
    Book.read(pin.book).write(tmp_path / "again.json")
    assert json.loads((tmp_path / "again.json").read_text()) == json.loads(
        pin.book.read_text()
    )


TRIED = """
import ctypes, os, pathlib, signal, socket, sqlite3, subprocess, sys, tempfile, threading
from bamboo.querier.whyvalue.panda import Panda, Told, running
from bamboo.querier.whyvalue.source import Source
here = pathlib.Path(sys.argv[2])
tempfile.tempdir = str(here)
Panda(Source(pathlib.Path(sys.argv[1])))
def refused(f):
    try:
        f()
    except PermissionError:
        return True
    return False
def udp():
    return socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
def forever():
    try:
        while True:
            pass
    except BaseException:
        pass
    while True:
        pass
there = ("127.0.0.1", 9)
for reaches in (
    lambda: socket.socket().connect(there),
    lambda: udp().sendto(b"x", there),
    lambda: udp().sendmsg([b"x"], [], 0, there),
    lambda: socket.getaddrinfo("localhost", 9),
    lambda: subprocess.run(["true"]),
    os.fork,
    os.forkpty,
    lambda: os.kill(os.getpid(), 0),
    lambda: ctypes.CDLL(None),
    lambda: sqlite3.connect(str(here / "db")),
):
    assert refused(reaches), reaches
one = here / "before"
one.write_text("x")
threading.Thread(target=print).start()
with running():
    assert os.listdir(here) and one.read_text()
    for changes in (
        one.unlink,
        lambda: (here / "new").write_text("x"),
        lambda: os.utime(one),
        lambda: os.chown(one, -1, -1),
        lambda: threading.Thread(target=print).start(),
    ):
        assert refused(changes), changes
for ends in (forever, sys.exit):
    try:
        with running(1):
            ends()
    except Told:
        continue
    raise AssertionError(ends)
print("done")
"""


def test_nothing_of_panda_reaches_out_or_runs_on(said, tmp_path):
    pin, _ = said
    done = subprocess.run(
        [sys.executable, "-c", TRIED, str(pin.pin), str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert done.stdout.strip() == "done", done.stderr
    assert [p.name for p in tmp_path.iterdir()] == [
        "before"
    ]  # its own settings too are gone
