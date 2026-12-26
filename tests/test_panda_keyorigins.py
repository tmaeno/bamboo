"""Where the value that names a run's row comes from (bamboo.codemap.panda.keyorigins; M9 stage 1c), and what
panda.moves makes of it: each shape here that may name another row stays unread, or its move open."""

from __future__ import annotations

import textwrap
from typing import Any, Optional

import pytest

from bamboo.codemap.core.keys import Module, SiteKey, Span
from bamboo.codemap.panda.keyorigins import BOUND, PARAMETER, Chain
from tests.codemap_roots import FIXTURE
from tests.key_origins_of import SELECT, chains_of
from tests.test_panda_moves import _line, _one, moves

DELETE = 'self.cur.execute("DELETE", {":PandaID": %s})  # DELETE jobsactive4\n'
READ = 'self.cur.execute("SELECT", {":PandaID": pid})\njob = JobSpec()\njob.pack(self.cur.fetchone())\n'
MAP = 'self.cur.execute("INSERT", job.valuesMap())  # INSERT jobsarchived4\n'


def _source(body: str) -> str:
    return "class Proxy:\n    def move(self, pid, other, ids, spec):\n" + textwrap.indent(body, " " * 8)


def _chain(body: str, mark: str = "# INSERT", **held: Any) -> tuple[Optional[Chain], str]:
    """How the last run marked *mark* comes by its PandaID."""
    source = _source(body)
    line = max(number for number, text in enumerate(source.splitlines(), 1) if mark in text)
    text = source.splitlines()[line - 1]
    site = SiteKey(Span(Module(FIXTURE, "pkg/m.py"), line, len(text) - len(text.lstrip()), line, 99), "call")
    return chains_of(source, **held)(site, "PandaID"), source


def _origin(body: str, mark: str = "# INSERT", **held: Any) -> Optional[tuple[str, str, str, Optional[int]]]:
    chain, _source_ = _chain(body, mark, **held)
    if chain is None:
        return None
    one = chain.origin
    return one.kind, one.name, one.field, one.at.line - 2 if one.at is not None else None


@pytest.mark.parametrize(("body", "mark", "origin"), [
    (DELETE % "pid", "# DELETE", (PARAMETER, "pid", "", None)),
    (DELETE % "spec.PandaID", "# DELETE", (PARAMETER, "spec", "PandaID", None)),
    ("one = pid\n" + DELETE % "one", "# DELETE", (PARAMETER, "pid", "", None)),
    ("for one in ids:\n    " + DELETE % "one", "# DELETE", (BOUND, "one", "", 1)),
    ("for one in ids:\n    " + DELETE % "one.PandaID", "# DELETE", (BOUND, "one", "PandaID", 1)),
    ("one = self.next()\n" + DELETE % "one", "# DELETE", (BOUND, "one", "", 1)),
    (MAP.replace("job.", "spec."), "# INSERT", (PARAMETER, "spec", "PandaID", None)),
    ("given = spec.valuesMap()\n" + MAP.replace("job.valuesMap()", "given"), "# INSERT", (PARAMETER, "spec", "PandaID", None)),
    # the row an object was filled from: what its own read held the column to
    (READ + MAP, "# INSERT", (PARAMETER, "pid", "", None)),
    ("for pid in ids:\n" + textwrap.indent(READ + MAP, "    "), "# INSERT", (BOUND, "pid", "", 1)),
    # a flag that lets no way past the pack to the run
    ("found = False\nfor name in ids:\n" + textwrap.indent(READ + "found = True\nbreak\n", "    ")
     + "if not found:\n    return\n" + MAP, "# INSERT", (PARAMETER, "pid", "", None)),
    ("found = False\njob = JobSpec()\nfor name in ids:\n" + textwrap.indent(
        READ.replace("job = JobSpec()\n", "") + "found = True\nbreak\n", "    ")
     + "if not found:\n    return\n" + MAP, "# INSERT", (PARAMETER, "pid", "", None)),
])  # fmt: skip
def test_where_the_value_comes_from(body: str, mark: str, origin: tuple[str, str, str, Optional[int]]) -> None:
    assert _origin(body, mark) == origin


def test_the_steps_and_the_objects_on_the_way():
    chain, source = _chain(READ + MAP)
    assert chain is not None and chain.objects == {"job"}
    assert sorted(one.line for one in chain.steps) == [
        _line(source, "SELECT"), _line(source, "pack"), _line(source, "# INSERT")]  # fmt: skip


@pytest.mark.parametrize("body", [
    # two places it may come from
    "one = pid\nif ids:\n    one = other\n" + DELETE % "one",
    # a copy left from the turn before: each way from the binding to the run has to pass the copy
    "x = None\nfor p in ids:\n    if x is not None:\n        " + DELETE % "x" + "    x = p\n",
    "for p in ids:\n    if other:\n        x = p\n    " + DELETE % "x",
    "seen = False\nfor p in ids:\n    if seen:\n        " + DELETE % "x" + "    x = p\n    seen = True\n",
    "varMap = {}\nfor p in ids:\n    if other:\n        varMap[':PandaID'] = p\n    "
    + 'self.cur.execute("DELETE", varMap)  # DELETE jobsactive4\n',
    # a value worked out, an item, a name added to
    DELETE % "pid + 1", DELETE % "ids[0]", "pid += 1\n" + DELETE % "pid", DELETE % "spec.one.PandaID",
    # an object whose maker is not read
    "job = self.make()\n" + DELETE % "job.PandaID",
])  # fmt: skip
def test_a_value_that_may_be_another_s_is_not_read(body: str) -> None:
    assert _origin(body, "# DELETE") is None


@pytest.mark.parametrize("body", [
    # the pack left out on a way, or left from the turn before
    READ.replace("job.pack", "if other:\n    job.pack") + MAP,
    "job = JobSpec()\nfor pid in ids:\n" + textwrap.indent(
        READ.replace("job = JobSpec()\n", "").replace("job.pack", "if other:\n    job.pack") + MAP, "    "),
    # filled twice
    READ + "job.pack(self.cur.fetchone())\n" + MAP, READ + "if other:\n    job.pack(ids)\n" + MAP,
    # another object under the name since
    READ + "job = JobSpec()\n" + MAP,
    # the read holds another column, a range, or either of two
    READ.replace('pid})\n', 'pid})  # SELECT ' + SELECT.replace("WHERE PandaID", "WHERE jobsetID") + "\n") + MAP,
    READ.replace('pid})\n', 'pid})  # SELECT ' + SELECT.replace("=:", ">:") + "\n") + MAP,
    READ.replace('pid})\n', 'pid})  # SELECT ' + SELECT + " OR jobsetID=:PandaID\n") + MAP,
    # one text of the read that does not
    READ.replace('pid})\n', 'pid})  # SELECT ' + SELECT + " | " + SELECT.split(" WHERE")[0] + "\n") + MAP,
    # the item is one table's, the bind another's (a join)
    READ.replace('pid})\n', 'pid})  # SELECT SELECT a.PandaID,a.jobStatus FROM jobsactive4 a,filestable4 f '
                 'WHERE a.jobsetID=f.jobsetID AND f.PandaID=:PandaID\n') + MAP,
    # the select list does not give the attribute
    READ.replace('pid})\n', 'pid})  # SELECT ' + SELECT.replace("PandaID,", "jobsetID,", 1) + "\n") + MAP,
    # what is handed is not the map alone
    "given = spec.valuesMap()\ngiven[':PandaID'] = pid + 1\n" + MAP.replace("job.valuesMap()", "given"),
    "given = spec.valuesMap()\nself.change(given)\n" + MAP.replace("job.valuesMap()", "given"),
    "given = spec.valuesMap()\nif other:\n    given = ids\n" + MAP.replace("job.valuesMap()", "given"),
    "given = spec.valuesMap()\nif other:\n    given = {}\n" + MAP.replace("job.valuesMap()", "given"),
    # a part of the read's WHERE that the code fills
    READ.replace('pid})\n', 'pid})  # SELECT ' + SELECT + " {}\n") + MAP,
])  # fmt: skip
def test_a_row_that_may_be_another_s_is_not_read(body: str) -> None:
    assert _origin(body) is None


def test_the_join_s_own_table_is_read():
    joined = ("SELECT a.PandaID,a.jobStatus FROM jobsactive4 a,filestable4 f "
              "WHERE a.jobsetID=f.jobsetID AND a.PandaID=:PandaID")  # fmt: skip
    assert _origin(READ.replace('pid})\n', f'pid}})  # SELECT {joined}\n') + MAP) == (PARAMETER, "pid", "", None)


@pytest.mark.parametrize("held", [{"attributes": "open"}, {"store": "open"}, {"read": None}, {"fields": ["jobStatus"]}])
def test_a_fill_not_read_whole_says_nothing(held: dict[str, Any]) -> None:
    assert _origin(READ + MAP, **held) is None


def test_a_run_with_a_text_not_read_says_nothing():
    source = _source(DELETE % "pid")
    assert _origin(DELETE % "pid", "# DELETE", incomplete=[_line(source, "# DELETE")]) is None
    assert _origin(READ + MAP, incomplete=[3]) is None


# --- what panda.moves makes of it -------------------------------------------------------------------------------------

_GUARD = "if self.cur.rowcount == 0:\n    self._rollback()\n    return\n"
_BEGIN, _END = "self.conn.begin()\n", "self._commit()\n"


def _identity(body: str) -> list[int]:
    """The lines *body*'s one move is open on ``identity`` at, counted in the body."""
    return [line - 2 for rule, line in _one(_source(body)).open if rule == moves.IDENTITY]


def test_a_store_counts_from_the_first_read_on():
    """Every step from the read that names the row to the last run, on whichever object of the way (the auditor's
    review of moves-design d1, 3 and 4)."""
    body = _BEGIN + READ + DELETE % "job.PandaID" + MAP + _END
    assert _identity(body) == []
    # between the pack and the DELETE, which reads the field: another row than the one the INSERT's read names
    assert _identity(body.replace("job.pack(self.cur.fetchone())\n", "job.pack(self.cur.fetchone())\njob.PandaID = other\n")) == [5]
    # before the first read of a parameter's field, a store changes what both runs read
    both = _BEGIN + DELETE % "spec.PandaID" + MAP.replace("job.", "spec.") + _END
    assert _identity(both.replace(_BEGIN, _BEGIN + "spec.PandaID = other\n")) == []
    assert _identity(both.replace("# DELETE jobsactive4\n", "# DELETE jobsactive4\nspec.PandaID = other\n")) == [3]


def test_a_store_on_an_object_that_only_the_delete_reads_counts():
    """The DELETE names its row off *spec*, the INSERT an object read by *spec*'s field."""
    read = READ.replace(": pid", ": spec.PandaID")
    body = _BEGIN + read + DELETE % "spec.PandaID" + MAP + _END
    assert _identity(body) == []
    handed = body.replace("job = JobSpec()\n", "self.change(spec)\njob = JobSpec()\n")
    source = _source(handed)
    storing = "def change(self, one):\n    one.PandaID = 0\n"
    for text, opened in ((storing, True), (storing.replace("PandaID", "flag"), False)):
        move = _one(source, callees=lambda path, line, col: [("pkg/h.py", "change")], texts={"pkg/h.py": text})
        assert ((moves.IDENTITY, _line(source, "self.change")) in move.open) is opened


def test_a_store_on_an_object_that_the_insert_does_not_read_counts():
    body = _BEGIN + READ + DELETE % "job.PandaID" + MAP.replace("job.valuesMap()", '{":PandaID": pid}') + _END
    assert _identity(body) == []
    source = _source(body.replace("self.cur.execute(\"DELETE", "self.change(job)\nself.cur.execute(\"DELETE"))
    assert (moves.IDENTITY, _line(source, "self.change")) in _one(source, callees=lambda path, line, col: None).open


def test_a_run_past_the_loop_that_binds_the_name_is_open():
    """The DELETE takes each of the rows, the INSERT the last one alone."""
    body = _BEGIN + "for one in ids:\n    " + DELETE % "one" + MAP.replace("job.valuesMap()", '{":PandaID": one}') + _END
    assert _identity(body) == [4]


def test_a_store_below_the_runs_counts_where_the_next_turn_reads_it():
    """The field is read before the loop, or in it: what the auditor's 5 asks."""
    runs = DELETE % "job.PandaID" + MAP + "job.PandaID = other\n"
    outside = _BEGIN + READ + "for one in ids:\n" + textwrap.indent(runs, "    ") + _END
    assert _identity(outside) == [8]
    inside = _BEGIN + "for pid in ids:\n" + textwrap.indent(READ + runs, "    ") + _END
    assert _identity(inside) == []
