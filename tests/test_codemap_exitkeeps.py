"""What each exit of a function keeps a run from -- ``codemap.panda.exitkeeps`` on ``flow.kept_from``."""

from __future__ import annotations

import ast
from pathlib import Path

from bamboo.codemap.core import trace
from bamboo.codemap.core.models import (
    Anchor,
    Branch,
    FunctionPrintsNode,
    JunctionNode,
    MapFragment,
    SourceModule,
    TableRecord,
)
from bamboo.codemap.panda import exitkeeps
from tests.codemap_roots import fixture_roots

PACKAGE = "pkg"
FILE = f"{PACKAGE}/m"

TEXT = """\
import logging
log = logging.getLogger("x")


class Proxy:
    def finished(self, tasks):
        try:
            if not self.commit():
                raise RuntimeError("commit")  # X1
            for task in tasks:
                if task.locked:
                    log.debug("skip")  # P1
                    continue  # X2
                task.status = "running"  # A1
            log.debug("got")  # P2
            return tasks  # X3
        except Exception:
            log.error("failed")  # P3
            return None  # X4


def plain(job):
    job.status = "done"  # A2


def noisy(c):
    if c:
        return  # X5
    log.debug("after")  # P4
"""

LINES = {held.rsplit("# ", 1)[1]: number for number, held in enumerate(TEXT.splitlines(), 1) if "  # " in held}


def _fragment(tmp_path: Path) -> MapFragment:
    root = tmp_path / PACKAGE
    root.mkdir(parents=True, exist_ok=True)
    (root / "m").write_text(TEXT)
    prints = [
        FunctionPrintsNode(
            name=f"m:{found.owner}",
            map_id="m",
            derived_from="v",
            owner=found.owner,
            cls=found.cls,
            function=found.func.name,
            count=len(found.statements),
            statements=found.statements,
            anchor=Anchor(package=PACKAGE, file=FILE, line_start=found.func.lineno, line_end=found.func.end_lineno),
        )
        for found in trace.function_prints(fixture_roots({PACKAGE: root}), [FILE])
    ]
    junctions = [
        JunctionNode(
            name=f"m:{owner}:{marker}",
            map_id="m",
            derived_from="v",
            subject="Task.status",
            owner=f"{FILE}::{owner}",
            anchor=Anchor(package=PACKAGE, file=FILE, line_start=LINES[marker]),
            branches=[Branch(outcome=marker, line=LINES[marker])],
        )
        for owner, marker in (("finished", "A1"), ("plain", "A2"))
    ]
    fragment = MapFragment(map_id="m", derived_from="v", junctions=junctions, function_prints=prints,
                           tables=[TableRecord(name="tasks", rows_of="Task")])  # fmt: skip
    # v0.45.18: an arm is where a row is written -- the two stores of Task.status, Writes writers_of counts
    fragment.writes = [_store(LINES["A1"], "Task", "status"), _store(LINES["A2"], "Task", "status")]
    module = SourceModule(package=PACKAGE, rel_path=FILE, tree=ast.parse(TEXT), source=TEXT, blob_sha="0")
    exitkeeps.attach(fragment, [module])
    return fragment


_MODULE = {"corpus": {"system": "panda", "distribution": "panda-server"}, "path": FILE}


def _site(line: int) -> dict:
    return {"span": {"module": _MODULE, "line": line, "col": 0, "end_line": line, "end_col": 1}, "kind": "store"}


def _store(line: int, cls: str, name: str, **more: object) -> dict:
    """An attribute store's Write record, as the dump holds it (the fields panda.arms reads)."""
    return {"site": _site(line), "kind": "assign",
            "attribute": {"owner": {"module": _MODULE, "qualname": cls, "ordinal": 0}, "name": name}, **more}


def _said(fragment: MapFragment) -> dict[str, tuple[str, list[str], list[str]]]:
    markers = {number: marker for marker, number in LINES.items()}
    return {
        markers[int(one.exit.rpartition("@")[2])]: (
            one.owner,
            [markers[line] for line in one.arms],
            [markers[line] for line in one.prints],
        )
        for one in fragment.exit_keeps
        if not one.exit.startswith("uncaught@")
    }


def test_every_exit_of_a_function_holding_arms_or_prints_says_what_it_keeps_a_run_from(tmp_path: Path) -> None:
    """The raise before the loop keeps the run from the loop's arm and the prints after it, not the handler's print;
    the ``continue`` from the rest of the turn; the returns from nothing, listed with empty lists; a function
    holding only prints is read too, and one with no exit has nothing to list."""
    fragment = _fragment(tmp_path)
    finished, noisy = f"{FILE}::finished", f"{FILE}::noisy"
    assert _said(fragment) == {
        "X1": (finished, ["A1"], ["P1", "P2"]),
        "X2": (finished, ["A1"], []),
        "X3": (finished, [], []),
        "X4": (finished, [], []),
        "X5": (noisy, [], ["P4"]),
    }
    assert [one.exit for one in fragment.exit_keeps if not one.exit.startswith("uncaught@")] == [
        f"raise@{LINES['X1']}",
        f"continue@{LINES['X2']}",
        f"return@{LINES['X3']}",
        f"return@{LINES['X4']}",
        f"return@{LINES['X5']}",
    ]


def test_writers_are_the_record_owners_of_row_writing_sql_writes(caplog) -> None:  # type: ignore[no-untyped-def]
    """M2 item 87: exit keeps' writers read the SQL Write records (kinds writes.ROW_WRITES) through the record at the
    run's line; an assign Write and a run no record function holds give none (the latter counted)."""
    import logging
    from types import SimpleNamespace

    def row(kind: str, line: int, sql: bool = True) -> dict:
        found = {"kind": kind, "site": {"kind": "call", "span": {"module": {"path": "pkg/m.py"}, "line": line}}}
        if sql:
            found["statement"] = {"text": "0" * 32}
        return found

    owners = {10: "m::insert_it", 20: "m::update_it", 30: "m::delete_it", 40: "m::copy_it", 50: "m::merge_it",
              60: "m::assigns"}  # fmt: skip
    record = SimpleNamespace(function_at=lambda file, line: owners.get(line) if file == "pkg/m.py" else None)
    fragment = MapFragment(map_id="m", derived_from="v")
    fragment.writes = [row("insert", 10), row("update", 20), row("delete", 30), row("copy", 40), row("merge", 50),
                       row("assign", 60, sql=False), row("insert", 70)]  # fmt: skip
    with caplog.at_level(logging.INFO, logger="bamboo.codemap.panda.exitkeeps"):
        found = exitkeeps._writers(fragment, record)  # type: ignore[arg-type]
    assert found == {"m::insert_it", "m::update_it", "m::delete_it", "m::copy_it", "m::merge_it"}
    assert "5 writer function(s) from 6 row-writing SQL Write(s); 1 whose run no record function holds" in caplog.text



# --- v0.45.18: the arms under the home (M2a step 7 batch 1; design_switch1 d3) ---------------------------------------

HOME = """\
import logging
log = logging.getLogger("x")


def caller(cur, job):
    log.debug("start")  # P0
    job.status = "x"  # V1
    if job.bad:
        return  # R1
    write_status(cur, job)  # C1


def write_status(cur, job):
    cur.execute("UPDATE jobs SET status=:s, modtime=:m", {})  # W1


def two(cur):
    cur.execute("UPDATE jobs SET status=:s", {})  # T1
    cur.execute("UPDATE jobs SET modtime=:m", {})  # T2


def hold(spec):
    spec.setOnHold()  # H1


def bad(job):
    job.status = 3  # U1


def fresh(cur):
    cur.execute("DELETE FROM jobs")  # D1


def other(obj):
    obj.member_id = 3  # X9


def deferred(cur, extracted):
    extracted.append(1)  # P1
    cur.executemany("INSERT INTO jobs (status) VALUES (:s)", [])  # Q1


def hold_kept(spec):
    ret = spec.setOnHold()  # H2
    return ret


def bind_len(var_map, val):
    var_map[":B"] = len(val)  # B1
"""

HOME_LINES = {held.rsplit("# ", 1)[1]: number for number, held in enumerate(HOME.splitlines(), 1) if "  # " in held}


def _sql(line: int, kind: str, columns: list[str], **more: object) -> dict:
    return {"site": _site(line), "kind": kind, "statement": {"text": "0" * 32}, "table": {"name": "jobs"},
            "columns": [{"column": c} for c in columns], **more}  # fmt: skip


def _home(monkeypatch, tmp_path):  # type: ignore[no-untyped-def]
    """The HOME module's fragment, home arms, functions (caller read by its print), a reach record stub (caller ->
    write_status at C1, no edge at hold's setOnHold) and its trees."""
    from types import SimpleNamespace

    from bamboo.codemap.panda import arms as arms_mod

    root = tmp_path / PACKAGE
    root.mkdir(parents=True, exist_ok=True)
    (root / "m").write_text(HOME)
    prints = [
        FunctionPrintsNode(name=f"m:{found.owner}", map_id="m", derived_from="v", owner=found.owner, cls=found.cls,
                           function=found.func.name, count=len(found.statements), statements=found.statements,
                           anchor=Anchor(package=PACKAGE, file=FILE, line_start=found.func.lineno,
                                         line_end=found.func.end_lineno))  # fmt: skip
        for found in trace.function_prints(fixture_roots({PACKAGE: root}), [FILE])
    ]
    tree = ast.parse(HOME)
    junctions = [
        JunctionNode(name=f"m:{owner}:{marker}", map_id="m", derived_from="v", subject="Task.status",
                     owner=f"{FILE}::{owner}", anchor=Anchor(package=PACKAGE, file=FILE, line_start=HOME_LINES[marker]),
                     branches=[Branch(outcome=marker, line=HOME_LINES[marker])])  # fmt: skip
        for owner, marker in (("caller", "V1"), ("hold", "H1"), ("other", "X9"), ("deferred", "P1"),
                              ("hold_kept", "H2"), ("bind_len", "B1"))
    ]
    fragment = MapFragment(map_id="m", derived_from="v", junctions=junctions,
                           tables=[TableRecord(name="jobs", rows_of="Task")])  # fmt: skip
    # The CallSite records of the two bare calls at old branches: deferred's list append lands outside the corpus,
    # closed by the outside premise; hold's setOnHold has an undeclared receiver, its landing open.
    closed = {"by": "assumption", "name": "outside_calls_back_only_handed", "rule": "python:outside-receiver"}
    outside = {"targets": [], "placing": {"reason": "outside"}, "open": None, "closed": closed}
    undeclared = {"targets": [], "placing": {"reason": "receiver-undeclared"}, "closed": None,
                  "open": {"reason": "receiver-undeclared"}}
    fragment.call_sites = [
        {"site": {"span": {"module": _MODULE, "line": HOME_LINES[marker], "col": col}, "kind": "call"},
         "outcomes": [one]}
        for marker, col, one in (("P1", 4, outside), ("H1", 4, undeclared), ("H2", 10, undeclared),
                                 ("B1", 21, undeclared))
    ]
    fragment.writes = [
        _sql(HOME_LINES["W1"], "update", ["status", "modtime"]),
        _sql(HOME_LINES["T1"], "update", ["status"]),
        _sql(HOME_LINES["T2"], "update", ["modtime"]),
        _sql(HOME_LINES["D1"], "delete", []),
        _sql(HOME_LINES["P1"], "insert", ["status"], runs_at=_site(HOME_LINES["Q1"])),
        _store(HOME_LINES["X9"], "Node", "member_id"),
        {"site": _site(HOME_LINES["U1"]), "kind": "assign", "attribute": {"owner": "not a key", "name": "status"}},
    ]
    trees = {FILE: tree}
    spans = {f"{FILE}::{node.name}": (node.lineno, node.end_lineno) for node in tree.body if isinstance(node, ast.FunctionDef)}

    def function_at(file: str, line: int):  # type: ignore[no-untyped-def]
        return next((owner for owner, (a, b) in spans.items() if file == FILE and a <= line <= b), None)

    edge = SimpleNamespace(to=f"{FILE}::write_status", line=HOME_LINES["C1"], lines=[HOME_LINES["C1"]])
    rows = {owner: SimpleNamespace(owner=owner, edges=[edge] if owner.endswith("::caller") else []) for owner in spans}
    record = SimpleNamespace(function_at=function_at, rows=rows)
    monkeypatch.setattr(exitkeeps.view, "edges_of", lambda row: row.edges)
    home = arms_mod.home_arms(fragment, trees, lambda cls: None)
    functions = exitkeeps._functions(home, prints, trees)
    exitkeeps._calls(functions, home, record, set())  # type: ignore[arg-type]
    return fragment, home, functions, record, trees


def test_the_arms_are_where_a_row_is_written(monkeypatch, tmp_path):  # type: ignore[no-untyped-def]
    """E / M / M-c1 / D / O-x under the home: an arm is the statement a Write that may move a row is written at --
    the execute (not the value store before it), a deferred put's runs_at, a delete; no store on a class with no
    columns, and no old junction line, is an arm."""
    _fragment_, home, functions, _record, _trees = _home(monkeypatch, tmp_path)
    lines = sorted(line for arm in home.arms.values() for line in arm.lines)
    assert lines == sorted(HOME_LINES[m] for m in ("W1", "T1", "T2", "D1", "Q1"))
    assert HOME_LINES["V1"] not in lines and HOME_LINES["X9"] not in lines and HOME_LINES["P1"] not in lines
    assert home.unread == {f"{FILE}::bad": {HOME_LINES["U1"]}}


def test_a_write_no_def_holds_is_no_arm_and_a_nested_def_holds_its_own() -> None:
    """A Write at module top or in a class body is no arm (exitkeeps reads functions only); a Write in a nested def
    is the inner def's arm (spec v0.45.18's rule block, the map's R1294 check B 3)."""
    from bamboo.codemap.panda import arms as arms_mod

    source = (
        'cur.execute("UPDATE jobs SET status=:s", {})  # M1\n'
        "\n"
        "class Holder:\n"
        '    cur.execute("UPDATE jobs SET status=:s", {})  # K1\n'
        "\n"
        "def outer(cur):\n"
        "    def inner():\n"
        '        cur.execute("UPDATE jobs SET status=:s", {})  # N1\n'
        "    inner()\n"
    )
    at = {held.rsplit("# ", 1)[1]: number for number, held in enumerate(source.splitlines(), 1) if "  # " in held}
    fragment = MapFragment(map_id="m", derived_from="v", tables=[TableRecord(name="jobs", rows_of="Task")])
    fragment.writes = [_sql(at[marker], "update", ["status"]) for marker in ("M1", "K1", "N1")]
    home = arms_mod.home_arms(fragment, {FILE: ast.parse(source)}, lambda cls: None)
    found = [(arm.func.name, sorted(arm.lines)) for arm in home.arms.values()]  # type: ignore[attr-defined]
    assert found == [("inner", [at["N1"]])]
    assert home.unread == {}


def test_two_functions_read_under_one_owner_spelling_stop_the_build() -> None:
    """R1306 2: a reader joins ExitKeeps / FunctionArms / ExitKeepsStop by owner, so two functions read under one
    owner spelling would merge (fail-open).  def_name keeps a module's spellings distinct; the guard raises where they
    are not -- here two parsed copies of one module under one file name, each ``write`` spelled ``write``."""
    import pytest

    source = "def write(cur):\n    cur.execute('DELETE FROM jobs')\n"
    first, second = (ast.parse(source).body[0] for _ in range(2))
    functions = {id(func): exitkeeps._Function(func, FILE) for func in (first, second)}
    with pytest.raises(ValueError, match="share an owner spelling"):
        exitkeeps._check_owners(functions)
    exitkeeps._check_owners({id(first): functions[id(first)]})


def test_function_arms_carry_their_keys_and_calls_the_keys_they_reach(monkeypatch, tmp_path):  # type: ignore[no-untyped-def]
    """FunctionArms: a function writing two columns has two arms split by subject; a delete's key is its table; the
    caller's call into write_status carries the callee (in ExitKeeps.owner's spelling) and the keys it reaches; the
    callee's own arm holds the Write's line and both columns (R1285 1, R1286)."""
    _fragment_, home, functions, record, trees = _home(monkeypatch, tmp_path)
    found = {one.owner: one for one in exitkeeps._function_arms(functions, home, record, trees)}  # type: ignore[arg-type]
    two = found[f"{FILE}::two"]
    assert [(a.line, a.keys) for a in two.arms] == [(HOME_LINES["T1"], ["jobs.status"]), (HOME_LINES["T2"], ["jobs.modtime"])]
    assert [(a.line, a.keys) for a in found[f"{FILE}::fresh"].arms] == [(HOME_LINES["D1"], ["jobs"])]
    caller = found[f"{FILE}::caller"]
    assert caller.arms == []
    assert [(c.line, c.callees, c.keys) for c in caller.calls] == [
        (HOME_LINES["C1"], [f"{FILE}::write_status"], ["jobs.modtime", "jobs.status"])]
    assert [(a.line, a.keys) for a in found[f"{FILE}::write_status"].arms] == [
        (HOME_LINES["W1"], ["jobs.modtime", "jobs.status"])]


def test_the_caller_s_exit_keeps_its_call_into_the_callee_s_arm(monkeypatch, tmp_path):  # type: ignore[no-untyped-def]
    """R1286 1's M test: the caller's call line is in an exit's ExitKeeps.calls and in its own FunctionArms.calls --
    the join stays within the one owner; the callee's FunctionArms.arms holds the Write's line."""
    _fragment_, home, functions, record, trees = _home(monkeypatch, tmp_path)
    caller = next(held for held in functions.values() if getattr(held.func, "name", "") == "caller")
    keeps = {one.exit: one for one in exitkeeps._keeps(caller, None)}
    kept = keeps[f"return@{HOME_LINES['R1']}"]
    assert kept.calls == [HOME_LINES["C1"]] and kept.arms == []
    found = {one.owner: one for one in exitkeeps._function_arms(functions, home, record, trees)}  # type: ignore[arg-type]
    assert [c.line for c in found[f"{FILE}::caller"].calls] == kept.calls


def test_a_lost_arm_and_an_unread_record_stop_their_functions(monkeypatch, tmp_path):  # type: ignore[no-untyped-def]
    """ExitKeepsStop: the old branch at hold's bare setOnHold call, which the reach record gives no edge and no Write
    stands at, stops hold (arm-target-unknown: a stop, never a drop); the record the key reader refuses stops bad
    (arm-record-unread).  caller's old branch at its value store is no stop (a store, not a call); other's is none;
    deferred's old branch at its bare list append is none either: the call lands outside the corpus, closed by the
    outside premise (its CallSite record), and moves no row -- sws's 3 false stops on pin s (var_maps.append), where
    hold's setOnHold has its landing open (receiver undeclared).  hold_kept's old branch is the same untargeted call
    in an assignment (``ret = spec.setOnHold()``): the stop is by the call's landing, not the statement's form
    (R1309 1).  bind_len's old branch is a store into an item whose value holds an open call (``len`` of a value of
    unknown class, as updateSiteData's binds on both pins): the old arm was the store, so no stop."""
    fragment, home, _functions_, record, trees = _home(monkeypatch, tmp_path)
    stops = exitkeeps._stops(fragment, home, trees, record)  # type: ignore[arg-type]
    assert exitkeeps._call_landings(fragment) == {(FILE, HOME_LINES["P1"], 4): "closed",
                                                  (FILE, HOME_LINES["H1"], 4): "open",
                                                  (FILE, HOME_LINES["H2"], 10): "open",
                                                  (FILE, HOME_LINES["B1"], 21): "open"}  # fmt: skip
    assert [(one.owner, one.reason, one.lines) for one in stops] == [
        (f"{FILE}::bad", "arm-record-unread", [HOME_LINES["U1"]]),
        (f"{FILE}::hold", "arm-target-unknown", [HOME_LINES["H1"]]),
        (f"{FILE}::hold_kept", "arm-target-unknown", [HOME_LINES["H2"]]),
    ]
