"""The candidate moves and life_of (M2b step 10; design_life d2, the auditor's R1546 - R1564): panda.moves.build over
fixture sources -- each run a marked ``execute`` -- with the KeyFrom records a build would hand it, and panda.life's
parts read off the records it writes."""

from __future__ import annotations

import ast
import hashlib
import json
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from bamboo.codemap.core import bounds, pathcond
from bamboo.codemap.core.models import TableRecord
from bamboo.codemap.core.reaching import reaching_end
from bamboo.codemap.panda import archive, life, moves
from bamboo.codemap.panda.movers import IDENTITY_NAMES_ONE_OBJECT, SCHEMA_IS_STAMPED_DDL

PATH = "pkg/proxy.py"
_MODULE = {"corpus": {"system": "panda", "distribution": "panda-server"}, "path": PATH}
TABLES = [
    TableRecord(name="jobsactive4", rows_of="JobSpec", family=["jobsarchived4", "jobsdefined4"], key=["pandaid"],
                identity=["pandaid"], identity_attrs=["PandaID"]),
    TableRecord(name="jobsdefined4", rows_of="JobSpec", family=["jobsactive4", "jobsarchived4"], key=["pandaid"],
                identity=["pandaid"], identity_attrs=["PandaID"]),
    TableRecord(name="jobsarchived4", rows_of="JobSpec", family=["jobsactive4", "jobsdefined4"],
                key=["modificationtime", "pandaid"], identity=["pandaid"], identity_attrs=["PandaID"]),
]  # fmt: skip

_OWNED = '''\
class Proxy:
    def move(self, job, other=None):
        try:
            self.conn.begin()
            varMap = {":PandaID": job.PandaID}
            self.cur.execute("DELETE", varMap)  # DELETE jobsactive4
            n = self.cur.rowcount
            if n == 0:
                if not self._commit():
                    raise RuntimeError("commit")
                return False
            self.cur.execute("INSERT", job.valuesMap())  # INSERT jobsarchived4
            if not self._commit():
                raise RuntimeError("commit")
            return True
        except Exception:
            self._rollback()
            raise
'''

_CALLER_OWNED = '''\
class Proxy:
    def move(self, job, useCommit=True):
        try:
            if useCommit:
                self.conn.begin()
            varMap = {":PandaID": job.PandaID}
            self.cur.execute("DELETE", varMap)  # DELETE jobsactive4
            n = self.cur.rowcount
            if n == 0:
                return False
            self.cur.execute("INSERT", job.valuesMap())  # INSERT jobsarchived4
            if useCommit:
                if not self._commit():
                    raise RuntimeError("commit")
            return True
        except Exception:
            if useCommit:
                self._rollback()
            if not useCommit:
                raise
            return False
'''


def _line(source: str, needle: str, after: str = "") -> int:
    lines = source.splitlines()
    start = next(number for number, line in enumerate(lines, 1) if after in line) if after else 1
    return next(number for number, line in enumerate(lines, 1) if number >= start and needle in line)


def _span(line: int, col: int) -> dict[str, Any]:
    return {"module": _MODULE, "line": line, "col": col, "end_line": line, "end_col": col + 1}


def _qualname(node: ast.AST) -> tuple[str, str]:
    names = [one.name for one in pathcond.ancestors(node) if isinstance(one, (ast.FunctionDef, ast.ClassDef))]
    return ".".join(reversed(names)), names[0]


def _writes(source: str) -> list[dict[str, Any]]:
    """The SQL Writes of *source*'s marked runs: ``# DELETE <tables>`` / ``# INSERT <tables>`` on an execute's line,
    one Write per table (a run on a table named at run time names several)."""
    tree = ast.parse(source)
    pathcond.attach_parents(tree)
    lines = source.splitlines()
    out = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "execute"):
            continue
        text = lines[node.lineno - 1]
        if "# DELETE " not in text and "# INSERT " not in text:
            continue
        kind, tables = text.split("# ", 1)[1].split(" ", 1)
        qualname, _bare = _qualname(node)
        for table in tables.strip().split(","):
            out.append({"kind": kind.lower(), "table": {"name": table}, "columns": [{"table": {"name": table},
                        "column": "pandaid"}], "scope": {"module": _MODULE, "qualname": qualname, "ordinal": 0},
                        "site": {"span": _span(node.lineno, node.col_offset), "kind": "call"}})  # fmt: skip
    return out


def _param(bare: str, name: str = "job") -> dict[str, Any]:
    return {"kind": "parameter", "name": name, "line": 1, "site_owner": f"{PATH}::{bare}", "site_line": 1}


def _rows(bare: str, line: int) -> dict[str, Any]:
    return {"kind": "rows", "name": f"rows@{line}", "line": line, "site_owner": f"{PATH}::{bare}", "site_line": line}


def _keys(source: str, overrides: dict[int, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """A KeyFrom per marked run on ``PandaID``, its source the parameter ``job`` unless *overrides* gives the line's;
    and one per overridden line that is no run (a read's own key)."""
    out = []
    lines = sorted({write["site"]["span"]["line"] for write in _writes(source)} | set(overrides))
    tree = ast.parse(source)
    pathcond.attach_parents(tree)
    for line in lines:
        func = min((one for one in ast.walk(tree) if isinstance(one, ast.FunctionDef)
                    and one.lineno <= line <= (one.end_lineno or one.lineno)),
                   key=lambda one: (one.end_lineno or one.lineno) - one.lineno)  # fmt: skip
        sources = overrides.get(line, [_param(func.name)])
        out.append({"owner": f"{PATH}::{func.name}", "statement": line, "term": "PandaID=:PandaID", "sources": sources})
    return out


def _build(source: str, keys: Optional[dict[int, list[dict[str, Any]]]] = None,
           callers: Optional[Callable[[str, str, int], Optional[list[tuple[str, int, int]]]]] = None,
           callees: Optional[Callable[[str, int, int], Optional[list[tuple[str, str]]]]] = None,
           texts: Optional[dict[str, str]] = None) -> tuple[list[moves.Move], list[moves.Stray]]:  # fmt: skip
    held = {PATH: source, **(texts or {})}
    ctx = moves.Context(_keys(source, keys or {}), callers or (lambda path, qualname, ordinal: []),
                        callees or (lambda path, line, col: []),
                        held.get)  # fmt: skip
    return moves.build(_writes(source), TABLES, ctx)


def _one(source: str, **kwargs: Any) -> moves.Move:
    found, _strays = _build(source, **kwargs)
    assert len(found) == 1, found
    return found[0]


def _rules(move: moves.Move) -> set[str]:
    return {rule for rule, _ in move.open}


# --- closing -------------------------------------------------------------------------------------------------------


def test_a_guarded_move_in_its_own_transaction_closes_on_the_two_key_premises():
    move = _one(_OWNED)
    assert move.closed, move.open
    assert move.premises == ((SCHEMA_IS_STAMPED_DDL, "assumed"), (IDENTITY_NAMES_ONE_OBJECT, "assumed"))
    assert move.begin == _line(_OWNED, "self.conn.begin()")
    assert move.sources == ("jobsactive4",) and move.targets == ("jobsarchived4",)
    assert move.insert.span.line == _line(_OWNED, "# INSERT")


def test_the_move_reads_back_from_its_json_and_its_stray_too():
    move = _one(_OWNED)
    assert moves.move_from_json(json.loads(json.dumps(moves.move_json(move)))) == move
    stray = moves.Stray("o", "JobSpec", ("jobsactive4",), move.deletes[0], (move.insert,))
    assert moves.stray_from_json(json.loads(json.dumps(moves.stray_json(stray)))) == stray


def test_the_build_never_changes_a_tree_it_was_not_handed():
    tree = ast.parse(_OWNED)
    before = ast.dump(tree, include_attributes=True)
    _build(_OWNED)
    assert ast.dump(tree, include_attributes=True) == before
    assert "pass" not in _OWNED  # the guard's stop lives on the build's own parse only


# --- M1 / M2 --------------------------------------------------------------------------------------------------------


def test_an_unguarded_commit_between_the_delete_and_the_insert_opens():
    source = _OWNED.replace('            self.cur.execute("INSERT"', '            self._commit()\n'
                            '            self.cur.execute("INSERT"')  # fmt: skip
    move = _one(source)
    commit = next(number for number, line in enumerate(source.splitlines(), 1) if line.strip() == "self._commit()")
    assert (moves.ALL_OR_NOTHING, commit) in move.open
    assert (moves.TRANSACTION, commit) in move.open


def test_a_handler_that_commits_first_opens():
    source = _OWNED.replace(
        '            self.cur.execute("INSERT", job.valuesMap())  # INSERT jobsarchived4\n',
        '            try:\n'
        '                self.cur.execute("INSERT", job.valuesMap())  # INSERT jobsarchived4\n'
        '            except Exception:\n'
        '                self._commit()\n',
    )  # fmt: skip
    move = _one(source)
    assert (moves.ALL_OR_NOTHING, _line(source, "except Exception:")) in move.open


def test_the_zero_row_guard_widened_reads_an_if_else_of_deletes_and_a_log_line_before_the_if():
    source = _OWNED.replace(
        '            varMap = {":PandaID": job.PandaID}\n'
        '            self.cur.execute("DELETE", varMap)  # DELETE jobsactive4\n'
        '            n = self.cur.rowcount\n',
        '            if job.kind == "a":\n'
        '                varMap = {":PandaID": job.PandaID}\n'
        '                self.cur.execute("DELETE", varMap)  # DELETE jobsdefined4\n'
        '            else:\n'
        '                varMap = {":PandaID": job.PandaID}\n'
        '                self.cur.execute("DELETE", varMap)  # DELETE jobsactive4\n'
        '            n = self.cur.rowcount\n'
        '            self.log.debug(n)\n',
    )  # fmt: skip
    move = _one(source)
    assert move.closed, move.open
    assert len(move.deletes) == 2 and set(move.sources) == {"jobsactive4", "jobsdefined4"}


def test_a_bare_continue_arm_is_a_stop_through_the_mark():
    source = '''\
class Proxy:
    def move(self, jobs):
        self.conn.begin()
        for job in jobs:
            varMap = {":PandaID": job.PandaID}
            self.cur.execute("DELETE", varMap)  # DELETE jobsactive4
            n = self.cur.rowcount
            if n == 0:
                continue
            self.cur.execute("INSERT", job.valuesMap())  # INSERT jobsarchived4
        self._commit()
'''
    move = _one(source)
    assert move.closed, move.open
    unguarded = source.replace("            n = self.cur.rowcount\n", "            n = 1\n")
    assert moves.ALL_OR_NOTHING in _rules(_one(unguarded))


def test_an_execute_between_the_delete_and_the_read_or_the_name_bound_again_is_no_guard():
    between = _OWNED.replace("            n = self.cur.rowcount\n",
                             '            self.cur.execute("SELECT", {})\n            n = self.cur.rowcount\n')
    rebound = _OWNED.replace("            n = self.cur.rowcount\n",
                             "            n = self.cur.rowcount\n            n = 1\n")
    for source in (between, rebound):
        assert moves.ALL_OR_NOTHING in _rules(_one(source)), source


def test_not_one_row_is_a_guard_only_on_a_table_whose_key_is_its_identity():
    unique = _OWNED.replace("if n == 0:", "if n != 1:")
    assert _one(unique).closed
    not_unique = unique.replace("# DELETE jobsactive4", "# DELETE jobsarchived4").replace(
        "# INSERT jobsarchived4", "# INSERT jobsactive4")
    assert moves.ALL_OR_NOTHING in _rules(_one(not_unique))


# --- caller-owned ---------------------------------------------------------------------------------------------------


def test_a_caller_owned_move_closes_where_every_exit_without_the_insert_is_guarded_or_rolled_back():
    move = _one(_CALLER_OWNED)
    assert move.closed, move.open
    assert move.begin is None


def test_a_caller_owned_return_after_the_delete_without_the_insert_opens():
    source = _CALLER_OWNED.replace('            n = self.cur.rowcount\n',
                                   '            n = self.cur.rowcount\n            if job.flag:\n'
                                   '                return False\n')  # fmt: skip
    move = _one(source)
    assert (moves.CALLER_OWNED, _line(source, "return False", "job.flag")) in move.open


def test_the_deciding_parameter_bound_again_reads_every_arm_and_opens():
    source = _CALLER_OWNED.replace("            if not useCommit:\n                raise\n",
                                   "            useCommit = bool(useCommit)\n"
                                   "            if not useCommit:\n                raise\n")  # fmt: skip
    move = _one(source)
    assert (moves.CALLER_OWNED, _line(source, "return False", "useCommit = bool")) in move.open


def test_an_and_or_an_or_on_the_parameter_takes_one_arm_only_where_its_value_decides_the_test():
    tree = ast.parse("def f(p, q):\n    if p and q:\n        a = 1\n    if p or q:\n        b = 1\n")
    pathcond.attach_parents(tree)
    func = tree.body[0]
    assert isinstance(func, ast.FunctionDef)
    true, false = moves._decided(func, "p")
    with_and, with_or = func.body
    assert true == [(with_or, "body", 0)]  # p true: `p and q` both arms, `p or q` its body
    assert false == [(with_and, "orelse", 0)]  # p false: `p and q` its else, `p or q` both arms
    assert moves._decided(func, None) == [[]]


def test_a_raise_out_is_safe_only_where_every_caller_handing_false_rolls_back_or_raises_first():
    caller = '''\
class Caller:
    def run(self, proxy, job):
        try:
            proxy.move(job, useCommit=False)
        except Exception:
            self._commit()
'''
    good = caller.replace("            self._commit()\n", "            self._rollback()\n")
    line = _line(caller, "proxy.move(")
    col = caller.splitlines()[line - 1].index("proxy.move(")
    for text, safe in ((caller, False), (good, True)):
        move = _one(_CALLER_OWNED, callers=lambda path, qualname, ordinal: [("pkg/caller.py", line, col)]
                    if qualname == "Proxy.move" else [], texts={"pkg/caller.py": text})  # fmt: skip
        assert move.closed is safe, move.open
    unknown = _one(_CALLER_OWNED, callers=lambda path, qualname, ordinal: None)
    assert (moves.CALLER_OWNED, _line(_CALLER_OWNED, "def move")) in unknown.open


def test_a_handler_that_may_commit_or_leave_before_a_rollback_opens_an_owned_move():
    """R1572 1: (a) a rollback under a condition, then a commit; (b) a log and a return, the transaction left open."""
    conditional = _OWNED.replace("            self._rollback()\n            raise\n",
                                 "            if job.flag:\n                self._rollback()\n"
                                 "            self._commit()\n")
    leaving = _OWNED.replace("            self._rollback()\n            raise\n",
                             "            self.log.error(\"failed\")\n            return False\n")
    for source in (conditional, leaving):
        move = _one(source)
        assert (moves.ALL_OR_NOTHING, _line(source, "except Exception:")) in move.open, move.open
    assert (moves.ALL_OR_NOTHING, _line(leaving, "return False", "except Exception:")) in _one(leaving).open


def test_an_exit_after_a_commit_is_the_commit_s_open_not_a_second():
    """The commit is M2's; the return after it leaves no transaction open, so it opens nothing more."""
    source = _OWNED.replace("            n = self.cur.rowcount\n",
                            "            if job.flag:\n                self._commit()\n                return False\n"
                            "            n = self.cur.rowcount\n")  # fmt: skip
    move = _one(source)
    commit = _line(source, "self._commit()", "job.flag")
    assert (moves.ALL_OR_NOTHING, commit) in move.open
    assert (moves.ALL_OR_NOTHING, commit + 1) not in move.open
    leaving = source.replace("                self._commit()\n                return False\n",
                             "                return False\n")
    assert (moves.ALL_OR_NOTHING, _line(leaving, "return False", "job.flag")) in _one(leaving).open


def test_handler_ends_reads_each_value_s_arms():
    tree = ast.parse(_CALLER_OWNED)
    pathcond.attach_parents(tree)
    func = next(one for one in ast.walk(tree) if isinstance(one, ast.FunctionDef))
    handler = next(one for one in ast.walk(func) if isinstance(one, ast.ExceptHandler))
    true, false = moves._decided(func, "useCommit")
    assert moves.handler_ends(handler.body, moves._arms(true)) == {moves.ROLLED_BACK}
    assert moves.handler_ends(handler.body, moves._arms(false)) == {moves.RAISED}
    # read with both arms, a path skips the rollback and the raise alike: why the exits split by value
    assert moves.handler_ends(handler.body, {}) == {moves.ROLLED_BACK, moves.RAISED, moves.UNSAFE}


_CHAIN = '''\
class Mid:
    def mid(self, proxy, job):
        proxy.move(job, useCommit=False)


class Top:
    def top(self, mid, proxy, job):
        try:
            mid.mid(proxy, job)
        except Exception:
            self._commit()
'''


def _chain_callers(text: str) -> Callable[[str, str, int], Optional[list[tuple[str, int, int]]]]:
    first = _line(text, "proxy.move(")
    second = _line(text, "mid.mid(")
    sites = {"Proxy.move": [("pkg/chain.py", first, text.splitlines()[first - 1].index("proxy.move("))],
             "Mid.mid": [("pkg/chain.py", second, text.splitlines()[second - 1].index("mid.mid("))]}
    return lambda path, qualname, ordinal: sites.get(qualname, [])


def test_a_raise_out_is_followed_up_through_a_caller_with_no_try_to_the_next_caller_s_handler():
    """R1572 2: the move's caller lets the raise go; its caller's handler commits: open.  Rolling back there closes."""
    committing = _one(_CALLER_OWNED, callers=_chain_callers(_CHAIN), texts={"pkg/chain.py": _CHAIN})
    assert (moves.CALLER_OWNED, _line(_CHAIN, "mid.mid(")) in committing.open
    rolling = _CHAIN.replace("            self._commit()\n", "            self._rollback()\n")
    assert _one(_CALLER_OWNED, callers=_chain_callers(rolling), texts={"pkg/chain.py": rolling}).closed


_DEEP = '''\
class Mid:
    def a(self, proxy, job):
        proxy.move(job, useCommit=False)

    def b(self, x, proxy, job):
        x.a(proxy, job)

    def c(self, x, proxy, job):
        x.b(x, proxy, job)

    def d(self, x, proxy, job):
        x.c(x, proxy, job)

    def e(self, x, proxy, job):
        x.d(x, proxy, job)
'''


def test_callers_followed_up_to_the_depth_and_open_beyond():
    """R1572 2: levels of callers with no try are read up to MAX_DEPTH (none above them: safe); one more is beyond."""
    calls = {"Proxy.move": "proxy.move(", "Mid.a": "x.a(", "Mid.b": "x.b(", "Mid.c": "x.c(", "Mid.d": "x.d("}
    lines = _DEEP.splitlines()
    sites = {name: [("pkg/deep.py", _line(_DEEP, call), lines[_line(_DEEP, call) - 1].index(call))]
             for name, call in calls.items()}  # fmt: skip
    assert moves.MAX_DEPTH == 4
    shallow = {name: held for name, held in sites.items() if name in ("Proxy.move", "Mid.a")}
    assert _one(_CALLER_OWNED, callers=lambda path, qualname, ordinal: shallow.get(qualname, []),
                texts={"pkg/deep.py": _DEEP}).closed  # fmt: skip
    deep = _one(_CALLER_OWNED, callers=lambda path, qualname, ordinal: sites.get(qualname, []),
                texts={"pkg/deep.py": _DEEP})  # fmt: skip
    assert (moves.CALLER_OWNED, _line(_DEEP, "def d(")) in deep.open


def test_a_caller_already_on_the_chain_adds_no_call():
    """A cycle (archiveJob <- updateUnmergedJobs <- archiveJob) is read where first met, not to the depth bound."""
    loop = "class Mid:\n    def a(self, proxy, job):\n        proxy.move(job, useCommit=False)\n"
    line = _line(loop, "proxy.move(")
    sites = {"Proxy.move": [("pkg/loop.py", line, loop.splitlines()[line - 1].index("proxy.move("))],
             "Mid.a": [("pkg/loop.py", line, loop.splitlines()[line - 1].index("proxy.move("))]}
    assert _one(_CALLER_OWNED, callers=lambda path, qualname, ordinal: sites.get(qualname, []),
                texts={"pkg/loop.py": loop}).closed  # fmt: skip


_HOLDER = '''\
class Mid:
    def arch(self, proxy, job, useCommit=True):
        try:
            if useCommit:
                self.conn.begin()
            proxy.move(job, useCommit=False)
            if useCommit:
                self._commit()
        except Exception:
            if useCommit:
                self._rollback()
            if not useCommit:
                raise
            return False


class Top:
    def top(self, mid, proxy, job):
        try:
            mid.arch(proxy, job)
        except Exception:
            self._commit()
'''


def test_a_caller_that_lets_the_raise_out_only_on_false_is_followed_only_into_calls_handing_false():
    """The archiveJob shape as a caller: it rolls back on true and raises on false, so above it only the calls handing
    useCommit a false value read -- a committing handler around a call that hands true is never reached."""
    def callers(text: str) -> Callable[[str, str, int], Optional[list[tuple[str, int, int]]]]:
        first, second = _line(text, "proxy.move("), _line(text, "mid.arch(")
        lines = text.splitlines()
        sites = {"Proxy.move": [("pkg/holder.py", first, lines[first - 1].index("proxy.move("))],
                 "Mid.arch": [("pkg/holder.py", second, lines[second - 1].index("mid.arch("))]}
        return lambda path, qualname, ordinal: sites.get(qualname, [])

    assert _one(_CALLER_OWNED, callers=callers(_HOLDER), texts={"pkg/holder.py": _HOLDER}).closed
    handing_false = _HOLDER.replace("mid.arch(proxy, job)", "mid.arch(proxy, job, useCommit=False)")
    move = _one(_CALLER_OWNED, callers=callers(handing_false), texts={"pkg/holder.py": handing_false})
    assert (moves.CALLER_OWNED, _line(handing_false, "mid.arch(")) in move.open


_CYCLE = '''\
class Mid:
    def arch(self, proxy, job, useCommit=True):
        self.loop(proxy, job)
        try:
            if useCommit:
                self.conn.begin()
            proxy.move(job, useCommit=False)
            if useCommit:
                self._commit()
        except Exception:
            if useCommit:
                self._rollback()
            if not useCommit:
                raise
            return False

    def loop(self, proxy, job):
        self.arch(proxy, job, useCommit=False)


class Top:
    def top(self, mid, proxy, job):
        try:
            mid.arch(proxy, job)
        except Exception:
            self._commit()
'''


def test_a_cycle_met_again_under_another_value_is_followed_under_it():
    """R1577 2: arch is first followed into its false-handing calls; the cycle through loop meets it again with every
    call open (its `self.loop` call is in no try), and Top's true-handing call, inside a committing handler, opens."""
    def at(needle: str) -> tuple[str, int, int]:
        line = _line(_CYCLE, needle)
        return "pkg/cycle.py", line, _CYCLE.splitlines()[line - 1].index(needle)

    sites = {"Proxy.move": [at("proxy.move(")], "Mid.arch": [at("self.arch("), at("mid.arch(")],
             "Mid.loop": [at("self.loop(")]}  # fmt: skip
    move = _one(_CALLER_OWNED, callers=lambda path, qualname, ordinal: sites.get(qualname, []),
                texts={"pkg/cycle.py": _CYCLE})  # fmt: skip
    assert (moves.CALLER_OWNED, _line(_CYCLE, "mid.arch(")) in move.open


_PLAIN = '''\
def move(flag, job, useCommit=True):
    try:
        if useCommit:
            conn.begin()
        varMap = {":PandaID": job.PandaID}
        cur.execute("DELETE", varMap)  # DELETE jobsactive4
        n = cur.rowcount
        if n == 0:
            return False
        cur.execute("INSERT", job.valuesMap())  # INSERT jobsarchived4
        if useCommit:
            conn.commit()
        return True
    except Exception:
        if useCommit:
            conn.rollback()
        if not useCommit:
            raise
        return False
'''


def test_a_plain_function_s_positional_arguments_are_read_from_its_first():
    """R1572 3: `move(job, True, False)` hands useCommit False; reading past a `self` it has not would take True."""
    caller = "def run(job):\n    try:\n        move(job, True, False)\n    except Exception:\n        commit()\n"
    line = _line(caller, "move(job")
    move = _one(_PLAIN, callers=lambda path, qualname, ordinal: [("pkg/plain.py", line, 8)] if qualname == "move"
                else [], texts={"pkg/plain.py": caller})  # fmt: skip
    assert (moves.CALLER_OWNED, line) in move.open


def test_an_insert_before_its_delete_is_a_candidate_and_a_store_between_them_opens_it():
    """R1572 4: the window of the identity stores spans the pair's runs in either order."""
    source = '''\
class Proxy:
    def move(self, job, other=None):
        try:
            self.conn.begin()
            self.cur.execute("INSERT", job.valuesMap())  # INSERT jobsarchived4
            varMap = {":PandaID": job.PandaID}
            self.cur.execute("DELETE", varMap)  # DELETE jobsactive4
            self._commit()
        except Exception:
            self._rollback()
            raise
'''
    move = _one(source)
    assert move.closed, move.open
    stored = source.replace('            varMap = {":PandaID": job.PandaID}\n',
                            '            job.PandaID = other\n            varMap = {":PandaID": job.PandaID}\n')
    assert (moves.IDENTITY, _line(stored, "job.PandaID = other")) in _one(stored).open


def test_reaching_end_with_no_arm_taken_reads_as_before():
    tree = ast.parse("def f(a):\n    x = 1\n    if a:\n        return\n    y = 2\n")
    pathcond.attach_parents(tree)
    func = tree.body[0]
    assert isinstance(func, ast.FunctionDef)
    first = func.body[0]
    before = reaching_end(func, [first], [], entered=[first])
    assert before == reaching_end(func, [first], [], entered=[first], taken=())
    assert reaching_end(func, [first], [], entered=[first]) == [first]
    ruled = func.body[1]
    assert reaching_end(func, [first], [], entered=[first], taken=[(ruled, "body", 0)]) == []


# --- M3 -------------------------------------------------------------------------------------------------------------


def test_an_identity_store_between_the_runs_opens():
    source = _OWNED.replace('            self.cur.execute("INSERT"', '            job.PandaID = other\n'
                            '            self.cur.execute("INSERT"')  # fmt: skip
    move = _one(source)
    assert (moves.IDENTITY, _line(source, "job.PandaID = other")) in move.open


def test_a_call_handed_the_object_opens_unless_every_callee_is_read_and_stores_no_identity():
    source = _OWNED.replace('            self.cur.execute("INSERT"', '            check(job)\n'
                            '            self.cur.execute("INSERT"')  # fmt: skip
    line = _line(source, "check(job)")
    helper = "def check(spec):\n    return spec.flag\n"
    storing = "def check(spec):\n    spec.PandaID = 0\n"
    for text, closed in ((helper, True), (storing, False)):
        move = _one(source, callees=lambda path, at, col: [("pkg/helper.py", "check")],
                    texts={"pkg/helper.py": text})  # fmt: skip
        assert move.closed is closed, move.open
    assert (moves.IDENTITY, line) in _one(source, callees=lambda path, at, col: None).open


def _loop(delete_name: str, insert_name: str) -> str:
    return f'''\
class Proxy:
    def kill(self, res):
        self.conn.begin()
        self.cur.execute("SELECT", {{}})
        rows = self.cur.fetchall()
        for (pandaID,) in rows:
            other = pandaID
            self.cur.execute("DELETE", {{":PandaID": {delete_name}}})  # DELETE jobsactive4
            n = self.cur.rowcount
            if n == 0:
                continue
            self.cur.execute("INSERT", {{":PandaID": {insert_name}}})  # INSERT jobsarchived4
        self._commit()
'''


def test_a_row_set_closes_only_where_both_binds_take_the_loop_s_one_name():
    for delete_name, insert_name, closed in (("pandaID", "pandaID", True), ("pandaID", "other", False)):
        source = _loop(delete_name, insert_name)
        read = _line(source, '"SELECT"')
        keys = {_line(source, "# DELETE"): [_rows("kill", read)], _line(source, "# INSERT"): [_rows("kill", read)]}
        move = _one(source, keys=keys)
        assert move.closed is closed, (delete_name, insert_name, move.open)


def test_binds_from_different_origins_are_one_candidate_open_on_identity():
    keys = {_line(_OWNED, "# INSERT"): [_param("move", "other")]}
    move = _one(_OWNED, keys=keys)
    assert (moves.IDENTITY, _line(_OWNED, "# INSERT")) in move.open
    assert move.premises == ()


# --- pairing (R1559) ------------------------------------------------------------------------------------------------

_TWO_MOVES = '''\
class Proxy:
    def archive(self, job, res):
        self.conn.begin()
        for (downID,) in res:
            self.cur.execute("DELETE", {":PandaID": downID})  # DELETE jobsdefined4
            n = self.cur.rowcount
            if n == 0:
                continue
            self.cur.execute("INSERT", {":PandaID": downID})  # INSERT jobsarchived4
        varMap = {":PandaID": job.PandaID}
        self.cur.execute("DELETE", varMap)  # DELETE jobsactive4
        n = self.cur.rowcount
        if n == 0:
            self._commit()
            return False
        self.cur.execute("INSERT", job.valuesMap())  # INSERT jobsarchived4
        self._commit()
        return True
'''


def _two_moves_keys() -> dict[int, list[dict[str, Any]]]:
    source = _TWO_MOVES
    first_delete, first_insert = _line(source, "# DELETE jobsdefined4"), _line(source, "# INSERT", "jobsdefined4")
    return {first_delete: [_rows("archive", 4)], first_insert: [_rows("archive", 4)]}


def test_each_insert_takes_the_deletes_whose_identity_matches_its_own():
    found, strays = _build(_TWO_MOVES, keys=_two_moves_keys())
    by_insert = {one.insert.span.line: one for one in found}
    downstream = by_insert[_line(_TWO_MOVES, "# INSERT", "jobsdefined4")]
    own = by_insert[_line(_TWO_MOVES, "# INSERT", "jobsactive4")]
    assert [one.span.line for one in downstream.deletes] == [_line(_TWO_MOVES, "# DELETE jobsdefined4")]
    assert [one.span.line for one in own.deletes] == [_line(_TWO_MOVES, "# DELETE jobsactive4")]
    assert downstream.closed and own.closed, (downstream.open, own.open)
    assert strays == []


def test_a_delete_on_a_path_to_an_insert_whose_identity_it_does_not_match_is_a_stray():
    source = _OWNED.replace(
        '            varMap = {":PandaID": job.PandaID}\n',
        '            self.cur.execute("DELETE", {":PandaID": other})  # DELETE jobsdefined4\n'
        '            varMap = {":PandaID": job.PandaID}\n',
    )  # fmt: skip
    keys = {_line(source, "# DELETE jobsdefined4"): [_param("move", "other")]}
    found, strays = _build(source, keys=keys)
    assert len(found) == 1 and [one.span.line for one in found[0].deletes] == [_line(source, "# DELETE jobsactive4")]
    assert [one.delete.span.line for one in strays] == [_line(source, "# DELETE jobsdefined4")]
    assert [one.span.line for one in strays[0].inserts] == [_line(source, "# INSERT")]


def test_a_delete_matched_by_two_inserts_opens_both():
    source = _OWNED.replace(
        '            self.cur.execute("INSERT", job.valuesMap())  # INSERT jobsarchived4\n',
        '            if job.done:\n'
        '                self.cur.execute("INSERT", job.valuesMap())  # INSERT jobsarchived4\n'
        '            else:\n'
        '                self.cur.execute("INSERT", job.valuesMap())  # INSERT jobsdefined4\n',
    )  # fmt: skip
    found, _strays = _build(source)
    assert len(found) == 2
    for one in found:
        assert (moves.PAIRED_TWICE, _line(source, "# DELETE")) in one.open


def test_a_run_on_a_table_named_at_run_time_holds_every_table_one_of_them_per_run():
    source = _OWNED.replace("# DELETE jobsactive4", "# DELETE jobsactive4,jobsdefined4")
    move = _one(source)
    assert move.sources == ("jobsactive4", "jobsdefined4") and move.closed


# --- life_of --------------------------------------------------------------------------------------------------------


def _fragment(source: str, keys: Optional[dict[int, list[dict[str, Any]]]] = None, stamp: str = "0.45.25",
              stamped: Optional[dict[str, Any]] = None, extra: tuple[dict[str, Any], ...] = ()) -> Any:  # fmt: skip
    found, strays = _build(source, keys=keys)
    return SimpleNamespace(
        keys_schema=stamp, tables=TABLES, writes=[*_writes(source), *extra],
        moves=[moves.move_json(one) for one in found], move_strays=[moves.stray_json(one) for one in strays],
        archive=stamped or {}, transactions=[],
    )  # fmt: skip


def test_life_of_parts_a_closed_move_from_the_births_and_the_deletions():
    lone = _OWNED + '''
    def drop(self, job):
        self.cur.execute("DELETE", {":PandaID": job.PandaID})  # DELETE jobsdefined4

    def make(self, job):
        self.cur.execute("INSERT", job.valuesMap())  # INSERT jobsdefined4
'''
    answer = life.life_of(_fragment(lone), "JobSpec")
    assert [one.name for one in answer.tables] == ["jobsactive4", "jobsarchived4", "jobsdefined4"]
    assert len(answer.moves) == 1 and answer.open == ()
    assert [one.delete.span.line for one in answer.deletions] == [_line(lone, "# DELETE jobsdefined4")]
    assert [one.insert.span.line for one in answer.births] == [_line(lone, "# INSERT jobsdefined4")]
    assert answer.births[0].columns == ("pandaid",)
    assert answer.births_premises == answer.deletions_premises == ((SCHEMA_IS_STAMPED_DDL, "assumed"),)
    assert answer.archive == () and answer.archive_read is False


def test_an_open_move_s_insert_is_no_birth_and_a_stray_is_no_deletion():
    source = _OWNED.replace(
        '            varMap = {":PandaID": job.PandaID}\n',
        '            self.cur.execute("DELETE", {":PandaID": other})  # DELETE jobsdefined4\n'
        '            varMap = {":PandaID": job.PandaID}\n',
    ).replace('            self.cur.execute("INSERT"',
              '            self._commit()\n            self.cur.execute("INSERT"')  # fmt: skip
    keys = {_line(source, "# DELETE jobsdefined4"): [_param("move", "other")]}
    answer = life.life_of(_fragment(source, keys=keys), "JobSpec")
    assert answer.moves == () and answer.births == () and answer.deletions == ()
    reasons = sorted(one.reason for one in answer.open)
    assert reasons == sorted(["rules", life.STRAY])


def test_life_of_refuses_a_fragment_of_another_keys_schema():
    with pytest.raises(life.LifeRecordsMissing):
        life.life_of(_fragment(_OWNED, stamp="0.45.24"), "JobSpec")


def test_the_archive_part_gives_its_delays_and_the_columns_an_update_may_set_after_the_copy():
    stamped = {
        "copy": {"job": {"name": "COPY_JOB", "repeat_interval": "FREQ=DAILY;INTERVAL=1"},
                 "age": {"rows_age_at_copy_days_at_least": 1}},
        "drop": {"job": {"name": "DROP_JOB"}},
        "tables": [{"source": "ATLAS_PANDA.jobsArchived4", "target": "ATLAS_PANDAARCH.jobsArchived",
                    "partition_key": "modificationtime", "drop_days_at_least": 2}],
        "premise": archive.ARCHIVE_AS_STAMPED_DDL,
    }  # fmt: skip
    update = {"kind": "update", "table": {"name": "jobsarchived4"},
              "columns": [{"table": {"name": "jobsarchived4"}, "column": "jobstatus"}],
              "scope": {"module": _MODULE, "qualname": "Proxy.set", "ordinal": 0},
              "site": {"span": _span(90, 8), "kind": "call"}}  # fmt: skip
    answer = life.life_of(_fragment(_OWNED, stamped=stamped, extra=(update,)), "JobSpec")
    assert answer.archive_read
    (copy,) = answer.archive
    assert (copy.copy_job, copy.copy_age_days_at_least, copy.drop_job, copy.drop_days_at_least) == \
        ("COPY_JOB", 1, "DROP_JOB", 2)  # fmt: skip
    assert copy.updated_after_copy == ("jobstatus",) and copy.partition_key_updated is False
    assert copy.updates_unread == 0
    # an UPDATE with no column read, or with no table read, may set any column: counted, never left unsaid
    for blind, count in (({**update, "columns": []}, 1), ({**update, "table": None, "columns": []}, 1),
                         ({**update, "table": {"name": "jobsactive4"}, "columns": []}, 0)):  # fmt: skip
        (copy,) = life.life_of(_fragment(_OWNED, stamped=stamped, extra=(update, blind)), "JobSpec").archive
        assert copy.updates_unread == count and copy.updated_after_copy == ("jobstatus",)
    assert answer.archive_values_premises == ((archive.ARCHIVE_COPIES_KEEP_VALUES, "assumed"),)  # apart (R1700)
    assert answer.archive_premises == ((archive.ARCHIVE_AS_STAMPED_DDL, "assumed"), (IDENTITY_NAMES_ONE_OBJECT,
                                                                                     "assumed"))  # fmt: skip


def test_the_archive_facts_are_held_to_the_schema_by_the_sha256_of_the_files_they_cite(tmp_path):
    facts = tmp_path / "facts.json"
    facts.write_text(json.dumps({"files": {"a.sql": hashlib.sha256(b"x").hexdigest(),
                                           "b.sql": hashlib.sha256(b"y").hexdigest()}, "tables": []}))  # fmt: skip
    schema = tmp_path / "schema"
    schema.mkdir()
    assert archive.check(None, facts) is None
    assert archive.check(schema, facts) is None  # another experiment's schema: no archive part
    (schema / "a.sql").write_bytes(b"x")
    with pytest.raises(archive.ArchiveFactsError):
        archive.check(schema, facts)  # one cited file missing
    (schema / "b.sql").write_bytes(b"y")
    held = archive.check(schema, facts)
    assert held is not None and held["premise"] == "archive-as-stamped-ddl"
    (schema / "b.sql").write_bytes(b"z")
    with pytest.raises(archive.ArchiveFactsError):
        archive.check(schema, facts)


def test_the_archive_premises_are_held_by_a_word_pinned_to_the_ddl_the_facts_cite():
    """v0.45.32 (R1622, R1700 3): the premise facts name each key by itself, each pinned to the very files the archive
    facts cite; another file, another hash, no pin or no archive facts read is not held."""
    held = archive.facts()
    files = tuple(sorted(held["files"].items()))

    def facts(pins, key=archive.ARCHIVE_COPIES_KEEP_VALUES):
        made = bounds.Premise(key, "T", "2026-12-22T08:14:03Z", (), (("relayed", "0" * 64),), (), (), pins)
        return bounds.PremiseFacts("facts.json", "1" * 64, {key: made})

    keys = archive.ARCHIVE_COPIES_KEEP_VALUES, archive.ARCHIVE_AS_STAMPED_DDL
    assert set(keys) == set(archive.PREMISE_TEXTS)
    assert [archive.premise_status(facts(files), key, held) for key in keys] == ["held", "not given"]
    assert archive.premise_status(None, keys[0], held) == "not given"
    (first, digest), (second, _) = files
    for pins, archived, expected in (((), held, "pin changed: no pin read"), (files, None, "pin changed: no pin read"),
                                     (((first, digest),), held, f"pin changed: {second}"),
                                     (((first, "0" * 64), files[1]), held, f"pin changed: {first}"),
                                     ((*files, ("other.sql", digest)), held, "pin changed: other.sql")):  # fmt: skip
        assert archive.premise_status(facts(pins), keys[0], archived) == expected


def test_the_stated_archive_facts_parse_and_cite_the_stamped_ddl_files():
    held = archive.facts()
    assert sorted(held["files"]) == ["ATLAS_PANDA.sql", "ATLAS_PANDA_JOBS.sql"]
    assert [one["source"] for one in held["tables"]] == [
        "ATLAS_PANDA.jobsArchived4", "ATLAS_PANDA.filesTable4", "ATLAS_PANDA.metaTable", "ATLAS_PANDA.jobParamsTable"]
    assert "archive-as-stamped-ddl" in held["not_read"]
