"""RV-b part (3): an SQL arm writing back the column its row held when the pass read it (``Branch.read_back``).

The fixture is RN's (``tests/test_codemap_rn.py``): pin s's ``_read_task_with_unprocessed_inputs``,
``_check_task_with_unprocessed_inputs`` and ``getTasksToBeProcessed_JEDI``'s loop up to the call of ``_check_task``,
as written there.  ``_check_task`` binds ``var_map[":status"] = original_task_spec.status`` at 2306 and 2346 for
``UPDATE JEDI_Tasks SET lockedBy=NULL,lockedTime=NULL,status=:status,errorDialog=:err WHERE jediTaskID=:jediTaskID``;
the task is the one ``_read_task`` packed from its select of the same row (2115 or 2119, ``FOR UPDATE NOWAIT`` unless a
dry run), handed by the caller at 3340 / 3360 for its loop's ``jediTaskID``.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any, Optional

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import view
from bamboo.codemap.core.census import ASSUMED, CALLERS_SEEN, HOLDS
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.gitsource import blob_sha
from bamboo.codemap.core.keys import Module, SiteKey, to_json
from bamboo.codemap.core.models import (
    Anchor,
    Branch,
    JunctionNode,
    MapFragment,
    SourceModule,
    writes_its_value,
)
from bamboo.codemap.panda import attribution, heldfrom, readback, sql, transactions
from bamboo.codemap.panda.movers import RUNNER_READS_ONLY
from bamboo.codemap.panda.plugin import _DatabaseLeaves
from bamboo.codemap.panda.recognizers import progress, sqlwrite
from bamboo.codemap.sql import keys as sql_keys
from bamboo.codemap.sql import text as sqltext
from bamboo.codemap.sql.statement import Statement, read_statement, statement_json
from tests.codemap_roots import FIXTURE, fixture_roots
from tests.test_codemap_rg import RG_REL, RG_SPEC, RG_SPEC_REL, _rg_line, _rg_modules
from tests.test_codemap_rn import RN_CHECK_OWNER, RN_SKIP_TEST, RN_TASKS

RB_ARM = 'var_map[":status"] = original_task_spec.status'
RB_ARM_BIND = 'var_map[":status"] = '
RB_LOCK = "# lock task"
RB_MODULE = Module(FIXTURE, RG_REL)


def _rb_value(text: str, line: int) -> str:
    """The value the arm's bind store at *line* binds, as its outcome spells it."""
    return ast.unparse(ast.parse(text.splitlines()[line - 1].partition(" = ")[2].strip(), mode="eval").body)
RB_SCHEMA = {
    "jedi_tasks": frozenset(
        {"jeditaskid", "status", "lockedby", "lockedtime", "username", "prodsourcelabel", "oldstatus", "errordialog"}
    )
}
RB_HPO = "# checks for HPO"
#: The first arm's indentation in the fixture.
RB_ARM_INDENT = next(line for line in RN_TASKS.splitlines() if line.strip() == RB_ARM).partition(RB_ARM)[0]
RB_CHECK_CALL = "jediTaskID, comment, tmp_log, orig_task_spec, is_dry_run"


#: JediTaskSpec.setOnHold as pin s writes it (JediTaskSpec.py 817-822), put after the fixture's class lines.
RB_ON_HOLD = """\
    # set task status on hold
    def setOnHold(self) -> None:
        # change status
        if self.status in ["ready", "running", "merging", "scouting", "defined", "topreprocess", "preprocessing", "registered", "prepared", "rerefine"]:
            self.oldStatus = self.status
            self.status = "pending"
"""


#: RG's spec class with the methods that the three defs call on the task, each as pin s writes it but for the regular
#: expression: without them a call's target is not known, and the task may be kept there.
RB_SPEC = RG_SPEC + """
    def check_split_rule(self, key: str) -> bool:
        return self.splitRule is not None and task_split_rules.is_active(key, self.splitRule)

    def is_hpo_workflow(self) -> bool:
        return self.check_split_rule("hpoWorkflow")

    def get_max_num_jobs(self) -> int | None:
        return None

    def useScout(self) -> bool:
        return self.check_split_rule("useScout")

    def isPostScout(self) -> bool:
        return self.check_split_rule("isPostScout")
"""


def _rb_modules(text: str, spec: str, tmp_path: Path) -> list[SourceModule]:
    modules = []
    for rel, source in ((RG_SPEC_REL, spec), (RG_REL, text)):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
        parsed = calls_mod.parsed(path)
        assert parsed is not None
        modules.append(
            SourceModule(package="pandaserver", rel_path=rel, tree=parsed[1], source=source, blob_sha=blob_sha(source))
        )
    return modules


def _rb_statements(module: Module, tree: ast.AST, columns: list[str]) -> list[Statement]:
    """Every text of every run of *module*'s defs, by its site; the hole of ``SELECT {JediTaskSpec.columnNames()}`` filled
    with *columns*, as the build's Statements are."""
    found = {}
    for func in [one for one in ast.walk(tree) if isinstance(one, ast.FunctionDef)]:
        for run in sql.executions(func):
            text = run.sql.replace("SELECT {} ", f"SELECT {','.join(columns)} ")
            key = sql_keys.StatementKey(SiteKey(span_of(module, run.call), "call"), sql_keys.digest(text))
            found[key] = read_statement(key, text, (), lambda _column: None)
    return list(found.values())


def _rb_attributes(tree: ast.AST) -> list[str]:
    """The spec class's attribute list."""
    listed = next(one.value for one in ast.walk(tree) if isinstance(one, ast.Assign)
                  and ast.unparse(one.targets[0]) == "attributes")  # fmt: skip
    return list(ast.literal_eval(listed))


def _rb_arms(
    text: str, tmp_path: Path, spec: str = RG_SPEC, prefix: str = RB_ARM_BIND, outcome: str = "",
    incomplete: str = "", into: Optional[list[MapFragment]] = None, census: bool = True, reader: bool = True,
) -> list[Branch]:  # fmt: skip
    """The two write-back arms of _check_task, read_back attached as the plugin attaches it: the statements starting
    with *prefix*, each branch's outcome *outcome* or the value its bind store binds.  *incomplete*: the run on a line
    that holds it has a text not read; *into* gets the fragment;
    without *reader* there is none of the arms' values."""
    modules = _rb_modules(text, spec, tmp_path)
    roots = {"pandaserver": tmp_path / "pandaserver", "pandajedi": tmp_path / "pandajedi"}
    calls = sqlwrite.corpus_calls(modules, fixture_roots(roots))
    assert calls is not None
    start = _rg_line(text, "def _check_task_with_unprocessed_inputs(")
    lines = [
        number
        for number, line in enumerate(text.splitlines(), 1)
        if number > start
        and line.strip().startswith(prefix)
        and not line.strip()[len(prefix) :].startswith('"')
    ]
    assert len(lines) == 2
    junction = JunctionNode(
        name="m:rb",
        map_id="m",
        derived_from="v",
        subject="JediTaskSpec.status",
        owner=RN_CHECK_OWNER,
        anchor=Anchor(package="pandaserver", file=RG_REL, line_start=lines[0]),
        branches=[Branch(outcome=outcome or f"runtime({_rb_value(text, one)})", line=one) for one in lines],
    )
    with sql.across_calls(calls), sqltext.with_schema(RB_SCHEMA, {}, {}):
        attributor = attribution.SpecAttributor(progress.spec_attributes(modules), attribution.class_bases(modules))
        sites = sqlwrite.read_site_nodes(sqlwrite.read_side(modules, attributor, calls).statements, "m", "v")
        record = view.reach_record(calls, "m", "v", _DatabaseLeaves())
        trees, lines_of = {module.rel_path: module.tree for module in modules}, text.splitlines()
        index = record.spelled.sites.index
        assert index is not None
        named = next(one for one in index.trees if one.path == RG_REL)
        values = heldfrom.value_reader([junction], sites, trees, calls, record)
        _guards, parameters, _sets, writes, _fields = heldfrom.guard_froms(
            [junction], sites, trees, calls, record, reader=values
        )
        fragment = MapFragment(
            map_id="m", derived_from="v", junctions=[junction], read_sites=sites, parameter_froms=parameters,
            write_froms=writes,
            statement_runs=[{"site": to_json(SiteKey(span_of(named, one), "call")),
                             "complete": not incomplete or incomplete not in lines_of[one.lineno - 1]}
                            for one in ast.walk(trees[RG_REL])
                            if isinstance(one, ast.Call) and ast.unparse(one.func) == "self.cur.execute"],
            statements=[statement_json(one) for one in _rb_statements(named, trees[RG_REL], _rb_attributes(trees[RG_SPEC_REL]))],
        )  # fmt: skip
        if census:  # as the build hands it: no form of a load that no site holds
            record.spelled.sites.unheld = {}
        readback.attach(fragment, modules, calls, values if reader else None, record)
    if into is not None:
        into.append(fragment)
    return junction.branches


def test_an_arm_writing_back_the_status_its_task_was_read_with_is_a_locked_read_back(tmp_path: Path) -> None:
    """Both arms write the status of the row 2115's or 2119's select read, for the jediTaskID both functions are
    handed at 3340 and 3360; the row is locked from the read on every pass reaching the arm (the dry run's text,
    without FOR UPDATE, runs only where 2292's ``not is_dry_run`` rules the arm out), and nothing of the pass writes
    the status or commits between -- 2282's 'tobroken' write runs where to_skip is True, which 2292 rules out, and
    _read_task's commits only on returns the caller's 3355 test leaves out (RN).  A reader of who wrote a status the
    row holds skips them."""
    reads = {_rg_line(RN_TASKS, "self.cur.execute(sql_read_task + comment, var_map)"), _rg_line(RN_TASKS, "self.cur.execute(sql_read_locked_task + comment, var_map)")}
    calls = {
        _rg_line(RN_TASKS, "to_skip_task, orig_task_spec, locked_tasks_list, locked_tasks_by_another_list = self._read_task_with_unprocessed_inputs("),
        _rg_line(RN_TASKS, "to_skip_task, num_avalanche, num_hpo_samples = self._check_task_with_unprocessed_inputs("),
    }
    for branch in _rb_arms(RN_TASKS, tmp_path):
        back = branch.read_back
        assert back is not None, branch.line
        assert {int(one.rpartition("@")[2]) for one in back.reads} == reads
        assert back.column == "jedi_tasks.status"
        assert back.keys == [f"jediTaskID at {RG_REL}:{min(calls)} and {RG_REL}:{max(calls)}"]
        assert back.locked and back.between == [], (back.locked, back.between)
        assert not writes_its_value(branch)


def _rb_display(text: str, more: str = "") -> str:
    """*text* with each arm's map written as one display, as pin j writes it (2364, 2400): ``var_map = {":jediTaskID":
    jedi_task_id, ":status": original_task_spec.status}``; *more*: what the display holds after them."""
    lines, out = text.splitlines(), []
    for number, line in enumerate(lines):
        if line.strip() != RB_ARM:
            out.append(line)
            continue
        assert [one.strip() for one in out[-2:]] == ["var_map = {}", 'var_map[":jediTaskID"] = jedi_task_id'], number
        del out[-2:]
        indent = line.partition(RB_ARM)[0]
        shown = f'":jediTaskID": jedi_task_id, ":status": original_task_spec.status{more}'
        out += [f"{indent}var_map = {{{shown}}}", "", ""]
    return "\n".join(out) + "\n"


RB_RUN = "self.cur.execute(sql_update_task_status + comment, var_map)"


#: What a write-back of a task that a caller hands over rests on: the calls into the arm's def are every one.
RB_RESTS = ((CALLERS_SEEN, HOLDS),)


def _rb_backs(text: str, tmp_path: Path, premises: Any = RB_RESTS, **how: Any) -> list[tuple[int, str, list[int]]]:
    """What the records say: the run's line, the column, the reads' lines; each rests on *premises*."""
    held: list[MapFragment] = []
    _rb_arms(text, tmp_path, into=held, **{"spec": RB_SPEC, **how})
    held[0].keys_schema = readback.WRITE_BACK_KEYS[-1]
    found = readback.write_backs_of(held[0])
    assert all(key == (one.write, one.column) for key, one in found.items())
    assert all(one.premises == premises for one in found.values())
    return [(one.write.span.line, sql_keys.display(one.column), [at.span.line for at in one.reads])
            for one in found.values()]  # fmt: skip


def test_the_write_backs_need_no_reader_of_the_arms_values(tmp_path: Path) -> None:
    assert [line for line, _column, _reads in _rb_backs(RN_TASKS, tmp_path, reader=False)] == _rb_runs(RN_TASKS)
    assert all(one.read_back is None for one in _rb_arms(RN_TASKS, tmp_path, reader=False))


def _rb_runs(text: str) -> list[int]:
    return [number for number, line in enumerate(text.splitlines(), 1) if line.strip() == RB_RUN][-2:]


@pytest.mark.parametrize("display", [False, True])
def test_a_run_whose_every_store_writes_back_leaves_its_column_as_it_was(display: bool, tmp_path: Path) -> None:
    text = _rb_display(RN_TASKS) if display else RN_TASKS
    how = {"prefix": RB_DISPLAY, "outcome": "runtime(original_task_spec.status)"} if display else {}
    reads = [_rg_line(text, "self.cur.execute(sql_read_task + comment, var_map)"),
             _rg_line(text, "self.cur.execute(sql_read_locked_task + comment, var_map)")]  # fmt: skip
    assert _rb_backs(text, tmp_path, **how) == [(line, "jedi_tasks.status", sorted(reads)) for line in _rb_runs(text)]


@pytest.mark.parametrize(("what", "left"), [
    ("another store", 1), ("a commit", 1), ("a text not read", 0), ("no lock", 0), ("the read's text not read", 0),
    ("a text that sets it otherwise", 1), ("a text that sets it by another bind", 1),
    ("a text that leaves it alone", 2),
])  # fmt: skip
def test_a_run_with_anything_else_is_not_said_to_leave_its_column(what: str, left: int, tmp_path: Path) -> None:
    """What breaks the first of the two runs alone leaves the other said."""
    lines, how = RN_TASKS.splitlines(), {}
    at = next(number for number, line in enumerate(lines) if line.strip() == RB_ARM)
    if what == "another store":  # one more value may stand under the bind
        more = ["if tmp_num_hpo_jobs > 5:", "    var_map[':status'] = 'x'"]
        lines[at + 1 : at + 1] = [RB_ARM_INDENT + one for one in more]
    elif what == "a commit":
        lines.insert(at, f"{RB_ARM_INDENT}self._commit()")
    elif what.startswith("a text that"):  # the first run may have another text
        put = "status='x'," if "otherwise" in what else "status=:err," if "another bind" in what else ""
        lines[at:at] = [f"{RB_ARM_INDENT}if tmp_num_hpo_jobs > 5:",
                        f'{RB_ARM_INDENT}    sql_update_task_status = '
                        f'"UPDATE ATLAS_PANDA.JEDI_Tasks SET {put}errorDialog=:err '
                        'WHERE jediTaskID=:jediTaskID "']  # fmt: skip
        after = next(number for number, line in enumerate(lines) if line.strip() == RB_RUN and number > at)
        lines[after + 1 : after + 1] = [f"{RB_ARM_INDENT}return True, 0, 0"]
    elif what == "the read's text not read":
        how = {"incomplete": "self.cur.execute(sql_read_task + comment, var_map)"}
    elif what == "no lock":
        lines = [line.replace("FOR UPDATE NOWAIT", "") for line in lines]
    else:
        how = {"incomplete": RB_RUN}
    text = "\n".join(lines) + "\n"
    said = [line for line, _column, _reads in _rb_backs(text, tmp_path, **how)]
    assert said == _rb_runs(text)[2 - left :]


@pytest.mark.parametrize("put", [
    ["other = var_map", "other[':status'] = 'x'"], ["self.puts(var_map)"], ["var_map[tmp_key] = 'x'"],
    ["var_map.update(tmp_map)"], ["held = [var_map]"],
])  # fmt: skip
def test_a_store_that_may_be_missed_leaves_the_run_unsaid(put: list[str], tmp_path: Path) -> None:
    """R2013 2: an alias, a call handed the map, a computed key, another map's entries.  The other run stays said."""
    lines = RN_TASKS.splitlines()
    at = next(number for number, line in enumerate(lines) if line.strip() == RB_ARM)
    lines[at + 1 : at + 1] = [RB_ARM_INDENT + one for one in put]
    text = "\n".join(lines) + "\n"
    assert [line for line, _column, _reads in _rb_backs(text, tmp_path)] == _rb_runs(text)[1:]


@pytest.mark.parametrize(("where", "line"), [
    ("the arm's def", "self.held = original_task_spec"),
    ("the arm's def", "self.tasks.append(original_task_spec)"),
    ("the arm's def", "later = lambda: original_task_spec"),
    ("the arm's def", "original_task_spec = self.other"),
    ("the caller", "self.held = orig_task_spec"),
    ("the caller", "orig_task_spec = self.other"),
    ("the reader", "self.held = orig_task_spec"),
])  # fmt: skip
def test_a_task_that_something_else_may_hold_leaves_both_runs_unsaid(where: str, line: str, tmp_path: Path) -> None:
    """R2053: what holds the task may change its status between the row's read and the arm."""
    after = {"the arm's def": "num_avalanche = None", "the caller": RN_SKIP_TEST,
             "the reader": "orig_task_spec.pack(tmp_res)"}  # fmt: skip
    lines = RN_TASKS.splitlines()
    at = next(number for number, one in enumerate(lines) if one.strip().startswith(after[where]))
    indent = lines[at][: len(lines[at]) - len(lines[at].lstrip())]
    into = at if where == "the caller" else at + 1
    lines.insert(into, indent + line)
    text = "\n".join(lines) + "\n"
    assert _rb_backs(text, tmp_path) == []


def test_a_def_that_another_call_may_reach_leaves_both_runs_unsaid(tmp_path: Path) -> None:
    """The auditor's R2163 3 (a): the callers' list, and that it is every one."""
    assert _rb_backs(RN_TASKS, tmp_path, census=False) == []
    more = ("\n    def again(self, held) -> None:\n"
            "        self._check_task_with_unprocessed_inputs(1, '', None, held, False)\n")  # fmt: skip
    assert _rb_backs(RN_TASKS + more, tmp_path) == []


#: Defs beside the three, handed the task.
RB_HANDED = """
    def set_it(self, spec) -> None:
        spec.status = "x"

    def set_by_name(self, spec, name) -> None:
        setattr(spec, name, "x")

    def set_below(self, spec) -> None:
        self.set_it(spec)

    def set_in_dict(self, spec) -> None:
        spec.__dict__["status"] = "x"

    def only_reads(self, spec) -> bool:
        return spec.status == "x"
"""


@pytest.mark.parametrize("where", ["the arm's def", "the caller", "the reader"])
@pytest.mark.parametrize(("call", "said"), [
    ("self.set_it({})", False), ("self.set_by_name({}, 'status')", False), ("self.set_below({})", False),
    ("self.set_in_dict({})", False), ("{}.setOnHold()", False), ("setattr({}, 'status', 'x')", False),
    ("{}.__dict__['status'] = 'x'", False), ("self.only_reads({})", True), ("{}.is_hpo_workflow()", True),
    ("{}.errorDialog = 'x'", True),
    # a call that no reader can follow: outside the corpus, of an object or a value of no known class, of no known def
    ("json.dumps({})", False), ("math.floor({})", False), ("self.proxy.put({})", False), ("self.callback({})", False),
    ("tmp_log.put({})", False), ("{}.no_such_method()", False), ("[len, str][0]({})", False), ("print({})", False),
])  # fmt: skip
def test_a_def_handed_the_task_on_the_way_may_change_its_status(
        where: str, call: str, said: bool, tmp_path: Path) -> None:  # fmt: skip
    """R2163 3 (b): between the row's read and the arm the status may be set by whom the task is handed to."""
    place, name = {"the arm's def": ("num_avalanche = None", "original_task_spec"),
                   "the caller": (RN_SKIP_TEST, "orig_task_spec"),
                   "the reader": ("orig_task_spec.pack(tmp_res)", "orig_task_spec")}[where]  # fmt: skip
    lines = RN_TASKS.splitlines()
    at = next(number for number, one in enumerate(lines) if one.strip().startswith(place))
    indent = lines[at][: len(lines[at]) - len(lines[at].lstrip())]
    lines.insert(at if where == "the caller" else at + 1, indent + call.format(name))
    text = "\n".join(lines) + "\n" + RB_HANDED
    assert bool(_rb_backs(text, tmp_path)) == said


def test_a_task_kept_after_the_arm_is_the_run_s_own_at_the_arm(tmp_path: Path) -> None:
    lines = RN_TASKS.splitlines()
    call = next(number for number, one in enumerate(lines) if "= self._check_task_with_unprocessed_inputs(" in one)
    end = next(number for number, one in enumerate(lines) if number > call and one.strip() == ")")
    lines.insert(end + 1, lines[call][: len(lines[call]) - len(lines[call].lstrip())] + "self.held = orig_task_spec")
    lines.insert(end + 2, lines[call][: len(lines[call]) - len(lines[call].lstrip())] + "break")
    text = "\n".join(lines) + "\n"
    assert [line for line, _column, _reads in _rb_backs(text, tmp_path)] == _rb_runs(text)


def test_the_record_says_what_its_stores_rest_on(tmp_path: Path) -> None:
    """R2022 A5: a run before it was handed the map, and the driver changes none of the binds, by assumption."""
    lines = RN_TASKS.splitlines()
    for at in [number for number, line in enumerate(lines) if line.strip() == RB_ARM][::-1]:
        indent = lines[at].partition(RB_ARM)[0]
        lines.insert(at + 1, f"{indent}self.cur.execute('SELECT 1 FROM dual', var_map)")
    text = "\n".join(lines) + "\n"
    rests = tuple(sorted(((RUNNER_READS_ONLY, ASSUMED), *RB_RESTS)))
    assert [line for line, _column, _reads in _rb_backs(text, tmp_path, rests)] == _rb_runs(text)


def test_a_map_from_outside_the_def_leaves_the_run_unsaid(tmp_path: Path) -> None:
    lines = RN_TASKS.splitlines()
    at = next(number for number, line in enumerate(lines) if line.strip() == RB_ARM)
    made = max(number for number, line in enumerate(lines[:at]) if line.strip() == "var_map = {}")
    lines[made] = lines[made].replace("var_map = {}", "var_map = self.held_map")
    text = "\n".join(lines) + "\n"
    assert [line for line, _column, _reads in _rb_backs(text, tmp_path)] == _rb_runs(text)[1:]


def test_a_dump_before_the_records_says_nothing_of_write_backs() -> None:
    old = MapFragment(map_id="m", derived_from="v")
    for version in ("0.45.39", "0.45.41"):  # the second may have missed a store of the bind
        old.keys_schema = version
        with pytest.raises(readback.WriteBacksMissing, match=version):
            readback.write_backs_of(old)


RB_DISPLAY = 'var_map = {":jediTaskID": jedi_task_id, ":status": '


def _rb_display_arms(text: str, tmp_path: Path) -> list[Branch]:
    return _rb_arms(text, tmp_path, prefix=RB_DISPLAY, outcome="runtime(original_task_spec.status)")


def test_a_map_written_as_one_display_is_read_as_one_filled_key_by_key(tmp_path: Path) -> None:
    """Pin j's two arms had no read_back: only ``var_map[":status"] = ..`` was read as a bind store."""
    stored = [branch.read_back for branch in _rb_arms(RN_TASKS, tmp_path / "s")]
    shown = [branch.read_back for branch in _rb_display_arms(_rb_display(RN_TASKS), tmp_path / "j")]
    assert None not in stored and shown == stored
    # what comes before the key writes over nothing of it
    more = RB_DISPLAY.replace("{", "{**other_map, ")
    before = _rb_arms(_rb_display(RN_TASKS).replace(RB_DISPLAY, more), tmp_path / "b", prefix=more,
                      outcome="runtime(original_task_spec.status)")  # fmt: skip
    assert [branch.read_back for branch in before] == stored


@pytest.mark.parametrize("more", [
    ', ":status": "pending"',  # the last one of a key is the one
    ', **other_map', ', given_key: "pending"', ', f":{given}": "pending"',  # it may be the key again
])  # fmt: skip
def test_a_display_that_may_give_the_column_another_value_is_no_read_back(more: str, tmp_path: Path) -> None:
    assert [branch.read_back for branch in _rb_display_arms(_rb_display(RN_TASKS, more), tmp_path)] == [None, None]


@pytest.mark.parametrize(
    ("label", "old", "new"),
    [
        # The arm runs on a dry run too: the select without FOR UPDATE may be the one it reads.
        ("dry run", "if not to_skip and not is_dry_run:", "if not to_skip:"),
        # The caller hands _check_task another task's id: the row read is not the row written.
        ("key", RB_CHECK_CALL, "tmpIdxTask, comment, tmp_log, orig_task_spec, is_dry_run"),
        # The status is written before the arm on its pass.
        (
            "written",
            "        " + RB_HPO,
            "        self.cur.execute(sql_update_task_status + comment, {':jediTaskID': jedi_task_id, ':status': 'x'})\n        "
            + RB_HPO,
        ),
        # The caller commits between the two calls: the lock ends.
        ("commit", RN_SKIP_TEST, "self._commit()\n                " + RN_SKIP_TEST),
        # The caller binds the task's id again between the two calls.
        ("rebound", RN_SKIP_TEST, "jediTaskID = task_prio_map[jediTaskID]\n                " + RN_SKIP_TEST),
        # A call reaching the database runs before the arm on its pass.
        (
            "call",
            "        " + RB_HPO,
            "        self._read_task_with_unprocessed_inputs(jedi_task_id, {}, [], tmp_log, comment, None, [], is_dry_run)\n        "
            + RB_HPO,
        ),
        # The arm writes a value computed from the status read, not the status.
        ("computed", RB_ARM, 'var_map[":status"] = original_task_spec.status.upper()'),
        # The arm writes a text made of the status read.
        ("text", RB_ARM, 'var_map[":status"] = f"{original_task_spec.status}"'),
        # The arm writes a name bound to a text made of the status read.
        ("bound text", RB_ARM, 'status_text = f"{original_task_spec.status}"\n' + RB_ARM_INDENT + 'var_map[":status"] = status_text'),
        # The arm writes a call's value on the status, which the reader reads to the status itself.
        ("str", RB_ARM, 'var_map[":status"] = str(original_task_spec.status)'),
        # The task is handed to a call no record reads before the arm: what it does to the status is not read.
        ("handed", "        " + RB_HPO, "        self.update_task_status(original_task_spec)\n        " + RB_HPO),
        # The arm writes back another column of the task than the one its write sets.
        ("other column", RB_ARM, 'var_map[":status"] = original_task_spec.oldStatus'),
        # The read's function writes the status after the read, on the way to the return the task leaves by.
        (
            "read's function",
            "            " + RB_LOCK,
            "            self.cur.execute(sql_to_lock_task.replace('lockedBy=:newLockedBy', 'status=:status') + comment, var_map)\n            "
            + RB_LOCK,
        ),
    ],
    ids=["dry-run", "key", "written", "commit", "rebound", "call", "computed", "text", "bound-text", "str", "handed", "other-column", "read-function"],
)
def test_a_read_back_is_unlocked_written_between_or_none_where_the_pass_may_change_the_row(
    label: str, old: str, new: str, tmp_path: Path
) -> None:
    """As written each arm is a locked read-back with nothing between; each change takes away what it rests on."""
    (first, _second) = _rb_arms(RN_TASKS, tmp_path / "as-written")
    assert first.read_back is not None and first.read_back.locked and not first.read_back.between
    changed = RN_TASKS.replace(old, new, 1)
    assert changed != RN_TASKS and RN_TASKS.count(old) >= 1, label
    (branch, _other) = _rb_arms(changed, tmp_path / label)
    back = branch.read_back
    if label in ("key", "rebound", "computed", "text", "bound text", "str", "handed", "other column"):
        assert back is None
        assert writes_its_value(branch)
        return
    assert back is not None, label
    if label == "dry run":
        assert not back.locked and back.between == []
    else:
        what = {"written": "write", "commit": "commit", "call": "call", "read's function": "write"}[label]
        line = _rg_line(changed, new.splitlines()[0].strip())
        assert back.locked and back.between == [f"{RG_REL}:{line} {what}"], back.between
    assert writes_its_value(branch)


@pytest.mark.parametrize(
    ("steps", "fields"),
    [((".status",), True), ((".taskSpec", ".status"), True), (("[*]", "['guid']"), False), ((".files", "[0]"), False)],
)
def test_a_parameter_s_way_is_read_back_only_through_fields(steps: tuple[str, ...], fields: bool) -> None:
    """The arm's value read at a caller is the handed expression with the parameter's steps: fields of an object
    (``original_task_spec.status``), not an element of a list handed (bulk_insert's ``files[*]['guid']``)."""
    assert readback._field_steps(steps) is fields


def test_a_function_s_own_statements_and_commits_are_no_call_between(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Where every call reached the database (on the pin, ``self.cur.execute`` lands in WrappedCursor), the read's
    function's own runs and fetches (the record's database lines) and its commits are still not listed as calls:
    a run writing the column is a write, a commit a commit."""
    modules = _rg_modules(RN_TASKS, tmp_path)
    roots = {"pandaserver": tmp_path / "pandaserver", "pandajedi": tmp_path / "pandajedi"}
    calls = sqlwrite.corpus_calls(modules, fixture_roots(roots))
    assert calls is not None
    with sql.across_calls(calls), sqltext.with_schema(RB_SCHEMA, {}, {}):
        record = view.reach_record(calls, "m", "v", _DatabaseLeaves())
        trees = {module.rel_path: module.tree for module in modules}
        judge = readback._Judge(MapFragment(map_id="m", derived_from="v"), trees, calls, None, record)
        monkeypatch.setattr(readback._Judge, "_reaches_database", lambda self, file, func, call: True)
        func = readback._Judge._function_at(judge, RG_REL, _rg_line(RN_TASKS, "self.cur.execute(sql_read_task + comment, var_map)"))
        assert func is not None
        found = judge._may_change(RG_REL, func, "jedi_tasks.status", set())
        # a statement runner's call is the record's database, and may commit below it (panda.hiddenends)
        runner = next(one for one in ast.walk(func) if isinstance(one, ast.Call) and one.lineno in next(
            row.database for name, row in record.rows.items() if name.endswith("._read_task_with_unprocessed_inputs")))
        setattr(runner, transactions.MAY_COMMIT, True)
        below = judge._may_change(RG_REL, func, "jedi_tasks.status", set())
        delattr(runner, transactions.MAY_COMMIT)
    more = [(one.lineno, what) for one, what in below if all(one is not two for two, _what in found)]
    assert more == [(runner.lineno, "commit")]
    owner = next(one for one in record.rows if one.endswith("._read_task_with_unprocessed_inputs"))
    database = set(record.rows[owner].database)
    commits = {
        number
        for number, line in enumerate(RN_TASKS.splitlines(), 1)
        if "self._commit()" in line and func.lineno <= number <= (func.end_lineno or 0)
    }
    listed = {statement.lineno for statement, what in found if what == "call"}
    assert database and commits and listed, (database, commits, listed)
    assert not listed & database and not listed & commits, (listed & database, listed & commits)
    assert {statement.lineno for statement, what in found if what == "commit"} == commits


def test_a_field_a_method_rewrites_after_the_fill_is_no_read_back(tmp_path: Path) -> None:
    """With pin s's JediTaskSpec.setOnHold, which stores self.status, run on the task before the arm, the status the
    arm writes may be the method's: no read-back, as prepareTasksToBeFinished_JEDI 4060's splitRule after
    setPreProcessed() at 4057.  Without the call, the same spec gives the read-back."""
    spec = RG_SPEC + RB_ON_HOLD
    (first, _second) = _rb_arms(RN_TASKS, tmp_path / "as-written", spec)
    assert first.read_back is not None and first.read_back.locked
    changed = RN_TASKS.replace("        " + RB_HPO, "        original_task_spec.setOnHold()\n        " + RB_HPO, 1)
    (branch, _other) = _rb_arms(changed, tmp_path / "on-hold", spec)
    assert branch.read_back is None
    assert writes_its_value(branch)


def test_a_value_made_of_the_column_is_no_read_back(tmp_path: Path) -> None:
    """``json.dumps(...)`` of the status read, with json imported: a value made of the column, not the column's."""
    changed = "import json\n" + RN_TASKS.replace(RB_ARM, 'var_map[":status"] = json.dumps(original_task_spec.status)', 1)
    (branch, _other) = _rb_arms(changed, tmp_path)
    assert branch.read_back is None


def test_a_field_chain_off_self_is_read_for_its_changes_without_failing(tmp_path: Path) -> None:
    """A chain whose root is ``self`` (``self.cur.rowcount``) is read for the changes after a fill as any other: the
    name read is placed where the chain's root is, as the reader reads a line off a self field's way."""
    modules = _rg_modules(RN_TASKS, tmp_path)
    roots = {"pandaserver": tmp_path / "pandaserver", "pandajedi": tmp_path / "pandajedi"}
    calls = sqlwrite.corpus_calls(modules, fixture_roots(roots))
    assert calls is not None
    with sql.across_calls(calls), sqltext.with_schema(RB_SCHEMA, {}, {}):
        attributor = attribution.SpecAttributor(progress.spec_attributes(modules), attribution.class_bases(modules))
        sites = sqlwrite.read_site_nodes(sqlwrite.read_side(modules, attributor, calls).statements, "m", "v")
        record = view.reach_record(calls, "m", "v", _DatabaseLeaves())
        trees = {module.rel_path: module.tree for module in modules}
        values = heldfrom.value_reader([], sites, trees, calls, record)
        judge = readback._Judge(MapFragment(map_id="m", derived_from="v"), trees, calls, values, record)
        line = _rg_line(RN_TASKS, "self.cur.execute(sql_read_task + comment, var_map)")
        func = judge._function_at(RG_REL, line)
        assert func is not None
        statement = next(one for one in ast.walk(func) if isinstance(one, ast.stmt) and one.lineno == line)
        chain = next(
            one for one in ast.walk(statement) if isinstance(one, ast.Attribute) and ast.unparse(one) == "self.cur.execute"
        )
        assert judge._field_touched(chain, readback._Point(RG_REL, func, statement)) is False


#: Pin s's TaskEventModule.changeTaskSplitRulePanda as written there (task_event_module.py 2232-2296), with the imports
#: it reads: it selects splitRule, splits it into items, drops and adds one, and writes the items joined back.
RB_SPLIT_REL = "pandaserver/taskbuffer/db_proxy_mods/task_event_module.py"
RB_SPLIT = '''\
from typing import Any

from pandaserver.config import panda_config


class TaskEventModule(BaseModule):
    # change split rule for task
    def changeTaskSplitRulePanda(self, jediTaskID: int, attrName: str, attrValue: Any, useCommit: bool = True, sendLog: bool = True) -> int | None:
        comment = " /* DBProxy.changeTaskSplitRulePanda */"
        tmp_log = self.create_tagged_logger(comment, f"jediTaskID={jediTaskID}")
        tmp_log.debug(f"changing {attrName}={attrValue}")
        try:
            # sql to get split rule
            sqlS = f"SELECT splitRule FROM {panda_config.schemaJEDI}.JEDI_Tasks "
            sqlS += "WHERE jediTaskID=:jediTaskID "
            # sql to update JEDI task table
            sqlT = f"UPDATE {panda_config.schemaJEDI}.JEDI_Tasks SET "
            sqlT += "splitRule=:splitRule WHERE jediTaskID=:jediTaskID "
            # start transaction
            if useCommit:
                self.conn.begin()
            # select
            self.cur.arraysize = 10
            varMap: dict[str, Any] = {}
            varMap[":jediTaskID"] = jediTaskID
            # get split rule
            self.cur.execute(sqlS + comment, varMap)
            resS = self.cur.fetchone()
            if resS is None:
                retVal = 0
            else:
                splitRule = resS[0]
                if splitRule is None:
                    items = []
                else:
                    items = splitRule.split(",")
                # remove old
                newItems = []
                for tmpItem in items:
                    if tmpItem.startswith(f"{attrName}="):
                        continue
                    newItems.append(tmpItem)
                # add new
                if attrValue not in [None, "", "None"]:
                    newItems.append(f"{attrName}={attrValue}")
                # update
                varMap = {}
                varMap[":jediTaskID"] = jediTaskID
                varMap[":splitRule"] = ",".join(newItems)
                self.cur.execute(sqlT + comment, varMap)
                retVal = 1
            # commit
            if useCommit:
                if not self._commit():
                    raise RuntimeError("Commit error")
            tmp_log.debug(f"done with {retVal}")
            if sendLog:
                tmp_log.sendMsg(
                    f"set {attrName}={attrValue} to splitRule",
                    "jedi",
                    "pandasrv",
                )
            return retVal
        except Exception:
            # roll back
            if useCommit:
                self._rollback()
            # error
            self.dump_error_message(tmp_log)
            return None

'''


def test_a_value_made_of_the_column_read_is_no_read_back_though_its_way_ends_at_the_column(tmp_path: Path) -> None:
    """changeTaskSplitRulePanda writes ``",".join(newItems)``, the items of the splitRule it read, one dropped and one
    added: the reader reads that value's way to the column read (a value made of a column and bound back), so only
    the arm's value says it is not the column's own -- a call, not a name or a field of one."""
    modules = []
    for rel, source in ((RG_SPEC_REL, RG_SPEC), (RB_SPLIT_REL, RB_SPLIT)):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
        parsed = calls_mod.parsed(path)
        assert parsed is not None
        modules.append(
            SourceModule(package="pandaserver", rel_path=rel, tree=parsed[1], source=source, blob_sha=blob_sha(source))
        )
    roots = {"pandaserver": tmp_path / "pandaserver", "pandajedi": tmp_path / "pandajedi"}
    calls = sqlwrite.corpus_calls(modules, fixture_roots(roots))
    assert calls is not None
    line = next(n for n, text in enumerate(RB_SPLIT.splitlines(), 1) if text.strip().startswith('varMap[":splitRule"] = '))
    junction = JunctionNode(
        name="m:sr",
        map_id="m",
        derived_from="v",
        subject="JediTaskSpec.splitRule",
        owner=f"{RB_SPLIT_REL}::changeTaskSplitRulePanda",
        anchor=Anchor(package="pandaserver", file=RB_SPLIT_REL, line_start=line),
        branches=[Branch(outcome="runtime(','.join(newItems))", line=line)],
    )
    with sql.across_calls(calls), sqltext.with_schema({"jedi_tasks": frozenset({"jeditaskid", "splitrule"})}, {}, {}):
        attributor = attribution.SpecAttributor(progress.spec_attributes(modules), attribution.class_bases(modules))
        sites = sqlwrite.read_site_nodes(sqlwrite.read_side(modules, attributor, calls).statements, "m", "v")
        record = view.reach_record(calls, "m", "v", _DatabaseLeaves())
        trees = {module.rel_path: module.tree for module in modules}
        values = heldfrom.value_reader([junction], sites, trees, calls, record)
        _guards, parameters, _sets, writes, _fields = heldfrom.guard_froms(
            [junction], sites, trees, calls, record, reader=values
        )
        fragment = MapFragment(
            map_id="m", derived_from="v", junctions=[junction], read_sites=sites, parameter_froms=parameters, write_froms=writes
        )
        readback.attach(fragment, modules, calls, values, record)
    assert junction.branches[0].read_back is None


#: HP-5 (5): the arm binding a name the bind store then hands on, as updateJobStatus' ``jobStatus = oldJobStatus``
#: (227, pin s) and ``varMap[":jobStatus"] = jobStatus`` (240) for the UPDATE at 241.
RB_NAME = "status_back = original_task_spec.status"
RB_NAME_STORE = 'var_map[":status"] = status_back'


def _rb_split(text: str, between: str = "") -> str:
    """*text* with each write-back arm split into :data:`RB_NAME` and :data:`RB_NAME_STORE`, *between* them, at the
    arm's own indentation."""
    return re.sub(
        r"^(\s*)" + re.escape(RB_ARM) + "$",
        lambda found: "\n".join(found[1] + one for one in (RB_NAME, *([between] if between else []), RB_NAME_STORE)),
        text,
        flags=re.M,
    )


@pytest.mark.parametrize(
    ("between", "shown"),
    [
        ("", True),
        # The name is bound again between the arm and the store: the store hands another value.
        ("status_back = status_back.upper()", False),
        # The status is written between the arm and the store: read up to the store, it is between.
        ("self.cur.execute(sql_update_task_status + comment, {':jediTaskID': jedi_task_id, ':status': 'x'})", True),
    ],
    ids=["name", "rebound", "written"],
)
def test_a_name_arm_its_bind_store_hands_on_is_read_back_as_the_store_s_would_be(
    between: str, shown: bool, tmp_path: Path
) -> None:
    """A branch whose statement binds a name to the column the pass read -- its outcome the literal its test decides,
    not the value -- is read back where one bind store hands the name on to the write of that column, the name bound
    again on no way between: the same reads, key and lock as the store's own arm, what runs between read up to the
    store."""
    text = _rb_split(RN_TASKS, between)
    reads = {
        _rg_line(text, "self.cur.execute(sql_read_task + comment, var_map)"),
        _rg_line(text, "self.cur.execute(sql_read_locked_task + comment, var_map)"),
    }
    calls = {
        _rg_line(text, "to_skip_task, orig_task_spec, locked_tasks_list, locked_tasks_by_another_list = self._read_task_with_unprocessed_inputs("),
        _rg_line(text, "to_skip_task, num_avalanche, num_hpo_samples = self._check_task_with_unprocessed_inputs("),
    }
    for branch in _rb_arms(text, tmp_path, prefix=RB_NAME, outcome="ready"):
        back = branch.read_back
        if not shown:
            assert back is None, branch.line
            continue
        assert back is not None, branch.line
        assert {int(one.rpartition("@")[2]) for one in back.reads} == reads
        assert back.column == "jedi_tasks.status"
        assert back.keys == [f"jediTaskID at {RG_REL}:{min(calls)} and {RG_REL}:{max(calls)}"]
        if between:
            assert branch.line is not None
            assert back.locked and back.between == [f"{RG_REL}:{branch.line + 1} write"], back.between
            assert writes_its_value(branch)
        else:
            assert back.locked and back.between == [], (back.locked, back.between)
            assert not writes_its_value(branch)


#: updateJobStatus' ``sql1W`` (pin s 108-110): a condition some ways add to the write's WHERE.
RB_NARROW_AT = "        ).format(panda_config.schemaJEDI)\n        # sql to get number of events"
RB_NARROW = (
    "        ).format(panda_config.schemaJEDI)\n"
    "        if original_task_spec.userName:\n"
    '            sql_update_task_status += "AND userName=:userName "\n'
    "        # sql to get number of events"
)


def test_a_condition_some_runs_add_to_the_write_leaves_the_key_every_run_has(tmp_path: Path) -> None:
    """HP-5 (5) on pin s: updateJobStatus' UPDATE at 241 keys ``PandaID`` on every way, ``attemptNr`` too on the ways
    adding ``AND attemptNr=:attemptNr``; the row it writes is the one ``PandaID`` names or none, so the arm is read
    back by that key as where no way adds the condition."""
    assert RN_TASKS.count(RB_NARROW_AT) == 1
    text = _rb_split(RN_TASKS.replace(RB_NARROW_AT, RB_NARROW))
    calls = {
        _rg_line(text, "to_skip_task, orig_task_spec, locked_tasks_list, locked_tasks_by_another_list = self._read_task_with_unprocessed_inputs("),
        _rg_line(text, "to_skip_task, num_avalanche, num_hpo_samples = self._check_task_with_unprocessed_inputs("),
    }
    branches = _rb_arms(text, tmp_path, prefix=RB_NAME, outcome="ready")
    for branch in branches:
        back = branch.read_back
        assert back is not None, branch.line
        assert back.column == "jedi_tasks.status"
        assert back.keys == [f"jediTaskID at {RG_REL}:{min(calls)} and {RG_REL}:{max(calls)}"]
        assert back.locked and back.between == [], (back.locked, back.between)
