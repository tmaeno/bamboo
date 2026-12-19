"""The bulk tie (panda/bulktie.py; M2 step 5, design step 5 (ii), the auditor's R1067 / R1068, the positive list of
R1074 - R1076): each deferred put is tied to the executemany its runner makes, the keys a run runs are named, every use
of what a put's vars can reach is on the list or opens the key, and every shape not read whole opens the put or every
key -- never a put dropped or a constant kept."""

from __future__ import annotations

import ast
import textwrap
from types import SimpleNamespace
from typing import Optional

import pytest

import bamboo.codemap.panda  # noqa: F401  -- sets the SQL dialect, as the build does
from bamboo.codemap.core.keys import Corpus, DefKey, Module, OutsideType, SiteKey, Span
from bamboo.codemap.core.models import KeyStop
from bamboo.codemap.core.types_mypy import Unknown
from bamboo.codemap.panda import bulkpins, columnmethods, sqleval
from bamboo.codemap.panda import bulktie as B
from bamboo.codemap.panda import writes as W
from bamboo.codemap.sql import keys as K
from bamboo.codemap.sql.statement import (
    Deferred,
    read_statement,
    statement_from_json,
    statement_json,
)

_M = Module(Corpus("panda", "panda-server"), "pkg/m.py")

#: The bulk path's shape: a runner making the mapping, handing it by a dict entry updated into the kwargs it spreads
#: into the call, a put function with three assign-shape puts (one a listed fresh answer) and a forward by position to
#: a callee with the setdefault shape, a combine, one key's vars rewritten (summed), and the run over a literal key
#: list.  "row"'s vars name is rebound before another list is filled under it.
_BULK = """\
class Spec:
    def valuesMap(self):
        ret = {}
        ret[":a"] = self.a
        return ret


class Mod:
    def runner(self, arg_list):
        sql_key_list = ["one", "row", "count", "log"]
        combined = {}
        for args in arg_list:
            tmp = {}
            new_kwargs = {"no_late_bulk_exec": False, "extracted_sqls": tmp}
            kwargs = dict(args)
            kwargs.update(new_kwargs)
            ret = self.put_function(**kwargs)
            if ret:
                for key in sql_key_list:
                    if key in tmp:
                        combined.setdefault(key, {"sqls": [], "vars": {}})
                        if tmp[key]["sql"] not in combined[key]["sqls"]:
                            combined[key]["sqls"].append(tmp[key]["sql"])
                            combined[key]["vars"][tmp[key]["sql"]] = []
                        combined[key]["vars"][tmp[key]["sql"]] += tmp[key]["vars"]
        if "count" in combined:
            for sql in combined["count"]["sqls"]:
                old = combined["count"]["vars"][sql]
                combined["count"]["vars"][sql] = []
                combined["count"]["vars"][sql].append({":n": len(old)})
        for key in sql_key_list:
            if key not in combined:
                continue
            for sql in combined[key]["sqls"]:
                self.cur.executemany(sql, combined[key]["vars"][sql])

    def put_function(self, job: Spec, no_late_bulk_exec=True, extracted_sqls=None):
        sql_one = "INSERT INTO t_one (a) VALUES (:a)"
        if no_late_bulk_exec:
            self.cur.execute(sql_one, job.valuesMap())
        elif extracted_sqls is not None:
            extracted_sqls["one"] = {"sql": sql_one, "vars": [job.valuesMap()]}
        rows = []
        for r in job.rows:
            rows.append({":r": r})
        if no_late_bulk_exec:
            self.cur.executemany("INSERT INTO t_row (r) VALUES (:r)", rows)
        elif extracted_sqls is not None:
            extracted_sqls["row"] = {"sql": "INSERT INTO t_row (r) VALUES (:r)", "vars": rows}
        rows = []
        for r in job.more:
            rows.append({":r": r})
        var_map = {":n": 1}
        if no_late_bulk_exec:
            self.cur.execute("UPDATE t_count SET n=n+:n", var_map)
        elif extracted_sqls is not None:
            extracted_sqls["count"] = {"sql": "UPDATE t_count SET n=n+:n", "vars": [var_map]}
        self.log_it(job, no_late_bulk_exec, extracted_sqls)
        return True

    def log_it(self, job, no_late_bulk_exec, extracted_sqls):
        sql = "INSERT INTO t_log (s) VALUES (:s)"
        var_map = {":s": job.s}
        if no_late_bulk_exec:
            self.cur.execute(sql, var_map)
        elif extracted_sqls is not None:
            extracted_sqls.setdefault("log", {"sql": sql, "vars": []})
            extracted_sqls["log"]["vars"].append(var_map)
"""


def _span_of(module: Module, node: ast.AST) -> Span:
    return Span(module, node.lineno, node.col_offset, getattr(node, "end_lineno", node.lineno),
                getattr(node, "end_col_offset", node.col_offset))  # fmt: skip


def _types(tree: ast.Module, fresh: Optional[frozenset] = None, mro: Optional[dict] = None) -> B.Types:
    """mypy's answers as the fixture states them -- ``self`` of its class, a parameter of the class it is annotated
    with, anything else unknown -- and the real column-method census over the fixture's classes."""
    classes = {node.name: DefKey(_M, node.name) for node in tree.body if isinstance(node, ast.ClassDef)}

    def node_of(key: DefKey) -> ast.AST:
        node: ast.AST = tree
        for part in key.qualname.split("."):
            node = next(one for one in node.body if getattr(one, "name", None) == part)  # type: ignore[attr-defined]
        return node

    columns = columnmethods.ColumnMethods(node_of, {_M: tree}.get, classes, lambda _site: [], trees={_M: tree})
    found: dict[Span, tuple] = {}
    for cls in tree.body:
        for func in cls.body if isinstance(cls, ast.ClassDef) else []:
            if not isinstance(func, ast.FunctionDef):
                continue
            annotated = {one.arg: one.annotation.id for one in func.args.args if isinstance(one.annotation, ast.Name)}
            for node in ast.walk(func):
                if isinstance(node, ast.Name) and node.id == "self":
                    found[_span_of(_M, node)] = (classes[cls.name],)
                elif isinstance(node, ast.Name) and annotated.get(node.id) in classes:
                    found[_span_of(_M, node)] = (classes[annotated[node.id]],)
    for func in tree.body:  # a module function's parameter typed object (R1081 A)
        if isinstance(func, ast.FunctionDef):
            typed = {one.arg for one in func.args.args if isinstance(one.annotation, ast.Name)
                     and one.annotation.id == "object"}  # fmt: skip
            for node in ast.walk(func):
                if isinstance(node, ast.Name) and node.id in typed:
                    found[_span_of(_M, node)] = (OutsideType("builtins.object"),)
    if fresh is None:
        body = columns.body_key(DefKey(_M, "Spec.valuesMap")) if "Spec" in classes else None
        fresh = frozenset({("valuesMap", body)}) if body else frozenset()
    mros = None if mro is None else (lambda key: mro.get(key, Unknown("not-checked")))
    return B.Types(lambda span: found.get(span, Unknown("not-checked")), columns, fresh, mros)


def _census(source: str, typed: bool = True, fresh: Optional[frozenset] = None,
            mro: Optional[dict] = None) -> B.Census:
    tree = ast.parse(textwrap.dedent(source))
    runs = [(func, call, _M) for func in ast.walk(tree) if isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef))
            for call, _spelled in sqleval.deferred_calls(func)]  # fmt: skip
    return B.census([(_M, tree)], runs, _span_of, _types(tree, fresh, mro) if typed else None)


def _line(source: str, needle: str) -> int:
    (found,) = [number for number, line in enumerate(source.splitlines(), 1) if needle in line]
    return found


def _by_key(found: B.Census) -> dict[object, B.Put]:
    return {put.key: put for put in found.puts}


def _opened(found: B.Census) -> set[object]:
    return {put.key for put in found.puts if put.site in found.rewritten}


def test_each_put_is_tied_to_its_runner_s_run_and_a_key_rewritten_before_the_run_reads_open():
    found = _census(_BULK)
    puts = _by_key(found)
    assert sorted(puts) == ["count", "log", "one", "row"]
    run_line = _line(_BULK, "self.cur.executemany(sql, combined[key]")
    assert {put.key: found.runs_at[put.site].span.line for put in found.puts} == dict.fromkeys(puts, run_line)
    (run,) = found.runs_deferred
    assert found.runs_deferred[run] == ("one", "row", "count", "log")  # the key list's order
    assert found.deferred[puts["log"].site] == ("extracted_sqls", "log")
    # count's vars are summed before the run (the stretch up to the executemany): open, at the change's line -- the
    # first use off the list (the loop over its texts) comes before it, and a change is named first
    rewrite = _line(_BULK, 'combined["count"]["vars"][sql] = []')
    assert found.rewritten == {puts["count"].site: f"runner:{rewrite}"}
    assert found.uses and all(one.startswith("count: runner:") for one in found.uses)
    # "row"'s vars name is rebound before another list is filled under it: not a change of row's list
    assert puts["row"].site not in found.rewritten
    # every segment of the stretch from a put to the run is read, and named
    named = " | ".join(found.segments)
    for segment in ("put_function after its put", "log_it after its put", "put_function holding extracted_sqls",
                    "log_it holding extracted_sqls", "runner before its combine, its combine and up to the run"):
        assert segment in named, segment
    assert found.opened == {} and found.stops == []
    # the listed uses, by form: the forward, the spread, the hand-off and the holders, the combine, the run
    listed = found.listed
    assert listed["a forward by position"] == 1 and listed["the spread into the put function's call"] == 1
    assert listed["the hand-off into a holder"] == 1 and listed["a holder updated into a name"] == 2
    assert listed["a cursor call in the if's other arm (5 (i))"] == 3
    assert listed["the run"] == 1 and listed["the run's loop"] == 1 and listed["the combine (init / copy)"] >= 4


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        # (a) a key list the census cannot bound: every put opened
        (('sql_key_list = ["one", "row", "count", "log"]', "sql_key_list = list(keys())"), ("opened", "(a)", 4)),
        # (c) a second origin of the mapping: a put's runner is not one
        (("    def log_it(",
          "    def other(self, job):\n        self.put_function(job, False, extracted_sqls={})\n\n    def log_it("),
         ("opened", "(c)", 4)),
        # (d) a put key outside the key list: it may never run
        (('sql_key_list = ["one", "row", "count", "log"]', 'sql_key_list = ["one", "row", "count"]'),
         ("opened", "(d)", 1)),
        # a change to the mapping off the list: every key rewritten
        (("        return True", "        extracted_sqls.clear()\n        return True"),
         ("rewritten", "put_function", 4)),
    ],
)
def test_a_shape_not_read_whole_opens_the_put_or_rewrites_every_key(change, expected):
    old, new = change
    assert _BULK.count(old) == 1
    found = _census(_BULK.replace(old, new))
    what, mark, count = expected
    if what == "opened":
        assert len(found.opened) == count and all(mark in why for why in found.opened.values())
        assert all(mark in stop for stop in found.stops)
        assert not set(found.opened) & set(found.runs_at)  # an opened put is tied to nothing
    else:
        assert len(found.rewritten) == count and all(where.startswith(mark) for where in found.rewritten.values())


_BEFORE_RUN = "        for key in sql_key_list:\n            if key not in combined:"


@pytest.mark.parametrize(
    ("old", "new", "key", "where"),
    [
        # an alias of the mapping's vars, appended to (R1069 1)
        (_BEFORE_RUN, "        for sql in combined[\"row\"][\"sqls\"]:\n"
                      "            rows_alias = combined[\"row\"][\"vars\"][sql]\n"
                      "            rows_alias.append({\":r\": 0})\n" + _BEFORE_RUN, "row", "runner"),
        # a loop target over the mapping's vars, an item stored (R1069 1)
        (_BEFORE_RUN, "        for sql in combined[\"one\"][\"sqls\"]:\n"
                      "            for row in combined[\"one\"][\"vars\"][sql]:\n"
                      "                row[\":a\"] = 0\n" + _BEFORE_RUN, "one", "runner"),
        # an alias of a held map after the put, an item stored (R1069 1)
        ('            extracted_sqls["log"]["vars"].append(var_map)\n',
         '            extracted_sqls["log"]["vars"].append(var_map)\n'
         '        alias = var_map\n        alias[":s"] = "x"\n',
         "log", "log_it"),
        # an element a held list took before the put, changed after it
        ('        if no_late_bulk_exec:\n            self.cur.executemany("INSERT INTO t_row (r) VALUES (:r)", rows)\n',
         '        first = {":r": 0}\n        rows.append(first)\n'
         '        if no_late_bulk_exec:\n            self.cur.executemany("INSERT INTO t_row (r) VALUES (:r)", rows)\n',
         None, None),
        # the mapping's vars handed to a helper before the run (R1069 2)
        (_BEFORE_RUN, "        for sql in combined[\"row\"][\"sqls\"]:\n"
                      "            self.helper(combined[\"row\"][\"vars\"][sql])\n" + _BEFORE_RUN,
         "row", "runner"),
    ],
)
def test_a_change_through_an_alias_or_a_call_handed_the_object_reads_as_rewritten(old, new, key, where):
    assert _BULK.count(old) == 1
    source = _BULK.replace(old, new)
    if key is None:  # the element case: the change comes after the put
        source = source.replace('extracted_sqls["row"] = {"sql": "INSERT INTO t_row (r) VALUES (:r)", "vars": rows}\n',
                                'extracted_sqls["row"] = {"sql": "INSERT INTO t_row (r) VALUES (:r)", "vars": rows}\n'
                                '        first[":r"] = 1\n')
        key, where = "row", "put_function"
    found = _census(source)
    put = _by_key(found)[key]
    assert put.site in found.rewritten and found.rewritten[put.site].startswith(f"{where}:")
    assert set(_by_key(found)) - {key, "count"} == {one.key for one in found.puts
                                                     if one.site not in found.rewritten}  # nothing else moves


_LOG_PUT = '            extracted_sqls["log"]["vars"].append(var_map)\n'


@pytest.mark.parametrize(
    ("old", "new", "rewritten"),
    [
        # G1: a method's answer on the mapping is the item at its key, not the mapping
        (_BEFORE_RUN, '        b = combined.get("row")\n        b["vars"]["x"] = []\n' + _BEFORE_RUN,
         {"row", "count"}),
        (_BEFORE_RUN, '        for k, v in combined.items():\n            v["vars"]["x"] = []\n' + _BEFORE_RUN,
         {"one", "row", "count", "log"}),
        # T1 (probe3 A): two keys reach one alias -- both open at the alias's first use
        (_BEFORE_RUN, '        x = combined["one"]\n        if arg_list:\n            x = combined["row"]\n'
                      '        x["vars"]["s"] = []\n' + _BEFORE_RUN, {"one", "row", "count"}),
        # T2 (probe4): an alias of any depth -- the first alias opens every key
        (_BEFORE_RUN, "        x1 = combined\n" + "".join(f"        x{i} = x{i - 1}\n" for i in range(2, 7))
         + '        x6["count"]["vars"]["s"] = []\n' + _BEFORE_RUN, {"one", "row", "count", "log"}),
        # T3: an and / or or a conditional value making an alias
        (_BEFORE_RUN, "        x = combined or {}\n" + _BEFORE_RUN, {"one", "row", "count", "log"}),
        (_BEFORE_RUN, "        x = combined if arg_list else {}\n" + _BEFORE_RUN, {"one", "row", "count", "log"}),
        # G4 / T4: the mapping stored elsewhere, or a part of it
        (_BEFORE_RUN, "        self.kept = combined\n" + _BEFORE_RUN, {"one", "row", "count", "log"}),
        (_BEFORE_RUN, '        held = [combined["one"]]\n' + _BEFORE_RUN, {"one", "count"}),
        # G2: a rebinding in an if arm, or a for-target that may never bind, does not end the name after it
        (_LOG_PUT, _LOG_PUT + '        if job.flag:\n            var_map = {}\n        var_map[":s"] = "y"\n',
         {"log", "count"}),
        (_LOG_PUT, _LOG_PUT + '        for var_map in job.more:\n            pass\n        var_map[":s"] = "y"\n',
         {"log", "count"}),
        # ... while a rebinding on every way does
        (_LOG_PUT, _LOG_PUT + '        var_map = {}\n        var_map[":s"] = "y"\n', {"count"}),
    ],
)
def test_the_mapping_s_and_a_held_object_s_uses_off_the_list_open_their_keys(old, new, rewritten):
    assert _BULK.count(old) == 1
    found = _census(_BULK.replace(old, new))
    assert _opened(found) == rewritten


_LOOPED = """\
    def log_it(self, job, no_late_bulk_exec, extracted_sqls):
        sql = "INSERT INTO t_log (s) VALUES (:s)"
        var_map = {":s": job.s}
        for s in job.ss:
            CHANGE
            if no_late_bulk_exec:
                self.cur.execute(sql, var_map)
            elif extracted_sqls is not None:
                extracted_sqls.setdefault("log", {"sql": sql, "vars": []})
                extracted_sqls["log"]["vars"].append(var_map)
"""


@pytest.mark.parametrize(("change", "rewritten"), [
    ('var_map[":s"] = s', True),  # G3: the next pass changes the map the last pass put
    ("pass", True),  # 5 (i) holds on one pass only: the next pass's cursor call takes the map the last pass put
    ('var_map = {":s": s}', False),  # rebound at the pass's top: each pass puts its own map
])
def test_a_put_in_a_loop_reads_the_loop_s_next_pass(change, rewritten):
    start = _BULK.index("    def log_it(")
    source = _BULK[:start] + _LOOPED.replace("CHANGE", change)
    found = _census(source)
    assert (_by_key(found)["log"].site in found.rewritten) is rewritten


_LOG_MAP = '        var_map = {":s": job.s}\n'
_LOG_IF = "        if no_late_bulk_exec:\n            self.cur.execute(sql, var_map)\n"


@pytest.mark.parametrize(
    ("old", "new", "opens"),
    [
        # part 2 (T6): the bind dict not made fresh -- an attribute's item, a name from outside, a call's answer
        (_LOG_MAP, '        var_map = self.cache["k"]\n', True),
        (_LOG_MAP, "", True),
        (_LOG_MAP, "        var_map = job.make()\n", True),
        # part 3 before the put (T5, probe5): an alias, a reference stored, a call handed it
        (_LOG_IF, "        keep = var_map\n" + _LOG_IF, True),
        (_LOG_IF, "        self.kept = [var_map]\n" + _LOG_IF, True),
        (_LOG_IF, "        self.held.append(var_map)\n" + _LOG_IF, True),
        (_LOG_IF, "        self.log.debug(var_map)\n" + _LOG_IF, True),  # a logger is a call (R1075 7)
        (_LOG_IF, "        self.log.debug(str(var_map))\n" + _LOG_IF, False),  # ... str's answer is no reference
        # R1075 3 and 4: a with / match header; an and / or's value kept, or only tested
        (_LOG_IF, "        with var_map:\n            pass\n" + _LOG_IF, True),
        (_LOG_IF, "        match var_map:\n            case _:\n                pass\n" + _LOG_IF, True),
        (_LOG_IF, "        x = var_map or {}\n" + _LOG_IF, True),
        (_LOG_IF, "        if var_map or job.flag:\n            pass\n" + _LOG_IF, False),
        # R1076: a bind dict being built takes any value -- an object's entries, an object as a value
        (_LOG_IF, "        var_map.update(job.extra)\n        var_map[':t'] = job.anything\n" + _LOG_IF, False),
        # after the put, any change opens, and a value's change too
        (_LOG_PUT, _LOG_PUT + "        var_map.update(job.extra)\n", True),
        (_LOG_PUT, _LOG_PUT + "        var_map[':s'].append(1)\n", True),
        (_LOG_PUT, _LOG_PUT + "        n = len(var_map) + len(var_map[':s'])\n", False),  # reads
        # probe3: a global store, a nested class's body, a handler a try's rebinding may not reach, a lambda
        (_LOG_PUT, _LOG_PUT + "        global G\n        G = var_map\n", True),
        (_LOG_PUT, _LOG_PUT + "        class C:\n            held = var_map\n", True),
        (_LOG_PUT, _LOG_PUT + "        try:\n            var_map = job.g()\n        except Exception:\n"
                              "            var_map[':a'] = 1\n", True),
        (_LOG_PUT, _LOG_PUT + "        f = lambda: var_map\n", True),
        # part 8: locals() in the function -- it holds the mapping too: every key
        (_LOG_MAP, _LOG_MAP + "        names = locals()\n", {"one", "row", "count", "log"}),
    ],
)
def test_a_held_bind_dict_s_origin_and_uses_follow_the_list(old, new, opens):
    assert _BULK.count(old) == 1
    found = _census(_BULK.replace(old, new))
    expected = opens if isinstance(opens, set) else {"log", "count"} if opens else {"count"}
    assert _opened(found) == expected


_ROW_IF = '        if no_late_bulk_exec:\n            self.cur.executemany("INSERT INTO t_row (r) VALUES (:r)", rows)\n'


@pytest.mark.parametrize(
    ("new", "opens"),
    [
        # R1075 5: a fill not a fresh bind dict
        ("        rows.append(job.row_map)\n", True),
        ("        rows.insert(0, job.row_map)\n", True),
        ("        rows.extend(job.more)\n", True),
        ("        rows += job.more\n", True),
        ("        rows[0] = job.row_map\n", True),
        ("        first = job.row_map\n        rows.append(first)\n", True),
        # ... and fresh ones
        ('        rows.insert(0, {":r": 0})\n        rows.extend([{":r": 1}])\n        rows += [{":r": 2}]\n', False),
        ('        first = {":r": 0}\n        rows.append(first)\n        rows[0] = {":r": 1}\n', False),
        # R1075 2: iterating a held list hands out its elements; a Starred display copies them out
        ("        for one in rows:\n            pass\n", True),
        ("        copied = [*rows]\n", True),
        # an element made fresh, then aliased
        ('        first = {":r": 0}\n        rows.append(first)\n        alias = first\n', True),
        # a list method's answer: a read, or an element handed out
        ("        n = rows.index(0) + rows.count(0)\n", False),
        ("        last = rows.pop()\n", True),
    ],
)
def test_a_held_list_takes_fresh_bind_dicts_only(new, opens):
    assert _BULK.count(_ROW_IF) == 1
    found = _census(_BULK.replace(_ROW_IF, new + _ROW_IF))
    assert ("row" in _opened(found)) is opens
    assert _opened(found) - {"row"} == {"count"}


@pytest.mark.parametrize(
    ("change", "fresh", "typed", "opens"),
    [
        (None, None, True, False),  # the listed body, on a receiver typed of its class
        (None, frozenset(), True, True),  # a body not listed (part 6: not until read)
        (None, None, False, True),  # no types read
        (("job: Spec,", "job,"), None, True, True),  # a receiver of no type: Unknown
        # R1076 C: a class below runs another valuesMap, or binds the name another way
        (("class Mod:", "class Sub(Spec):\n    def valuesMap(self):\n        return self.cached\n\n\nclass Mod:"),
         None, True, True),
        (("class Mod:", "class Sub(Spec):\n    valuesMap = None\n\n\nclass Mod:"), None, True, True),
        (("class Mod:", "class Sub(Spec):\n    pass\n\n\nclass Mod:"), None, True, False),  # below, the same def
    ],
)
def test_a_fresh_answer_is_a_listed_body_every_class_of_the_receiver_runs(change, fresh, typed, opens):
    source = _BULK.replace(*change) if change else _BULK
    found = _census(source, typed=typed, fresh=fresh)
    assert ("one" in _opened(found)) is opens


_HAND_OFF = "            kwargs.update(new_kwargs)\n"
_EVERY = {"one", "row", "count", "log"}


@pytest.mark.parametrize(
    ("old", "new", "rewritten"),
    [
        # R1075 9: a holder read at the mapping's own key, or handed to another call: every key
        (_HAND_OFF, _HAND_OFF + '            seen = new_kwargs["extracted_sqls"]\n', _EVERY),
        (_HAND_OFF, _HAND_OFF + "            self.note(kwargs)\n", _EVERY),
        (_HAND_OFF, _HAND_OFF + '            kwargs.get("extracted_sqls")\n', _EVERY),
        # ... while another constant key and len are on the list
        (_HAND_OFF, _HAND_OFF + '            flag = kwargs.get("no_late_bulk_exec")\n            n = len(kwargs)\n'
                                '            new_kwargs["other"] = 1\n', {"count"}),
        # R1076 D: the spread or the forward reaching a def a class below overrides, or binds another way
        ("class Spec:", "class Sub(Mod):\n    def put_function(self, job, no_late_bulk_exec=True, "
                        "extracted_sqls=None):\n        return True\n\n\nclass Spec:", _EVERY),
        ("class Spec:", "class Sub(Mod):\n    def log_it(self, job, no_late_bulk_exec, extracted_sqls):\n"
                        "        return None\n\n\nclass Spec:", _EVERY),
        ("class Spec:", "class Sub(Mod):\n    log_it = None\n\n\nclass Spec:", _EVERY),
        # ... or a class that may be below: its MRO not read (a base outside the corpus) under a class below, or a
        # class not at the module's top level
        ("class Spec:", "class Sub(Mod):\n    pass\n\n\nclass Far(Sub, Outside):\n    def log_it(self, job, "
                        "no_late_bulk_exec, extracted_sqls):\n        return None\n\n\nclass Spec:", _EVERY),
        ("class Spec:", "def make():\n    class Inner(Mod):\n        def log_it(self, job, no_late_bulk_exec, "
                        "extracted_sqls):\n            return None\n    return Inner\n\n\nclass Spec:", _EVERY),
        ("class Spec:", "class Sub(Mod):\n    pass\n\n\nclass Spec:", {"count"}),  # below, the same defs
    ],
)
def test_the_runner_s_holders_and_the_calls_handed_the_mapping_follow_the_list(old, new, rewritten):
    assert _BULK.count(old) == 1
    assert _opened(_census(_BULK.replace(old, new))) == rewritten


_OBJECT = OutsideType("builtins.object")
_FAR = "class Far(Mod, Outside):\n    pass\n\n\nclass Spec:"


@pytest.mark.parametrize(
    ("new", "far", "rewritten"),
    [
        # mypy's MRO reads a class below that the census's own (by the bases' names) cannot: its def is the same
        (_FAR, (_OBJECT,), {"count"}),
        # ... an outside class but object in its MRO (R1081's member list)
        (_FAR, (OutsideType("pkg.Outside"), _OBJECT), _EVERY),
        (_FAR, None, _EVERY),  # without mypy's MROs: it may be below
        # ... another def below, a class outside the corpus before the binding, or mypy naming no MRO: open
        (_FAR.replace("    pass\n", "    def log_it(self, job, no_late_bulk_exec, extracted_sqls):\n"
                                     "        return None\n"), (_OBJECT,), _EVERY),
        (_FAR, Unknown("missing-import"), _EVERY),
    ],
)
def test_mypy_s_mros_read_the_classes_below(new, far, rewritten):
    mod, spec, sub = DefKey(_M, "Mod"), DefKey(_M, "Spec"), DefKey(_M, "Far")
    mro = {mod: (mod, _OBJECT), spec: (spec, _OBJECT)}
    if far is not None:
        mro[sub] = (sub, mod, *far) if isinstance(far, tuple) else far
    found = _census(_BULK.replace("class Spec:", new), mro=mro if far is not None else None)
    assert _opened(found) == rewritten


@pytest.mark.parametrize(
    ("old", "new", "rewritten"),
    [
        # R1079 P4: a generator's element runs later -- past the put; its first iterable runs at once (a dict's keys)
        (_LOG_PUT, _LOG_MAP + '        g = (var_map.update({":s": 2}) for _ in [1])\n' + _LOG_PUT + "        list(g)\n",
         {"log", "count"}),
        (_LOG_PUT, _LOG_MAP + "        h = (k for k in var_map)\n" + _LOG_PUT + "        list(h)\n", {"count"}),
        # R1079 P5: only a direct argument of the run's call is the run; one handed to a call inside it is not
        ('                self.cur.executemany(sql, combined[key]["vars"][sql])\n',
         '                self.cur.executemany(sql, self.fix(combined[key]["vars"][sql]))\n', _EVERY),
        # R1079 9: a frame's reach in a function holding the mapping, as locals(): every key
        (_LOG_MAP, _LOG_MAP + "        frame = sys._getframe(0)\n", _EVERY),
        (_LOG_MAP, _LOG_MAP + "        seen = inspect.currentframe().f_locals\n", _EVERY),
    ],
)
def test_deferred_bodies_the_run_s_own_arguments_and_frames(old, new, rewritten):
    assert _BULK.count(old) == 1
    if _LOG_PUT in new and old == _LOG_PUT and new.startswith(_LOG_MAP):  # a shape before the put, a use after it
        before, after = new.split(_LOG_PUT)
        source = _BULK.replace(_LOG_MAP, before).replace(_LOG_PUT, _LOG_PUT + after)
    else:
        source = _BULK.replace(old, new)
    assert _opened(_census(source)) == rewritten


def test_a_put_function_referenced_other_than_by_a_call_opens_its_puts():
    # R1079 6: a reference that may be called by another name, out of the put-call count's sight
    for shape in ("            handler = self.log_it\n", '            handler = getattr(self, "log_it")\n'):
        source = _BULK.replace(_HAND_OFF, _HAND_OFF + shape)
        found = _census(source)
        (why,) = found.opened.values()
        assert "(c) the put function log_it is referenced other than by a call" in why
        assert {put.key for put in found.puts if put.site in found.opened} == {"log"}


def test_a_use_off_the_list_with_no_change_seen_reads_possibly_changed():
    # R1079 8: count's vars are changed at the run's consolidation (rewritten); row's are only handed to a helper
    source = _BULK.replace(_BEFORE_RUN, "        for sql in combined[\"row\"][\"sqls\"]:\n"
                                        "            self.helper(combined[\"row\"][\"vars\"][sql])\n" + _BEFORE_RUN)
    found = _census(source)
    puts = _by_key(found)
    assert found.possibly == {puts["row"].site}
    owner = "pkg/m.py::Mod.put_function"
    row = SimpleNamespace(owner=owner, statement=puts["row"].line, text=":r", stops=[])
    count = SimpleNamespace(owner=owner, statement=puts["count"].line, text="n+:n", stops=[])
    assert B.with_rewrite_stops([row, count], found) == 2
    loop = _line(source, 'for sql in combined["row"]["sqls"]')  # the first use off the list: iterating its texts
    assert row.stops[0].said() == f"it is possibly changed before the run at runner:{loop}"
    assert count.stops[0].what == B.REWRITTEN


_SPEC = _BULK[: _BULK.index("class Mod:")]
_TRANSPARENT = """\
    def __getattribute__(self, name: str) -> Any:
        ret = object.__getattribute__(self, name)
        if ret is None:
            return "NULL"
        return ret

"""


@pytest.mark.parametrize(
    ("old", "new", "opens"),
    [
        # R1079 P1: a def in an arm of the class body is not the def (Base's runs when the arm does not)
        (_SPEC, "class Base:\n    def valuesMap(self):\n        return SHARED\n\n\n" + _SPEC.replace(
            "class Spec:\n    def valuesMap", "class Spec(Base):\n    if FLAG:\n        def valuesMap").replace(
            "\n        ret", "\n            ret").replace("\n        return ret", "\n            return ret"), True),
        # R1079 P2: a __getattribute__ intercepts every lookup -- unless its body is the listed transparent one
        ("class Spec:\n", "class Spec:\n    def __getattribute__(self, name):\n        return SHARED_GETTER\n\n", True),
        ("class Spec:\n", "class Spec:\n" + _TRANSPARENT, False),
        # ... a class decorator, or a metaclass
        ("class Spec:\n", "@decorate\nclass Spec:\n", True),
        ("class Spec:\n", "class Spec(metaclass=Meta):\n", True),
        # R1079 P3: a store of the name on an instance shadows the class's def
        ('        sql_one = "INSERT INTO t_one (a) VALUES (:a)"\n',
         '        job.valuesMap = self.shared_maker\n        sql_one = "INSERT INTO t_one (a) VALUES (:a)"\n', True),
        # R1080 1: a store of the name on the class object, by attribute or by setattr
        ("class Mod:", "def patch(f):\n    Spec.valuesMap = f\n\n\nclass Mod:", True),
        ("class Mod:", 'def patch(f):\n    setattr(Spec, "valuesMap", f)\n\n\nclass Mod:', True),
        # R1081 B: a super() store of a computed name in a class below
        ("class Mod:", "class Sub(Spec):\n    def __setattr__(self, name, value):\n"
                       "        super().__setattr__(name, value)\n\n\nclass Mod:", True),
        # a computed name on an instance of the class, from its own method
        ("class Spec:\n", "class Spec:\n    def put_any(self, k, v):\n        object.__setattr__(self, k, v)\n\n",
         True),
    ],
)
def test_the_member_list_and_the_stores_close_a_fresh_answer(old, new, opens):
    assert _BULK.count(old) == 1
    found = _census(_BULK.replace(old, new))
    assert ("one" in _opened(found)) is opens
    assert found.pins  # the lookup is named in the census log


@pytest.mark.parametrize(
    "new",
    [
        # R1081 A / R1080 4: a computed name stored on a receiver typed object, or of no type, may reach any class
        "def poke(thing: object, name, value):\n    setattr(thing, name, value)\n\n\n",
        "def poke(thing, name, value):\n    setattr(thing, name, value)\n\n\n",
        "def poke(thing, name, value):\n    thing.__dict__.update({name: value})\n\n\n",
        "def poke(thing, value):\n    thing.__class__ = value\n\n\n",
    ],
)
def test_a_computed_or_class_store_on_an_object_or_untyped_receiver_opens_every_lookup(new):
    found = _census(_BULK.replace("class Mod:", new + "class Mod:"))
    assert _opened(found) == _EVERY


_PINNED_JOBSPEC = """\
class JobSpec:
    _attributes = ("PandaID", "jobStatus")

    def __init__(self) -> None:
        for attr in self._attributes:
            object.__setattr__(self, attr, None)

    def valuesMap(self):
        ret = {}
        for attr in self._attributes:
            ret[f":{attr}"] = getattr(self, attr)
        return ret
"""
_PINNED_INTERACTION = """\
statusCodeMap = {"SC_SUCCEEDED": 0, "SC_FAILED": 1}


def installSC(cls):
    for sc, val in statusCodeMap.items():
        setattr(cls, sc, val)
"""
_PINNED_PROXY = """\
class JobComplexModule:
    def ppEventServiceJob(self, jobSpec, attr):
        for patt in ['ErrorCode', 'ErrorDiag', 'CHAR', 'BYTES', 'RSS', 'PSS', 'VMEM', 'SWAP']:
            if attr.endswith(patt):
                setattr(jobSpec, attr, None)
                break
"""


def _pinned_census(changes: dict[str, tuple[str, str]]) -> B.Census:
    """The bulk fixture with its Spec moved to a module at JobSpec's pinned path, beside an Interaction and a proxy
    module holding their pinned sites as the pins do (mypy's answers as the fixture states them)."""
    sources = {"pandaserver/taskbuffer/JobSpec.py": _PINNED_JOBSPEC,
               "pandajedi/jedicore/Interaction.py": _PINNED_INTERACTION,
               "pandaserver/taskbuffer/db_proxy_mods/job_complex_module.py": _PINNED_PROXY,
               "pkg/m.py": _BULK[_BULK.index("class Mod:"):].replace("job: Spec", "job: JobSpec")}  # fmt: skip
    for path, (old, new) in changes.items():
        assert sources[path].count(old) == 1, (path, old)
        sources[path] = sources[path].replace(old, new)
    corpus = _M.corpus
    trees = {Module(corpus, path): ast.parse(text) for path, text in sources.items()}
    classes = {node.name: DefKey(module, node.name) for module, tree in trees.items() for node in tree.body
               if isinstance(node, ast.ClassDef)}  # fmt: skip

    def node_of(key: DefKey) -> ast.AST:
        node: ast.AST = trees[key.module]
        for part in key.qualname.split("."):
            node = next(one for one in node.body if getattr(one, "name", None) == part)  # type: ignore[attr-defined]
        return node

    columns = columnmethods.ColumnMethods(node_of, trees.get, classes, lambda _site: [], trees=trees)
    found: dict[Span, tuple] = {}
    for module, tree in trees.items():
        for cls in tree.body:
            for func in cls.body if isinstance(cls, ast.ClassDef) else []:
                if not isinstance(func, ast.FunctionDef):
                    continue
                annotated = {one.arg: one.annotation.id for one in func.args.args
                             if isinstance(one.annotation, ast.Name)}  # fmt: skip
                for node in ast.walk(func):
                    if isinstance(node, ast.Name) and node.id == "self":
                        found[_span_of(module, node)] = (classes[cls.name],)
                    elif isinstance(node, ast.Name) and annotated.get(node.id) in classes:
                        found[_span_of(module, node)] = (classes[annotated[node.id]],)
    body = columns.body_key(DefKey(Module(corpus, "pandaserver/taskbuffer/JobSpec.py"), "JobSpec.valuesMap"))
    types = B.Types(lambda span: found.get(span, Unknown("not-checked")), columns, frozenset({("valuesMap", body)}))
    runs = [(func, call, module) for module, tree in trees.items() for func in ast.walk(tree)
            if isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef))
            for call, _spelled in sqleval.deferred_calls(func)]  # fmt: skip
    return B.census(trees.items(), runs, _span_of, types)


_INTERACTION = "pandajedi/jedicore/Interaction.py"
_JOBSPEC = "pandaserver/taskbuffer/JobSpec.py"


@pytest.mark.parametrize(
    ("changes", "rewritten"),
    [
        # the pinned sites as the pins hold them: their facts hold, nothing opens but the summed key
        ({}, {"count"}),
        # R1081 C: statusCodeMap bound twice, an item of it stored, or holding a looked-up name -- installSC's
        # receiver is of no type, so every lookup opens
        ({_INTERACTION: ("def installSC", 'statusCodeMap = {"log_it": 2}\n\n\ndef installSC')}, _EVERY),
        ({_INTERACTION: ("def installSC", 'def grow():\n    statusCodeMap["x"] = 3\n\n\ndef installSC')}, _EVERY),
        ({_INTERACTION: ('"SC_FAILED": 1', '"SC_FAILED": 1, "put_function": 2')}, _EVERY),
        # ... a changed pinned statement is no pinned site
        ({_INTERACTION: ("setattr(cls, sc, val)", "setattr(cls, sc.upper(), val)")}, _EVERY),
        # R1081 C: _attributes rebound in a class below, holding valuesMap, or stored
        ({_JOBSPEC: ("        return ret\n", '        return ret\n\n\nclass PickleJobSpec(JobSpec):\n'
                                              '    _attributes = ("valuesMap",)\n')}, {"one", "count"}),
        ({_JOBSPEC: ('("PandaID", "jobStatus")', '("PandaID", "valuesMap")')}, {"one", "count"}),
        ({_JOBSPEC: ("        return ret\n", "        return ret\n\n    def reset(self):\n"
                                              "        self._attributes = ()\n")}, {"one", "count"}),
        # R1082 1: statusCodeMap reached otherwise than by the pinned loop's .items() -- an alias, a call handed it,
        # an import of it, a string naming it
        ({_INTERACTION: ("def installSC", 'def alias():\n    m = statusCodeMap\n    m["valuesMap"] = 1\n\n\n'
                                          "def installSC")}, _EVERY),
        ({_INTERACTION: ("def installSC", 'def grow():\n    dict.update(statusCodeMap, {"valuesMap": 1})\n\n\n'
                                          "def installSC")}, _EVERY),
        ({_INTERACTION: ("def installSC", 'def f(d):\n    d["valuesMap"] = 1\n\n\ndef g():\n    f(statusCodeMap)\n'
                                          "\n\ndef installSC")}, _EVERY),
        ({"pkg/m.py": ("class Mod:", "from pandajedi.jedicore.Interaction import statusCodeMap\n\n\nclass Mod:")},
         _EVERY),
        ({_INTERACTION: ("def installSC", 'def peek():\n    return globals()["statusCodeMap"]\n\n\ndef installSC')},
         _EVERY),
        # R1082 2: _attributes a list literal: an alias may change it
        ({_JOBSPEC: ('("PandaID", "jobStatus")', '["PandaID", "jobStatus"]')}, {"one", "count"}),
        # R1082 3: a string naming a looked-up name: a lookup by a computed name may use it
        ({"pkg/m.py": ("class Mod:", 'KEY = "valuesMap"\n\n\nclass Mod:')}, {"one", "count"}),
        ({"pkg/m.py": ("class Mod:", 'NAME = "log_it"\n\n\nclass Mod:')}, _EVERY),
    ],
)
def test_a_pinned_site_holds_only_while_its_facts_do(changes, rewritten):
    assert _opened(_pinned_census(changes)) == rewritten


def test_the_suffix_guard_s_fact_is_the_looked_up_name_ending_with_none_of_its_suffixes():
    tree = ast.parse(_PINNED_PROXY)
    loop = next(node for node in ast.walk(tree) if isinstance(node, ast.For))
    pin = next(one for one in bulkpins.PINNED_SITES if one.kind == bulkpins.SUFFIX_GUARD)
    assert bulkpins.statement_hash(loop) == pin.statement  # the fixture's statement is the pinned one
    pins = bulkpins.Pins([], lambda span: None, _span_of, None)
    site = SimpleNamespace(owner=None)
    assert pins._facts(pin, loop, site, "valuesMap", frozenset()) is None  # type: ignore[arg-type]
    assert pins._facts(pin, loop, site, "logSWAP", frozenset()) == "logSWAP ends with a suffix"  # type: ignore


def test_without_types_no_forward_or_spread_is_listed_and_every_key_opens():
    found = _census(_BULK, typed=False)
    assert _opened(found) == _EVERY
    assert "a forward by position" not in found.listed
    assert "the spread into the put function's call" not in found.listed


def test_the_put_calls_are_counted_by_form_and_one_by_position_from_no_origin_opens_every_put():
    found = _census(_BULK)
    assert found.handed == {"*args / ** from the origin, its dict entry naming it": 1, "a forward by position": 1}
    # a put function handed a dict by position at the mapping's index, from no origin: (c), every put opened
    other = _BULK.replace("    def log_it(", "    def other(self, job, stored):\n"
                                            "        self.put_function(job, False, stored)\n\n    def log_it(")
    opened = _census(other)
    assert len(opened.opened) == 4 and all("by position at pkg/m.py:" in why for why in opened.opened.values())
    assert opened.handed["by position"] == 1


def test_a_sql_vars_item_stored_by_a_form_not_read_as_a_put_is_a_stop_line():
    source = _BULK.replace('extracted_sqls["one"] = {"sql": sql_one, "vars": [job.valuesMap()]}',
                           'extracted_sqls[job.key] = {"sql": sql_one, "vars": [job.valuesMap()]}')
    found = _census(source)
    line = _line(source, "extracted_sqls[job.key] = ")
    assert "one" not in _by_key(found)  # a computed key: deferred_calls reads no put there
    assert found.stops == [f"(d) a {{sql, vars}} item stored by a form not read as a put at pkg/m.py:{line} "
                           "(put_function)"]  # fmt: skip


def _write(site: SiteKey, table: str | None) -> W.Write:
    key = K.StatementKey(site, "0" * 32)
    tables = K.TableKey(table) if table is not None else None
    return W.Write(site, DefKey(_M, "Mod.put_function"), None, None, "insert", W.WriteValue("runtime", bind=":a"),
                   None, None, None, False,
                   (), tables, statement=key, persisted_open=())  # fmt: skip


def test_a_tied_put_s_writes_run_at_the_run_and_an_opened_put_gains_a_tableless_open_write():
    found = _census(_BULK)
    puts = _by_key(found)
    tied, hole = _write(puts["one"].site, "t_one"), _write(puts["row"].site, None)  # a text with a table hole (R767)
    out = B.with_runs_at([tied, hole], found)
    assert [one.runs_at for one in out] == [found.runs_at[puts["one"].site]] * 2
    assert [one.many for one in out] == [False, False]  # many stays the put's own rows (R1068)
    assert W.on_tables(out[1], {"t_row"}) is None  # (b): the tableless rule, every table (R767, R1067 3)
    assert "runs_at" in W.write_json(out[0]) and "runs_at" not in W.write_json(tied)
    opened = _census(_BULK.replace('sql_key_list = ["one", "row", "count", "log"]', "sql_key_list = list(keys())"))
    more = B.with_runs_at([_write(puts["one"].site, "t_one")], opened)
    assert len(more) == 2 and more[1].table is None and more[1].role == "open" and more[1].runs_at is None
    assert W.on_tables(more[1], {"t_one"}) is None  # it opens every table


def test_a_rewritten_put_s_setfrom_stops_and_the_immediate_sibling_s_does_not():
    found = _census(_BULK)
    put = _by_key(found)["count"]
    sibling_line = _line(_BULK, 'self.cur.execute("UPDATE t_count SET n=n+:n", var_map)')
    owner = "pkg/m.py::Mod.put_function"
    bulk = SimpleNamespace(owner=owner, statement=put.line, text="n+:n", stops=[])
    clock = SimpleNamespace(owner=owner, statement=put.line, text="CURRENT_DATE", stops=[])  # no bind: nothing taken
    immediate = SimpleNamespace(owner=owner, statement=sibling_line, text="n+:n", stops=[])
    other = SimpleNamespace(owner=owner, statement=_by_key(found)["one"].line, text=":a", stops=[])
    assert B.with_rewrite_stops([bulk, clock, immediate, other], found) == 1
    assert clock.stops == []
    rewrite = _line(_BULK, 'combined["count"]["vars"][sql] = []')
    assert bulk.stops == [KeyStop(kind="value", what=B.REWRITTEN, at=[f"runner:{rewrite}"])]
    assert bulk.stops[0].said() == f"it is rewritten before the run at runner:{rewrite}"
    assert immediate.stops == [] and other.stops == []  # the control: no_late_bulk_exec's own run keeps its source
    assert B.with_rewrite_stops([bulk], found) == 0 and len(bulk.stops) == 1  # once
    assert B.with_rewrite_stops([bulk], None) == 0


def test_a_deferred_statement_and_a_run_s_deferred_keys_round_trip():
    found = _census(_BULK)
    put = _by_key(found)["one"]
    text = "INSERT INTO t_one (a) VALUES (:a)"
    statement = read_statement(K.StatementKey(put.site, K.digest(text)), text, (), lambda _column: None)
    assert "deferred" not in statement_json(statement)  # additive: a statement run where it is writes none
    (marked,) = B.with_deferred([statement], found)
    assert marked.deferred == Deferred("extracted_sqls", "one")
    assert statement_from_json(statement_json(marked)) == marked
    from bamboo.codemap.panda import sqlruns

    (run_site,) = found.runs_deferred
    run = sqlruns.StatementRun(run_site, [], {}, False, "rendered incomplete")
    assert "runs_deferred" not in sqlruns.run_json(run)
    assert B.with_runs_deferred([run], found) == 1
    back = sqlruns.run_from_json(sqlruns.run_json(run))
    assert back.runs_deferred == ("one", "row", "count", "log")


def test_an_opened_put_s_statement_is_deferred_and_its_writes_have_no_runs_at():
    # R1085 2: a put the census cannot tie is still a deferred store -- its run not read, never an immediate run
    found = _census(_BULK.replace('sql_key_list = ["one", "row", "count", "log"]', "sql_key_list = list(keys())"))
    assert len(found.opened) == 4 and found.runs_at == {}
    assert {site: found.deferred.get(site) for site in found.opened} == {
        put.site: ("extracted_sqls", put.key) for put in found.puts}
    text = "INSERT INTO t_one (a) VALUES (:a)"
    put = _by_key(found)["one"]
    statement = read_statement(K.StatementKey(put.site, K.digest(text)), text, (), lambda _column: None)
    (marked,) = B.with_deferred([statement], found)
    assert marked.deferred == Deferred("extracted_sqls", "one")
    (write,) = B.with_runs_at([_write(put.site, "t_one")], found)[:1]
    assert write.runs_at is None
