"""The names a computed column may have (panda/columnnames.py; M3 row 3, plan_row3 d1, the auditor's R1642): each source
a name comes by on the pins, and the places the answer must open rather than claim every name."""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path
from typing import Any

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.panda import columnnames as C
from tests.codemap_roots import fixture_roots

_HEAD = '''\
import outside

cur = outside.cursor()
'''


def _read(tmp_path: Path, source: str) -> tuple[Any, dict[str, C.Names]]:
    """The names each ``use(<text>)`` of *source* may be handed, by the function it is in."""
    root = tmp_path / "cpkg"
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    text = _HEAD + "def use(text):\n    cur.execute(text)\n\n\n" + textwrap.dedent(source)
    (root / "m.py").write_text(text)
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"cpkg": root}), {}))
    flow = FlowView(calls.index)
    sites = view.Sites(Builder(calls, calls.index).build(), calls.index, unheld={})
    reader = C.ColumnNames(flow, sites.calls_from, sites.callers_of)
    found: dict[str, C.Names] = {}
    for tree in calls.index.trees.values():
        for func in ast.walk(tree):
            if not isinstance(func, ast.FunctionDef):
                continue
            for one in ast.walk(func):
                if isinstance(one, ast.Call) and isinstance(one.func, ast.Name) and one.func.id == "use":
                    got = reader.names(one.args[0])
                    found[func.name] = found[func.name] | got if func.name in found else got
    return reader, found


def _names(tmp_path: Path, source: str, func: str = "run") -> tuple[list[str], bool]:
    got = _read(tmp_path, source)[1][func]
    return sorted(got.names), got.closed


def test_a_text_is_its_constants_its_assignments_and_its_joined_parts(tmp_path: Path) -> None:
    assert _names(tmp_path, '''\
        def run(flag):
            name = "a" if flag else "b"
            use(f"merge{name}" + "X")
        ''') == (["mergeaX", "mergebX"], True)  # fmt: skip


@pytest.mark.parametrize("text", ['f"{name!r}"', 'f"{name:>5}"', "name.lower()", "name % 1", "[name][0]"])
def test_a_text_changed_on_the_way_is_not_read(tmp_path: Path, text: str) -> None:
    assert _names(tmp_path, f'''\
        def run():
            name = "a"
            use({text})
        ''')[1] is False  # fmt: skip


def test_a_local_dict_s_keys_are_every_key_stored_in_the_function(tmp_path: Path) -> None:
    """update_job's param: a display, stores by a literal key and by a loop over a table of tuples, and two methods."""
    assert _names(tmp_path, '''\
        def run(value, other):
            param = {"first": 1}
            fields = [("one", value, int), ("two", other, str)]
            for key, held, cast in fields:
                if held is not None:
                    param[key] = cast(held)
            for key in ("three",):
                if key in param and param[key] > 1:
                    param[key] = 1
            param["late"] = None
            param.setdefault("set", 0)
            param.update({"up": 2})
            del param["first"]
            for key in sorted(param):
                use(key)
        ''') == (["first", "late", "one", "set", "three", "two", "up"], True)  # fmt: skip


@pytest.mark.parametrize("line", [
    "self.kept = param", "outside.fill(param)", "param |= other", "fill = param.update", "param.update(other)",
    "param[other] = 1", "box = [param]", "second = param or {}", "param = outside.made()", "use(lambda: param)",
    "param.__setitem__('x', 1)", "outside.run(**param)",
])  # fmt: skip
def test_a_use_not_on_the_list_opens_the_answer(tmp_path: Path, line: str) -> None:
    names, closed = _names(tmp_path, f'''\
        class A:
            def run(self, other):
                param = {{"a": 1}}
                {line}
                for key in param:
                    use(key)
        ''')  # fmt: skip
    assert not closed and "a" in names


def test_a_second_name_and_a_callee_put_keys_in_too(tmp_path: Path) -> None:
    assert _names(tmp_path, '''\
        def fill(held, unused):
            held["callee"] = 1
            for one in held:
                print(one)


        def run():
            param = {}
            again = param
            again["alias"] = 1
            fill(param, 2)
            fill(unused=1, held=param)
            for key, value in param.items():
                use(key)
        ''') == (["alias", "callee"], True)  # fmt: skip


def test_a_callee_giving_back_what_it_was_handed_gives_a_second_name(tmp_path: Path) -> None:
    source = '''\
        def fill(held):
            held["callee"] = 1
            return {given}


        def run():
            param = {{}}
            {line}
            for key in param:
                use(key)
        '''
    for at, given, line, want in (
        ("a", "held", "again = fill(param); again['late'] = 1", (["callee", "late"], True)),
        ("b", "held", "fill(param)", (["callee"], True)),
        ("c", "(1, held)", "fill(param)", (["callee"], True)),
        ("d", "(1, held)", "pair = fill(param); pair[1]['late'] = 1", (["callee"], False)),
        ("e", "held", "outside.keep(fill(param))", (["callee"], False)),
    ):
        assert _names(tmp_path / at, source.format(given=given, line=line)) == want, line


def test_a_function_inside_giving_the_dict_away_opens(tmp_path: Path) -> None:
    assert _names(tmp_path, '''\
        def run():
            param = {"a": 1}

            def give():
                return param

            give()["b"] = 2
            for key in param:
                use(key)
        ''')[1] is False  # fmt: skip


def test_a_dict_a_call_returns_at_its_place_in_a_tuple(tmp_path: Path) -> None:
    """setScoutJobData_JEDI: the keys of getScoutJobData_JEDI's second value, the skipped one out."""
    assert _names(tmp_path, '''\
        def data(flag):
            found = {}
            if not flag:
                return False, found, None
            found["ram"] = 1
            found["newNG"] = 2
            return True, found, {"not": "this"}


        def run(flag):
            ok, scout, extra = data(flag)
            scout["own"] = 1
            for key, value in scout.items():
                if key in ["newNG"]:
                    continue
                use(key)
        ''') == (["own", "ram"], True)  # fmt: skip


@pytest.mark.parametrize("body", [
    'yield "a"', "return outside.made()", "return None, {}", 'return {"a": 1}, *outside.more()',
])  # fmt: skip
def test_a_return_of_another_shape_opens(tmp_path: Path, body: str) -> None:
    assert _names(tmp_path, f'''\
        def data():
            {body}


        class Made:
            def __init__(self):
                pass


        def run():
            for key in data():
                use(key)
            for key in Made():
                use(key)
        ''')[1] is False  # fmt: skip


def test_a_decorated_function_s_returns_are_not_what_its_call_gives(tmp_path: Path) -> None:
    source = '''\
        class Reader:
            @{decorator}
            def data(one):
                return {{"a": 1}}


        def run():
            for key in Reader.data(1):
                use(key)
        '''
    assert _names(tmp_path / "a", source.format(decorator="outside.other"))[1] is False
    assert _names(tmp_path / "b", source.format(decorator="staticmethod")) == (["a"], True)


def test_an_object_made_of_a_class_is_not_a_container_read(tmp_path: Path) -> None:
    assert _names(tmp_path, '''\
        class Made(dict):
            def __init__(self):
                self["a"] = 1


        def run():
            for key in Made():
                use(key)
        ''')[1] is False  # fmt: skip


def test_the_values_of_a_dict_of_dicts(tmp_path: Path) -> None:
    """propagateResultToJEDI's counts, by dataset: a display stored, a key counted up, a value under a second name."""
    source = '''\
        def run(ids, stop):
            counts = {{}}
            for one in ids:
                if one not in counts:
                    counts[one] = {{"used": 0, "failed": 0}}
                counts[one]["more"] = 1
                counts[one]["used"] += 1
            for one in sorted(counts):
                held = counts[one]
                held["second"] = 1
                {line}
                for key in held:
                    use(key)
        '''
    assert _names(tmp_path / "a", source.format(line="pass")) == (["failed", "more", "second", "used"], True)
    for at, line in (("b", "outside.fill(held)"), ("c", "stop.kept = counts[one]"),
                     ("d", "for x in counts.values(): x[stop] = 1")):  # fmt: skip
        assert _names(tmp_path / at, source.format(line=line))[1] is False, line


def test_a_list_s_elements_and_a_store_by_its_index(tmp_path: Path) -> None:
    source = '''\
        def run(value):
            names = ["a"]
            names.append("b")
            {line}
            for one in names:
                use(one)
        '''
    assert _names(tmp_path / "a", source.format(line="names.extend(('c',))")) == (["a", "b", "c"], True)
    # a list stored into by an index: the element is the value, not the index
    assert _names(tmp_path / "b", source.format(line="names[0] = value"))[1] is False
    assert _names(tmp_path / "c", source.format(line="names += [value]"))[1] is False


def test_the_elements_of_a_list_of_dicts_a_loop_hands_on(tmp_path: Path) -> None:
    assert _names(tmp_path, '''\
        def run(name):
            rows = [{"a": 1}]
            for row in rows:
                row[name] = 1
            for key in rows[0]:
                use(key)
        ''')[1] is False  # fmt: skip


def test_a_parameter_is_what_every_caller_hands_or_its_default(tmp_path: Path) -> None:
    assert _names(tmp_path, '''\
        def run(name, lock=None):
            use(name)
            if lock is not None:
                use(lock)


        def one():
            run("a", lock="throttledTime")


        def two():
            run(name="b")
        ''') == (["None", "a", "b", "throttledTime"], True)  # fmt: skip


def test_a_parameter_whose_callers_are_not_every_one_stays_open(tmp_path: Path) -> None:
    """R1642 4: no caller at all, a spread no expression spells, and a function handed on as a value."""
    for at, more in (("a", ""), ("b", "def one(given):\n    run(*given)\n"),
                     ("c", "def one():\n    run('a')\n    outside.later(run)\n")):  # fmt: skip
        names, closed = _names(tmp_path / at, "def run(name):\n    use(name)\n\n\n" + more)
        assert not closed, more


def test_a_test_on_the_same_binding_narrows_even_what_a_request_hands(tmp_path: Path) -> None:
    """change_attribute: the name comes from outside, and only the listed ones pass the test above the call."""
    assert _names(tmp_path, '''\
        def run(name):
            valid = ["ram", "cpu"]
            if name not in valid:
                return None
            use(name)
        ''') == (["cpu", "ram"], True)  # fmt: skip


def test_a_rebinding_between_the_test_and_the_use_does_not_narrow(tmp_path: Path) -> None:
    """R1642 2: another value reaches the use -- bound after the test, bound on one way, or by the loop's next turn."""
    after = '''\
        def run(name, other):
            if name not in ["ram"]:
                return None
            name = other
            use(name)
        '''
    one_way = '''\
        def run(name, other):
            if name not in ["ram"]:
                return None
            if other:
                name = other
            use(name)
        '''
    next_turn = '''\
        def run(rows, name):
            for row in rows:
                if name not in ["ram"]:
                    return None
                name = outside.name(row)
                use(name)
        '''
    for at, source in (("a", after), ("b", one_way), ("c", next_turn)):
        assert _names(tmp_path / at, source)[1] is False, source
    # a list that may hold more than it names takes nothing out, and a test of another name says nothing
    taken = '''\
        def run(more, other):
            skip = ["a"]
            if more:
                skip.append("b")
            for name in ("a", "b", "c"):
                if name in skip:
                    continue
                if other in ["c"]:
                    continue
                use(name)
        '''
    assert _names(tmp_path / "d", taken) == (["a", "b", "c"], True)


def test_a_name_another_scope_rebinds_is_open(tmp_path: Path) -> None:
    assert _names(tmp_path, '''\
        def run(other):
            param = {"a": 1}

            def swap():
                nonlocal param
                param = other

            swap()
            for key in param:
                use(key)
        ''')[1] is False  # fmt: skip


def test_two_functions_filling_one_dict_in_a_round_end(tmp_path: Path) -> None:
    assert _names(tmp_path, '''\
        def left(held, deep):
            held["left"] = 1
            if deep:
                right(held, deep - 1)


        def right(held, deep):
            held["right"] = 1
            if deep:
                left(held, deep - 1)


        def run():
            param = {}
            left(param, 3)
            for key in param:
                use(key)
        ''') == (["left", "right"], True)  # fmt: skip


_PIN = '''\
class Proxy:
    def update(self, job_id, param):
        sql = "UPDATE ATLAS_PANDA.jobsActive4 SET jobStatus=:jobStatus"
        var_map = {":PandaID": job_id, ":jobStatus": "running"}
        for key in list(param):
            if key in ["skipped"]:
                continue
            sql += f",{key}=:{key}"
            var_map[f":{key}"] = param[key]
        sql += " WHERE PandaID=:PandaID"
        self.cur.execute(sql, var_map)

    def change(self, job_id, name, value):
        sql = "UPDATE ATLAS_PANDA.jobsActive4 SET {0}=:{0} WHERE PandaID=:PandaID".format(name)
        self.cur.execute(sql, {":PandaID": job_id, f":{name}": value})


def beat(proxy: Proxy, job_id, late):
    param = {"startTime": 1, "skipped": 2}
    if late:
        param["endTime"] = 3
    proxy.update(job_id, param)
    proxy.change(job_id, "attemptNr", 1)
'''


@pytest.fixture(scope="module")
def written(tmp_path_factory: pytest.TempPathFactory) -> dict[str, list[dict[str, Any]]]:
    """The SQL Writes the plugin gives a small pin, by function."""
    from bamboo.codemap.panda.plugin import PandaCodeMapPlugin
    from tests.codemap_roots import write_pin_pyproject

    root = tmp_path_factory.mktemp("pin")
    (root / "pandaserver").mkdir()
    (root / "pandaserver" / "__init__.py").write_text("")
    for name, more in (("m", ""), ("late", "\n\ndef other(proxy: Proxy, given):\n    proxy.change(1, given, 2)\n")):
        (root / "pandaserver" / f"{name}.py").write_text(_PIN + more)
    write_pin_pyproject(root)
    plugin = PandaCodeMapPlugin()
    plugin.prepare(root)
    found: dict[str, list[dict[str, Any]]] = {}
    for one in plugin.run().writes:
        if "statement" in one:
            at = one["scope"]
            found.setdefault(f"{at['module']['path'].rsplit('/', 1)[-1]}:{at['qualname']}", []).append(one)
    return found


def _columns(writes: list[dict[str, Any]]) -> dict[str, tuple[bool, str]]:
    return {one["columns"][0]["column"] if one["columns"] else "?": (one.get("if_changed", False), one.get("role", ""))
            for one in writes}  # fmt: skip


def test_a_computed_set_writes_the_columns_its_names_may_be(written: dict[str, list[dict[str, Any]]]) -> None:
    """updateJobStatus's shape through the build: the callers' keys, the skipped one out, each a may-write."""
    assert _columns(written["m.py:Proxy.update"]) == {
        "jobstatus": (False, ""), "starttime": (True, ""), "endtime": (True, "")}  # fmt: skip
    assert {one["value"]["kind"] for one in written["m.py:Proxy.update"] if one.get("if_changed")} == {"runtime"}
    assert _columns(written["m.py:Proxy.change"]) == {"attemptnr": (True, "")}


def test_a_computed_set_open_at_a_caller_keeps_the_open_write_beside_its_names(
    written: dict[str, list[dict[str, Any]]],
) -> None:
    assert _columns(written["late.py:Proxy.change"]) == {"attemptnr": (True, ""), "?": (False, "open")}


def test_a_name_the_table_has_no_column_for_is_no_write(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from bamboo.codemap.panda.sqlwrites import SqlWriteBuilder
    from bamboo.codemap.sql.keys import TableKey

    builder = SqlWriteBuilder(None, {}, [], set(), lambda table: frozenset({"ram", "cpu"} if table == "known" else ()))
    read = C.Names(frozenset({"ram", "Cpu", "mergenewNG"}))
    builder.columns = SimpleNamespace(of_statement=lambda statement: read)  # type: ignore[assignment]
    statement: Any = None
    named, closed = builder._computed(statement, TableKey("known"))
    assert [one.column for one in named] == ["cpu", "ram"] and closed
    assert [one.column for one in builder._computed(statement, TableKey("outside"))[0]] == ["cpu", "mergenewng", "ram"]
    assert builder._computed(statement, None) == ([], False)  # no table read: any, so nothing is named
