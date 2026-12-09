"""The database's runner names at read time (bamboo.codemap.panda.view.runner_names): the names runs_fed_by takes
as its runners, read over a reader's own trees as the build reads them (sql.runners)."""

import textwrap

import bamboo.codemap.panda  # noqa: F401  -- sets the SQL dialect, as the build does
from bamboo.codemap.core.corpus import read_modules
from bamboo.codemap.core.keys import Module
from bamboo.codemap.panda.view import runner_names
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")

_RUNNERS = """\
class Proxy:
    def getClobObj(self, sql, var_map):
        self.cur.execute(sql, var_map)
        return self.cur.fetchall()

    def querySQLS(self, sql, var_map):
        return self.getClobObj(sql, var_map)

    def own(self, var_map):
        self.cur.execute("SELECT 1 FROM dual", var_map)

    def reader(self, task_id):
        return self.querySQLS("SELECT 1 FROM t WHERE id=:id", {":id": task_id})
"""


def test_a_function_running_its_parameter_is_a_runner_to_a_fixed_point():
    index = read_modules([(M, textwrap.dedent(_RUNNERS).encode())])
    names = runner_names(index)
    # The cursor's own, a function running its parameter, and one handing its parameter to such a function.
    assert {"execute", "executemany", "getClobObj", "querySQLS"} <= names
    # A function running a statement of its own text, or calling a runner with a statement it writes, runs no
    # parameter: it is no runner by name.
    assert not {"own", "reader"} & names
