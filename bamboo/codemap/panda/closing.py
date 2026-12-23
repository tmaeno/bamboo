"""PanDA's closing rules (design p216 5.2): where a call is PanDA's database, the closure goes no further.

The plugin's database reading (``plugin._DatabaseLeaves``) says which calls are the database and under which
assumption; this module registers those assumptions in the one registry (:mod:`bamboo.codemap.core.closing`) and says
how each site met its assumption -- the record's ``closed.rule``:

- a call on the driver: ``class-declared:<cls>`` where the call lands at a driver class's method, else
  ``name:<name>``, the cursor or connection name it is made on (a name-based close, counted, removed at step 8);
- a call of a statement runner: ``panda:sql-runner:<method>``.
"""

from __future__ import annotations

import ast
from typing import Any, Optional

from bamboo.codemap.core import callfacts, closing

DRIVER_TALKS_ONLY_TO_DB = closing.register(
    "driver_talks_only_to_db", closing.ASSUMPTION, "a call on a cursor or a connection goes only to the database"
).name
RUNNER_RUNS_ONLY_SQL = closing.register(
    "runner_runs_only_sql",
    closing.ASSUMPTION,
    "a call that runs an SQL statement runs that statement; besides, it may take a connection, begin, commit or roll "
    "back a transaction and write to the log, and it writes no other row and changes no object of a class of the "
    "corpus -- read in the body of each runner of the corpus, assumed of the driver's own execute and executemany",
).name
RUNNER_RUNS_CALLERS_SQL = closing.register(
    "runner_runs_callers_sql",
    closing.ASSUMPTION,
    "a runner handing on the statement its function was handed runs its callers' statement",
).name
RUNNER_RUNS_CALLEES_SQL = closing.register(
    "runner_runs_callees_sql",
    closing.ASSUMPTION,
    "a runner running the statements its function's callees put into a container it handed them runs those "
    "statements, read where the callees put them (objects.attach)",
).name
SELECT_READS_ONLY = closing.register(
    "select_reads_only", closing.ASSUMPTION, "a statement whose every text begins SELECT writes nothing"
).name

#: Every rule saying a call is PanDA's database: the lines of the calls one closed are ``ReachNode.database``.
DATABASE = (DRIVER_TALKS_ONLY_TO_DB, RUNNER_RUNS_ONLY_SQL, RUNNER_RUNS_CALLERS_SQL, RUNNER_RUNS_CALLEES_SQL,
            SELECT_READS_ONLY)  # fmt: skip

_DRIVER_NAMES = callfacts.CURSOR_NAMES | callfacts.CONNECTION_NAMES


def _driver_name(call: ast.Call) -> Optional[str]:
    """The cursor or connection name *call* is made on, as the plugin's ``_on_driver`` finds it."""
    root = call.func.value if isinstance(call.func, ast.Attribute) else None
    while isinstance(root, (ast.Attribute, ast.Subscript, ast.Call)):
        if (
            isinstance(root, ast.Attribute)
            and root.attr in _DRIVER_NAMES
            and isinstance(root.value, ast.Name)
            and root.value.id in ("self", "cls")
        ):
            return root.attr
        root = root.func if isinstance(root, ast.Call) else root.value
    if isinstance(root, ast.Name) and root.id in _DRIVER_NAMES:
        return root.id
    return None


def database_rule(call: ast.Call, placed: Any, said: str, receiver: tuple[str, ...] = ()) -> Optional[str]:
    """How the database call *call*, placed *placed*, met the assumption *said*: a driver's call by the driver classes
    mypy gives its receiver (*receiver*, the classes' names; design step 6a D4 -- mypy has no definition of a
    connection's forwarded methods, so not the callee's); a call with no receiver building a driver's wrapper
    (``WrappedCursor(self.conn)``, OraDBProxy.py:175 on pin s) by the class it builds, as before 6a (tmaeno
    2026-12-07, Q4); else by the name it is held under; ``None`` where none names it."""
    if said == DRIVER_TALKS_ONLY_TO_DB:
        drivers = sorted(name for name in receiver if name in callfacts.DRIVER_CLASSES)
        if not drivers and placed is not None and getattr(placed, "built", False):
            drivers = sorted(
                {
                    target.cls.name
                    for target in placed.targets
                    if target.cls is not None and target.cls.name in callfacts.DRIVER_CLASSES
                }
            )
        if drivers:
            return f"class-declared:{'|'.join(drivers)}"
        name = _driver_name(call)
        return f"name:{name}" if name is not None else None
    method = call.func.attr if isinstance(call.func, ast.Attribute) else "?"
    return f"panda:sql-runner:{method}"
