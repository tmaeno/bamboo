"""The two entities a question is asked of: the only names of PanDA's tables and columns in this package."""

from __future__ import annotations

import re
from typing import NamedTuple


class Entity(NamedTuple):
    name: str
    status: str  #: the status attribute, as the map writes it
    tables: tuple[str, ...]  #: where its own row stands
    column: str  #: the status column
    ids: frozenset[str]  #: the columns that hold its own id
    id: str  #: the attribute of its own id
    id_terms: (
        str  #: the names of the id in a condition of a statement, as an alternation
    )
    old_tables: tuple[str, ...] = ()  #: tables its rows once stood in, still written
    has_rows: str = ""  #: the names of the tables of its rows and its parts' rows

    def has_rows_in(self, table: str) -> bool:
        return bool(self.has_rows and re.match(self.has_rows, table, re.I))


TASK = Entity(
    "task",
    "JediTaskSpec.status",
    ("jedi_tasks",),
    "status",
    frozenset({"jeditaskid", "taskid", "comm_task"}),
    "jediTaskID",
    "jediTaskID|taskid|reqid",
)
JOB = Entity(
    "job",
    "JobSpec.jobStatus",
    ("jobsactive4", "jobsdefined4", "jobswaiting4", "jobsarchived4"),
    "jobstatus",
    frozenset({"pandaid"}),
    "PandaID",
    "PandaID",
    ("jobsarchived",),
    r"(jobs|files?)(active|defined|waiting|archived|table)",
)
ENTITIES = {e.name: e for e in (TASK, JOB)}
