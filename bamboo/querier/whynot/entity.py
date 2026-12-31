"""The two entities a question is asked of, and the tables read by something else than their ids: the only names of
PanDA's tables and columns in this package."""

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


class Link(NamedTuple):
    """How the rows of a table that names neither entity by its usual id are read: where *column* holds the id of the
    entity *id_of*, or any status of a task, or what the rows read before hold in *of* (``(table, column)``).
    """

    column: str
    id_of: str = ""
    statuses: bool = False
    of: tuple[tuple[str, str], ...] = ()


LINKED = {
    "workflow_steps": Link("target_id", id_of="task"),
    "data_carousel_relations": Link("task_id", id_of="task"),
    "jedi_aux_status_mintaskid": Link("status", statuses=True),
    "jedi_work_queue": Link("queue_id", of=(("jedi_tasks", "workqueue_id"),)),
    "schedconfig_json": Link(
        "panda_queue", of=tuple((t, "computingsite") for t in JOB.tables)
    ),
    "datasets": Link("name", of=(("jobsdefined4", "dispatchdblock"),)),
}
#: Columns that hold a number as a text.
AS_TEXT = frozenset({("workflow_steps", "target_id")})
#: Tables that are never read: they hold people's names.
NEVER_READ = frozenset({"users"})
#: What tells that the entity's own row was changed between two readings.
CHANGES = ("modificationtime", "lockedby")
