"""The two entities a question is asked of: the only names of PanDA's tables and columns in this package."""

from __future__ import annotations

from typing import NamedTuple


class Entity(NamedTuple):
    name: str
    status: str  #: the status attribute, as the map writes it
    tables: tuple[str, ...]  #: where its own row stands
    column: str  #: the status column
    ids: frozenset[str]  #: the columns that hold its own id


TASK = Entity(
    "task",
    "JediTaskSpec.status",
    ("jedi_tasks",),
    "status",
    frozenset({"jeditaskid", "taskid", "comm_task"}),
)
JOB = Entity(
    "job",
    "JobSpec.jobStatus",
    ("jobsactive4", "jobsdefined4", "jobswaiting4", "jobsarchived4"),
    "jobstatus",
    frozenset({"pandaid"}),
)
ENTITIES = {e.name: e for e in (TASK, JOB)}
