"""The deployment premises the dump's stamp records (spec 1.5 / 11.1 / 11.3, M1 step 4b; design_m1.md 1.3 and 4; the
auditor's R447 / R452 / R553 / R556, the querier's c4eefbd1): the harness's log-file table as a pinned build input --
per (file, group) its state, counts, lag and the date taken -- and the database's dialect with its premise, read by
:func:`deployment_of` and the views on it, never by the raw field.

A row's state is one of :data:`STATES`; a file with no row is unknown, never "not listed".  The table's own wording
(``how_known``, ``caveat``) is not copied: the fields' meanings are the spec's (UTC times; ``newest_lag_s`` the date
taken minus the newest mtime of the file among the listing machines, in seconds, negative by design where the file was
written after the ask, null where not listed; ``date_taken`` when the harness asked).  Without the build input the
fragment holds no ``deployment`` and every deployment premise is unknown (None)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

from bamboo.codemap.core import store
from bamboo.codemap.core.models import DistributionStamp

#: The deployment premises, by key (closed), each with its one text -- rendered at read time.
SQLPLUS_DB_IS_SERVICE_DB = "sqlplus-db-is-service-db"
PREMISE_TEXTS: dict[str, str] = {
    SQLPLUS_DB_IS_SERVICE_DB: "the database SQL*Plus reaches is the one the services use (the harness's premise, not "
                              "checked)",
}  # fmt: skip
#: What the table is, as the stamp names its source.
SOURCE_KIND = "harness log-file table"
LISTED_NONEMPTY, LISTED_EMPTY, NOT_LISTED = "listed-nonempty", "listed-empty", "not-listed"
STATES = (LISTED_NONEMPTY, LISTED_EMPTY, NOT_LISTED)


@dataclass(frozen=True)
class DeployRow:
    """One (file, group) of the table, read off ONE answer: the group's latest successful log-API list answer that
    asked the file's name, asked at *date_taken* (the harness's definition, its 9705add9 via the querier's 18fbd010;
    spec 11.1 v0.44.9).  *listing*: the group's machines in that answer whose part is done and not truncated and that
    list the file under its exact name (a machine listing only rotated, dated copies is not counted); *nonempty*: of
    those, the ones whose listed entry has size > 0.  The group's machines are those the log API named in that answer
    (9 in each group in every answer 2026-10-14 .. 12-04).  The row does not carry how many machines were usable, so
    where one did not answer, not-listed is weaker.  *newest_lag_s*: *date_taken* minus the newest mtime of the file
    among the listing machines, in seconds (null exactly where not listed; negative where written after the ask).
    The *state* agrees with the counts."""

    file: str
    group: str
    state: str
    listing: int
    nonempty: int
    newest_lag_s: Optional[float]
    date_taken: str

    def __post_init__(self) -> None:
        if any(isinstance(one, bool) or not isinstance(one, int) for one in (self.listing, self.nonempty)):
            raise ValueError(f"{self.file} / {self.group}: listing and nonempty are counts (ints, not bools)")
        if not 0 <= self.nonempty <= self.listing:
            raise ValueError(f"{self.file} / {self.group}: nonempty {self.nonempty} is not within 0..listing "
                             f"{self.listing}")  # fmt: skip
        if self.state not in STATES:
            raise ValueError(f"{self.file} / {self.group}: state {self.state!r} is none of {STATES}")
        agrees = {LISTED_NONEMPTY: self.nonempty > 0,
                  LISTED_EMPTY: self.listing > 0 and self.nonempty == 0,
                  NOT_LISTED: self.listing == 0}[self.state]  # fmt: skip
        if not agrees:
            raise ValueError(f"{self.file} / {self.group}: state {self.state} disagrees with listing {self.listing}, "
                             f"nonempty {self.nonempty}")  # fmt: skip
        if (self.newest_lag_s is None) != (self.state == NOT_LISTED):
            raise ValueError(f"{self.file} / {self.group}: newest_lag_s is null exactly where the file is not listed")


@dataclass(frozen=True)
class Dialect:
    """The database's dialect as taken, with the premise (:data:`PREMISE_TEXTS`) it rests on."""

    name: str
    date_taken: str
    premise: str

    def __post_init__(self) -> None:
        if self.premise not in PREMISE_TEXTS:
            raise ValueError(f"dialect premise {self.premise!r} is none of {tuple(PREMISE_TEXTS)}")


@dataclass(frozen=True)
class DeploymentStamp:
    """The table as the stamp copies it: its *path* (the file's name alone: a path under a home directory names a
    person, and the *sha256* pins the input), *taken_by* (a role), *answers* ({from, to, count}: the log API's list
    answers read to pick each row's latest), the *source_kind*, the *rows* and the *dialect*."""

    path: str
    sha256: str
    taken_by: str
    answers: Mapping[str, Any]
    source_kind: str
    rows: tuple[DeployRow, ...]
    dialect: Optional[Dialect] = None

    def __post_init__(self) -> None:
        pairs = [(one.file, one.group) for one in self.rows]
        if len(pairs) != len(set(pairs)):
            raise ValueError("a (file, group) pair is repeated")
        if set(self.answers) != {"from", "to", "count"}:
            raise ValueError(f"answers: fields {sorted(self.answers)}")


def deployment_json(stamp: DeploymentStamp) -> dict[str, Any]:
    """*stamp* as the dump's ``deployment`` holds it."""
    out: dict[str, Any] = {"path": stamp.path, "sha256": stamp.sha256, "taken_by": stamp.taken_by,
                           "answers": dict(stamp.answers), "source_kind": stamp.source_kind,
                           "rows": [{"file": one.file, "group": one.group, "state": one.state, "listing": one.listing,
                                     "nonempty": one.nonempty, "newest_lag_s": one.newest_lag_s,
                                     "date_taken": one.date_taken} for one in stamp.rows]}  # fmt: skip
    if stamp.dialect is not None:
        out["dialect"] = {"name": stamp.dialect.name, "date_taken": stamp.dialect.date_taken,
                          "premise": stamp.dialect.premise}  # fmt: skip
    return out


def deployment_from_json(value: Mapping[str, Any]) -> DeploymentStamp:
    """The :class:`DeploymentStamp` :func:`deployment_json` writes; ValueError on another form."""
    known = {"path", "sha256", "taken_by", "answers", "source_kind", "rows", "dialect"}
    if not set(value) <= known or not known - {"dialect"} <= set(value):
        raise ValueError(f"deployment: fields {sorted(set(value) ^ known)}")
    rows = tuple(DeployRow(**one) for one in value["rows"])
    held = value.get("dialect")
    dialect = Dialect(**held) if held is not None else None
    return DeploymentStamp(value["path"], value["sha256"], value["taken_by"], dict(value["answers"]),
                           value["source_kind"], rows, dialect)  # fmt: skip


def deployment_of(fragment: Any) -> Optional[DeploymentStamp]:
    """The fragment's deployment premises; None where the build had no table (every deployment premise unknown)."""
    store.require_fragment(fragment, "deployment_of")
    held = getattr(fragment, "deployment", None)
    return None if held is None else deployment_from_json(held)


def rows_of(fragment: Any, file: str) -> Optional[list[DeployRow]]:
    """*file*'s rows, one per group the table holds it for: None where no table was recorded; [] where the table has
    no row for it (unknown, never "not listed")."""
    stamp = deployment_of(fragment)
    return None if stamp is None else [one for one in stamp.rows if one.file == file]


def state_of(fragment: Any, file: str, group: str) -> Optional[str]:
    """The state of (*file*, *group*): None where no table was recorded or it holds no such row -- unknown."""
    found = [one.state for one in rows_of(fragment, file) or () if one.group == group]
    return found[0] if found else None


def dialect_of(fragment: Any) -> Optional[Dialect]:
    """The database's dialect with its premise key; None where no table, or no dialect, was recorded."""
    stamp = deployment_of(fragment)
    return None if stamp is None else stamp.dialect


def distribution_of(fragment: Any, distribution: str) -> Optional[DistributionStamp]:
    """The stamp's entry for *distribution* (panda-database's commit with its basis, panda-common's content-matched
    range with its basis); None where the stamp names none."""
    store.require_fragment(fragment, "distribution_of")
    held: list[DistributionStamp] = getattr(fragment, "distributions", None) or []
    return next((one for one in held if one.distribution == distribution), None)
