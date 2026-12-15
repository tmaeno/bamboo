"""PanDA's deployment inputs for the stamp (M1 step 4b; design_m1.md section 4; spec 1.5 v0.44; the auditor's R447 /
R452 / R553): the harness's log-file table read and checked as a pinned build input, panda-database's commit as given
at build, and panda-common's commits whose files equal the pin's, from a local clone read with git's read-only
commands.  core.deployment holds the stamp's form and its readers."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Optional

from bamboo.codemap.core import deployment as D
from bamboo.codemap.core.models import DistributionStamp

#: The table's fields, top and per row (format 1; the querier's 8a03546f with the map's changes): an unknown field is
#: refused, so a table of another form never reads as this one.
TABLE_FIELDS = frozenset({"format", "taken_by", "answers", "caveat", "files", "dialect"})
ROW_FIELDS = frozenset({"file", "group", "state", "listing", "nonempty", "newest_lag_s", "date_taken", "how_known"})
DIALECT_FIELDS = frozenset({"name", "date_taken", "how_known", "premise"})


class DeployFactsError(ValueError):
    """The table refused: a form the build does not read."""


def read_table(path: Path) -> D.DeploymentStamp:
    """The harness's log-file table at *path*, checked and copied for the stamp: the rows' facts, the table's file
    name (not its path: a home directory names a person; the sha256 pins it), sha256, taken_by and answers, the
    dialect with the premise key it rests on.  Not copied: ``how_known`` (it names
    record directories by case ids; R452) and ``caveat`` (the fields' meanings are the spec's; R553 (c)).  Refused:
    a format not 1, a field not known, a (file, group) repeated, a state the counts do not bear, a lag null on a listed
    row or a number on a row not listed."""
    raw = Path(path).read_bytes()
    try:
        table = json.loads(raw)
    except json.JSONDecodeError as error:
        raise DeployFactsError(f"{path}: not JSON ({error})") from error
    if not isinstance(table, dict) or table.get("format") != 1:
        raise DeployFactsError(f"{path}: format {table.get('format') if isinstance(table, dict) else None!r}, not 1")
    _known(table, TABLE_FIELDS, "the table")
    rows = []
    for i, row in enumerate(table.get("files", ())):
        _known(row, ROW_FIELDS, f"row {i}")
        try:
            rows.append(D.DeployRow(row["file"], row["group"], row["state"], row["listing"], row["nonempty"],
                                    row["newest_lag_s"], row["date_taken"]))  # fmt: skip
        except (KeyError, ValueError) as error:
            raise DeployFactsError(f"row {i}: {error}") from error
    held = table.get("dialect")
    dialect = None
    if held is not None:
        _known(held, DIALECT_FIELDS, "the dialect")
        dialect = D.Dialect(held["name"], held["date_taken"], D.SQLPLUS_DB_IS_SERVICE_DB)
    try:
        # the file's name, never its path: a path under a home directory names a person; the sha256 pins the input
        return D.DeploymentStamp(Path(path).name, hashlib.sha256(raw).hexdigest(), table["taken_by"],
                                 dict(table["answers"]), D.SOURCE_KIND, tuple(rows), dialect)  # fmt: skip
    except (KeyError, ValueError) as error:
        raise DeployFactsError(f"{path}: {error}") from error


def _known(held: Any, fields: frozenset, where: str) -> None:
    if not isinstance(held, dict):
        raise DeployFactsError(f"{where}: not an object")
    unknown = set(held) - fields
    if unknown:
        raise DeployFactsError(f"{where}: fields not known {sorted(unknown)}")


#: A commit as given: 7 to 40 hex digits.
_SHA = re.compile(r"[0-9a-f]{7,40}")
#: A hex token of 7 or more in a directory's name (schema-cbc79221f7): the given commit must start with it.
_TOKEN = re.compile(r"(?<![0-9a-f])[0-9a-f]{7,40}(?![0-9a-f])")
DATABASE_GIVEN = "given at build, not checked against a clone"
DATABASE_NONE = "no clone at build"


def database_stamp(schema_commit: Optional[str], schema_root: Optional[Path]) -> DistributionStamp:
    """panda-database's entry: the DDL's commit as given at build (R553 (a)), its form checked and, where the schema
    root's name carries a hex token of 7 or more, the commit starting with it; without one, null with its reason."""
    if schema_commit is None:
        return DistributionStamp(system="panda", distribution="panda-database", packages=[], reason=DATABASE_NONE)
    given = schema_commit.lower()
    if not _SHA.fullmatch(given):
        raise DeployFactsError(f"--schema-commit {schema_commit!r} is not a commit (7 to 40 hex digits)")
    if schema_root is not None:
        for token in _TOKEN.findall(Path(schema_root).name.lower()):
            if not given.startswith(token):
                raise DeployFactsError(f"--schema-commit {schema_commit} does not start with the schema root's "
                                       f"{token}")  # fmt: skip
    return DistributionStamp(system="panda", distribution="panda-database", packages=[], version=given,
                             basis=DATABASE_GIVEN)  # fmt: skip


def common_range(clone: Path, pin_root: Path, package: str = "pandacommon") -> dict[str, Any]:
    """The commits of the panda-common *clone* whose *package* .py files all equal the pin's, in the clone's topological
    order -- {first, last, count} and the clone's HEAD as its basis; refused where none matches.  Read-only git only:
    rev-parse, rev-list and ls-tree (the map's rule for that clone)."""
    def git(*args: str) -> str:  # --no-optional-locks: reads only, by construction (R564)
        return subprocess.run(["git", "--no-optional-locks", "-C", str(clone), *args], check=True, capture_output=True,
                              text=True).stdout  # fmt: skip

    want = {}
    for path in sorted((Path(pin_root) / package).rglob("*.py")):
        data = path.read_bytes()
        want[path.relative_to(pin_root).as_posix()] = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    if not want:
        raise DeployFactsError(f"{pin_root}: no {package} .py files to match")
    head = git("rev-parse", "HEAD").strip()
    matched = []
    for commit in git("rev-list", "--topo-order", "--reverse", "HEAD").split():
        held = {}
        for line in git("ls-tree", "-r", commit, "--", package).splitlines():
            meta, name = line.split("\t", 1)
            held[name] = meta.split()[2]
        if all(held.get(name) == blob for name, blob in want.items()):
            matched.append(commit)
    if not matched:
        raise DeployFactsError(f"no commit of {clone} (HEAD {head[:7]}) holds the pin's {len(want)} {package} files")
    return {"first": matched[0], "last": matched[-1], "count": len(matched), "basis": head}


def stamp_distributions(read: list[DistributionStamp], database: DistributionStamp,
                        common: Optional[dict[str, Any]]) -> list[DistributionStamp]:  # fmt: skip
    """The stamp's distributions: those the corpus reads (corpora.distribution_stamp), panda-common's with its
    content-matched range and basis where a clone was matched, and panda-database's entry -- by (system,
    distribution)."""
    out = []
    for one in read:
        if one.distribution == "panda-common" and common is not None:
            one = one.model_copy(update={"range": {key: common[key] for key in ("first", "last", "count")},
                                         "basis": common["basis"]})  # fmt: skip
        out.append(one)
    out.append(database)
    return sorted(out, key=lambda one: (one.system, one.distribution))
