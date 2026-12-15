"""panda.deployfacts (M1 step 4b; design_m1.md section 4; the auditor's R447 / R452 / R553): the harness's log-file table
read and checked -- each refusal planted, how_known and caveat kept out of the stamp --, panda-database's commit as
given (its form and the schema root's token checked), and panda-common's content-matched range on a planted git
repository."""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path

import pytest

from bamboo.codemap.core import deployment as D
from bamboo.codemap.core import store
from bamboo.codemap.core.models import DistributionStamp, MapFragment
from bamboo.codemap.panda import deployfacts as F

_TABLE = {
    "format": 1,
    "taken_by": "the harness",
    "answers": {"from": "2026-10-14T11:59:11Z", "to": "2026-12-04T20:18:12Z", "count": 540},
    "caveat": "non-empty means written at some time up to the date taken",
    "files": [
        {"file": "panda-a.log", "group": "server", "state": "listed-nonempty", "listing": 3, "nonempty": 2,
         "newest_lag_s": -40, "date_taken": "2026-12-04T20:18:12Z", "how_known": "records/case-1234/listing.txt"},
        {"file": "panda-a.log", "group": "jedi", "state": "not-listed", "listing": 0, "nonempty": 0,
         "newest_lag_s": None, "date_taken": "2026-12-04T20:18:12Z", "how_known": "records/case-1234/listing.txt"},
    ],
    "dialect": {"name": "Oracle", "date_taken": "2026-12-04", "how_known": "records/case-99/sqlplus.txt",
                "premise": "the DB SQL*Plus reaches is the services' DB"},
}  # fmt: skip


def _write(tmp_path: Path, table: dict) -> Path:
    path = tmp_path / "facts.json"
    path.write_text(json.dumps(table))
    return path


def test_a_table_is_copied_without_its_wording(tmp_path: Path):
    """R452 / R553 (c): the rows' facts and the table's path, sha256, taken_by and answers are copied; how_known (case
    ids) and caveat are not, neither in the stamp nor in the dump's text."""
    stamp = F.read_table(_write(tmp_path, _TABLE))
    assert [(one.file, one.group, one.state) for one in stamp.rows] == [
        ("panda-a.log", "server", "listed-nonempty"), ("panda-a.log", "jedi", "not-listed")]  # fmt: skip
    assert stamp.taken_by == "the harness" and stamp.answers["count"] == 540 and len(stamp.sha256) == 64
    assert stamp.dialect == D.Dialect("Oracle", "2026-12-04", D.SQLPLUS_DB_IS_SERVICE_DB)
    text = store.factored_json(MapFragment(map_id="panda", derived_from="x", deployment=D.deployment_json(stamp)))
    assert "case-1234" not in text and "case-99" not in text and "non-empty means" not in text
    assert "SQL*Plus reaches is the services" not in text  # the table's own premise wording


def _changed(path: tuple, value: object) -> dict:
    table = copy.deepcopy(_TABLE)
    held = table
    for key in path[:-1]:
        held = held[key]
    if value is KeyError:
        del held[path[-1]]
    else:
        held[path[-1]] = value
    return table


@pytest.mark.parametrize(("path", "value"), [
    (("format",), 2),
    (("extra",), 1),  # a field not known at the top
    (("files", 0, "owner"), "someone"),  # a field not known in a row
    (("files", 1, "group"), "server"),  # (panda-a.log, server) repeated
    (("files", 0, "nonempty"), 0),  # listed-nonempty with nothing non-empty
    (("files", 1, "listing"), 1),  # not-listed but listed
    (("files", 0, "newest_lag_s"), None),  # a listed row's lag null
    (("files", 1, "newest_lag_s"), 7),  # a lag where nothing is listed
    (("dialect", "vendor"), "x"),  # a field not known in the dialect
    (("taken_by",), KeyError),
])
def test_a_table_of_another_form_is_refused(tmp_path: Path, path, value):
    with pytest.raises(F.DeployFactsError):
        F.read_table(_write(tmp_path, _changed(path, value)))


def test_panda_database_s_commit_as_given_and_checked(tmp_path: Path):
    """R553 (a): the commit's form, and the schema root's hex token as a consistency check; without it, null with its
    reason."""
    root = tmp_path / "schema-cbc79221f7"
    root.mkdir()
    given = F.database_stamp("cbc79221f7aa", root)
    assert (given.version, given.basis) == ("cbc79221f7aa", F.DATABASE_GIVEN)
    absent = F.database_stamp(None, root)
    assert absent.version is None and absent.reason == F.DATABASE_NONE
    for wrong in ("not-a-sha", "abc", "deadbeef00"):  # not hex; too short; not the root's token
        with pytest.raises(F.DeployFactsError):
            F.database_stamp(wrong, root)
    assert F.database_stamp("deadbeef00", tmp_path / "schema").version == "deadbeef00"  # no token to check against


def _git(repo: Path, *args: str) -> str:
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.invalid", "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"}
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True,
                          env=env).stdout.strip()  # fmt: skip


def test_the_common_range_is_the_commits_holding_the_pin_s_files(tmp_path: Path):
    """Three commits: a.py v1; a.py v2; a README added, a.py still v2.  A pin holding a.py v2 matches the last two;
    the basis is the clone's HEAD."""
    repo = tmp_path / "clone"
    (repo / "pandacommon").mkdir(parents=True)
    _git(repo, "init", "-q")
    commits = []
    for content, extra in (("v = 1\n", None), ("v = 2\n", None), ("v = 2\n", "README")):
        (repo / "pandacommon" / "a.py").write_text(content)
        if extra:
            (repo / extra).write_text("x\n")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", f"c{len(commits)}")
        commits.append(_git(repo, "rev-parse", "HEAD"))
    pin = tmp_path / "pin"
    (pin / "pandacommon").mkdir(parents=True)
    (pin / "pandacommon" / "a.py").write_text("v = 2\n")
    assert F.common_range(repo, pin) == {"first": commits[1], "last": commits[2], "count": 2, "basis": commits[2]}
    (pin / "pandacommon" / "a.py").write_text("v = 3\n")
    with pytest.raises(F.DeployFactsError):
        F.common_range(repo, pin)  # no commit holds it


def test_the_stamp_s_distributions_take_the_range_and_the_database():
    read = [DistributionStamp(system="panda", distribution="panda-common", packages=["pandacommon"]),
            DistributionStamp(system="panda", distribution="panda-server", packages=["pandajedi", "pandaserver"])]
    database = F.database_stamp(None, None)
    out = F.stamp_distributions(read, database, {"first": "a", "last": "b", "count": 2, "basis": "h"})
    assert [one.distribution for one in out] == ["panda-common", "panda-database", "panda-server"]
    assert out[0].range == {"first": "a", "last": "b", "count": 2} and out[0].basis == "h" and out[0].version is None
    assert F.stamp_distributions(read, database, None)[0].range is None


def test_no_directory_of_the_table_reaches_the_dump(tmp_path: Path):
    """R564: the stamp names the table by its file name; the directory it was read from (a home directory names a
    person) is nowhere in the dump's text.  The clone's path is not written either: only its HEAD, as basis."""
    held = tmp_path / "home" / "someone" / "facts"
    held.mkdir(parents=True)
    path = held / "n6-deploy-facts.json"
    path.write_text(json.dumps(_TABLE))
    stamp = F.read_table(path)
    assert stamp.path == "n6-deploy-facts.json"
    text = store.factored_json(MapFragment(map_id="panda", derived_from="x", deployment=D.deployment_json(stamp)))
    assert str(held) not in text and "someone" not in text and str(tmp_path) not in text
