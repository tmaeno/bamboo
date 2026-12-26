"""A map built without its older records (M9 stage 4c): the newer ones are the same, the older are refused and not read
as holding nothing, the gates that ask nothing of them all run, and two builds are held to each other by what both hold."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from bamboo.codemap.core import diff, gates, store
from bamboo.codemap.core.lookup import CodeMap
from bamboo.codemap.core.models import OLDER_PARTS, JunctionNode, MapFragment, NotMade
from bamboo.scripts import build_map
from tests.codemap_roots import write_pin_pyproject

SOURCE = '''\
class Spec:
    attributes = ("jobID", "jobStatus", "attemptNr")
    _attributes = attributes

    def __init__(self):
        for attr in self.attributes:
            object.__setattr__(self, attr, None)

    def pack(self, values):
        for i in range(len(self.attributes)):
            object.__setattr__(self, self.attributes[i], values[i])


class Proxy:
    def __init__(self, conn, cur):
        self.conn, self.cur = conn, cur

    def commit(self):
        self.conn.commit()

    def read(self, job_id):
        self.conn.begin()
        self.cur.execute("SELECT jobID,jobStatus,attemptNr FROM ATLAS_PANDA.jobsActive4 WHERE jobID=:jobID", {":jobID": job_id})
        res = self.cur.fetchone()
        spec = Spec()
        spec.pack(res)
        self.commit()
        return spec

    def finish(self, job_id):
        spec = self.read(job_id)
        if spec.jobStatus == "running":
            spec.jobStatus = "finished"
        varMap = {":jobStatus": spec.jobStatus, ":jobID": job_id}
        if spec.attemptNr:
            varMap[":jobStatus"] = "failed"
        self.cur.execute("UPDATE ATLAS_PANDA.jobsActive4 SET jobStatus=:jobStatus WHERE jobID=:jobID", varMap)
        self.commit()

    def touch(self, job_id):
        self.conn.begin()
        varMap = {}
        varMap[":jobID"] = job_id
        self.cur.execute("SELECT jobStatus FROM ATLAS_PANDA.jobsActive4 WHERE jobID=:jobID FOR UPDATE", varMap)
        (status,) = self.cur.fetchone()
        varMap[":jobStatus"] = status
        self.cur.execute("UPDATE ATLAS_PANDA.jobsActive4 SET jobStatus=:jobStatus WHERE jobID=:jobID", varMap)
        self.commit()
'''

SCHEMA = '''\
CREATE TABLE "ATLAS_PANDA"."JOBSACTIVE4"
(
    "JOBID" NUMBER(11,0) NOT NULL,
    "JOBSTATUS" VARCHAR2(15),
    "ATTEMPTNR" NUMBER(3,0)
);
'''


def _built(root: Path, older_records: bool) -> MapFragment:
    from bamboo.codemap.panda.plugin import PandaCodeMapPlugin

    plugin = PandaCodeMapPlugin()
    plugin.prepare(root, root / "schema", older_records=older_records)
    return plugin.run()


@pytest.fixture(scope="module")
def pin(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("pin")
    (root / "pandaserver").mkdir()
    (root / "pandaserver" / "__init__.py").write_text("")
    (root / "pandaserver" / "m.py").write_text(SOURCE)
    (root / "schema").mkdir()
    (root / "schema" / "own.sql").write_text(SCHEMA)
    write_pin_pyproject(root)
    return root


@pytest.fixture(scope="module")
def both(pin: Path) -> tuple[MapFragment, MapFragment]:
    return _built(pin, True), _built(pin, False)


def test_every_part_but_the_older_ones_is_the_one_a_whole_build_makes(both: tuple[MapFragment, MapFragment]) -> None:
    whole, newer = both
    assert whole.not_made == [] and newer.not_made == list(OLDER_PARTS)
    assert whole.junctions and whole.read_sites and whole.reach_graph and newer.writes and newer.statements and newer.fills
    for part in MapFragment.model_fields:
        if part not in ("not_made", "tables", *OLDER_PARTS):
            assert getattr(newer, part) == getattr(whole, part), part
    assert newer.write_backs and [one for held in whole.junctions for one in held.branches if one.read_back is not None]


def test_a_table_says_that_its_columns_values_were_not_made(both: tuple[MapFragment, MapFragment]) -> None:
    """They are read off the SetFroms, and an empty list says that the table holds no spec class's rows."""
    whole, newer = both
    (table,) = whole.tables
    assert table.rows_of == "Spec" and table.column_values
    assert newer.tables == [table.model_copy(update={"column_values": None})]
    read = MapFragment.model_validate_json(store.factored_json(newer))
    assert read.tables[0].column_values is None


@pytest.mark.parametrize("part", OLDER_PARTS)
def test_an_older_part_is_refused_and_never_empty(both: tuple[MapFragment, MapFragment], part: str) -> None:
    newer = both[1]
    read = MapFragment.model_validate_json(store.factored_json(newer))
    raw = store.resolve_puts(json.loads(store.factored_json(newer)))
    for held in (newer, read):
        with pytest.raises(NotMade, match=part):
            getattr(held, part, None)
    for ask in (lambda: raw.get(part), lambda: raw[part], lambda: part in raw, lambda: raw.setdefault(part, [])):
        with pytest.raises(NotMade, match=part):
            ask()


def test_the_refusal_is_of_no_kind_a_reader_catches_for_another_reason() -> None:
    assert NotMade.__bases__ == (Exception,)
    fragment = MapFragment(map_id="m", derived_from="v")
    fragment.leave_out(["junctions"])
    with pytest.raises(NotMade):
        try:
            fragment.junctions  # noqa: B018
        except (LookupError, AttributeError, ValueError, RuntimeError):
            pytest.fail("the refusal was taken for something else")


def test_a_dump_says_what_it_was_built_without_and_reads_back(both: tuple[MapFragment, MapFragment], tmp_path: Path) -> None:
    whole, newer = both
    build_map.write_dump(newer, tmp_path / "newer.json")
    read = store.load_dump(tmp_path / "newer.json")
    assert read.not_made == list(OLDER_PARTS) and read.writes == newer.writes
    raw = json.loads((tmp_path / "newer.json").read_text())
    assert not set(raw) & set(OLDER_PARTS)
    held = store.resolve_puts(raw)
    assert held.get("nothing", 3) == 3 and held.get("writes") == newer.writes
    assert "writes" in held and "nothing" not in held and held.setdefault("nothing_yet", 4) == held["nothing_yet"] == 4
    with pytest.raises(KeyError):
        held["nothing"]
    assert '"not_made"' not in store.factored_json(whole)


def test_a_dump_that_holds_what_it_says_was_not_made_is_refused() -> None:
    given: dict[str, Any] = {"map_id": "m", "derived_from": "v", "not_made": ["junctions"]}
    assert MapFragment.model_validate(given).not_made == ["junctions"]
    with pytest.raises(ValueError, match="without junctions, and holds them"):
        MapFragment.model_validate({**given, "junctions": []})
    for unknown in ("writes", "nothing"):
        with pytest.raises(ValueError, match=f"no part a build may leave out: {unknown}"):
            MapFragment.model_validate({**given, "not_made": [unknown]})
    fragment = MapFragment.model_validate(given)
    fragment.junctions = []
    with pytest.raises(ValueError, match="without junctions, and holds it"):
        store.factored_json(fragment)


def test_two_fragments_merge_only_where_both_or_neither_have_the_older_records() -> None:
    def one(*parts: str) -> MapFragment:
        fragment = MapFragment(map_id="m", derived_from="v", writes=[{"a": 1}])
        fragment.leave_out(parts)
        return fragment

    merged = one(*OLDER_PARTS)
    merged.extend(one(*OLDER_PARTS))
    assert len(merged.writes) == 2 and merged.not_made == list(OLDER_PARTS)
    with pytest.raises(ValueError, match="do not merge"):
        one().extend(one(*OLDER_PARTS))


async def test_a_reader_of_the_nodes_refuses_the_map(both: tuple[MapFragment, MapFragment]) -> None:
    assert await CodeMap(both[0], map_id="panda")._find(JunctionNode)
    with pytest.raises(NotMade):
        await CodeMap(both[1], map_id="panda")._find(JunctionNode)


def test_every_gate_that_asks_nothing_of_the_older_records_runs_and_no_other(both: tuple[MapFragment, MapFragment]) -> None:
    ran = {one.gate for one in gates.run_all(both[1])}
    assert ran == {"spec-declarations-are-read", "call-sites-are-well-formed", "record-references-resolve",
                   "types-read-every-corpus-module", "with-exits-are-read"}  # fmt: skip
    assert ran - {one.gate for one in gates.run_all(both[0])} == {"with-exits-are-read"}  # which this pin has no with for
    empty = MapFragment(map_id="m", derived_from="v")
    empty.leave_out(OLDER_PARTS)
    assert {one.gate for one in gates.run_all(empty)} == ran


def test_only_the_newer_records_are_held_to_each_other_and_that_is_said(both: tuple[MapFragment, MapFragment]) -> None:
    whole, newer = both
    for old, new, said in ((whole, newer, "the new build"), (newer, whole, "the old build"), (newer, newer, "the old and the new build")):
        found = diff.compare(old, new)
        assert found.identical and not found.nodes_compared and not found.unchanged
        assert sum(one.unchanged for one in found.parts) > 0
        assert [note for note in found.notes if note.startswith(f"{said} was made without its older records")]
    found = diff.compare(whole, whole)
    assert found.nodes_compared and found.unchanged and not found.notes


def test_the_command_builds_without_them_unless_asked(pin: Path, tmp_path: Path) -> None:
    out = CliRunner().invoke(build_map.main, ["--source-root", str(pin), "--dump", str(tmp_path / "d.json")])
    assert out.exit_code == 0, out.output
    assert f"built without its {len(OLDER_PARTS)} older parts" in out.output and "junction attribution" not in out.output
    assert "record-references-resolve" in out.output
    assert store.load_dump(tmp_path / "d.json").not_made == list(OLDER_PARTS)
    out = CliRunner().invoke(build_map.main, ["--source-root", str(pin), "--older-records", "--dump", str(tmp_path / "w.json")])
    assert out.exit_code == 0 and "junction attribution" in out.output, out.output
    assert store.load_dump(tmp_path / "w.json").junctions


def test_a_statement_s_rows_are_refused_and_a_row_s_own_are_not(both: tuple[MapFragment, MapFragment]) -> None:
    from bamboo.scripts.panda.fieldtest import rowsask

    sites = rowsask.Sites(store.resolve_puts(json.loads(store.factored_json(both[1]))))
    with pytest.raises(NotMade, match="read_sites"):
        sites.at  # noqa: B018
    assert rowsask.Sites(store.resolve_puts(json.loads(store.factored_json(both[0])))).at
