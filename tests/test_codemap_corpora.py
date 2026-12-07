"""The corpus carried by the roots (form (b), tmaeno 2026-12-07): a root names its corpus, nothing names a module by
default, PanDA's table is checked against the pin, a dump says its distributions and a reader takes its roots from
them."""

from __future__ import annotations

import ast
import json
import textwrap
from pathlib import Path

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.gitsource import blob_sha
from bamboo.codemap.core.keys import Corpus, from_json
from bamboo.codemap.core.models import DistributionStamp, SourceModule
from bamboo.codemap.panda import corpora
from bamboo.codemap.panda.plugin import PandaCodeMapPlugin, _DatabaseLeaves
from bamboo.codemap.panda.recognizers import sqlwrite
from tests.codemap_roots import FIXTURE, roots_for

PYPROJECT = """\
[project]
name = "panda-server"
dependencies = ['panda-common>=0.1.11', 'requests']

[tool.hatch.build.targets.wheel]
packages = ["pandaserver", "pandajedi"]
"""


def _write(base: Path, sources: dict[str, str]) -> list[SourceModule]:
    modules = []
    for rel, text in sources.items():
        path = base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        for parent in path.relative_to(base).parents:
            if str(parent) != ".":
                (base / parent / "__init__.py").touch()
        path.write_text(textwrap.dedent(text))
        parsed = calls_mod.parsed(path)
        assert parsed is not None
        source, tree = parsed
        modules.append(
            SourceModule(package=rel.split("/")[0], rel_path=rel, tree=tree, source=source, blob_sha=blob_sha(source))
        )
    return modules


def test_a_root_given_without_its_corpus_is_refused(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="a root names no corpus: pkg"):
        calls_mod.Types({"pkg": tmp_path / "pkg"}, {})  # type: ignore[dict-item]


def test_a_walked_file_under_no_root_fails_naming_the_file(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    tree = ast.parse("def f():\n    return 1\n")
    types = calls_mod.Types(roots_for({"pkg": tmp_path / "pkg"}, corpus=FIXTURE), {"other/a.py": ("", tree)})
    with pytest.raises(calls_mod.CorpusUnnamed, match="other/a.py"):
        _ = calls_mod.Calls(types).index


#: pandaserver calling a function and a method of a pandacommon module the corpus reads (callfacts.PACKAGE_FILES).
MIXED = {
    "pandaserver/srv.py": """\
        from pandacommon.pandautils.base import Helper, helper


        def run():
            return helper(1)


        def run_method():
            return Helper().go(2)
        """,
    "pandacommon/pandautils/base.py": """\
        def helper(x):
            return x + 1


        class Helper:
            def go(self, x):
                return helper(x)
        """,
}


def test_reach_rows_names_pandacommon_as_the_build_does(tmp_path: Path) -> None:
    """``view.reach_rows`` built its own index by a default (panda-server for every package) while the Calls it was
    handed named pandacommon panda-common: its records named pandacommon's definitions another way than the build's,
    and mypy's MRO was asked by a key of the other naming (the corpus item's measurement).  It reads the build's index
    now: the same records as the build's way, every pandacommon key panda-common."""
    modules = _write(tmp_path, MIXED)
    calls = sqlwrite.corpus_calls(
        modules,
        {
            "pandaserver": tmp_path / "pandaserver",
            "pandacommon": tmp_path / "pandacommon",
        },
    )
    assert calls is not None
    built = Builder(calls, calls.index, _DatabaseLeaves(), None, ()).build()
    rows = view.reach_rows(calls, "m", "v", _DatabaseLeaves())
    read = rows[0]._spelled.sites.found if rows else []
    assert sorted(map(repr, read)) == sorted(map(repr, built))
    targets = {
        (one.def_.module.corpus.distribution, one.def_.qualname)
        for site in read
        for outcome in site.outcomes
        for one in outcome.targets
        if one.def_.module.path.startswith("pandacommon/")
    }
    assert targets == {("panda-common", "helper"), ("panda-common", "Helper.go")}


def test_panda_roots_name_each_package_by_the_table_and_refuse_one_it_does_not_name(tmp_path: Path) -> None:
    named = corpora.panda_roots({"pandaserver": tmp_path / "s", "pandacommon": tmp_path / "c"})
    assert {package: root.corpus for package, root in named.items()} == {
        "pandaserver": Corpus("panda", "panda-server"),
        "pandacommon": Corpus("panda", "panda-common"),
    }
    with pytest.raises(calls_mod.CorpusUnnamed, match="pkg"):
        corpora.panda_roots({"pkg": tmp_path / "p"})
    # A fixture's Root keeps the corpus it names.
    assert corpora.panda_roots(roots_for({"pkg": tmp_path / "p"}, corpus=FIXTURE))["pkg"].corpus == FIXTURE


def test_the_stamp_holds_one_entry_per_distribution_with_its_packages_and_no_version_yet(tmp_path: Path) -> None:
    named = corpora.panda_roots({one: tmp_path / one for one in ("pandaserver", "pandajedi", "pandacommon")})
    assert corpora.distribution_stamp(named) == [
        DistributionStamp(
            system="panda",
            distribution="panda-common",
            packages=["pandacommon"],
            version=None,
        ),
        DistributionStamp(
            system="panda",
            distribution="panda-server",
            packages=["pandajedi", "pandaserver"],
            version=None,
        ),
    ]


def _source_root(base: Path, packages: tuple[str, ...]) -> Path:
    for package in packages:
        (base / package).mkdir(parents=True, exist_ok=True)
        (base / package / "__init__.py").touch()
    (base / "templates").mkdir(exist_ok=True)  # a directory that is no package
    return base


STAMP = [
    DistributionStamp(system="panda", distribution="panda-common", packages=["pandacommon"]),
    DistributionStamp(system="panda", distribution="panda-server", packages=["pandajedi", "pandaserver"]),
]


def test_a_reader_takes_its_roots_from_the_dump_s_stamp(tmp_path: Path) -> None:
    root = _source_root(tmp_path, ("pandaserver", "pandajedi", "pandacommon"))
    roots = corpora.roots_from_stamp(STAMP, root)
    assert {package: (one.path, one.corpus.distribution) for package, one in roots.items()} == {
        "pandacommon": (root.resolve() / "pandacommon", "panda-common"),
        "pandajedi": (root.resolve() / "pandajedi", "panda-server"),
        "pandaserver": (root.resolve() / "pandaserver", "panda-server"),
    }
    # The Calls a reader builds on them names pandacommon as the dump does.
    (root / "pandacommon" / "pandautils").mkdir()
    (root / "pandacommon" / "pandautils" / "__init__.py").touch()
    (root / "pandacommon" / "pandautils" / "base.py").write_text("def helper(x):\n    return x\n")
    index = calls_mod.Calls(calls_mod.Types(roots, {})).index
    assert {(one.corpus.distribution, one.path) for one in index.trees if one.path.startswith("pandacommon/")} == {
        ("panda-common", "pandacommon/__init__.py"),
        ("panda-common", "pandacommon/pandautils/__init__.py"),
        ("panda-common", "pandacommon/pandautils/base.py"),
    }


def test_a_source_root_that_does_not_fit_the_stamp_is_refused_both_ways(tmp_path: Path) -> None:
    extra = _source_root(tmp_path / "extra", ("pandaserver", "pandajedi", "pandacommon", "pandaother"))
    with pytest.raises(corpora.RootsMismatch, match=r"held but not in its stamp \['pandaother'\]"):
        corpora.roots_from_stamp(STAMP, extra)
    missing = _source_root(tmp_path / "missing", ("pandaserver", "pandajedi"))
    with pytest.raises(corpora.RootsMismatch, match=r"in its stamp but not held \['pandacommon'\]"):
        corpora.roots_from_stamp(STAMP, missing)


#: One definition key of each package, as rb6a4s (6a's build on pin s) writes them.
RB6A4S_KEYS = [
    '{"module": {"corpus": {"system": "panda", "distribution": "panda-common"}, '
    '"path": "pandacommon/pandautils/PandaUtils.py"}, "qualname": "_DebugLogger", "ordinal": 0}',
    '{"module": {"corpus": {"system": "panda", "distribution": "panda-server"}, '
    '"path": "pandajedi/jedibrokerage/AtlasAnalJobBroker.py"}, "qualname": "AtlasAnalJobBroker", "ordinal": 0}',
    '{"module": {"corpus": {"system": "panda", "distribution": "panda-server"}, '
    '"path": "pandaserver/api/v1/async_process_api.py"}, "qualname": "init_task_buffer", "ordinal": 0}',
]


def test_an_old_dump_is_read_by_its_own_naming_which_its_records_say(tmp_path: Path) -> None:
    """A dump without the stamp's distributions is read by ``OLD_DUMP_NAMING``: what rb6a4s's keys say (each of
    its 230,491 module keys does, x13_cx/p221/old_dump_naming_rb6a4s.txt)."""
    for text in RB6A4S_KEYS:
        key = from_json(json.loads(text), "DefKey")
        assert corpora.OLD_DUMP_NAMING[key.module.path.split("/")[0]] == key.module.corpus
    root = _source_root(tmp_path, ("pandaserver", "pandajedi", "pandacommon"))
    roots = corpora.roots_from_stamp(None, root)
    assert {package: one.corpus for package, one in roots.items()} == corpora.OLD_DUMP_NAMING


def test_the_table_is_checked_against_what_the_pin_says_of_itself(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(PYPROJECT)
    assert corpora.pin_disagreements(tmp_path) == []
    # A package moved out of panda-server's wheel, and panda-common no longer a dependency.
    (tmp_path / "pyproject.toml").write_text(
        PYPROJECT.replace('["pandaserver", "pandajedi"]', '["pandaserver"]').replace("'panda-common>=0.1.11', ", "")
    )
    assert corpora.pin_disagreements(tmp_path) == [
        "panda-server's wheel packages are ['pandaserver']; the table gives it ['pandajedi', 'pandaserver']",
        "panda-common is in the table but not among panda-server's dependencies",
    ]
    (tmp_path / "pyproject.toml").unlink()
    assert len(corpora.pin_disagreements(tmp_path)) == 1


def test_a_build_on_a_pin_the_table_disagrees_with_stops(tmp_path: Path) -> None:
    _write(tmp_path, {"pandaserver/a.py": "def f():\n    return 1\n"})
    (tmp_path / "pyproject.toml").write_text(PYPROJECT.replace('["pandaserver", "pandajedi"]', '["pandaserver"]'))
    with pytest.raises(ValueError, match="distribution table disagrees"):
        PandaCodeMapPlugin().prepare(tmp_path)


@pytest.mark.xfail(
    strict=True,
    reason="carried to 6b (tmaeno 2026-12-07, the querier's ask): the view opener takes its roots only from the "
    "dump's stamp; its name is fixed in 6b's design and this lock moves with it",
)
def test_6b_the_view_opener_takes_its_roots_only_from_the_stamp(tmp_path: Path) -> None:
    opener = getattr(view, "open_map", None)
    assert opener is not None, "the 6b view opener"
    root = _source_root(tmp_path, ("pandaserver", "pandajedi", "pandacommon"))
    other = {"pandaserver": calls_mod.Root(root / "pandaserver", Corpus("panda", "panda-common"))}
    with pytest.raises(corpora.RootsMismatch):
        opener(tmp_path / "dump.json", root, roots=other)


def test_diff_says_when_two_builds_of_one_pin_read_other_distributions() -> None:
    """``distributions`` is not a compared part -- between pins it differs by design -- so a change between two builds
    of one pin (the table edited, a package moved) is said as a note; between pins, or unchanged, nothing is said."""
    from bamboo.codemap.core import diff  # noqa: PLC0415
    from bamboo.codemap.core.models import MapFragment  # noqa: PLC0415

    before = MapFragment(map_id="panda", derived_from="source-root:/pin", distributions=None)
    after = MapFragment(map_id="panda", derived_from="source-root:/pin", distributions=STAMP)
    (note,) = diff.compare(before, after).notes
    assert note == (
        "the distributions differ between two builds of one pin: before none (a dump from before the stamp named "
        "them); after panda:panda-common [pandacommon]; panda:panda-server [pandajedi, pandaserver]"
    )
    assert diff.compare(before, after).identical  # a note, not a difference
    assert diff.compare(after, after).notes == []
    other_pin = MapFragment(map_id="panda", derived_from="source-root:/other", distributions=None)
    assert diff.compare(other_pin, after).notes == []
