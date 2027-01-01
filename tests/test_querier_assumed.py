"""The querier's own assumptions (design 3.15.144): their words, and that none is named without them."""

from __future__ import annotations

import ast
import datetime
import hashlib
import importlib
from pathlib import Path
from typing import Optional

import pytest

from bamboo.codemap.core import census as C
from bamboo.codemap.core.view import CENSUS_HOLDS
from bamboo.codemap.panda import view as PV
from bamboo.querier import assumed, firstrun, positive, stayask, stays

HERE = Path(assumed.__file__).parent
#: the assumptions that no version lists yet
NOT_LISTED = (assumed.END_LINES_TELL, assumed.ALL_IS_PRINTED)
#: the first run's modules and what they read by: those that say of a premise that it is assumed
SAYING = sorted(path.stem for path in HERE.glob("*.py")
                if "ASSUMED)" in path.read_text(encoding="utf-8") and path.stem != "rerun")  # fmt: skip


@pytest.mark.parametrize(("key", "words"), [
    ("log-lines-not-lost", "9e28b4856712bad3d919a9e4140ef57bf74ee8acd44918e15cb1923fe6073a31"),
    ("log-machines-listed", "b08f7be1b03944d58671b1a15dbd0d9ead162fa433d006f58eda93206b241da5"),
    ("row-ids-as-digits", "3f59833d137803274eb091ad41335245f9af34277981c3c1542f77fcae534d87"),
    ("one-run-a-connection", "b9c7ff740e9b79b81a25a92cd7e9981ed857696cc0050adc9c20e8a1464a5bee"),
    ("log-lines-in-order", "2d7b538ba5c80758ec41b92ee58544ccecadab513c8954c88f3dcaf3cbfe6d76"),
    ("failed-statement-changes-nothing", "3d51d9d74583bd06c5511b033ad69756108375bf8cb43b01c15c3702e7b108fb"),
    ("job-status-recording-on", "4a9397cd03140cfe4d0ef170bc8b10ad5416a67322403b72b246a5a9affc135e"),
    # asked of no one yet
    ("transaction-ends-as-printed", "1a12e8145044f065b05a5296bfeba3c7f27595bc585ca6dc8ef13dfb3197818b"),
    ("row-writes-all-printed", "39db5eb002cff5d083211a827c42d7f074d5a35766e68f9584665be9e89ea86e"),
])  # fmt: skip
def test_the_words_are_those_the_question_is_asked_in(key: str, words: str) -> None:
    """An answer is given for the words: a text that moves needs a new answer, and then a new hash here."""
    assert hashlib.sha256(assumed.TEXTS[key].encode("utf-8")).hexdigest() == words
    assert len(assumed.TEXTS) == 9


def test_each_is_listed_from_its_version_on_and_those_on_the_files_and_the_setting_from_a_day_on() -> None:
    pairs = [(key, "assumed") for key in assumed.TEXTS if key not in NOT_LISTED]
    raised = (assumed.RAISED_DID_NOTHING, positive.UNLISTED_ASSUMED)
    switched = (assumed.RECORDING_ON, positive.UNLISTED_ASSUMED)
    files = (assumed.LINES_KEPT, assumed.MACHINES_LISTED, assumed.LINES_IN_ORDER)
    dated, second = (*files, assumed.RECORDING_ON), datetime.timedelta(seconds=1)
    day, on = datetime.datetime(2026, 12, 14), datetime.datetime(2026, 12, 23)

    def stand(read: Optional[datetime.datetime], version: str = "0.10.22") -> positive.Standing:
        return positive.stand(pairs, None, {}, version, read_from={} if read is None else dict.fromkeys(dated, read))

    assert stand(on) == positive.Standing(True, tuple(key for key, _ in pairs), (), ())
    # from the files' day to the setting's, the one on the setting withholds alone
    for read in (day, on - second):
        assert stand(read).withheld == ((assumed.RECORDING_ON, positive.BEFORE_START),)
    assert stand(day - second).withheld == tuple((key, positive.BEFORE_START) for key in dated)
    assert stand(None).withheld == tuple((key, positive.NO_WINDOW) for key in dated)  # from when is not said
    before = [version for version, one in positive.LISTED.items() if not set(assumed.TEXTS) & (one.assumed | one.facts)]
    assert before == [version for version in positive.LISTED if version not in (
        "0.10.16", "0.10.17", "0.10.18", "0.10.19", "0.10.21", "0.10.22")]  # fmt: skip
    # what rests on the recording of a job's status is withheld under v0.10.18, and by that key alone
    assert stand(on, "0.10.18").withheld == (switched,)
    # what rests on a write that raised is withheld under v0.10.17
    assert stand(on, "0.10.17").withheld == (raised, switched)
    # a passage is cut by the order of a file's lines: under v0.10.16 what says so by its key is withheld
    assert stand(on, "0.10.16").withheld == ((assumed.LINES_IN_ORDER, positive.UNLISTED_ASSUMED), raised, switched)
    assert stand(on, "0.10.15").withheld == tuple((key, positive.UNLISTED_ASSUMED) for key, _ in pairs)


def test_what_rests_on_what_no_one_was_asked_is_withheld() -> None:
    for key in NOT_LISTED:
        assert all(positive.stand([(key, "assumed")], None, {}, version).withheld == ((key, positive.UNLISTED_ASSUMED),)
                   for version in positive.LISTED)  # fmt: skip


def test_what_rests_on_a_statement_that_raised_stands_from_the_version_that_lists_it() -> None:
    """v0.10.18: with no start, so from when it is read is not asked; the versions before withhold it."""
    key = assumed.RAISED_DID_NOTHING
    for version in positive.LISTED:
        got = positive.stand([(key, "assumed")], None, {}, version)
        assert got == (positive.Standing(True, (key,), (), ()) if version in ("0.10.18", "0.10.19", "0.10.21", "0.10.22") else
                       positive.Standing(False, (), (), ((key, positive.UNLISTED_ASSUMED),)))  # fmt: skip
    # the tables that the code carries it for are those that its words name
    named = {word.strip(",").rsplit(".", 1)[-1].lower() for word in assumed.TEXTS[key].split(" by a cursor's")[0].split()}
    assert assumed.RAISED_TABLES == {one for one in named if one.startswith(("jedi_", "jobs")) or one.endswith("statuslog")}


def _said_assumed(module: str) -> tuple[set[str], set[str]]:
    """The keys that *module* names as assumed, and the expressions there that are no name of its own."""
    names = vars(importlib.import_module(f"bamboo.querier.{module}"))
    keys: set[str] = set()
    other: set[str] = set()
    for node in ast.walk(ast.parse((HERE / f"{module}.py").read_text(encoding="utf-8"))):
        if not (isinstance(node, ast.Tuple) and len(node.elts) == 2 and isinstance(node.elts[1], ast.Name)
                and node.elts[1].id in ("ASSUMED", "CENSUS_ASSUMED")):  # fmt: skip
            continue
        said = node.elts[0]
        value = said.value if isinstance(said, ast.Constant) else names.get(said.id) if isinstance(said, ast.Name) else (
            getattr(names.get(said.value.id), said.attr, None)
            if isinstance(said, ast.Attribute) and isinstance(said.value, ast.Name) else None)  # fmt: skip
        if value == CENSUS_HOLDS:  # a pair of verdicts: it names no key
            continue
        if isinstance(value, str):
            keys.add(value)
        else:
            other.add(ast.unparse(said))
    return keys, other


def test_every_key_named_as_assumed_is_listed_or_has_its_words_here() -> None:
    said = {module: _said_assumed(module) for module in SAYING}
    now = positive.listed(positive.DECLARED)
    known = now.assumed | now.facts | set(assumed.TEXTS)
    named = {key for keys, _other in said.values() for key in keys} | set(firstrun.CLOCKS)
    # what bounds a search goes through ran as it was handed: the clocks, and what an ask's text rests on
    named |= {stayask.LOG_CLOCK, assumed.ID_DIGITS}
    assert named - known == set() and set(assumed.TEXTS) <= named
    # the names that are not the module's own: a closing rule's key (the map's), what bounds a search, and the premise that
    # the map follows a history on, status-log-records-commits
    assert {module: other for module, (_keys, other) in said.items() if other} == {
        "path": {"key"}, "ran": {"key"}, "bringer": {"str(history.followed)"}}


def test_a_key_is_spelled_in_one_place_and_is_none_of_the_map_s() -> None:
    spelled = [(path.stem, node.value) for path in sorted(HERE.glob("*.py")) if path.stem != "rerun"
               for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
               if isinstance(node, ast.Constant) and node.value in assumed.TEXTS]  # fmt: skip
    assert spelled == [("assumed", key) for key in assumed.TEXTS]
    assert not set(assumed.TEXTS) & set(PV.CENSUS_PREMISE_KEYS)


def test_every_reader_that_cuts_a_file_s_lines_into_passes_names_what_their_order_rests_on() -> None:
    """R2234: what orders the lines of a file goes through stays.passes, or by the places of what that cut."""
    cuts, names = {}, {}
    for path in sorted(HERE.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        called = [ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)]
        cuts[path.stem] = {name for name in called if name in ("stays.passes", "stays.surely_before", "surely_before")}
        named = [ast.unparse(node) for node in ast.walk(tree) if isinstance(node, ast.Attribute)]
        names[path.stem] = named.count("stays.IN_ORDER")
    assert {module: found for module, found in cuts.items() if found} == {
        "firstrun": {"stays.passes"}, "stayed": {"stays.passes", "stays.surely_before"}, "stays": {"surely_before"},
        "aside": {"surely_before"},  # the maker's line and a run's, each with what its own cut rests on
        "bringer": {"stays.surely_before"},  # a line of its own before the maker's
        "ownrecord": {"stays.surely_before"}}  # the three lines of a run, and the others' beside them
    # once each: where the lines are cut, or set in order
    assert {module: n for module, n in names.items() if n} == {
        "firstrun": 1, "stayed": 1, "bringer": 1, "ownrecord": 1}
    # the assumption, and beside it the map's checked one, whose verdict is the stamp's
    assert stays.IN_ORDER == ((assumed.LINES_IN_ORDER, "assumed"), (C.LOG_HANDLERS_APPEND, None))
    assert C.LOG_HANDLERS_APPEND in PV.CENSUS_PREMISE_KEYS
