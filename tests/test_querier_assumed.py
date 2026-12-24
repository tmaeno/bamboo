"""The querier's own assumptions (design 3.15.144): their words, and that none is named without them."""

from __future__ import annotations

import ast
import datetime
import hashlib
import importlib
from pathlib import Path
from typing import Optional

import pytest

from bamboo.codemap.core.view import CENSUS_HOLDS
from bamboo.codemap.panda import view as PV
from bamboo.querier import assumed, firstrun, positive, stayask

HERE = Path(assumed.__file__).parent
#: the first run's modules and what they read by: those that say of a premise that it is assumed
SAYING = sorted(path.stem for path in HERE.glob("*.py")
                if "ASSUMED)" in path.read_text(encoding="utf-8") and path.stem != "rerun")  # fmt: skip


@pytest.mark.parametrize(("key", "words"), [
    ("log-lines-not-lost", "9e28b4856712bad3d919a9e4140ef57bf74ee8acd44918e15cb1923fe6073a31"),
    ("log-machines-listed", "b08f7be1b03944d58671b1a15dbd0d9ead162fa433d006f58eda93206b241da5"),
    ("row-ids-as-digits", "3f59833d137803274eb091ad41335245f9af34277981c3c1542f77fcae534d87"),
    ("one-run-a-connection", "b9c7ff740e9b79b81a25a92cd7e9981ed857696cc0050adc9c20e8a1464a5bee"),
])  # fmt: skip
def test_the_words_are_those_the_question_is_asked_in(key: str, words: str) -> None:
    """An answer is given for the words: a text that moves needs a new answer, and then a new hash here."""
    assert hashlib.sha256(assumed.TEXTS[key].encode("utf-8")).hexdigest() == words
    assert len(assumed.TEXTS) == 4


def test_each_is_listed_from_v0_10_16_on_and_the_two_on_the_log_files_from_a_day_on() -> None:
    pairs, files = [(key, "assumed") for key in assumed.TEXTS], (assumed.LINES_KEPT, assumed.MACHINES_LISTED)
    day = datetime.datetime(2026, 12, 14)

    def stand(read: Optional[datetime.datetime], version: str = "0.10.16") -> positive.Standing:
        return positive.stand(pairs, None, {}, version, read_from={} if read is None else dict.fromkeys(files, read))

    assert stand(day) == positive.Standing(True, tuple(assumed.TEXTS), (), ())
    assert stand(day - datetime.timedelta(seconds=1)).withheld == tuple((key, positive.BEFORE_START) for key in files)
    assert stand(None).withheld == tuple((key, positive.NO_WINDOW) for key in files)  # from when is not said
    before = [version for version, one in positive.LISTED.items() if not set(assumed.TEXTS) & (one.assumed | one.facts)]
    assert before == [version for version in positive.LISTED if version != "0.10.16"]
    assert stand(day, "0.10.15").withheld == tuple((key, positive.UNLISTED_ASSUMED) for key in assumed.TEXTS)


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
    # the names that are not the module's own: a closing rule's key (the map's), what bounds a search
    assert {module: other for module, (_keys, other) in said.items() if other} == {"path": {"key"}, "ran": {"key"}}


def test_a_key_is_spelled_in_one_place_and_is_none_of_the_map_s() -> None:
    spelled = [(path.stem, node.value) for path in sorted(HERE.glob("*.py")) if path.stem != "rerun"
               for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
               if isinstance(node, ast.Constant) and node.value in assumed.TEXTS]  # fmt: skip
    assert spelled == [("assumed", key) for key in assumed.TEXTS]
    assert not set(assumed.TEXTS) & set(PV.CENSUS_PREMISE_KEYS)
