"""The closing rules' registry and the premise keys of its rules (bamboo.codemap.core.closing; closing_names d1)."""

from __future__ import annotations

import hashlib

import pytest

from bamboo.codemap.core import closing, view
from bamboo.codemap.panda import closing as panda_closing


def test_a_rule_s_premise_key_is_the_one_the_specs_name_and_none_where_none_is() -> None:
    assert view.premise_key(closing.OUTSIDE_CALLS_BACK_ONLY_HANDED) == "outside-calls-back-only-handed"
    for name in (closing.OUTSIDE_RETURNS_OUTSIDE, panda_closing.RUNNER_RUNS_ONLY_SQL):
        assert view.premise_key(name) is None
    assert view.CLOSING_PREMISE_KEYS is closing.PREMISE_KEYS
    with pytest.raises(KeyError):
        view.premise_key("no-rule-of-this-name")


def test_a_reader_asks_of_a_rule_s_name_whether_it_is_an_assumption() -> None:
    for name in (closing.OUTSIDE_RETURNS_OUTSIDE, closing.OUTSIDE_CALLS_BACK_ONLY_HANDED,
                 panda_closing.RUNNER_RUNS_ONLY_SQL):  # fmt: skip
        assert view.is_assumption(name) is True
    for name in (closing.BUILTIN_RUNS_NO_CORPUS_CODE, closing.OBJECT_INIT_RUNS_NOTHING):
        assert view.is_assumption(name) is False
    # each rule is one of the two, so a name that is no assumption is one that Python guarantees
    assert {one.name for one in closing.rules() if not view.is_assumption(one.name)} == {
        one.name for one in closing.rules() if one.by == closing.PREMISE
    }
    with pytest.raises(KeyError):
        view.is_assumption("no-rule-of-this-name")


def test_every_rule_with_a_key_is_an_assumption() -> None:
    assert all(closing.rule(name).by == closing.ASSUMPTION for name in closing.PREMISE_KEYS)
    assert len(set(closing.PREMISE_KEYS.values())) == len(closing.PREMISE_KEYS)


def test_the_runner_s_text_says_that_it_may_commit() -> None:
    says = closing.rule(panda_closing.RUNNER_RUNS_ONLY_SQL).says
    assert "commit or roll" in says and "nothing else" not in says and "(Oracle)" in says
    # what is assumed and never read is named: the corpus's own code that runs inside an execute
    assert all(name in says for name in ("the driver's cursor", "WrappedCursor", "SQLDumper", "OutputTypeHandler"))


@pytest.mark.parametrize(("name", "sha256"), [
    ("outside_returns_outside", "0799f3809c6714d265cc12ffecc158e45e08fe39ef0ba6c500139b84c42676a0"),
    ("runner_runs_only_sql", "b01a40e196edd3db332d033e6c42be5aaacff5f4f4c6a6a1ed877314398e7f8b"),
    ("driver_talks_only_to_db", "ddf3631b4ce365d165cecb68c8211759f41f905b86d618c074872c007f602628"),
])  # fmt: skip
def test_the_texts_asked_to_be_premise_keys_are_held_word_for_word(name: str, sha256: str) -> None:
    assert hashlib.sha256(closing.rule(name).says.encode()).hexdigest() == sha256

