"""The closing rules' registry and the premise keys of its rules (bamboo.codemap.core.closing; closing_names d1)."""

from __future__ import annotations

import hashlib

import pytest

from bamboo.codemap.core import closing, view
from bamboo.codemap.panda import closing as panda_closing


def test_a_rule_s_premise_key_is_the_one_the_specs_name_and_none_where_none_is() -> None:
    assert view.premise_key(closing.OUTSIDE_CALLS_BACK_ONLY_HANDED) == "outside-calls-back-only-handed"
    assert view.premise_key(closing.OUTSIDE_RETURNS_OUTSIDE) == "outside-returns-outside"
    assert view.premise_key(panda_closing.RUNNER_RUNS_ONLY_SQL) == "runner-runs-only-sql"
    assert view.premise_key(panda_closing.DRIVER_TALKS_ONLY_TO_DB) == "driver-talks-only-to-db"
    # the assumptions with none: an answer that rests on one is withheld
    assumed = {one.name for one in closing.rules() if view.is_assumption(one.name)}
    assert {name for name in assumed if view.premise_key(name) is None} == {
        "no_runtime_methods", "queue_given_back", "runner_runs_callers_sql", "runner_runs_callees_sql",
        "select_reads_only",
    }  # fmt: skip
    assert view.premise_key(closing.BUILTIN_RUNS_NO_CORPUS_CODE) is None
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
    assert closing.PREMISE_KEYS == {one.name: one.key for one in closing.rules() if one.key is not None}
    assert all(key == name.replace("_", "-") for name, key in closing.PREMISE_KEYS.items())


def test_a_key_is_refused_for_what_python_guarantees_and_where_another_rule_has_it(monkeypatch) -> None:
    monkeypatch.setattr(closing, "_RULES", dict(closing._RULES))
    monkeypatch.setattr(closing, "PREMISE_KEYS", dict(closing.PREMISE_KEYS))
    before = dict(closing.PREMISE_KEYS)
    with pytest.raises(ValueError, match="a premise needs no key"):
        closing.register("one", closing.PREMISE, "says", "one")
    with pytest.raises(ValueError, match="another rule has that key"):
        closing.register("one", closing.ASSUMPTION, "says", "outside-returns-outside")
    assert closing.PREMISE_KEYS == before and "one" not in {rule.name for rule in closing.rules()}
    held = closing.rule(closing.OUTSIDE_RETURNS_OUTSIDE)
    assert closing.register(held.name, held.by, held.says, held.key) == held  # the same rule again
    with pytest.raises(ValueError, match="held already"):
        closing.register(held.name, held.by, held.says)  # the same words with no key are another rule
    assert closing.PREMISE_KEYS == before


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
def test_the_approved_texts_of_the_keys_are_held_word_for_word(name: str, sha256: str) -> None:
    assert hashlib.sha256(closing.rule(name).says.encode()).hexdigest() == sha256

