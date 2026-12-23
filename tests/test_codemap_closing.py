"""The closing rules' registry and the premise keys of its rules (bamboo.codemap.core.closing; closing_names d1)."""

from __future__ import annotations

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


def test_every_rule_with_a_key_is_an_assumption() -> None:
    assert all(closing.rule(name).by == closing.ASSUMPTION for name in closing.PREMISE_KEYS)
    assert len(set(closing.PREMISE_KEYS.values())) == len(closing.PREMISE_KEYS)


def test_the_runner_s_text_says_that_it_may_commit() -> None:
    says = closing.rule(panda_closing.RUNNER_RUNS_ONLY_SQL).says
    assert "commit or roll" in says and "nothing else" not in says and "assumed of the driver's own" in says
