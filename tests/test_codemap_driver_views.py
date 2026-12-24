"""The views DRIVER's positive list reads off a dump (the querier's 3.15.81 / 3.15.85, contract v0.10.6): each census
premise key's verdict on the stamp (census_premise_of), the keys a reader may ask (CENSUS_PREMISE_KEYS), and the
premise facts the build was handed (premise_facts_of), all read from the fragment alone."""

from __future__ import annotations

import pytest

from bamboo.codemap.core import census as C
from bamboo.codemap.core import unheld as U
from bamboo.codemap.core import view
from bamboo.codemap.core.models import MapFragment
from bamboo.codemap.panda import view as panda_view

_ANSWER = {"name": "relayed.md", "sha256": "a" * 64}
_ENTRY = {"key": "mcp-dated", "source": "T", "as_of": "2026-12-18T12:17:00Z", "agrees_with": [], "answers": [_ANSWER],
          "classes": [], "unresolved": [], "pins": [{"path": "pandaserver/pandamcp/mcp_main.py", "sha256": "b" * 64}]}


def _fragment(**fields) -> MapFragment:  # type: ignore[no-untyped-def]
    return MapFragment(map_id="panda", derived_from="source-root:/pin", **fields)


def _facts(*entries: dict) -> MapFragment:
    return _fragment(premise_facts={"file": "facts.json", "sha256": "1" * 64, "premises": list(entries)})


def test_published_in_both_views():
    assert panda_view.CENSUS_PREMISE_KEYS is view.CENSUS_PREMISE_KEYS is C.PREMISE_KEYS
    assert panda_view.census_premise_of is view.census_premise_of is C.premise_of
    assert panda_view.premise_facts_of is view.premise_facts_of
    assert panda_view.StatedFact is view.StatedFact


def test_a_census_premise_verdict_and_none_where_its_census_is_missing():
    stamp = C.CensusStamp(C.UNHELD_REFERENCES, C.OVER[C.UNHELD_REFERENCES], U.FORMS,
                          C.BOUNDARIES[C.UNHELD_REFERENCES], 0, hits=(),
                          premises=(C.Verdict(C.CALLERS_SEEN, C.HOLDS),))  # fmt: skip
    assert view.census_premise_of(_fragment(censuses=[C.census_json(stamp)]), C.CALLERS_SEEN) == C.HOLDS
    assert view.census_premise_of(_fragment(censuses=[]), C.CALLERS_SEEN) is None  # the census did not run
    assert view.census_premise_of(_fragment(), C.CALLERS_SEEN) is None  # no censuses recorded
    with pytest.raises(ValueError, match="is none of"):
        view.census_premise_of(_fragment(censuses=[]), "mcp-dated")  # a premise_facts key is not a census key


def test_the_stamped_premise_facts_by_key_and_none_without_them():
    got = view.premise_facts_of(_facts(_ENTRY))
    assert got == {"mcp-dated": view.StatedFact("T", "2026-12-18T12:17:00Z", (("relayed.md", "a" * 64),))}
    assert got["mcp-dated"].since is None  # a dump older than 0.45.45 says nothing of a start
    for start in ("", "2026-12-14T00:00:00Z"):
        read = view.premise_facts_of(_facts({**_ENTRY, "since": start}))
        assert read is not None and read["mcp-dated"].since == start
    assert view.premise_facts_of(_fragment()) is None
    assert view.premise_facts_of(_facts()) == {}
    with pytest.raises(TypeError, match="not a dict"):
        view.premise_facts_of({"premise_facts": None})  # type: ignore[arg-type]


@pytest.mark.parametrize("broken", [
    {"source": "X"}, {"as_of": ""}, {"answers": []}, {"answers": [{"name": "a", "sha256": "A" * 64}]}, {"key": ""},
])  # fmt: skip
def test_an_entry_breaking_the_input_form_is_refused(broken: dict):
    with pytest.raises(ValueError, match="premise_facts entry"):
        view.premise_facts_of(_facts({**_ENTRY, **broken}))


def test_a_key_twice_is_refused():
    with pytest.raises(ValueError, match="twice"):
        view.premise_facts_of(_facts(_ENTRY, _ENTRY))
