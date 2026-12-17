"""core.census and the stamp's `censuses` (M1 step 4a; the auditor's R530 / R532 / R533 / R534, the querier's
779ee08b): the record's form and its refusals, "no census" apart from "census found none", the three verdicts, and
B1 (derived_from within a dump's first 4,096 bytes)."""

from __future__ import annotations

import json

import pytest

from bamboo.codemap.core import census as C
from bamboo.codemap.core import store
from bamboo.codemap.core.models import MapFragment


def _census(name: str, **given) -> C.CensusStamp:  # type: ignore[no-untyped-def]
    forms = {C.MEMORY_PROFILE_TURNS: ("call",), C.SUFFIX_MAKERS: ("seeMem",), C.CHOSEN_NAME_LOADS: ("run_path",),
             C.MODULE_STORES: ("attribute store",), C.UNREAD_WRITERS: ("file-write",)}[name]  # fmt: skip
    fields = {"name": name, "over": C.OVER[name], "forms": forms, "boundary": C.BOUNDARIES[name], "count": 0,
              **({"hits": ()} if name != C.UNREAD_WRITERS else {"by_form": {}})}  # fmt: skip
    return C.CensusStamp(**{**fields, **given})


def _fragment(censuses) -> MapFragment:  # type: ignore[no-untyped-def]
    return MapFragment(map_id="panda", derived_from="source-root:/pin",
                       censuses=None if censuses is None else [C.census_json(one) for one in censuses])  # fmt: skip


def test_a_census_round_trips_with_its_hits_written_even_when_none():
    found = _census(C.MEMORY_PROFILE_TURNS, premises=(C.Verdict(C.MEMORY_PROFILING_OFF, C.HOLDS),))
    written = C.census_json(found)
    assert written["hits"] == [] and written["count"] == 0  # "none found" is written, never left out
    assert C.census_from_json(json.loads(json.dumps(written))) == found
    writers = _census(C.UNREAD_WRITERS, count=3, by_form={"file-write": 3})
    assert "hits" not in C.census_json(writers) and C.census_from_json(C.census_json(writers)) == writers
    assumed = _census(C.MEMORY_PROFILE_TURNS, premises=(C.Verdict(C.MEMORY_PROFILING_OFF, C.ASSUMED, 2),))
    assert C.census_from_json(C.census_json(assumed)) == assumed  # the state step 5's premises will take


@pytest.mark.parametrize("wrong", [
    {"name": "another census"},
    {"count": 1},  # not its hits' number
    {"hits": ({"module": "m.py", "line": 1, "form": "not a form of it"},), "count": 1},
    {"by_form": {"call": 0}},  # hits and by_form both
    {"premises": (C.Verdict(C.SUFFIX_MAKERS_READ, C.HOLDS),)},  # a premise resting on another census
    {"premises": (C.Verdict(C.MEMORY_PROFILING_OFF, "perhaps"),)},
    {"premises": (C.Verdict(C.MEMORY_PROFILING_OFF, C.ASSUMED),)},  # assumed without its count
    {"premises": (C.Verdict(C.MEMORY_PROFILING_OFF, C.HOLDS, 3),)},  # a count beside a decided verdict
    {"boundary": ()},
])
def test_a_census_not_of_its_own_form_is_refused(wrong):
    with pytest.raises(ValueError):
        if "name" in wrong:
            C.CensusStamp(wrong["name"], C.OVER_CORPUS, (), (), 0, ())
        else:
            _census(C.MEMORY_PROFILE_TURNS, **wrong)


def test_no_census_none_found_and_not_run_read_apart():
    """R532 / R534: absent -> None (no census); a census of count 0 -> its verdict (none found); a name missing from a
    present list -> None (not run)."""
    assert C.census_of(_fragment(None), C.MEMORY_PROFILE_TURNS) is None
    assert C.premise_of(_fragment(None), C.MEMORY_PROFILING_OFF) is None
    ran = _fragment([_census(C.MEMORY_PROFILE_TURNS, premises=(C.Verdict(C.MEMORY_PROFILING_OFF, C.HOLDS),))])
    held = C.census_of(ran, C.MEMORY_PROFILE_TURNS)
    assert held is not None and held.count == 0 and held.hits == ()
    assert C.premise_of(ran, C.MEMORY_PROFILING_OFF) == C.HOLDS
    assert C.census_of(ran, C.SUFFIX_MAKERS) is None and C.premise_of(ran, C.SUFFIX_MAKERS_READ) is None


def test_the_three_verdicts_read_back():
    hit = {"module": "pkg/m.py", "line": 3, "form": "call"}
    held = _fragment([
        _census(C.MEMORY_PROFILE_TURNS, count=1, hits=(hit,), premises=(C.Verdict(C.MEMORY_PROFILING_OFF, C.BROKEN),)),
        _census(C.SUFFIX_MAKERS, premises=(C.Verdict(C.SUFFIX_MAKERS_READ, C.HOLDS),)),
        _census(C.CHOSEN_NAME_LOADS, premises=(C.Verdict(C.MODULE_NAME, C.ASSUMED, 4),)),
    ])  # fmt: skip
    assert C.premise_of(held, C.MEMORY_PROFILING_OFF) == C.BROKEN
    assert C.premise_of(held, C.SUFFIX_MAKERS_READ) == C.HOLDS
    assert C.premise_of(held, C.MODULE_NAME) == C.ASSUMED
    assert C.census_of(held, C.CHOSEN_NAME_LOADS).premises[0].count == 4  # type: ignore[union-attr]


def test_a_dump_without_censuses_leaves_the_field_out_and_reads_none():
    text = store.factored_json(_fragment(None))
    assert '"censuses"' not in text
    assert C.census_of(MapFragment.model_validate_json(text), C.UNREAD_WRITERS) is None
    text = store.factored_json(_fragment([_census(C.UNREAD_WRITERS)]))
    assert C.census_of(MapFragment.model_validate_json(text), C.UNREAD_WRITERS) is not None


def test_derived_from_stays_in_the_dumps_first_bytes_and_a_dump_past_them_is_refused():
    """B1: the censuses come after derived_from, so a stamp of every census keeps it near the head; a fragment that
    pushes it past 4,096 bytes is refused at write."""
    stores = tuple({"module": "pkg/n.py", "line": i, "form": "attribute store", "target": "pkg/m.py", "name": "x",
                    "value_read": True} for i in range(500))  # fmt: skip
    big = _fragment([_census(C.MODULE_STORES, count=len(stores), hits=stores)])
    text = store.factored_json(big)
    assert len(text) > 4 * store.DERIVED_FROM_HEAD and store.derived_from_offset(text) < 100
    with pytest.raises(ValueError, match="B1"):
        store.factored_json(MapFragment(map_id="x" * store.DERIVED_FROM_HEAD, derived_from="source-root:/pin"))
    # R888: the keys-schema version a build stamps sits in the head too; one pushed past it is refused
    stamped = store.factored_json(big.model_copy(update={"keys_schema": "0.45.8"}))
    assert store.head_offset(stamped, "keys_schema") < 200
    pushed = MapFragment(map_id="m", derived_from="v", instance_record="x" * store.DERIVED_FROM_HEAD, keys_schema="1")
    with pytest.raises(ValueError, match="keys_schema begins"):
        store.factored_json(pushed)


def test_every_boundary_and_premise_key_has_its_text():
    assert {one for keys in C.BOUNDARIES.values() for one in keys} <= set(C.BOUNDARY_TEXTS)
    assert set(C.RESTS_ON) == set(C.PREMISE_KEYS) and set(C.RESTS_ON.values()) <= set(C.NAMES)
    assert set(C.OVER) == set(C.BOUNDARIES) == set(C.NAMES)
