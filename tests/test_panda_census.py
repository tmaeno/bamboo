"""panda.censusbuild: the stamp's five censuses of a build (M1 step 4a; the auditor's R530 / R532 / R533 / R534) --
each written with its forms and boundary, hits ``[]`` where none, the verdicts holds / broken / assumed -- and the
strict xfail holding step 5's ``module-stores-seen`` (R532 3)."""

from __future__ import annotations

from pathlib import Path

import pytest

from bamboo.codemap.core import census as C
from bamboo.codemap.core import expr as E
from bamboo.codemap.core import prints as P
from bamboo.codemap.core.keys import Module, Span
from bamboo.codemap.core.models import MapFragment
from bamboo.codemap.core.rebound import ModuleStore
from bamboo.codemap.panda import censusbuild as CB
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")


def _span(line: int) -> Span:
    return Span(M, line, 0, line, 1)


def _stamped(**given) -> MapFragment:  # type: ignore[no-untyped-def]
    inputs = {"profile_turns": (), "suffix_hits": (), "suffix_makers_read": True, "corpus_loads": (),
              "past_loads": (), "wsgi": (), "module_stores": (), "writers": (), **given}  # fmt: skip
    stamps = CB.stamps(**inputs)
    assert [one.name for one in stamps] == list(C.NAMES)
    return MapFragment(map_id="panda", derived_from="source-root:/pin", censuses=[C.census_json(one) for one in stamps])


def test_a_build_with_no_hits_writes_every_census_with_none_found():
    held = _stamped()
    for name in C.NAMES:
        census = C.census_of(held, name)
        assert census is not None and census.count == 0, name
        assert census.boundary == C.BOUNDARIES[name] and census.over == C.OVER[name]
    assert held.censuses is not None and all(one.get("hits", None) == [] for one in held.censuses[:4])
    assert C.premise_of(held, C.MEMORY_PROFILING_OFF) == C.HOLDS
    assert C.premise_of(held, C.SUFFIX_MAKERS_READ) == C.HOLDS
    assert C.premise_of(held, C.MODULE_NAME) == C.HOLDS
    assert C.census_of(held, C.UNREAD_WRITERS).premises == ()  # type: ignore[union-attr]  # none rests on it (E1)


@pytest.mark.parametrize(("given", "key"), [
    ({"profile_turns": [(M, 3, "call")]}, C.MEMORY_PROFILING_OFF),
    ({"suffix_hits": [(M, 4, "partial")], "suffix_makers_read": False}, C.SUFFIX_MAKERS_READ),
    ({"past_loads": [(M, 5, "run_path")]}, C.MODULE_NAME),
])
def test_a_hit_against_a_premise_breaks_it(given, key):
    assert C.premise_of(_stamped(**given), key) == C.BROKEN


def test_a_suffix_maker_hit_the_build_reads_keeps_b():
    """(b) rests on whether each hit is read as a maker call, not on the count."""
    held = _stamped(suffix_hits=[(M, 331, "seeMem")])
    assert C.census_of(held, C.SUFFIX_MAKERS).count == 1  # type: ignore[union-attr]
    assert C.premise_of(held, C.SUFFIX_MAKERS_READ) == C.HOLDS


def test_the_wsgi_scripts_are_named_not_hits():
    held = C.census_of(_stamped(wsgi={"pkg/server/panda.py"}), C.CHOSEN_NAME_LOADS)
    assert held is not None and held.named == ("pkg/server/panda.py",) and held.count == 0


def test_module_stores_carry_target_name_and_whether_the_value_is_read():
    stores = [ModuleStore(M, 7, "attribute store", "pkg/n.py", "_logger", _span(7)),
              ModuleStore(M, 9, "loop or with target", "pkg/n.py", "x", None)]  # fmt: skip
    held = C.census_of(_stamped(module_stores=stores), C.MODULE_STORES)
    assert held is not None and held.count == 2 and [dict(one) for one in held.hits or ()] == [
        {"module": "pkg/m.py", "line": 7, "form": "attribute store", "target": "pkg/n.py", "name": "_logger",
         "value_read": True},
        {"module": "pkg/m.py", "line": 9, "form": "loop or with target", "target": "pkg/n.py", "name": "x",
         "value_read": False},
    ]  # fmt: skip


def test_unread_writers_are_counted_by_form_with_no_premise():
    """The harness's E1 / R539: step 5 counts a write to an unknown path for every file, so no premise covers it."""
    writers = [P.UnreadWriter(_span(1), "file-write", target=E.Constant("/var/log/panda/x.log", "str", span=_span(1))),
               P.UnreadWriter(_span(2), "file-write", target=E.Name("path", span=_span(2))),
               P.UnreadWriter(_span(3), "stream-write", target=E.Name("sys.stderr", span=_span(3)))]  # fmt: skip
    held = C.census_of(_stamped(writers=writers), C.UNREAD_WRITERS)
    assert held is not None and held.hits is None and dict(held.by_form or {}) == {"file-write": 2,
                                                                                  "stream-write": 1}  # fmt: skip
    assert held.premises == ()


@pytest.mark.xfail(strict=True, reason="step 5: module-stores-seen on the PrintSite record (11.1 field; R532 3)")
def test_a_print_through_a_module_global_names_the_module_stores_premise(tmp_path: Path):
    """The lock on R532 3: a print whose Logger is read through a module global is complete only for the stores the
    module-stores census sees, so its record carries ``module-stores-seen``.  Step 5 adds it; this then passes."""
    from tests.test_panda_rebound import _M, _build, _line

    _stores, _loggers, found, _unread = _build(tmp_path / "pkg", {"m.py": _M})
    (record,) = [one for one in found if one.key.site.span.line == _line('_logger.debug("direct")')]
    assert "module-stores-seen" in getattr(record, "premises", ())


def test_a_premise_key_has_one_text_in_the_stamp_and_in_names():
    """R543: loggers.PREMISE_TEXTS and core.census.PREMISE_TEXTS agree on every key both hold (module-name)."""
    from bamboo.codemap.panda import loggers as L

    shared = set(L.PREMISE_TEXTS) & set(C.PREMISE_TEXTS)
    assert shared == {C.MODULE_NAME} and all(L.PREMISE_TEXTS[one] == C.PREMISE_TEXTS[one] for one in shared)
