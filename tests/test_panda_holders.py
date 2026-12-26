"""Which def holds a print, and which a write, by the records' own scopes (M9 stage 3)."""

from types import SimpleNamespace
from typing import Any

import pytest

from bamboo.codemap.core.keys import DefKey, Module, SiteKey, Span, to_json
from bamboo.codemap.core.models import KEYS_SCHEMA
from bamboo.codemap.panda.holders import Holders, HoldersMissing
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")
F, G = DefKey(M, "Jobs.f"), DefKey(M, "Jobs.f", 1)
BODY = {"module_body": to_json(M)}


def _site(line: int, col: int = 8) -> SiteKey:
    return SiteKey(Span(M, line, col, line, col + 9), "call")


def _print(site: SiteKey, scope: Any) -> dict[str, Any]:
    return {"site": to_json(site), "scope": to_json(scope) if isinstance(scope, DefKey) else scope}


def test_a_def_s_prints_come_in_source_order_each_call_once():
    held = Holders([_print(_site(9), F), _print(_site(5, 30), F), _print(_site(5), F), _print(_site(9), F),
                    _print(_site(20), G), _print(_site(1), BODY)], [])  # fmt: skip
    assert held.prints_of(F) == [_site(5), _site(5, 30), _site(9)]
    assert held.prints_of(G) == [_site(20)]  # another def of the name
    assert held.prints_of(DefKey(M, "Jobs.none")) == []


def test_the_writers_are_the_defs_that_the_writes_stand_in():
    held = Holders([], [{"scope": to_json(F)}, {"scope": to_json(F)}, {"scope": BODY}])
    assert held.write_holders() == {F}
    held.write_holders().clear()
    assert held.write_holders() == {F}


def test_a_dump_that_says_nothing_of_a_def_is_refused():
    """An empty list would read as: no def prints or writes."""
    held = {"print_sites": [_print(_site(5), F)], "writes": [{"scope": to_json(G)}], "defs": [{}]}
    read = Holders.of_fragment(SimpleNamespace(keys_schema=KEYS_SCHEMA, **held))
    assert (read.prints_of(F), read.write_holders()) == ([_site(5)], {G})
    for version, defs in (("0.45.52", [{}]), (None, [{}]), (KEYS_SCHEMA, [])):
        with pytest.raises(HoldersMissing):
            Holders.of_fragment(SimpleNamespace(**{**held, "keys_schema": version, "defs": defs}))
