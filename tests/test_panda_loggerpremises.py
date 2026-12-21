"""panda.loggers.logger_premises (spec 11.3 v0.45.20; the querier's 3.15.87, the auditor's R1377 / R1379): the record
premises of every Logger record the chain from a key reads -- the record, then its complete ``wraps`` through
wrappers of wrappers, each record once, to the names depth -- from the dump's records alone."""

from __future__ import annotations

from dataclasses import replace

import pytest

from bamboo.codemap.core import census as C
from bamboo.codemap.core import expr as E
from bamboo.codemap.core.keys import Module, SiteKey, Span
from bamboo.codemap.panda import loggers as L
from bamboo.codemap.panda.logfiles import LogFilesReader
from bamboo.codemap.panda.view import logger_premises
from tests.codemap_roots import FIXTURE

_MODULE = Module(FIXTURE, "pkg/m.py")
_GLOBAL = (C.MODULE_STORES_SEEN,)
_CALLERS = (C.CALLERS_SEEN,)


def _site(line: int) -> SiteKey:
    return SiteKey(Span(_MODULE, line, 0, line, 30), "call")


def _maker(line: int, premises: tuple = ()) -> L.Logger:
    return L.Logger(_site(line), "getLogger", E.Constant(f"m{line}", "str"), E.Template("concat", ()), (), (),
                    premises=premises)  # fmt: skip


def _wrapper(line: int, wraps: tuple, premises: tuple = (), stand_in: str = "") -> L.Logger:
    unread = (("name", "through wraps"), *((("wraps", stand_in),) if stand_in else ()))
    return L.Logger(_site(line), "LogWrapper", None, E.Template("concat", (E.Literal("x "),)), wraps, unread,
                    premises=premises)  # fmt: skip


def test_a_chain_of_three_names_every_record_s_premises_in_the_census_order():
    records = L.by_key([_maker(1, _GLOBAL), _wrapper(2, (_site(1),), _CALLERS), _wrapper(3, (_site(2),))])
    assert logger_premises(_site(3), records) == (C.MODULE_STORES_SEEN, C.CALLERS_SEEN)
    assert logger_premises(_site(2), records) == (C.MODULE_STORES_SEEN, C.CALLERS_SEEN)
    assert logger_premises(_site(1), records) == _GLOBAL
    assert logger_premises(_site(1), L.by_key([_maker(1)])) == ()


def test_each_key_once_where_two_wrappers_share_a_maker():
    records = L.by_key([_maker(1, _CALLERS), _wrapper(2, (_site(1),), _CALLERS), _wrapper(3, (_site(1),), _GLOBAL),
                        _wrapper(4, (_site(2), _site(3)))])  # fmt: skip
    assert logger_premises(_site(4), records) == (C.MODULE_STORES_SEEN, C.CALLERS_SEEN)


def test_a_stand_in_wraps_ends_its_branch_with_the_record_s_own():
    """A stand-in list is not every path: its keys are not read, the record's own premises are."""
    records = L.by_key([_maker(1, _GLOBAL), _wrapper(2, (_site(1),), _CALLERS, stand_in="caller unresolved"),
                        _wrapper(3, (_site(2),))])  # fmt: skip
    assert logger_premises(_site(2), records) == _CALLERS
    assert logger_premises(_site(3), records) == _CALLERS


def test_a_record_two_paths_reach_is_read_by_the_shorter():
    """Breadth first: 5 wraps 3 then 4, 4 wraps 3 -- read by 4 first, 3 would have one wrapper less to go and 1 would
    be cut; read by 5's own link it reaches 1 within the depth."""
    records = L.by_key([_maker(1, _GLOBAL), _wrapper(2, (_site(1),)), _wrapper(3, (_site(2),)),
                        _wrapper(4, (_site(3),)), _wrapper(5, (_site(3), _site(4)))])  # fmt: skip
    assert logger_premises(_site(5), records, depth=3) == _GLOBAL
    assert logger_premises(_site(4), records, depth=2) == ()


def test_a_key_with_no_record_past_the_first_ends_its_branch():
    records = L.by_key([_maker(1, _GLOBAL), _wrapper(2, (_site(7), _site(1)), _CALLERS)])
    assert logger_premises(_site(2), records) == (C.MODULE_STORES_SEEN, C.CALLERS_SEEN)


def test_a_cycle_reads_each_record_once():
    records = L.by_key([_wrapper(2, (_site(3),), _GLOBAL), _wrapper(3, (_site(2),), _CALLERS)])
    assert logger_premises(_site(2), records) == (C.MODULE_STORES_SEEN, C.CALLERS_SEEN)
    assert L.logger_names(_site(2), records) is None  # logger_names reads the same cycle as unknown


def test_the_depth_cuts_where_logger_names_cuts():
    """The chain logger_names reads: *depth* wrappers below the first, a maker under the last still read."""
    reached = [_maker(1, _GLOBAL), *(_wrapper(line, (_site(line - 1),)) for line in range(2, 2 + L.NAMES_DEPTH))]
    top = _site(1 + L.NAMES_DEPTH)
    assert logger_premises(top, L.by_key(reached)) == _GLOBAL and L.logger_names(top, L.by_key(reached)) is not None
    past = L.by_key([*reached, _wrapper(2 + L.NAMES_DEPTH, (top,))])
    over = _site(2 + L.NAMES_DEPTH)
    assert logger_premises(over, past) == () and L.logger_names(over, past) is None
    assert logger_premises(over, past, depth=L.NAMES_DEPTH + 1) == _GLOBAL


def test_a_logger_record_refuses_a_key_the_census_does_not_list():
    """No record holds one today: made in the build or read from a dump, a Logger refuses a premise
    census.PREMISE_KEYS does not list."""
    unlisted = "instance-stores-seen"  # not listed yet; it becomes a key only with its census
    assert unlisted not in C.PREMISE_KEYS
    with pytest.raises(ValueError, match="census premise keys"):
        _maker(1, (unlisted,))
    with pytest.raises(ValueError, match="census premise keys"):
        L.logger_from_json({**L.logger_json(_maker(1)), "premises": [unlisted]})


def test_a_key_the_census_does_not_list_is_kept_after_the_listed_ones():
    """R1385 2 (the querier's question): the order never drops a key -- one the list does not name follows the listed
    ones, in the order read (the first key's record first), so a binding cannot lose it silently."""
    top = _wrapper(3, (_site(2),), _CALLERS)
    middle = _wrapper(2, (_site(1),))
    maker = _maker(1, _GLOBAL)
    object.__setattr__(top, "premises", (C.CALLERS_SEEN, "z-unlisted"))  # planted past the record's own check
    object.__setattr__(maker, "premises", ("a-unlisted", C.MODULE_STORES_SEEN))
    got = logger_premises(_site(3), L.by_key([top, middle, maker]))
    assert got == (C.MODULE_STORES_SEEN, C.CALLERS_SEEN, "z-unlisted", "a-unlisted")


class _Asked(dict):
    """A Logger mapping that notes every key a walk asks it for."""

    def __init__(self, records: dict) -> None:
        super().__init__(records)
        self.asked: set = set()

    def get(self, key, default=None):  # type: ignore[no-untyped-def,override]
        self.asked.add(key)
        return super().get(key, default)


class _Chain:
    """logfiles' own chain walk (LogFilesReader._chain) over a mapping, without a fragment."""

    _chain = LogFilesReader._chain

    def __init__(self, loggers: dict) -> None:
        self.loggers = loggers


def test_the_records_read_are_those_logger_names_and_the_files_chain_read():
    """R1385 1: on a graph with a diamond (4 wraps 2 and 3, both wrap 1) and a long and a short path to one maker (4
    wraps 7 directly and through 5 and 6), names complete, logger_premises reads exactly the records _names and
    logfiles._chain read for the same key -- and no record off the graph."""
    records = L.by_key([_maker(1, _GLOBAL), _wrapper(2, (_site(1),)), _wrapper(3, (_site(1),), _CALLERS),
                        _wrapper(5, (_site(6),)), _wrapper(6, (_site(7),)), _maker(7),
                        _wrapper(4, (_site(2), _site(3), _site(5), _site(7))), _maker(9, _CALLERS)])  # fmt: skip
    walks = {}
    for name, walk in (("premises", lambda m: logger_premises(_site(4), m)),
                       ("names", lambda m: L.logger_names(_site(4), m)),
                       ("line names", lambda m: L.line_names_of_logger(_site(4), m)),
                       ("files chain", lambda m: _Chain(m)._chain(_site(4))[0])):  # fmt: skip
        asked = _Asked(records)
        assert walk(asked) is not None, name
        walks[name] = asked.asked
    assert walks["premises"] == {_site(line) for line in (1, 2, 3, 4, 5, 6, 7)}
    assert walks["names"] == walks["line names"] == walks["files chain"] == walks["premises"]
    assert logger_premises(_site(4), records) == (C.MODULE_STORES_SEEN, C.CALLERS_SEEN)


def _asked(walk, records: dict) -> set:  # type: ignore[no-untyped-def]
    asked = _Asked(records)
    walk(asked)
    return asked.asked


def test_a_record_null_for_another_reason_ends_its_branch_as_the_readers_do():
    """R1394: a record whose name is null for a reason other than "through wraps" is not followed, even with a
    complete wraps -- _names and logfiles' chain stop there too, so the three read the same one record."""
    nameless = L.Logger(_site(2), "setup_logger", None, E.Template("concat", ()), (_site(1),),
                        (("name", "no name argument"),), premises=_CALLERS)  # fmt: skip
    records = L.by_key([_maker(1, _GLOBAL), nameless])
    assert logger_premises(_site(2), records) == _CALLERS
    walks = [lambda m: logger_premises(_site(2), m), lambda m: L.logger_names(_site(2), m),
             lambda m: _Chain(m)._chain(_site(2))]  # fmt: skip
    assert [_asked(walk, records) for walk in walks] == [{_site(2)}] * 3


def test_a_wrapper_that_may_fall_back_is_read_through_as_the_files_chain_reads_it():
    """R1394: a wrapper whose maker may print through a default logger (MsgWrapper, its body not read): _names gives
    unknown before reading its wraps, logfiles' chain reads them -- logger_premises reads what the chain reads."""
    unread = (("name", "through wraps"), ("prefix", "maker body not read"))
    falls_back = L.Logger(_site(2), "MsgWrapper", None, None, (_site(1),), unread, premises=_CALLERS)
    records = L.by_key([_maker(1, _GLOBAL), falls_back])
    assert logger_premises(_site(2), records) == (C.MODULE_STORES_SEEN, C.CALLERS_SEEN)
    assert L.logger_names(_site(2), records) is None
    assert _asked(lambda m: L.logger_names(_site(2), m), records) == {_site(2)}
    chain = _asked(lambda m: _Chain(m)._chain(_site(2)), records)
    assert _asked(lambda m: logger_premises(_site(2), m), records) == chain == {_site(1), _site(2)}


def test_none_where_the_first_key_has_no_record():
    assert logger_premises(_site(9), L.by_key([_maker(1, _GLOBAL)])) is None


def test_published_beside_logger_names():
    assert logger_premises is L.logger_premises
    records = L.by_key([replace(_maker(1), premises=_CALLERS)])
    assert logger_premises(_site(1), records) == _CALLERS
