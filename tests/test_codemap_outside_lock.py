"""The outside-call lock (design x13_cx/p228/M2/step7/design_outside_lock.d5.md, agreed R1353): the stops A / R / U /
B / P (:mod:`bamboo.codemap.core.callbacks`), the build guard over the tie / print / handed / unread builds
(:mod:`bamboo.codemap.core.callerswatch`, the harness's condition 1), and the boundary text and the names published
for readers (condition 3; the querier's P-e and DRIVER)."""

from __future__ import annotations

import ast
import json
import textwrap
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import pytest

from bamboo.codemap.core import callbacks, view
from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import census as C
from bamboo.codemap.core import rebound as RB
from bamboo.codemap.core import unheld as U
from bamboo.codemap.core.callerswatch import OFF, CallersRefused, CallersWatch, watch_of
from bamboo.codemap.core.callsites import Builder, def_json, defs_in_order, site_json
from bamboo.codemap.core.keys import DefKey, Module
from bamboo.codemap.core.models import MapFragment
from bamboo.codemap.panda import handedbuild as HB
from bamboo.codemap.panda import loggerbuild as LB
from bamboo.codemap.panda import printbuild as PB
from bamboo.codemap.panda import unreadbuild as UB
from tests.codemap_roots import FIXTURE, fixture_roots
from tests.test_panda_handed import _M, _N, _O, _Q, _R

PACKAGE = "pkg"
M = Module(FIXTURE, f"{PACKAGE}/m.py")

_CLASSES = """\
import cmd
import logging
import threading
from somewhere_unread import Mystery


def make():
    return object


_Base = make()


class Handler(logging.Handler):
    def emit(self, record):
        pass

    def helper(self):
        pass


class Worker(threading.Thread):
    def run(self):
        pass

    def step(self):
        pass


class Shell(cmd.Cmd):
    def do_x(self, arg):
        pass


class Odd(Mystery):
    def m(self):
        pass


class Unread(_Base):
    def n(self):
        pass


class Err(Exception):
    def describe(self):
        pass


class Base:
    def shared(self):
        pass


class Sub(Base, cmd.Cmd):
    pass


class Holder:
    @property
    def value(self):
        return 1

    @value.setter
    def value(self, new):
        pass

    def plain(self):
        pass

    def __len__(self):
        return 0


def free():
    return Holder().plain()
"""


def _calls(root: Path, files: dict[str, str]) -> calls_mod.Calls:
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    for name, source in files.items():
        (root / name).write_text(textwrap.dedent(source))
    return calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))


@pytest.fixture(scope="module")
def classes(tmp_path_factory: pytest.TempPathFactory) -> calls_mod.Calls:
    return _calls(tmp_path_factory.mktemp("lock") / PACKAGE, {"m.py": _CLASSES})


def _def(name: str) -> DefKey:
    return DefKey(M, name, 0)


# --- the stops ---


def test_each_part_gains_its_stop_and_a_definition_takes_the_first_part(classes: calls_mod.Calls) -> None:
    found, counts = callbacks.stops(classes)
    by_name: dict[str, list[str]] = {}
    for key, held in found.items():
        by_name.setdefault(key.qualname, []).extend(one for one in held if one not in by_name.get(key.qualname, []))
    over = callbacks.OVER
    assert by_name == {
        "Handler.emit": [f"{callbacks.OVERRIDES}logging.Handler.emit"],  # A
        "Handler.helper": [f"{over}logging.Handler"],  # B
        "Worker.run": [f"{callbacks.OVERRIDES}threading.Thread.run"],  # A first, R beside it
        "Worker.step": [f"{over}threading.Thread"],
        "Shell.do_x": [f"{over}cmd.Cmd"],  # a computed-name method, no table
        "Odd.m": [f"{over}somewhere_unread.Mystery"],  # an import the map reads, its module not found
        "Unread.n": [callbacks.BASE_NOT_READ],  # U: a base bound to a call's value
        "Base.shared": [f"{over}cmd.Cmd"],  # inherited: a method an object of Sub runs
        "Holder.value": [callbacks.ACCESSOR],  # P: the getter and the setter
    }
    assert sum(1 for key in found if key.qualname == "Holder.value") == 2
    # a builtin base, a plain class's method, a dunder and a function stay out
    assert not {"Err.describe", "Holder.plain", "Holder.__len__", "free"} & set(by_name)
    assert counts["R"] == 1 and counts["R (first)"] == 0 and counts["U (first)"] == 1 and counts["set"] == len(found)
    assert not any(one.startswith("request:") for held in found.values() for one in held)  # premise_drop keeps them


def test_the_reader_of_outside_bases_tells_not_read_from_none(classes: calls_mod.Calls) -> None:
    def read(name: str) -> tuple[frozenset, bool]:
        held = classes.definition(_def(name))
        assert held is not None and isinstance(held[1], ast.ClassDef)
        return classes.types.outside_bases_read(held[0], held[1])

    assert read("Err") == (frozenset({("builtins", "Exception")}), False)
    assert read("Holder") == (frozenset(), False)
    assert read("Unread") == (frozenset(), True)
    assert read("Sub") == (frozenset({("cmd", "Cmd")}), False)
    held = classes.definition(_def("Err"))
    assert held is not None and isinstance(held[1], ast.ClassDef)
    assert classes.types.outside_bases(held[0], held[1]) is None


def test_the_stops_stop_callers_of_and_survive_the_dump_and_a_held_mcp_status(classes: calls_mod.Calls) -> None:
    import bamboo.codemap.panda.view  # noqa: F401 -- registers mcp-dated's rule
    from bamboo.codemap.panda import dispatch

    found = Builder(classes, classes.index).build()
    index = classes.index
    built = view.Sites(found, index, unheld={})
    built.unnamed = callbacks.stops(classes)[0]
    rows, defs = [site_json(one) for one in found], [def_json(one) for one in defs_in_order(index)]
    hand_ins = json.loads(json.dumps(view.hand_ins_json(built, {dispatch.MCP_DATED: "held"})))
    read = view.sites_from_dump(rows, defs, index, unheld={}, hand_ins=hand_ins)
    for sites in (built, read):
        shell = sites.callers_of(_def("Shell.do_x"))
        assert not shell.complete and f"{callbacks.OVER}cmd.Cmd" in shell.stops and shell.premises == ()
        plain = sites.callers_of(_def("Holder.plain"))  # the control: called once, by free
        assert plain.complete and len(plain.calls) == 1


# --- the build guard ---


def _builds(root: Path, files: dict[str, str], watched: bool):  # type: ignore[no-untyped-def]
    calls = _calls(root, files)
    builder = Builder(calls, calls.index)
    found = builder.build()
    flow = view.FlowView(calls.index)
    trees = list(calls.index.trees.items())
    stores = RB.module_stores(trees, [module.path for module, _ in trees], [module for module, _ in trees])
    hits, _figures = U.unheld_references(trees, [], calls.index, calls.typed.mro, found, builder.handed_nothing,
                                         stores)  # fmt: skip
    forms = U.by_def(hits)
    sites = view.Sites(found, calls.index, unheld=forms)
    walk = LB.WrapsWalk(flow, sites, lambda cls: (cls,), unheld=forms)
    watch = CallersWatch(sites).install() if watched else None
    loggers = LB.LoggerBuilder(flow, sites, walk).build()
    prints = PB.build(flow, sites, walk, loggers)
    handed = HB.build(flow, sites, walk, prints, forms)
    unread = UB.build(flow, sites, walk, loggers, calls.typed, stores, Counter())
    return watch, sites, walk, (loggers, prints, handed, unread)


_FILES = {"m.py": _M, "n.py": _N, "o.py": _O, "q.py": _Q, "r.py": _R}


def test_the_four_builds_pass_the_guard_and_build_the_same_records(tmp_path):
    watch, sites, walk, records = _builds(tmp_path / "on" / PACKAGE, _FILES, watched=True)
    assert watch is not None and watch.reads  # the fixture's walks read callers
    watch.check_attributed(range(len(watch.reads)), "the builds")
    watch.check_census(walk.read_callers, "the builds")
    watch.uninstall()
    assert watch_of(sites) is OFF and "callers_of" not in vars(sites)
    _none, _sites, _walk, unwatched = _builds(tmp_path / "off" / PACKAGE, _FILES, watched=False)
    assert [[repr(one) for one in held] for held in records] == [[repr(one) for one in held] for held in unwatched]


def test_a_walk_read_that_sets_no_flag_refuses_the_build(tmp_path, monkeypatch):
    parameter = LB.WrapsWalk._parameter

    def flagless(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        reached = parameter(self, *args, **kwargs)
        reached.through_callers = False  # a new path forgetting to say it read callers
        return reached

    monkeypatch.setattr(LB.WrapsWalk, "_parameter", flagless)
    with pytest.raises(CallersRefused, match="a walk read callers and does not say so"):
        _builds(tmp_path / PACKAGE, _FILES, watched=True)


def test_a_record_built_on_a_read_without_callers_seen_refuses_the_build(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "record_premises", lambda through_global, through_callers: ())
    with pytest.raises(CallersRefused, match="names no callers-seen"):
        _builds(tmp_path / PACKAGE, _FILES, watched=True)


def test_a_direct_read_beside_the_walks_refuses(tmp_path, monkeypatch):
    """A builder reading a definition's callers itself, outside any record's frame (a planted path)."""
    build = PB.build

    def reading(flow, sites, walk, loggers, *args, **kwargs):  # type: ignore[no-untyped-def]
        sites.callers_of(DefKey(M, "show", 0))
        return build(flow, sites, walk, loggers, *args, **kwargs)

    monkeypatch.setattr(PB, "build", reading)
    watch, _sites, _walk, _records = _builds(tmp_path / PACKAGE, _FILES, watched=True)
    assert watch is not None
    with pytest.raises(CallersRefused, match="outside any record's frame"):
        watch.check_attributed(range(len(watch.reads)), "the builds")


def test_a_handed_record_reading_another_definition_refuses(tmp_path, monkeypatch):
    record = HB._record

    def wider(flow, sites, walk, def_, param, unheld):  # type: ignore[no-untyped-def]
        callers_of = sites.callers_of

        def both(key):  # type: ignore[no-untyped-def]
            if key == def_:
                callers_of(DefKey(M, "two", 0))
            return callers_of(key)

        sites.callers_of = both
        try:
            return record(flow, sites, walk, def_, param, unheld)
        finally:
            sites.callers_of = callers_of

    monkeypatch.setattr(HB, "_record", wider)
    with pytest.raises(CallersRefused, match="besides its own"):
        _builds(tmp_path / PACKAGE, _FILES, watched=True)


def test_a_read_the_unheld_census_does_not_check_refuses(tmp_path):
    watch, sites, walk, _records = _builds(tmp_path / PACKAGE, _FILES, watched=True)
    assert watch is not None
    unchecked = DefKey(M, "local_truth", 0)
    assert unchecked not in walk.read_callers
    with watch.record():
        sites.callers_of(unchecked)
    with pytest.raises(CallersRefused, match="the unheld census does not check"):
        watch.check_census(walk.read_callers, "the builds")


def test_a_second_watch_and_the_off_watch():
    class Stub:
        def callers_of(self, key):  # type: ignore[no-untyped-def]
            return key

    stub = Stub()
    assert watch_of(stub) is OFF
    with OFF.record() as held:
        assert stub.callers_of(_def("x")) == _def("x")
    assert held == []
    watch = CallersWatch(stub).install()
    with pytest.raises(RuntimeError, match="installed on these Sites already"):
        CallersWatch(stub).install()
    with watch.record() as held:
        stub.callers_of(_def("x"))
    assert watch.keys(held) == [_def("x")] and watch.attributed == {0}
    watch.uninstall()
    assert watch_of(stub) is OFF


def test_nested_frames_of_equal_contents_each_close_their_own():
    """A record built on two walks: each walk's frame opens as empty as the record's around it, so a frame closes by
    identity, not by contents -- the record's frame stays open for the second walk and the read after it."""

    class Stub:
        def callers_of(self, key):  # type: ignore[no-untyped-def]
            return key

    stub = Stub()
    watch = CallersWatch(stub).install()
    with watch.record() as held:
        with watch.frame() as first:
            stub.callers_of(_def("x"))
        with watch.frame() as second:
            stub.callers_of(_def("y"))
        stub.callers_of(_def("z"))
    with watch.record() as later:
        stub.callers_of(_def("w"))
    assert (held, first, second, later) == ([0, 1, 2], [0], [1], [3]) and watch.attributed == {0, 1, 2, 3}
    watch.uninstall()


def test_on_the_four_builds_every_frame_holds_the_reads_made_while_it_was_open(tmp_path, monkeypatch):
    """The fixed close on the real shape (the auditor's R1387): over the four builds, every frame's held reads are
    exactly the reads made while it was open, and no record() frame encloses more than one WrapsWalk.of -- the shape
    on which 8cd4f1f7's close by contents removed the record's list, left the walk's equal one in its place and lost
    no read.  A builder that puts a second walk in one record fails here, so the shape is read again rather than
    assumed.  The control is the planted nested case above: a read after a walk's frame closed, which the old close
    stopped on."""
    frame, record, of = CallersWatch.frame, CallersWatch.record, LB.WrapsWalk.of
    closes: list[tuple[list[int], list[int]]] = []
    walks: list[int] = []
    records_open: list[list[int]] = []

    @contextmanager
    def checked(self):  # type: ignore[no-untyped-def]
        opened = len(self.reads)
        with frame(self) as held:
            yield held
        closes.append((list(held), list(range(opened, len(self.reads)))))

    @contextmanager
    def counted(self):  # type: ignore[no-untyped-def]
        records_open.append([0])
        try:
            with record(self) as held:
                yield held
        finally:
            walks.append(records_open.pop()[0])

    def walked(self, value, stop=None):  # type: ignore[no-untyped-def]
        if records_open:
            records_open[-1][0] += 1
        return of(self, value, stop)

    monkeypatch.setattr(CallersWatch, "frame", checked)
    monkeypatch.setattr(CallersWatch, "record", counted)
    monkeypatch.setattr(LB.WrapsWalk, "of", walked)
    watch, _sites, _walk, _records = _builds(tmp_path / PACKAGE, _FILES, watched=True)
    assert watch is not None and watch.reads and closes and walks
    assert all(held == right for held, right in closes)
    assert max(walks) == 1 and Counter(walks)[1] > 0


# --- the boundary and the names published ---


def test_outside_the_pin_names_outside_code_s_calls_back_under_the_same_key():
    assert C.BOUNDARY_TEXTS["outside-the-pin"] == (
        "code outside the pin's files, including its calls back into corpus objects it was handed, made or found by "
        "name, and the methods a corpus class inherits from a class outside the pin"  # design_iss d4 (R1421 4)
    )
    assert "outside-the-pin" in C.BOUNDARIES[C.UNHELD_REFERENCES]


def test_census_boundary_of_reads_the_stamp_and_is_none_where_the_census_is_missing():
    from bamboo.codemap.panda import view as panda_view

    assert panda_view.CENSUS_CALLERS_SEEN == view.CENSUS_CALLERS_SEEN == C.CALLERS_SEEN
    assert panda_view.census_boundary_of is view.census_boundary_of is C.boundary_of
    assert panda_view.CENSUS_BOUNDARY_TEXTS is C.BOUNDARY_TEXTS
    stamp = C.CensusStamp(C.UNHELD_REFERENCES, C.OVER[C.UNHELD_REFERENCES], U.FORMS,
                          C.BOUNDARIES[C.UNHELD_REFERENCES], 0, hits=(),
                          premises=(C.Verdict(C.CALLERS_SEEN, C.HOLDS),))  # fmt: skip
    with_census = MapFragment(map_id="panda", derived_from="source-root:/pin", censuses=[C.census_json(stamp)])
    assert view.census_boundary_of(with_census, C.CALLERS_SEEN) == C.BOUNDARIES[C.UNHELD_REFERENCES]
    assert view.census_boundary_of(MapFragment(map_id="panda", derived_from="source-root:/pin", censuses=[]),
                                   C.CALLERS_SEEN) is None  # fmt: skip
    assert view.census_boundary_of(MapFragment(map_id="panda", derived_from="source-root:/pin"),
                                   C.CALLERS_SEEN) is None  # fmt: skip
    with pytest.raises(ValueError, match="is none of"):
        view.census_boundary_of(with_census, "no-such-premise")
