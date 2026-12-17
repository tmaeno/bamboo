"""A corpus module's global stored from another file (JEDI's `OraDBProxy._logger = logger`; the auditor's R512 / R513 /
R514, the querier's 23e6f8b2 and c10dab0b): the census of such stores, the 2c walk reading each as one more binding --
a direct print on the global gets a record per maker, a wrapper of it wraps both and names both -- and a store the walk
cannot read leaving the global a stand-in."""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import rebound as RB
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.keys import DefKey, Module
from bamboo.codemap.panda import loggerbuild as LB
from bamboo.codemap.panda import loggers as L
from bamboo.codemap.panda import printbuild as PB
from bamboo.codemap.panda import unreadbuild as UB
from tests.codemap_roots import FIXTURE, fixture_roots

PACKAGE = "pkg"
M = Module(FIXTURE, f"{PACKAGE}/m.py")

_M = """\
from pandacommon.pandalogger.PandaLogger import PandaLogger
from pandacommon.pandalogger.LogWrapper import LogWrapper

_logger = PandaLogger().getLogger("DBProxy")


class Base:
    def __init__(self, log_stream):
        self._log_stream = log_stream

    def tagged(self):
        tmp_log = LogWrapper(self._log_stream, "tagged")
        tmp_log.debug("through a wrapper")


class Proxy(Base):
    def __init__(self):
        super().__init__(_logger)

    def connect(self):
        _logger.debug("direct")
"""

_N = """\
from pandacommon.pandalogger.PandaLogger import PandaLogger
from pkg import m

logger = PandaLogger().getLogger("Other")
m._logger = logger
"""


class _InitLifted(view.Sites):
    """callers_of with the ``implicit:__init__`` stops lifted, as premises covering them would (R850): the walk read
    as it runs then.  By default every ``__init__``'s callers are never every one (R844 / R845), so a walk through
    one says ``caller unresolved``; a specific reason met beside it is the one kept (loggerbuild.kept_reason, R855)."""

    def callers_of(self, key: DefKey) -> view.Callers:
        said = super().callers_of(key)
        stops = tuple(one for one in said.stops if not one.startswith("implicit:__init__"))
        return view.Callers(said.calls, not stops, stops)


def _build(root: Path, files: dict[str, str], lifted: bool = False):
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    for name, source in files.items():
        (root / name).write_text(textwrap.dedent(source))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    sites = (_InitLifted if lifted else view.Sites)(Builder(calls, calls.index).build(), calls.index, unheld={})
    flow = view.FlowView(calls.index)
    trees = list(calls.index.trees.items())
    stores = RB.module_stores(trees, [module.path for module, _ in trees], [module for module, _ in trees])
    base, proxy = DefKey(M, "Base", 0), DefKey(M, "Proxy", 0)
    related = {base: (base, proxy), proxy: (proxy, base)}
    walk = LB.WrapsWalk(flow, sites, lambda cls: related.get(cls, (cls,)), stores=stores)
    loggers = LB.LoggerBuilder(flow, sites, walk).build()
    unread = {read: UB.build(flow, sites, walk, loggers, calls.typed, stores if read else ()) for read in (True, False)}
    return stores, loggers, PB.build(flow, sites, walk, loggers), unread


def _line(text: str) -> int:
    return next(i for i, one in enumerate(_M.splitlines(), start=1) if text in one)


def _makers(loggers) -> dict[str, L.Logger]:  # type: ignore[no-untyped-def]
    return {one.name.value: one for one in loggers if one.kind == "getLogger"}


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory):
    return _build(tmp_path_factory.mktemp("rebound") / PACKAGE, {"m.py": _M, "n.py": _N})


@pytest.fixture(scope="module")
def lifted(tmp_path_factory: pytest.TempPathFactory):
    return _build(tmp_path_factory.mktemp("rebound_lifted") / PACKAGE, {"m.py": _M, "n.py": _N}, lifted=True)


def test_the_store_is_counted_and_read_as_one_more_binding(built, lifted):
    stores, loggers, found, _unread = built
    assert [(one.module.path, one.form, one.target, one.name, one.value is not None) for one in stores] == [
        ("pkg/n.py", "attribute store", "pkg/m.py", "_logger", True)]  # fmt: skip
    makers = _makers(loggers)
    direct = [one.key.logger for one in found if one.key.site.span.line == _line('_logger.debug("direct")')]
    assert len(direct) == 2 and set(direct) == {makers["DBProxy"].key, makers["Other"].key}  # a record per maker
    (wrapper,) = [one for one in loggers if one.kind == "LogWrapper"]
    # R844 / R845: the wrapper's walk goes through an __init__'s callers (implicit:__init__ via a dynamic lookup), so
    # its wraps are a stand-in (caller unresolved) and its names unknown; with the stops lifted, whole and both named
    assert set(wrapper.wraps) == {makers["DBProxy"].key, makers["Other"].key}
    assert wrapper.why("wraps") == "caller unresolved" and L.logger_names(wrapper.key, L.by_key(loggers)) is None
    _stores, loggers, _found, _unread = lifted
    makers = _makers(loggers)
    (wrapper,) = [one for one in loggers if one.kind == "LogWrapper"]
    assert set(wrapper.wraps) == {makers["DBProxy"].key, makers["Other"].key} and wrapper.why("wraps") is None
    named = L.logger_names(wrapper.key, L.by_key(loggers))
    assert named is not None and named.names == frozenset({"DBProxy", "Other"})


def test_without_the_store_the_global_has_its_own_binding_only(tmp_path: Path):
    """The control: the same corpus with n.py's store left out."""
    _stores, loggers, found, _unread = _build(tmp_path / PACKAGE, {"m.py": _M})
    makers = _makers(loggers)
    direct = [one.key.logger for one in found if one.key.site.span.line == _line('_logger.debug("direct")')]
    assert direct == [makers["DBProxy"].key]


def test_a_store_the_walk_cannot_read_leaves_the_global_a_stand_in(tmp_path: Path):
    """setattr naming the global by a value not constant: every global of the module may be rebound."""
    rebinding = "from pkg import m\n\ndef rebind(name, value):\n    setattr(m, name, value)\n"
    _stores, loggers, found, _unread = _build(tmp_path / PACKAGE, {"m.py": _M, "n.py": rebinding})
    (wrapper,) = [one for one in loggers if one.kind == "LogWrapper"]
    # R844 / R845 / R855: an __init__'s callers stop on the walk too (caller unresolved, met first); the specific reason
    # is the one kept, and lifting the stops leaves it as it is
    assert wrapper.why("wraps") == "rebound elsewhere"
    _s, lifted, _f, _u = _build(tmp_path / "lifted" / PACKAGE, {"m.py": _M, "n.py": rebinding}, lifted=True)
    assert [one.why("wraps") for one in lifted if one.kind == "LogWrapper"] == ["rebound elsewhere"]
    direct = [one.key.logger for one in found if one.key.site.span.line == _line('_logger.debug("direct")')]
    assert None in direct  # unknown beside DBProxy's


def test_the_census_counts_each_form_and_not_a_module_s_own_global():
    """Each form, through an import, a relative import, a package alias's chain (R518 1-2); a tuple target item by
    item (R518 3); an augmented store's value unread; not a name no import binds."""
    source = textwrap.dedent("""\
        import sys
        import pkg.m as mm
        import pkg as p
        from pkg import m
        from . import m as rel
        m.a = 1
        mm.b = 2
        setattr(m, "c", 3)
        setattr(m, name, 4)
        m.__dict__["d"] = 5
        vars(m)["e"] = 6
        sys.modules["pkg.m"].f = 7
        m.g += 8
        other.h = 9
        rel.i = 10
        p.m.j = 11
        m.k, m.l = 12, 13
        m.n, m.o = pair
    """)
    here = Module(FIXTURE, "pkg/n.py")
    found = RB.module_stores([(here, ast.parse(source))], ["pkg/m.py", "pkg/n.py", "pkg/__init__.py"], [here])
    assert sorted((one.line, one.form, one.name or "", one.value is not None) for one in found) == [
        (6, "attribute store", "a", True), (7, "attribute store", "b", True), (8, "setattr", "c", True),
        (9, "setattr", "", True), (10, "dict store", "d", True), (11, "dict store", "e", True),
        (12, "attribute store", "f", True), (13, "attribute store", "g", False), (15, "attribute store", "i", True),
        (16, "attribute store", "j", True), (17, "attribute store", "k", True), (17, "attribute store", "l", True),
        (18, "attribute store", "n", False), (18, "attribute store", "o", False),
    ]  # fmt: skip
    own = RB.module_stores([(Module(FIXTURE, "pkg/m.py"), ast.parse("import pkg.m as me\nme.x = 1\n"))],
                           ["pkg/m.py"], [])  # fmt: skip
    assert own == []
    walked_past = RB.module_stores([(here, ast.parse("from pkg import m\nm.z = 1\n"))], ["pkg/m.py"], [])
    assert [(one.name, one.value) for one in walked_past] == [("z", None)]  # a value the walk cannot read


def test_a_store_the_walk_reads_is_no_longer_handed_out(built):
    """R512: read as a binding, the store writes through no code the map cannot see; the control without the
    census still counts it."""
    _stores, _loggers, _found, unread = built
    assert [one.form for one in unread[True]] == []
    assert [(one.form, one.site.line) for one in unread[False]] == [("handed-out", 5)]


_GLOBAL = """\
from pandacommon.pandalogger.PandaLogger import PandaLogger
from pandacommon.pandalogger.LogWrapper import LogWrapper

_logger = None


def init():
    global _logger
    {store}
    _logger.info("inside")


def run():
    _logger.info("elsewhere")
    LogWrapper(_logger, "run").info("wrapped")
"""


def _names_at(found, loggers, path: str, source: str, text: str) -> list:  # type: ignore[no-untyped-def]
    """Per print record on the line holding *text*: its Logger's names, or None (a stand-in, or no Logger)."""
    line = next(i for i, one in enumerate(source.splitlines(), start=1) if text in one)
    by_key = L.by_key(loggers)
    named = [L.logger_names(one.key.logger, by_key) if one.key.logger is not None else None
             for one in found if one.key.site.span.module.path == path and one.key.site.span.line == line]  # fmt: skip
    return [None if one is None else one.names for one in named]


@pytest.mark.parametrize("text", ['"elsewhere"', '"wrapped"', '"inside"'])
def test_a_function_s_global_store_of_a_logger_reaches_the_walk(text: str, tmp_path: Path):
    """R524 1-2 (the querier's a0416988): `global _logger; _logger = <maker>` in init -- a print in another function,
    through a wrapper, and in init after the store each get the stored maker's record and its name."""
    source = _GLOBAL.format(store='_logger = PandaLogger().getLogger("x")')
    _stores, loggers, found, _unread = _build(tmp_path / PACKAGE, {"g.py": source})
    assert _names_at(found, loggers, f"{PACKAGE}/g.py", source, text) == [frozenset({"x"})]


def test_a_function_s_global_store_not_read_leaves_the_logger_a_stand_in(tmp_path: Path):
    """R524 3: the stored value not read (a tuple target against a call): the global is a stand-in -- the wrapper's
    `wraps` "rebound elsewhere", every print's names None."""
    source = _GLOBAL.format(store="_logger, _other = _pair()")
    stores, loggers, found, _unread = _build(tmp_path / PACKAGE, {"g.py": source})
    assert [(one.form, one.name, one.value) for one in stores] == [("global store", "_logger", None)]
    (wrapper,) = [one for one in loggers if one.kind == "LogWrapper"]
    assert wrapper.why("wraps") == "rebound elsewhere"
    for text in ('"elsewhere"', '"wrapped"', '"inside"'):
        assert _names_at(found, loggers, f"{PACKAGE}/g.py", source, text) == [None], text


_HOLDER = """\
from pandacommon.pandalogger.PandaLogger import PandaLogger

_logger = PandaLogger().getLogger("DBProxy")
"""
_STORER = """\
from pandacommon.pandalogger.PandaLogger import PandaLogger
from pkg import h

h._logger = PandaLogger().getLogger("Other")
"""
_READER = """\
import pkg.h
from pkg import h
from pkg.h import _logger


def by_from_import():
    _logger.info("from-import")


def by_member():
    h._logger.info("member")


def by_chain():
    pkg.h._logger.info("chain")
"""


@pytest.mark.parametrize("text", ['"from-import"', '"member"', '"chain"'])
def test_a_rebound_logger_read_by_a_from_import_or_a_chain_is_never_narrow(text: str, tmp_path: Path):
    """R525: the walk reads no from-import copy or member chain of another module's global -- each such print is a
    stand-in (names None), with the store as without it, never a name set that misses the stored maker.  A walk
    that comes to read these must read the stores into (M, name) there too; this plant then fails."""
    for files in ({"h.py": _HOLDER, "s.py": _STORER, "r.py": _READER}, {"h.py": _HOLDER, "r.py": _READER}):
        _stores, loggers, found, _unread = _build(tmp_path / str(len(files)) / PACKAGE, files)
        assert _names_at(found, loggers, f"{PACKAGE}/r.py", _READER, text) == [None], (len(files), text)


def test_a_loop_target_on_the_module_leaves_the_global_a_stand_in(tmp_path: Path):
    """R533: `for m._logger in ...` stores each item, its value not read: every global of the module a stand-in."""
    rebinding = "from pkg import m\n\ndef rebind(loggers):\n    for m._logger in loggers:\n        pass\n"
    stores, loggers, found, _unread = _build(tmp_path / PACKAGE, {"m.py": _M, "n.py": rebinding})
    assert [(one.form, one.name, one.value) for one in stores] == [("loop or with target", "_logger", None)]
    (wrapper,) = [one for one in loggers if one.kind == "LogWrapper"]
    assert wrapper.why("wraps") == "rebound elsewhere"  # R855: kept beside the __init__ stop's caller unresolved
    _s, lifted, _f, _u = _build(tmp_path / "lifted" / PACKAGE, {"m.py": _M, "n.py": rebinding}, lifted=True)
    assert [one.why("wraps") for one in lifted if one.kind == "LogWrapper"] == ["rebound elsewhere"]
    direct = [one.key.logger for one in found if one.key.site.span.line == _line('_logger.debug("direct")')]
    assert None in direct
