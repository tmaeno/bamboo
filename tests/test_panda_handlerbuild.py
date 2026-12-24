"""panda.handlerbuild (M1b, design_m1b d2; the auditor's R637 - R651, R1728): the census logger-handlers on a fixture
corpus -- a hit's receiver by registry name, a handler moved from another logger with the level its loop sets, a removal
unread, the same-module rule for ``__main__`` names, the levels the code may set, a literal dictConfig, basicConfig on
root --, and every use of no known form an unread hit."""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path
from typing import Any

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import census as C
from bamboo.codemap.core import view
from bamboo.codemap.core.bases import ClassBases
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.keys import Module
from bamboo.codemap.panda import handlerbuild as HB
from bamboo.codemap.panda import loggerbuild as LB
from bamboo.codemap.panda import loggers as L
from tests.codemap_roots import FIXTURE, fixture_roots

PACKAGE = "pkg"
_M = """\
import logging
import logging.config
import sys

from pandacommon.pandalogger.PandaLogger import PandaLogger

_logger = PandaLogger().getLogger("DBProxy")
_loggerFiltered = PandaLogger().getLogger("DBProxyFiltered")
for handler in _loggerFiltered.handlers:
    handler.setLevel(logging.INFO)
    _logger.addHandler(handler)
    _loggerFiltered.removeHandler(handler)

_main = PandaLogger().getLogger(__name__.split(".")[-1])
_main.addHandler(logging.FileHandler("/var/log/panda/extra.log"))
_quiet = PandaLogger().getLogger("quiet")
_quiet.setLevel(logging.ERROR)
_shared = PandaLogger().getLogger("shared")
_shared.removeHandler(None)
_varied = PandaLogger().getLogger("varied")


class Config:
    _config = {"version": 1, "disable_existing_loggers": False,
               "handlers": {"console": {"class": "logging.StreamHandler", "level": "DEBUG"}},
               "loggers": {"elsewhere": {"handlers": ["console"], "level": "INFO"}}}

    def __init__(self):
        logging.config.dictConfig(self._config)


def basic():
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)


def by_parameter(level):
    _varied.setLevel(level)
"""
_N = """\
from pandacommon.pandalogger.PandaLogger import PandaLogger

_shared = PandaLogger().getLogger("shared")
_mine = PandaLogger().getLogger(__name__.split(".")[-1])
"""
_U = """\
import logging


def anywhere(x):
    x.addHandler(logging.StreamHandler())
"""


def _build(root: Path, files: dict[str, str], past: str = ""):  # type: ignore[no-untyped-def]
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    for name, source in files.items():
        (root / name).write_text(textwrap.dedent(source))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    sites = view.Sites(Builder(calls, calls.index).build(), calls.index, unheld={})
    flow = view.FlowView(calls.index)
    walk = LB.WrapsWalk(flow, sites, lambda cls: (cls,))
    loggers = LB.LoggerBuilder(flow, sites, walk).build()
    walked = [(Module(FIXTURE, f"{PACKAGE}/past.py"), ast.parse(past))] if past else []
    hits = HB.hits(flow, sites, walk, loggers, calls.typed, ClassBases(calls.index, walked), walked)
    return hits, {(one.key.span.module.path, one.key.span.line): one for one in HB.apply(hits, loggers)}


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    return _build(tmp_path_factory.mktemp("handlers") / PACKAGE, {"m.py": _M, "n.py": _N})


def _line(source: str, text: str) -> int:
    return next(i for i, one in enumerate(source.splitlines(), start=1) if text in one)


def _logger(built, source: str, text: str, module: str = "pkg/m.py"):  # type: ignore[no-untyped-def]
    return built[1][(module, _line(source, text))]


def test_every_hit_is_counted_with_its_receiver_and_reading(built) -> None:  # type: ignore[no-untyped-def]
    got = sorted((one.module.path, one.line, one.form, one.receiver, one.read) for one in built[0])
    m = "pkg/m.py"
    assert got == sorted([
        (m, _line(_M, "handler.setLevel(logging.INFO)"), "set-level", "handler", True),
        (m, _line(_M, "_logger.addHandler(handler)"), "add-handler", "loggers", True),
        (m, _line(_M, "_loggerFiltered.removeHandler(handler)"), "remove-handler", "loggers", False),
        (m, _line(_M, "_main.addHandler("), "add-handler", "loggers", True),
        (m, _line(_M, "_quiet.setLevel(logging.ERROR)"), "set-level", "loggers", True),
        (m, _line(_M, "_shared.removeHandler(None)"), "remove-handler", "loggers", False),
        (m, _line(_M, "logging.config.dictConfig(self._config)"), "dict-config", "names", True),
        (m, _line(_M, "logging.basicConfig("), "basic-config", "root", True),
        (m, _line(_M, "_varied.setLevel(level)"), "set-level", "loggers", False),
    ])  # fmt: skip


def test_a_moved_handler_lands_on_the_receiver_with_its_loop_s_level(built) -> None:  # type: ignore[no-untyped-def]
    db = _logger(built, _M, '_logger = PandaLogger().getLogger("DBProxy")')
    assert db.handlers == (L.HandlerEntry("panda-DBProxyFiltered.log", None, ("INFO",), "pkg/m.py",
                                          _line(_M, "_logger.addHandler(handler)"), ("panda.log.DBProxy",)),)
    assert db.levels == () and db.why("handlers") is None
    filtered = _logger(built, _M, '_loggerFiltered = PandaLogger().getLogger("DBProxyFiltered")')
    assert filtered.why("handlers") == "handlers changed"  # its removal is not read
    assert filtered.levels == () and filtered.own_levels == ("INFO",)  # the level is set on its own handler
    assert db.own_levels == ()  # not on the receiver's


def test_a_hit_reaches_by_registry_name_a_main_name_in_its_module(built) -> None:  # type: ignore[no-untyped-def]
    main = _logger(built, _M, "_main = PandaLogger()")
    (entry,) = main.handlers
    assert (entry.file, entry.levels) == ("extra.log", ("NOTSET",))
    assert entry.names == ("panda.log.__main__", "panda.log.__mp_main__", "panda.log.m")
    mine = _logger(built, _N, "_mine = PandaLogger()", "pkg/n.py")
    assert mine.handlers == () and mine.why("handlers") is None  # __main__ read in m is not n's
    for module, source in (("pkg/m.py", _M), ("pkg/n.py", _N)):
        shared = _logger(built, source, '_shared = PandaLogger().getLogger("shared")', module)
        assert shared.why("handlers") == "handlers changed", module  # one registry name, one logger


def test_a_code_level_is_the_logger_s_and_a_parameter_s_is_not_read(built) -> None:  # type: ignore[no-untyped-def]
    assert _logger(built, _M, '_quiet = PandaLogger().getLogger("quiet")').levels == ("ERROR",)
    varied = _logger(built, _M, '_varied = PandaLogger().getLogger("varied")')
    assert varied.why("handlers") == "handlers changed" and varied.levels == ()


def test_an_unknown_receiver_reaches_every_base_maker(tmp_path: Path) -> None:
    hits, loggers = _build(tmp_path / PACKAGE, {"m.py": _N, "u.py": _U})
    assert [(one.form, one.receiver, one.read) for one in hits] == [("add-handler", "unknown", False)]
    assert loggers and all(one.why("handlers") == "handlers changed" for one in loggers.values())


def test_the_census_stamp_names_its_forms_boundary_and_premise(built) -> None:  # type: ignore[no-untyped-def]
    stamp = HB.stamp(built[0])
    assert stamp.name == C.LOGGER_HANDLERS and stamp.count == len(built[0]) == 9
    assert stamp.boundary == ("computed-names", "exec-eval", "outside-the-pin", "test-modules")
    assert [(one.key, one.verdict) for one in stamp.premises] == [
        ("handler-settings-read", C.HOLDS), ("log-handlers-append", C.HOLDS)]  # fmt: skip
    assert stamp.hits is not None and {one["form"] for one in stamp.hits} <= set(HB.FORMS)


_PAST = """\
import logging
from pandacommon.pandalogger.PandaLogger import PandaLogger
from pandacommon.pandalogger.logger_utils import setup_logger
"""
_P = """\
import logging
import logging.config
import logging.handlers
from logging import disable as off
from typing import Any

from pandacommon.pandalogger.PandaLogger import PandaLogger

_a = PandaLogger().getLogger("a")
_b = PandaLogger().getLogger("b")
_std = logging.getLogger("other")


class Sub(logging.Logger):
    pass


class Mine:
    level = 0

    def setLevel(self, level: int) -> None:
        self.level = level


def run(sub: Sub, mine: Mine, anything: Any, h: logging.Handler, level: int) -> None:
    {use}
"""
_ALL, _ONE, _NONE = ("a", "b"), ("a",), ()


@pytest.mark.parametrize(("use", "forms", "changed"), [
    # read, or harmless: nothing changed
    ("_a.setLevel(logging.ERROR)", ["set-level"], _NONE), ("_a.propagate = False", ["propagate-store"], _NONE),
    ("_a.info(str(len(_a.handlers)))", [], _NONE), ("_a.error(logging.getLevelName(logging.INFO))", [], _NONE),
    ("mine.setLevel(3)", [], _NONE), ("logging.root.setLevel(logging.ERROR)", ["set-level"], _NONE),
    ("logging.getLogger().addHandler(logging.StreamHandler())", ["add-handler"], _NONE),
    ("held = logging.FileHandler('x.log'); held.setFormatter(logging.Formatter('%(message)s'))", ["formatter"], _NONE),
    ("_std.setLevel(level)", ["set-level"], _NONE),  # another logger's
    ("held = logging.handlers.RotatingFileHandler('x.log')", [], _NONE),  # a module, no logger's list
    # unread, on the logger it names
    ("_a.setLevel(level)", ["set-level"], _ONE), ("_a.level = level", ["set-level"], _ONE),
    ("at = _a.setLevel", ["set-level"], _ONE),
    ("add = _a.addHandler", ["add-handler", "file-mode"], _ONE),
    ("getattr(_a, 'addHandler')(h)", ["add-handler", "file-mode"], _ONE),
    ("setattr(_a, 'propagate', True)", ["propagate-store"], _ONE), ("_a.propagate = True", ["propagate-store"], _ONE),
    ("_a.handlers.clear()", ["handlers-store"], _ONE), ("held = _a.handlers", ["handlers-store"], _ONE),
    ("_a.handlers = []", ["handlers-store"], _ONE), ("_a.handlers[:] = []", ["handlers-store"], _ONE),
    ("_a.disabled = True", ["disabled-store"], _ONE), ("_a.addFilter(print)", ["add-filter"], _ONE),
    ("_a.filters.append(print)", ["add-filter"], _ONE), ("_a.parent = _std", ["other"], _ONE),
    ("_a.setLevel(*[level])", ["set-level"], _ONE), ("_a.addHandler(h)", ["add-handler", "file-mode"], _ONE),
    ("[one.setFormatter(logging.Formatter('x')) for one in _a.handlers]", ["formatter"], _ALL),  # a comprehension's
    # unread, on a logger not known: any
    ("_a.handlers[0].setLevel(logging.ERROR)", ["set-level"], _ALL), ("sub.setLevel(level)", ["set-level"], _ALL),
    ("anything.addHandler(h)", ["add-handler", "file-mode"], _ALL), ("off(50)", ["disable"], _ALL),
    ("logging.captureWarnings(True)", ["other"], _ALL), ("held = logging.basicConfig", ["basic-config"], _ALL),
    ("logging.config.dictConfig(anything)", ["dict-config"], _ALL), ("held = logging", ["other"], _ALL),
    ("logging.Logger.manager.disable = 50", ["other"], _ALL), ("held = logging.getLogger", ["other"], _ALL),
])  # fmt: skip
def test_a_use_is_a_known_one_or_an_unread_hit(tmp_path: Path, use: str, forms: list[str], changed: tuple) -> None:
    hits, loggers = _build(tmp_path / PACKAGE, {"m.py": _P.replace("{use}", use)})
    assert [one.form for one in hits] == forms
    named = {name: _of(loggers, f'_{name} = PandaLogger()') for name in _ALL}
    assert tuple(name for name, one in named.items() if one.why("handlers") == "handlers changed") == changed


def _of(loggers, text: str):  # type: ignore[no-untyped-def]
    return loggers[("pkg/m.py", _line(_P, text))]


@pytest.mark.parametrize(("use", "a", "b"), [
    ("_a.setLevel(logging.ERROR); _a.setLevel('INFO')", ("INFO", "ERROR"), ()),  # each may be the last that ran
    ("logging.getLogger('panda').setLevel(logging.ERROR)", ("ERROR",), ("ERROR",)),  # above both in the registry
    ("logging.getLogger('panda.log.b').setLevel(40)", (), ("ERROR",)),
    ("logging.getLogger('pan').setLevel(40)", (), ()), ("logging.root.setLevel(40)", (), ()),
])  # fmt: skip
def test_the_levels_the_code_may_set(tmp_path: Path, use: str, a: tuple, b: tuple) -> None:
    _hits, loggers = _build(tmp_path / PACKAGE, {"m.py": _P.replace("{use}", use)})
    held = [_of(loggers, f"_{name} = PandaLogger()") for name in _ALL]
    assert [one.levels for one in held] == [a, b] and not any(one.why("handlers") for one in held)
    assert all(L.logger_from_json(L.logger_json(one)) == one for one in loggers.values())


_K = """\
import logging
from typing import Any

from pandacommon.pandalogger.PandaLogger import PandaLogger

_a = PandaLogger().getLogger("a")
_b = PandaLogger().getLogger("b")


class Keeper:
    def __init__(self, level: int, handed: Any) -> None:
        if handed:
            self._log = handed
        else:
            {first}
"""


@pytest.mark.parametrize(("first", "changed"), [
    ("self._log = _a\n            if level:\n                self._log.setLevel(level)", _ONE),
    ("self._log = _a\n            self._log.setLevel(level)", _ONE),
    ("self._log = _a\n            print(level)\n            self._log.setLevel(level)", _ALL),  # something ran between
    ("self._log = _a\n            if print(level):\n                self._log.setLevel(level)", _ALL),
    ("self._log.setLevel(level)", _ALL),
    # past an if to what stands before it, never into its other arm (R1756 1)
    ("self._log = _a\n            if level:\n                self._log = _b\n            elif handed:\n"
     "                self._log.setLevel(level)", _ONE),
    ("self._log = _a\n            if level:\n                self._log = _b\n            else:\n"
     "                self._log.setLevel(level)", _ONE),
    # a test that runs no code of the corpus (R1756 3)
    ("self._log = _a\n            if not level and handed is not None:\n"
     "                self._log.setLevel(level)", _ONE),
    *((f"self._log = _a\n            if {test}:\n                self._log.setLevel(level)", _ALL)
      for test in ("level > 3", "handed.level", "handed[0]", "level == 3", "level in ()", "(level := 3)")),
])  # fmt: skip
def test_a_receiver_bound_right_before_is_what_it_is_bound_to(tmp_path: Path, first: str, changed: tuple) -> None:
    _hits, loggers = _build(tmp_path / PACKAGE, {"m.py": _K.replace("{first}", first)})
    named = {name: loggers[("pkg/m.py", _line(_K, f"_{name} = PandaLogger()"))] for name in _ALL}
    assert tuple(name for name, one in named.items() if one.why("handlers") == "handlers changed") == changed


@pytest.mark.parametrize(("maker", "levels", "changed"), [
    ("PandaLogger().getLogger('a')", ("ERROR",), _NONE), ("setup_logger('a')", ("ERROR",), _NONE),
    ("PandaLogger().getLogger('else')", (), _NONE), ("PandaLogger().getLogger(name)", (), _ALL), ("made()", (), _ALL),
])  # fmt: skip
def test_a_walked_past_file_s_loop_over_handlers_is_read_by_constant_names(tmp_path: Path, maker: str, levels: tuple,
                                                                         changed: tuple) -> None:  # fmt: skip
    past = f"{_PAST}held = {maker}\nfor one in held.handlers.copy():\n    one.setLevel(logging.ERROR)\n"
    hits, loggers = _build(tmp_path / PACKAGE, {"m.py": _P.replace("{use}", "pass")}, past)
    assert [(one.form, one.receiver) for one in hits] == [("set-level", "unknown" if changed else "handler")]
    named = {name: _of(loggers, f"_{name} = PandaLogger()") for name in _ALL}
    assert named["a"].own_levels == levels and named["b"].own_levels == ()
    assert tuple(name for name, one in named.items() if one.why("handlers") == "handlers changed") == changed


@pytest.mark.parametrize(("below", "changed"), [
    ("class Low(Keeper):\n    other = 1", _ONE), ("class Low(Keeper):\n    __slots__ = ('_log',)", _ONE),
    ("class Low(Keeper):\n    _log: Any", _ONE),
    ("class Low(Keeper):\n    @property\n    def _log(self) -> Any:\n        return _b", _ALL),
    ("class Low(Keeper):\n    def __setattr__(self, name: str, value: Any) -> None:\n        pass", _ALL),
    ("class Low(Keeper):\n    def __getattribute__(self, name: str) -> Any:\n        return _b", _ALL),
    ("class Low(Keeper):\n    _log = made()", _ALL),  # a descriptor, for all that is known
    ("class Low(made(Keeper)):\n    pass", _ALL),  # it may be below, and may define any
])  # fmt: skip
def test_an_attribute_is_what_was_stored_only_where_no_class_below_says_otherwise(tmp_path: Path, below: str,
                                                                                changed: tuple) -> None:  # fmt: skip
    """R1756 2: what self.<n> gives back is the runtime class's to decide."""
    source = _K.replace("{first}", "self._log = _a\n            self._log.setLevel(level)")
    _hits, loggers = _build(tmp_path / PACKAGE, {"m.py": f"{source}\n\n{below}\n"})
    named = {name: loggers[("pkg/m.py", _line(_K, f"_{name} = PandaLogger()"))] for name in _ALL}
    assert tuple(name for name, one in named.items() if one.why("handlers") == "handlers changed") == changed


@pytest.mark.parametrize(("more", "changed"), [
    ("", _NONE), ("def later():\n    global held\n    held = made()\n", _ALL), ("del held\n", _ALL),
    ("for held in made():\n    pass\n", _ALL), ("other.held = made()\n", _ALL),  # whatever other is
    ("setattr(other, 'held', made())\n", _ALL), ("from pkg.m import *\n", _ALL),
    # as an item of a namespace (R1765 1): the file's own, a module's, any object's by a constant name
    ("globals()['held'] = made()\n", _ALL), ("vars()['held'] = made()\n", _ALL), ("globals()[name] = 1\n", _ALL),
    ("globals().update(held=made())\n", _ALL), ("globals().update(more)\n", _ALL), ("keep = globals()\n", _ALL),
    ("import sys\nsys.modules[__name__].__dict__['held'] = made()\n", _ALL),
    ("import sys\nme = sys.modules[__name__]\nme.__dict__[name] = made()\n", _ALL),
    ("import sys\nsetattr(sys.modules[__name__], name, made())\n", _ALL),
    ("import sys\nsys.modules[__name__].__setattr__('held', made())\n", _ALL),
    ("made.__globals__['held'] = made()\n", _ALL),
    # what stores no name of this file, or another one
    ("globals()['other'] = made()\n", _NONE), ("print(globals()['held'], len(vars()))\n", _NONE),
    ("thing.__dict__[name] = made()\n", _NONE), ("thing.__dict__.update(more)\n", _NONE),
    ("for key in globals():\n    pass\n", _NONE), ("exec(text, globals())\n", _NONE),  # exec-eval: the boundary's
])  # fmt: skip
def test_every_binding_of_the_name_counts_from_elsewhere_too(tmp_path: Path, more: str, changed: tuple) -> None:
    """R1756 4."""
    past = f"{_PAST}held = PandaLogger().getLogger('a')\nfor one in held.handlers:\n    one.setLevel(40)\n{more}"
    _hits, loggers = _build(tmp_path / PACKAGE, {"m.py": _P.replace("{use}", "pass")}, past)
    named = {name: _of(loggers, f"_{name} = PandaLogger()") for name in _ALL}
    assert tuple(name for name, one in named.items() if one.why("handlers") == "handlers changed") == changed


_MOVE = "for one in _a.handlers:\n        _b.addHandler(one)\n"
_SET = "    for one in {0}.handlers:\n        one.setLevel(logging.ERROR)"


@pytest.mark.parametrize(("use", "a", "b", "entry", "changed"), [
    # a level on a handler is on it wherever it sits (R1756 5)
    (_MOVE + _SET.format("_a"), ("ERROR",), (), ("DEBUG", "ERROR"), _NONE),
    (_MOVE + _SET.format("_b"), ("ERROR",), ("ERROR",), ("DEBUG", "ERROR"), _NONE),
    ("_b.addHandler(h)\n" + _SET.format("_b"), (), (), None, _ALL),  # which handler _b holds is not known: any's
    (_MOVE + "    for one in _b.handlers:\n        _std.addHandler(one)", (), (), ("DEBUG",), _NONE),
])  # fmt: skip
def test_a_level_on_a_handler_reaches_every_logger_holding_it(tmp_path: Path, use: str, a: tuple, b: tuple,
                                                              entry: Any, changed: tuple) -> None:  # fmt: skip
    _hits, loggers = _build(tmp_path / PACKAGE, {"m.py": _P.replace("{use}", use)})
    named = {name: _of(loggers, f"_{name} = PandaLogger()") for name in _ALL}
    assert (named["a"].own_levels, named["b"].own_levels) == (a, b)
    assert [one.levels for one in named["b"].handlers] == ([entry] if entry is not None else [])
    assert tuple(name for name, one in named.items() if one.why("handlers") == "handlers changed") == changed


@pytest.mark.parametrize(("body", "levels"), [
    ("one.setLevel(logging.INFO)\n        _b.addHandler(one)", ("INFO",)),  # surely set before it is added
    ("_b.addHandler(one)\n        one.setLevel(logging.INFO)", ("DEBUG", "INFO")),
    ("if level:\n            one.setLevel(logging.INFO)\n        _b.addHandler(one)", ("DEBUG", "INFO")),
    ("one.setLevel(logging.INFO)\n        one.setLevel(logging.ERROR)\n        _b.addHandler(one)", ("INFO", "ERROR")),
    ("one.setLevel(level)\n        _b.addHandler(one)", None), ("print(one)\n        _b.addHandler(one)", None),
    ("keep = one\n        _b.addHandler(one)", None),
])  # fmt: skip
def test_a_moved_handler_keeps_every_level_it_may_be_left_at(tmp_path: Path, body: str, levels: Any) -> None:
    _hits, loggers = _build(tmp_path / PACKAGE, {
        "m.py": _P.replace("{use}", f"for one in _a.handlers:\n        {body}")})  # fmt: skip
    b = _of(loggers, "_b = PandaLogger()")
    assert [one.levels for one in b.handlers] == ([levels] if levels is not None else [])
    assert (b.why("handlers") == "handlers changed") is (levels is None)


_D = """\
import logging.config

from pandacommon.pandalogger.PandaLogger import PandaLogger

_a = PandaLogger().getLogger("a")
_b = PandaLogger().getLogger("b")
HELD = {"version": 1, "disable_existing_loggers": False, "loggers": {"elsewhere": {"level": "INFO"}}}


class Config:
    held = {"version": 1, "disable_existing_loggers": False, "loggers": {"panda.log.a": {"level": "INFO"}}}

    def __init__(self, given):
        {use}
"""
_LITERAL = "{'version': 1, 'disable_existing_loggers': False, 'loggers': {'panda.log.b': {'level': 'INFO'}}}"


@pytest.mark.parametrize(("use", "other", "changed"), [
    ("logging.config.dictConfig(self.held)", "", ("a",)), ("logging.config.dictConfig(HELD)", "", _NONE),
    (f"own = {_LITERAL}; logging.config.dictConfig(own)", "own = 1", ("b",)),  # a function's own name
    # a second use may change what the literal says
    ("self.held['loggers']['panda'] = {}; logging.config.dictConfig(self.held)", "", _ALL),
    ("HELD.update(given); logging.config.dictConfig(HELD)", "", _ALL),
    (f"own = {_LITERAL}; own.update(given); logging.config.dictConfig(own)", "", _ALL),
    ("logging.config.dictConfig(HELD)", "from pkg.m import HELD\nHELD.clear()", _ALL),
    ("logging.config.dictConfig(HELD)", "import pkg.m\npkg.m.HELD.clear()", _ALL),
    ("logging.config.dictConfig(self.held)", "import pkg.m\nsetattr(pkg.m.Config, 'held', {})", _ALL),
    ("logging.config.dictConfig(self.held)", "import pkg.m\nclass Sub(pkg.m.Config):\n    held = {}\n", _ALL),
    ("logging.config.dictConfig(self.held)",
     "import pkg.m\nclass Sub(pkg.m.Config):\n    def __getattribute__(self, name):\n        return {}\n", _ALL),
])  # fmt: skip
def test_a_named_config_is_read_only_where_nothing_else_uses_the_name(tmp_path: Path, use: str, other: str,
                                                                      changed: tuple) -> None:  # fmt: skip
    _hits, loggers = _build(tmp_path / PACKAGE, {"m.py": _D.replace("{use}", use), "o.py": other})
    named = {name: loggers[("pkg/m.py", _line(_D, f"_{name} = PandaLogger()"))] for name in _ALL}
    assert tuple(name for name, one in named.items() if one.why("handlers") == "handlers changed") == changed


@pytest.mark.parametrize(("call", "levels", "changed"), [
    ("PandaLogger().getLogger('a', 'ERROR')", ("ERROR",), _NONE), ("PandaLogger().getLogger('a')", (), _NONE),
    ("setup_logger('a', log_level='INFO')", ("INFO",), _NONE), ("setup_logger('a', log_level=None)", (), _NONE),
    ("PandaLogger().getLogger('a', given)", (), ("a",)), ("PandaLogger().getLogger(given, 'INFO')", (), _ALL),
    ("PandaLogger().getLogger('a', **given)", (), _ALL), ("PandaLogger().getLogger(*given)", (), _ALL),
])  # fmt: skip
def test_a_level_handed_to_a_walked_past_file_s_maker_counts(tmp_path: Path, call: str, levels: tuple,
                                                             changed: tuple) -> None:  # fmt: skip
    _hits, loggers = _build(tmp_path / PACKAGE, {"m.py": _P.replace("{use}", "pass")},
                            f"{_PAST}held = {call}\n")  # fmt: skip
    named = {name: _of(loggers, f"_{name} = PandaLogger()") for name in _ALL}
    assert named["a"].levels == levels and named["b"].levels == ()
    assert tuple(name for name, one in named.items() if one.why("handlers") == "handlers changed") == changed


@pytest.mark.parametrize(("other", "changed"), [
    ("import pkg.past\npkg.past.__dict__['held'] = 1\n", _ALL), ("import pkg.past as p\nvars(p)['held'] = 1\n", _ALL),
    ("import pkg.past as p\nvars(p)[anything] = 1\n", _ALL), ("import pkg.past as p\nsetattr(p, anything, 1)\n", _ALL),
    ("import sys\nsys.modules['pkg.past'].__dict__.update(anything)\n", _ALL),
    ("import pkg.other as p\nvars(p)[anything] = 1\n", _NONE), ("import pkg.past as p\nprint(vars(p))\n", _NONE),
    # a name bound to two modules, or a choice of them: each may be the one (R1774 2)
    ("import pkg.m as a\nimport pkg.past as b\nm = a\nm = b\nm.__dict__.update(x=1)\n", _ALL),
    ("import pkg.m as a\nimport pkg.past as b\nm = b\nm = a\nm.__dict__.update(x=1)\n", _ALL),
    ("import pkg.m as a\nimport pkg.past as b\nm = made()\nm = b if a else a\nvars(m)[anything] = 1\n", _ALL),
])  # fmt: skip
def test_a_store_into_the_file_s_namespace_from_another_file_counts(tmp_path: Path, other: str,
                                                                    changed: tuple) -> None:  # fmt: skip
    """R1765 1."""
    past = f"{_PAST}held = PandaLogger().getLogger('a')\nfor one in held.handlers:\n    one.setLevel(40)\n"
    _hits, loggers = _build(tmp_path / PACKAGE, {"m.py": _P.replace("{use}", "pass"), "o.py": other}, past)
    named = {name: _of(loggers, f"_{name} = PandaLogger()") for name in _ALL}
    assert tuple(name for name, one in named.items() if one.why("handlers") == "handlers changed") == changed


@pytest.mark.parametrize(("made", "a", "changed"), [
    # what a maker's receiver is bound to decides the registry name, not how it is spelled (R1765 2)
    ("pl = PandaLogger()\nheld = pl.getLogger('a')", ("ERROR",), _NONE),
    ("import logging as lg\nheld = lg.getLogger('panda.log.a')", ("ERROR",), _NONE),
    ("from logging import getLogger\nheld = getLogger('panda.log.a')", ("ERROR",), _NONE),
    ("pl = logging\nheld = pl.getLogger('panda.log.a')", (), _ALL),  # a name bound otherwise: not read
    ("held = logging.getLogger('a')", (), _NONE),  # another logger: root's child "a"
    ("held = other.getLogger('a')", (), _ALL), ("held = PandaLogger.getLogger(me, 'a')", (), _ALL),
    ("pl = PandaLogger()\npl = made()\nheld = pl.getLogger('a')", (), _ALL),
    ("def logger():\n    pass\nlogging = logger()\nheld = logging.getLogger('panda.log.a')", (), _ALL),
    ("from pandacommon.pandalogger import PandaLogger as p\nheld = p.getLoggerWrapper('panda.log.a')", ("ERROR",),
     _NONE),
    ("from elsewhere import setup_logger\nheld = setup_logger('a')", (), _ALL),
    ("held = PandaLogger().getHttpLogger('a')", (), _NONE),  # panda.mon.a
])  # fmt: skip
def test_a_walked_past_maker_is_told_by_what_its_name_is_bound_to(tmp_path: Path, made: str, a: tuple,
                                                                  changed: tuple) -> None:  # fmt: skip
    past = f"{_PAST}{made}\nheld.setLevel(40)\n"
    _hits, loggers = _build(tmp_path / PACKAGE, {"m.py": _P.replace("{use}", "pass")}, past)
    named = {name: _of(loggers, f"_{name} = PandaLogger()") for name in _ALL}
    assert named["a"].levels == a and named["b"].levels == ()
    assert tuple(name for name, one in named.items() if one.why("handlers") == "handlers changed") == changed


@pytest.mark.parametrize(("use", "changed"), [
    ("_a.setLevel(lg.ERROR)", _NONE), ("_a.setLevel(ERROR)", _NONE), ("_a.setLevel(mine.ERROR)", _ONE),
    ("_a.addHandler(lg.FileHandler('x.log'))", _NONE), ("_a.addHandler(FileHandler('x.log'))", _ONE),
    ("_a.addHandler(lg.StreamHandler(sys.stdout))", _NONE), ("_a.addHandler(lg.StreamHandler(mine.stdout))", _ONE),
])  # fmt: skip
def test_logging_s_own_names_are_read_by_their_imports(tmp_path: Path, use: str, changed: tuple) -> None:
    source = _P.replace("{use}", use) + textwrap.dedent("""

        import logging as lg
        import sys
        from logging import ERROR

        import mine


        class FileHandler(logging.Handler):
            pass
    """)
    _hits, loggers = _build(tmp_path / PACKAGE, {"m.py": source})
    named = {name: _of(loggers, f"_{name} = PandaLogger()") for name in _ALL}
    assert tuple(name for name, one in named.items() if one.why("handlers") == "handlers changed") == changed


@pytest.mark.parametrize(("use", "file", "changed"), [
    # on what a getLogger gave: after it
    ('mine.addHandler(logging.FileHandler("/l/extra.log"))', "extra.log", ()),
    ('PandaLogger().getLogger("mine").addHandler(logging.FileHandler("/l/extra.log"))', "extra.log", ()),
    ('setup_logger("mine").addHandler(logging.FileHandler("/l/extra.log"))', "extra.log", ()),
    # by another way to the name: it may come before the first getLogger, which then opens no file
    ('logging.getLogger("panda.log.mine").addHandler(logging.FileHandler("/l/extra.log"))', None, ("mine",)),
    ('(mine if a else logging.getLogger("panda.log.mine")).addHandler(logging.FileHandler("/l/extra.log"))', None,
     ("mine",)),
    ('logging.getLogger("panda.log.mine").handlers.append(logging.FileHandler("/l/extra.log"))', None, ("mine",)),
    ('logging.getLogger("panda.log.mine").handlers = [logging.FileHandler("/l/extra.log")]', None, ("mine",)),
    ('setattr(logging.getLogger("panda.log.mine"), "handlers", [logging.FileHandler("/l/extra.log")])', None,
     ("mine",)),
    ("logging.config.dictConfig(Held.config)", None, ("mine", "other")),  # which names it sets is not read here
    ('logging.getLogger("elsewhere").addHandler(logging.FileHandler("/l/extra.log"))', None, ()),
    ('logging.getLogger("panda.log").addHandler(logging.FileHandler("/l/extra.log"))', None, ()),
])  # fmt: skip
def test_a_handler_laid_by_another_way_to_the_name_is_unread(tmp_path: Path, use: str, file: Any,
                                                             changed: tuple) -> None:  # fmt: skip
    source = f"""\
import logging
import logging.config

from pandacommon.pandalogger.logger_utils import setup_logger
from pandacommon.pandalogger.PandaLogger import PandaLogger

mine = PandaLogger().getLogger("mine")
other = PandaLogger().getLogger("other")


def lay(a):
    {use}
"""
    hits, loggers = _build(tmp_path / PACKAGE, {"m.py": source})
    assert [one.read for one in hits] == [not changed]
    at = {name: loggers[("pkg/m.py", _line(source, f"{name} = PandaLogger()"))] for name in ("mine", "other")}
    assert tuple(name for name, one in at.items() if one.why("handlers") == "handlers changed") == changed
    assert [one.file for one in at["mine"].handlers] == ([file] if file is not None else [])


@pytest.mark.parametrize(("name", "changed"), [("panda.log.mine", "handlers changed"), ("panda.log.other", None)])
def test_a_handler_a_walked_past_file_lays_by_name_is_unread(tmp_path: Path, name: str, changed: Any) -> None:
    source = """\
from pandacommon.pandalogger.PandaLogger import PandaLogger

mine = PandaLogger().getLogger("mine")
"""
    past = f'import logging\nheld = logging.getLogger("{name}")\nheld.addHandler(logging.FileHandler("/l/extra.log"))\n'
    hits, loggers = _build(tmp_path / PACKAGE, {"m.py": source}, past)
    assert [(one.form, one.receiver, one.read) for one in hits] == [("add-handler", "names", changed is None)]
    mine = loggers[("pkg/m.py", _line(source, "mine ="))]
    assert mine.why("handlers") == changed and not mine.handlers


@pytest.mark.parametrize(("name", "changed"), [("panda.log.mine", "handlers changed"), ("panda.log.other", None)])
def test_a_literal_config_s_handler_is_unread(tmp_path: Path, name: str, changed: Any) -> None:
    source = f"""\
import logging.config

from pandacommon.pandalogger.PandaLogger import PandaLogger

mine = PandaLogger().getLogger("mine")


class Held:
    _config = {{
        "version": 1,
        "disable_existing_loggers": False,
        "handlers": {{"h": {{"class": "logging.FileHandler", "filename": "/l/extra.log", "level": "INFO"}}}},
        "loggers": {{"{name}": {{"handlers": ["h"], "level": "INFO"}}}},
    }}

    def __init__(self):
        logging.config.dictConfig(self._config)
"""
    hits, loggers = _build(tmp_path / PACKAGE, {"m.py": source})
    assert [(one.form, one.receiver, one.read) for one in hits] == [("dict-config", "names", changed is None)]
    mine = loggers[("pkg/m.py", _line(source, "mine ="))]
    assert mine.why("handlers") == changed and not mine.handlers


# --- how a line comes into its file (V71 design_append d1; R2211, R2212) ---

#: Each way to make a handler that opens its file for append, or says nothing of one.
_APPENDS = """\
import logging
import logging.config
import logging.handlers
import socketserver
import sys
from collections.abc import Callable
from logging import FileHandler as Named
from logging.handlers import RotatingFileHandler
from typing import Optional


PATH = "logging.FileHandler is named here, and no class is"


class Served(socketserver.BaseRequestHandler):
    def handle(self):
        return None


class Form(logging.Formatter):
    mode = "w"


class Echo(logging.Handler):
    def close(self):
        mode = "w"
        return mode


class Reader:
    mode = "w"

    def flush(self):
        self.mode = "r"


class Below(Reader):
    def emit(self, record):
        self.mode = "w"


CONFIG = {"handlers": {"access": {"class": "logging.StreamHandler", "stream": "ext://sys.stdout", "formatter": PATH},
                       "file": {"class": "logging.FileHandler", "filename": PATH, "mode": "a"}}}


def served(run):
    held = [{"class": "logging.FileHandler", "filename": PATH}]
    run(held)
    run({"loggers": {"one": {"handlers": ["access"], "level": "INFO"}}}, {"version": 2, "class": PATH})
    run(log_config=CONFIG, other={"class": "logging.StreamHandler"}, kind={"class": "seat", "row": 1})


def read(one: Reader, make):
    setattr(one, "mode", "r")
    return make(logging.NullHandler)


def given_back(one: Optional[logging.FileHandler], two: logging.FileHandler | None,
               asks: Callable[[Named], bool]) -> logging.FileHandler:
    return one or two


def made(path, size, log: logging.Logger, given: logging.FileHandler) -> "logging.FileHandler | None":
    logging.FileHandler(path)
    logging.FileHandler(path, "a")
    logging.FileHandler(path, encoding="utf-8", mode="a")
    Named(filename=path)
    RotatingFileHandler(path, maxBytes=size, backupCount=2)
    RotatingFileHandler(path, "a", size)
    logging.handlers.TimedRotatingFileHandler(path, "h", 24, 1)
    logging.handlers.WatchedFileHandler(path, "a")
    logging.basicConfig(filename="/tmp/one.log", filemode="a")
    logging.basicConfig(level=logging.INFO)
    logging.basicConfig(stream=sys.stderr)
    logging.StreamHandler(None)
    logging.StreamHandler(stream=sys.stdout)
    logging.basicConfig(handlers=[logging.StreamHandler(), logging.FileHandler(path)])
    log.addHandler(logging.handlers.RotatingFileHandler(path, maxBytes=size))
    if size:
        two = Named(path)
    else:
        two = logging.NullHandler()
    log.addHandler(two)
    for taken in logging.getLogger("other").handlers:
        log.addHandler(taken)
    logging.config.dictConfig({"version": 1, "disable_existing_loggers": False, "handlers": {
        "one": {"class": "logging.StreamHandler"}, "two": {"class": "logging.FileHandler", "filename": "x.log"},
        "out": {"class": "logging.StreamHandler", "stream": "ext://sys.stdout"},
        "err": {"class": "logging.StreamHandler", "stream": "ext://sys.stderr"},
        "three": {"class": "logging.handlers.RotatingFileHandler", "filename": "y.log", "mode": "a"},
        "four": {"class": "logging.NullHandler"}}})
    held: logging.FileHandler = given
    if isinstance(held, (logging.FileHandler, Named)) and not isinstance(log, logging.FileHandler):
        return held
    return None
"""


def _configured(handlers: str, there: bool = False) -> str:
    """A dictConfig of *handlers*; the hit is at the call, or *there*, where a class of logging's own is spelled."""
    call, own = ("", "  # HIT") if there else ("  # HIT", "")
    return (f'def f():\n    logging.config.dictConfig({{"version": 1, "disable_existing_loggers": False,{call}\n'
            f'        "handlers": {handlers}}}){own}\n')  # fmt: skip


#: Each way that leaves open how a line comes into its file, a def or a class each; the hit's line is marked.
_OPEN = {
    "a mode by place": 'def f(path):\n    logging.FileHandler(path, "w")  # HIT\n',
    "a mode by name": 'def f(path):\n    Named(path, mode="w")  # HIT\n',
    "a mode that is not written": "def f(path, how):\n    logging.FileHandler(path, how)  # HIT\n",
    "a rotating one's": 'def f(path):\n    logging.handlers.RotatingFileHandler(path, "r+")  # HIT\n',
    "a watched one's": 'def f(path):\n    logging.handlers.WatchedFileHandler(path, mode="x")  # HIT\n',
    "a watched one's by place": 'def f(path):\n    logging.handlers.WatchedFileHandler(path, "w")  # HIT\n',
    "two modes": 'def f(path):\n    logging.FileHandler(path, "a", mode="w")  # HIT\n',
    "arguments spread": "def f(all):\n    logging.FileHandler(*all)  # HIT\n",
    "keywords spread": "def f(path, all):\n    logging.handlers.TimedRotatingFileHandler(path, **all)  # HIT\n",
    "the class bound to a name": "Made = logging.FileHandler  # HIT\n",
    "the class handed on": "def f(make):\n    return make(Named)  # HIT\n",
    "the class handed on second": "def f(make):\n    return make(1, Named)  # HIT\n",
    "the class asked of itself": "def f():\n    return isinstance(Named, type)  # HIT\n",
    "the class bound beside its type": "held: type = logging.FileHandler  # HIT\n",
    "the class as a decorator": "@Named  # HIT\ndef f():\n    pass\n",
    "a class of a table": 'MAKERS = {"file": logging.FileHandler}  # HIT\n',
    "a class below a file handler": "class Own(logging.FileHandler):  # HIT\n    pass\n",
    "a class below a stream handler": "class Own(logging.StreamHandler):  # HIT\n    pass\n",
    "a stream opened anew": 'def f(path):\n    logging.StreamHandler(open(path, "w"))  # HIT\n',
    "a stream that is none": 'def f():\n    logging.StreamHandler("out")  # HIT\n',
    "a stream handed in": "def f(out):\n    logging.StreamHandler(stream=out)  # HIT\n",
    "a stream handler's class handed on": "def f(make):\n    return make(logging.StreamHandler)  # HIT\n",
    "basicConfig's stream": 'def f(path):\n    logging.basicConfig(stream=open(path, "w"))  # HIT\n',
    "a configured stream": _configured('{"x": {"class": "logging.StreamHandler", "stream": "cfg://out"}}', True),
    "a configuration handed to a library": 'def f(run):\n    run(log_config={"handlers": {"x": {  # the class\n'
                                           '        "class": "logging.FileHandler", "mode": "w"}}})  # HIT\n',
    "a configured mode that is not written": 'def f(run, how):\n'
                                             '    run({"class": "logging.FileHandler", "mode": how})  # HIT\n',
    "a configured stream that is not written": 'def f(run, out):\n'
                                               '    run({"class": "logging.StreamHandler", "stream": out})  # HIT\n',
    "a configured handler spread": 'def f(run, more):\n    run({"class": "logging.FileHandler", **more})  # HIT\n',
    "a handler's class of another's name": 'def f(run):\n    run({"class": "logging.handlers.QueueHandler"})  # HIT\n',
    "a handler's class by its name": 'def f(load):\n    return load("logging.handlers.RotatingFileHandler")  # HIT\n',
    "a handler's class beside another": 'def f(run):\n    run({"class": "logging.NullHandler",\n'
                                        '         "kind": "logging.FileHandler"})  # HIT\n',
    "a handler's class under another key": 'KIND = {"kind": "logging.FileHandler"}  # HIT\n',
    "a mode laid on an object of no known class": 'def f(one):\n    one.mode = "w"  # HIT\n',
    "an emit laid by name on one": 'def f(one):\n    setattr(one, "emit", print)  # HIT\n',
    "a logger's own way to its handlers": "def f(log: logging.Logger, mine):\n    log.callHandlers = mine  # HIT\n",
    "a class that flushes itself": "class Own(logging.Handler):  # HIT\n    flush = None\n",
    **{f"a class with its own {one}": f"class Own(logging.Handler):  # HIT\n    def {one}(self):\n        pass\n"
       for one in ("emit", "_open", "acquire", "release", "createLock")},
    "one two below": "class Mid(logging.Handler):\n    pass\n\n\nclass Own(Mid):  # HIT\n    def handle(self, r):\n"
                     "        return True\n",
    "a mode laid on": 'def f(one: logging.FileHandler):\n    one.mode = "w"  # HIT\n',
    "another open laid on": "def f(one: logging.FileHandler, mine):\n    one._builtin_open = mine  # HIT\n",
    "a mode laid on by name": 'def f(one: logging.FileHandler):\n    setattr(one, "mode", "w")  # HIT\n',
    "a mode by the object's own": 'def f(one: logging.FileHandler):\n    one.__setattr__("mode", "w")  # HIT\n',
    "a mode by object's": 'def f(one: logging.FileHandler):\n    object.__setattr__(one, "mode", "w")  # HIT\n',
    "a mode taken off": 'def f(one: logging.FileHandler):\n    delattr(one, "mode")  # HIT\n',
    "an emit laid on": "def f(one: logging.StreamHandler, mine):\n    one.emit = mine  # HIT\n",
    "basicConfig's mode": 'def f():\n    logging.basicConfig(filename="/tmp/x.log", filemode="w")  # HIT\n',
    "basicConfig spread": "def f(all):\n    logging.basicConfig(**all)  # HIT\n",
    "another's handler laid": "def f(log: logging.Logger, path):\n    log.addHandler(Elsewhere(path))  # HIT\n",
    "a handler handed in": "def f(log: logging.Logger, one: logging.Handler):\n    log.addHandler(one)  # HIT\n",
    "a handler that may be another's": "def f(log: logging.Logger, c):\n    one = logging.StreamHandler()\n"
                                       "    if c:\n        one = Elsewhere()\n    log.addHandler(one)  # HIT\n",
    "a handler off an object": "def f(log: logging.Logger, me):\n    log.addHandler(me.handler)  # HIT\n",
    "no handler written": "def f(log: logging.Logger, all):\n    log.addHandler(*all)  # HIT\n",
    "the adding handed on": "def f(log: logging.Logger):\n    return log.addHandler  # HIT\n",
    "the adding by name": 'def f(log: logging.Logger):\n    return getattr(log, "addHandler")  # HIT\n',
    "basicConfig's handlers": "def f(one):\n    logging.basicConfig(handlers=[logging.StreamHandler(), one])  # HIT\n",
    "basicConfig's list": "def f(all):\n    logging.basicConfig(handlers=all)  # HIT\n",
    "a configured mode": _configured('{"x": {"class": "logging.FileHandler", "filename": "x", "mode": "w"}}', True),
    "a configured factory": _configured('{"x": {"()": "pkg.m.make"}}', True),
    "a configured factory beside a class": _configured('{"x": {"()": "a.b", "class": "logging.StreamHandler"}}', True),
    "a factory handed to a library": 'def f(run):\n    run(log_config={"handlers": {"x": {"()": "a.b"}}})  # HIT\n',
    **{f"another's class beside a {one}": f'def f(run):\n    run({{"class": "a.Kept", "{one}": "w"}})  # HIT\n'
       for one in ("filename", "stream", "mode")},
    "a class held in a name beside a file": 'def f(run, cls):\n    run({"class": cls, "filename": "x"})  # HIT\n',
    "another's class by its own arguments": 'def f(run):\n'
                                            '    run(log_config={"handlers": {"x": {"class": "a.Kept"}}})  # HIT\n',
    "a configured class held in a name": 'def f(run, cls):\n    run({"handlers": {"x": {"class": cls}}})  # HIT\n',
    "a configured handler of no class": 'def f(run):\n    run({"handlers": {"x": {"level": "INFO"}}})  # HIT\n',
    "a configured handler not written": 'def f(run, one):\n    run({"handlers": {"x": one}})  # HIT\n',
    "configured handlers spread": 'def f(run, all):\n    run({"handlers": {**all}})  # HIT\n',
    "configured handlers not written": 'def f(run, all):\n    run({"version": 1, "handlers": all})  # HIT\n',
    "a configuration changed after": 'def f(run):\n    held = {"x": {"class": "logging.FileHandler"}}  # HIT\n'
                                     '    held["x"]["mode"] = "w"\n    run(held)\n',
    "a configuration under two names": 'def f(run):\n    held = {"class": "logging.FileHandler"}  # HIT\n'
                                       '    other = held\n    other["mode"] = "w"\n    run(other)\n',
    "a module's configuration used twice": 'HELD = {"class": "logging.FileHandler"}  # HIT\n\n\ndef f(run):\n'
                                           '    HELD.update(mode="w")\n    run(HELD)\n',
    "a configuration put into another": 'def f(run, held):\n'
                                        '    held.update({"x": {"class": "logging.FileHandler"}})  # HIT\n',
    "a configuration copied": 'def f(run):\n    held = {"x": {"class": "logging.FileHandler"}}  # HIT\n'
                              '    other = dict(held)\n    other["x"]["mode"] = "w"\n    run(other)\n',
    "a configuration kept by its name": 'def f(run):\n    held = dict(x={"class": "logging.FileHandler"})  # HIT\n',
    "a configuration bound anew": 'def f(run, other):\n    held = {"class": "logging.FileHandler"}  # HIT\n'
                                  "    if other:\n        held = other\n    run(held)\n",
    "a configuration another def's name hands": 'def f():\n    held = {"class": "logging.FileHandler"}  # HIT\n'
                                                "    return held\n\n\ndef g(run, held):\n    run(held)\n",
    "a configuration given back": 'def f():\n    return {"class": "logging.FileHandler"}  # HIT\n',
    "a configuration bound twice": 'def f(run):\n    one = two = {"class": "logging.FileHandler"}  # HIT\n'
                                   "    run(one)\n",
    "a configuration bound to an element": 'def f(run, held):\n    held[0] = {"class": "logging.FileHandler"}  # HIT\n',
    "a configuration that is called": 'def f():\n    held = {"class": "logging.FileHandler"}  # HIT\n    held()\n',
    "a configuration only bound": 'HELD = {"class": "logging.FileHandler"}  # HIT\n',
    "a handler configured by no dict": _configured('{"x": 1}'),
    "handlers configured by no dict": _configured("[1]"),
    "a configured class of another's": _configured('{"x": {"class": "y.Z"}}'),
}  # fmt: skip
_HEAD = ("import logging\nimport logging.config\nimport logging.handlers\nfrom logging import FileHandler as Named\n"
         "from elsewhere import Elsewhere\n\n\n")  # fmt: skip
#: What breaks the premise by a form the census had before.
_KNOWN = {
    "another class of logging's": ("def f(q):\n    logging.handlers.QueueHandler(q)\n", "other"),
    "the handlers replaced": ("def f(log: logging.Logger, all):\n    log.handlers = all\n", "handlers-store"),
    "the handlers changed": ("def f(log: logging.Logger, one):\n    log.handlers.append(one)\n", "handlers-store"),
    "a stream laid on": ("def f(one: logging.FileHandler, s):\n    one.stream = s\n", "other"),
    "a configuration not written": ("def f(d):\n    logging.config.dictConfig(d)\n", "dict-config"),
    "a configuration's file": ("def f(path):\n    logging.config.fileConfig(path)\n", "file-config"),
    "the loggers' class": ("def f(c):\n    logging.setLoggerClass(c)\n", "logger-class"),
}


def _append_verdict(hits: Any) -> str:
    (verdict,) = [one.verdict for one in HB.stamp(hits).premises if one.key == C.LOG_HANDLERS_APPEND]
    return verdict


def test_handlers_that_open_for_append_are_no_hit(tmp_path: Path) -> None:
    hits, _loggers = _build(tmp_path / PACKAGE, {"m.py": _APPENDS})
    assert [one for one in hits if one.form == "file-mode"] == [] and _append_verdict(hits) == C.HOLDS
    assert HB.stamp(hits).forms[-1] == "file-mode"


@pytest.mark.parametrize("past", [False, True], ids=["corpus", "walked past"])
@pytest.mark.parametrize("name", _OPEN)
def test_what_leaves_open_how_a_line_comes_into_its_file_is_a_hit(tmp_path: Path, name: str, past: bool) -> None:
    source = _HEAD + _OPEN[name]
    hits, _loggers = _build(tmp_path / PACKAGE, {"m.py": "" if past else source}, source if past else "")
    found = [(one.line, one.receiver, one.read) for one in hits if one.form == "file-mode"]
    assert found == [(_line(source, "# HIT"), "handler", False)] and _append_verdict(hits) == C.BROKEN


@pytest.mark.parametrize("name", _KNOWN)
def test_a_use_the_census_does_not_read_breaks_it_too(tmp_path: Path, name: str) -> None:
    source, form = _KNOWN[name]
    hits, _loggers = _build(tmp_path / PACKAGE, {"m.py": _HEAD + source})
    assert [(one.form, one.read) for one in hits] == [(form, False)] and _append_verdict(hits) == C.BROKEN


def test_a_handler_that_cuts_its_file_is_no_read_add(tmp_path: Path) -> None:
    """FileHandler("x.log", "w") was given as read, with its file, and nothing named its mode."""
    source = _HEAD + """\
from pandacommon.pandalogger.PandaLogger import PandaLogger

_kept = PandaLogger().getLogger("kept")
_kept.addHandler(logging.FileHandler("/tmp/kept.log", "a"))
_cut = PandaLogger().getLogger("cut")
_cut.addHandler(logging.FileHandler("/tmp/cut.log", "w"))
"""
    hits, loggers = _build(tmp_path / PACKAGE, {"m.py": source})
    adds = {one.line: one.read for one in hits if one.form == "add-handler"}
    assert adds == {_line(source, "_kept.add"): True, _line(source, "_cut.add"): False}
    kept, cut = (loggers["pkg/m.py", _line(source, f"_{one} = ")] for one in ("kept", "cut"))
    assert [one.file for one in kept.handlers] == ["kept.log"] and kept.why("handlers") is None
    assert cut.handlers == () and cut.why("handlers") == "handlers changed"


# --- a configuration that a library takes ---

_CONFIG = '{"version": 1, "disable_existing_loggers": %s, "loggers": {"%s": {"level": "ERROR"}}}'
#: A configuration handed to a library, whether it is read, and whether the logger ``panda.log.a`` then answers partly.
_HANDED = {
    "of other loggers": (f"def f(run):\n    run(log_config={_CONFIG % (False, 'uvicorn')})\n", True, False),
    # laid by another way to the name of a PandaLogger logger: it may come before the first getLogger
    "of ours": (f"def f(run):\n    run(log_config={_CONFIG % (False, 'panda.log.a')})\n", False, True),
    "that turns the others off": (f"def f(run):\n    run(log_config={_CONFIG % (True, 'uvicorn')})\n", False, True),
    "that says nothing of them": ('def f(run):\n    run({"version": 1, "root": {"level": "ERROR"}})\n', False, True),
    "by its one name": (f"HELD = {_CONFIG % (False, 'uvicorn')}\n\n\ndef f(run):\n    run(HELD)\n", True, False),
    "changed after": (f"def f(run):\n    held = {_CONFIG % (False, 'uvicorn')}\n    held.clear()\n    run(held)\n",
                      False, True),
    "not written out in part": ('def f(run, some):\n    run({"version": 1, "disable_existing_loggers": False, '
                                '"loggers": some})\n', False, True),
}  # fmt: skip


@pytest.mark.parametrize("name", _HANDED)
def test_a_configuration_handed_to_a_library_is_read_as_a_dict_config(tmp_path: Path, name: str) -> None:
    source, read, partly = _HANDED[name]
    source = "from pandacommon.pandalogger.PandaLogger import PandaLogger\n\n_a = PandaLogger().getLogger('a')\n" + (
        source)  # fmt: skip
    hits, loggers = _build(tmp_path / PACKAGE, {"m.py": source})
    kind = "names" if read or name == "of ours" else "unknown"
    assert [(one.form, one.receiver, one.read) for one in hits] == [("dict-config", kind, read)]
    assert (loggers["pkg/m.py", 3].why("handlers") == "handlers changed") is partly
    assert _append_verdict(hits) == (C.HOLDS if read else C.BROKEN)


def test_a_configuration_that_nothing_names_again_sets_nothing(tmp_path: Path) -> None:
    source = f"HELD = {_CONFIG % (True, 'x')}\n\n\ndef f():\n    held = {_CONFIG % (True, 'x')}\n"
    hits, _loggers = _build(tmp_path / PACKAGE, {"m.py": source})
    assert hits == []


def test_a_dict_config_s_own_is_one_hit_and_a_dict_with_a_version_is_none(tmp_path: Path) -> None:
    source = f"""\
import logging.config

logging.config.dictConfig({_CONFIG % (False, "x")})
HELD = {_CONFIG % (False, "y")}
logging.config.dictConfig(HELD)


def f(duid):
    return {{"duid": duid, "version": 1}}
"""
    hits, _loggers = _build(tmp_path / PACKAGE, {"m.py": source})
    assert [(one.form, one.line, one.names) for one in hits] == [("dict-config", 3, ("x",)), ("dict-config", 5, ("y",))]


@pytest.mark.parametrize("key", ["handlers", "loggers", "root", "formatters", "filters", "incremental",
                                 "disable_existing_loggers"])  # fmt: skip
def test_a_version_beside_any_of_a_configuration_s_keys_is_one(tmp_path: Path, key: str) -> None:
    source = f'def f(run):\n    run({{"version": 1, "{key}": {{}}}})\n    run({{"{key}": {{}}}})\n'
    hits, _loggers = _build(tmp_path / PACKAGE, {"m.py": source})
    assert [(one.form, one.line, one.read) for one in hits] == [("dict-config", 2, False)]
