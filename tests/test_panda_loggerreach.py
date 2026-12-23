"""panda.loggerreach over core.forward (M1c, design_forward d2; the auditor's R1770 - R1774): a logger followed from the
line it comes from, over the uses of a closed list, and what each plant does to a print's names."""

from __future__ import annotations

import ast
import dataclasses
import itertools
import json
import re
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import census as C
from bamboo.codemap.core import deployment, rebound, texts, view
from bamboo.codemap.core import forward as F
from bamboo.codemap.core import instancestores as IS
from bamboo.codemap.core import prints as P
from bamboo.codemap.core import unheld as U
from bamboo.codemap.core.bases import ClassBases
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.instancestores import NONE as NO_INSTANCES
from bamboo.codemap.core.keys import Module
from bamboo.codemap.core.models import KEYS_SCHEMA
from bamboo.codemap.panda import censusbuild as CB
from bamboo.codemap.panda import handedbuild as HB
from bamboo.codemap.panda import handlerbuild, movers
from bamboo.codemap.panda import logfiles as LF
from bamboo.codemap.panda import loggerbuild as LB
from bamboo.codemap.panda import loggerheld as LH
from bamboo.codemap.panda import loggerreach as LR
from bamboo.codemap.panda import loggers as L
from bamboo.codemap.panda import printbuild as PB
from bamboo.codemap.panda import view as panda_view
from bamboo.codemap.sql import statement
from tests.codemap_roots import FIXTURE, fixture_roots

PACKAGE = "pkg"
_M = """\
import copy
import logging
from typing import Any

from pandacommon.pandalogger.LogWrapper import LogWrapper
from pandacommon.pandalogger.PandaLogger import PandaLogger

_a = PandaLogger().getLogger("a")


class Base:
    def __init__(self, log_stream: LogWrapper) -> None:
        self._log_stream = log_stream

    def tagged(self, mark: str) -> LogWrapper:
        tmp_log = LogWrapper(self._log_stream, mark)
        tmp_log.debug("in tagged")
        return tmp_log


class Kid(Base):
    def run(self) -> None:
        log = self.tagged("run")
        log.info("in run")
        self.hand(log)

    def hand(self, log: LogWrapper) -> None:
        log.info("in hand")


class Other:
    def __init__(self, given: Any) -> None:
        self.log = given

    def work(self) -> None:
        self.log.info("other")


def start() -> None:
    Kid(_a).run()


{more}
"""


def _build(root: Path, more: str = "", past: str = "") -> SimpleNamespace:
    """The fixture corpus with *more* at its end, and the readings of one build over it."""
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    source = _M.replace("{more}", textwrap.dedent(more))
    (root / "m.py").write_text(source)
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    builder = Builder(calls, calls.index)
    placed = builder.build()
    walked = [(Module(FIXTURE, f"{PACKAGE}/past.py"), ast.parse(textwrap.dedent(past)))] if past else []
    hits, _figures = U.unheld_references(calls.index.trees.items(), walked, calls.index, calls.typed.mro, placed,
                                         builder.handed_nothing)  # fmt: skip
    forms = U.by_def(hits)
    sites = view.Sites(placed, calls.index, unheld=forms)
    flow = view.FlowView(calls.index)
    walk = LB.WrapsWalk(flow, sites, lambda cls: (cls,), unheld=forms)
    trees = list(calls.index.trees.items())
    stores = rebound.module_stores([*trees, *walked], [one.path for one, _ in trees], [one for one, _ in trees])
    bases = ClassBases(calls.index, walked, stores)
    made = LB.LoggerBuilder(flow, sites, walk).build()
    uses = handlerbuild.hits(flow, sites, walk, made, calls.typed, bases, walked)
    files = F.Files(trees, walked)
    follower = F.Follower(files, flow, sites, calls.typed, bases, LR.own_rule(files), LR.wrap_rule(files),
                          kin=LR.logs)  # fmt: skip
    loggers = handlerbuild.apply(uses, made)
    reading = LR.read(files, follower, L.by_key(loggers), ())
    prints = PB.build(flow, sites, walk, made)
    stamps = CB.stamps((), (), True, (), (), (), stores, (), [], hits, nonlocal_stores=(), level_names=(),
                       instances=NO_INSTANCES, write_premises=(), handlers=handlerbuild.stamp(uses),
                       sources=LR.stamp(reading))  # fmt: skip
    fragment = SimpleNamespace(
        loggers=[L.logger_json(one) for one in loggers], print_sites=[P.print_site_json(one) for one in prints],
        handed_loggers=[P.handed_json(one) for one in HB.build(flow, sites, walk, prints, forms)], stream_redirects=[],
        censuses=[C.census_json(one) for one in stamps], keys_schema=KEYS_SCHEMA, logger_reach={})  # fmt: skip
    held = LH.HeldReading(flow, sites, walk, follower.every)
    return SimpleNamespace(reading=reading, lines=source.splitlines(), fragment=fragment, held=held, walk=walk,
                           follower=follower, prints=[one.key.site for one in prints])  # fmt: skip


def _reading(root: Path, more: str = "", past: str = "") -> tuple[LR.Reading, list[str]]:
    built = _build(root, more, past)
    return built.reading, built.lines


def _text(site: Any, lines: list[str]) -> str:
    (text,) = re.findall(r"(?:\.info|\.debug|print_it)\(['\"]([^'\"]+)", lines[site.span.line - 1])
    return str(text)


def _read(root: Path, more: str = "", past: str = "") -> tuple[dict[str, set[str]], list[str], list[str]]:
    """The names of the sources reaching each print, by its text; what loses one; and the sources of no listed form."""
    reading, lines = _reading(root, more, past)
    found: dict[str, set[str]] = {}
    for one in reading.reaches:
        for site in one.prints:
            if site.span.module.path == f"{PACKAGE}/m.py":
                found.setdefault(_text(site, lines), set()).update(one.source.names or {f"{one.source.prefix}?"})
    unlisted = [f"{one.source.site.span.module.path}:{one.source.site.span.line}" for one in reading.reaches
                if one.source.names is None and not one.source.prefix]  # fmt: skip
    return found, sorted({step.use for one in reading.reaches for step in one.lost}), unlisted


_WAY = {"in tagged", "in run", "in hand"}


def test_a_logger_is_followed_through_an_attribute_a_wrapper_a_return_and_a_parameter(tmp_path: Path) -> None:
    found, lost, unlisted = _read(tmp_path / PACKAGE)
    assert {text for text, names in found.items() if names == {"panda.log.a"}} == _WAY == set(found)
    assert lost == [] and unlisted == []


@pytest.mark.parametrize(("more", "text", "names"), [
    # another logger comes in by the same attribute: both names
    ("_b = PandaLogger().getLogger('b')\ndef more() -> None:\n    Kid(_b).run()\n", "in run", {"a", "b"}),
    ("_b = PandaLogger().getLogger('b')\ndef more(k: Kid) -> None:\n    k._log_stream = _b\n", "in run", {"a", "b"}),
    ("_b = PandaLogger().getLogger('b')\ndef more(k: Kid) -> None:\n    setattr(k, '_log_stream', _b)\n", "in run",
     {"a", "b"}),
    ("_b = PandaLogger().getLogger('b')\ndef more(k: Kid, n: str) -> None:\n    setattr(k, n, _b)\n", "in run",
     {"a", "b"}),
    ("_b = PandaLogger().getLogger('b')\ndef more(k: Kid) -> None:\n    vars(k)['_log_stream'] = _b\n", "in run",
     {"a", "b"}),
    # the attribute read otherwise
    ("def more(k: Kid) -> None:\n    vars(k)['_log_stream'].info('more')\n", "more", {"a"}),
    ("def more(k: Kid) -> None:\n    k.__dict__['_log_stream'].info('more')\n", "more", {"a"}),
    ("def more(k: Kid, n: str) -> None:\n    getattr(k, n).info('more')\n", "more", {"a"}),
    # of no known class: where an object of the class comes, by hand, through a class handed on, or a lost one
    ("def more(k: Any) -> None:\n    k._log_stream.info('more')\nmore(Kid(_a))\n", "more", {"a"}),
    ("def more(k: Any) -> None:\n    k(_a)._log_stream.info('more')\nmore(Kid)\n", "more", {"a"}),
    ("def more(k: Any) -> None:\n    k._log_stream.info('more')\nmore(1)\n", "more", set()),
    ("import json\ndef more(k: Any) -> None:\n    k._log_stream.info('more')\nmore(json.loads('1'))\n", "more", {"a"}),
    ("def more(k: Other) -> None:\n    k._log_stream.info('more')\n", "more", set()),  # of none that holds it
    ("def more(k: Kid) -> None:\n    copy.copy(k)._log_stream.info('more')\n", "more", {"a"}),
    # containers, tuples by their place
    ("def more() -> None:\n    held = {'x': [_a]}\n    held['x'][0].info('more')\n", "more", {"a"}),
    ("def more() -> None:\n    held: list = []\n    held.append(_a)\n    for one in held:\n        one.info('more')\n",
     "more", {"a"}),
    ("def more() -> None:\n    log = _a\n    locals()['log'].info('more')\n", "more", {"a"}),
    ("def pair() -> tuple[int, LogWrapper]:\n    return 1, LogWrapper(_a)\ndef more() -> None:\n    n, log = pair()\n"
     "    log.info('more')\n", "more", {"a"}),
    ("def more() -> None:\n    globals()['_a'].info('more')\n", "more", {"a"}),
    ("def more(log: Any = _a) -> None:\n    (lambda: log.info('more'))()\n", "more", {"a"}),
])  # fmt: skip
def test_what_a_use_does_to_a_print_s_names(tmp_path: Path, more: str, text: str, names: set) -> None:
    found, lost, unlisted = _read(tmp_path / PACKAGE, more)
    assert found.get(text, set()) == {f"panda.log.{one}" for one in names}
    assert lost == [] and unlisted == []


#: A step of the closed list, each with the print it reaches ("more", "there") and one it does not ("never").
_STEPS: dict[str, tuple[str, set[str]]] = {
    "f(*args)": ("""
        def takes(n: int, log: LogWrapper) -> None:
            log.info("more")

        def start() -> None:
            args = (1, _a)
            takes(*args)
    """, {"more"}),
    "f(**kwargs), by the key": ("""
        def takes(log: LogWrapper, other: Any) -> None:
            log.info("more")
            other.info("never")

        def start() -> None:
            given = {"log": _a}
            takes(**given)
    """, {"more"}),
    "a def handed on by its name": ("""
        def takes(log: LogWrapper) -> None:
            log.info("more")

        def runs(f: Any) -> None:
            f(_a)

        runs(takes)
    """, {"more"}),
    "a class handed on by its name": ("""
        class Keeps:
            def __init__(self, log: LogWrapper) -> None:
                log.info("more")

        def runs(f: Any) -> None:
            f(_a)

        runs(Keeps)
    """, {"more"}),
    "a lambda's result": ("""
        def runs(f: Any) -> None:
            f().info("more")

        runs(lambda: _a)
    """, {"more"}),
    "functools.partial": ("""
        import functools

        def takes(n: int, log: LogWrapper) -> None:
            log.info("more")

        def start() -> None:
            functools.partial(takes, 1)(_a)
    """, {"more"}),
    "a property's getter": ("""
        class Gives:
            def __init__(self, held: LogWrapper) -> None:
                self._held = held

            @property
            def log(self) -> LogWrapper:
                return self._held

        def start(x: Any) -> None:
            Gives(_a).log.info("more")
            x.log.info("there")

        start(Gives(_a))
    """, {"more", "there"}),
    "a property's setter": ("""
        class Has:
            @property
            def log(self) -> LogWrapper:
                return self._log

            @log.setter
            def log(self, given: LogWrapper) -> None:
                given.info("there")
                self._log = given

        def start(h: Has) -> None:
            h.log = _a
            h.log.info("more")
    """, {"more", "there"}),
    "__setattr__": ("""
        class Hooked:
            def __setattr__(self, name: str, value: Any) -> None:
                value.info("more")

        def start(h: Hooked) -> None:
            h.log = _a
    """, {"more"}),
    "__getattr__ hands on the name asked": ("""
        class Wraps:
            def __init__(self, held: Kid) -> None:
                self.held = held

            def __getattr__(self, name: str) -> Any:
                return getattr(self.held, name)

        def start() -> None:
            wraps = Wraps(Kid(_a))
            wraps._log_stream.info("more")
            wraps.nothing.info("never")
    """, {"more"}),
    "with, for and an item": ("""
        class Opens:
            def __enter__(self) -> LogWrapper:
                return _a

            def __exit__(self, *args: Any) -> None:
                pass

            def __iter__(self) -> Any:
                yield _a

            def __getitem__(self, n: int) -> LogWrapper:
                return _a

        def start() -> None:
            with Opens() as log:
                log.info("more")
            for one in Opens():
                one.info("there")
            Opens()[0].info("third")
    """, {"more", "there", "third"}),
    "a dict's items, by the key": ("""
        class Plugin:
            def __init__(self, params: dict) -> None:
                for key, value in params.items():
                    setattr(self, key, value)

            def work(self) -> None:
                self.log.info("more")
                self.other.info("never")

        def start() -> None:
            Plugin({"log": _a, "other": 1}).work()
    """, {"more"}),
    "a class known by its form alone": ("""
        from typing import Protocol

        class Prints(Protocol):
            def info(self, text: str) -> None: ...

        def takes(log: Prints) -> None:
            log.info("more")

        def start() -> None:
            takes(_a)
    """, {"more"}),
    "a decorated function's result": ("""
        def dress(f: Any) -> Any:
            def inner() -> Any:
                got = f()
                got.info("there")
                return got
            return inner

        @dress
        def makes() -> LogWrapper:
            return _a

        def start() -> None:
            makes().info("more")
    """, {"more", "there"}),
    "matched": ("""
        def start(x: Any) -> None:
            match {"log": _a}:
                case {"log": held}:
                    held.info("more")
    """, {"more"}),
}


@pytest.mark.parametrize("step", _STEPS)
def test_each_step_of_the_closed_list_reaches_its_print_and_no_other(tmp_path: Path, step: str) -> None:
    more, reached = _STEPS[step]
    found, lost, unlisted = _read(tmp_path / PACKAGE, textwrap.dedent(more))
    assert {text for text in found if text not in _WAY} == reached
    assert all(found[text] == {"panda.log.a"} for text in reached) and lost == [] and unlisted == []


@pytest.mark.parametrize(("more", "opened"), [
    # what a library's own module binds is from outside
    ("import smtplib\ndef more(n: str, k: Kid) -> None:\n    getattr(smtplib, n).info('more')\n", True),
    # a number or a text a builtin gives opens nothing
    ("def more(x: Any) -> None:\n    x.info('more')\nmore(int('1'))\nmore(str(2))\nmore(_a)\n", False),
    ("import json\ndef more(x: Any) -> None:\n    x.info('more')\nmore(json.loads('1'))\nmore(_a)\n", True),
])  # fmt: skip
def test_a_print_is_open_where_its_logger_may_come_from_outside(tmp_path: Path, more: str, opened: bool) -> None:
    reading, lines = _reading(tmp_path / PACKAGE, more)
    assert [_text(site, lines) for site, _end in reading.opened] == (["more"] if opened else [])


def test_a_text_a_builtin_gives_in_a_file_mypy_does_not_read_opens_nothing(tmp_path: Path) -> None:
    past = "import json\ndef makes(x):\n    return str(x)\ndef loads(x):\n    return json.loads(x)\n"
    more = "from pkg.past import {0}\ndef more(x: Any) -> None:\n    x.info('more')\nmore({0}('1'))\nmore(_a)\n"
    for name, opened in (("makes", []), ("loads", ["more"])):
        reading, lines = _reading(tmp_path / name / PACKAGE, more.format(name), past)
        assert [_text(site, lines) for site, _end in reading.opened] == opened, name


# --- where the objects of a class are (Follower.where_is) ---

_FETCH = """
    import json

    class Keeper:
        def keep(self, thing: Any) -> None:
            self.thing = thing

    class Cache:
        def fetch(self, key: Any, log: Any) -> None:
            log.info("more")
            log.keep(self)

    def spreads(given: Any, args: Any) -> None:
        given.fetch(*args)

    def hands(given: Any) -> None:
        given.fetch("k", json.loads("1"))

    Cache().fetch("k", _a)
"""


def _class(follower: F.Follower, name: str) -> Any:
    named = [one for tree in follower.files.trees.values() for one in follower.files.classes_named(tree, name)]
    return next(key for key in map(follower.class_key, named) if key)


def test_what_is_seen_handed_in_counts_beside_a_caller_nobody_sees(tmp_path: Path) -> None:
    """Where the class's objects are not known, the spread call may be on one: a caller not seen.  It takes nothing off
    what the other call hands, a value from outside; before, it did, and the print said one name (r3fj's four)."""
    built = _build(tmp_path / PACKAGE, _FETCH)
    assert [_text(site, built.lines) for site, _end in built.reading.opened] == ["more"]
    assert built.follower.where_is(_class(built.follower, "Cache")) is None


#: Where Held's objects are is known in the end, and its own walk asks where *log* comes from: a call that spreads what
#: it hands may be on one of them as long as that is not known.
_HELD = """
class Held:
    def me(self) -> Any:
        return self

    def take(self, key: Any, log: Any) -> None:
        log.info("more")
        log.me()

def spreads(given: Any, args: Any) -> None:
    given.take(*args)

spreads(json.loads("1"), json.loads("2"))
Held().take("k", _a)
"""


def test_no_answer_hangs_on_what_was_asked_first(tmp_path: Path) -> None:
    """Every answer of the way back is one, whichever class was asked where it is before: none that was given while a
    class was not known yet is kept (r3fj)."""
    by = _build(tmp_path / PACKAGE, _FETCH + textwrap.indent(_CYCLE + _HELD, "    ")).follower
    kept = (by._made, by._raw, by._origins, by._unseen, by._puts, by._where)
    reads = [one for some in by.files.attributes.values() for one in some]
    classes = [_class(by, name) for name in ("Cache", "Held", "One", "Two")]

    def answers(first: list[Any]) -> tuple[list[Any], list[Any]]:
        for one in kept:
            one.clear()  # type: ignore[attr-defined]
        for one in first:
            by.where_is(one)
        return [by.origins(one.value) for one in reads], [by.where_is(one) for one in classes]

    ways = [answers(list(first)) for first in ([], *itertools.permutations(classes))]
    assert all(one == ways[0] for one in ways)
    assert [one is None for one in ways[0][1]] == [True, False, True, True]


#: An object of One comes back from Two's method and the other way round; each class has a call spelled as its method's,
#: on a value from outside, whose result goes to code outside.
_CYCLE = """
import json
import subprocess

class One:
    def through(self, thing: Any) -> Any:
        return thing

class Two:
    def beside(self, thing: Any) -> Any:
        return thing

def anywhere(x: Any, y: Any) -> None:
    subprocess.run(x.through(1))
    subprocess.run(y.beside(1))

anywhere(json.loads("1"), json.loads("2"))

one, two = One(), Two()
one.through(two)
two.beside(one)
"""


@pytest.mark.parametrize(("more", "comes_from"), [
    # nobody calls it; Python may, and a call spelled with the name hands it a value from outside besides
    ("def nobody(x: Any) -> None:\n    x.at\n", set()),
    ("class C:\n    def __call__(self, x: Any) -> None:\n        x.at\n", {F.UNSEEN}),
    ("class C:\n    def __call__(self, x: Any) -> None:\n        x.at\n"
     "def more(given: Any) -> None:\n    given.__call__(json.loads('1'))\n", {F.UNSEEN, F.OUTSIDE}),
    ("kept = lambda x: x.at\n", {F.UNSEEN}),
    # a call spelled with the name, on an object not known: what it hands; what it spreads is not seen, where an
    # object of the class may be there
    ("class C:\n    def m(self, k: Any, x: Any) -> None:\n        x.at\n"
     "def more(given: Any) -> None:\n    given.m(1, json.loads('1'))\n", {F.OUTSIDE}),
    ("class C:\n    def m(self, k: Any, x: Any) -> None:\n        x.at\n"
     "def more(given: Any, rest: Any) -> None:\n    given.m(*rest)\n", set()),
    ("class C:\n    def m(self, k: Any, x: Any) -> None:\n        x.at\nkept = [C]\n"
     "def more(given: Any, rest: Any) -> None:\n    given.m(*rest)\n", {F.UNSEEN}),
    ("class C:\n    def m(self, k: Any, x: Any) -> None:\n        x.at\nkept = [C]\n"
     "def more(given: Any, rest: Any) -> None:\n    given.m(1, json.loads('1'))\n    given.m(*rest)\n",
     {F.UNSEEN, F.OUTSIDE}),
    ("import pathlib\nclass C:\n    def m(self, k: Any, x: Any) -> None:\n        x.at\n"
     "def more(given: Any, p: pathlib.Path) -> None:\n    given.m(1, p)\n", {F.OUTSIDE}),
    # what stands in a rest is handed, by a call the record gives and by one it does not
    ("def rest(*x: Any) -> None:\n    x[0].at\nrest(json.loads('1'))\n", {F.OUTSIDE}),
    ("class C:\n    def m(self, *x: Any) -> None:\n        x[0].at\n"
     "def more(given: Any) -> None:\n    given.m(json.loads('1'))\n", {F.OUTSIDE}),
])  # fmt: skip
def test_where_what_a_parameter_holds_comes_from(tmp_path: Path, more: str, comes_from: set[str]) -> None:
    by = _build(tmp_path / PACKAGE, "import json\n" + more).follower
    (read,) = by.files.attributes["at"]
    assert by.origins(read.value) == comes_from


#: A class whose constructor asks what *x* is, read as a value nowhere; handed by a default to code outside, where the
#: walk loses it; and calls of a value.
_MADE = "class C:\n    def __init__(self, k: Any, x: Any) -> None:\n        x.at\n"
_KEPT = _MADE + "import atexit\ndef keeps(c: Any = C) -> None:\n    atexit.register(c)\n"
#: Python calls it: what it is handed, nobody sees.
_CALLS = "class More:\n  def __call__(self, given: Any, rest: Any, name: str) -> None:\n    "
_LOADED = "(1, json.loads('1'))\n"


@pytest.mark.parametrize(("more", "comes_from"), [
    # a value nothing tells may be the class only where the class goes: here outside, where it is lost
    (_MADE + _CALLS + "given" + _LOADED, set()), (_KEPT + _CALLS + "given" + _LOADED, {F.OUTSIDE}),
    (_MADE + _CALLS + "given(*rest)\n", set()), (_KEPT + _CALLS + "given(*rest)\n", {F.UNSEEN}),
    (_KEPT + _CALLS + "given(**rest)\n", {F.UNSEEN}), (_KEPT + _CALLS + "given(1)\n", set()),
    # an annotation, a class asked for and an attribute hand it on to nobody; a default does
    (_MADE + "def q(c: C, d: dict[str, C]) -> C | None:\n    e: list[C] = []\n    isinstance(e, C)\n    C.__name__\n"
     + _CALLS + "given" + _LOADED, set()),
    (_KEPT.replace("(c: Any = C)", "(*, c: Any = C)") + _CALLS + "given" + _LOADED, {F.OUTSIDE}),
    # a class followed whole is called where it comes to, and nowhere else
    (_MADE + "kept = [C]\n" + _CALLS + "given" + _LOADED, set()),
    (_MADE + "kept = [C]\n" + _CALLS + "kept[0]" + _LOADED, {F.OUTSIDE}),
    (_MADE + "kept = {'c': C}\n" + _CALLS + "for k, v in kept.items():\n      v" + _LOADED, {F.OUTSIDE}),
    (_MADE + "kept = {'c': C}\n" + _CALLS + "kept.get(name)" + _LOADED, {F.OUTSIDE}),
    (_MADE + "def q(c: Any) -> None:\n    c" + _LOADED + "q(C)\n", {F.OUTSIDE, F.UNSEEN}),  # unseen: q may keep it
    (_MADE + "def q(c: Any = C) -> None:\n    c" + _LOADED, {F.OUTSIDE}),
    (_MADE + "kept = {'c': C}\n" + _CALLS + "given" + _LOADED + "    kept['c'](2, 3)\n", set()),
    (_MADE + "kept: dict[str, Any] = {}\nkept['c'] = C\n" + _CALLS + "kept.get(name)" + _LOADED, {F.OUTSIDE}),
    (_MADE + "kept: dict[str, Any] = {}\nkept['c'] = C\n" + _CALLS + "got = kept.get\n    got(name)" + _LOADED,
     {F.OUTSIDE}),
    (_MADE + "_a.info(C)\n" + _CALLS + "given" + _LOADED, {F.UNSEEN}),  # unseen: what is handed it may call it
    # one below it goes outside; the class of an object that may be of it does
    (_KEPT.replace("Any = C", "Any = D").replace("import atexit", "class D(C):\n    pass\nimport atexit") + _CALLS
     + "given" + _LOADED, {F.OUTSIDE}),
    (_MADE + "import atexit\n" + _CALLS + "atexit.register(type(name))\n    given" + _LOADED, set()),
    (_MADE + "import atexit\n" + _CALLS + "atexit.register(type(rest))\n    given" + _LOADED, {F.OUTSIDE}),
    (_MADE + "import atexit\n" + _CALLS + "atexit.register(rest.__class__)\n    given" + _LOADED, {F.OUTSIDE}),
    # made a text or compared, it goes nowhere: a print makes one of what it is handed
    (_MADE + _CALLS + "print(type(rest))\n    f'{type(rest)}'\n    type(rest) in name\n    _a.info(type(rest))\n"
     "    given" + _LOADED, set()),
    # where it goes further than its name: a decorator, a metaclass, __subclasses__, an import of every name
    (_MADE.replace("class C:", "def deco(c: Any) -> Any:\n    return c\n@deco\nclass C:") + _CALLS + "given" + _LOADED,
     {F.OUTSIDE}),
    (_MADE.replace("class C:", "class M(type):\n    pass\nclass C(metaclass=M):") + _CALLS + "given" + _LOADED,
     {F.OUTSIDE}),
    (_MADE + "Base.__subclasses__()\n" + _CALLS + "given" + _LOADED, {F.OUTSIDE}),
    (_MADE.replace("class C:", "from dataclasses import dataclass\n@dataclass(frozen=True)\nclass C:") + _CALLS
     + "given" + _LOADED, set()),
    # a class inside a class, read off it
    ("class H:\n    " + _MADE.replace("\n    ", "\n        ") + _CALLS + "json.loads('1')(H.C)\n    given" + _LOADED,
     {F.OUTSIDE}),
    ("class H:\n    " + _MADE.replace("\n    ", "\n        ") + _CALLS + "given" + _LOADED, set()),
    # by mypy, where it names the class; an object is none
    (_MADE + "def more(given: type[C]) -> None:\n    given" + _LOADED, {F.OUTSIDE}),
    (_MADE + "class D(C):\n    pass\ndef more(given: type[D]) -> None:\n    given" + _LOADED, {F.OUTSIDE}),
    (_MADE.replace("class C:", "class B:\n    pass\nclass C(B):") + "def more(given: type[B]) -> None:\n    given"
     + _LOADED, {F.OUTSIDE}),
    (_KEPT + "import pathlib\n" + _CALLS.replace("given: Any", "given: pathlib.Path") + "given" + _LOADED, set()),
    (_KEPT + "from typing import Callable\n" + _CALLS.replace("given: Any", "given: Callable[..., Any]") + "given"
     + _LOADED, {F.OUTSIDE}),
    (_KEPT + "def more(given: type[Other]) -> None:\n    given" + _LOADED, set()),
    (_KEPT + "class D:\n    def __call__(self, *x: Any) -> None:\n        pass\ndef more(given: D) -> None:\n    given"
     + _LOADED, set()),
    # by a name computed at run time off what may be a module; by one that is, the class's own name alone
    (_MADE + _CALLS + "getattr(given, name)" + _LOADED, {F.OUTSIDE}),
    (_MADE + _CALLS + "getattr(name, name)" + _LOADED, set()),
    (_MADE + _CALLS + "globals()[name]" + _LOADED, {F.OUTSIDE}),
    (_MADE + _CALLS + "given.__dict__[name]" + _LOADED, {F.OUTSIDE}),
    (_MADE + _CALLS + "getattr(given, 'C')" + _LOADED, {F.OUTSIDE}),
    (_MADE + _CALLS + "getattr(given, 'D')" + _LOADED, set()),
    (_MADE + _CALLS + "given.C" + _LOADED, {F.OUTSIDE}), (_MADE + _CALLS + "given.D" + _LOADED, set()),
    (_MADE + _CALLS + "held = given.C\n    held" + _LOADED, {F.OUTSIDE}),
    # the class of an object
    (_MADE + _CALLS + "type(given)" + _LOADED, {F.OUTSIDE}),
    (_MADE + _CALLS + "given.__class__" + _LOADED, {F.OUTSIDE}),
    (_MADE + "def more(given: Other) -> None:\n    type(given)" + _LOADED, set()),
    (_MADE + "def q(v: Any) -> None:\n    type(v)" + _LOADED + "q(Other(_a))\n", set()),
    # raised: the class is no exception's
    (_KEPT + _CALLS + "raise given" + _LOADED, set()),
    (_KEPT.replace("class C:", "class C(getattr(json, 'x')):") + _CALLS + "raise given" + _LOADED,
     {F.OUTSIDE, F.UNSEEN}),  # unseen: an unpickle runs an exception's
    # what mypy says is of no class of the object followed hands nothing
    (_KEPT + "import pathlib\n" + _CALLS.replace("rest: Any", "rest: pathlib.Path") + "given(1, rest)\n", set()),
    (_KEPT + _CALLS + "given(1, name)\n    given(1, 'a')\n    given(1, f'{name}')\n", set()),
    (_KEPT + _CALLS + "given(1, _a)\n", {F.ITSELF}),
    (_KEPT + _CALLS + "given(1, logging.getLogger('b'))\n", {F.ITSELF}),
])  # fmt: skip
def test_who_may_call_a_constructor_by_a_value(tmp_path: Path, more: str, comes_from: set[str]) -> None:
    """R1854: what is called is told first; a call that may be the class hands what it shows."""
    by = _build(tmp_path / PACKAGE, "import json\n" + more).follower
    (read,) = by.files.attributes["at"]
    assert by.origins(read.value) == comes_from
    assert bool(by.spreading) is ("given(*" in more and F.UNSEEN in comes_from)


def test_a_class_a_file_imports_with_every_name_may_be_called_anywhere(tmp_path: Path) -> None:
    more = "import json\n" + _MADE + _CALLS + "given" + _LOADED
    for past, comes_from in (("from pkg.m import *\n", {F.OUTSIDE}), ("from json import *\n", set())):
        by = _build(tmp_path / str(len(past)) / PACKAGE, more, past).follower
        (read,) = by.files.attributes["at"]
        assert by.origins(read.value) == comes_from


def test_an_exception_s_constructor_may_be_what_a_raise_calls(tmp_path: Path) -> None:
    more = _KEPT.replace("class C:", "class C(Exception):") + _CALLS + "raise given" + _LOADED
    by = _build(tmp_path / PACKAGE, "import json\n" + more).follower
    (read,) = by.files.attributes["at"]
    assert by.origins(read.value) == {F.OUTSIDE, F.UNSEEN}  # unseen: an unpickle runs it too


def test_what_is_called_may_be_the_class_by_the_name_a_file_imports_it_under(tmp_path: Path) -> None:
    more = "import json\n" + _MADE + _CALLS + "given.Made" + _LOADED
    for held, comes_from in (("from pkg.m import C as Made\n", {F.OUTSIDE}),
                             ("from pkg.m import Other as Made\n", set())):  # fmt: skip
        by = _build(tmp_path / str(len(held)) / PACKAGE, more + held).follower
        (read,) = by.files.attributes["at"]
        assert by.origins(read.value) == comes_from


def test_a_rest_is_a_tuple_of_its_own(tmp_path: Path) -> None:
    past = "import json\ndef rest(*x):\n    x.at\n    x[0].at\nrest(json.loads('1'))\n"
    by = _build(tmp_path / PACKAGE, "", past).follower
    whole, first = sorted(by.files.attributes["at"], key=lambda one: one.lineno)
    assert (by.origins(whole.value), by.origins(first.value)) == (set(), {F.OUTSIDE})


def test_a_class_named_in_an_annotation_s_part_is_handed_on_to_nobody(tmp_path: Path) -> None:
    kept = "\nclass K:\n    pass\nhere = K()\n"
    typed = "def f(k: dict[str, K], *, j: K | None = None) -> list[K]:\n    n: list[K] = []\n    return n\n"
    for more, known in ((typed, True),
                        ("held = {'k': K}\n", False), ("def f(k: Any = K) -> None:\n    pass\n", False),
                        ("def f(*, k: Any = K) -> None:\n    pass\n", False)):  # fmt: skip
        by = _build(tmp_path / str(len(more)) / PACKAGE, kept + more).follower
        assert (by.where_is(_class(by, "K")) is not None) is known, more


def test_two_classes_that_rest_on_each_other_are_not_known(tmp_path: Path) -> None:
    """Were each taken to be nowhere else at the start, the other's calls would not count, and both would be closed."""
    by = _build(tmp_path / PACKAGE, _CYCLE).follower
    assert [by.where_is(_class(by, one)) for one in ("One", "Two")] == [None, None]
    assert by.rounds == [(3, 2)]  # one round asks for the other class, one answers both, one moves nothing


def test_a_class_that_gets_known_lets_the_next_round_know_the_other(tmp_path: Path) -> None:
    """With nothing done to what One's method gives, Two's objects are known; so the call on a value from outside is
    none of Two's, and One's are too."""
    by = _build(tmp_path / PACKAGE, _CYCLE.replace("subprocess.run(x.through(1))", "pass")).follower
    assert None not in [by.where_is(_class(by, one)) for one in ("One", "Two")]
    assert by.rounds == [(4, 2)]


def test_a_round_that_says_more_places_than_the_one_before_is_refused(tmp_path: Path, monkeypatch: Any) -> None:
    by = _build(tmp_path / PACKAGE).follower
    kid, said = _class(by, "Kid"), iter([frozenset({1}), frozenset({1, 2})])
    monkeypatch.setattr(F.Follower, "_followed_class", lambda _self, _cls: next(said))
    with pytest.raises(F.WhereWidened, match="round 2 says more places"):
        by.where_is(kid)
    monkeypatch.setattr(F.Follower, "_followed_class", lambda _self, _cls, turns=iter([frozenset(), None]): next(turns))
    with pytest.raises(F.WhereWidened, match="round 2"):
        by.where_is(kid)


def test_a_class_first_asked_for_in_a_round_that_moves_nothing_is_settled_too(tmp_path: Path, monkeypatch: Any) -> None:
    by = _build(tmp_path / PACKAGE).follower
    kid, base, turns = _class(by, "Kid"), _class(by, "Base"), []

    def followed(self: F.Follower, cls: Any) -> frozenset[int]:
        turns.append(cls)
        if len(turns) == 2:
            assert self.where_is(base) is None  # not known yet
        return frozenset({1})

    monkeypatch.setattr(F.Follower, "_followed_class", followed)
    assert by.where_is(kid) == {1} and by._where[base] == {1}


@pytest.mark.parametrize("more", [
    "make = Other\nkept = make(_a)\nclass Plain(Base): ...\nPlain(_a)\n",
])  # fmt: skip
def test_a_class_under_another_name_is_told_by_what_the_call_runs(tmp_path: Path, more: str) -> None:
    by = _build(tmp_path / PACKAGE, more).follower
    made = next(one for one in by.files.calls if ast.unparse(one.func) == "make")
    assert by._made_by(made) == {_class(by, "Other")}


@pytest.mark.parametrize("more", [
    "class Plain:\n    def m(self) -> None: ...\nkept = Plain()\n",  # no __init__ of the files
    "class Plain(Base):\n    def m(self) -> None: ...\nkept = Plain(_a)\n",  # one from above
])  # fmt: skip
def test_an_object_is_where_the_call_that_names_its_class_makes_it(tmp_path: Path, more: str) -> None:
    by = _build(tmp_path / PACKAGE, more).follower
    made = next(one for one in by.files.calls if ast.unparse(one.func) == "Plain")
    assert by._made_by(made) == {_class(by, "Plain")}
    assert id(made) in (by.where_is(_class(by, "Plain")) or ())


def test_a_walk_ends_at_its_first_loss(tmp_path: Path) -> None:
    """A lost logger is among those of every print; where else it goes is not walked."""
    more = "def more(f: Any) -> None:\n    f(_a)\n    f(LogWrapper(LogWrapper(_a)))\n    _a.info('own')\n"
    reading, _lines = _reading(tmp_path / PACKAGE, more)
    (one,) = [reach for reach in reading.reaches if reach.source.names == ("panda.log.a",)]
    assert len(one.lost) == 1


@pytest.mark.parametrize(("store", "reached"), [("", set()), ("smtplib.held = Kid(_a)\n", {"panda.log.a"}),
                                                ("setattr(smtplib, 'held', Kid(_a))\n", {"panda.log.a"}),
                                                ("vars(smtplib)['held'] = Kid(_a)\n", {"panda.log.a"})])  # fmt: skip
def test_a_library_a_file_stores_into_may_give_back_an_object_of_the_files(tmp_path: Path, store: str,
                                                                           reached: set[str]) -> None:  # fmt: skip
    use = "import smtplib\n" + store + "def more(n: str) -> None:\n    getattr(smtplib, n)._log_stream.info('more')\n"
    found, _lost, _unlisted = _read(tmp_path / PACKAGE, use)
    assert found.get("more", set()) == reached


@pytest.mark.parametrize(("more", "use"), [
    ("import json\ndef more() -> None:\n    json.dumps(_a)\n", None),  # it looks, and keeps nothing
    ("import json\ndef more() -> None:\n    json.loads(_a)\n", "handed to code outside: json.loads"),
    ("def more(f: Any) -> None:\n    f(_a)\n", "handed to code outside: f"),
    # a computed callee may be any method, and what is stored on the object: any print's logger from then on (R1789)
    ("class Runs:\n    def start(self, cmd: str) -> None:\n        getattr(self, cmd)(_a)\n\n"
     "    def do_x(self, log: LogWrapper) -> None:\n        log.info('more')\n",
     "handed to code outside: getattr(self, cmd)"),
    ("def more(**kw: Any) -> None:\n    pass\nmore(**{'log': _a})\n", None),
    ("class Box:\n    def put(self, x: Any) -> None:\n        pass\ndef more(q: Any) -> None:\n    q.put(_a)\n"
     "import json\nmore(json.loads('1'))\n", "handed to code outside: q.put"),  # Box's, or another's
    ("class Box:\n    def put(self, x: Any) -> None:\n        pass\ndef more() -> None:\n    Box().put(_a)\n", None),
    ("def more() -> None:\n    print_it = _a.info\n    print_it('x')\n", None),
    ("def more() -> Any:\n    return _a\n", None),  # to nobody in the files (R1772)
    ("def more(n: str) -> Any:\n    return getattr(Other(_a), n)\n", None),
    ("def more() -> Any:\n    return _a.parent\n", "gives another logger: .parent"),
    ("def more() -> Any:\n    return lambda: _a\n", None),
    ("import smtplib\nsmtplib.stderr = _a\n", "stored in a library's module"),
    ("import smtplib\nsetattr(smtplib, 'stderr', _a)\n", "stored in a library's module"),
    ("import threading\nheld = threading.Thread()\nheld.log = _a\n", "stored in an object from outside"),
])  # fmt: skip
def test_a_logger_that_goes_where_it_is_not_followed_is_lost(tmp_path: Path, more: str, use: Any) -> None:
    _found, lost, unlisted = _read(tmp_path / PACKAGE, more)
    assert lost == ([use] if use is not None else []) and unlisted == []


@pytest.mark.parametrize(("use", "lost"), [
    ("x = {}\nx.get('k')\n", []),  # another get: arguments this one does not take
    ("def more(x: Any) -> None:\n    x.get().info('more')\nmore(Held)\n", []),
    ("def more(x: dict) -> None:\n    x.get\n", []), ("def more(x: Any) -> Any:\n    return x.get\nmore(1)\n", []),
    ("def more(x: Any) -> Any:\n    return x.get\nmore(Held)\n", []),
])  # fmt: skip
def test_a_return_goes_to_every_call_spelled_so_that_may_be_one(tmp_path: Path, use: str, lost: list) -> None:
    held = "class Held:\n    @staticmethod\n    def get() -> LogWrapper:\n        return LogWrapper(_a)\n"
    end = "\ndef end() -> None:\n    Held.get().info('end')\n"
    found, steps, _unlisted = _read(tmp_path / PACKAGE, held + use + end)
    assert steps == lost and found["end"] == {"panda.log.a"}
    assert found.get("more", {"panda.log.a"}) == {"panda.log.a"} and ("more" in found) == ("info('more')" in use)


@pytest.mark.parametrize(("more", "past", "at"), [
    ("_b = _a.getChild('b')\n", "", "m"), ("_b = logging.Logger('b')\n", "", "m"),
    ("import json\nlog: logging.Logger = json.loads('1')\nlog.info('more')\n", "", None),  # said at the print
    ("", "log = other.getLogger('b')\n", "past"),
])  # fmt: skip
def test_a_logger_of_no_listed_form_is_a_source_of_any_name(tmp_path: Path, more: str, past: str, at: Any) -> None:
    _found, _lost, unlisted = _read(tmp_path / PACKAGE, more, past)
    assert [one.split("/")[1].split(".")[0] for one in unlisted] == ([at] if at is not None else [])


_B = "_b = PandaLogger().getLogger('b')\n"


@pytest.mark.parametrize(("more", "names", "not_a", "not_b", "not_mon"), [
    ("", ("a",), False, True, True), (_B, ("a",), False, True, True),  # b is never lost, and never comes there
    (_B + "def more(f: Any) -> None:\n    f(_b)\n", ("a", "b"), False, False, True),  # lost: it may be at any print
    # a name not read: any name with what is known of it before
    ("def more(f: Any, n: str) -> None:\n    f(PandaLogger().getHttpLogger(n))\n", None, False, True, False),
    ("def more(f: Any, n: str) -> None:\n    f(PandaLogger().getLogger(n))\n", None, False, False, True),
    ("def more(n: str) -> None:\n    PandaLogger().getLogger(n).info('more')\n", ("a",), False, True, True),
    # of no listed form: of any name where it comes, and only there -- or where it is lost
    ("_c = logging.Logger('c')\n", ("a",), False, True, True),
    ("Kid(logging.Logger('c')).run()\n", None, False, False, False),
    ("def more(f: Any) -> None:\n    f(logging.Logger('c'))\n", None, False, False, False),
    # a value nothing in the files explains comes in three steps before the print (R1774); one a caller nobody sees
    # hands in is the boundary's
    ("import json\ndef more(x: Any) -> None:\n    Kid(x).run()\nmore(json.loads('1'))\n", None, False, False, False),
    ("def more(x: Any) -> None:\n    Kid(x).run()\nmore(_a)\nmore(None)\n", ("a",), False, True, True),
    ("def more(x: Any) -> None:\n    Kid(x).run()\n", ("a",), False, True, True),
    ("def more(x: str) -> None:\n    Kid(x).run()\n", ("a",), False, True, True),  # a class that is no logger's
])  # fmt: skip
def test_the_names_a_print_s_logger_may_have(tmp_path: Path, more: str, names: Any, not_a: bool, not_b: bool,
                                             not_mon: bool) -> None:  # fmt: skip
    reading, lines = _reading(tmp_path / PACKAGE, more)
    (site,) = {one for reach in reading.reaches for one in reach.prints if _text(one, lines) == "in tagged"}
    said = LR.LoggerReach(reading).of(site)
    assert said.names == (tuple(f"panda.log.{one}" for one in names) if names is not None else None)
    assert [said.surely_not(one) for one in ("panda.log.a", "panda.log.b", "panda.mon.x")] == [not_a, not_b, not_mon]


def test_a_typed_logger_nobody_hands_in_is_no_source(tmp_path: Path) -> None:
    """A read typed as a logger where no known caller hands one, and a class nothing constructs: only a caller nobody
    sees comes there."""
    _found, lost, unlisted = _read(tmp_path / PACKAGE, """\
        def alone(log: LogWrapper) -> None:
            log.info('alone')


        class Never:
            def __init__(self, log: logging.Logger) -> None:
                self.held = log

            def work(self) -> None:
                self.held.info('never')
    """)
    assert lost == [] and unlisted == []


def _with_reach(built: SimpleNamespace) -> LF.LogFilesReader:
    """The reader of a dump: the reading written as the build writes it, and read back."""
    backward = LF.LogFilesReader(built.fragment)
    LR.refuse_disagreement(built.reading, backward)
    held = LR.reading_json(built.reading, LR.asked_here(backward), built.held.of(built.prints))
    built.fragment.logger_reach = json.loads(json.dumps(held))
    return LF.LogFilesReader(built.fragment)


def _site_of(built: SimpleNamespace, reader: LF.LogFilesReader, text: str) -> Any:
    (site,) = [one for one in reader.sites() if f"'{text}'" in built.lines[one.span.line - 1].replace('"', "'")]
    return site


def test_the_files_of_a_print_whose_logger_comes_through_a_constructor(tmp_path: Path) -> None:
    """The walk backward ends at the constructor, whose callers are never every one: its module's file as a guess."""
    built = _build(tmp_path / PACKAGE, _B + "def more(f: Any) -> None:\n    f(_b)\n    _a.info('own')\n")
    before = LF.LogFilesReader(built.fragment)
    site = _site_of(built, before, "in run")
    found = before.of(site)
    assert found is not None and (found.how, found.reasons, found.surely_in) == ("module", ("caller unresolved",), None)
    reader = _with_reach(built)
    found = reader.of(site)
    assert found is not None and found.how == "followed" and found.reasons == ()
    assert [one.file for one in found.files] == ["panda-a.log", "panda-b.log"]  # b is lost: it may be there
    assert found.surely_in == {"panda.log.a": ("panda-a.log",), "panda.log.b": ("panda-b.log",)}
    assert dict(found.premises)[C.LOGGERS_FOLLOWED] == "holds"
    own = _site_of(built, reader, "own")  # read whole backward: its answer stands, no lost logger on it
    found = reader.of(own)
    assert found is not None and found == before.of(own) and C.LOGGERS_FOLLOWED not in dict(found.premises)
    said = reader.logger_names_of(own)
    assert said is not None and said.names == ("panda.log.a",) and said.surely_not("panda.log.b")
    assert C.LOGGERS_FOLLOWED not in dict(said.premises)
    said = reader.logger_names_of(site)
    assert said is not None and said.names == ("panda.log.a", "panda.log.b") and said.surely_not("panda.log.c")
    assert dict(said.premises) == dict.fromkeys((C.LOGGERS_FOLLOWED, C.CALLERS_SEEN, C.MODULE_STORES_SEEN), C.HOLDS)
    stamp = next(one for one in built.fragment.censuses if one["name"] == C.LOGGER_SOURCES)
    stamp["premises"][0]["verdict"] = C.BROKEN
    said = panda_view.logger_names_of(built.fragment, site)
    assert said is not None and said.names is None and not said.surely_not("panda.log.c")  # a premise that breaks


def test_a_logger_with_no_file_among_those_that_may_come_is_named_and_closes_the_absence(tmp_path: Path) -> None:
    """The standard library's logger: a line through it is in no file read here, and none of the files' says it."""
    built = _build(tmp_path / PACKAGE, """
        _std = logging.getLogger("elsewhere")

        def twice() -> None:
            Kid(_std).run()
    """)
    reader = _with_reach(built)
    found = reader.of(_site_of(built, reader, "in run"))
    assert found is not None and [one.file for one in found.files] == ["panda-a.log"]
    assert found.unfiled == ("elsewhere",) and found.surely_in is None
    assert (found.how, found.reasons) == ("partly", ("standard-library logger",))
    said = reader.logger_names_of(_site_of(built, reader, "in run"))
    assert said is not None and said.names == ("elsewhere", "panda.log.a")


def test_a_logger_made_in_a_file_walked_past_is_named_with_no_file(tmp_path: Path) -> None:
    built = _build(tmp_path / PACKAGE, "from pkg.past import made\ndef more() -> None:\n    Kid(made()).run()\n",
                   "import logging\ndef made():\n    return logging.getLogger('past')\n")  # fmt: skip
    reader = _with_reach(built)
    found = reader.of(_site_of(built, reader, "in run"))
    assert found is not None and (found.unfiled, found.surely_in, found.how) == (("past",), None, "partly")


def test_what_is_no_print_s_record_is_not_in_the_dump(tmp_path: Path) -> None:
    more = """
        import json

        def more(x: Any) -> None:
            x.info("more")

        more(json.loads("1"))
        more(_a)
    """
    built = _build(tmp_path / PACKAGE, more)
    _with_reach(built)
    assert len(built.fragment.logger_reach["opened"]) == 1
    built.fragment.print_sites = [one for one in built.fragment.print_sites
                                  if P.print_site_from_json(one).key.site != built.reading.opened[0][0]]  # fmt: skip
    _with_reach(built)
    assert built.fragment.logger_reach["opened"] == []


def test_a_dump_from_before_has_no_forward_reading_and_one_of_another_version_is_refused(tmp_path: Path) -> None:
    built = _build(tmp_path / PACKAGE)
    reader = LF.LogFilesReader(built.fragment)
    assert reader.logger_names_of(_site_of(built, reader, "in run")) is None
    _with_reach(built)
    built.fragment.keys_schema = "0.45.34"
    with pytest.raises(LR.LoggerReachMissing):
        LF.LogFilesReader(built.fragment)


def test_the_calls_that_spread_what_they_hand_are_named_and_not_told_by_an_older_dump(tmp_path: Path) -> None:
    more = """
        class Kept:
            def __init__(self, log: Any) -> None:
                log.info("kept")

        def keeps(c: Any = Kept) -> None:
            import atexit
            atexit.register(c)

        class More:
            def __call__(self, given: Any, rest: Any) -> None:
                given(*rest)
    """
    built = _build(tmp_path / PACKAGE, more)
    (spread,) = built.reading.spreading
    assert built.lines[spread.span.line - 1].strip() == "given(*rest)"
    _with_reach(built)
    assert LR.of_fragment(built.fragment).reading.spreading == (spread,)
    built.fragment.keys_schema = "0.45.36"
    with pytest.raises(LR.KeyFormError):
        LR.of_fragment(built.fragment)
    del built.fragment.logger_reach["spreading"]
    assert LR.of_fragment(built.fragment).reading.spreading is None  # not told, never none
    built.fragment.keys_schema = KEYS_SCHEMA
    with pytest.raises(LR.KeyFormError):
        LR.of_fragment(built.fragment)


def test_two_readings_that_disagree_refuse_the_build(tmp_path: Path) -> None:
    built = _build(tmp_path / PACKAGE, "def more() -> None:\n    _a.info('own')\n")
    nowhere = LR.Reading(tuple(dataclasses.replace(one, prints=()) for one in built.reading.reaches))
    with pytest.raises(LR.ReadingsDisagree):
        LR.refuse_disagreement(nowhere, LF.LogFilesReader(built.fragment))


# --- the attribute of its method's own object a print writes through (panda.loggerheld) -------------------------------


def _held(root: Path, more: str = "", marks: Any = None) -> dict[str, tuple[str, str]]:
    """Each held print's attribute and the text of its store, by the print's text."""
    built = _build(root, more)
    if marks is not None:
        built.walk.instances = marks
    return {_text(site, built.lines): (one.attribute, built.lines[one.store.line - 1].strip())
            for one in built.held.of(built.prints) for site in one.prints}  # fmt: skip


_STORE = ("_log_stream", "self._log_stream = log_stream")


def test_a_print_through_what_the_object_s_own_method_gives_is_the_attribute_s(tmp_path: Path) -> None:
    held = _held(tmp_path / PACKAGE, """
        class More(Base):
            def late(self, on: bool) -> None:
                log = None
                if on:
                    log = self.tagged("late")
                log.info("in late")

            def bare(self) -> None:
                self._log_stream.info("bare")

            def two(self, on: bool) -> None:
                log = self.tagged("two") if on else LogWrapper(self.second, "x")
                log.info("one of two")

            def elsewhere(self, one: Base) -> None:
                one.tagged("other").info("another object's")
                one._log_stream.info("another's attribute")

            def again(self, one: Base) -> None:
                self = one
                self._log_stream.info("self bound again")

            @staticmethod
            def still(one: Base) -> None:
                one._log_stream.info("no object of its own")

            def handed(self, log: LogWrapper) -> None:
                log.info("handed in")

            def inner(self) -> None:
                def call(self) -> None:
                    self._log_stream.info("a function's own first parameter")
                call(self)
    """)
    assert held == {"in tagged": _STORE, "in run": _STORE, "in late": _STORE, "bare": _STORE,
                    "other": ("log", "self.log = given")}  # fmt: skip


def test_two_stores_over_the_classes_an_object_may_be_hold_nothing(tmp_path: Path) -> None:
    beside = """
        _b = PandaLogger().getLogger("b")

        class Beside(Base):
            def turn(self) -> None:
                self._log_stream = LogWrapper(_b, "")
    """
    alone = _held(tmp_path / "one" / PACKAGE, beside)
    assert "in tagged" not in alone and alone["in run"] == _STORE  # Base's print may be a Beside's; Kid's is not
    both = _held(tmp_path / "two" / PACKAGE, beside + """
        class Both(Kid, Beside):
            pass
    """)
    assert "in run" not in both  # a Kid may be a Both, which has the other store too


@pytest.mark.parametrize("marks", [IS.InstanceStores(names={"_log_stream": ["m.py:1 builtin"]}),
                                   IS.InstanceStores(every_name=["m.py:1 builtin"])])  # fmt: skip
def test_a_store_the_census_marks_holds_nothing(tmp_path: Path, marks: IS.InstanceStores) -> None:
    assert "in run" not in _held(tmp_path / PACKAGE, marks=marks)


def test_logger_held_is_read_off_the_dump_with_its_premise(tmp_path: Path) -> None:
    built = _build(tmp_path / PACKAGE)
    before = LF.LogFilesReader(built.fragment)
    site = _site_of(built, before, "in run")
    assert before.logger_held(site) is None  # a dump from before
    reader = _with_reach(built)
    held = panda_view.logger_held(built.fragment, site)
    assert held is not None and held == reader.logger_held(_site_of(built, reader, "in tagged"))
    assert (held.attribute, built.lines[held.store.line - 1].strip()) == _STORE
    assert held.premises == ((C.INSTANCE_STORES_SEEN, C.HOLDS),)
    assert reader.logger_held(_site_of(built, reader, "in hand")) is None  # handed in
    stamp = next(one for one in built.fragment.censuses if one["name"] == C.INSTANCE_STORES)
    stamp["premises"][0]["verdict"] = C.BROKEN
    assert panda_view.logger_held(built.fragment, site) is None


def test_the_names_a_reader_asks_by_are_the_view_s() -> None:
    """The querier's three (KEYS_SCHEMA, literals, rows_of) and this reading's, from the one published module."""
    assert panda_view.KEYS_SCHEMA is KEYS_SCHEMA and panda_view.literals is texts.literals
    assert panda_view.rows_of is deployment.rows_of
    assert panda_view.logger_held is LF.logger_held and panda_view.logger_names_of is LF.logger_names_of
    assert panda_view.FILLED_STAYS in movers.PREMISE_TEXTS and panda_view.filled_at_all is statement.filled_at_all
