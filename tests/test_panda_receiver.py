"""A base method's callers narrowed by the receiver's class (M1 step 5a-4; design_5a4.md, the auditor's R606 section 3
and R627): reading ``self.<attr>`` for a receiver of class C, the walk drops a caller of the storing method only where
the call runs on the caller's own ``self`` (``B.f(self, ...)``, ``super().f(...)``, ``self.f(...)``; an instance method,
``self`` not rebound, ``super(X, obj)`` with obj that ``self``) and the caller's class is in no order of C or of a class
below it -- and only while every caller step since the store has been such a self-call.

The pins' case: setupper_atlas_plugin.py:99 (SetupperAtlasPlugin.run's ``self.logger``), whose dummy sibling's
``Base.__init__(self, ...)`` has no caller, so the walk said ``no caller`` for 108 sites on s and j.  The two dropped
shapes were written as strict-xfail locks before the build; the markers came off with it.
"""

import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import census as C
from bamboo.codemap.core import prints as P
from bamboo.codemap.core import unheld as U
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.instancestores import NONE as NO_INSTANCES
from bamboo.codemap.core.keys import DefKey
from bamboo.codemap.panda import censusbuild as CB
from bamboo.codemap.panda import handedbuild as HB
from bamboo.codemap.panda import logfiles as LF
from bamboo.codemap.panda import loggerbuild as LB
from bamboo.codemap.panda import loggers as L
from bamboo.codemap.panda import printbuild as PB
from tests.codemap_roots import fixture_roots

PACKAGE = "pkg"

_SOURCE = '''\
from pandacommon.pandalogger.PandaLogger import PandaLogger
from pandacommon.pandalogger.LogWrapper import LogWrapper

_logger = PandaLogger().getLogger("setupper")


class Base:
    def __init__(self, logger):
        self.logger = logger


class Atlas(Base):
    def __init__(self, logger):
        Base.__init__(self, logger)

    def run(self):
        LogWrapper(self.logger, "<run>").info("atlas run")


class Dummy(Base):
    def __init__(self, logger):
        Base.__init__(self, logger)


def make():
    return Atlas(LogWrapper(_logger, "x"))
'''

_DUMMY_CALL = "        Base.__init__(self, logger)\n\n\ndef make"


def _with(dummy_init: str = "", extra: str = "") -> str:
    """_SOURCE with the dummy's __init__ body replaced and *extra* appended."""
    source = _SOURCE.replace("class Dummy(Base):\n    def __init__(self, logger):\n        Base.__init__(self, logger)\n",
                             dummy_init or "class Dummy(Base):\n    def __init__(self, logger):\n"
                                           "        Base.__init__(self, logger)\n")  # fmt: skip
    return source + extra


class _InitLifted(view.Sites):
    """callers_of with the ``implicit:__init__`` stops lifted, as premises covering them would (R850): the walk read
    as it runs then.  By default every ``__init__``'s callers are never every one (R844 / R845), so a walk through
    one says ``caller unresolved``; a specific reason met beside it is the one kept (loggerbuild.kept_reason, R855)."""

    def callers_of(self, key: DefKey) -> view.Callers:
        said = super().callers_of(key)
        stops = tuple(one for one in said.stops if not one.startswith("implicit:__init__"))
        return view.Callers(said.calls, not stops, stops)


def _answer(tmp_path: Path, source: str, text: str = '"atlas run"', lifted: bool = False) -> LF.LogFiles:
    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(textwrap.dedent(source))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    builder = Builder(calls, calls.index)
    found = builder.build()
    hits, _figures = U.unheld_references(calls.index.trees.items(), [], calls.index, calls.typed.mro, found,
                                         builder.handed_nothing)  # fmt: skip
    forms = U.by_def(hits)
    flow = view.FlowView(calls.index)
    sites = (_InitLifted if lifted else view.Sites)(found, calls.index, unheld=forms)
    walk = LB.WrapsWalk(flow, sites, LB.related_of(calls.typed, calls.index), unheld=forms)
    loggers = LB.LoggerBuilder(flow, sites, walk).build()
    prints = PB.build(flow, sites, walk, loggers)
    handed = HB.build(flow, sites, walk, prints, forms)
    stamps = CB.stamps((), (), True, (), (), (), (), (), [], [one for one in hits if one.def_ in walk.read_callers],
                       nonlocal_stores=(), level_names=(), instances=NO_INSTANCES,
                       write_premises=(), handlers=None, sources=None)  # fmt: skip
    reader = LF.LogFilesReader(SimpleNamespace(
        loggers=[L.logger_json(one) for one in loggers], print_sites=[P.print_site_json(one) for one in prints],
        handed_loggers=[P.handed_json(one) for one in handed], censuses=[C.census_json(one) for one in stamps],
        stream_redirects=[]))  # fmt: skip
    line = next(i for i, one in enumerate(textwrap.dedent(source).splitlines(), start=1) if text in one)
    (site,) = [one for one in reader.sites() if one.span.line == line]
    answer = reader.of(site)
    assert answer is not None
    return answer


def _followed(answer: LF.LogFiles) -> bool:
    return [(one.file, one.how) for one in answer.files] == [("panda-setupper.log", LF.FOLLOWED)]


# --- dropped: a sibling's self-call -------------------------------------------------------------------------------


def test_a_sibling_s_explicit_base_init_on_its_self_is_not_the_receiver_s(tmp_path: Path) -> None:
    """The pins' setupper shape: Dummy's ``Base.__init__(self, logger)`` initialises a Dummy, in no order of Atlas or
    of a class below it -- dropped, so the atlas chain is followed, not ``no caller``."""
    # R844 / R845: Base.__init__'s and Atlas.__init__'s callers are never every one (implicit:__init__ via a dynamic
    # lookup): the module's file, caller unresolved; with the stops lifted, the narrowing gives the followed answer
    answer = _answer(tmp_path / "default", _SOURCE)
    assert not _followed(answer) and answer.reasons == ("caller unresolved",)
    assert _followed(_answer(tmp_path / "lifted", _SOURCE, lifted=True))


def test_a_sibling_s_super_init_is_dropped_too(tmp_path: Path) -> None:
    """R627 Q1: ``super().__init__(logger)`` runs on the caller's self (via instance)."""
    source = _with("class Dummy(Base):\n    def __init__(self, logger):\n        super().__init__(logger)\n")
    answer = _answer(tmp_path / "default", source)  # R844 / R845, as above
    assert not _followed(answer) and answer.reasons == ("caller unresolved",)
    assert _followed(_answer(tmp_path / "lifted", source, lifted=True))


# --- kept: the receiver may be the object the call runs on ------------------------------------------------------


@pytest.mark.parametrize("dummy_init", [
    # another object: `other` may be the receiver
    "class Dummy(Base):\n    def __init__(self, logger, other):\n        Base.__init__(other, logger)\n",
    # self rebound before the call (R627 Q1)
    "class Dummy(Base):\n    def __init__(self, logger, other):\n        self = other\n        Base.__init__(self, logger)\n",
    # super with an explicit object that is not the first parameter (R627 Q1)
    "class Dummy(Base):\n    def __init__(self, logger, other):\n        super(Dummy, other).__init__(logger)\n",
    # a static method: its first parameter is no self (R627 Q1)
    "class Dummy(Base):\n    @staticmethod\n    def build(obj, logger):\n        Base.__init__(obj, logger)\n",
])  # fmt: skip
def test_a_call_that_may_run_on_another_object_is_kept(tmp_path: Path, dummy_init: str) -> None:
    """Each of these calls may initialise the receiver; its caller has no caller, so the answer stays short of
    followed -- never narrowed to the atlas chain."""
    assert not _followed(_answer(tmp_path, _with(dummy_init)))


def test_a_constructor_of_a_class_inheriting_the_store_is_kept(tmp_path: Path) -> None:
    """A constructor ``Other(log)`` where Other inherits Base.__init__ runs on a new object, not the caller's self --
    kept (precision only): its logger, a parameter no call hands, keeps the answer short of followed."""
    source = _with("class Dummy(Base):\n    pass\n", "\n\nclass Other(Base):\n    pass\n\n\ndef other(log):\n"
                   "    return Other(log)\n")  # fmt: skip
    assert not _followed(_answer(tmp_path, source))


def test_a_diamond_in_the_corpus_keeps_the_sibling(tmp_path: Path) -> None:
    """D(Dummy, Atlas) in the corpus: a Dummy may be an Atlas, so Dummy's self-call is kept."""
    assert not _followed(_answer(tmp_path, _SOURCE + "\n\nclass D(Dummy, Atlas):\n    pass\n"))


def test_a_forward_past_a_constructor_clears_the_narrowing(tmp_path: Path) -> None:
    """R627's case: Dummy is below Atlas and inherits Base.__init__; an unrelated W.make(logger) returns Dummy(logger),
    and an unrelated V calls self.make(log).  The constructor is no self-call, so the branch past it is not narrowed:
    V's caller is kept and its logger reaches the answer."""
    source = '''\
from pandacommon.pandalogger.PandaLogger import PandaLogger
from pandacommon.pandalogger.LogWrapper import LogWrapper

_logger = PandaLogger().getLogger("setupper")


class Base:
    def __init__(self, logger):
        self.logger = logger


class Atlas(Base):
    def run(self):
        LogWrapper(self.logger, "<run>").info("atlas run")


class Dummy(Atlas):
    pass


class W:
    def make(self, logger):
        return Dummy(logger)


class V(W):
    def go(self):
        return self.make(LogWrapper(_logger, "v"))


def start():
    return V().go()
'''
    # R844 / R845: Dummy's inherited Base.__init__ stops (implicit:__init__ via a dynamic lookup): caller unresolved;
    # with the stops lifted, V's caller is kept and its logger reaches the answer
    answer = _answer(tmp_path / "default", source)
    assert [(one.file, one.how) for one in answer.files] == [("panda-setupper.log", LF.MODULE)]
    assert answer.reasons == ("caller unresolved",)
    answer = _answer(tmp_path / "lifted", source, lifted=True)
    assert ("panda-setupper.log", LF.FOLLOWED) in [(one.file, one.how) for one in answer.files]


def test_every_caller_dropped_is_no_caller(tmp_path: Path) -> None:
    """Atlas is constructed nowhere and Base.__init__'s one caller is Dummy's self-call: dropped, so no caller is left
    -- the walk stops `no caller`, never an empty answer that would read as no logger at all."""
    source = _SOURCE.replace("class Atlas(Base):\n    def __init__(self, logger):\n        Base.__init__(self, logger)\n\n",
                             "class Atlas(Base):\n").replace("    return Atlas(LogWrapper(_logger, \"x\"))\n",
                                                             "    return None\n")  # fmt: skip
    # R844 / R845 / R855: Base.__init__'s callers also stop (caller unresolved met first); the specific reason is kept,
    # and lifting the stops leaves it as it is
    for one, lifted in (("default", False), ("lifted", True)):
        answer = _answer(tmp_path / one, source, lifted=lifted)
        assert not _followed(answer) and "no caller" in answer.reasons
