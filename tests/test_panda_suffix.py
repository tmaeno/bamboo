"""The logger's suffix (spec 7.4 / 11.1 / 11.3 v0.44.7; M1 step 3 part 2, the auditor's R505 / R506 / R508 / R509):
LogWrapper's memory figure by its seeMem, make_logger's under the premise P, a wrapper's after what it wraps, the
suffixes a chain may carry for a logger not known, the records PrintSite gets, core.prints.filled, the Logger's
JSON, and the two censuses the premises rest on -- one plant per form."""

from __future__ import annotations

import ast
import json
import textwrap
from pathlib import Path

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import expr as E
from bamboo.codemap.core import prints as P
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.keys import Module, SiteKey
from bamboo.codemap.panda import loggerbuild as B
from bamboo.codemap.panda import loggers as L
from bamboo.codemap.panda import printbuild as PB
from tests.codemap_roots import FIXTURE, fixture_roots

PACKAGE = "pkg"
MODULE = Module(FIXTURE, f"{PACKAGE}/m.py")
MEMORY = L.MEMORY_SUFFIX

_SOURCE = """\
from pandacommon.pandalogger.PandaLogger import PandaLogger
from pandacommon.pandalogger.LogWrapper import LogWrapper

_logger = PandaLogger().getLogger("DBProxy")


def mem(flag):
    on = LogWrapper(_logger, "on", seeMem=True)
    off = LogWrapper(_logger, "off", seeMem=False)
    plain = LogWrapper(_logger, "plain")
    fifth = LogWrapper(_logger, "fifth", 100, None, True)
    maybe = LogWrapper(_logger, "maybe", seeMem=flag)
    starred = LogWrapper(_logger, *flag)
    keyworded = LogWrapper(_logger, "kw", **flag)
    on.info("a line")
    maybe.info("a maybe line")
    return on, off, plain, fifth, maybe, starred, keyworded


def made():
    from pandacommon.pandalogger import logger_utils
    return logger_utils.make_logger(_logger, "tok")


def unhanded(log):
    stand = LogWrapper(log, "stand")
    stand.debug("through a stand-in")


def unknown(x):
    x.logger.warning("who")


def handed(log):
    log.error("handed")


def printed(n):
    print("count", n)
"""

_STACKED = """\
from pandacommon.pandalogger.PandaLogger import PandaLogger
from pandacommon.pandalogger.LogWrapper import LogWrapper

_logger = PandaLogger().getLogger("DBProxy")


def stacked():
    inner = LogWrapper(_logger, "in", seeMem=True)
    outer = LogWrapper(inner, "out", seeMem=True)
    return outer


def unhanded(log):
    stand = LogWrapper(log, "stand")
    stand.debug("through a stand-in")


def unknown(x):
    x.logger.warning("who")
"""


def _build(root: Path, source: str, profile_on: bool = False):
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(textwrap.dedent(source))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    sites = view.Sites(Builder(calls, calls.index).build(), calls.index, unheld={})
    flow = view.FlowView(calls.index)
    walk = B.WrapsWalk(flow, sites, lambda cls: (cls,))
    hits = B.suffix_makers([(MODULE, flow.index.trees[MODULE])])
    builder = B.LoggerBuilder(flow, sites, walk, (), hits, profile_on)
    loggers = builder.build()
    found = PB.build(flow, sites, walk, loggers, None, builder.carried)
    return builder, loggers, found


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory):
    return _build(tmp_path_factory.mktemp("suffix") / PACKAGE, _SOURCE)


def _line(source: str, text: str) -> int:
    return next(i for i, one in enumerate(textwrap.dedent(source).splitlines(), start=1) if text in one)


def _on(loggers, source: str, text: str, kind: str = "LogWrapper") -> L.Logger:
    line = _line(source, text)
    (one,) = [logger for logger in loggers if logger.key.span.line == line and logger.kind == kind]
    return one


def _records(found, source: str, text: str) -> list[P.PrintSite]:
    line = _line(source, text)
    return sorted((one for one in found if one.key.site.span.line == line), key=lambda one: one.key.template)


def test_a_logwrapper_s_own_suffix_by_its_seemem(built):
    """True by keyword or as the 5th positional: the memory figure; False or absent: none; not a constant, or a
    ``*`` / ``**`` that may hand it: both."""
    _builder, loggers, _found = built
    assert _on(loggers, _SOURCE, '"on", seeMem=True').suffix.parts == MEMORY
    assert _on(loggers, _SOURCE, '"fifth", 100').suffix.parts == MEMORY
    for text in ('"off", seeMem=False', '"plain")'):
        logger = _on(loggers, _SOURCE, text)
        assert logger.suffix.parts == () and logger.why("suffix") is None and logger.suffixes() == ((),)
    maybe = _on(loggers, _SOURCE, '"maybe", seeMem=flag')
    assert maybe.why("suffix") == "seeMem not constant" and maybe.suffixes() == ((), MEMORY)
    for text in ("LogWrapper(_logger, *flag)", '"kw", **flag'):  # a spread may hand seeMem (R510 1)
        spread = _on(loggers, _SOURCE, text)
        assert spread.why("suffix") == "seeMem not constant" and spread.suffixes() == ((), MEMORY), text


def test_make_logger_s_suffix_rests_on_p(built, tmp_path: Path):
    """P holds: no suffix; a form that may turn the flag on found: both."""
    _builder, loggers, _found = built
    assert _on(loggers, _SOURCE, "make_logger(_logger", "make_logger").suffixes() == ((),)
    _b, turned, _f = _build(tmp_path / PACKAGE, _SOURCE, profile_on=True)
    made = _on(turned, _SOURCE, "make_logger(_logger", "make_logger")
    assert made.why("suffix") == "memory profiling may be on" and made.suffixes() == ((), MEMORY)


def test_a_stand_in_wrapper_and_an_unknown_logger_take_both_choices_of_what_a_chain_carries(built):
    """(b): one suffix maker of one text in reach -- a stand-in's wrapped logger and an unknown one may write it or
    not.  A parameter's record holds no suffix: a reader fills it (R508)."""
    builder, loggers, found = built
    assert builder.carried == (MEMORY,)
    stand = _on(loggers, _SOURCE, 'LogWrapper(log, "stand")')
    assert stand.why("suffix") == "wraps a stand-in" and stand.suffixes() == ((), MEMORY)
    assert [one.template.suffix for one in _records(found, _SOURCE, 'stand.debug(')] == [(), MEMORY]
    unknown = _records(found, _SOURCE, 'x.logger.warning("who")')
    assert [(one.key.logger, one.key.template, one.template.suffix) for one in unknown] == [
        (None, 0, ()), (None, 1, MEMORY)]  # fmt: skip
    (handed,) = _records(found, _SOURCE, 'log.error("handed")')
    assert handed.key.logger == 0 and handed.template.suffix == () and handed.template.prefix == (E.Hole(None),)
    (printed,) = _records(found, _SOURCE, 'print("count", n)')  # the builtin print: no logger, so no suffix
    assert printed.key.logger is None and printed.level == "print"
    assert printed.template.prefix == () and printed.template.suffix == ()


def test_a_print_through_a_logger_that_writes_the_suffix_has_it_and_one_written_on_some_runs_has_two(built):
    _builder, _loggers, found = built
    (line,) = _records(found, _SOURCE, 'on.info("a line")')
    assert line.template.suffix == MEMORY
    assert P.print_site_from_json(json.loads(json.dumps(P.print_site_json(line)))) == line
    assert [one.template.suffix for one in _records(found, _SOURCE, 'maybe.info(')] == [(), MEMORY]


def test_a_chain_that_may_append_two_suffixes_leaves_no_one_set_for_what_is_not_known(tmp_path: Path):
    """R508's (a): a suffix maker wrapping one -- a known chain keeps its own (the outer's then the inner's), a
    stand-in and an unknown logger get one valueless hole."""
    builder, loggers, found = _build(tmp_path / PACKAGE, _STACKED)
    assert builder.carried is None
    assert _on(loggers, _STACKED, 'LogWrapper(inner, "out"').suffix.parts == P._joined(MEMORY + MEMORY)
    stand = _on(loggers, _STACKED, 'LogWrapper(log, "stand")')
    assert stand.suffix is None and stand.why("suffix") == "not one form"
    for text in ('stand.debug(', 'x.logger.warning("who")'):
        (one,) = _records(found, _STACKED, text)
        assert one.template.suffix == (E.Hole(None),), text


class _Texts:
    def __init__(self, prefix, suffixes):
        self.prefix, self._suffixes = prefix, suffixes

    def suffixes(self):
        return self._suffixes


def test_filled_puts_a_logger_s_prefix_and_each_suffix_around_the_parts():
    """R509: each Logger kind's form, an unknown logger with and without a set carried, a suffix not one form; the
    holes keyed by their places."""
    message = E.Template("fstring", (E.Literal("got "), E.Hole(E.Name("n"))))
    stdlib = _Texts(E.Template("concat", ()), ((),))
    assert P.filled(message, stdlib, (MEMORY,)) == [E.Template("fstring", message.parts, None, (), ())]
    marked = _Texts(E.Template("concat", (E.Literal("PandaID="), E.Hole(E.Name("job")), E.Literal(" "))), (MEMORY,))
    (one,) = P.filled(message, marked, ())
    assert one.prefix == marked.prefix.parts and one.suffix == MEMORY
    maybe = _Texts(E.Template("concat", ()), ((), MEMORY))
    assert [t.suffix for t in P.filled(message, maybe, ())] == [(), MEMORY]
    unread_prefix = _Texts(None, ((),))
    assert P.filled(message, unread_prefix, ())[0].prefix == (E.Hole(None),)
    assert [(t.prefix, t.suffix) for t in P.filled(message, None, (MEMORY,))] == [
        ((E.Hole(None),), ()), ((E.Hole(None),), MEMORY)]  # fmt: skip
    assert [t.suffix for t in P.filled(message, None, ())] == [()]
    assert [t.suffix for t in P.filled(message, None, None)] == [(E.Hole(None),)]
    assert [t.suffix for t in P.filled(message, _Texts(None, None), ())] == [(E.Hole(None),)]
    from bamboo.codemap.core import texts as T

    keys = T.hole_keys(one, "owner")
    assert sorted((k.in_prefix, k.in_suffix, k.index) for k in keys.values()) == [
        (False, False, 0), (False, True, 0), (True, False, 0)]  # fmt: skip


def test_a_logger_s_suffix_is_written_only_where_it_has_parts_or_is_null(built):
    _builder, loggers, _found = built
    for logger in loggers:
        written = L.logger_json(logger)
        assert ("suffix" in written) == (logger.suffix is None or bool(logger.suffix.parts))
        assert L.logger_from_json(json.loads(json.dumps(written))) == logger
    plain = L.logger_json(_on(loggers, _SOURCE, '"plain")'))
    with pytest.raises(ValueError):
        L.logger_from_json({**plain, "suffix": E.to_json(E.Template("concat", ()))})
    with pytest.raises(ValueError):
        unread = (("name", "through wraps"), ("prefix", "keyword mark"), ("suffix", "seeMem not constant"))
        L.Logger(plain_key(loggers), "LogWrapper", None, None, (), unread)  # a maybe-suffix must hold what is written


def plain_key(loggers) -> SiteKey:
    return _on(loggers, _SOURCE, '"plain")').key


def test_carried_suffixes_read_back_as_written():
    for carried in ((), (MEMORY,), None):
        assert P.carried_from_json(json.loads(json.dumps(P.carried_json(carried)))) == carried


def _census(fn, source: str, path: str = "pkg/m.py") -> list[tuple[int, str]]:
    tree = ast.parse(textwrap.dedent(source))
    return [(line, form) for _module, line, form in fn([(Module(FIXTURE, path), tree)])]


def test_the_suffix_maker_census_counts_each_form_once_and_not_a_type_test_or_the_maker_s_own_flag():
    """R506: by name and alias, seeMem by keyword or 5th positional, partial, a subclass, a reference handed on, a
    see_mem store -- not a type test, an annotation, a false constant or LogWrapper's own __init__."""
    found = _census(B.suffix_makers, """\
        import functools
        from pandacommon.pandalogger.LogWrapper import LogWrapper
        from pandacommon.pandalogger.LogWrapper import LogWrapper as LW
        Alias = LogWrapper
        a = LogWrapper(log, "a", seeMem=True)
        b = LogWrapper(log, "b", 100, None, flag)
        c = LW(log, "c", seeMem=on)
        d = Alias(log, "d", seeMem=True)
        e = functools.partial(LogWrapper, seeMem=True)
        class Mine(LogWrapper):
            pass
        register(LogWrapper)
        a.see_mem = True
        setattr(a, "see_mem", True)
        a.__dict__["see_mem"] = True
        ok = LogWrapper(log, "ok", seeMem=False)
        isinstance(a, LogWrapper)
        def f(x: LogWrapper) -> LogWrapper:
            return x
    """)
    assert sorted(found) == [(5, "seeMem"), (6, "seeMem"), (7, "seeMem"), (8, "seeMem"), (9, "partial"),
                             (10, "subclass"), (12, "handed on"), (13, "see_mem store"), (14, "see_mem store"),
                             (15, "see_mem store")]  # fmt: skip
    own = _census(B.suffix_makers, """\
        class LogWrapper:
            def __init__(self, log, prefix="", lineLimit=100, monToken=None, seeMem=False):
                self.see_mem = seeMem
    """, "pandacommon/pandalogger/LogWrapper.py")
    assert own == []
    flagged = _census(B.suffix_makers, """\
        def make_logger(tmp_log, token=None):
            return LogWrapper(tmp_log, token, seeMem=with_memory_profile)
    """, B.PROFILE_MODULE)
    assert flagged == [(2, "seeMem: the memory flag")]
    assert {form for _line, form in [*found, *flagged]} == set(B.SUFFIX_MAKER_FORMS)  # every form, the stamp's list


def test_the_memory_profile_census_counts_each_form_and_not_logger_utils_own_definitions():
    """R505 2: calls by name and alias, an alias import, a reference handed on, getattr / setattr naming it, an
    attribute store, a subscript store, an update keyed by it; in logger_utils, a second module-level store and a
    global in another function -- not the flag's first False, enable_memory_profiling's own store, a read."""
    found = _census(B.memory_profile_turns, """\
        from pandacommon.pandalogger import logger_utils
        from pandacommon.pandalogger.logger_utils import enable_memory_profiling as emp
        logger_utils.enable_memory_profiling()
        emp()
        hooks = [logger_utils.enable_memory_profiling]
        getattr(logger_utils, "enable_memory_profiling")()
        setattr(logger_utils, "with_memory_profile", True)
        logger_utils.with_memory_profile = True
        vars(logger_utils)["with_memory_profile"] = True
        logger_utils.__dict__.update(with_memory_profile=True)
    """)
    assert sorted(form for _line, form in found) == sorted([
        "import alias", "call", "call", "reference", "getattr", "setattr", "attribute store", "subscript store",
        "update"])  # fmt: skip
    own = _census(B.memory_profile_turns, """\
        with_memory_profile = False

        def enable_memory_profiling():
            global with_memory_profile
            with_memory_profile = True

        def make_logger(tmp_log):
            return LogWrapper(tmp_log, "x", seeMem=with_memory_profile)
    """, B.PROFILE_MODULE)
    assert own == []
    planted = _census(B.memory_profile_turns, """\
        with_memory_profile = False
        with_memory_profile = True

        def other():
            global with_memory_profile
            with_memory_profile = True
    """, B.PROFILE_MODULE)
    assert sorted(form for _line, form in planted) == ["global in another function", "module-level store"]
    assert {form for _line, form in [*found, *planted]} == set(B.PROFILE_FORMS)  # every form, the stamp's list


def test_an_unread_suffix_maker_leaves_no_one_set(tmp_path: Path):
    """A census hit the build does not read as a maker call (here a subclass) leaves carried None."""
    source = _SOURCE + "\n\nclass Mine(LogWrapper):\n    pass\n"
    builder, _loggers, found = _build(tmp_path / PACKAGE, source)
    assert builder.carried is None and not builder.suffix_makers_read  # (b) broken by the hit (step 4a)
    (one,) = _records(found, source, 'x.logger.warning("who")')
    assert one.template.suffix == (E.Hole(None),)



def test_the_suffix_maker_by_a_constant_name_getattr_is_counted_and_by_a_computed_one_is_the_boundary():
    """R549: ``getattr(lw, "LogWrapper")(...)`` is the maker's call; a false seeMem is the control; a computed name is
    unseen (computed-names, the boundary)."""
    found = _census(B.suffix_makers, """\
        import pandacommon.pandalogger.LogWrapper as lw
        a = getattr(lw, "LogWrapper")(log, "a", seeMem=True)
        b = getattr(lw, "LogWrapper")(log, "b", seeMem=False)
        c = getattr(lw, name)(log, "c", seeMem=True)
        register(getattr(lw, "LogWrapper"))
    """)
    assert sorted(found) == [(2, "seeMem"), (5, "handed on")]
