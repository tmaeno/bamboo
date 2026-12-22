"""M1b: which files a print's line may be in, and whether it is surely there once the call ran (LogFile.landing, names;
design_m1b d2; the auditor's R1728, the querier's answers) -- on records the logger-handlers census was applied to, and
on those of a dump from before it.  And unread_writers_of, a followed writer counted for its own files alone."""

from __future__ import annotations

import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import census as C
from bamboo.codemap.core import deployment as D
from bamboo.codemap.core import prints as P
from bamboo.codemap.core import unheld as U
from bamboo.codemap.core import view
from bamboo.codemap.core.bases import ClassBases
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.instancestores import NONE as NO_INSTANCES
from bamboo.codemap.core.models import StreamRedirect
from bamboo.codemap.panda import censusbuild as CB
from bamboo.codemap.panda import handedbuild as HB
from bamboo.codemap.panda import handlerbuild
from bamboo.codemap.panda import logfiles as LF
from bamboo.codemap.panda import loggerbuild as LB
from bamboo.codemap.panda import loggers as L
from bamboo.codemap.panda import printbuild as PB
from bamboo.codemap.panda import unreadbuild as UB
from tests.codemap_roots import fixture_roots

PACKAGE = "pkg"
_M = """\
import json
import logging

from pandacommon.pandalogger.LogWrapper import LogWrapper
from pandacommon.pandalogger.PandaLogger import PandaLogger

_plain = PandaLogger().getLogger("plain")
_logger = PandaLogger().getLogger("DBProxy")
_loggerFiltered = PandaLogger().getLogger("DBProxyFiltered")
for handler in _loggerFiltered.handlers:
    handler.setLevel(logging.INFO)
    _logger.addHandler(handler)
    _loggerFiltered.removeHandler(handler)
_quiet = PandaLogger().getLogger("quiet")
_quiet.setLevel(logging.ERROR)
_own = PandaLogger().getLogger(__name__.split(".")[-1])
_odd = PandaLogger().getLogger("odd")
_odd.addFilter(print)


def prints(level):
    _plain.debug("plain debug")
    LogWrapper(_plain, "w").info("plain wrapped")
    _plain.log(level, "plain any")
    _logger.debug("proxy debug")
    _logger.info("proxy info")
    _loggerFiltered.info("filtered info")
    _quiet.info("quiet info")
    _quiet.error("quiet error")
    _odd.error("odd error")
    _own.info("own name")
    print("stdout")


def through(log):
    log.info("either")


def one():
    through(_plain)


def two():
    through(_logger)


def or_quiet(log):
    log.info("maybe hidden")


def three():
    or_quiet(_plain)


def four():
    or_quiet(_quiet)


def also_odd(log):
    log.error("one changed")


def five():
    also_odd(_plain)


def six():
    also_odd(_odd)


def handed():
    json.dumps(_logger)  # @followed
    open("/x/logs/other.txt", "w")  # @named
"""
_ROWS = tuple(D.DeployRow(f"panda-{name}.log", "server", D.NOT_LISTED, 0, 0, None, "2026-12-04T20:18:12Z")
              for name in ("plain", "DBProxy", "DBProxyFiltered"))  # fmt: skip
_STREAMS = [StreamRedirect(template="templates/a.template", line=1, entry="pkg/m.py", stream=stream,
                           file=f"panda_{stream}.log", path=f"/var/log/panda/panda_{stream}.log", at=[])
            for stream in ("stdout", "stderr")]  # fmt: skip
_LEVEL = ((LF.LOG_LEVEL_DEBUG, "assumed"),)


def _fragment(root: Path, settings: bool) -> SimpleNamespace:
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(textwrap.dedent(_M))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    builder = Builder(calls, calls.index)
    found = builder.build()
    flow = view.FlowView(calls.index)
    hits, _figures = U.unheld_references(calls.index.trees.items(), [], calls.index, calls.typed.mro, found,
                                         builder.handed_nothing)  # fmt: skip
    forms = U.by_def(hits)
    sites = view.Sites(found, calls.index, unheld=forms)
    walk = LB.WrapsWalk(flow, sites, lambda cls: (cls,), unheld=forms)
    loggers = LB.LoggerBuilder(flow, sites, walk).build()
    prints = PB.build(flow, sites, walk, loggers)
    handed = HB.build(flow, sites, walk, prints, forms)
    writers = UB.build(flow, sites, walk, loggers)
    uses = handlerbuild.hits(flow, sites, walk, loggers, calls.typed, ClassBases(calls.index)) if settings else []
    loggers = handlerbuild.apply(uses, loggers) if settings else loggers
    stamps = CB.stamps((), (), True, (), (), (), (), writers, [],
                       [one for one in hits if one.def_ in walk.read_callers], nonlocal_stores=(), level_names=(),
                       instances=NO_INSTANCES, write_premises=(),
                       handlers=handlerbuild.stamp(uses) if settings else None, sources=None)  # fmt: skip
    return SimpleNamespace(
        loggers=[L.logger_json(one) for one in loggers], print_sites=[P.print_site_json(one) for one in prints],
        handed_loggers=[P.handed_json(one) for one in handed], stream_redirects=_STREAMS,
        unread_writers=[P.unread_writer_json(one) for one in writers],
        censuses=[C.census_json(one) for one in stamps],
        deployment=D.deployment_json(D.DeploymentStamp(
            "/t/n6.json", "d9", "harness", {"from": "2026-10-14", "to": "2026-12-04", "count": 1}, D.SOURCE_KIND,
            _ROWS)))  # fmt: skip


@pytest.fixture(scope="module")
def now(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    return _fragment(tmp_path_factory.mktemp("landing") / PACKAGE, True)


@pytest.fixture(scope="module")
def before(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    return _fragment(tmp_path_factory.mktemp("landing_before") / PACKAGE, False)


def _at(fragment: SimpleNamespace, text: str) -> LF.LogFiles:
    line = next(i for i, one in enumerate(_M.splitlines(), start=1) if f'"{text}"' in one)
    reader = LF.LogFilesReader(fragment)
    (site,) = [one for one in reader.sites() if one.span.line == line]
    answer = reader.of(site)
    assert answer is not None
    return answer


def _said(answer: LF.LogFiles) -> dict[str, tuple]:
    return {one.file[len("panda-") : -len(".log")]: (one.how, one.landing) for one in answer.files}


@pytest.mark.parametrize(("text", "said"), [
    ("plain debug", {"plain": ("followed", _LEVEL)}), ("plain wrapped", {"plain": ("followed", _LEVEL)}),
    ("plain any", {"plain": ("followed", None)}),  # its level is not known
    ("proxy debug", {"DBProxy": ("followed", _LEVEL)}),  # the moved handler lets INFO and above through
    ("proxy info", {"DBProxy": ("followed", _LEVEL), "DBProxyFiltered": ("followed", None)}),  # added: ran before?
    ("filtered info", {"DBProxyFiltered": ("partly", None)}),  # its handler is taken off: not read
    ("quiet info", {"quiet": ("followed", None)}), ("quiet error", {"quiet": ("followed", _LEVEL)}),
    ("odd error", {"odd": ("partly", None)}),  # a filter may drop it
    ("either", {**dict.fromkeys(("plain", "DBProxy"), ("followed", _LEVEL)), "DBProxyFiltered": ("followed", None)}),
    ("own name", dict.fromkeys(("m", "__main__", "__mp_main__"), ("followed", _LEVEL))),
    ("maybe hidden", {"plain": ("followed", _LEVEL), "quiet": ("followed", None)}),
    ("one changed", {"plain": ("partly", None), "odd": ("partly", None)}),  # its files stay named
])  # fmt: skip
def test_a_line_lands_where_the_level_alone_decides_it(now: SimpleNamespace, text: str, said: dict) -> None:
    assert _said(_at(now, text)) == said


def test_a_followed_answer_rests_on_the_census_and_the_two_facts(now: SimpleNamespace) -> None:
    answer = _at(now, "plain debug")
    held = dict(answer.premises)
    assert held[C.HANDLER_SETTINGS_READ] == "holds" and LF.HANDLERS_READ not in held
    assert held[LF.LOGGING_SET_BY_CODE_ONLY] == held[LF.LOG_DIR_NO_LINKS] == "assumed"
    assert LF.LOG_LEVEL_DEBUG not in held  # which files it may be in does not rest on the level
    assert held[C.MODULE_STORES_SEEN] == "holds"  # what the census's walks read
    assert _at(now, "filtered info").reasons == ("handlers changed",)


def test_the_names_are_those_the_lines_show(now: SimpleNamespace) -> None:
    held = {one.file: one.names for one in _at(now, "either").files}
    assert held == {"panda-plain.log": ("panda.log.plain",), "panda-DBProxy.log": ("panda.log.DBProxy",),
                    "panda-DBProxyFiltered.log": ("panda.log.DBProxy",)}  # fmt: skip


@pytest.mark.parametrize(("text", "said"), [
    ("plain debug", {"plain": ["plain"]}), ("proxy info", {"DBProxy": ["DBProxy"]}),
    # one of several names: the line is in one name's file, not in all
    ("either", {"DBProxy": ["DBProxy"], "plain": ["plain"]}),
    ("own name", {"__main__": ["__main__"], "__mp_main__": ["__mp_main__"], "m": ["m"]}),
    # one name with no sure file closes the whole: the call may have gone through it
    ("maybe hidden", None), ("one changed", None), ("plain any", None), ("stdout", None), ("filtered info", None),
])  # fmt: skip
def test_an_absence_is_read_over_every_name_the_logger_may_have(now: SimpleNamespace, text: str, said: Any) -> None:
    found = _at(now, text).surely_in
    assert found == (None if said is None else {f"panda.log.{name}": tuple(f"panda-{one}.log" for one in files)
                                                for name, files in said.items()})  # fmt: skip


def test_a_file_one_of_whose_records_gives_no_name_closes_the_absence() -> None:
    lands = LF.LogFile("panda-a.log", LF.FOLLOWED, ("panda.log.a",), ())
    assert LF.LogFiles((lands,), ()).surely_in == {"panda.log.a": ("panda-a.log",)}
    assert LF.LogFiles((lands, LF.LogFile("panda_stdout.log", LF.STREAM)), ()).surely_in is None
    assert LF.LogFiles((), (), ("no stream file",)).surely_in is None
    # a line through a logger with no file is in none of them (the querier's 1 on design_forward d3)
    assert LF.LogFiles((lands,), (), unfiled=("other",)).surely_in is None


def test_a_print_s_line_is_never_said_to_land(now: SimpleNamespace) -> None:
    answer = _at(now, "stdout")
    assert answer.how == "stream" and all(one.landing is None and one.names == () for one in answer.files)


def test_a_dump_from_before_the_census_answers_as_it_did_and_lands_nothing(before: SimpleNamespace) -> None:
    for text, files in (("plain debug", ["plain"]), ("proxy info", ["DBProxy"]), ("odd error", ["odd"])):
        answer = _at(before, text)
        assert {name: how for name, (how, _landing) in _said(answer).items()} == dict.fromkeys(files, "followed")
        assert all(one.landing is None and one.names == () for one in answer.files)
        held = dict(answer.premises)
        assert held[LF.HANDLERS_READ] == "assumed" and C.HANDLER_SETTINGS_READ not in held


def test_a_followed_writer_counts_for_its_own_files_alone(now: SimpleNamespace, before: SimpleNamespace) -> None:
    def counted(fragment: SimpleNamespace, file: str) -> list[tuple]:
        answer = LF.unread_writers_of(fragment, file)
        assert answer is not None
        return [(one.why, one.files) for one in answer.writers]

    both = ("panda-DBProxy.log", "panda-DBProxyFiltered.log")
    for file in both:
        assert counted(now, file) == [((), both)]
    assert counted(now, "panda-plain.log") == []
    assert counted(before, "panda-plain.log") == [(("assumed:handlers-read",), ("panda-DBProxy.log",))]
    answer = LF.unread_writers_of(now, "panda-plain.log")  # a writer left out rests on what reads its files
    assert answer is not None and dict(answer.premises).keys() >= {
        C.HANDLER_SETTINGS_READ, LF.LOGGING_SET_BY_CODE_ONLY, LF.LOG_DIR_NO_LINKS}  # fmt: skip
