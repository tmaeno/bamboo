"""M1 step 5a-2-2: log_files_of (panda.logfiles) on the rebuilt records -- design_5a sections 1-4 and design_5a2
section 3, as the auditor's R570 / R574 / R589 / R590 agreed them.  One plant per how: a PandaLogger maker followed,
through a wrapper, a parameter filled per caller, a parameter no caller fills (module), a print to a stream, an
unknown record (module), a standard-library logger (unknown), a site whose records disagree (D1), and a census premise
not holding."""

from __future__ import annotations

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
from bamboo.codemap.core.models import StreamRedirect
from bamboo.codemap.panda import censusbuild as CB
from bamboo.codemap.panda import handedbuild as HB
from bamboo.codemap.panda import logfiles as LF
from bamboo.codemap.panda import loggerbuild as LB
from bamboo.codemap.panda import loggers as L
from bamboo.codemap.panda import printbuild as PB
from tests.codemap_roots import fixture_roots

PACKAGE = "pkg"
_M = """\
import json
import logging
from pandacommon.pandalogger.PandaLogger import PandaLogger
from pandacommon.pandalogger.LogWrapper import LogWrapper

_plog = PandaLogger().getLogger("pfile")
_slog = logging.getLogger("std")


def direct():
    _plog.info("direct")


def wrapped():
    tmp = LogWrapper(_plog, "w")
    tmp.info("wrapped")


def stdlib():
    _slog.info("stdlib")


def shown(tmp_log):
    tmp_log.info("shown")


def caller_a():
    shown(LogWrapper(_plog, "a"))


def lone(tmp_log):
    tmp_log.info("lone")


def printed():
    print("to stdout")


def unknown_logger():
    json.loads("{}").info("unknown")


def mixed(flag):
    lg = _plog if flag else _slog
    lg.info("mixed")


def nothing(tmp_log):
    tmp_log.info("nothing")


def call_nothing():
    nothing(None)


logger = PandaLogger().getLogger("modfile")


def outer(logger):
    def cb():
        logger.info("closure")

    cb()


def call_outer():
    outer(LogWrapper(_plog, "c"))
"""
_STREAMS = [StreamRedirect(template="templates/a.template", line=1, entry="pkg/m.py", stream=stream,
                           file=f"panda_{stream}.log", path=f"/var/log/panda/panda_{stream}.log", at=[])
            for stream in ("stdout", "stderr")]  # fmt: skip


def _fragment(root: Path, files: dict[str, str], *, censuses: bool = True,  # type: ignore[no-untyped-def]
              streams: bool = True):  # fmt: skip
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    for name, source in files.items():
        (root / name).write_text(textwrap.dedent(source))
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
    stamps = CB.stamps((), (), True, (), (), (), (), (), [], [one for one in hits if one.def_ in walk.read_callers],
                       nonlocal_stores=(), level_names=(), instances=NO_INSTANCES, write_premises=(), handlers=None,
                       sources=None)
    return SimpleNamespace(
        loggers=[L.logger_json(one) for one in loggers],
        print_sites=[P.print_site_json(one) for one in prints],
        handed_loggers=[P.handed_json(one) for one in handed],
        censuses=[C.census_json(one) for one in stamps] if censuses else None,
        stream_redirects=_STREAMS if streams else [],
    )


@pytest.fixture(scope="module")
def reader(tmp_path_factory: pytest.TempPathFactory) -> LF.LogFilesReader:
    return LF.LogFilesReader(_fragment(tmp_path_factory.mktemp("logfiles") / PACKAGE, {"m.py": _M}))


def _line(text: str) -> int:
    return next(i for i, one in enumerate(_M.splitlines(), start=1) if text in one)


def _at(reader: LF.LogFilesReader, text: str) -> LF.LogFiles:
    (site,) = [one for one in reader.sites() if one.span.line == _line(text)]
    answer = reader.of(site)
    assert answer is not None
    return answer


def _files(answer: LF.LogFiles) -> dict[str, str]:
    return {one.file: one.how for one in answer.files}


def test_a_pandalogger_maker_is_followed_on_its_premises(reader: LF.LogFilesReader) -> None:
    answer = _at(reader, '_plog.info("direct")')
    assert _files(answer) == {"panda-pfile.log": "followed"} and answer.reasons == ()
    premises = dict(answer.premises)
    assert premises[C.PANDALOGGER_FILE_RULE] == C.HOLDS and premises[LF.HANDLERS_READ] == LF.ASSUMED
    assert premises[C.MODULE_STORES_SEEN] == C.HOLDS  # _plog is read through a module global


def test_a_wrapper_is_followed_on_its_table_facts(reader: LF.LogFilesReader) -> None:
    answer = _at(reader, 'tmp.info("wrapped")')
    assert _files(answer) == {"panda-pfile.log": "followed"}
    assert dict(answer.premises)["LogWrapper:wrapped-name"] == C.HOLDS


def test_a_parameter_is_filled_per_caller(reader: LF.LogFilesReader) -> None:
    answer = _at(reader, 'tmp_log.info("shown")')
    assert _files(answer) == {"panda-pfile.log": "followed"} and dict(answer.premises)[C.CALLERS_SEEN] == C.HOLDS


def test_a_parameter_no_caller_fills_is_the_module_s_file(reader: LF.LogFilesReader) -> None:
    """R575 (d): no caller is an incomplete empty list -- never narrowed to nothing; R589: module, reason carried."""
    answer = _at(reader, 'tmp_log.info("lone")')
    assert _files(answer) == {"panda-pfile.log": "module"} and answer.reasons == ("callers incomplete",)
    assert answer.premises == ()


def test_a_print_to_a_stream_names_every_template_stream_file(reader: LF.LogFilesReader) -> None:
    answer = _at(reader, 'print("to stdout")')
    assert _files(answer) == {"panda_stdout.log": "stream", "panda_stderr.log": "stream"}
    assert dict(answer.premises) == {LF.STREAM_PROCESS: LF.ASSUMED} and answer.reasons == ()


def test_an_unknown_record_is_the_module_s_file(reader: LF.LogFilesReader) -> None:
    answer = _at(reader, '.info("unknown")')
    assert _files(answer) == {"panda-pfile.log": "module"} and answer.reasons == ("unknown record",)


def test_a_standard_library_logger_is_unknown(reader: LF.LogFilesReader) -> None:
    answer = _at(reader, '_slog.info("stdlib")')
    assert answer.files == () and answer.how == LF.UNKNOWN and answer.reasons == ("standard-library logger",)


def test_a_site_whose_records_disagree_is_partly(reader: LF.LogFilesReader) -> None:
    """D1 (R595): lg may be either logger -- a followed record and a fileless one make the site partly, with the
    followed record's files and premises (handlers-read stays assumed, for R574's END rule) and the fileless one's
    reasons; unknown only where no record has a file (the stdlib site)."""
    answer = _at(reader, 'lg.info("mixed")')
    assert _files(answer) == {"panda-pfile.log": "partly"} and answer.reasons == ("standard-library logger",)
    premises = dict(answer.premises)
    assert premises[LF.HANDLERS_READ] == LF.ASSUMED and premises[C.PANDALOGGER_FILE_RULE] == C.HOLDS


def test_a_census_premise_not_recorded_makes_the_reading_unknown(tmp_path: Path) -> None:
    reader = LF.LogFilesReader(_fragment(tmp_path / PACKAGE, {"m.py": _M}, censuses=False))
    answer = _at(reader, '_plog.info("direct")')
    assert answer.files == () and answer.reasons == ("premise not holding",)


def test_no_template_redirect_leaves_a_print_unknown(tmp_path: Path) -> None:
    reader = LF.LogFilesReader(_fragment(tmp_path / PACKAGE, {"m.py": _M}, streams=False))
    assert _at(reader, 'print("to stdout")').reasons == ("no stream file",)


def test_reasons_are_written_only_where_the_how_is_partly_module_or_unknown() -> None:
    with pytest.raises(ValueError):
        LF.LogFiles((LF.LogFile("a.log", LF.FOLLOWED),), (), ("outside",))
    with pytest.raises(ValueError):
        LF.LogFiles((LF.LogFile("a.log", LF.MODULE),), (), ())
    with pytest.raises(ValueError):
        LF.LogFiles((), (), ("not a reason",))
    assert LF.LogFiles((), (), ("outside",)).how == LF.UNKNOWN


def test_every_caller_handing_none_is_its_own_reason(reader: LF.LogFilesReader) -> None:
    """R593 1: a complete list whose callers hand no logger reads `no logger handed`, not callers incomplete."""
    answer = _at(reader, 'tmp_log.info("nothing")')
    assert _files(answer) == {"panda-pfile.log": "module"} and answer.reasons == ("no logger handed",)


def test_a_closure_reads_the_enclosing_function_s_binding(reader: LF.LogFilesReader) -> None:
    """R601: cb's `logger` is outer's parameter, not the module's `logger` (panda-modfile.log): followed through
    outer's callers, on callers-seen."""
    answer = _at(reader, 'logger.info("closure")')
    assert _files(answer) == {"panda-pfile.log": "followed"}
    assert dict(answer.premises)[C.CALLERS_SEEN] == C.HOLDS


# The flow view's scope stop (step 5a-3; R606 / R607 / R615 / R618): reads the view's binders leave out -- a nested
# `nonlocal` rebind, a lambda's parameter, a comprehension's or a generator's target -- answer the reason `scope not
# read`, never a file the enclosing or the module binding names.  Locked (strict xfail) until the stop is built: the
# test first reads LB.SCOPE_NOT_READ, which raises AttributeError while it is missing.
_SCOPES = """\
from pandacommon.pandalogger.PandaLogger import PandaLogger
from pandacommon.pandalogger.LogWrapper import LogWrapper

_plog = PandaLogger().getLogger("pfile")
_qlog = PandaLogger().getLogger("qfile")
logger = PandaLogger().getLogger("modfile")


def outer(logger):
    def swap():
        nonlocal logger
        logger = _qlog

    def cb():
        logger.info("nonlocal read")

    swap()
    cb()


def call_outer():
    outer(LogWrapper(_plog, "c"))


def outer_self(logger):
    def cb():
        nonlocal logger
        logger = _qlog
        logger.info("own nonlocal")

    cb()


def call_outer_self():
    outer_self(LogWrapper(_plog, "d"))


def lam():
    f = lambda logger: logger.info("lambda param")
    f(_qlog)


def comp():
    [logger.info("comprehension target") for logger in (_qlog,)]


def gen():
    any(lg.info("generator target") for lg in (_qlog,))


def lam_wrap():
    f = lambda logger: LogWrapper(logger, "w").info("lambda wraps")
    f(_qlog)


def shown_to(tmp_log):
    tmp_log.info("handed from a lambda")


def lam_hand():
    f = lambda lg: shown_to(lg)
    f(_qlog)


def lam_name():
    f = lambda __name__: PandaLogger().getLogger(__name__).info("lambda module name")
    f("other")
"""


@pytest.fixture(scope="module")
def scopes(tmp_path_factory: pytest.TempPathFactory) -> LF.LogFilesReader:
    return LF.LogFilesReader(_fragment(tmp_path_factory.mktemp("scopes") / PACKAGE, {"m.py": _SCOPES}))


def _scoped(scopes: LF.LogFilesReader, text: str) -> LF.LogFiles:
    line = next(i for i, one in enumerate(_SCOPES.splitlines(), start=1) if text in one)
    (site,) = [one for one in scopes.sites() if one.span.line == line]
    answer = scopes.of(site)
    assert answer is not None
    return answer


@pytest.mark.parametrize("text", ['"nonlocal read"', '"own nonlocal"', '"lambda param"', '"comprehension target"',
                                  '"generator target"'])  # fmt: skip
def test_a_print_receiver_the_flow_view_cannot_place_is_never_followed(scopes: LF.LogFilesReader, text: str) -> None:
    """A print's own receiver: the walk stops (scope not read) and the PrintSite holds an unknown logger, which
    log_files_of answers as every unknown record -- the module's declared file as a stand-in, never a followed file
    (before the stop: 15 / 29 followed panda-pfile.log, 39 / 44 panda-modfile.log; the module's file is pfile)."""
    answer = _scoped(scopes, text)
    assert all(one.how != LF.FOLLOWED for one in answer.files) and answer.reasons == ("unknown record",)


@pytest.mark.parametrize("text", ['"lambda wraps"', '"handed from a lambda"', '"lambda module name"'])
def test_a_wrapped_or_handed_logger_the_flow_view_cannot_place_says_scope_not_read(
    scopes: LF.LogFilesReader, text: str
) -> None:
    """Where the walk's reason has a record to sit in -- a Logger's wraps, a caller entry's reasons -- it is the
    scope stop's own (step 5a-3)."""
    answer = _scoped(scopes, text)
    assert all(one.how != LF.FOLLOWED for one in answer.files) and LB.SCOPE_NOT_READ in answer.reasons
