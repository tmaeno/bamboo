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
    sites = view.Sites(found, calls.index)
    flow = view.FlowView(calls.index)
    hits, _figures = U.unheld_references(calls.index.trees.items(), [], calls.index, calls.typed.mro, found,
                                         builder.handed_nothing)  # fmt: skip
    forms = U.by_def(hits)
    walk = LB.WrapsWalk(flow, sites, lambda cls: (cls,), unheld=forms)
    loggers = LB.LoggerBuilder(flow, sites, walk).build()
    prints = PB.build(flow, sites, walk, loggers)
    handed = HB.build(flow, sites, walk, prints, forms)
    stamps = CB.stamps((), (), True, (), (), (), (), (), [], [one for one in hits if one.def_ in walk.read_callers])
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


def test_a_site_whose_records_disagree_takes_the_weakest(reader: LF.LogFilesReader) -> None:
    """D1: lg may be either logger -- a followed record and an unknown one make the site unknown."""
    answer = _at(reader, 'lg.info("mixed")')
    assert answer.files == () and answer.reasons == ("standard-library logger",)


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
