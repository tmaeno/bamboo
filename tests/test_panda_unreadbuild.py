"""panda.unreadbuild (M1 step 3 part 3; spec 11.1 v0.44.7 UnreadWriter; the auditor's R503 / R505 / R506 / R511): every
form on a fixture corpus, one plant each, beside the calls that must not count -- a corpus callee, a builtin that
writes nothing, a method that writes nothing or that the class lacks, a parameter annotated as no logger, a read
mode, a store on the method's own object or a corpus class."""

from __future__ import annotations

import json
import textwrap

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import expr as E
from bamboo.codemap.core import prints as P
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.keys import SiteKey, Span
from bamboo.codemap.panda import loggerbuild as LB
from bamboo.codemap.panda import unreadbuild as UB
from tests.codemap_roots import fixture_roots

PACKAGE = "pkg"

_SOURCE = """\
import builtins
import dbm
import fileinput
import gzip
import io
import logging
import shelve
import sqlite3
import tarfile
import urllib.request
import webbrowser
import os
import pprint
import shutil
import sys
import traceback
import zipfile
from pathlib import Path

import some_outside_lib
from pandacommon.pandalogger.LogWrapper import LogWrapper
from pandacommon.pandalogger.PandaLogger import PandaLogger

_logger = PandaLogger().getLogger("DBProxy")
_std = logging.getLogger("std")


class Box:
    default = None

    def __init__(self, log):
        self.log = log


def methods(job, record):
    tmp_log = LogWrapper(_logger, f"PandaID={job}")
    tmp_log.sendMsg("m", "jedi", "pandasrv")
    tmp_log.keepMsg("k")
    tmp_log.handle(record)
    _logger.handle(record)
    _logger.setLevel(10)
    _logger.sendMsg("x")
    _std.warning_once("added at run time")
    _std.addFilter(None)


def untied(record):
    some_outside_lib.make().callHandlers(record)


def levels():
    _logger.info(msg="kw")
    _logger.error("bad", exc_info=True)
    _logger.exception("boom")


def references(cb, which):
    hook = _logger.warning
    other = cb.info
    fetched = getattr(_logger, "error")
    chosen = getattr(_logger, which)
    plain = getattr(_logger, "name")
    return hook, other, fetched, chosen, plain


def streams(f: int):
    sys.stderr.write("e")
    sys.stdout.writelines(["o"])
    os.write(2, b"x")
    os.write(f, b"x")
    traceback.print_exc()
    traceback.print_exc(file=sys.stdout)
    traceback.print_exc(file=f)
    traceback.print_list(traceback.extract_stack())
    pprint.pprint({"a": 1})


def files(path: str):
    with open(path, "w") as out:
        out.write("x")
    open(path).read()
    open("/var/log/panda/panda-X.log", "a")
    os.fdopen(3, "w")
    zipfile.ZipFile(path, "a")
    zipfile.ZipFile(path)
    Path(path).write_text("x")
    shutil.copy(path, "/tmp/y")
    os.replace(path, path + ".1")


def relay(lg):
    some_outside_lib.consume(lg)


def generic(v):
    some_outside_lib.consume(v)


def callers():
    relay(_logger)
    generic(3)


def handed(log: logging.Logger, n: int, record):
    some_outside_lib.consume(_logger)
    some_outside_lib.consume(cb=_logger)
    some_outside_lib.consume([_logger])
    some_outside_lib.consume(log)
    some_outside_lib.consume(n)
    isinstance(_logger, LogWrapper)
    print(_logger)
    Box(_logger)
    some_outside_lib.holder.logger = _logger
    Box.default = _logger


def reflected(path: str, name: str, level: str):
    getattr(sys.stderr, "write")("constant name")
    getattr(sys.stderr, name)("computed name")
    getattr(sys.stderr, "fileno")()
    getattr(sys, "stderr").write("through a constant-name receiver")
    getattr(builtins, "open")(path, "w")
    builtins.open(path, "w")
    getattr(shutil, "copy")(path, "/tmp/z")
    getattr(os, "write")(2, b"y")
    getattr(Path(path), "write_text")("y")
    getattr(_logger, "_log")(10, "m", ())
    getattr(_logger, level)("by a computed level")
    getattr(_std, "addFilter")(None)
    exec("sys.stderr.write('in exec')")


def stdlib_writes(path: str, where: Path, tar: tarfile.TarFile, zf: zipfile.ZipFile, flag: str, text: str, src, dst):
    os.renames(path, "/tmp/renamed")
    os.truncate(path, 0)
    os.mkfifo(path)
    os.mknod(path)
    shutil.copytree(path, "/tmp/tree")
    shutil.make_archive("/tmp/arch", "gztar")
    shutil.unpack_archive(path, "/tmp/unpacked")
    shutil.unpack_archive(path)
    sqlite3.connect(path)
    shelve.open(path)
    shelve.open(path, "r")
    dbm.open(path, flag)
    dbm.open(path)
    urllib.request.urlretrieve("http://x", path)
    urllib.request.urlretrieve("http://x")
    fileinput.input(path, inplace=True)
    fileinput.input(path)
    gzip.GzipFile(path, "wb")
    gzip.GzipFile(path)
    io.FileIO(path, "w")
    where.rename("/tmp/moved")
    where.replace("/tmp/replaced")
    text.replace("a")
    where.symlink_to("/tmp/source")
    where.hardlink_to("/tmp/source")
    where.link_to("/tmp/linked")
    tar.extractall("/tmp/x")
    zf.extractall()
    tar.extract("m", "/tmp/y")
    shutil.copyfileobj(src, dst)
    where.open("a")
    Path(path).open("w")
    webbrowser.open(path)
"""


@pytest.fixture(scope="module")
def found(tmp_path_factory: pytest.TempPathFactory) -> list[P.UnreadWriter]:
    root = tmp_path_factory.mktemp("unread") / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(textwrap.dedent(_SOURCE))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    sites = view.Sites(Builder(calls, calls.index).build(), calls.index, unheld={})
    flow = view.FlowView(calls.index)
    walk = LB.WrapsWalk(flow, sites, lambda cls: (cls,))
    loggers = LB.LoggerBuilder(flow, sites, walk).build()
    return UB.build(flow, sites, walk, loggers, calls.typed)


def _line(text: str) -> int:
    return next(i for i, one in enumerate(_SOURCE.splitlines(), start=1) if text in one)


def _kind(logger) -> str:  # type: ignore[no-untyped-def]
    return "Logger" if isinstance(logger, SiteKey) else "parameter" if isinstance(logger, int) else "unknown"


def _at(found: list[P.UnreadWriter], text: str) -> list[tuple]:
    line = _line(text)
    out = []
    for one in found:
        span = one.site.span if isinstance(one.site, SiteKey) else one.site
        if span.line == line:
            target = None if one.target is None else E.render(one.target)
            out.append((one.form, _kind(one.logger) if one.form in P.LOGGER_FORMS else None, target))
    return sorted(out, key=repr)


def test_a_maker_call_hands_out_nothing(found):
    assert _at(found, 'tmp_log = LogWrapper(_logger, f"PandaID={job}")') == []


def test_a_method_that_writes_unread_by_its_class_s_table(found):
    """LogWrapper's sendMsg and the stdlib Logger's handle write unread; keepMsg, setLevel, addFilter write nothing; a
    name the class does not hold (LogWrapper's handle, the stdlib Logger's sendMsg or warning_once) may be added at run
    time -- this suite's own process adds warning_once to logging.Logger -- so it counts; an untied receiver counts,
    logger unknown."""
    for text in ('tmp_log.sendMsg("m"', "_logger.handle(record)", "tmp_log.handle(record)", '_logger.sendMsg("x")',
                 '_std.warning_once("added at run time")'):  # fmt: skip
        assert _at(found, text) == [("method-outside-list", "Logger", None)], text
    for text in ('tmp_log.keepMsg("k")', "_logger.setLevel(10)", "_std.addFilter(None)"):
        assert _at(found, text) == [], text
    assert _at(found, "some_outside_lib.make().callHandlers(record)") == [("method-outside-list", "unknown", None)]


def test_a_level_call_with_its_message_by_keyword_or_a_traceback_appended(found):
    assert _at(found, '_logger.info(msg="kw")') == [("message-by-keyword", "Logger", None)]
    assert _at(found, '_logger.error("bad", exc_info=True)') == [("traceback-appended", "Logger", None)]
    assert _at(found, '_logger.exception("boom")') == [("traceback-appended", "Logger", None)]


def test_a_level_method_referenced_on_a_logger_and_not_on_another_object(found):
    assert _at(found, "hook = _logger.warning") == [("level-reference", "Logger", None)]
    assert _at(found, "other = cb.info") == []  # the walk reaches no Logger
    assert _at(found, 'fetched = getattr(_logger, "error")') == [("level-reference", "Logger", None)]  # R512 1
    assert _at(found, "chosen = getattr(_logger, which)") == [("level-reference", "Logger", None)]
    assert _at(found, 'plain = getattr(_logger, "name")') == []


def test_stream_writes_and_the_writes_a_file_keyword_turns_into_file_writes(found):
    """R511 1: traceback's and pprint's writers to a stream by default; a file= naming another target is a
    file-write into it."""
    assert _at(found, 'sys.stderr.write("e")') == [("stream-write", None, "sys.stderr")]
    assert _at(found, 'sys.stdout.writelines(["o"])') == [("stream-write", None, "sys.stdout")]
    assert _at(found, 'os.write(2, b"x")') == [("stream-write", None, "2")]
    assert _at(found, 'os.write(f, b"x")') == [("file-write", None, "f")]
    assert _at(found, "traceback.print_exc()") == [("stream-write", None, "sys.stderr")]
    assert _at(found, "traceback.print_exc(file=sys.stdout)") == [("stream-write", None, "sys.stdout")]
    assert _at(found, "traceback.print_exc(file=f)") == [("file-write", None, "f")]
    assert _at(found, "traceback.print_list(traceback.extract_stack())") == [("stream-write", None, "sys.stderr")]
    assert _at(found, 'pprint.pprint({"a": 1})') == [("stream-write", None, "sys.stdout")]


def test_every_traceback_printer_is_a_stream_writer():
    """The table holds each of traceback's print_* functions (the auditor's v0.44.7 "traceback's print_*"): Python's
    own list, so a printer the table lacks fails here."""
    import traceback

    printers = {name for name in dir(traceback) if name.startswith("print_") and callable(getattr(traceback, name))}
    assert printers and printers <= {name for name, module in UB._STREAM_MODULES.items() if module == "traceback"}


def test_file_writes_name_their_path_and_a_read_is_none(found):
    assert _at(found, 'with open(path, "w") as out:') == [("file-write", None, "path")]
    assert _at(found, 'out.write("x")') == []  # the file object's own write: the open is counted
    assert _at(found, "open(path).read()") == []
    logged = _at(found, 'open("/var/log/panda/panda-X.log", "a")')
    assert logged == [("file-write", None, "'/var/log/panda/panda-X.log'")]
    assert _at(found, 'Path(path).write_text("x")') == [("file-write", None, "Path(path)")]
    assert _at(found, 'os.fdopen(3, "w")') == [("file-write", None, "3")]  # R512 2
    assert _at(found, 'zipfile.ZipFile(path, "a")') == [("file-write", None, "path")]
    assert _at(found, "zipfile.ZipFile(path)") == []  # its default mode reads
    assert _at(found, 'shutil.copy(path, "/tmp/y")') == [("file-write", None, "'/tmp/y'")]
    assert _at(found, 'os.replace(path, path + ".1")') == [("file-write", None, "path + '.1'")]


def test_a_logger_handed_to_code_outside_the_corpus(found):
    """An argument, a keyword, a container display, the function's own parameter mypy types as a logger, one it does
    not type whose caller hands a Logger, a store on an outside object -- not a value mypy gives a class that is no
    logger (an int), one no caller hands a Logger, a builtin that writes nothing, a corpus callee, a maker (what a
    wrapper wraps is read through its wraps), a store on a corpus class."""
    for text in ("consume(_logger)", "consume(cb=_logger)", "consume([_logger])"):
        assert _at(found, text) == [("handed-out", "Logger", None)], text
    assert _at(found, "consume(log)") == [("handed-out", "parameter", None)]  # mypy names a logger class
    assert _at(found, "consume(lg)") == [("handed-out", "Logger", None)]  # no class: the maker its caller hands
    assert _at(found, "consume(v)") == []  # no class, and no caller hands a Logger
    assert _at(found, "relay(_logger)") == []  # a corpus callee
    for text in ("consume(n)", "isinstance(_logger, LogWrapper)", "print(_logger)", "    Box(_logger)",
                 "Box.default = _logger"):  # fmt: skip
        assert _at(found, text) == [], text
    assert _at(found, "some_outside_lib.holder.logger = _logger") == [("handed-out", "Logger", None)]


def test_every_writer_reads_back_as_it_was_written(found):
    assert found
    for one in found:
        assert P.unread_writer_from_json(json.loads(json.dumps(P.unread_writer_json(one)))) == one
    assert {one.form for one in found} == set(P.UNREAD_FORMS)
    said = UB.counts(found)
    assert sum(n for key, n in said.items() if key.startswith("form ")) == len(found)


def test_a_record_s_fields_follow_its_form():
    site = Span.__new__(Span)  # the record's checks fire before the site is read
    with pytest.raises(ValueError):
        P.UnreadWriter(site, "no such form")
    with pytest.raises(ValueError):
        P.UnreadWriter(site, "stream-write", logger=0)
    with pytest.raises(ValueError):
        P.UnreadWriter(site, "handed-out", target=E.Constant("x", "str"))


def test_the_stdlib_logger_s_table_holds_every_method_of_the_running_python_s_logging_logger():
    """R512 3: the table rests on the same premise as the %-parse (the services' 3.11); a Python whose
    logging.Logger has another method set fails here."""
    import inspect
    import logging

    from bamboo.codemap.panda import loggers as L

    # the module's own methods, not one a library adds at run time (this suite's process gains warning_once)
    methods = {name for name, value in inspect.getmembers(logging.Logger) if callable(value)
               and not (name.startswith("__") and name.endswith("__"))
               and getattr(value, "__module__", "logging") == "logging"}  # fmt: skip
    assert methods == set(L.STDLIB_METHODS)
    assert L.WRITER_NAMES == {"_log", "callHandlers", "handle", "sendMsg"}


@pytest.mark.parametrize(("text", "expected"), [
    ('getattr(sys.stderr, "write")("constant name")', [("stream-write", None, "sys.stderr")]),
    ('getattr(sys.stderr, name)("computed name")', [("stream-write", None, "sys.stderr")]),  # any method may write
    ('getattr(sys.stderr, "fileno")()', []),  # the control: a stream method that writes nothing
    ('getattr(sys, "stderr").write("through a constant-name receiver")',
     [("stream-write", None, "getattr(sys, 'stderr')")]),
    ('getattr(builtins, "open")(path, "w")', [("file-write", None, "path")]),
    ('builtins.open(path, "w")', [("file-write", None, "path")]),
    ('getattr(shutil, "copy")(path, "/tmp/z")', [("file-write", None, "'/tmp/z'")]),
    ('getattr(os, "write")(2, b"y")', [("stream-write", None, "2")]),
    ('getattr(Path(path), "write_text")("y")', [("file-write", None, "Path(path)")]),
    ('getattr(_logger, "_log")(10, "m", ())', [("method-outside-list", "Logger", None)]),
    ('getattr(_logger, level)("by a computed level")', [("level-reference", "Logger", None)]),
    ('getattr(_std, "addFilter")(None)', []),  # the control: the table's no-write method
    ("exec(\"sys.stderr.write('in exec')\")", []),  # the boundary: exec-eval, named, not seen
])
def test_a_constant_name_getattr_reads_as_the_spelled_attribute(found, text, expected):
    """R549 / R550: ``getattr(X, "c")(...)`` is the call ``X.c(...)`` -- a stream's write, a file-write's callee, a Path
    method, a bound Logger's method by its kind's table; a stream's method by a computed name is a stream-write; a
    tied Logger's by a computed name a level-reference (the call form too); exec stays in the boundary."""
    assert _at(found, text) == expected


@pytest.mark.parametrize(("text", "expected"), [
    ('os.renames(path, "/tmp/renamed")', "'/tmp/renamed'"),
    ("os.truncate(path, 0)", "path"),
    ("os.mkfifo(path)", "path"),
    ("os.mknod(path)", "path"),
    ('shutil.copytree(path, "/tmp/tree")', "'/tmp/tree'"),  # a directory: every file it may hold, at step 5
    ('shutil.make_archive("/tmp/arch", "gztar")', "'/tmp/arch'"),
    ('shutil.unpack_archive(path, "/tmp/unpacked")', "'/tmp/unpacked'"),
    ("shutil.unpack_archive(path)", None),  # the working directory: unknown, every file
    ("sqlite3.connect(path)", "path"),
    ("shelve.open(path)", "path"),  # flag "c" by default
    ('shelve.open(path, "r")', []),  # the control: read-only
    ("dbm.open(path, flag)", "path"),  # a flag not constant may write
    ("dbm.open(path)", []),  # the control: "r" by default
    ('urllib.request.urlretrieve("http://x", path)', "path"),
    ('urllib.request.urlretrieve("http://x")', []),  # the control: a temporary file, no table's
    ("fileinput.input(path, inplace=True)", "path"),
    ("fileinput.input(path)", []),  # the control: read only
    ('gzip.GzipFile(path, "wb")', "path"),
    ("gzip.GzipFile(path)", []),  # the control: read by default
    ('io.FileIO(path, "w")', "path"),
    ('where.rename("/tmp/moved")', "'/tmp/moved'"),  # a typed Path: the argument written
    ('where.replace("/tmp/replaced")', "'/tmp/replaced'"),
    ('text.replace("a")', []),  # the control: str's replace, typed str
    ('where.symlink_to("/tmp/source")', "where"),  # the receiver is made
    ('where.hardlink_to("/tmp/source")', "where"),
    ('where.link_to("/tmp/linked")', "'/tmp/linked'"),  # the argument is made
    ('tar.extractall("/tmp/x")', "'/tmp/x'"),
    ("zf.extractall()", None),
    ('tar.extract("m", "/tmp/y")', "'/tmp/y'"),  # a typed TarFile
    ("shutil.copyfileobj(src, dst)", []),  # the control: counted at dst's open
    ('where.open("a")', "where"),  # a typed Path's open by its mode
    ('Path(path).open("w")', "Path(path)"),
    ("webbrowser.open(path)", []),  # the control: a module's open, no Path's (its path was read as a mode before)
])
def test_the_standard_library_s_path_writers_are_file_writes(found, text, expected):
    """R554 / R555: each stdlib call creating or replacing a file -- or filling a directory -- at a path argument is a
    file-write with that argument (or the receiver a Path method makes); a read-only flag, an absent filename that
    writes a temporary file, str's replace and a copy into an object opened before are the controls."""
    assert _at(found, text) == (expected if isinstance(expected, list) else [("file-write", None, expected)])
