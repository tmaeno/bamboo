"""panda.printbuild (M1 step 3): one PrintSite per (log call, logger, message template), on a fixture corpus -- the
receiver's Logger, a parameter, a logger not known; each message form; a name along its bindings (D6); the levels;
the record's JSON."""

from __future__ import annotations

import ast
import json
import textwrap

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import expr as E
from bamboo.codemap.core import prints as P
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.keys import Module, SiteKey
from bamboo.codemap.panda import loggerbuild as LB
from bamboo.codemap.panda import printbuild as PB
from tests.codemap_roots import FIXTURE, fixture_roots

PACKAGE = "pkg"
MODULE = Module(FIXTURE, f"{PACKAGE}/m.py")

_SOURCE = """\
import argparse
import logging
import socket
import sys
from typing import Any
from pandacommon.pandalogger.PandaLogger import PandaLogger
from pandacommon.pandalogger.LogWrapper import LogWrapper

_logger = PandaLogger().getLogger("DBProxy")


def plain(job):
    tmp_log = LogWrapper(_logger, f"PandaID={job}")
    tmp_log.debug("start")
    tmp_log.info(f"got {job} rows")
    tmp_log.error("bad %s at %d" % (job, 3))
    tmp_log.warning("x={} y={}".format(job, 1))
    _logger.debug("module level")
    tmp_log.debug("lazy %s", job)
    tmp_log.exception("no such method")
    _logger.debug("lazy %s", job)
    _logger.debug("%s %s" % (job,))


def handed(log, job):
    log.info(f"handed {job}")


class Holder:
    def method(self, log, *, job=None):
        log.info(f"in a method {job}")


def chained(job, items):
    msg = "head"
    msg += f" {job}"
    _logger.info(msg)
    grown = "rows:"
    for one in items:
        grown += f" {one}"
    _logger.info(grown)


def flowing(job, items):
    again = "a"
    again = again + f" {job}"
    _logger.info(again)
    for one in items:
        line = "x"
        line += f" {one}"
        _logger.info(line)
    acc = ""
    for one in items:
        acc = acc + f"{one},"
    _logger.info(acc)
    tail = ""
    for one in items:
        tail = f"{tail} {one}"
    _logger.info(tail)


HEAD = "/* the module's */"


def summed(job, items, flag):
    comment = " /* Proxy.summed */"
    sql = "SELECT a FROM t "
    sql += "WHERE b=:b "
    twice = "one"
    if flag:
        twice = "two"
    late = job
    if flag:
        late = " /* late */"
    _logger.debug(sql + comment + str(items))
    _logger.debug(comment + twice)
    _logger.debug(comment + late)
    _logger.debug(HEAD + comment)
    _logger.debug(job.text + str(items))
    _logger.debug(job.text + HEAD + repr(items))
    _logger.debug(job.text + len(items))
    _logger.debug(job + flag + 1)
    whole = sql + comment
    _logger.debug(whole + job.text)
    _logger.debug(job.text + (comment + job.more))
    grown = "A"
    for one in items:
        grown += "B"
        each = "C"
        each += " "
        _logger.debug(each + comment)
    _logger.debug(grown + comment)
    turn = "F"
    for one in items:
        _logger.debug(turn + comment)
        turn = "G"
    while flag:
        loose += "H"
        _logger.debug(loose + comment)
    tried = "D"
    try:
        job.run()
        tried += "E"
        job.run()
    except ValueError:
        _logger.debug(tried + comment)


def no_loggers(parser: argparse.ArgumentParser, held: Any, log: logging.Logger | None):
    parser.error("no logger's")
    socket.error("a module's")
    held.error("of any class")
    log.error("a logger's")
    logging.error("logging's own")


def printed(job, rest):
    print("a", job, file=sys.stderr)
    print("a", job, sep="-")
    print("a", end="")
    print(*rest)


def unknown_receiver(x):
    x.logger.debug("who")


def levels():
    _logger.log(20, "lvl")
    _logger.log(logging.WARNING, "lvl2")
    print("plain", 3)


def scoped_message(parts):
    msg = "scoped "
    msg += "".join([msg for msg in parts])
    _logger.info(msg)


def shadowed_print(writers):
    return [print("not the builtin") for print in writers]


def shadowed_text(job, items):
    return [_logger.debug(job.more + str(items)) for str in items]
"""


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("prints") / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(textwrap.dedent(_SOURCE))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    sites = view.Sites(Builder(calls, calls.index).build(), calls.index, unheld={})
    flow = view.FlowView(calls.index)
    walk = LB.WrapsWalk(flow, sites, lambda cls: (cls,))
    loggers = LB.LoggerBuilder(flow, sites, walk).build()
    noted: dict[str, int] = {}
    found = PB.build(flow, sites, walk, loggers, noted, (), calls.typed)
    return flow, found, {one.key: one for one in loggers}, noted


def _line(text: str) -> int:
    return next(i for i, one in enumerate(_SOURCE.splitlines(), start=1) if text in one)


def _at(found: list, text: str) -> list[P.PrintSite]:
    line = _line(text)
    return sorted((one for one in found if one.key.site.span.line == line), key=lambda one: one.key.template)


def _parts(parts) -> list:  # type: ignore[no-untyped-def]
    return [one.text if isinstance(one, E.Literal) else
            ("hole", E.render(one.value) if one.value is not None else None, one.written) for one in parts]  # fmt: skip


def _maker(flow: view.FlowView, called: str, line_text: str) -> SiteKey:
    line = _line(line_text)
    for node in ast.walk(flow.index.trees[MODULE]):
        name = getattr(node.func, "id", getattr(node.func, "attr", "")) if isinstance(node, ast.Call) else None
        if isinstance(node, ast.Call) and node.lineno == line and name == called:
            return SiteKey(span_of(MODULE, node), "call")
    raise AssertionError(line_text)


def test_a_wrapper_s_print_carries_its_logger_s_prefix_and_each_message_form(built):
    flow, found, _loggers, _noted = built
    wrapper = _maker(flow, "LogWrapper", "tmp_log = LogWrapper(")
    (start,) = _at(found, 'tmp_log.debug("start")')
    assert (start.key.logger, start.level, _parts(start.template.parts)) == (wrapper, "DEBUG", ["start"])
    assert _parts(start.template.prefix) == ["PandaID=", ("hole", "job", None), " "]  # the Logger's parts, in order
    (percent,) = _at(found, 'tmp_log.error(')
    assert percent.template.style == "percent" and percent.level == "ERROR"
    assert _parts(percent.template.parts) == ["bad ", ("hole", "job", "%s"), " at ", ("hole", "3", "%d")]
    (formatted,) = _at(found, 'tmp_log.warning(')
    assert formatted.template.style == "format" and formatted.level == "WARNING"
    (lazy,) = _at(found, '_logger.debug("lazy %s", job)')
    assert _parts(lazy.template.parts) == ["lazy ", ("hole", "job", "%s")]  # a stdlib logger's msg % args

    (module,) = _at(found, '_logger.debug("module level")')
    assert module.key.logger == _maker(flow, "getLogger", "_logger = PandaLogger") and module.template.prefix == ()


def test_a_wrapper_s_call_that_raises_and_a_message_python_refuses_give_no_record(built):
    """R502 3 and 4: LogWrapper's methods take the message alone and it has no exception(); "%s %s" % (job,) raises."""
    _flow, found, _loggers, noted = built
    assert _at(found, 'tmp_log.debug("lazy %s", job)') == [] and _at(found, 'tmp_log.exception(') == []
    assert _at(found, '_logger.debug("%s %s" % (job,))') == []
    assert noted["pair: LogWrapper handed more than the message"] == 1
    assert noted["pair: LogWrapper has no exception"] == 1
    assert noted["site: every message raises in Python"] == 1


def test_a_parameter_receiver_and_one_not_known_have_one_valueless_prefix_hole(built):
    _flow, found, _loggers, _noted = built
    (handed,) = _at(found, 'log.info(f"handed {job}")')
    assert handed.key.logger == 0 and _parts(handed.template.prefix) == [("hole", None, None)]  # {parameter: 0}
    (method,) = _at(found, 'log.info(f"in a method {job}")')
    assert method.key.logger == 1  # params_of's place, self counted (R506 5): a reader reads arguments_at by its name
    (unknown,) = _at(found, 'x.logger.debug("who")')
    assert unknown.key.logger is None and _parts(unknown.template.prefix) == [("hole", None, None)]


def test_a_message_name_read_along_its_bindings_and_a_loop_grown_one_is_a_hole(built):
    """D6: msg = "head"; msg += f" {job}" is one concatenation; a name grown in a loop is its own record, one hole,
    beside the binding before the loop."""
    _flow, found, _loggers, _noted = built
    (chained,) = _at(found, "_logger.info(msg)")
    assert _parts(chained.template.parts) == ["head ", ("hole", "job", None)]
    grown = _at(found, "_logger.info(grown)")
    assert [_parts(one.template.parts) for one in grown] == [["rows:"], [("hole", "grown", None)]]
    assert [one.key.template for one in grown] == [0, 1]  # D1's order: by reading


def test_a_message_grown_is_found_by_data_flow_not_by_the_loop(built):
    """R502 5: a binding reaching its own read is grown -- msg = msg + x and f"{msg} x" in a loop too; a += in a loop
    whose earlier value is set again each time is not; out of a loop, the name's own earlier value is read along its
    bindings."""
    _flow, found, _loggers, noted = built
    (again,) = _at(found, "_logger.info(again)")
    assert _parts(again.template.parts) == ["a ", ("hole", "job", None)]
    (line,) = _at(found, "_logger.info(line)")
    assert _parts(line.template.parts) == ["x ", ("hole", "one", None)]
    for name in ("acc", "tail"):
        assert [_parts(one.template.parts) for one in _at(found, f"_logger.info({name})")] == [
            [], [("hole", name, None)]
        ], name  # fmt: skip
    assert noted["message: grown (a binding reaching its own read)"] >= 3


def test_the_levels_of_log_and_print(built):
    _flow, found, _loggers, _noted = built
    assert [one.level for one in _at(found, '_logger.log(20, "lvl")')] == ["INFO"]
    assert [one.level for one in _at(found, '_logger.log(logging.WARNING, "lvl2")')] == ["WARNING"]
    (printed,) = _at(found, 'print("plain", 3)')
    assert printed.level == "print" and printed.key.logger is None
    assert _parts(printed.template.parts) == ["plain ", ("hole", "3", None)]
    assert printed.template.prefix == () and printed.template.suffix == ()  # no logger: the message alone (R510 4)


def test_print_s_keywords_say_where_or_join_or_leave_one_hole(built):
    """file / flush say where the line goes; sep joins; an end other than the newline or a spread: one hole."""
    _flow, found, _loggers, _noted = built
    (to_stderr,) = _at(found, 'print("a", job, file=sys.stderr)')
    assert _parts(to_stderr.template.parts) == ["a ", ("hole", "job", None)]
    (joined,) = _at(found, 'print("a", job, sep="-")')
    assert _parts(joined.template.parts) == ["a-", ("hole", "job", None)]
    for text in ('print("a", end="")', "print(*rest)"):
        (one,) = _at(found, text)
        assert len(one.template.parts) == 1 and isinstance(one.template.parts[0], E.Hole), text


def test_a_print_site_reads_back_as_it_was_written(built):
    _flow, found, _loggers, _noted = built
    assert found
    for one in found:
        assert P.print_site_from_json(json.loads(json.dumps(P.print_site_json(one)))) == one


def test_the_counts_name_the_shapes_a_capture_may_not_be_sole_in(built):
    _flow, found, _loggers, noted = built
    said = PB.counts(found, noted)
    assert said["records"] == len(found) and said["sites"] <= said["records"]
    assert said["logger parameter"] == 4 and said["level print"] == 5
    assert said["noted pair: LogWrapper has no exception"] == 1  # the builder's notes, beside
    assert said.get("R484 adjacent holes", 0) >= 0 and said["R484 an any-text hole before a literal"] >= 1


def test_a_message_the_scope_stop_covers_is_one_hole(built) -> None:
    """Step 5a-3 (R620): the += statement holds a comprehension binding msg, so the view cannot say which writes reach
    it -- one hole, noted, never the earlier "scoped " text read as the message's start."""
    _flow, found, _loggers, noted = built
    assert noted.get("message: scope not read (step 5a-3)", 0) >= 1
    (site,) = _at(found, "_logger.info(msg)")
    assert all("scoped" not in repr(part) for part in site.template.parts)


def test_a_print_name_an_inner_scope_binds_is_no_builtin_print(built) -> None:
    """Step 5a-3: ``print`` with no binding is the builtin only where the flow view does not stop the read -- a
    comprehension's target named print is no stream print."""
    _flow, found, _loggers, _noted = built
    assert _at(found, 'print("not the builtin")') == []


@pytest.mark.parametrize(("text", "said"), [
    ("sql + comment + str(items)", ["SELECT a FROM t WHERE b=:b  /* Proxy.summed */", "hole"]),
    # bound twice, or in one arm over an earlier value: a hole; so is a module's name, an attribute and a call
    ("comment + twice", [" /* Proxy.summed */", "hole"]), ("comment + late", [" /* Proxy.summed */", "hole"]),
    ("HEAD + comment", ["hole", " /* Proxy.summed */"]),
    # what str() or repr() gives is a string, so each of the others is one; with none surely one: one hole
    ("job.text + str(items)", ["hole", "hole"]), ("job.text + HEAD + repr(items)", ["hole", "hole", "hole"]),
    ("job + flag + 1", ["hole"]), ("job.text + len(items)", ["hole"]),
    ("whole + job.text", ["SELECT a FROM t WHERE b=:b  /* Proxy.summed */", "hole"]),  # a name of names
    ("grown + comment", ["hole", " /* Proxy.summed */"]),  # a step each turn of a loop
    ("tried + comment", ["hole", " /* Proxy.summed */"]),  # a step a raise may leave out
    ("each + comment", ["C  /* Proxy.summed */"]),  # both steps in one turn
    ("turn + comment", ["hole", " /* Proxy.summed */"]),  # an earlier turn's
    ("loose + comment", ["hole", " /* Proxy.summed */"]),  # a step on nothing before it
    ("job.text + (comment + job.more)", ["hole", " /* Proxy.summed */", "hole"]),
])  # fmt: skip
def test_a_part_of_a_sum_that_is_surely_one_string_is_a_literal(built, text: str, said: list) -> None:
    """The querier's 3.15.125: the def's own comment in a message of SQL tells its line from the def's others."""
    _flow, found, _loggers, _noted = built
    (one,) = _at(found, f"_logger.debug({text})")
    assert [part if isinstance(part, str) else "hole" for part in _parts(one.template.parts)] == said


def test_what_a_name_that_hides_the_builtin_gives_is_no_text(built) -> None:
    """``str`` is a comprehension's target there: what it gives is not read, so the message is one hole."""
    _flow, found, _loggers, _noted = built
    (one,) = _at(found, "_logger.debug(job.more + str(items))")
    assert len(one.template.parts) == 1 and isinstance(one.template.parts[0], E.Hole)


def test_a_call_whose_receiver_mypy_types_as_no_logger_is_no_print(built) -> None:
    """R1774: argparse's parser.error and the exception socket.error(..), prints by the method's name alone."""
    _flow, found, _loggers, noted = built
    assert [bool(_at(found, text)) for text in ("no logger's", "a module's", "of any class", "a logger's",
                                                  "logging's own")] == [False, False, True, True, True]  # fmt: skip
    assert noted["site: its receiver's class is no logger's"] == 2
