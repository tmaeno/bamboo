"""panda.loggers.line_names (v0.45.15; design_linenames d2, the auditor's R1164 - R1166 / R1180, the querier's
per-print ask): the names a print's lines carry -- what a line's cut name holds --, per maker kind, through the
wrappers' union, with the table fact pandalogger-logger-names."""

from __future__ import annotations

from bamboo.codemap.core import census as C
from bamboo.codemap.core import expr as E
from bamboo.codemap.core import prints as P
from bamboo.codemap.core.keys import Module, SiteKey, Span
from bamboo.codemap.panda import censusbuild as CB
from bamboo.codemap.panda import loggers as L
from bamboo.codemap.panda.view import line_names, line_names_of_logger
from tests.codemap_roots import FIXTURE

_MODULE = Module(FIXTURE, "pkg/m.py")


def _site(line: int) -> SiteKey:
    return SiteKey(Span(_MODULE, line, 0, line, 30), "call")


def _maker(line: int, kind: str, name: E.Expr | None, unread: tuple = ()) -> L.Logger:
    return L.Logger(_site(line), kind, name, E.Template("concat", ()), (), unread)


def _wrapper(line: int, wraps: tuple) -> L.Logger:
    return L.Logger(_site(line), "LogWrapper", None, E.Template("concat", (E.Literal("x "),)), wraps,
                    (("name", "through wraps"),))  # fmt: skip


def _print(logger: object) -> P.PrintKey:
    return P.PrintKey(_site(90), logger, 0)  # type: ignore[arg-type]


def test_each_maker_kind_s_lines_carry_their_logging_name():
    records = L.by_key([_maker(1, "getLogger", E.Constant("DBSchema", "str")),
                        _maker(2, "setup_logger", E.Constant("api_async_process", "str")),
                        _maker(3, L.KIND_STDLIB, E.Constant("PanDA-Daemon-Master", "str"))])  # fmt: skip
    got = line_names_of_logger(_site(1), records)
    assert got is not None and got.names == frozenset({"panda.log.DBSchema"})
    assert C.PANDALOGGER_LOGGER_NAMES in got.premises
    setup = line_names_of_logger(_site(2), records)
    assert setup is not None and setup.names == frozenset({"panda.log.api_async_process"})
    stdlib = line_names_of_logger(_site(3), records)
    assert stdlib is not None and stdlib.names == frozenset({"PanDA-Daemon-Master"}) and stdlib.premises == ()


def test_a_wrapper_carries_the_union_of_its_wrapped_loggers_line_names():
    records = L.by_key([_maker(1, "getLogger", E.Constant("DBProxy", "str")),
                        _maker(2, L.KIND_STDLIB, E.Constant("other", "str")), _wrapper(3, (_site(1), _site(2)))])
    got = line_names_of_logger(_site(3), records)
    assert got is not None and got.names == frozenset({"panda.log.DBProxy", "other"})
    assert C.PANDALOGGER_LOGGER_NAMES in got.premises and "LogWrapper:wrapped-name" in got.premises


def test_none_where_logger_names_is_none_setup_logger_with_no_name_among_them():
    """R1165 1: setup_logger() with no name takes the caller module's name through inspect -- not read: None."""
    no_name = L.by_key([_maker(1, "setup_logger", None, (("name", "no name argument"),))])
    assert L.logger_names(_site(1), no_name) is None
    assert line_names_of_logger(_site(1), no_name) is None


def test_line_names_is_per_print_and_a_parameter_or_unknown_logger_gives_none():
    records = L.by_key([_maker(1, "getLogger", E.Constant("DBSchema", "str"))])
    got = line_names(_print(_site(1)), records)
    assert got is not None and got.names == frozenset({"panda.log.DBSchema"})
    assert line_names(_print(0), records) is None  # a parameter's logger: the reader fills per caller
    assert line_names(_print(None), records) is None  # unknown


def test_a_maker_name_set_would_drop_the_line_line_names_keeps():
    """R1164: a PandaLogger line's cut name is panda.log.<name>; logger_names' maker name never matches it."""
    records = L.by_key([_maker(1, "getLogger", E.Constant("DBSchema", "str"))])
    cut_name = "panda.log.DBSchema"
    maker = L.logger_names(_site(1), records)
    carried = line_names_of_logger(_site(1), records)
    assert maker is not None and cut_name not in maker.names
    assert carried is not None and cut_name in carried.names


def test_the_names_fact_rests_on_both_pinned_files():
    assert C.RESTS_ON[C.PANDALOGGER_LOGGER_NAMES] == C.TABLE_FACTS
    assert CB.FACT_FILES[C.PANDALOGGER_LOGGER_NAMES] == ("pandacommon/pandalogger/PandaLogger.py",
                                                         "pandacommon/pandalogger/logger_utils.py")  # fmt: skip
    assert C.PANDALOGGER_LOGGER_NAMES in L.PREMISE_KEYS


def test_a_standard_library_root_logger_s_lines_carry_root():
    """R1188 1: getLogger("") is the root logger, whose lines carry "root" -- never the empty name."""
    records = L.by_key([_maker(1, L.KIND_STDLIB, E.Constant("", "str"))])
    got = line_names_of_logger(_site(1), records)
    assert got is not None and got.names == frozenset({"root"})
    no_argument = L.by_key([_maker(2, L.KIND_STDLIB, None, (("name", "no name argument"),))])
    assert line_names_of_logger(_site(2), no_argument) is None

