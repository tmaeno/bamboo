"""The log file's line form (spec v0.44 N6, built at v0.45.13; design_lineform d3, the auditor's R1117 / R1118, the
querier's c90a4750 / 1d8a88fb): core.texts.cuts checked against the producer -- Python's logging with PandaLogger's
Formatter --, the brute force over short lines, the open level hole, the level-names census, the table fact's pin
and panda.logfiles.line_form_of's three answers."""

from __future__ import annotations

import ast
import io
import itertools
import logging

from bamboo.codemap.core import census as C
from bamboo.codemap.core import expr as E
from bamboo.codemap.core import texts as T
from bamboo.codemap.core.instancestores import NONE as NO_INSTANCES
from bamboo.codemap.core.keys import Module, SiteKey, Span
from bamboo.codemap.core.models import MapFragment
from bamboo.codemap.panda import censusbuild as CB
from bamboo.codemap.panda import logfiles as LF
from bamboo.codemap.panda import loggers as L
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")
FORM = L.pandalogger_form(True)
OPEN = L.pandalogger_form(False)


def _lines(names, levels, messages, handlers: int = 1):  # type: ignore[no-untyped-def]
    """Each (line, (time, name, level, message)) Python's logging writes with PandaLogger's Formatter."""
    out = []
    buf = io.StringIO()
    made = [logging.StreamHandler(buf) for _ in range(handlers)]
    for one in made:
        one.setFormatter(logging.Formatter(L.PANDALOGGER_FORMAT))
    for name, level, message in itertools.product(names, levels, messages):
        log = logging.getLogger(f"lineform-test.{name}")
        log.name = name
        log.handlers[:] = made
        log.propagate = False
        log.setLevel(1)
        buf.seek(0)
        buf.truncate()
        log.log(level, message)
        for line in buf.getvalue().split("\n")[:-1]:
            out.append((line, (line[:23], name, logging.getLevelName(level), message)))
    return out


def _printed(cut: T.Cut) -> str:
    return f"{cut.time} {cut.name:<12}: {cut.level:<8} {cut.message}"


def test_the_form_is_pandaloggers_formatter_as_a_keyed_percent_template():
    holes = [one for one in FORM.template.parts if isinstance(one, E.Hole)]
    assert [one.written for one in holes] == ["%(asctime)s", "%(name)-12s", "%(levelname)-8s", "%(message)s"]
    assert all(one.value is None for one in holes)
    assert FORM.levels == T.LOG_LEVELS and OPEN.levels is None


def test_every_producer_line_cuts_to_its_record_and_every_cut_prints_the_line():
    names = ["a", "panda.log.DBProxy", "x" * 12, "y" * 11, "z" * 13, "a: b", "n: INFO     x", "sp ace"]
    messages = ["plain", "", "a: b  c 12", ": INFO     tail", "q: ERROR    w", "  lead", "Level 5   x", "trail  "]
    levels = [logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR, logging.CRITICAL, 5, 42]
    several = 0
    for line, truth in _lines(names, levels, messages):
        found = T.cuts(FORM, line)
        assert T.Cut(*truth) in found, (line, found)
        assert all(_printed(one) == line for one in found), (line, found)
        if len(found) > 1:
            several += 1
            name, message = truth[1], truth[3]
            assert any(f": {lvl}" in f"{name}: {message}"[2:] or f": {lvl}" in name for lvl in (*T.LOG_LEVELS, "Level"))
    assert several > 0


def test_a_line_that_does_not_have_the_form_has_no_cut():
    assert T.cuts(FORM, "Traceback (most recent call last):") == []
    assert T.cuts(FORM, "2026-12-19 17:13:53,183 short: INFO     x") == []  # a name shorter than 12 is padded
    assert T.cuts(FORM, "2026-12-19 17:13:53 panda.log.DBProxy: INFO     x") == []  # no milliseconds
    assert T.cuts(FORM, "2026-12-19 17:13:53,183 panda.log.DBProxy: NOTICE   x") == []


def test_brute_force_every_split_of_short_lines_is_a_cut():
    """Over every (name, level, message) of a small alphabet: the split the line was printed from is among its cuts,
    and every cut prints the line -- so the cuts are exactly the splits (a name's trailing blanks inside its padding
    are the one thing not told apart: names here have none)."""
    alphabet = ["a", ":", " ", "I"]
    texts = ["".join(one) for n in range(0, 3) for one in itertools.product(alphabet, repeat=n)]
    names = [("p" * 11) + one for one in texts if not one.endswith(" ")] + ["q" * 12 + ": INFO"]
    time = "2026-12-19 17:13:53,183"
    for form, levels in ((FORM, ["INFO", "ERROR", "Level 5"]), (OPEN, ["INFO", "A B", "Level 5", "x: INFO"])):
        for name, level, message in itertools.product(names, levels, [*texts, ": INFO     m"]):
            line = f"{time} {name:<12}: {level:<8} {message}"
            found = T.cuts(form, line)
            assert T.Cut(time, name, level, message) in found, (line, found)
            assert all(_printed(one) == line for one in found), (line, found)
            if form.levels is not None:
                assert all(one.level in (*T.LOG_LEVELS, "Level 5") for one in found)
            else:
                assert all(one.level and not one.level.endswith(" ") for one in found)


def test_the_open_level_hole_reads_a_level_with_a_blank_and_enumerates_each_split():
    """R1118 a: with the level names open, a level is any text that does not end in a blank -- `Level <n>` and a
    custom name with a blank are read, and each split is a cut."""
    line = "2026-12-19 17:13:53,183 panda.log.DBProxy: MY LEVEL plain text"
    found = T.cuts(OPEN, line)
    assert T.Cut("2026-12-19 17:13:53,183", "panda.log.DBProxy", "MY LEVEL", "plain text") in found
    assert T.Cut("2026-12-19 17:13:53,183", "panda.log.DBProxy", "MY", "LEVEL plain text") not in found  # no padding
    assert T.Cut("2026-12-19 17:13:53,183", "panda.log.DBProxy", "MY LEVEL plain", "text") in found
    assert T.cuts(FORM, line) == []


def test_two_handlers_write_one_record_twice_and_each_line_cuts_alike():
    """R1117 3: getLogger adds a FileHandler on every call -- one record, two equal lines; the duplicate is the
    reader's to see."""
    made = _lines(["panda.log.api_data_carousel"], [logging.INFO], ["one record"], handlers=2)
    assert len(made) == 2 and made[0] == made[1]
    assert T.cuts(FORM, made[0][0]) == T.cuts(FORM, made[1][0]) == [T.Cut(*made[0][1])]


def test_an_embedded_line_in_the_form_cuts_on_its_own():
    """R1117 4: a message holding a newline then text in the form -- the second line cuts; cuts says "has the form",
    not "starts a record"."""
    made = _lines(["panda.log.Adder"], [logging.INFO], ["out:\n2026-12-19 00:00:00,000 other.logger: ERROR    inner"])
    assert len(made) == 2
    assert T.cuts(FORM, made[1][0]) == [T.Cut("2026-12-19 00:00:00,000", "other.logger", "ERROR", "inner")]


def test_a_file_name_does_not_fix_the_logger_name():
    """R1117 1: panda-DBProxyFiltered.log's lines read panda.log.DBProxy (OraDBProxy moves the handler) -- cuts leave
    the name open, and the line cuts with the logger that wrote it."""
    line = "2026-12-19 17:13:53,183 panda.log.DBProxy: INFO     <jediTaskID=1> done"
    assert T.cuts(FORM, line) == [T.Cut("2026-12-19 17:13:53,183", "panda.log.DBProxy", "INFO", "<jediTaskID=1> done")]


def test_the_level_names_census_counts_added_and_unnamed_levels_only():
    tree = ast.parse(
        "import logging, math\n"
        "logging.addLevelName(25, 'NOTICE')\n"
        "log.log(5, 'x')\n"
        "log.log(level, 'x')\n"
        "log.log(logging.INFO, 'x')\n"
        "log.log(WARNING, 'x')\n"
        "y = math.log(8, 2)\n"
        "logging._levelToName[25] = 'NOTICE'\n"
        "logging._nameToLevel.update({'NOTICE': 25})\n"
        "x = logging._levelToName[20]\n"
    )
    hits = CB.level_name_hits([(M, tree)])
    assert [(one[1], one[2]) for one in hits] == [(2, "addLevelName"), (3, "log at an unnamed level"),
                                                  (4, "log at an unnamed level"), (8, "level table store"),
                                                  (9, "level table store")]  # fmt: skip
    assert "bound-log-aliases" in C.BOUNDARIES[C.LEVEL_NAMES]  # R1129: named, not read


def _fragment(table_hits=(), level_names=(), censuses=True):  # type: ignore[no-untyped-def]
    if not censuses:
        return MapFragment(map_id="panda", derived_from="source-root:/pin")
    stamps = CB.stamps((), (), True, (), (), (), (), (), table_hits, (), nonlocal_stores=(), level_names=level_names,
                       instances=NO_INSTANCES, write_premises=(), handlers=None, sources=None)
    left_out = (C.WRITE_PREMISES, C.LOGGER_HANDLERS, C.LOGGER_SOURCES, C.UNCALLED_CODE)
    assert [one.name for one in stamps] == [name for name in C.NAMES if name not in left_out]
    return MapFragment(map_id="panda", derived_from="source-root:/pin", censuses=[C.census_json(one) for one in stamps])


def test_the_form_premise_rests_on_pandalogger_s_pinned_blob():
    assert C.RESTS_ON[C.PANDALOGGER_LINE_FORM] == C.TABLE_FACTS
    assert CB.FACT_FILES[C.PANDALOGGER_LINE_FORM] == ("pandacommon/pandalogger/PandaLogger.py",)
    assert C.RESTS_ON[C.STANDARD_LEVEL_NAMES] == C.LEVEL_NAMES
    assert C.premise_of(_fragment(), C.PANDALOGGER_LINE_FORM) == C.HOLDS
    moved = [(Module(FIXTURE, "pandacommon/pandalogger/PandaLogger.py"), 0, "blob differs")]
    assert C.premise_of(_fragment(table_hits=moved), C.PANDALOGGER_LINE_FORM) == C.BROKEN


def test_line_form_of_gives_pandalogger_s_form_by_the_file_s_base_name():
    held = _fragment()
    for name in ("panda-DBProxy.log", "panda-DBProxyFiltered.log", "panda.log"):
        answer = LF.line_form_of(held, name)
        assert answer.form == FORM and answer.reason is None
        assert answer.premises == ((C.PANDALOGGER_LINE_FORM, C.HOLDS), (C.STANDARD_LEVEL_NAMES, C.HOLDS))
    for name in ("panda_daemon_stdout.log", "httpd-error_log", "panda-DBProxy.log-20261219.gz"):
        assert LF.line_form_of(held, name) == LF.LineFormAnswer(None, (), LF.NO_FORM_KNOWN)


def test_a_form_premise_not_holding_is_its_own_answer_naming_it():
    """The querier's 1d8a88fb, R1118 b: pandalogger-line-form not holding gives no form, the premise named with its
    verdict and the reason; a stamp with no census names it with verdict None."""
    moved = [(Module(FIXTURE, "pandacommon/pandalogger/PandaLogger.py"), 0, "blob differs")]
    answer = LF.line_form_of(_fragment(table_hits=moved), "panda-DBProxy.log")
    assert answer.form is None and answer.reason == LF.PREMISE_NOT_HOLDING
    assert (C.PANDALOGGER_LINE_FORM, C.BROKEN) in answer.premises
    bare = LF.line_form_of(_fragment(censuses=False), "panda-DBProxy.log")
    assert bare.form is None and bare.reason == LF.PREMISE_NOT_HOLDING
    assert bare.premises == ((C.PANDALOGGER_LINE_FORM, None), (C.STANDARD_LEVEL_NAMES, None))


def test_a_level_premise_not_holding_opens_the_level_hole_with_no_reason():
    """R1118 b: standard-level-names not holding gives the form with its level hole open, the premise named, no
    reason."""
    hits = [(M, 2, "addLevelName")]
    answer = LF.line_form_of(_fragment(level_names=hits), "panda-DBProxy.log")
    assert answer.form == OPEN and answer.reason is None
    assert answer.premises == ((C.PANDALOGGER_LINE_FORM, C.HOLDS), (C.STANDARD_LEVEL_NAMES, C.BROKEN))


def test_a_pandalogger_file_made_at_two_sites_is_counted():
    def made(line: int, name: E.Expr) -> L.Logger:
        return L.Logger(SiteKey(Span(M, line, 0, line, 1), "call"), "getLogger", name, E.Template("concat", ()))

    same = E.Constant("api_data_carousel", "str")
    opened, unnamed = L.opened_sites([made(28, same), made(38, same), made(40, E.Name("x"))])
    assert opened == {"panda-api_data_carousel.log": ["pkg/m.py:28", "pkg/m.py:38"]}
    assert unnamed == 1


_REDIRECT = {"template": "templates/init.d/panda_daemon.exe.template", "line": 77,
             "entry": "pandaserver/daemons/master.py", "stream": "stdout", "file": "panda_daemon_stdout.log",
             "path": "/var/log/panda/panda_daemon_stdout.log", "at": [24, 36]}  # fmt: skip


def test_a_stream_file_is_its_own_answer_naming_its_redirect():
    """R1148: a name the build's stream redirects name -- no form, "stream file", the redirect's source and the
    assumed premise stream-process; a name both a stream file and a PandaLogger file's names both, never a form."""
    held = _fragment().model_copy(update={"stream_redirects": [_REDIRECT]})
    answer = LF.line_form_of(held, "panda_daemon_stdout.log")
    assert answer.form is None and answer.reason == LF.STREAM_FILE
    assert answer.sources == ("templates/init.d/panda_daemon.exe.template:77",)
    assert answer.premises == ((LF.STREAM_PROCESS, LF.ASSUMED),)
    both = held.model_copy(update={"stream_redirects": [{**_REDIRECT, "file": "panda.log"}]})
    named = LF.line_form_of(both, "panda.log")
    assert named.form is None and named.reason == LF.STREAM_FILE
    assert (C.PANDALOGGER_LINE_FORM, C.HOLDS) in named.premises and (LF.STREAM_PROCESS, LF.ASSUMED) in named.premises
    assert LF.line_form_of(held, "panda-DBProxy.log").form == FORM

