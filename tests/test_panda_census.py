"""panda.censusbuild: the stamp's censuses of a build (M1 step 4a; the auditor's R530 / R532 / R533 / R534) --
each written with its forms and boundary, hits ``[]`` where none, the verdicts holds / broken / assumed --, the
record premise ``module-stores-seen`` (step 5a, R532 3) and the table facts, a pin breaking one refused (R570 2,
R575)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bamboo.codemap.core import census as C
from bamboo.codemap.core import expr as E
from bamboo.codemap.core import prints as P
from bamboo.codemap.core.instancestores import NONE as NO_INSTANCES
from bamboo.codemap.core.keys import Module, SiteKey, Span
from bamboo.codemap.core.models import MapFragment
from bamboo.codemap.core.rebound import ModuleStore
from bamboo.codemap.panda import censusbuild as CB
from bamboo.codemap.panda import handlerbuild as HB
from bamboo.codemap.panda import loggerreach as LR
from bamboo.codemap.panda import premises as WP
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")
#: The write premises of a build that found nothing against them.
HELD = tuple(WP.Premise(key, "holds", 0) for key in C.WRITE_PREMISE_KEYS)


def _span(line: int) -> Span:
    return Span(M, line, 0, line, 1)


def _stamped(**given) -> MapFragment:  # type: ignore[no-untyped-def]
    inputs = {"profile_turns": (), "suffix_hits": (), "suffix_makers_read": True, "corpus_loads": (),
              "past_loads": (), "wsgi": (), "module_stores": (), "writers": (), "table_hits": (), "unheld": (),
              "nonlocal_stores": (), "level_names": (), "instances": NO_INSTANCES, "write_premises": HELD,
              "handlers": HB.stamp(()), "sources": LR.stamp(LR.Reading(())),
              **given}  # fmt: skip
    stamps = CB.stamps(**inputs)
    assert [*(one.name for one in stamps), C.UNCALLED_CODE] == list(C.NAMES)  # the plugin's, after the histories
    return MapFragment(map_id="panda", derived_from="source-root:/pin", censuses=[C.census_json(one) for one in stamps])


def test_a_build_with_no_hits_writes_every_census_with_none_found():
    held = _stamped()
    for name in C.NAMES[:-1]:
        census = C.census_of(held, name)
        assert census is not None and census.count == 0, name
        assert census.boundary == C.BOUNDARIES[name] and census.over == C.OVER[name]
    assert held.censuses is not None and all(one.get("hits", None) == [] for one in held.censuses[:4])
    assert C.premise_of(held, C.MEMORY_PROFILING_OFF) == C.HOLDS
    assert C.premise_of(held, C.SUFFIX_MAKERS_READ) == C.HOLDS
    assert C.premise_of(held, C.MODULE_NAME) == C.HOLDS
    assert C.census_of(held, C.UNREAD_WRITERS).premises == ()  # type: ignore[union-attr]  # none rests on it (E1)


@pytest.mark.parametrize(("given", "key"), [
    ({"profile_turns": [(M, 3, "call")]}, C.MEMORY_PROFILING_OFF),
    ({"suffix_hits": [(M, 4, "partial")], "suffix_makers_read": False}, C.SUFFIX_MAKERS_READ),
    ({"past_loads": [(M, 5, "run_path")]}, C.MODULE_NAME),
])
def test_a_hit_against_a_premise_breaks_it(given, key):
    assert C.premise_of(_stamped(**given), key) == C.BROKEN


def test_a_suffix_maker_hit_the_build_reads_keeps_b():
    """(b) rests on whether each hit is read as a maker call, not on the count."""
    held = _stamped(suffix_hits=[(M, 331, "seeMem")])
    assert C.census_of(held, C.SUFFIX_MAKERS).count == 1  # type: ignore[union-attr]
    assert C.premise_of(held, C.SUFFIX_MAKERS_READ) == C.HOLDS


def test_the_wsgi_scripts_are_named_not_hits():
    held = C.census_of(_stamped(wsgi={"pkg/server/panda.py"}), C.CHOSEN_NAME_LOADS)
    assert held is not None and held.named == ("pkg/server/panda.py",) and held.count == 0


def test_module_stores_carry_target_name_and_whether_the_value_is_read():
    stores = [ModuleStore(M, 7, "attribute store", "pkg/n.py", "_logger", _span(7)),
              ModuleStore(M, 9, "loop or with target", "pkg/n.py", "x", None)]  # fmt: skip
    held = C.census_of(_stamped(module_stores=stores), C.MODULE_STORES)
    assert held is not None and held.count == 2 and [dict(one) for one in held.hits or ()] == [
        {"module": "pkg/m.py", "line": 7, "form": "attribute store", "target": "pkg/n.py", "name": "_logger",
         "value_read": True},
        {"module": "pkg/m.py", "line": 9, "form": "loop or with target", "target": "pkg/n.py", "name": "x",
         "value_read": False},
    ]  # fmt: skip


def test_unread_writers_are_counted_by_form_with_no_premise():
    """The harness's E1 / R539: step 5 counts a write to an unknown path for every file, so no premise covers it."""
    writers = [P.UnreadWriter(_span(1), "file-write", target=E.Constant("/var/log/panda/x.log", "str", span=_span(1))),
               P.UnreadWriter(_span(2), "file-write", target=E.Name("path", span=_span(2))),
               P.UnreadWriter(_span(3), "stream-write", target=E.Name("sys.stderr", span=_span(3)))]  # fmt: skip
    held = C.census_of(_stamped(writers=writers), C.UNREAD_WRITERS)
    assert held is not None and held.hits is None and dict(held.by_form or {}) == {"file-write": 2,
                                                                                  "stream-write": 1}  # fmt: skip
    assert held.premises == ()


def test_a_print_through_a_module_global_names_the_module_stores_premise(tmp_path: Path):
    """R532 3 (the strict xfail of step 4a, now passing): a print whose Logger is read through a module global is
    complete only for the stores the module-stores census sees, so its record carries ``module-stores-seen``."""
    from tests.test_panda_rebound import _M, _build, _line

    _stores, _loggers, found, _unread = _build(tmp_path / "pkg", {"m.py": _M})
    (record,) = [one for one in found if one.key.site.span.line == _line('_logger.debug("direct")')]
    assert "module-stores-seen" in getattr(record, "premises", ())


def test_a_premise_key_has_one_text_in_the_stamp_and_in_names():
    """R543: loggers.PREMISE_TEXTS and core.census.PREMISE_TEXTS agree on every key both hold (module-name; v0.45.15
    line_names' pandalogger-logger-names)."""
    from bamboo.codemap.panda import loggers as L

    shared = set(L.PREMISE_TEXTS) & set(C.PREMISE_TEXTS)
    wrappers = {f"{kind}:{fact}" for kind in C.TABLE_WRAPPERS for fact in ("wrapped-name", "none-prints-nothing")}
    names = {C.MODULE_NAME, C.PANDALOGGER_LOGGER_NAMES}
    assert shared == names | wrappers and set(L.PREMISE_TEXTS) == shared  # Names' keys are all the stamp's
    assert all(L.PREMISE_TEXTS[one] == C.PREMISE_TEXTS[one] for one in shared)


def test_a_local_binding_carries_no_premise_and_its_logger_does(tmp_path: Path):
    """5a-1: a print through a local LogWrapper made from a module global -- the record reads a local (no premise), the
    LogWrapper's wraps were read through the global (module-stores-seen); a direct print on the global has it."""
    from tests.test_panda_rebound import _build

    source = """\
from pandacommon.pandalogger.PandaLogger import PandaLogger
from pandacommon.pandalogger.LogWrapper import LogWrapper

_logger = PandaLogger().getLogger("x")


def run():
    tmp_log = LogWrapper(_logger, "run")
    tmp_log.info("through a local")
    _logger.info("through the global")
"""
    _stores, loggers, found, _unread = _build(tmp_path / "pkg", {"m.py": source})
    line = {text: i for i, one in enumerate(source.splitlines(), start=1) for text in ('"through a local"',
            '"through the global"') if text in one}  # fmt: skip
    local = [one for one in found if one.key.site.span.line == line['"through a local"']]
    direct = [one for one in found if one.key.site.span.line == line['"through the global"']]
    assert local and all(one.premises == () for one in local)
    assert direct and all(one.premises == (C.MODULE_STORES_SEEN,) for one in direct)
    (wrapper,) = [one for one in loggers if one.kind == "LogWrapper"]
    (maker,) = [one for one in loggers if one.kind == "getLogger"]
    assert wrapper.premises == (C.MODULE_STORES_SEEN,) and maker.premises == ()


def test_the_premises_round_trip_and_an_unknown_key_is_refused(tmp_path: Path):
    from bamboo.codemap.core import prints as P
    from bamboo.codemap.panda import loggers as L
    from tests.test_panda_rebound import _M, _build

    _stores, loggers, found, _unread = _build(tmp_path / "pkg", {"m.py": _M})
    for one in found:
        assert P.print_site_from_json(json.loads(json.dumps(P.print_site_json(one)))) == one
    for one in loggers:
        assert L.logger_from_json(json.loads(json.dumps(L.logger_json(one)))) == one
    with pytest.raises(ValueError):
        P.PrintSite(found[0].key, found[0].scope, found[0].level, found[0].template, ("a premise not known",))
    written = P.print_site_json(found[0])
    assert ("premises" in written) == bool(found[0].premises)  # written only where some
    # an element that is no str is refused as a ValueError too, hashable or not (R575 3)
    for bad in ([C.MODULE_STORES_SEEN], {"key": C.MODULE_STORES_SEEN}, 1):
        with pytest.raises(ValueError):
            P.print_site_from_json({**written, "premises": [bad]})
        with pytest.raises(ValueError):
            L.logger_from_json({**L.logger_json(loggers[0]), "premises": [bad]})


_SOURCES = {"PandaLogger.py": "class PandaLogger: pass\n", "LogWrapper.py": "class LogWrapper: pass\n",
            "logger_utils.py": "def make_logger(): pass\n"}


def _blob(text: str) -> str:
    import hashlib

    data = text.encode()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _pandacommon(root: Path, **changed) -> Path:  # type: ignore[no-untyped-def]
    """A planted pandacommon package with the three fact sources: each its planted text unless *changed* gives another
    for a file name (or None: the file left out)."""
    held = root / "pandacommon" / "pandalogger"
    held.mkdir(parents=True)
    for name, text in _SOURCES.items():
        given = changed.get(name.replace(".", "_"), text)
        if given is not None:
            (held / name).write_text(given)
    return root / "pandacommon"


def test_the_table_facts_hold_on_their_own_files_and_break_on_another(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """R570 2: the facts are checked against the blobs they were read from (planted here as the sources' blobs): the
    same files hold every fact; a changed LogWrapper.py breaks LogWrapper's and make_logger's facts, not PandaLogger's
    rule; a missing PandaLogger.py breaks the rule; with no package read the census does not run (its name left out:
    every fact unknown)."""
    from bamboo.codemap.panda import corpora

    monkeypatch.setattr(CB, "FACT_SOURCES", {f"pandacommon/pandalogger/{name}": (_blob(text),)
                                             for name, text in _SOURCES.items()})  # fmt: skip
    corpus = corpora.PANDA_CORPORA["pandacommon"]
    same = CB.table_fact_hits(_pandacommon(tmp_path / "same"), corpus)
    assert same == []
    assert C.premise_of(_stamped(table_hits=same), C.PANDALOGGER_FILE_RULE) == C.HOLDS
    changed = CB.table_fact_hits(_pandacommon(tmp_path / "changed", LogWrapper_py="class Other: pass\n"), corpus)
    assert changed is not None
    assert [(one[0].path, one[2]) for one in changed] == [("pandacommon/pandalogger/LogWrapper.py", "blob differs")]
    held = _stamped(table_hits=changed)
    assert C.premise_of(held, "LogWrapper:wrapped-name") == C.BROKEN
    assert C.premise_of(held, "make_logger:none-prints-nothing") == C.BROKEN
    assert C.premise_of(held, C.PANDALOGGER_FILE_RULE) == C.HOLDS
    # a version read later beside the first: a pin may hold either, and no third
    both = {**CB.FACT_SOURCES, "pandacommon/pandalogger/LogWrapper.py": (
        *CB.FACT_SOURCES["pandacommon/pandalogger/LogWrapper.py"], _blob("class Later: pass\n"))}  # fmt: skip
    with monkeypatch.context() as patch:
        patch.setattr(CB, "FACT_SOURCES", both)
        for name, text, differ in (("first", _SOURCES["LogWrapper.py"], 0), ("later", "class Later: pass\n", 0),
                                   ("third", "class Other: pass\n", 1)):  # fmt: skip
            assert len(CB.table_fact_hits(_pandacommon(tmp_path / name, LogWrapper_py=text), corpus) or []) == differ
    gone = CB.table_fact_hits(_pandacommon(tmp_path / "gone", PandaLogger_py=None), corpus)
    assert gone is not None
    assert [one[2] for one in gone] == ["file missing"]
    assert C.premise_of(_stamped(table_hits=gone), C.PANDALOGGER_FILE_RULE) == C.BROKEN
    nothing = CB.table_fact_hits(None, corpus)
    assert nothing is None
    stamped = CB.stamps((), (), True, (), (), (), (), (), nothing, (), nonlocal_stores=(), level_names=(),
                        instances=NO_INSTANCES, write_premises=(), handlers=None, sources=None)
    left_out = (C.TABLE_FACTS, C.WRITE_PREMISES, C.LOGGER_HANDLERS, C.LOGGER_SOURCES, C.UNCALLED_CODE)
    assert [one.name for one in stamped] == [name for name in C.NAMES if name not in left_out]
    held = MapFragment(map_id="panda", derived_from="source-root:/pin",
                       censuses=[C.census_json(one) for one in stamped])  # fmt: skip
    assert C.census_of(held, C.TABLE_FACTS) is None and C.premise_of(held, "LogWrapper:wrapped-name") is None
    # a build that checked no write premise records no such census: unknown, never held
    assert C.census_of(held, C.WRITE_PREMISES) is None and C.premise_of(held, C.NO_WALKED_PAST_SQL) is None
    # R575 (A): a hit of either form refuses the pin; none, or a census that did not run, passes
    for hits in (changed, gone):
        with pytest.raises(CB.TableFactsBroken, match=hits[0][0].path):
            CB.refuse_broken_facts(hits)
    CB.refuse_broken_facts(same)
    CB.refuse_broken_facts(nothing)


def test_the_write_premises_census_says_the_verdicts_and_counts_the_hits_by_form():
    """v0.45.32 (R1622, R1627 4): fails is broken, holds holds -- with its one site too --, the hits counted by the
    premise's form and left in write_premises; the boundary names what a rule over single texts cannot see."""
    store, plugin = (WP.Hit("p.py", 3, "assign", "w", "any", "x"), WP.Hit("f.py", 9, "setattr", "a plugin", "class"))
    held = _stamped(write_premises=(WP.Premise(C.NO_WALKED_PAST_STORES, "fails", 2, (store, store)), HELD[1],
                                    WP.Premise(C.PLUGIN_INTERFACE, "holds", 1, (plugin,))))  # fmt: skip
    found = C.census_of(held, C.WRITE_PREMISES)
    assert found is not None and found.hits is None and found.count == 3
    assert found.by_form == {"walked-past-store": 2, "plugin-factory-site": 1}
    assert [C.premise_of(held, key) for key in C.WRITE_PREMISE_KEYS] == [C.BROKEN, C.HOLDS, C.HOLDS]
    assert C.boundary_of(held, C.PLUGIN_INTERFACE) == ("exec-eval", "outside-the-pin", "test-modules",
                                                       "assembled-sql-texts")  # fmt: skip
    assert {C.PREMISE_TEXTS[key] for key in C.WRITE_PREMISE_KEYS} == set(WP.TEXTS.values())


def test_a_build_refuses_a_pin_whose_pandacommon_breaks_a_table_fact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """R575 (A): prepare runs the table facts' census and refuses the pin on a hit -- before the build, so no dump holds
    a record built on a broken fact; the same files pass."""
    from bamboo.codemap.panda.plugin import PandaCodeMapPlugin
    from tests.codemap_roots import write_pin_pyproject

    monkeypatch.setattr(CB, "FACT_SOURCES", {f"pandacommon/pandalogger/{name}": (_blob(text),)
                                             for name, text in _SOURCES.items()})  # fmt: skip
    for name, changed in (("same", {}), ("changed", {"logger_utils_py": "def make_logger(x): pass\n"}),
                          ("gone", {"LogWrapper_py": None})):  # fmt: skip
        root = tmp_path / name
        _pandacommon(root, **changed)
        (root / "pandaserver").mkdir()
        (root / "pandaserver" / "__init__.py").write_text("")
        write_pin_pyproject(root)
        if not changed:
            PandaCodeMapPlugin().prepare(root)
            continue
        with pytest.raises(CB.TableFactsBroken, match="logger_utils.py: blob differs|LogWrapper.py: file missing"):
            PandaCodeMapPlugin().prepare(root)


def test_the_recorded_blobs_are_git_s_hash_of_a_file():
    """The recorded blobs are 40 hex digits, and the hash the census computes is git's blob hash."""
    assert all(len(one) == 40 and set(one) <= set("0123456789abcdef") for blobs in CB.FACT_SOURCES.values()
               for one in blobs)  # fmt: skip
    assert _blob("") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"  # git's empty blob


def test_the_fact_kinds_are_the_table_makers_and_logwrapper_s_methods():
    """R578 (a): the Logger kinds resting on FACT_SOURCES' code, derived from the tables -- a change to MAKERS or to
    METHODS_OF_KIND that moves a kind shows here."""
    assert CB.FACT_KINDS == {"LogWrapper", "make_logger", "create_tagged_logger", "getLogger", "setup_logger"}


_TABLE_MAKER = """\
from pandacommon.pandalogger.LogWrapper import LogWrapper


def f(log):
    tmp = LogWrapper(log, "x")
    tmp.info("hi")
"""
_STDLIB_ONLY = """\
import logging

_logger = logging.getLogger(__name__)


def f():
    _logger.info("hi")
"""


@pytest.mark.parametrize(("module", "common", "refused"), [
    (_TABLE_MAKER, False, True),
    (_STDLIB_ONLY, False, False),
    (_TABLE_MAKER, True, False),
], ids=["no pandacommon, a LogWrapper: refused", "no pandacommon, stdlib only: passes", "pandacommon: passes"])
def test_a_build_reading_no_pandacommon_refuses_a_table_maker_s_logger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                       module: str, common: bool, refused: bool):
    """R578 (a): a build that reads no pandacommon refuses once some Logger is of a FACT_KINDS kind -- its readings rest
    on table facts no census checked, some under no key; stdlib loggers alone pass, and so does a build reading
    pandacommon (its census ran: no table-facts left out with such a Logger)."""
    from bamboo.codemap.panda.plugin import PandaCodeMapPlugin
    from tests.codemap_roots import write_pin_pyproject

    monkeypatch.setattr(CB, "FACT_SOURCES", {f"pandacommon/pandalogger/{name}": (_blob(text),)
                                             for name, text in _SOURCES.items()})  # fmt: skip
    if common:
        _pandacommon(tmp_path)
    (tmp_path / "pandaserver").mkdir()
    (tmp_path / "pandaserver" / "__init__.py").write_text("")
    (tmp_path / "pandaserver" / "m.py").write_text(module)
    write_pin_pyproject(tmp_path)
    plugin = PandaCodeMapPlugin()
    plugin.prepare(tmp_path)
    if refused:
        with pytest.raises(CB.TableFactsUnchecked, match="LogWrapper 1"):
            plugin.run()
        return
    built = plugin.run()
    kinds = {one["kind"] for one in built.loggers or []}
    assert kinds == ({"LogWrapper"} if common else {"stdlib"})
    assert (C.census_of(built, C.TABLE_FACTS) is not None) == common


def test_the_unchecked_kinds_refusal_reads_only_a_census_not_run():
    """refuse_unchecked_kinds: a census that ran passes whatever the kinds; one not run refuses a FACT_KINDS Logger and
    passes the others."""
    from bamboo.codemap.panda import loggers as L

    def logger(kind: str, line: int) -> L.Logger:
        return L.Logger(SiteKey(_span(line), "call"), kind, E.Constant("n", "str"), E.Template("concat", ()))

    table, stdlib = logger("getLogger", 1), logger(L.KIND_STDLIB, 2)
    CB.refuse_unchecked_kinds([], [table])
    CB.refuse_unchecked_kinds(None, [stdlib])
    with pytest.raises(CB.TableFactsUnchecked, match="getLogger 1"):
        CB.refuse_unchecked_kinds(None, [table, stdlib])


# --- nested-nonlocal-stores (M1 step 5a-3; the auditor's R621 / R622) ---------------------------------------------

_NONLOCAL = '''\
LEVEL = "module-value"


def outer6():
    LEVEL = "enclosing-value"
    def rebind():
        nonlocal LEVEL
        LEVEL = "rebound-value"
    rebind()
    return LEVEL


def reads_only(func):
    url = "u"
    def wrapped():
        nonlocal url
        return url
    return wrapped


def outer_global():
    def inner():
        global LEVEL
        LEVEL = "module again"
    inner()
'''


def _trees(text: str) -> list:
    import ast

    return [(M, ast.parse(text))]


def test_the_nonlocal_census_counts_a_declared_store_only():
    """R621 1 / R622: a function storing to a name it declares nonlocal is a hit, at its declaration; one that only
    reads it (the pins' pandamcp/mcp_utils.py:62 shape) is none, and a nested ``global`` store is the module's, none."""
    from bamboo.codemap.core import declared

    hits = declared.nested_nonlocal_stores(_trees(_NONLOCAL))
    line = next(i for i, one in enumerate(_NONLOCAL.splitlines(), start=1) if "nonlocal LEVEL" in one)
    assert hits == [(M, line, declared.NONLOCAL_STORE)]


def test_the_nonlocal_census_is_stamped_with_no_premise_and_refuses_any_hit():
    from bamboo.codemap.core import declared

    hits = declared.nested_nonlocal_stores(_trees(_NONLOCAL))
    stamp = next(one for one in CB.stamps((), (), True, (), (), (), (), (), (), (), nonlocal_stores=hits,
                                                  level_names=(), instances=NO_INSTANCES, write_premises=(),
                                                  handlers=None, sources=None)
                 if one.name == C.NESTED_NONLOCAL_STORES)  # fmt: skip
    assert (stamp.over, stamp.count, stamp.premises) == (C.OVER_CORPUS_AND_PAST, 1, ())
    assert stamp.boundary == ("computed-names", "exec-eval", "outside-the-pin", "test-modules")
    with pytest.raises(CB.NestedNonlocalStores, match="pkg/m.py:"):
        CB.refuse_nested_nonlocal_stores(hits)
    CB.refuse_nested_nonlocal_stores([])


@pytest.mark.parametrize("refused", [True, False])
def test_a_build_refuses_a_corpus_with_a_nested_nonlocal_store(tmp_path: Path, refused: bool):
    """R622: the build refuses before any record rests on pathcond's reading; a corpus whose nonlocal only reads builds,
    its stamp counting 0."""
    from bamboo.codemap.panda.plugin import PandaCodeMapPlugin
    from tests.codemap_roots import write_pin_pyproject

    (tmp_path / "pandaserver").mkdir()
    (tmp_path / "pandaserver" / "__init__.py").write_text("")
    text = _NONLOCAL if refused else _NONLOCAL.replace('        LEVEL = "rebound-value"\n', "        print(LEVEL)\n")
    (tmp_path / "pandaserver" / "m.py").write_text(text)
    write_pin_pyproject(tmp_path)
    plugin = PandaCodeMapPlugin()
    plugin.prepare(tmp_path)
    if refused:
        with pytest.raises(CB.NestedNonlocalStores, match="pandaserver/m.py:"):
            plugin.run()
        return
    built = plugin.run()
    stamp = C.census_of(built, C.NESTED_NONLOCAL_STORES)
    assert stamp is not None and stamp.count == 0
