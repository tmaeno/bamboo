"""M1 step 5a-2-1: what each caller hands a print's parameter (panda.handedbuild, core.prints.handed_loggers_of) and
the census of references no CallSite holds (core.unheld) with the record premise callers-seen -- design_5a2 sections
1 and 2 and amendments 1-3, as the auditor's R575 (d) / R580 / R583 agreed them.  Planted wrong cases: a stored, a
returned or an import-aliased reference, a subclass's, an attribute spelled as the def, a local variable spelled as
it (no hit), a walk through a definition with a hit (unresolved)."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import census as C
from bamboo.codemap.core import prints as P
from bamboo.codemap.core import rebound as RB
from bamboo.codemap.core import unheld as U
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.keys import DefKey, Module
from bamboo.codemap.core.models import MapFragment
from bamboo.codemap.panda import handedbuild as HB
from bamboo.codemap.panda import loggerbuild as LB
from bamboo.codemap.panda import printbuild as PB
from tests.codemap_roots import FIXTURE, fixture_roots

PACKAGE = "pkg"
M = Module(FIXTURE, f"{PACKAGE}/m.py")

_M = """\
import logging
from pandacommon.pandalogger.LogWrapper import LogWrapper

_base = logging.getLogger("base")


def show(tmp_log):
    tmp_log.info("shown")


def one():
    show(LogWrapper(_base, "one"))


def two(log):
    show(log)


def three():
    two(LogWrapper(_base, "three"))


def lone(tmp_log):
    tmp_log.info("lone")


def stored(tmp_log):
    tmp_log.info("stored")


cb = stored


def use_stored():
    stored(LogWrapper(_base, "s"))


def handed_off(tmp_log):
    tmp_log.info("handed")


def run(f):
    return f


def use_handed():
    run(handed_off)
    handed_off(LogWrapper(_base, "h"))


def local_name(tmp_log):
    tmp_log.info("local")


def local_caller():
    local_name(LogWrapper(_base, "l"))


def shadow():
    local_name = 1
    return local_name


def attr_named(tmp_log):
    tmp_log.info("attr")


def use_attr(o):
    attr_named(LogWrapper(_base, "a"))
    held = o.attr_named
    return held


def nulled(tmp_log):
    tmp_log.info("nulled")


def use_nulled():
    for tmp in []:
        nulled(tmp)


def spread_target(tmp_log):
    tmp_log.info("spread")


def use_spread(args):
    spread_target(*args)


def wrap(log):
    w = LogWrapper(log, "w")
    w.info("wrapped")


def call_wrap():
    wrap(_base)


def wrap_stored(log):
    w = LogWrapper(log, "ws")
    w.info("wrapped stored")


def wrap_returned():
    return wrap_stored


def call_wrap_stored():
    wrap_stored(_base)


def get(log):
    return log


def printer():
    lg = get(_base)
    lg.info("via get")


class Holder:
    def __init__(self, log):
        self.log = log

    def show(self):
        self.log.info("held")


class Sub(Holder):
    pass


def make_holder():
    Holder(_base).show()


factory = Sub


class Plain:
    def __init__(self, log):
        self.log = log

    def show(self):
        self.log.info("plain")


def make_plain():
    Plain(_base).show()


def aliased():
    return 1


def imported_store():
    return 2


def got():
    return 3


def use_got(o):
    return getattr(o, "got")


def handed_unkept(tmp_log):
    tmp_log.info("unkept")


def use_unkept(x, log):
    handed_unkept(LogWrapper(_base, "u"))
    run(x.handed_unkept, log)


class PlainChild(Plain):
    pass


def still_uses(p: Plain) -> Plain:
    if isinstance(p, Plain) or type(p) is Plain:
        print(f"{Plain}")
    doc = Plain.__doc__
    try:
        return p
    except Plain:
        return doc


class Gen:
    def __init__(self, log):
        self.log = log


gen_alias = Gen[int]

HANDLERS = {}


def register(func):
    HANDLERS[func.__name__] = func
    return func


@register
def registered(tmp_log):
    tmp_log.info("registered")


def use_registered():
    registered(LogWrapper(_base, "r"))


class WithStatic:
    @staticmethod
    def quiet(tmp_log):
        tmp_log.info("quiet")


def use_quiet():
    WithStatic.quiet(LogWrapper(_base, "q"))


from configparser import ConfigParser
import threading

outside_ref = ConfigParser.__init__
chain_ref = threading.Thread.__init__
member_ref = Plain.show
child_ref = PlainChild.show
missing_ref = Plain.missing


def unknown_ref(o):
    return o.attr_named


def outer_global():
    def inner():
        global glob_target
        return glob_target

    glob_target = 1
    return inner, glob_target


def glob_target(tmp_log):
    tmp_log.info("glob")


def star_target(tmp_log):
    tmp_log.info("star")


class Rebound:
    def turn(self):
        return 1


class Turner:
    def turn(self):
        return 2


rebound_ref = Rebound.turn


class Cache:
    def fromkeys(self):
        return 4


fk_ref = dict.fromkeys


class Stored:
    def __init__(self, log):
        self.log = log


def local_ok():
    cls = Stored
    return cls(_base)


def local_two_targets():
    one = two = Stored
    return one(_base), two


def local_return():
    cls = Stored
    return cls


def local_closure():
    cls = Stored

    def inner():
        return cls(_base)

    return inner


def local_global():
    global gcls
    gcls = Stored


def local_locals():
    cls = Stored
    cls(_base)
    return locals()


def local_attribute(o):
    o.cls = Stored


def local_checked(log):
    cls = None
    if log:
        cls = Stored
    if cls is not None:
        log.info(f"made {cls.__name__}")
        return cls(log)
    return None


def local_handed(log):
    cls = Stored
    return run(cls)


def local_truth(log):
    cls = Stored
    if cls:
        return cls(log)
    return None
"""
_N = """\
from pkg.m import aliased as other_name
from pkg.m import imported_store

keep = imported_store


def use():
    return other_name()
"""
_O = """\
from pkg.m import *

star_keep = star_target
"""
_Q = """\
from pkg import m

m.Rebound = m.Turner
"""
_R = """\
from pkg.m import Rebound

copy_ref = Rebound.turn
"""


def _build(root: Path, files: dict[str, str]):  # type: ignore[no-untyped-def]
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    for name, source in files.items():
        (root / name).write_text(textwrap.dedent(source))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    builder = Builder(calls, calls.index)
    found = builder.build()
    flow = view.FlowView(calls.index)
    trees = list(calls.index.trees.items())
    stores = RB.module_stores(trees, [module.path for module, _ in trees], [module for module, _ in trees])
    hits, _figures = U.unheld_references(trees, [], calls.index, calls.typed.mro, found, builder.handed_nothing,
                                         stores)  # fmt: skip
    forms = U.by_def(hits)
    sites = view.Sites(found, calls.index, unheld=forms)  # callers_of stops on the census's forms, as the build's
    walk = LB.WrapsWalk(flow, sites, lambda cls: (cls,), unheld=forms)
    loggers = LB.LoggerBuilder(flow, sites, walk).build()
    prints = PB.build(flow, sites, walk, loggers)
    handed = HB.build(flow, sites, walk, prints, forms)
    return hits, loggers, prints, handed, walk


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    return _build(tmp_path_factory.mktemp("handed") / PACKAGE, {"m.py": _M, "n.py": _N, "o.py": _O, "q.py": _Q,
                                                                 "r.py": _R})  # fmt: skip


def _def(name: str) -> DefKey:
    return DefKey(M, name, 0)


def _record(handed, name: str) -> P.HandedLoggers:  # type: ignore[no-untyped-def]
    (found,) = [one for one in handed if one.def_ == _def(name)]
    assert isinstance(found, P.HandedLoggers)
    return found


def _line(text: str) -> int:
    return next(i for i, one in enumerate(_M.splitlines(), start=1) if text in one)


def _maker_at(loggers, text: str):  # type: ignore[no-untyped-def]
    (found,) = [one for one in loggers if one.key.span.line == _line(text)]
    return found


def test_each_caller_hands_its_loggers_and_a_forwarded_parameter_is_followed(built):  # type: ignore[no-untyped-def]
    _hits, loggers, _prints, handed, _walk = built
    record = _record(handed, "show")
    assert record.complete and record.stops == () and record.param == 0
    by_line = {one.caller_site.span.line: one for one in record.callers}
    direct, forwarded = by_line[_line('show(LogWrapper(_base, "one"))')], by_line[_line("show(log)")]
    assert direct.loggers == (_maker_at(loggers, 'show(LogWrapper(_base, "one"))').key,) and direct.premises == ()
    # two hands its own parameter on: followed to three's LogWrapper, reading two's callers (callers-seen)
    assert forwarded.loggers == (_maker_at(loggers, 'two(LogWrapper(_base, "three"))').key,)
    assert forwarded.premises == (C.CALLERS_SEEN,)


def test_no_caller_is_an_incomplete_empty_list(built):  # type: ignore[no-untyped-def]
    record = _record(built[3], "lone")
    assert record.callers == () and not record.complete and record.stops == ("no-caller",)


@pytest.mark.parametrize(("name", "stop"), [
    ("stored", "reference:store"),        # cb = stored
    ("attr_named", "reference:store"),    # o.attr_named: an attribute spelled as the def counts (an upper bound)
    ("handed_off", "site:handed"),        # run(handed_off): a handed site, callers_of's own stop
])
def test_a_reference_no_site_holds_stops_the_list(built, name: str, stop: str):  # type: ignore[no-untyped-def]
    record = _record(built[3], name)
    assert not record.complete and stop in record.stops


def test_a_local_variable_spelled_as_the_def_is_no_reference(built):  # type: ignore[no-untyped-def]
    hits, *_rest, handed, _walk = built
    assert not [one for one in hits if one.def_ == _def("local_name")]
    assert _record(handed, "local_name").complete


def test_the_census_reads_imports_getattr_and_returns(built):  # type: ignore[no-untyped-def]
    hits = built[0]
    forms = {(one.def_.qualname, one.form, one.module.path) for one in hits}
    assert ("aliased", "import-alias", "pkg/n.py") in forms          # from pkg.m import aliased as other_name
    assert ("imported_store", "store", "pkg/n.py") in forms          # keep = imported_store, bound by an import
    assert ("got", "getattr", "pkg/m.py") in forms                   # getattr(o, "got")
    assert ("wrap_stored", "return", "pkg/m.py") in forms            # return wrap_stored
    # a reference to a subclass that does not override __init__ is one to the __init__ it inherits (R583 1)
    assert ("Holder.__init__", "store", "pkg/m.py") in forms         # factory = Sub
    assert not [one for one in hits if one.def_.qualname == "Plain.__init__"]


def test_null_entries_carry_their_reasons(built):  # type: ignore[no-untyped-def]
    (looped,) = _record(built[3], "nulled").callers
    assert looped.loggers is None and looped.reasons == ("outside",)
    (spread,) = _record(built[3], "spread_target").callers
    assert spread.loggers is None and spread.reasons == ("no argument",)


def test_a_logger_whose_wraps_walk_reads_callers_carries_callers_seen(built):  # type: ignore[no-untyped-def]
    loggers = built[1]
    read = _maker_at(loggers, 'w = LogWrapper(log, "w")')
    assert C.CALLERS_SEEN in read.premises and read.why("wraps") is None
    # a definition with a hit: the walk through its callers is unresolved -- the Logger's wraps a stand-in
    stopped = _maker_at(loggers, 'w = LogWrapper(log, "ws")')
    assert C.CALLERS_SEEN in stopped.premises and stopped.why("wraps") == "caller unresolved"


def test_a_print_whose_walk_reads_callers_carries_callers_seen(built):  # type: ignore[no-untyped-def]
    prints = built[2]
    via_get = [one for one in prints if one.key.site.span.line == _line('lg.info("via get")')]
    assert via_get and all(C.CALLERS_SEEN in one.premises for one in via_get)
    # Holder.__init__ has a hit (factory = Sub): its print gets an unknown record beside the Logger's
    held = {one.key.logger is None for one in prints if one.key.site.span.line == _line('self.log.info("held")')}
    plain = {one.key.logger is None for one in prints if one.key.site.span.line == _line('self.log.info("plain")')}
    # R844 / R845: Plain's __init__ too stops (implicit:__init__ via a dynamic lookup), so its print gets the unknown
    # record beside the Logger's as well
    assert held == {True, False} and plain == {True, False}


def test_the_walk_notes_every_definition_whose_callers_it_read(built):  # type: ignore[no-untyped-def]
    walk = built[4]
    assert {_def("show"), _def("two"), _def("wrap"), _def("get"), DefKey(M, "Holder.__init__", 0)} <= walk.read_callers


def test_the_records_round_trip_and_the_reader_answers_by_pair(built):  # type: ignore[no-untyped-def]
    handed = built[3]
    written = [P.handed_json(one) for one in handed]
    assert [P.handed_from_json(json.loads(json.dumps(one))) for one in written] == handed
    fragment = MapFragment(map_id="panda", derived_from="source-root:/pin", handed_loggers=written)
    assert P.handed_loggers_of(fragment, _def("show"), 0) == _record(handed, "show")
    with pytest.raises(ValueError, match="no PrintSite holds it"):
        P.handed_loggers_of(fragment, _def("show"), 1)
    assert P.handed_loggers_of(MapFragment(map_id="panda", derived_from="source-root:/pin"), _def("show"), 0) is None
    entry = next(one for one in written if one["callers"])["callers"][0]
    assert "reasons" not in entry or entry["loggers"] is None  # written only where null


def _scan(fragment, def_, param):  # type: ignore[no-untyped-def]
    """The scan core.prints.handed_loggers_of was before its reader (R1242 1's oracle)."""
    held = getattr(fragment, "handed_loggers", None)
    if held is None:
        return None
    for one in held:
        record = P.handed_from_json(one)
        if record.def_ == def_ and record.param == param:
            return record
    raise ValueError("no PrintSite holds it")


def _old_view(fragment, def_, param):  # type: ignore[no-untyped-def]
    """core.view.handed_loggers_of as it was before its reader (the oracle's dump-reader side)."""
    from dataclasses import replace

    record = _scan(fragment, def_, param)
    held = fragment.hand_ins
    if record is None or record.complete or held is None:
        return record
    kept, named = view.premise_drop(record.stops, view.hand_ins_from_json(held).premise_status)
    return record if kept == record.stops else replace(record, complete=not kept, stops=kept, premises=named)


def _outcome(ask, *pair):  # type: ignore[no-untyped-def]
    try:
        return ("answer", ask(*pair))
    except ValueError as error:
        return ("ValueError", type(error))


def test_the_readers_answer_every_pair_as_the_scan_did(built):  # type: ignore[no-untyped-def]
    """R1241 / R1242 1: core.prints' and core.view's HandedLoggersReader answer as the functions they replace --
    every record's pair asked in both orders and twice, an absent pair, a dump without the field, a second record of
    one pair (the first wins), a malformed record (raised once an ask reaches it, each time, never before), and a
    malformed hand_ins (read only where an incomplete record needs it)."""
    from bamboo.codemap.panda import view as panda_view

    handed = built[3]
    written = [P.handed_json(one) for one in handed]
    pairs = [(one.def_, one.param) for one in handed]
    assert len(set(pairs)) == len(pairs) >= 2
    twin = dict(written[0], complete=False, stops=["a later record of the same pair"])

    def fragment(records, hand_ins=None):  # type: ignore[no-untyped-def]
        return MapFragment(map_id="panda", derived_from="source-root:/pin", handed_loggers=records, hand_ins=hand_ins)

    one = fragment(written + [twin])
    core_reader, view_reader = P.HandedLoggersReader(one), view.HandedLoggersReader(one)
    for def_, param in pairs + pairs[::-1] + pairs:
        old = _scan(one, def_, param)
        assert core_reader.of(def_, param) == old == P.handed_loggers_of(one, def_, param)
        assert view_reader.of(def_, param) == _old_view(one, def_, param) == view.handed_loggers_of(one, def_, param)
    assert core_reader.of(*pairs[0]) != P.handed_from_json(twin)  # the first record of a pair wins
    absent = (_def("show"), 1)
    asks = (core_reader.of, view_reader.of, lambda *pair: P.handed_loggers_of(one, *pair),
            lambda *pair: _scan(one, *pair))  # fmt: skip
    for ask in asks:
        with pytest.raises(ValueError, match="no PrintSite holds it"):
            ask(*absent)
    bare = MapFragment(map_id="panda", derived_from="source-root:/pin")
    assert P.HandedLoggersReader(bare).of(*pairs[0]) is None is _scan(bare, *pairs[0])
    assert view.HandedLoggersReader(bare).of(*pairs[0]) is None
    broken = fragment(written[:1] + [{"def": "not a record"}] + written[1:])
    core_reader, view_reader = P.HandedLoggersReader(broken), view.HandedLoggersReader(broken)  # nothing read yet
    assert core_reader.of(*pairs[0]) == _scan(broken, *pairs[0])  # before the malformed record: answered
    for _ in range(2):
        with pytest.raises(ValueError, match="handed_loggers record"):
            core_reader.of(*pairs[1])  # past it: raised, as the scan raised, on every ask
        with pytest.raises(ValueError, match="handed_loggers record"):
            _scan(broken, *pairs[1])
        with pytest.raises(ValueError, match="handed_loggers record"):
            view_reader.of(*pairs[1])
    bad_hand_ins = fragment(written, hand_ins={"not": "hand_ins"})
    view_reader = view.HandedLoggersReader(bad_hand_ins)
    outcomes = [_outcome(_old_view, bad_hand_ins, *pair) for pair in pairs]
    assert [_outcome(view_reader.of, *pair) for pair in pairs] == outcomes
    assert {kind for kind, _ in outcomes} == {"answer", "ValueError"}  # complete records answer, the others read it
    assert panda_view.HandedLoggersReader is view.HandedLoggersReader  # a reader imports it from panda.view


@pytest.mark.parametrize("bad", [
    {"loggers": None, "reasons": ()},                                     # null without its reasons
    {"loggers": (), "reasons": ("outside",)},                             # reasons beside loggers
    {"loggers": None, "reasons": ("no argument", "outside")},             # out of the closed order
    {"loggers": None, "reasons": ("lost",)},                              # not a closed key
    {"loggers": (), "premises": ("not a premise",)},
])
def test_a_caller_entry_out_of_form_is_refused(bad: dict) -> None:  # type: ignore[type-arg]
    from bamboo.codemap.core.keys import SiteKey, Span

    site = SiteKey(Span(M, 1, 0, 1, 1), "call")
    with pytest.raises(ValueError):
        P.HandedCaller(site, **bad)


def test_the_stamp_holds_the_hits_on_walked_definitions_with_callers_seen(built):  # type: ignore[no-untyped-def]
    from bamboo.codemap.core.instancestores import NONE as NO_INSTANCES
    from bamboo.codemap.panda import censusbuild as CB

    hits, walk = built[0], built[4]
    walked = [one for one in hits if one.def_ in walk.read_callers]
    stamps = CB.stamps((), (), True, (), (), (), (), (), [], walked, nonlocal_stores=(), level_names=(),
                       instances=NO_INSTANCES, write_premises=(), handlers=None, sources=None)
    fragment = MapFragment(map_id="panda", derived_from="source-root:/pin",
                           censuses=[C.census_json(one) for one in stamps])  # fmt: skip
    census = C.census_of(fragment, C.UNHELD_REFERENCES)
    assert census is not None and census.count == len(walked) > 0
    assert all(one["def"] for one in census.hits or ())
    assert C.premise_of(fragment, C.CALLERS_SEEN) == C.HOLDS


def _hits_of(hits, name: str) -> set[tuple[str, str]]:  # type: ignore[no-untyped-def]
    return {(one.form, one.parent) for one in hits if one.def_.qualname == name}


def test_a_handed_value_no_kept_site_names_is_a_hit(built):  # type: ignore[no-untyped-def]
    """R584 1: run(x.handed_unkept, log), x unknown, leaves no site -- a hit; run(handed_off) is a kept site naming
    it -- callers_of's own stop, no hit; isinstance(p, Plain) builds nothing -- no hit."""
    hits, *_rest, handed, _walk = built
    assert ("handed", "Call") in _hits_of(hits, "handed_unkept")
    assert "reference:handed" in _record(handed, "handed_unkept").stops
    assert not _hits_of(hits, "handed_off") and "site:handed" in _record(handed, "handed_off").stops


def test_loads_that_call_nothing_are_no_hits(built):  # type: ignore[no-untyped-def]
    """R584 (i): annotations, a class base, an attribute's value, an except type, a comparison, an f-string -- and
    isinstance -- leave Plain.__init__ without a hit; a subscript outside an annotation stays one."""
    hits = built[0]
    assert not _hits_of(hits, "Plain.__init__")
    assert ("other", "Subscript") in _hits_of(hits, "Gen.__init__")  # gen_alias = Gen[int]


def test_a_decorator_that_may_keep_its_function_is_a_hit(built):  # type: ignore[no-untyped-def]
    """R584 2: @register (corpus code storing the function) makes registered's callers incomplete; @staticmethod
    keeps nothing."""
    hits, *_rest, handed, _walk = built
    assert ("decorated", "decorator") in _hits_of(hits, "registered")
    assert "reference:decorated" in _record(handed, "registered").stops
    assert not [one for one in hits if one.def_.qualname == "WithStatic.quiet" and one.form == "decorated"]


def test_an_attribute_of_an_outside_import_is_no_reference(built):  # type: ignore[no-untyped-def]
    """R584 (ii): ConfigParser.__init__ read off an outside import names no corpus __init__; o.attr_named, o unknown,
    stays a hit by spelling."""
    hits = built[0]
    assert not [one for one in hits if one.line == _line("outside_ref = ConfigParser.__init__")]
    assert ("return", "Return") in _hits_of(hits, "attr_named")


def test_a_global_name_in_a_nested_function_is_the_module_s(built):  # type: ignore[no-untyped-def]
    """inner declares glob_target global: its load is the module's def, not outer_global's local."""
    assert ("return", "Return") in _hits_of(built[0], "glob_target")


def test_a_star_import_of_a_corpus_module_binds_its_definitions(built):  # type: ignore[no-untyped-def]
    assert {(one.form, one.module.path) for one in built[0] if one.def_.qualname == "star_target"} == {
        ("store", "pkg/o.py")}


def test_an_unknown_order_falls_back_to_the_syntactic_bases(tmp_path: Path):
    """R584: where mypy knows no order, Sub (no __init__ of its own) counts for the base its class statement names."""
    root = tmp_path / PACKAGE
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(textwrap.dedent(_M))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    builder = Builder(calls, calls.index)
    found = builder.build()
    view.FlowView(calls.index)  # attaches the trees' parents, as the build's view does
    hits, figures = U.unheld_references(calls.index.trees.items(), [], calls.index, lambda cls: None, found,
                                        builder.handed_nothing)  # fmt: skip
    assert ("store", "Assign") in {(one.form, one.parent) for one in hits if one.def_.qualname == "Holder.__init__"}
    assert figures["unknown orders"] > 0


def _at(hits, text: str) -> set[str]:  # type: ignore[no-untyped-def]
    return {one.def_.qualname for one in hits if one.module == M and one.line == _line(text)}


def test_receivers_read_by_their_binding(built):  # type: ignore[no-untyped-def]
    """R585 (a): a chain rooted at an outside import names no corpus def; (b): a receiver bound to a corpus class
    names that class's member by its order -- PlainChild.show is Plain's --, and a member no class of the order
    defines is no hit."""
    hits = built[0]
    assert _at(hits, "chain_ref = threading.Thread.__init__") == set()
    assert _at(hits, "member_ref = Plain.show") == {"Plain.show"}
    assert _at(hits, "child_ref = PlainChild.show") == {"Plain.show"}
    assert _at(hits, "missing_ref = Plain.missing") == set()


_PAST = """\
from pkg.m import Holder, Plain


def make_base():
    return object


class PastBase:
    def __init__(self):
        super().__init__()


class PastChild(PastBase, Holder):
    pass


class Lone:
    def __init__(self):
        super().__init__()


class Odd(make_base()):
    def __init__(self):
        super().__init__()


class Mixed(make_base(), Plain):
    pass


class Builtin(object):
    pass


class Boom(Exception):
    pass
"""


def test_super_in_a_walked_past_class_reads_the_orders_holding_it(tmp_path: Path):
    """R585 (c): PastBase's super().__init__ may reach Holder.__init__ (PastChild mixes them, Holder after PastBase);
    Odd's base cannot be read -- every __init__ by spelling, counted.  R586 2: Mixed's first base cannot be read, so
    Mixed may be below any K, and Plain, which it reads above, may follow K -- Plain.__init__ joins every super()'s
    candidates, Lone's too.  A builtin base (object, Exception) is an outside class, not one that cannot be read."""
    import ast

    root = tmp_path / PACKAGE
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(textwrap.dedent(_M))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    builder = Builder(calls, calls.index)
    found = builder.build()
    view.FlowView(calls.index)
    past_module = Module(FIXTURE, "past/p.py")
    hits, figures = U.unheld_references(calls.index.trees.items(), [(past_module, ast.parse(_PAST))], calls.index,
                                        calls.typed.mro, found, builder.handed_nothing)  # fmt: skip
    lines = {text: next(i for i, one in enumerate(_PAST.splitlines(), start=1) if text in one)
             for text in ("class PastBase", "class Lone", "class Odd")}  # fmt: skip
    by_line: dict[int, set[str]] = {}
    for one in hits:
        if one.module == past_module:
            assert one.form == "walked-past"
            by_line.setdefault(one.line, set()).add(one.def_.qualname)
    assert by_line.get(lines["class PastBase"] + 2) == {"Holder.__init__", "Plain.__init__"}
    assert by_line.get(lines["class Lone"] + 2) == {"Plain.__init__"}
    assert {"Holder.__init__", "Plain.__init__", "Gen.__init__"} <= by_line[lines["class Odd"] + 2]
    assert figures["super fallbacks"] == 1 and figures["unreadable bases"] == 2 and figures["super widened"] == 2


def test_a_corpus_def_named_as_a_non_keeping_decorator_is_refused(tmp_path: Path):
    root = tmp_path / PACKAGE
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text("def wraps(func):\n    return func\n")
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    builder = Builder(calls, calls.index)
    found = builder.build()
    view.FlowView(calls.index)
    with pytest.raises(ValueError, match="non-keeping"):
        U.unheld_references(calls.index.trees.items(), [], calls.index, calls.typed.mro, found, builder.handed_nothing)


def test_a_receiver_another_file_rebinds_is_read_by_spelling(built):  # type: ignore[no-untyped-def]
    """R586 1: q.py stores m.Rebound = m.Turner, so Rebound.turn in m.py may be Turner's at run time -- spelling."""
    assert _at(built[0], "rebound_ref = Rebound.turn") == {"Rebound.turn", "Turner.turn"}


def test_a_from_import_copy_of_a_rebound_global_is_read_by_spelling(built):  # type: ignore[no-untyped-def]
    """R588 1: r.py copies Rebound from m, which q.py rebinds -- by import order the copy may hold Turner."""
    line = next(i for i, one in enumerate(_R.splitlines(), start=1) if "copy_ref" in one)
    assert {one.def_.qualname for one in built[0] if one.module.path == "pkg/r.py" and one.line == line} == {
        "Rebound.turn", "Turner.turn"}


def test_a_builtin_name_receiver_is_outside(built):  # type: ignore[no-untyped-def]
    """R588 2: dict.fromkeys names no corpus def (Cache.fromkeys) while no code stores into builtins."""
    assert _at(built[0], "fk_ref = dict.fromkeys") == set()


def test_a_store_into_builtins_keeps_builtin_receivers_by_spelling(tmp_path: Path):
    root = tmp_path / PACKAGE
    root.mkdir()
    (root / "__init__.py").write_text("")
    source = ("import builtins\n\nbuiltins.extra = 1\n\n\nclass Cache:\n    def fromkeys(self):\n        return 1\n\n\n"
              "fk = dict.fromkeys\n")
    (root / "m.py").write_text(source)
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    builder = Builder(calls, calls.index)
    found = builder.build()
    view.FlowView(calls.index)
    hits, figures = U.unheld_references(calls.index.trees.items(), [], calls.index, calls.typed.mro, found,
                                        builder.handed_nothing)  # fmt: skip
    assert figures["builtins stores"] == 1
    assert {one.def_.qualname for one in hits if one.line == 11} == {"Cache.fromkeys"}


@pytest.mark.parametrize(("text", "hit"), [
    ("    cls = Stored\n    return cls(_base)", False),     # closer.py:131's shape: read only by a placed call
    ("    one = two = Stored", True),                       # two targets
    ("    cls = Stored\n    return cls\n", True),           # a load that is no callee
    ("    cls = Stored\n\n    def inner", True),            # a nested scope reads it
    ("    gcls = Stored", True),                            # declared global
    ("    cls = Stored\n    cls(_base)\n    return locals()", True),  # locals() may read it
    ("    o.cls = Stored", True),                           # an attribute target
    ("        cls = Stored\n    if cls is not None", False),  # closer.py / setupper.py: is None, x.__name__, the call
    ("    cls = Stored\n    return run(cls)", True),         # handed as an argument
    ("    cls = Stored\n    if cls:", True),                 # a truth test as a whole value
])
def test_a_local_store_read_only_by_placed_calls_is_no_hit(built, text: str, hit: bool):  # type: ignore[no-untyped-def]
    """R595: a store into a function-local name is no hit where every load of the name is the callee of a kept call
    naming the def; each other shape stays a store hit."""
    start = _M.index(text)
    line = _M.count("\n", 0, start) + 1 + text.split("\n")[0].count("\n")
    found = {one.def_.qualname for one in built[0] if one.module == M and one.line == line and one.form == "store"}
    assert (found == {"Stored.__init__"}) == hit, found


@pytest.mark.parametrize(("unheld", "stops"), [
    (None, ("reference:no-census",)),
    ({}, ()),
])
def test_sites_without_a_census_fail_closed(built, unheld, stops):  # type: ignore[no-untyped-def]
    """R597: None (no census) stops every list with reference:no-census; {} (the census ran, no hit) is today's."""
    hits, *_rest, handed, _walk = built
    record = _record(handed, "show")
    sites = view.Sites([], None, unheld=unheld)
    said = sites.callers_of(record.def_)
    assert said.stops == ("no-caller", *stops) and not said.complete


def test_callers_of_stops_on_a_census_hit(built):  # type: ignore[no-untyped-def]
    """R586: a def with a hit -- stored's `cb = stored` -- gets reference:store in callers_of itself."""
    forms = U.by_def(built[0])
    sites = view.Sites([], None, unheld=forms)
    assert "reference:store" in sites.callers_of(_def("stored")).stops


def test_the_stamp_s_forms_read_back(built):  # type: ignore[no-untyped-def]
    from bamboo.codemap.core.instancestores import NONE as NO_INSTANCES
    from bamboo.codemap.panda import censusbuild as CB

    hits = built[0]
    stamps = CB.stamps((), (), True, (), (), (), (), (), [], hits, nonlocal_stores=(), level_names=(),
                       instances=NO_INSTANCES, write_premises=(), handlers=None, sources=None)
    fragment = MapFragment(map_id="panda", derived_from="source-root:/pin",
                           censuses=[C.census_json(one) for one in stamps])  # fmt: skip
    assert U.forms_of(fragment) == U.by_def(hits)
    assert U.forms_of(MapFragment(map_id="panda", derived_from="source-root:/pin")) is None


def test_a_store_into_an_aliased_builtins_is_counted(tmp_path: Path):
    """R593 2: import builtins as b; b.x = v is a store into builtins too."""
    import ast

    assert U._builtins_stores(ast.parse("import builtins as b\nb.extra = 1\n")) == 1
    assert U._builtins_stores(ast.parse("import os as b\nb.extra = 1\n")) == 0


def test_the_unheld_stamp_s_hits_are_written_in_one_order_whatever_the_order_found():
    """R629: the order the census finds its hits rides on set walks, which differ between two builds of one pin; the
    stamp writes them sorted (module, line, form, def), so two builds write the same bytes."""
    from bamboo.codemap.core import keys as K

    a, b = DefKey(Module(FIXTURE, "pkg/a.py"), "f", 0), DefKey(Module(FIXTURE, "pkg/b.py"), "g", 0)
    hits = [U.Unheld(b, Module(FIXTURE, "pkg/m.py"), 3, "store", "Assign"),
            U.Unheld(a, Module(FIXTURE, "pkg/m.py"), 3, "store", "Assign"),
            U.Unheld(a, Module(FIXTURE, "pkg/l.py"), 9, "return", "Return")]  # fmt: skip
    written = U.hits_json(hits, K.to_json)
    assert written == U.hits_json(list(reversed(hits)), K.to_json)
    assert [(one["module"], one["line"]) for one in written] == [("pkg/l.py", 9), ("pkg/m.py", 3), ("pkg/m.py", 3)]
