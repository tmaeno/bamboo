"""panda.loggerbuild (M1 step 2c): the walk from a wrapper's logger argument to the maker calls that may have made it
(spec 11.1 v0.44.4's wraps), on a fixture corpus of the shapes pin s has."""

from __future__ import annotations

import ast
import dataclasses
import textwrap
from pathlib import Path

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import expr as E
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.keys import DefKey, Module, SiteKey
from bamboo.codemap.panda import loggerbuild as B
from bamboo.codemap.panda import loggers as L
from tests.codemap_roots import FIXTURE, fixture_roots

PACKAGE = "pkg"
MODULE = Module(FIXTURE, f"{PACKAGE}/m.py")

_SOURCE = """\
import logging
from pandacommon.pandalogger.PandaLogger import PandaLogger
from pandacommon.pandalogger.LogWrapper import LogWrapper

_logger = PandaLogger().getLogger("DBProxy")
_other = PandaLogger().getLogger("Other")
_std = logging.getLogger("std")
_named = PandaLogger().getLogger(__name__.split(".")[-1])


def naive_utcnow():
    return None


class MsgWrapper:
    def __init__(self, logger, token=None, lineLimit=500):
        self.logger = logger
        if token is None:
            self.token = f"<{naive_utcnow().isoformat('/')}>"
        else:
            self.token = token

    def info(self, msg):
        self.logger.info(self.token + " " + msg)


class Base:
    def __init__(self, log_stream):
        self._log_stream = log_stream

    def tagged(self, comment):
        tmp = LogWrapper(self._log_stream, comment)
        return tmp

    def create_tagged_logger(self, comment, tag=None):
        method_name = comment.split(" ")[-2].split(".")[-1]
        if tag is None:
            tag = naive_utcnow().strftime("%Y-%m-%d/%H:%M:%S.%f")
        method_name += f" < {tag} >"
        tmp_log = LogWrapper(self._log_stream, method_name)
        return tmp_log

    def work(self, job):
        comment = " /* DBProxy.work */"
        tmp_log = self.create_tagged_logger(comment, f"PandaID={job}")
        tmp_log2 = self.create_tagged_logger(" /* DBProxy.other */")
        return tmp_log, tmp_log2


class Proxy(Base):
    def __init__(self):
        super().__init__(_logger)


def helper():
    return _other


def use_module():
    return LogWrapper(_logger, "module")


def use_param(log):
    return LogWrapper(log, "param")


def call_param():
    use_param(_logger)
    use_param(_other)


def use_helper():
    return LogWrapper(helper(), "helper")


def use_none(flag):
    log = _logger if flag else None
    return LogWrapper(log, "none")


def use_other_object(x):
    return LogWrapper(x.logger, "other object")


def use_unhanded(log):
    return LogWrapper(log, "no caller")


def use_std():
    return LogWrapper(_std, "std")


def use_msg(job):
    a = MsgWrapper(_logger, f"<jediTaskID={job}>")
    b = MsgWrapper(_logger)
    c = MsgWrapper(_logger, job)
    return a, b, c


def use_marks(x):
    a = LogWrapper(_logger, None)
    b = LogWrapper(_logger)
    c = LogWrapper(_logger, f"{x}")
    d = LogWrapper(_logger, x)
    e = LogWrapper(LogWrapper(_logger, "outer"), "inner")
    return a, b, c, d, e


def made(x):
    from pandacommon.pandalogger import logger_utils
    a = logger_utils.make_logger(_logger, "tok", method_name="meth")
    b = logger_utils.make_logger(_logger)
    c = logger_utils.make_logger(_logger, x)
    return a, b, c
"""


def _build(root: Path, source: str):
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(textwrap.dedent(source))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    sites = view.Sites(Builder(calls, calls.index).build(), calls.index, unheld={})
    flow = view.FlowView(calls.index)
    base, proxy = DefKey(MODULE, "Base", 0), DefKey(MODULE, "Proxy", 0)
    related = {base: (base, proxy), proxy: (proxy, base)}
    return flow, B.WrapsWalk(flow, sites, lambda cls: related.get(cls, (cls,)))


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory):
    return _build(tmp_path_factory.mktemp("corpus") / PACKAGE, _SOURCE)


def _wrapped_argument(flow: view.FlowView, mark: str):
    """The span of the logger argument of the LogWrapper call whose mark is the constant *mark* (or the Name)."""
    for node in ast.walk(flow.index.trees[MODULE]):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "LogWrapper" and len(node.args) == 2:
            given = node.args[1]
            if (isinstance(given, ast.Constant) and given.value == mark) or getattr(given, "id", None) == mark:
                return span_of(MODULE, node.args[0])
    raise AssertionError(mark)


def _maker(flow: view.FlowView, name: str) -> SiteKey:
    """The SiteKey of the getLogger call naming *name*."""
    for node in ast.walk(flow.index.trees[MODULE]):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "getLogger":
            if node.args and getattr(node.args[0], "value", None) == name:
                return SiteKey(span_of(MODULE, node), "call")
    raise AssertionError(name)


def test_a_module_logger_a_parameter_s_callers_a_helper_s_return_and_a_branch_s_none(built):
    flow, walk = built
    dbproxy, other = _maker(flow, "DBProxy"), _maker(flow, "Other")
    found = walk.of(_wrapped_argument(flow, "module"))
    assert (found.makers, found.reasons) == ([dbproxy], [])
    found = walk.of(_wrapped_argument(flow, "param"))
    assert set(found.makers) == {dbproxy, other}  # each caller hands its own: the list, not one
    found = walk.of(_wrapped_argument(flow, "helper"))
    assert found.makers == [other]
    found = walk.of(_wrapped_argument(flow, "none"))
    assert (found.makers, found.reasons) == ([dbproxy], [])  # the None side: no logger on that path


def test_self_s_attribute_is_followed_to_its_store_and_the_constructor_s_argument(built):
    """create_tagged_logger's shape: self._log_stream, stored from __init__'s parameter, handed by a subclass's
    super().__init__(_logger)."""
    flow, walk = built
    found = walk.of(_wrapped_argument(flow, "comment"))
    assert found.makers == [_maker(flow, "DBProxy")], found.reasons


def test_what_the_walk_cannot_follow_is_named_and_the_list_is_a_stand_in(built):
    flow, walk = built
    assert walk.of(_wrapped_argument(flow, "other object")).reasons == [B.OUTSIDE]
    found = walk.of(_wrapped_argument(flow, "no caller"))
    assert (found.makers, found.reasons) == ([], [B.NO_CALLER])
    std = walk.of(_wrapped_argument(flow, "std"))
    assert len(std.makers) == 1 and std.reasons == []


def test_maker_kind_reads_the_called_name_and_logging_s_getlogger_is_the_standard_library_s(built):
    flow, _walk = built
    kinds = set()
    for node in ast.walk(flow.index.trees[MODULE]):
        if isinstance(node, ast.Call):
            x = flow.expr_of(span_of(MODULE, node))
            kinds.add(B.maker_kind(x))  # type: ignore[arg-type]
    assert {"getLogger", "LogWrapper", "stdlib"} <= kinds



# --- the builder (LoggerBuilder) ---


def _line(source: str, text: str) -> int:
    return next(i for i, one in enumerate(textwrap.dedent(source).splitlines(), start=1) if text in one)


def _loggers(walk: B.WrapsWalk) -> dict[tuple[int, int], L.Logger]:
    return {(one.key.span.line, one.key.span.col): one for one in B.LoggerBuilder(walk.flow, walk.sites, walk).build()}


def _on(found: dict[tuple[int, int], L.Logger], line: int, kind: str) -> L.Logger:
    (one,) = [logger for (at, _col), logger in found.items() if at == line and logger.kind == kind]
    return one


def _text(prefix) -> list:
    """A prefix's parts as literal text and holes by their value's rendering (a hole's after shown)."""
    out: list = []
    for one in prefix.parts:
        if isinstance(one, E.Literal):
            out.append(one.text)
        else:
            out.append(("hole", E.render(one.value) if one.value is not None else None, one.after))
    return out


def test_a_maker_that_names_a_logger_and_a_wrapper_of_one(built):
    flow, walk = built
    found = _loggers(walk)
    named = _on(found, _line(_SOURCE, '_logger = PandaLogger'), "getLogger")
    assert (E.render(named.name), named.prefix.parts, named.wraps, named.unread) == ("'DBProxy'", (), (), ())
    assert E.render(_on(found, _line(_SOURCE, '_std = logging'), L.KIND_STDLIB).name) == "'std'"
    wrapper = _on(found, _line(_SOURCE, 'LogWrapper(_logger, "module")'), "LogWrapper")
    assert wrapper.name is None and wrapper.why("name") == "through wraps" and wrapper.wraps == (named.key,)
    assert _text(wrapper.prefix) == ["module "]
    assert L.logger_names(wrapper.key, L.by_key(found.values())) == L.Names(
        frozenset({"DBProxy"}), ("LogWrapper:none-prints-nothing", "LogWrapper:wrapped-name")
    )


def test_logwrapper_s_marks_none_absent_holes_only_a_name_and_a_wrapper_of_a_wrapper(built):
    _flow, walk = built
    found = _loggers(walk)
    stamped = _on(found, _line(_SOURCE, "a = LogWrapper(_logger, None)"), "LogWrapper")
    (clock, blank) = stamped.prefix.parts
    assert E.render(clock.value) == "datetime.datetime.now()" and clock.value.site == stamped.key and blank.text == " "
    assert _on(found, _line(_SOURCE, "b = LogWrapper(_logger)"), "LogWrapper").prefix.parts == ()
    holes_only = _on(found, _line(_SOURCE, 'c = LogWrapper(_logger, f"{x}")'), "LogWrapper")
    assert _text(holes_only.prefix) == [("hole", "x", " ")]
    assert _text(_on(found, _line(_SOURCE, "d = LogWrapper(_logger, x)"), "LogWrapper").prefix) == [("hole", "x", " ")]
    line = _line(_SOURCE, 'e = LogWrapper(LogWrapper(_logger, "outer"), "inner")')
    outer = [one for (at, _col), one in found.items() if at == line]
    assert sorted(_text(one.prefix)[0] for one in outer) == ["outer ", "outer inner "]  # the wrapped mark first


def test_msgwrapper_s_token_and_its_stamp_read_from_its_body(built):
    _flow, walk = built
    found = _loggers(walk)
    marked = _on(found, _line(_SOURCE, 'a = MsgWrapper(_logger, f"<jediTaskID={job}>")'), "MsgWrapper")
    assert _text(marked.prefix) == ["<jediTaskID=", ("hole", "job", None), "> "]
    stamped = _on(found, _line(_SOURCE, "b = MsgWrapper(_logger)"), "MsgWrapper")
    assert _text(stamped.prefix) == ["<", ("hole", "naive_utcnow().isoformat('/')", None), "> "]
    named = _on(found, _line(_SOURCE, "c = MsgWrapper(_logger, job)"), "MsgWrapper")
    assert _text(named.prefix) == [("hole", "job", None), " "]


def test_create_tagged_logger_reads_the_method_from_the_comment_and_wraps_the_constructor_s_logger(built):
    _flow, walk = built
    found = _loggers(walk)
    dbproxy = _on(found, _line(_SOURCE, '_logger = PandaLogger'), "getLogger").key
    tagged = _on(found, _line(_SOURCE, 'self.create_tagged_logger(comment, f"PandaID={job}")'), "create_tagged_logger")
    # R844 / R845: the constructor's callers never read whole (implicit:__init__ via a dynamic lookup), so the wrapped
    # logger's own prefix is not known -- a hole before the comment's -- and the wraps carry "caller unresolved"
    assert _text(tagged.prefix) == [("hole", None, None), "work < PandaID=", ("hole", "job", None), " > "]
    assert tagged.wraps == (dbproxy,) and tagged.why("wraps") == "caller unresolved"
    stamped = _on(found, _line(_SOURCE, 'self.create_tagged_logger(" /* DBProxy.other */")'), "create_tagged_logger")
    clock = "naive_utcnow().strftime('%Y-%m-%d/%H:%M:%S.%f')"
    assert _text(stamped.prefix) == [("hole", None, None), "other < ", ("hole", clock, None), " > "]  # R844 / R845
    # R844 / R845: its wraps not whole (caller unresolved), its names are unknown, which filters nothing
    assert L.logger_names(tagged.key, L.by_key(found.values())) is None
    # with the wraps read whole (the reason dropped by hand) the names come on its inner LogWrapper's facts
    whole = dataclasses.replace(tagged, unread=tuple(one for one in tagged.unread if one[0] != "wraps"))
    tagged_names = L.logger_names(whole.key, L.by_key([*found.values(), whole]))
    assert tagged_names is not None and tagged_names.names == frozenset({"DBProxy"})
    assert tagged_names.premises == ("LogWrapper:none-prints-nothing", "LogWrapper:wrapped-name")


def test_the_kept_reason_is_the_specific_one_beside_caller_unresolved():
    """R855: a Logger's wraps keep one reason of the walk's -- the first met other than caller unresolved, which every
    __init__'s stop adds (R844 / R845), so it hides no specific cause; caller unresolved only where it is alone."""
    assert B.kept_reason([B.UNRESOLVED, B.NO_CALLER]) == B.NO_CALLER
    assert B.kept_reason([B.UNRESOLVED, B.REBOUND, B.OUTSIDE]) == B.REBOUND
    assert B.kept_reason([B.DEPTH_REASON, B.UNRESOLVED]) == B.DEPTH_REASON
    assert B.kept_reason([B.UNRESOLVED]) == B.UNRESOLVED
    assert B.kept_reason([]) is None


def test_make_logger_s_method_or_the_calling_function_and_its_token(built):
    _flow, walk = built
    found = _loggers(walk)
    named = _on(found, _line(_SOURCE, 'make_logger(_logger, "tok", method_name="meth")'), "make_logger")
    assert _text(named.prefix) == ["meth <tok> "]
    caller = _on(found, _line(_SOURCE, "b = logger_utils.make_logger(_logger)"), "make_logger")
    assert _text(caller.prefix) == ["made : "]
    assert _text(_on(found, _line(_SOURCE, "c = logger_utils.make_logger(_logger, x)"), "make_logger").prefix) == [
        "made <", ("hole", "x", None), "> "
    ]


@pytest.mark.parametrize(
    ("changed", "into", "kind", "line"),
    [
        ('method_name += f" < {tag} >"', 'method_name = method_name + f" < {tag} >"', "create_tagged_logger",
         'self.create_tagged_logger(comment, f"PandaID={job}")'),
        ('self.logger.info(self.token + " " + msg)', 'self.logger.info(self.token + ": " + msg)', "MsgWrapper",
         'a = MsgWrapper(_logger, f"<jediTaskID={job}>")'),
    ],
)  # fmt: skip
def test_a_body_not_of_the_shape_read_fails_closed(tmp_path: Path, changed, into, kind, line):
    """R482 4: one statement of an in-corpus maker's body changed: its Loggers' prefix is null, "maker body not read",
    and logger_names over them is unknown -- never the table's form against a changed body."""
    source = _SOURCE.replace(changed, into)
    assert source != _SOURCE
    _flow, walk = _build(tmp_path / PACKAGE, source)
    found = _loggers(walk)
    logger = _on(found, _line(source, line), kind)
    assert logger.prefix is None and logger.why("prefix") == "maker body not read"
    assert L.logger_names(logger.key, L.by_key(found.values())) is None


def test_related_holds_the_orders_of_the_class_and_of_every_class_below_it():
    """An object of a method's class may be one of a subclass, whose order may hold a mixin that stores the attribute:
    the stores are read through the orders of the class and every class below it (DBProxy's mixins)."""
    from types import SimpleNamespace

    a, b, c, d, m, other = (DefKey(MODULE, name, 0) for name in ("A", "B", "C", "D", "M", "Other"))
    orders = {a: (a,), b: (b, a), c: (c, b, a), d: (d, b, m, a), m: (m,), other: (other,)}
    index = SimpleNamespace(records={key: SimpleNamespace(kind="class") for key in orders})
    typed = SimpleNamespace(mro=lambda key: orders[key])
    related = B.related_of(typed, index)
    assert set(related(b)) == {a, b, c, d, m} and other not in related(a)
    assert set(related(m)) == {m, d, b, a}  # a mixin's object is one of the classes holding it


# --- forwards (the auditor's R495 A, R496; the querier's MRO check) ---


def _forwards_source() -> str:
    mixins = "".join(
        f"class M{i}(Base):\n    def __init__(self, log_stream):\n        super().__init__(log_stream)\n\n\n"
        for i in range(1, 14)
    )
    proxy_bases = ", ".join(f"M{i}" for i in range(1, 14))
    chain = "".join(f"def f{i}(log):\n    return f{i - 1}(log)\n\n\n" for i in range(1, 35))
    return (
        "from pandacommon.pandalogger.PandaLogger import PandaLogger\n"
        "from pandacommon.pandalogger.LogWrapper import LogWrapper\n\n"
        '_logger = PandaLogger().getLogger("DBProxy")\n_other = PandaLogger().getLogger("Other")\n\n\n'
        "class Base:\n    def __init__(self, log_stream):\n        self._log_stream = log_stream\n\n"
        "    def tagged(self):\n        return LogWrapper(self._log_stream, 'mixins')\n\n\n"
        + mixins
        + f"class Proxy({proxy_bases}):\n    def __init__(self):\n        super().__init__(_logger)\n\n\n"
        "class Head:\n    def __init__(self, log):\n        self.log = log\n\n"
        "    def tagged(self):\n        return LogWrapper(self.log, 'mro')\n\n\n"
        "class N1(Head):\n    def __init__(self, log):\n        super().__init__(log)\n\n\n"
        "class N2(Head):\n    def __init__(self, log):\n        super().__init__(log)\n\n\n"
        "class Both(N1, N2):\n    def __init__(self):\n        super().__init__(_other)\n\n\n"
        "def f0(log):\n    return LogWrapper(log, 'chain')\n\n\n"
        + chain
        + "def far():\n    return f34(_logger)\n\n\n"
        "def near():\n    return f32(_other)\n\n\n"
        "def wrap(log):\n    return log\n\n\n"
        "def changed(log):\n    return LogWrapper(log, 'changed')\n\n\n"
        "def hand(log):\n    return changed(wrap(log))\n\n\n"
        "def hands():\n    return hand(_other)\n\n\n"
        "def ring_a(log, n):\n    LogWrapper(log, 'ring')\n    return ring_b(log, n)\n\n\n"
        "def ring_b(log, n):\n    return ring_a(log, n)\n\n\n"
        "def ring_in():\n    return ring_a(_other, 1)\n"
    )


@pytest.fixture(scope="module")
def forwarded(tmp_path_factory: pytest.TempPathFactory):
    source = _forwards_source()
    root = tmp_path_factory.mktemp("forwards") / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(source)
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    sites = view.Sites(Builder(calls, calls.index).build(), calls.index, unheld={})
    flow = view.FlowView(calls.index)
    classes = tuple(key for key, one in calls.index.records.items() if one.kind == "class")
    return flow, B.WrapsWalk(flow, sites, lambda cls: classes)


def _reached(flow: view.FlowView, walk: B.WrapsWalk, mark: str) -> B.Reached:
    return walk.of(_wrapped_argument(flow, mark))


def test_thirteen_mixins_forwarding_the_logger_reach_the_one_the_built_object_is_handed(forwarded):
    """DBProxy's shape: each mixin's __init__ hands its parameter on unchanged; no hop is counted."""
    flow, walk = forwarded
    found = _reached(flow, walk, "mixins")
    # R844 / R845: a constructor's callers never read whole (implicit:__init__ via a dynamic lookup): the maker is
    # still found, and the walk says its callers were not all read
    assert (found.makers, found.reasons) == ([_maker(flow, "DBProxy")], ["caller unresolved"])


def test_a_super_call_is_followed_through_the_built_object_s_order_not_its_own_base(forwarded):
    """The querier's check: N1's super().__init__ is N2's for a Both, Head's for an N1."""
    flow, walk = forwarded
    found = _reached(flow, walk, "mro")
    assert _maker(flow, "Other") in found.makers, (found.makers, found.reasons)


def test_forwards_run_to_their_limit_then_the_list_is_a_stand_in(forwarded):
    flow, walk = forwarded
    found = _reached(flow, walk, "chain")
    assert _maker(flow, "Other") in found.makers  # near: 32 forwards, followed
    assert _maker(flow, "DBProxy") not in found.makers and B.DEPTH_REASON in found.reasons  # far: 34, past the limit


def test_a_forward_that_changes_the_value_is_a_hop_and_a_ring_of_forwards_ends(forwarded):
    flow, walk = forwarded
    changed = _reached(flow, walk, "changed")
    assert changed.makers == [_maker(flow, "Other")]  # wrap(log): a hop, its return read
    ring = _reached(flow, walk, "ring")
    assert ring.makers == [_maker(flow, "Other")] and ring.reasons == []  # met again: adds nothing, ends


def test_a_module_name_maker_in_a_file_loaded_under_another_name_names_nothing(built):
    """R497: mod_wsgi loads a WSGI script under a name of its own; a ``__name__`` maker there has no name."""
    flow, walk = built
    line = _line(_SOURCE, "_named = PandaLogger().getLogger")
    plain = _on(_loggers(walk), line, "getLogger")
    assert L.logger_names(plain.key, L.by_key([plain])) == L.Names(frozenset({"m", "__main__", "__mp_main__"}),
                                                                   ("module-name",))  # fmt: skip
    wsgi = {(one.key.span.line, one.key.span.col): one
            for one in B.LoggerBuilder(flow, walk.sites, walk, {MODULE.path}).build()}  # fmt: skip
    named = _on(wsgi, line, "getLogger")
    assert named.name is None and named.why("name") == "loaded under another name"
    assert L.logger_names(named.key, L.by_key([named])) is None
    assert _on(wsgi, _line(_SOURCE, '_logger = PandaLogger'), "getLogger").name is not None  # a constant name stays


def test_the_census_of_chosen_name_loads_counts_each_form():
    tree = ast.parse(textwrap.dedent("""\
        import importlib.util, runpy
        spec = importlib.util.spec_from_file_location("x", "/p/x.py")
        module = importlib.util.module_from_spec(spec)
        runpy.run_path("/p/y.py", run_name="__main__")
        exec(code, {"__name__": "z"})
        exec(code, globals())
        importlib.import_module("pkg.m")
        importlib.machinery.SourceFileLoader("a", "/p/a.py")
        importlib.machinery.SourcelessFileLoader("b", "/p/b.pyc")
        imp.load_source("c", "/p/c.py")
        runpy.run_module("pkg.d", run_name="d")
    """))
    found = B.chosen_name_loads([(MODULE, tree)])
    assert [(line, form) for _module, line, form in found] == [
        (2, "spec_from_file_location"), (3, "module_from_spec"), (4, "run_path"), (5, "exec with __name__"),
        (8, "SourceFileLoader"), (9, "SourcelessFileLoader"), (10, "load_source"), (11, "run_module"),
    ]  # fmt: skip
    assert {form for _module, _line, form in found} == set(B.CHOSEN_NAME_ALL_FORMS)  # every form, the stamp's list



def test_the_builder_s_env_never_has_a_list_read_by_index():
    """R467: the builder's one Env (the comment a create_tagged_logger call hands) holds a str; were it handed a list,
    Point declines it (a value of no Point kind: a list through a binding is a Shape, 7.6), so no index reads it."""
    from bamboo.codemap.core.evaluator import UNKNOWN, evaluate
    from bamboo.codemap.core.keys import Binding, Span

    bound = Binding(Span(MODULE, 1, 0, 9, 0), "comment")
    builder = E.Builder(lambda node: None, lambda node: (bound,) if node.id == "comment" else (), lambda node: bound)
    read = builder.build(ast.parse("comment[0]", mode="eval").body)
    held = evaluate(read, B._Bound(bound, "abc"))  # a str: Point does not read it by index (declined)
    assert held.value is UNKNOWN and held.why[0].shape == "declined: Subscript (str, int)"
    verdict = evaluate(read, B._Bound(bound, ["a", "b"]))
    assert verdict.value is UNKNOWN and verdict.why[0].shape == "declined: a value of no Point kind (list)"


def test_a_chosen_name_load_in_the_corpus_or_a_walked_past_file_makes_every_module_loaded_elsewhere():
    """R501: a walked-past file is library code the services run (pandacommon's), so its chosen-name load may load a
    corpus module under another name, as a corpus one may; without either, only the WSGI scripts."""
    corpus, wsgi = ["pkg/a.py", "pkg/b.py"], ["pkg/server.py"]
    hit = [(MODULE, 3, "spec_from_file_location")]
    assert B.loaded_elsewhere([], [], corpus, wsgi) == {"pkg/server.py"}
    assert B.loaded_elsewhere(hit, [], corpus, wsgi) == set(corpus)
    assert B.loaded_elsewhere([], hit, corpus, wsgi) == set(corpus)  # a walked-past hit



def test_a_loader_by_a_constant_name_getattr_is_counted_and_by_a_computed_one_is_the_boundary():
    """R549: ``getattr(importlib.util, "spec_from_file_location")(...)`` is the loader's call; a computed name is unseen
    (computed-names, the boundary)."""
    tree = ast.parse(textwrap.dedent("""\
        import importlib.util, runpy
        getattr(importlib.util, "spec_from_file_location")("x", "/p/x.py")
        getattr(runpy, "run_path")("/p/y.py")
        getattr(importlib.util, name)("z", "/p/z.py")
    """))
    found = B.chosen_name_loads([(MODULE, tree)])
    assert [(line, form) for _module, line, form in found] == [(2, "spec_from_file_location"), (3, "run_path")]
