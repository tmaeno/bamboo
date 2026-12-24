"""panda.dispatch (R858 3, R860, R864, R865): the definitions PanDA's server runs for a request by the method's name
get a request-kind stop naming the dispatch site, so callers_of no longer reads an inline sibling's call as all of
their callers; the hand-read rule is pinned to its body hash and widens, fail-closed, where the source is not the
shape read."""

from __future__ import annotations

import ast
import json
import textwrap
from pathlib import Path

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.panda import dispatch
from bamboo.codemap.panda.columnmethods import body_hash
from tests.codemap_roots import fixture_roots

#: panda.py's rule, as the pins hold it (its docstring left out: the body hash drops it).
_RULE = '''\
import inspect
from types import ModuleType


def extract_allowed_methods(module: ModuleType) -> list[str]:
    return [
        name
        for name, obj in inspect.getmembers(module, inspect.isfunction)
        if obj.__module__ == module.__name__ and name != "init_task_buffer" and name.startswith("_") is False
    ]
'''

_JOB_API = '''\
from pandaserver.api.v1 import helpers
from pandaserver.api.v1.helpers import helper


def init_task_buffer(task_buffer):
    pass


def _private(req):
    return req


def update_job(req, job_id):
    return job_id


def update_jobs_bulk(req, jobs):
    return [update_job(req, one) for one in jobs]


class Thing:
    def __init__(self, x):
        self.x = x


class Inheriting(helpers.Base):
    pass
'''

_HELPERS = '''\
def helper(x):
    return x


def unlisted(x):
    return x


class Base:
    def __init__(self, y):
        self.y = y
'''

_USERIF = '''\
def legacy_fn(req):
    return req


def other(req):
    return req
'''

_ALLOWED = '''\
allowed_methods = []
allowed_methods += ["legacy_fn"]
'''

_PANDA = '''\
from pandaserver.api.v1 import job_api as job_api_v1
from pandaserver.api.v1.common import extract_allowed_methods
from pandaserver.srvcore.allowed_methods import allowed_methods
from pandaserver.userinterface.UserIF import legacy_fn

job_api_v1_methods = extract_allowed_methods(job_api_v1)


def module_mapping(version, api_module):
    mapping = {
        "v0": {"panda": {"module": None, "allowed_methods": allowed_methods}},
        "v1": {"job": {"module": job_api_v1, "allowed_methods": job_api_v1_methods}},
    }
    return mapping[version][api_module]


def application(version, api_module, method_name, new_api):
    if new_api:
        module = module_mapping(version, api_module)["module"]
        tmp_method = getattr(module, method_name)
    else:
        tmp_method = globals()[method_name]
    return tmp_method()
'''

_MCP = '''\
from importlib import import_module


def tools(names):
    for mod, func_list in names.items():
        api_module = import_module(f"pandaserver.api.v1.{mod}_api")
        for func_name in func_list:
            func = getattr(api_module, func_name)
            yield func
'''


def _tree(tmp_path: Path, **changed: str):
    """The fixture's index and its call sites: a PanDA-shaped server package, *changed* replacing a file's text."""
    files = {"server/panda.py": _PANDA, "api/v1/common.py": _RULE, "api/v1/job_api.py": _JOB_API,
             "api/v1/helpers.py": _HELPERS, "userinterface/UserIF.py": _USERIF, "srvcore/allowed_methods.py": _ALLOWED,
             "pandamcp/mcp_main.py": _MCP}  # fmt: skip
    files.update({key.replace("__", "/").replace("_DOT_", "."): value for key, value in changed.items()})
    root = tmp_path / "pandaserver"
    for path, text in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        for parent in [target.parent, *target.parent.parents]:
            if parent == tmp_path:
                break
            (parent / "__init__.py").touch()
        target.write_text(textwrap.dedent(text))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pandaserver": root}), {}))
    return calls.index, Builder(calls, calls.index).build()


def _stops(index, path: str, qualname: str) -> tuple[str, ...]:
    stops, _counts = dispatch.dispatched(index)
    return next((one for key, one in stops.items() if key.module.path == path and key.qualname == qualname), ())


def test_the_rule_s_body_is_the_known_one():
    """The fixture holds the pins' extract_allowed_methods: its body hash is the one the reader knows."""
    node = next(one for one in ast.parse(_RULE).body if isinstance(one, ast.FunctionDef))
    assert body_hash(node, "") in dispatch.KNOWN_RULES


def test_a_request_dispatched_by_name_stops_each_definition_it_may_run(tmp_path):
    """v1: the module's own public functions, by getattr (panda.py) and MCP; v0: the allowed names resolved in
    panda.py, by globals(); MCP alone: every top-level name of a *_api module, a private one, init_task_buffer, an
    imported one and a class's __init__ included.  A definition no dispatch may run has no such stop."""
    index, _found = _tree(tmp_path)
    panda, mcp = "pandaserver/server/panda.py", "pandaserver/pandamcp/mcp_main.py"
    getattr_at = f"{dispatch.STOP} {panda}:20"
    globals_at = f"{dispatch.STOP} {panda}:22"
    mcp_at = f"{dispatch.STOP} {mcp}:8"
    api = "pandaserver/api/v1/job_api.py"
    assert _stops(index, api, "update_job") == (mcp_at, getattr_at)
    assert _stops(index, api, "_private") == (mcp_at,)
    assert _stops(index, api, "init_task_buffer") == (mcp_at,)
    assert _stops(index, api, "Thing.__init__") == (mcp_at,)
    # R877: Inheriting has no __init__ of its own; constructing it runs Base's, reached through it alone
    assert _stops(index, "pandaserver/api/v1/helpers.py", "Base.__init__") == (mcp_at,)
    assert _stops(index, "pandaserver/api/v1/helpers.py", "helper") == (mcp_at,)  # imported into a *_api module
    assert _stops(index, "pandaserver/api/v1/helpers.py", "unlisted") == ()
    assert _stops(index, "pandaserver/userinterface/UserIF.py", "legacy_fn") == (globals_at,)
    assert _stops(index, "pandaserver/userinterface/UserIF.py", "other") == ()


def test_callers_of_reads_a_dispatched_definition_s_list_incomplete(tmp_path):
    """update_job's one written caller (update_jobs_bulk) is not all of them: the list stops on the request
    dispatch.  A definition no dispatch reaches keeps its list."""
    index, found = _tree(tmp_path)
    sites = view.Sites(found, index, unheld={})
    sites.unnamed = dispatch.dispatched(index)[0]
    api = next(module for module in index.trees if module.path == "pandaserver/api/v1/job_api.py")
    update = sites.callers_of(next(key for key in index.records if key.module == api and key.qualname == "update_job"))
    assert len(update.calls) == 1 and not update.complete
    assert [one for one in update.stops if one.startswith("request:")] == [
        f"{dispatch.STOP} pandaserver/pandamcp/mcp_main.py:8", f"{dispatch.STOP} pandaserver/server/panda.py:20"]
    helpers = next(module for module in index.trees if module.path == "pandaserver/api/v1/helpers.py")
    unlisted = sites.callers_of(next(key for key in index.records if key.module == helpers
                                     and key.qualname == "unlisted"))  # fmt: skip
    assert not any(one.startswith("request:") for one in unlisted.stops)


def test_a_rule_or_a_list_not_the_shape_read_widens(tmp_path):
    """R864 1: another body of extract_allowed_methods widens v1 to every top-level definition of the module (the
    private one and a class's __init__ by getattr too); a v0 list not a literal widens to every UserIF definition;
    a module_mapping not a dict literal widens to the API package and UserIF, by either kind of dispatch."""
    rule = _RULE.replace('name != "init_task_buffer" and ', "")
    index, _found = _tree(tmp_path / "rule", api__v1__common_DOT_py=rule)
    getattr_at = f"{dispatch.STOP} pandaserver/server/panda.py:20"
    assert getattr_at in _stops(index, "pandaserver/api/v1/job_api.py", "_private")
    assert getattr_at in _stops(index, "pandaserver/api/v1/job_api.py", "Thing.__init__")
    listed = _ALLOWED.replace('["legacy_fn"]', "sorted(names)")
    index, _found = _tree(tmp_path / "list", srvcore__allowed_methods_DOT_py=listed)
    assert f"{dispatch.STOP} pandaserver/server/panda.py:22" in _stops(index, "pandaserver/userinterface/UserIF.py",
                                                                      "other")  # fmt: skip
    mapping = _PANDA.replace("    mapping = {", "    mapping = dict(")
    mapping = mapping.replace("\n    }\n    return", "\n    )\n    return")
    mapping = mapping.replace('"v0": {', "v0={").replace('"v1": {', "v1={")
    index, _found = _tree(tmp_path / "mapping", server__panda_DOT_py=mapping)
    both = _stops(index, "pandaserver/api/v1/helpers.py", "unlisted")
    both_kinds = {f"{dispatch.STOP} pandaserver/server/panda.py:{line}" for line in (20, 22)}
    assert both_kinds <= set(both)


def test_the_dispatching_function_is_exempt_only_while_its_body_is_known(tmp_path, monkeypatch):
    """R876 1: core.byname leaves out panda.py's dispatching function only while its body hash is a known
    dispatcher's; a changed body drops the exemption with the pin."""
    index, _found = _tree(tmp_path / "known")
    tree = next(tree for module, tree in index.trees.items() if module.path == "pandaserver/server/panda.py")
    node = next(one for one in tree.body if isinstance(one, ast.FunctionDef) and one.name == "application")
    monkeypatch.setattr(dispatch, "KNOWN_DISPATCHERS", {body_hash(node, ""): "the fixture's dispatcher"})
    assert {key.qualname for key in dispatch.dispatching(index)} == {"application"}
    changed = _PANDA.replace("    return tmp_method()", "    print(method_name)\n    return tmp_method()")
    index, _found = _tree(tmp_path / "changed", server__panda_DOT_py=changed)
    assert dispatch.dispatching(index) == set()


_JOB_API_CALLED = _JOB_API.replace('''def update_job(req, job_id):
    return job_id
''', '''def update_job(req, job_id):
    return _private(job_id)
''')


def _facts(pins):
    from bamboo.codemap.core import bounds

    premise = bounds.Premise("mcp-dated", "T", "2026-12-18T12:17:00Z", (), (("relayed", "0" * 64),), (), (), pins)
    return bounds.PremiseFacts("facts.json", "1" * 64,
        bounds.WrittenBy("w.py", "2" * 64, ("asked.json", "3" * 64)), {"mcp-dated": premise})


def test_a_fact_is_held_only_where_the_files_it_is_pinned_to_are_the_source_s(tmp_path):
    """M1b: each fact on the deployment's logging by its own pins, as mcp-dated's."""
    import hashlib

    from bamboo.codemap.core import bounds
    from bamboo.codemap.panda import logfiles

    path = "pandacommon/pandalogger/PandaLogger.py"
    (tmp_path / path).parent.mkdir(parents=True)
    (tmp_path / path).write_text("x")
    good = hashlib.sha256(b"x").hexdigest()

    def facts(key, *pins):
        made = bounds.Premise(key, "T", "2026-12-22T09:43:10Z", (), (("relayed", "0" * 64),), (), (), pins)
        return bounds.PremiseFacts("facts.json", "1" * 64,
            bounds.WrittenBy("w.py", "2" * 64, ("asked.json", "3" * 64)), {key: made})

    for key in logfiles.FACT_KEYS:
        assert dispatch.pinned_status(facts(key, (path, good)), key, tmp_path) == "held"
        assert dispatch.pinned_status(facts(key, (path, "0" * 64)), key, tmp_path) == f"pin changed: {path}"
        assert dispatch.pinned_status(facts(key), key, tmp_path) == "pin changed: no pin read"
        assert dispatch.pinned_status(facts("another", (path, good)), key, tmp_path) == "not given"
    assert len(set(logfiles.FACT_KEYS)) == 4 and set(logfiles.FACT_KEYS[1:]) <= set(logfiles.ASSUMED_TEXTS)


def test_the_dated_mcp_premise_applies_only_on_a_dump_made_view_where_held(tmp_path, monkeypatch):
    """s7 ask 1 as design hand-ins d2 places it (R1032 / R1035): the build drops nothing -- its view keeps MCP's
    request stops, so no record rests on the premise -- and records mcp-dated's status (its pins checked) in hand_ins.
    A view made from the dump drops MCP's stops, and only those, where the status is held and the rule is registered
    (bamboo.codemap.panda.view); a list that turns complete names the premise, and the reader's handed_loggers_of
    names it on the same list.  Not given, a pinned file changed, no pins or no pin root, or no rule registered:
    nothing drops."""
    import hashlib

    import bamboo.codemap.panda.view  # noqa: F401 -- registers mcp-dated's rule
    from bamboo.codemap.core import prints as P
    from bamboo.codemap.core.callsites import def_json, defs_in_order, site_json
    from bamboo.codemap.core.models import MapFragment

    index, found = _tree(tmp_path, api__v1__job_api_DOT_py=_JOB_API_CALLED)
    unnamed = dispatch.dispatched(index)[0]
    mcp_file = "pandaserver/pandamcp/mcp_main.py"
    sha = hashlib.sha256((tmp_path / mcp_file).read_bytes()).hexdigest()
    api = next(module for module in index.trees if module.path == "pandaserver/api/v1/job_api.py")

    def key(name):
        return next(one for one in index.records if one.module == api and one.qualname == name)

    names = ("_private", "update_job", "Thing.__init__")
    built = view.Sites(found, index, unheld={})
    built.unnamed = unnamed
    assert all(not built.callers_of(key(name)).complete for name in names)  # the build's view drops nothing
    rows, defs = [site_json(one) for one in found], [def_json(one) for one in defs_in_order(index)]

    def read(status):
        hand_ins = json.loads(json.dumps(view.hand_ins_json(built, {dispatch.MCP_DATED: status})))
        sites = view.sites_from_dump(rows, defs, index, unheld={}, hand_ins=hand_ins)
        return hand_ins, {name: sites.callers_of(key(name)) for name in names}

    def handed(hand_ins):
        record = P.HandedLoggers(key("_private"), 0, (), False, built.callers_of(key("_private")).stops)
        return MapFragment(map_id="panda", derived_from="source-root:/pin", handed_loggers=[P.handed_json(record)],
                           hand_ins=hand_ins)  # fmt: skip

    status = dispatch.mcp_status(_facts(((mcp_file, sha),)), tmp_path)
    assert status == "held" and dispatch.mcp_defs(unnamed) >= 1
    hand_ins, held = read(status)
    assert held["_private"].complete and held["_private"].premises == ("mcp-dated",)
    update = held["update_job"]  # also panda.py's v1 dispatch: its stop stays
    assert not update.complete and update.premises == ()
    requests = [one for one in update.stops if one.startswith("request:")]
    assert requests == [f"{dispatch.STOP} pandaserver/server/panda.py:20"]
    init = held["Thing.__init__"]  # MCP-only, but INIT_DYNAMIC is not this premise's
    assert not init.complete and any(one.startswith(view.INIT_DYNAMIC) for one in init.stops) and init.premises == ()
    answer = view.handed_loggers_of(handed(hand_ins), key("_private"), 0)  # the same list, the same premise
    assert answer.complete and answer.stops == () and answer.premises == ("mcp-dated",)
    assert P.handed_loggers_of(handed(hand_ins), key("_private"), 0).premises == ()  # the record rests on none
    with pytest.raises(ValueError, match="never rests on a premise"):
        P.handed_json(answer)
    for facts, root, expected in ((None, tmp_path, "not given"),
                                  (_facts(((mcp_file, "f" * 64),)), tmp_path, f"pin changed: {mcp_file}"),
                                  (_facts(()), tmp_path, "pin changed: no pin read"),
                                  (_facts(((mcp_file, sha),)), None, "pin changed: no pin read")):  # fmt: skip
        status = dispatch.mcp_status(facts, root)
        assert status == expected
        hand_ins, closed = read(status)
        assert all(not closed[name].complete and closed[name].premises == () for name in names)
        assert not view.handed_loggers_of(handed(hand_ins), key("_private"), 0).complete
    monkeypatch.setattr(view, "_PREMISE_RULES", {})  # a reader that registered no rule: held drops nothing
    hand_ins, bare = read("held")
    assert not bare["_private"].complete and bare["_private"].premises == ()
    assert not view.handed_loggers_of(handed(hand_ins), key("_private"), 0).complete
