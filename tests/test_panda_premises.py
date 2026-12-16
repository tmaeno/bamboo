"""The premises writers_of rests on, read by their census (panda/premises.py; M2 step 2b, R745-R754).

A corpus module and walked-past modules planted as trees: each store kind a hit or not, each rule with a near miss
that stays a hit, and writers_of's reading of the hits."""

from __future__ import annotations

import ast
import textwrap

from bamboo.codemap.core.keys import DefKey, Module
from bamboo.codemap.panda import columnmethods as CM
from bamboo.codemap.panda import premises as P
from bamboo.codemap.panda import writes as W
from tests.codemap_roots import FIXTURE

CORE = Module(FIXTURE, "wpkg/core.py")

_CORE = """
class GenericThread(object):
    def run(self):
        pass


class JobSpec(object):
    _attributes = ("jobStatus", "PandaID")


class Plugin(object):
    def initialize(self):
        pass

    def process(self, m):
        pass

    def terminate(self):
        pass


class MyPlugin(Plugin):
    pass


class Agent(MsgProcAgentBase):
    pass
"""

_FACTORY = """
class PluginFactory(object):
    def get_plugin(self, plugin_conf):
        cls = self.classMap[plugin_conf["name"]]
        inst = cls()
        for key, value in plugin_conf.items():
            setattr(inst, key, value)
        return inst
"""

_AGENT = """
from pandacommon.pandautils.plugin_factory import PluginFactory


class MsgProcAgentBase(object):
    def __init__(self):
        self.y = 1

    def _setup_instances(self):
        factory = PluginFactory()
        return factory.get_plugin({})
"""


class _Census:
    def __init__(self, past: dict[str, str], core: str = _CORE) -> None:
        tree = ast.parse(textwrap.dedent(core))
        self.corpus = {CORE: tree}
        nodes = {DefKey(CORE, n.name): n for n in tree.body if isinstance(n, ast.ClassDef)}
        classes = {key.qualname: key for key in nodes}
        cm = CM.ColumnMethods(nodes.__getitem__, lambda m: tree if m == CORE else None, classes, lambda s: [],
                              trees=self.corpus)  # fmt: skip
        self.mro = cm.mro
        builder = W.WriteBuilder(None, self.corpus, classes, None, None, cm.mro)
        self.runs_as = builder.runs_as
        self.past = [(Module(FIXTURE, path), ast.parse(textwrap.dedent(src))) for path, src in past.items()]
        self.premises = {one.premise: one for one in P.Census(self.corpus, self.past, cm.mro, builder.runs_as).premises()}

    def hits(self, premise: str = P.WALKED_PAST_STORES) -> list[P.Hit]:
        return list(self.premises[premise].hits)

    def opened(self, cls: str, name: str) -> list[str]:
        owner = DefKey(CORE, cls)
        below, _unresolved = self.runs_as(owner)
        family = {one for d in below for one in (self.mro(d) or [d])}
        return P.opening(self.premises.values(), name, owner, family)


def _key(name: str) -> DefKey:
    return DefKey(CORE, name)


# --- walked-past-stores: own self ---


def test_a_walked_past_class_below_a_corpus_class_and_its_chain_are_hits_on_it() -> None:
    # R754 A: Base1(GenericThread) and Base2(Base1), both walked past, store on GenericThread objects
    c = _Census({"pandacommon/x/threads.py": """
from wpkg.core import GenericThread


class Base1(GenericThread):
    def __init__(self):
        self.x1 = 1


class Base2(Base1):
    def setup(self):
        self.x2 = 2
"""})
    by_name = {hit.name: hit for hit in c.hits()}
    assert _key("GenericThread") in by_name["x1"].classes and _key("GenericThread") in by_name["x2"].classes
    assert c.opened("GenericThread", "x2") == [P.WALKED_PAST_STORES]
    assert c.opened("JobSpec", "x2") == []


def test_a_corpus_class_below_a_walked_past_class_is_a_hit_on_it() -> None:
    c = _Census({"pandacommon/pandamsgbkr/msg_processor.py": _AGENT})
    (hit,) = [one for one in c.hits() if one.name == "y"]
    assert _key("Agent") in hit.objects and hit.classes == ()
    assert c.opened("Agent", "y") == [P.WALKED_PAST_STORES]


def test_an_own_self_store_in_a_walked_past_class_with_no_corpus_class_is_no_hit() -> None:
    c = _Census({"pandacommon/x/lonely.py": """
class Lonely(object):
    def __init__(self):
        self.name = "n"
"""})
    assert c.hits() == [] and c.premises[P.WALKED_PAST_STORES].state == "holds"


# --- walked-past-stores: other receivers ---


def test_a_receiver_annotated_from_outside_is_no_hit_and_from_the_corpus_is() -> None:
    c = _Census({"pandacommon/x/stores.py": """
import logging
from wpkg.core import JobSpec


def outside(record: logging.LogRecord):
    record.extra = 1


def inside(job: JobSpec):
    job.jobStatus = "x"
"""})
    (hit,) = c.hits()
    assert hit.name == "jobStatus" and hit.on == "class" and _key("JobSpec") in hit.objects
    assert c.opened("JobSpec", "jobStatus") == [P.WALKED_PAST_STORES]
    assert c.opened("JobSpec", "PandaID") == []


def test_an_unknown_receiver_opens_its_name_or_every_attribute() -> None:
    c = _Census({"pandacommon/x/loose.py": """
def named(obj):
    obj.propagate = False
"""})
    assert c.opened("JobSpec", "propagate") == [P.WALKED_PAST_STORES] and c.opened("JobSpec", "jobStatus") == []
    c = _Census({"pandacommon/x/loose.py": """
def computed(obj, k):
    setattr(obj, k, 1)
"""})
    assert c.opened("JobSpec", "jobStatus") == [P.WALKED_PAST_STORES]


def test_a_name_bound_once_to_sys_modules_is_a_module_object() -> None:
    # R754 C; ConfigUtils.py 31's shape
    once = """
import sys


def load(name, items):
    tmp_self = sys.modules[name]
    for k, v in items:
        tmp_self.__dict__[k] = v
"""
    c = _Census({"pandacommon/x/config.py": once})
    (hit,) = c.hits()
    assert hit.on == "module" and c.opened("JobSpec", "jobStatus") == []
    rebound = once.replace("    for k, v in items:", "    tmp_self = items\n    for k, v in items:")
    (hit,) = _Census({"pandacommon/x/config.py": rebound}).hits()
    assert hit.on == "any"  # near miss: the name bound twice
    stored = once + "\n\ndef swap(m):\n    sys.modules['x'] = m\n"
    (hit,) = _Census({"pandacommon/x/config.py": stored}).hits()
    assert hit.on == "any"  # near miss: sys.modules itself stored into


# --- plugin-interface ---


def test_the_plugin_store_opens_only_the_classes_the_agent_can_run() -> None:
    c = _Census({P.PLUGIN_FILE: _FACTORY, "pandacommon/pandamsgbkr/msg_processor.py": _AGENT})
    plugin = c.premises[P.PLUGIN_INTERFACE]
    assert plugin.state == "holds" and plugin.site is not None
    assert {_key("Plugin"), _key("MyPlugin")} <= set(plugin.capable) and _key("JobSpec") not in plugin.capable
    assert _key("Agent") in plugin.capable  # its MRO is not read (MsgProcAgentBase walked past): fail-closed
    assert c.opened("MyPlugin", "anything") == [P.PLUGIN_INTERFACE]
    assert c.opened("JobSpec", "jobStatus") == []
    assert not [hit for hit in c.hits() if hit.file == P.PLUGIN_FILE]  # the site is the premise's own, not counted twice


def test_another_caller_of_get_plugin_opens_every_class() -> None:
    other = _AGENT + "\n\ndef elsewhere(factory):\n    return factory.get_plugin({})\n"
    c = _Census({P.PLUGIN_FILE: _FACTORY, "pandacommon/pandamsgbkr/msg_processor.py": other})
    plugin = c.premises[P.PLUGIN_INTERFACE]
    assert plugin.state == "fails" and plugin.hits[0].on == "any"
    assert c.opened("JobSpec", "jobStatus") == [P.PLUGIN_INTERFACE]


# --- walked-past-sql ---


def test_a_table_write_text_opens_class_attributes() -> None:
    c = _Census({"pandacommon/x/sql.py": """
def touch():
    return "UPDATE ATLAS_PANDA.jobsActive4 SET jobStatus=:s WHERE PandaID=:p"
"""})
    sql = c.premises[P.WALKED_PAST_SQL]
    assert sql.state == "fails" and sql.hits[0].table == "ATLAS_PANDA.jobsActive4"
    assert c.opened("JobSpec", "jobStatus") == [P.WALKED_PAST_SQL]


def test_no_walked_past_file_holds_every_premise() -> None:
    c = _Census({})
    assert {one.state for one in c.premises.values()} == {"holds"} and all(not one.hits for one in c.premises.values())


def test_the_json_form() -> None:
    c = _Census({P.PLUGIN_FILE: _FACTORY, "pandacommon/pandamsgbkr/msg_processor.py": _AGENT})
    out = P.premise_json(c.premises[P.PLUGIN_INTERFACE])
    assert out["premise"] == P.PLUGIN_INTERFACE and out["state"] == "holds" and out["site"]["file"] == P.PLUGIN_FILE
    assert out["hits"][0]["on"] == "class" and out["capable"] and "text" in out


# --- R755 ---


def test_an_annotation_naming_a_walked_past_class_is_read_as_its_own_self_store() -> None:
    # R755 1: a walked-past module is not outside; its class takes the up / below of an own-self store
    c = _Census({
        "pandacommon/x/threads.py": """
from wpkg.core import GenericThread


class WBase(GenericThread):
    pass
""",
        "pandacommon/x/user.py": """
from pandacommon.x.threads import WBase, helper


def touch(t: WBase):
    t.z = 1


def other(h: helper):
    h.w = 1
""",
    })
    by_name = {hit.name: hit for hit in c.hits()}
    assert by_name["z"].on == "class" and _key("GenericThread") in by_name["z"].classes
    assert by_name["w"].on == "any"  # a walked-past name that is no class: every class


def test_every_import_form_of_the_factory_counts_as_a_use() -> None:
    # R755 2: `from ... import plugin_factory` and `import ... as pf` reach the factory too
    for extra in (
        "\n\nfrom pandacommon.pandautils import plugin_factory\n\n\ndef via_module():\n"
        "    return plugin_factory.PluginFactory().get_plugin({})\n",
        "\n\nimport pandacommon.pandautils.plugin_factory as pf\n\n\ndef via_alias():\n    return pf.PluginFactory()\n",
    ):
        c = _Census({P.PLUGIN_FILE: _FACTORY, "pandacommon/pandamsgbkr/msg_processor.py": _AGENT,
                     "pandacommon/x/caller.py": extra})  # fmt: skip
        assert c.premises[P.PLUGIN_INTERFACE].state == "fails", extra


def test_split_and_formatted_table_writes_are_hits_and_prose_is_not() -> None:
    # R755 3
    c = _Census({"pandacommon/x/sql.py": '''
def formatted(t):
    return "UPDATE %s SET x=1" % t


def joined(t):
    return "UPDATE " + t + " SET x=1"


def prose():
    """delete matching messages"""
'''})
    sql = c.premises[P.WALKED_PAST_SQL]
    assert sql.state == "fails" and len(sql.hits) == 2
    assert {hit.why for hit in sql.hits} == {"a table write's text", "a text ending in a table write's keyword (joined to another)"}


def test_a_factory_handed_out_of_setup_instances_opens_every_class() -> None:
    # R758: the factory _setup_instances makes is used there only as get_plugin's receiver
    handed = _AGENT.replace("        return factory.get_plugin({})", "        self.kept = factory\n        return factory.get_plugin({})")
    c = _Census({P.PLUGIN_FILE: _FACTORY, "pandacommon/pandamsgbkr/msg_processor.py": handed})
    assert c.premises[P.PLUGIN_INTERFACE].state == "fails"
