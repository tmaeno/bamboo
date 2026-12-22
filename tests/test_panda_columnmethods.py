"""The spec classes' column methods read by a census (panda/columnmethods.py; M2 step 1, spec v0.45).

The fixture's method bodies are PanDA's own, byte for byte where the census keys them (JobSpec, FileSpec, SpecBase,
JediCacheSpec), so their hashes are the census's; the classes' constants are made up."""

from __future__ import annotations

import ast
from typing import Any, Optional

from bamboo.codemap.core import expr as E
from bamboo.codemap.core import texts as T
from bamboo.codemap.core.keys import DefKey, Module, SiteKey, Span
from bamboo.codemap.panda import columnmethods as CM
from tests.codemap_roots import FIXTURE

_SOURCE = '''
from collections import namedtuple

AttributeWithType = namedtuple("AttributeWithType", ["attribute", "type"])


class SpecBase(object):
    attributes: tuple[str, ...] = ()
    _seqAttrMap = {}

    @classmethod
    def columnNames(cls, prefix: str | None = None) -> str:
        """
        return column names for INSERT
        """
        attr_list = []
        for attr in cls.attributes:
            if prefix is not None:
                attr_list.append(f"{prefix}.{attr}")
            else:
                attr_list.append(f"{attr}")
        ret = ",".join(attr_list)
        return ret

    @classmethod
    def bindValuesExpression(cls, useSeq: bool = True) -> str:
        """
        return expression of bind variables for INSERT
        """
        attr_list = []
        for attr in cls.attributes:
            if useSeq and attr in cls._seqAttrMap:
                attr_list.append(f"{cls._seqAttrMap[attr]}")
            else:
                attr_list.append(f":{attr}")
        attrs_str = ",".join(attr_list)
        ret = f"VALUES({attrs_str}) "
        return ret


class RequestSpec(SpecBase):
    attributes_with_types = (
        AttributeWithType("request_id", int),
        AttributeWithType("dataset", str),
    )
    attributes = tuple([attr.attribute for attr in attributes_with_types])
    _seqAttrMap = {"request_id": "REQ_SEQ.nextval"}


class JobSpec(object):
    _attributes = ("PandaID", "jobStatus", "modificationTime")
    _seqAttrMap = {"PandaID": "JOB_SEQ.nextval"}

    @classmethod
    def columnNames(cls) -> str:
        ret = ""
        for attr in cls._attributes:
            if ret != "":
                ret += ","
            ret += attr
        return ret

    @classmethod
    def bindValuesExpression(cls, useSeq: bool = False) -> str:
        from pandaserver.config import panda_config

        ret = "VALUES("
        for attr in cls._attributes:
            if useSeq and attr in cls._seqAttrMap:
                if panda_config.backend == "mysql":
                    # mysql
                    ret += "NULL,"
                else:
                    # oracle
                    ret += f"{cls._seqAttrMap[attr]},"
            else:
                ret += f":{attr},"
        ret = ret[:-1]
        ret += ")"
        return ret

    def bindUpdateChangesExpression(self) -> str:
        ret = ""
        for attr in self._attributes:
            if attr in self._changedAttrs:
                ret += f"{attr}=:{attr},"
        ret = ret[:-1]
        ret += " "
        return ret


class PickleJobSpec(JobSpec):
    pass


class OtherJobSpec(JobSpec):
    _attributes = ("PandaID", "status")


class OverridingSpec(JobSpec):
    @classmethod
    def columnNames(cls) -> str:
        return "x"


class SchemaSeqSpec(JobSpec):
    _seqAttrMap = {"PandaID": f"{panda_config.schemaPANDA}.JOB_SEQ.nextval"}


class BuiltSeqSpec(JobSpec):
    _seqAttrMap = make_seq_map()


class FileSpec(object):
    _attributes = ("row_ID", "lfn")
    _seqAttrMap = {"row_ID": "FILE_SEQ.nextval"}

    @classmethod
    def columnNames(cls, withMod: bool = False) -> str:
        ret = ""
        for attr in cls._attributes:
            if ret != "":
                ret += ","
            ret += attr
        # add modificationTime
        if withMod:
            ret += ",modificationTime"
        return ret

    @classmethod
    def bindValuesExpression(cls, useSeq: bool = False, withMod: bool = False) -> str:
        from pandaserver.config import panda_config

        ret = "VALUES("
        for attr in cls._attributes:
            if useSeq and attr in cls._seqAttrMap:
                if panda_config.backend == "mysql":
                    # mysql
                    ret += "NULL,"
                else:
                    # oracle
                    ret += f"{cls._seqAttrMap[attr]},"
            else:
                ret += f":{attr},"
        ret = ret[:-1]
        # add modificationTime
        if withMod:
            ret += ",:modificationTime"
        ret += ")"
        return ret


class DatasetSpec(object):
    _attributes = ("vuid", "name", "status")

    @classmethod
    def bindUpdateExpression(cls) -> str:
        ret = ""
        for attr in cls._attributes:
            ret += f"{attr}=:{attr},"
        ret = ret[:-1]
        return ret


class JediCacheSpec(object):
    attributes = ("main_key", "sub_key")

    @classmethod
    def bindUpdateChangesExpression(cls) -> str:
        ret = ",".join(["{0}=:{0}".format(attr) for attr in cls.attributes])
        return ret
'''

_M = Module(FIXTURE, "pkg/specs.py")


class _Census:
    """ColumnMethods over the fixture, with call sites planted by hand (their targets and runs_as)."""

    def __init__(self, extra: str = "") -> None:
        tree = ast.parse(_SOURCE + extra)
        self.defs: dict[DefKey, ast.AST] = {}
        classes = {}
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                key = DefKey(_M, node.name)
                classes[node.name] = key
                self.defs[key] = node
                for one in node.body:
                    if isinstance(one, ast.FunctionDef):
                        self.defs[DefKey(_M, f"{node.name}.{one.name}")] = one
        self.targets: dict[SiteKey, list[tuple[DefKey, tuple[DefKey, ...]]]] = {}
        self.cm = CM.ColumnMethods(self.defs.__getitem__, lambda module: tree if module == _M else None, classes,
                                   lambda site: self.targets.get(site, []), trees={_M: tree})  # fmt: skip
        self.line = 1000

    def call(self, receiver: str, method: str, target: str, runs: tuple[str, ...] = (), args: tuple = (),
             keywords: tuple = ()) -> Optional[T.SqlTemplate]:  # fmt: skip
        self.line += 1
        span = Span(_M, self.line, 0, self.line, 10)
        site = SiteKey(span, "call")
        self.targets[site] = [(DefKey(_M, target), tuple(DefKey(_M, one) for one in runs))]
        node = E.Call(E.Attribute(E.Name(receiver), method), tuple(args), tuple(keywords), site, span)
        return self.cm.known_call(node)


def _text(template: Optional[T.SqlTemplate]) -> Optional[str]:
    return None if template is None else T.reading(template).text


def _true(name: str) -> E.Keyword:
    return E.Keyword(name, E.Constant(True, "bool"))


def test_a_class_call_of_a_known_body_reads_the_classs_own_columns() -> None:
    census = _Census()
    assert _text(census.call("JobSpec", "columnNames", "JobSpec.columnNames")) == "PandaID,jobStatus,modificationTime"
    assert _text(census.call("FileSpec", "columnNames", "FileSpec.columnNames", keywords=(_true("withMod"),))) == (
        "row_ID,lfn,modificationTime"
    )
    # the SpecBase family: the body is SpecBase's, the columns the subclass's, read off its namedtuple calls
    assert _text(census.call("RequestSpec", "columnNames", "SpecBase.columnNames")) == "request_id,dataset"
    assert _text(census.call("RequestSpec", "columnNames", "SpecBase.columnNames",
                             args=(E.Constant("r", "str"),))) == "r.request_id,r.dataset"  # fmt: skip


def test_a_sequences_place_is_a_db_assigned_hole_on_either_backend() -> None:
    """Spec v0.45: the body writes the sequence's text, or NULL on mysql; the census assumes neither."""
    census = _Census()
    seq = census.call("JobSpec", "bindValuesExpression", "JobSpec.bindValuesExpression", keywords=(_true("useSeq"),))
    assert _text(seq) == "VALUES({},:jobStatus,:modificationTime)"
    assert seq is not None and [one.why for one in seq.parts if isinstance(one, T.Hole)] == [CM.DB_ASSIGNED]
    # useSeq's default is the body's own: False for JobSpec, True for SpecBase (with its trailing blank)
    assert _text(census.call("JobSpec", "bindValuesExpression", "JobSpec.bindValuesExpression")) == (
        "VALUES(:PandaID,:jobStatus,:modificationTime)"
    )
    assert _text(census.call("RequestSpec", "bindValuesExpression", "SpecBase.bindValuesExpression")) == (
        "VALUES({},:dataset) "
    )
    both = (_true("useSeq"), _true("withMod"))
    assert _text(census.call("FileSpec", "bindValuesExpression", "FileSpec.bindValuesExpression", keywords=both)) == (
        "VALUES({},:lfn,:modificationTime)"
    )


def test_the_changed_columns_are_a_repeat_over_the_classs_columns() -> None:
    """Which columns changed is runtime state: one pass at least, each a column of the class, comma-joined, the
    body's trailing blank after.  JediCacheSpec's classmethod writes every column."""
    census = _Census()
    got = census.call("job", "bindUpdateChangesExpression", "JobSpec.bindUpdateChangesExpression",
                      runs=("JobSpec", "PickleJobSpec"))  # fmt: skip
    assert got is not None
    repeat, tail = got.parts
    assert isinstance(repeat, T.Repeat) and repeat.listed and repeat.joiner == ","
    assert [alt[0].text for alt in repeat.alternatives] == [  # type: ignore[union-attr]
        "PandaID=:PandaID", "jobStatus=:jobStatus", "modificationTime=:modificationTime",
    ]
    assert isinstance(tail, T.Literal) and tail.text == " "
    assert _text(census.call("JediCacheSpec", "bindUpdateChangesExpression",
                             "JediCacheSpec.bindUpdateChangesExpression")) == "main_key=:main_key,sub_key=:sub_key"  # fmt: skip


def test_an_update_of_every_column_names_each() -> None:
    """updateDataset's SET, DatasetSpec.bindUpdateExpression (M3 row 3): no loop is left to be read."""
    got = _Census().call("DatasetSpec", "bindUpdateExpression", "DatasetSpec.bindUpdateExpression")
    assert _text(got) == "vuid=:vuid,name=:name,status=:status"


def test_no_answer_where_the_census_cannot_be_sure() -> None:
    """R731: receivers whose answers differ, a receiver whose class overrides the method, a body the census has not
    read, and an argument that is no constant: each walked by the renderings as before."""
    census = _Census()
    # an instance that may be OtherJobSpec: its own _attributes
    assert census.call("job", "columnNames", "JobSpec.columnNames", runs=("JobSpec", "OtherJobSpec")) is None
    # an instance that may be OverridingSpec, whose columnNames is its own
    assert census.call("job", "columnNames", "JobSpec.columnNames", runs=("JobSpec", "OverridingSpec")) is None
    # OverridingSpec's own body is not one the census has read
    assert census.call("OverridingSpec", "columnNames", "OverridingSpec.columnNames") is None
    # useSeq given by a name
    named = E.Keyword("useSeq", E.Name("flag"))
    assert census.call("JobSpec", "bindValuesExpression", "JobSpec.bindValuesExpression", keywords=(named,)) is None
    # a receiver with no class known: no runs_as
    assert census.call("job", "bindUpdateChangesExpression", "JobSpec.bindUpdateChangesExpression") is None
    # the same receivers for both answers: one answer
    assert _text(census.call("job", "columnNames", "JobSpec.columnNames", runs=("JobSpec", "PickleJobSpec"))) == (
        "PandaID,jobStatus,modificationTime"
    )


def test_a_sequence_map_is_read_by_its_keys_only() -> None:
    """The check against the real methods (R729 1) found it: `_seqAttrMap` values are often f-strings over the schema,
    which literal_eval does not read, and the census had then read the map as empty, a sequence's place as a bind.
    Its keys are what the census needs; a map that is no dict display is not read: no answer."""
    census = _Census()
    seq = census.call("SchemaSeqSpec", "bindValuesExpression", "JobSpec.bindValuesExpression",
                      keywords=(_true("useSeq"),))  # fmt: skip
    assert _text(seq) == "VALUES({},:jobStatus,:modificationTime)"
    built = census.call("BuiltSeqSpec", "bindValuesExpression", "JobSpec.bindValuesExpression",
                        keywords=(_true("useSeq"),))  # fmt: skip
    assert built is None


def test_a_constant_stored_elsewhere_is_not_read() -> None:
    """R733 1: the census reads a class constant only where its class body binds it once and no store elsewhere can
    reach the class -- an instance store shadows the class constant for an instance call, a store through a receiver
    of no known class may be on any class."""
    census = _Census('''

class SelfStoringSpec(SpecBase):
    attributes = ("a", "b")

    def reset(self):
        self.attributes = ("z",)


class TwiceSpec(JobSpec):
    _attributes = ("a",)
    _attributes = ("b",)


class AugmentedSpec(JobSpec):
    _attributes = ("a",)
    _attributes += ("b",)
''')
    assert census.call("SelfStoringSpec", "columnNames", "SpecBase.columnNames") is None
    assert census.call("TwiceSpec", "columnNames", "JobSpec.columnNames") is None
    assert census.call("AugmentedSpec", "columnNames", "JobSpec.columnNames") is None
    # untouched classes still read
    assert _text(census.call("JobSpec", "columnNames", "JobSpec.columnNames")) == "PandaID,jobStatus,modificationTime"
    assert _text(census.call("RequestSpec", "columnNames", "SpecBase.columnNames")) == "request_id,dataset"
    # a store through a receiver whose class is not known (no types here) may reach any class: none is read
    unknown = _Census('''

def tamper(x):
    x._attributes = ()
''')
    assert unknown.call("JobSpec", "columnNames", "JobSpec.columnNames") is None
    assert _text(unknown.call("RequestSpec", "columnNames", "SpecBase.columnNames")) == "request_id,dataset"
    # setattr naming the constant counts the same
    named = _Census('''

def tamper(x):
    setattr(x, "attributes", ())
''')
    assert named.call("RequestSpec", "columnNames", "SpecBase.columnNames") is None


import pytest  # noqa: E402


@pytest.mark.parametrize(
    "store",
    [
        'x.__setattr__("attributes", ())',  # the name is the first argument (b4adca54 read the second)
        'object.__setattr__(x, "attributes", ())',
        'x._orig_setattr("attributes", ())',  # SpecBase's alias
        'x.__dict__["attributes"] = ()',
        "x.attributes, y = (), 1",
        "x.attributes += ()",
    ],
)
def test_every_store_form_naming_a_constant_blocks_it(store: str) -> None:
    """R736: the shared store-form reader (panda/stores.py) is the census's: each form naming `attributes` through a
    receiver of no known class reaches RequestSpec (whose list source it is), which then is not read."""
    census = _Census(f"""

def tamper(x, y):
    {store}
""")
    assert census.call("RequestSpec", "columnNames", "SpecBase.columnNames") is None


def test_super_and_context_stores_block_it_too() -> None:
    census = _Census('''

class Loud(SpecBase):
    attributes = ("a",)

    def reset(self):
        super().__setattr__("attributes", ())
''')
    assert census.call("Loud", "columnNames", "SpecBase.columnNames") is None
    for form in ("with open(p) as x.attributes:\n        pass", "for x.attributes in xs:\n        pass"):
        census = _Census(f"""

def tamper(x, p, xs):
    {form}
""")
        assert census.call("RequestSpec", "columnNames", "SpecBase.columnNames") is None, form


def test_the_census_keys_are_this_pythons_hashes_of_the_bodies() -> None:
    tree = ast.parse(_SOURCE)
    job = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "JobSpec")
    hashes = {f.name: CM.body_hash(f, "JobSpec") for f in job.body if isinstance(f, ast.FunctionDef)}
    assert hashes == {"columnNames": "3658c41e", "bindValuesExpression": "8a8a4a9d",
                      "bindUpdateChangesExpression": "bc7aa485"}  # fmt: skip


def test_the_order_is_the_one_handed_where_given() -> None:
    """R1711 3: a base clause's last name may be an alias of another class: the build hands core.bases' order."""
    tree = ast.parse("class One:\n    pass\n\n\nclass Two:\n    pass\n\n\nclass Kid(Two):\n    pass\n")
    keys = {node.name: DefKey(_M, node.name) for node in tree.body if isinstance(node, ast.ClassDef)}
    nodes = {keys[node.name]: node for node in tree.body if isinstance(node, ast.ClassDef)}

    def census(order: Any = None) -> CM.ColumnMethods:
        return CM.ColumnMethods(nodes.__getitem__, lambda _module: tree, keys, lambda _site: [], {_M: tree},
                                order=order)  # fmt: skip

    kid = keys["Kid"]
    assert census().mro(kid) == [kid, keys["Two"]]
    assert census(lambda cls: [cls, keys["One"]]).mro(kid) == [kid, keys["One"]]
    assert census(lambda _cls: None).mro(kid) is None  # not read there: not read here, never by the names
