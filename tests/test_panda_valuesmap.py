"""What a class's valuesMap carries, read by the column-method census (panda/columnmethods.py; M2 step 4 1b).

The fixture's valuesMap / __setattr__ / _orig_setattr bodies are PanDA's own, byte for byte (JobSpec, JediTaskSpec,
SpecBase), so their hashes are the census table's; the classes' constants are made up."""

from __future__ import annotations

import ast

from bamboo.codemap.core.keys import DefKey, Module
from bamboo.codemap.panda import columnmethods as CM
from tests.codemap_roots import FIXTURE

_JOB = '''
class JobSpec(object):
    _attributes = ("PandaID", "jobStatus", "attemptNr", "ddmErrorDiag", "jobParameters", "metadata")
    _seqAttrMap = {"PandaID": "ATLAS_PANDA.JOBSDEFINED4_PANDAID_SEQ.nextval"}
    _zeroAttrs = ("attemptNr",)
    _suppAttrs = ("jobParameters", "metadata")
    _limitLength = {"ddmErrorDiag": 250}

    # override __getattribute__ for SQL
    def __getattribute__(self, name: str) -> Any:
        ret = object.__getattribute__(self, name)
        if ret is None:
            return "NULL"
        return ret

    def __setattr__(self, name: str, value: Any) -> None:
        oldVal = getattr(self, name)
        object.__setattr__(self, name, value)
        newVal = getattr(self, name)
        if name == "jobStatus":
            if oldVal != newVal:
                self.stateChangeTime = naive_utcnow()
        # files keep their own PandaID, so a new one is pushed to them and recorded there as a
        # change. A file is expected to belong to one job only: after copy.copy(job), which
        # shares the Files list, replace Files before changing PandaID, or the original job's
        # files change too
        elif name == "PandaID":
            for file_spec in self.Files:
                file_spec.PandaID = value
        # collect changed attributes
        if oldVal != newVal and name not in self._suppAttrs:
            self._changedAttrs[name] = value

    def valuesMap(self, useSeq: bool = False, onlyChanged: bool = False) -> dict[str, Any]:
        ret = {}
        for attr in self._attributes:
            if useSeq and attr in self._seqAttrMap:
                continue
            if onlyChanged:
                if attr not in self._changedAttrs:
                    continue
            val = getattr(self, attr)
            if val == "NULL":
                if attr in self._zeroAttrs:
                    val = 0
                else:
                    val = None
            # jobParameters/metadata go to another table
            if attr in self._suppAttrs:
                val = None
            # truncate too long values
            if attr in self._limitLength:
                if val is not None:
                    val = val[: self._limitLength[attr]]
            ret[f":{attr}"] = val
        return ret

'''

_SOURCE = _JOB + _JOB.replace("class JobSpec(", "class BaseJobSpec(") + '''
class JediTaskSpec(object):
    attributes = ("jediTaskID", "status", "errorDialog")
    _seqAttrMap = {}
    _zeroAttrs = ()
    _limitLength = {"errorDialog": 510}
    _forceUpdateAttrs = ()

    def __setattr__(self, name: str, value: Any) -> None:
        oldVal = getattr(self, name)
        if name in self._limitLength and value is not None:
            # keep original dialog
            if name == "errorDialog":
                object.__setattr__(self, "origErrorDialog", value)
            value = value[: self._limitLength[name]]
        object.__setattr__(self, name, value)
        newVal = getattr(self, name)
        # collect changed attributes
        if oldVal != newVal or name in self._forceUpdateAttrs:
            self._changedAttrs[name] = value

    def valuesMap(self, useSeq: bool = False, onlyChanged: bool = False) -> dict[str, Any]:
        ret = {}
        for attr in self.attributes:
            # use sequence
            if useSeq and attr in self._seqAttrMap:
                continue
            # only changed attributes
            if onlyChanged:
                if attr not in self._changedAttrs:
                    continue
            val = getattr(self, attr)
            if val is None:
                if attr in self._zeroAttrs:
                    val = 0
                else:
                    val = None
            # truncate too long values
            if attr in self._limitLength:
                if val is not None:
                    val = val[: self._limitLength[attr]]
            ret[f":{attr}"] = val
        return ret


class SpecBase(object):
    _forceUpdateAttrs = ()

    def __setattr__(self, name: str, value: Any) -> None:
        oldVal = getattr(self, name)
        self._orig_setattr(name, value)
        newVal = getattr(self, name)
        # collect changed attributes
        if oldVal != newVal or name in self._forceUpdateAttrs:
            self._changedAttrs[name] = value

    def _orig_setattr(self, name: str, value: Any) -> None:
        """
        original setattr method
        """
        super().__setattr__(name, value)

    def valuesMap(self, useSeq: bool = False, onlyChanged: bool = False) -> dict[str, Any]:
        """
        return map of values
        """
        ret: dict[str, Any] = {}
        for attr in self.attributes:
            # use sequence
            if useSeq and attr in self._seqAttrMap:
                continue
            # only changed attributes
            if onlyChanged:
                if attr not in self._changedAttrs:
                    continue
            val = getattr(self, attr)
            if val is None:
                if attr in self._zeroAttrs:
                    val = 0
                else:
                    val = None
            ret[f":{attr}"] = val
        return ret


class RequestSpec(SpecBase):
    attributes = ("request_id", "status")
    _seqAttrMap = {}
    _zeroAttrs = ()


class OwnSetSpec(SpecBase):
    attributes = ("request_id", "status")
    _seqAttrMap = {}
    _zeroAttrs = ()

    def _orig_setattr(self, name: str, value: Any) -> None:
        super().__setattr__(name, str(value))


class OtherMapSpec(object):
    _attributes = ("a",)

    def valuesMap(self) -> dict[str, Any]:
        return {f":{attr}": str(getattr(self, attr)) for attr in self._attributes}


class DatasetSpec(object):
    _attributes = ("vuid", "MoverID", "status")
    _zeroAttrs = ("MoverID",)

    def __getattribute__(self, name: str) -> Any:
        ret = object.__getattribute__(self, name)
        if ret is None:
            return "NULL"
        return ret

    def valuesMap(self) -> dict[str, Any]:
        ret = {}
        for attr in self._attributes:
            val = getattr(self, attr)
            if val == "NULL":
                if attr in self._zeroAttrs:
                    val = 0
                else:
                    val = None
            ret[f":{attr}"] = val
        return ret


class PlainSpec(JobSpec):
    pass


class ConvertSpec(BaseJobSpec):
    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, str(value))


class ReadSpec(object):
    _attributes = ("a",)
    _seqAttrMap = {}
    _zeroAttrs = ()

    def __getattribute__(self, name: str) -> Any:
        return str(object.__getattribute__(self, name))

    def valuesMap(self, useSeq: bool = False, onlyChanged: bool = False) -> dict[str, Any]:
        ret = {}
        for attr in self._attributes:
            if useSeq and attr in self._seqAttrMap:
                continue
            if onlyChanged:
                if attr not in self._changedAttrs:
                    continue
            val = getattr(self, attr)
            if val is None:
                if attr in self._zeroAttrs:
                    val = 0
                else:
                    val = None
            ret[f":{attr}"] = val
        return ret
'''

_M = Module(FIXTURE, "pkg/vmap.py")


def _census() -> CM.ColumnMethods:
    tree = ast.parse(_SOURCE)
    defs: dict[DefKey, ast.AST] = {}
    classes = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            key = DefKey(_M, node.name)
            classes[node.name] = key
            defs[key] = node
            for one in node.body:
                if isinstance(one, ast.FunctionDef):
                    defs[DefKey(_M, f"{node.name}.{one.name}")] = one
    return CM.ColumnMethods(defs.__getitem__, lambda module: tree if module == _M else None, classes,
                            lambda site: [], trees={_M: tree})  # fmt: skip


def test_the_new_census_keys_are_this_pythons_hashes_of_the_bodies() -> None:
    tree = ast.parse(_SOURCE)
    found = {}
    named = ("JobSpec", "JediTaskSpec", "SpecBase")
    for cls in (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in named):
        for f in cls.body:
            if isinstance(f, ast.FunctionDef):
                found[(f.name, CM.body_hash(f, cls.name))] = cls.name
    assert set(found) == {("valuesMap", "97ae2821"), ("__setattr__", "a65687c2"), ("valuesMap", "b29374b2"),
                          ("__setattr__", "75ca6998"), ("valuesMap", "08596019"), ("__setattr__", "796d6257"),
                          ("_orig_setattr", "1fe4ca90"), ("__getattribute__", "b78e1142")}  # fmt: skip
    assert all(key in CM.KNOWN for key in found)


def test_a_known_values_map_is_read_with_the_classs_knobs() -> None:
    read = _census().values_map(DefKey(_M, "JobSpec"))
    assert read is not None
    assert read.columns == {"PandaID", "jobStatus", "attemptNr", "ddmErrorDiag", "jobParameters", "metadata"}
    assert read.seq == {"PandaID"} and read.skip_unchanged
    assert read.overridden == {"jobParameters", "metadata"} and read.zero == {"attemptNr"}
    assert read.limit == (("ddmErrorDiag", 250),) and read.transforms == (CM.NULL_SENTINEL, CM.TRUNCATE)
    assert read.params == ("useSeq", "onlyChanged") and dict(read.defaults) == {"useSeq": False, "onlyChanged": False}
    assert read.excluded == {"jobParameters", "metadata"} and read.stores_given and read.set_transforms == ()
    assert read.get_transforms == (CM.NONE_TO_NULL,) and read.gets_given
    # None read as "NULL" first (get-time), then the null sentinel's target per A, then the truncation (R825 / R835)
    assert read.value_of("attemptNr") == ("none-to-null", "null-sentinel:zero")
    assert read.value_of("jobStatus") == ("none-to-null", "null-sentinel:none")
    assert read.value_of("ddmErrorDiag") == ("none-to-null", "null-sentinel:none", "truncate:250")


def test_a_set_time_truncation_comes_first() -> None:
    """JediTaskSpec cuts _limitLength names at set time, then valuesMap cuts again: both, in order (R826)."""
    read = _census().values_map(DefKey(_M, "JediTaskSpec"))
    assert read is not None and read.stores_given and read.set_transforms == (CM.TRUNCATE,)
    assert read.value_of("errorDialog") == ("truncate:510", "truncate:510")
    assert read.value_of("status") == ()  # as stored


def test_a_set_attr_storing_through_a_known_helper_stores_as_given() -> None:
    census = _census()
    read = census.values_map(DefKey(_M, "RequestSpec"))
    assert read is not None and read.stores_given and read.excluded == frozenset()
    assert read.value_of("status") == ()
    other = census.values_map(DefKey(_M, "OwnSetSpec"))  # its _orig_setattr is another body: not known (R826)
    assert other is not None and not other.stores_given and other.excluded is None


def test_what_the_census_does_not_know_reads_as_not_known() -> None:
    census = _census()
    assert census.values_map(DefKey(_M, "OtherMapSpec")) is None  # a valuesMap body not in the table
    converted = census.values_map(DefKey(_M, "ConvertSpec"))  # a __setattr__ storing a changed value (R824 3)
    assert converted is not None and not converted.stores_given and converted.excluded is None
    # its base: an object of it may be a ConvertSpec, whose __setattr__ is another body -- not known (R835 2)
    assert census.values_map(DefKey(_M, "BaseJobSpec")) is None
    assert census.differs_below(DefKey(_M, "BaseJobSpec")) == [(DefKey(_M, "ConvertSpec"), "__setattr__")]
    assert census.differs_below(DefKey(_M, "JobSpec")) == []  # PlainSpec inherits every body
    reads = census.values_map(DefKey(_M, "ReadSpec"))  # a __getattribute__ not in the table (R835 1)
    assert reads is not None and not reads.gets_given
    inherited = census.values_map(DefKey(_M, "PlainSpec"))  # the base's bodies, resolved along the MRO
    assert inherited is not None and inherited.stores_given and inherited.excluded == {"jobParameters", "metadata"}


def test_datasetspec_shares_the_none_to_null_body() -> None:
    """DatasetSpec's __getattribute__ is JobSpec's / FileSpec's body (b78e1142): None read as "NULL" (R836 1); its
    valuesMap (a2060327) takes no flags and maps the sentinel."""
    read = _census().values_map(DefKey(_M, "DatasetSpec"))
    assert read is not None and read.get_transforms == (CM.NONE_TO_NULL,) and read.gets_given
    assert read.params == () and read.seq == frozenset() and not read.skip_unchanged
    assert read.value_of("MoverID") == ("none-to-null", "null-sentinel:zero")
    assert read.value_of("status") == ("none-to-null", "null-sentinel:none")
