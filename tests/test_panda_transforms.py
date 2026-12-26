"""R851 / R879: what a class does to a value on its way is said where a value reader reads it -- heldfrom's field end
(the made class's get-time kinds), an object SetFrom through its class's valuesMap (the flush's kinds, or why they
are not read), and a bind's closed list (the kinds applied to its constants, or the list opened)."""

from __future__ import annotations

import ast
from types import SimpleNamespace

from bamboo.codemap.core.keys import DefKey
from bamboo.codemap.core.models import KEYS_SCHEMA, SetFrom
from bamboo.codemap.panda import columnmethods as CM
from bamboo.codemap.panda import sqlwrites
from tests.test_codemap_lane2 import _packed_reader
from tests.test_panda_valuesmap import _M, _census


def test_a_flush_s_kinds_and_their_values():
    """The ppEventServiceJob shape: a JobSpec zero name stored None reaches the row as 0, a plain name as None."""
    census = _census()
    read = census.values_map(DefKey(_M, "JobSpec"))
    kinds, why = CM.flush_kinds(read, "attemptNr")
    assert (kinds, why) == (("none-to-null", "null-sentinel:zero"), None)
    assert CM.apply_kinds(None, kinds) == (0, True)
    plain, _why = CM.flush_kinds(read, "jobStatus")
    assert CM.apply_kinds(None, plain) == (None, True)
    assert CM.flush_kinds(None, "attemptNr") == ((), "no values-map read")
    assert CM.apply_kinds("x", ("rot13",)) == ("x", False)  # a kind not applied: not known


def _set_from(cls: str, attr: str) -> SetFrom:
    one = SetFrom(owner="pkg/m.py::write", statement=3, table="jobsdefined4", column=f"jobsdefined4.{attr.lower()}",
                  value="object", text=f"jobSpec.{attr}", new_row=None, only_changed=False)  # fmt: skip
    one._obj_class = cls
    return one


def test_an_object_set_from_says_its_flush_s_kinds_or_why_they_are_not_read():
    """R851 (ii) / R879: the kinds of the class's flush; a class not one census class, or one with a class below
    whose methods differ, says why; neither field where the value is as stored -- and the dump writes a field only
    where some."""
    census = _census()
    zero, plain = _set_from("JobSpec", "attemptNr"), _set_from("PlainSpec", "attemptNr")
    unknown, below = _set_from("NoSuchSpec", "attemptNr"), _set_from("BaseJobSpec", "attemptNr")
    counts = sqlwrites.with_set_transforms([zero, plain, unknown, below], census)
    assert zero.transforms == ["none-to-null", "null-sentinel:zero"] and zero.transforms_unknown == ""
    assert unknown.transforms == [] and unknown.transforms_unknown == "no values-map read"
    assert below.transforms_unknown == "a class below differs"
    assert counts["transformed"] >= 1
    dumped = zero.model_dump()
    assert dumped["transforms"] == ["none-to-null", "null-sentinel:zero"] and "transforms_unknown" not in dumped
    assert "transforms" not in unknown.model_dump() and unknown.model_dump()["transforms_unknown"]


def test_a_bind_s_list_takes_a_source_s_kinds_or_opens():
    """R851 (iii) / R854's near-miss: a held field of a zero name stored None reads "NULL" through the get-time kind
    (and a closed list carries it), never a closed {None}; a kind not applied opens the list."""
    held = SimpleNamespace(kind="constant", name="None", transforms=["none-to-null"])
    values, closed = sqlwrites._bound_values([SimpleNamespace(stops=[], sources=[held])])
    assert closed and [one.value for one in values] == ["NULL"]
    odd = SimpleNamespace(kind="constant", name="None", transforms=["rot13"])
    assert sqlwrites._bound_values([SimpleNamespace(stops=[], sources=[odd])])[1] is False
    untold = SimpleNamespace(stops=[], sources=[SimpleNamespace(kind="constant", name="1")], transforms_unknown="x")
    assert sqlwrites._bound_values([untold])[1] is False


_FIELDS = {
    "pandaserver/taskbuffer/JobSpec.py": """\
class JobSpec(object):
    _attributes = ("nEvents",)

    def __init__(self):
        for attr in self._attributes:
            object.__setattr__(self, attr, None)

    def __getattribute__(self, name):
        ret = object.__getattribute__(self, name)
        if ret is None:
            return "NULL"
        return ret


class Plain(object):
    _attributes = ("nEvents",)

    def __init__(self):
        for attr in self._attributes:
            object.__setattr__(self, attr, None)
""",
    "pandaserver/taskbuffer/use.py": """\
from pandaserver.taskbuffer.JobSpec import JobSpec, Plain


def stored():
    job = JobSpec()
    job.nEvents = None
    held = job.nEvents


def plain():
    obj = Plain()
    obj.nEvents = None
    held = obj.nEvents


def two_steps_untouched():
    job = JobSpec()
    inner = Plain()
    job.child = inner
    held = job.child.nEvents


def two_steps_stored():
    job = JobSpec()
    inner = Plain()
    inner.nEvents = None
    job.child = inner
    held = job.child.nEvents


def nested():
    class Inner(object):
        _attributes = ("nEvents",)

        def __init__(self):
            for attr in self._attributes:
                object.__setattr__(self, attr, None)

        def __getattribute__(self, name):
            ret = object.__getattribute__(self, name)
            if ret is None:
                return "NULL"
            return ret

    obj = Inner()
    obj.nEvents = None
    held = obj.nEvents
""",
}


class _Census:
    def __init__(self, known: bool = True) -> None:
        self.known = known

    def getattribute(self, cls: DefKey):
        if cls.qualname in ("JobSpec", "nested.<locals>.Inner"):
            return (("none-to-null",), True) if self.known else ((), False)
        return (), True


def _read(tmp_path, census) -> dict[str, set]:
    reader, _calls, trees, stack = _packed_reader(tmp_path, _FIELDS)
    reader.columns = census
    said: dict[str, set] = {}
    try:
        rel = "pandaserver/taskbuffer/use.py"
        for func in (one for one in trees[rel].body if isinstance(one, ast.FunctionDef)):
            statement = next(one for one in ast.walk(func) if isinstance(one, ast.Assign)
                             and isinstance(one.targets[0], ast.Name) and one.targets[0].id == "held")  # fmt: skip
            said[func.name] = {(one.kind, one.name, one.transforms, one.transforms_unknown)
                               for one in reader.read(statement.value, statement, rel, func)}  # fmt: skip
        said["ends"] = set(reader.field_ends)
    finally:
        for one in reversed(stack):
            one.__exit__(None, None, None)
    return said


def test_a_field_end_through_a_class_s_get_time_kind_carries_it(tmp_path):
    """R851 (i): JobSpec's __getattribute__ reads None as "NULL", so the stored None's end carries ["none-to-null"];
    a plain class's does not; a class whose __getattribute__ is not known gives the end taken its reason (R897)."""
    said = _read(tmp_path / "known", _Census())
    assert ("constant", "None", ("none-to-null",), "") in said["stored"]
    assert ("constant", "None", (), "") in said["plain"]
    # R887 1: with a step after JobSpec's field, its kind acts on the intermediate object, not on the end read
    assert all(kinds == () for _kind, _name, kinds, _why in said["two_steps_untouched"] | said["two_steps_stored"])
    # R887 2: a class nested in a function resolves by its node's key (f.<locals>.C), its kind given
    assert ("constant", "None", ("none-to-null",), "") in said["nested"]
    # R897: one rule -- the kinds given, or why they are not read; the end is taken either way
    unknown = _read(tmp_path / "unknown", _Census(known=False))
    assert unknown["stored"] == {("constant", "None", (), "__getattribute__ not known")}
    assert "a get-time transform not read: __getattribute__ not known" in unknown["ends"]


def test_the_dump_s_records_name_their_schema_version():
    """R881 / R888: the version a build stamps in the fragment's own stamp (and the driver as built_from.keys_schema),
    which a reader checks; a fragment without one writes none, and reads back as empty -- never as the current one."""
    from bamboo.codemap.core.models import MapFragment

    # The version life_of's build records' commit names (moves, move_strays, archive; R898: a version is final only
    # at its commit; 0.45.24 was the key premises', 0.45.23 the fill record's, 0.45.22 the SQL queue tie's, 0.45.21
    # instance-stores-seen's, 0.45.18 the arms', 0.45.15 line_names', 0.45.14 step 6's spec with the keys unmoved,
    # 0.45.13 the line form's, 0.45.12 the persisted_by wiring's, 0.45.11 the bulk tie's, 0.45.10 the hand-ins',
    # 0.45.9 the dated MCP premise's, 0.45.8 R851's, 0.45.7 never committed).
    assert KEYS_SCHEMA == "0.45.53"
    stamped = MapFragment(map_id="m", derived_from="v", keys_schema=KEYS_SCHEMA)
    assert stamped.model_dump()["keys_schema"] == "0.45.53"
    bare = MapFragment(map_id="m", derived_from="v")
    assert "keys_schema" not in bare.model_dump() and MapFragment.model_validate(bare.model_dump()).keys_schema == ""


_OPERANDS = {
    "pandaserver/taskbuffer/count.py": """\
def counted(items):
    n = 0
    for item in items:
        n += 1
    held = n


def stepped():
    held = "abc"[0]


def plain():
    held = 0
""",
}


def test_a_bind_s_constant_through_an_operation_or_a_step_opens_its_list(tmp_path):
    """R891: a constant that went through an operation or took a step is an operand or a part, not the bind's value:
    ``n = 0 ... n += 1`` (updateUnmergedDatasets' :nFiles) gives the constants 0 and 1, the value a count -- the list
    opens, never a closed {0, 1}; ``"abc"[0]`` opens too; a constant taken whole still closes."""
    from bamboo.codemap.panda.heldfrom import _said

    reader, _calls, trees, stack = _packed_reader(tmp_path, _OPERANDS)
    said: dict[str, tuple] = {}
    try:
        rel = "pandaserver/taskbuffer/count.py"
        for func in (one for one in trees[rel].body if isinstance(one, ast.FunctionDef)):
            statement = next(one for one in ast.walk(func) if isinstance(one, ast.Assign)
                             and isinstance(one.targets[0], ast.Name) and one.targets[0].id == "held")  # fmt: skip
            sources, stops = _said(reader.read(statement.value, statement, rel, func))
            said[func.name] = (sources, sqlwrites._bound_values([SimpleNamespace(stops=stops, sources=sources)]))
    finally:
        for one in reversed(stack):
            one.__exit__(None, None, None)
    sources, (values, closed) = said["counted"]
    assert {one.name for one in sources if one.kind == "constant"} == {"0", "1"}
    assert any(one.through for one in sources if one.name == "1") and closed is False
    assert said["stepped"][1][1] is False
    assert said["plain"][1] == ([sqlwrites._typed("0")], True)
    # the unit shapes: a constant with a call or an operation on its way, or a step, opens; one taken whole closes
    through = SimpleNamespace(kind="constant", name="1", through=[SimpleNamespace(call="+")], steps=[])
    stepped = SimpleNamespace(kind="constant", name="'abc'", through=[], steps=["[0]"])
    whole = SimpleNamespace(kind="constant", name="1", through=[], steps=[])
    assert sqlwrites._bound_values([SimpleNamespace(stops=[], sources=[through])])[1] is False
    assert sqlwrites._bound_values([SimpleNamespace(stops=[], sources=[stepped])])[1] is False
    assert sqlwrites._bound_values([SimpleNamespace(stops=[], sources=[whole])])[1] is True


def test_fragments_merge_only_under_one_keys_schema():
    """R893: ``extend`` keeps the stamp parts, keys_schema among them, and refuses records of two versions -- two
    stamps that differ, or a stamp and none (a build before it); two empty stamps merge as before."""
    import pytest

    from bamboo.codemap.core.models import MapFragment

    one = MapFragment(map_id="m", derived_from="v", keys_schema="0.45.8")
    one.extend(MapFragment(map_id="n", derived_from="w", keys_schema="0.45.8"))
    assert one.keys_schema == "0.45.8" and one.map_id == "m"
    for other in ("0.45.7", ""):
        with pytest.raises(ValueError, match="do not merge"):
            one.extend(MapFragment(map_id="n", derived_from="w", keys_schema=other))
    with pytest.raises(ValueError, match="do not merge"):
        MapFragment(map_id="m", derived_from="v").extend(one)
    MapFragment(map_id="m", derived_from="v").extend(MapFragment(map_id="n", derived_from="w"))


_CARRIED_SPEC = """\
class JediFileSpec(object):
    _attributes = ("jediTaskID", "fileID", "lfn")

    def __init__(self):
        for attr in self._attributes:
            object.__setattr__(self, attr, None)

    def __getattribute__(self, name):
        ret = object.__getattribute__(self, name)
        if ret is None:
            return "NULL"
        return ret

    def pack(self, values):
        for i in range(len(self._attributes)):
            attr = self._attributes[i]
            val = values[i]
            object.__setattr__(self, attr, val)

    @classmethod
    def columnNames(cls, skipDefaultAttr=False):
        ret = ""
        for attr in cls._attributes:
            if ret != "":
                ret += ","
            ret += attr
        return ret
"""
_CARRIED_PROXY = """\
from pandaserver.taskbuffer.JediFileSpec import JediFileSpec

comment = " /* x */"


class TaskStandaloneModule:
    def reset(self, fileID):
        sqlF = f"SELECT {JediFileSpec.columnNames()} FROM ATLAS_PANDA.JEDI_Dataset_Contents WHERE fileID=:fileID "
        varMap = {}
        varMap[":fileID"] = fileID
        self.cur.execute(sqlF + comment, varMap)
        res = self.cur.fetchone()
        spec = None
        if res is not None:
            spec = JediFileSpec()
            spec.pack(res)
        if spec is not None:
            held = spec.lfn

    def plain(self, fileID):
        sqlF = f"SELECT {JediFileSpec.columnNames()} FROM ATLAS_PANDA.JEDI_Dataset_Contents WHERE fileID=:fileID "
        varMap = {}
        varMap[":fileID"] = fileID
        self.cur.execute(sqlF + comment, varMap)
        res = self.cur.fetchone()
        spec = JediFileSpec()
        spec.pack(res)
        held = spec.lfn

    def site_stored(self, spec, fileID):
        # setSiteForEsMerge's shape (3382 - 3387): a row's value stored on a parameter's field, read back
        sqlF = "SELECT lfn, fileID FROM ATLAS_PANDA.JEDI_Dataset_Contents WHERE fileID=:fileID "
        varMap = {}
        varMap[":fileID"] = fileID
        self.cur.execute(sqlF + comment, varMap)
        res = self.cur.fetchall()
        for lfn, fid in res:
            spec.lfn = lfn
            held = spec.lfn
"""


class _JediCensus:
    def __init__(self, known: bool = True) -> None:
        self.known = known

    def getattribute(self, cls: DefKey):
        if cls.qualname != "JediFileSpec":
            return (), True
        return (("none-to-null",), True) if self.known else ((), False)


def _carried(tmp_path, census) -> dict[str, set]:
    from tests.test_codemap_lane2 import _PACKED_PROXY, _PACKED_SPEC

    sources = {_PACKED_SPEC: _CARRIED_SPEC, _PACKED_PROXY: _CARRIED_PROXY}
    reader, _calls, trees, stack = _packed_reader(tmp_path, sources)
    reader.columns = census
    said: dict[str, set] = {}
    try:
        cls = next(one for one in trees[_PACKED_PROXY].body if isinstance(one, ast.ClassDef))
        funcs = {one.name: one for one in cls.body if isinstance(one, ast.FunctionDef)}
        for name, func in funcs.items():
            statement = next(one for one in ast.walk(func) if isinstance(one, ast.Assign)
                             and isinstance(one.targets[0], ast.Name) and one.targets[0].id == "held")  # fmt: skip
            ways = reader.read(statement.value, statement, _PACKED_PROXY, func)
            said[name] = {(one.kind, one.line, one.column, one.transforms, one.transforms_unknown) for one in ways}
        said["ends"] = set(reader.field_ends)
    finally:
        for one in reversed(stack):
            one.__exit__(None, None, None)
    return said


def test_a_field_the_carry_reads_off_a_packed_object_takes_its_class_s_kinds_or_says_why_not(tmp_path):
    """R896 / R897: ``spec.pack(res)`` then ``spec.lfn``, which the carry reads as the rows' column, reads it through
    the made class's __getattribute__ -- the rows get its kinds (one binding: the carry's alone; two: the form's way
    and the carry's, both).  Where they are not read -- a body not in the table, X a parameter -- the rows stay, with
    the reason, and a bind list fed by one opens."""
    said = _carried(tmp_path / "known", _JediCensus())
    column = "jedi_dataset_contents.lfn"
    assert {(kind, kinds, why) for kind, _line, col, kinds, why in said["plain"] if col == column} == {
        ("rows", ("none-to-null",), "")
    }
    assert {kinds for _kind, _line, _col, kinds, _why in said["reset"]} == {("none-to-null",)}
    assert len(said["reset"]) == 2  # the form's (the fill's line) and the carry's (the read's line)
    assert "a carried field read through a get-time transform" in said["ends"]
    # X a parameter (the pins' setSiteForEsMerge shape): the carry's rows stay, with the reason
    assert {(kind, col, kinds, why) for kind, _line, col, kinds, why in said["site_stored"]} == {
        ("rows", column, (), "the object's class not read: parameter")
    }
    unknown = _carried(tmp_path / "unknown", _JediCensus(known=False))
    assert {(kinds, why) for _kind, _line, _col, kinds, why in unknown["plain"]} == {((), "__getattribute__ not known")}
    assert "a carried field's get-time transform not read: __getattribute__ not known" in unknown["ends"]
    # a constant source whose kinds are not read opens the bind's list; one read and none keeps it closed
    told = SimpleNamespace(kind="constant", name="None", through=[], steps=[], transforms_unknown="x")
    assert sqlwrites._bound_values([SimpleNamespace(stops=[], sources=[told])])[1] is False
    none = SimpleNamespace(kind="constant", name="None", through=[], steps=[], transforms_unknown="")
    assert sqlwrites._bound_values([SimpleNamespace(stops=[], sources=[none])])[1] is True
