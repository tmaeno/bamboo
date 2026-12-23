"""core.classes: the class of a value where a statement reads a name (spec 11.3 v0.45.17; design_classof d2, the
auditor's R1193 / R1217 / R1220): the positive list over the reaching bindings, a class name through the module's own
top-level bindings, C and its subclasses, read_changes' binds and hooks, and every reason."""

import ast
from pathlib import Path
from typing import Optional

import pytest

from bamboo.codemap.core import callsites as CS
from bamboo.codemap.core import classes as K
from bamboo.codemap.core import closing
from bamboo.codemap.core import expr as E
from bamboo.codemap.core.census import ASSUMED
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.flowview import FlowView, read_pin
from bamboo.codemap.core.keys import ClassBody, DefKey, SiteKey

DISTRIBUTIONS = [{"system": "panda", "distribution": "panda-server", "packages": ["pkg"]}]

SPEC = '''class TaskSpec:
    __slots__ = ("jediTaskID", "status")


class JobSpec:
    def __getattribute__(self, name):
        ret = object.__getattribute__(self, name)
        if ret is None:
            return "NULL"
        return ret


class SubJob(JobSpec):
    PandaID = property(lambda self: 1)


class OddSpec:
    def __getattribute__(self, name):
        return object.__getattribute__(self, name)


class NewSpec:
    def __new__(cls):
        return object.__new__(cls)


class NewSub(NewSpec):
    pass


class MetaSpec(metaclass=type):
    pass


class PropSpec:
    jediTaskID = property(lambda self: 1)
    status = "x"


class DefSpec:
    def jediTaskID(self):
        return 1
'''

USE = '''from typing import Any, List, Optional, Union

import pkg.spec
import pkg.spec as S
from pkg import TaskSpec as InitSpec
from pkg import spec
from pkg.chain2 import TaskSpec as Far
from pkg.chain3 import TaskSpec as Near
from pkg.other import OtherSpec
from pkg.spec import DefSpec, JobSpec, MetaSpec, NewSpec, NewSub, OddSpec, PropSpec, TaskSpec
from somelib import FarSpec

from .spec import TaskSpec as RelSpec

Alias = TaskSpec
try:
    from pkg.spec import TaskSpec as Either
except ImportError:
    from pkg.other import OtherSpec as Either


def plain(t: TaskSpec):
    return t.jediTaskID


def quoted(t: "TaskSpec"):
    return t.jediTaskID


def optional(t: Optional[TaskSpec]):
    return t.jediTaskID


def union(t: Union[TaskSpec, None]):
    return t.jediTaskID


def piped(t: TaskSpec | None):
    return t.jediTaskID


def dotted(t: pkg.spec.TaskSpec):
    return t.jediTaskID


def aliased_module(t: S.TaskSpec):
    return t.jediTaskID


def from_module(t: spec.TaskSpec):
    return t.jediTaskID


def relative(t: RelSpec):
    return t.jediTaskID


def from_init(t: InitSpec):
    return t.jediTaskID


def three_hops(t: Near):
    return t.jediTaskID


def four_hops(t: Far):
    return t.jediTaskID


def outside(t: FarSpec):
    return t.jediTaskID


def assigned(t: Alias):
    return t.jediTaskID


def either(t: Either):
    return t.jediTaskID


def anything(t: Any):
    return t.jediTaskID


def listed(t: List[TaskSpec]):
    return t.jediTaskID


def unannotated(t):
    return t.jediTaskID


def ignored(t: TaskSpec):  # type: ignore[no-untyped-def]
    return t.jediTaskID


def outer():
    from somelib import TaskSpec

    def inner(t: TaskSpec):
        return t.jediTaskID

    return inner


def job(j: JobSpec):
    return j.PandaID


def odd(o: OddSpec):
    return o.jediTaskID


def made():
    x = TaskSpec()
    return x.jediTaskID


def made_new():
    x = NewSpec()
    return x.jediTaskID


def made_new_sub():
    x = NewSub()
    return x.jediTaskID


def made_meta():
    x = MetaSpec()
    return x.jediTaskID


def make_task() -> TaskSpec:
    return TaskSpec()


def call_bound():
    x = make_task()
    return x.jediTaskID


def call_open():
    x = make_task()
    return x.jediTaskID


def same_class(flag):
    if flag:
        x = TaskSpec()
    else:
        x = TaskSpec()
    return x.jediTaskID


def two_classes(flag):
    if flag:
        x = TaskSpec()
    else:
        x = OtherSpec()
    return x.jediTaskID


def looped(items):
    for x in items:
        return x.jediTaskID


class Holder:
    def method(self):
        return self.jediTaskID

    @classmethod
    def maker(cls):
        return cls.jediTaskID

    @staticmethod
    def static(t: TaskSpec):
        return t.jediTaskID


def prop(p: PropSpec):
    return p.jediTaskID


def defined(d: DefSpec):
    return d.jediTaskID


class Shadow:
    TaskSpec = int

    def method(self, t: TaskSpec):
        return t.jediTaskID
'''

OUTSIDE_USER = '''from somelib import TaskSpec


def f(t: TaskSpec):
    return t.jediTaskID
'''

FILES = {
    "pkg/__init__.py": "from pkg.spec import TaskSpec as TaskSpec\n",
    "pkg/spec.py": SPEC,
    "pkg/other.py": "class OtherSpec:\n    pass\n",
    "pkg/chain1.py": "from pkg.chain2 import TaskSpec\n",
    "pkg/chain2.py": "from pkg.chain3 import TaskSpec\n",
    "pkg/chain3.py": "from pkg.chain4 import TaskSpec\n",
    "pkg/chain4.py": "from pkg.spec import TaskSpec\n",
    "pkg/use.py": USE,
    "pkg/outside_user.py": OUTSIDE_USER,
}


@pytest.fixture()
def pin(tmp_path: Path) -> Path:
    root = tmp_path / "pin"
    for name, text in FILES.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return root


class Pin:
    def __init__(self, root: Path, sites: tuple = ()) -> None:
        self.index = read_pin(root, DISTRIBUTIONS)
        self.view = FlowView(self.index)
        self.classes = K.ClassIndex(self.index, self.view, root, sites)

    def key(self, path: str, qualname: str) -> DefKey:
        return next(key for key in self.index.records if key.module.path == path and key.qualname == qualname)

    def read(self, qualname: str, path: str = "pkg/use.py") -> E.Name:
        """The name of the last attribute read in *qualname*'s body, as the views build it (with its bindings)."""
        node = self.view.node_of(self.key(path, qualname))
        body = getattr(node, "body", [])  # not the annotations: `S.TaskSpec` is a read too
        reads = [one for statement in body for one in ast.walk(statement)
                 if isinstance(one, ast.Attribute) and isinstance(one.value, ast.Name)]  # fmt: skip
        module = self.key(path, qualname).module
        got = self.view.expr_of(span_of(module, reads[-1]))
        assert isinstance(got, E.Attribute) and isinstance(got.value, E.Name)
        return got.value

    def of(self, qualname: str, path: str = "pkg/use.py") -> K.ClassResult:
        return self.classes.of(self.read(qualname, path))


@pytest.fixture()
def p(pin: Path) -> Pin:
    return Pin(pin)


def _named(answer: K.ClassResult) -> str:
    assert isinstance(answer, K.ClassAnswer), answer
    return answer.named.qualname


@pytest.mark.parametrize("qualname", ["plain", "quoted", "optional", "union", "piped", "dotted", "aliased_module",
                                      "from_module", "relative", "from_init", "three_hops", "Holder.static"])  # fmt: skip
def test_an_annotated_parameter_names_its_class(p: Pin, qualname: str) -> None:
    got = p.of(qualname)
    assert _named(got) == "TaskSpec"
    assert isinstance(got, K.ClassAnswer) and got.named.module.path == "pkg/spec.py"
    assert got.premises == ((K.ANNOTATION_HOLDS, ASSUMED), (K.SUBCLASSES_IN_CORPUS, ASSUMED))


@pytest.mark.parametrize(
    ("qualname", "reason"),
    [
        ("four_hops", K.NO_CORPUS_CLASS),  # past REEXPORT_HOPS (R1220 1)
        ("outside", K.NO_CORPUS_CLASS),  # imported from outside the corpus
        ("assigned", K.NO_CORPUS_CLASS),  # Alias = TaskSpec: an assignment, not on the list
        ("either", K.AMBIGUOUS_CLASS),  # two top-level bindings, two classes
        ("anything", K.ANNOTATION_ANY),
        ("listed", K.NOT_ON_LIST),
        ("unannotated", K.NOT_ON_LIST),
        ("ignored", K.TYPE_IGNORE),
        ("outer.<locals>.inner", K.NOT_ON_LIST),  # the enclosing function binds the name (R1220 2)
        ("made_new", K.CUSTOM_NEW),
        ("made_new_sub", K.CUSTOM_NEW),  # a corpus base defines __new__
        ("made_meta", K.CUSTOM_NEW),
        ("call_open", K.OPEN_CALL),  # no call site handed in for it
        ("two_classes", K.SEVERAL_FORMS),
        ("looped", K.NOT_ON_LIST),
        ("Holder.maker", K.NOT_ON_LIST),  # a classmethod's first parameter is a class object
        ("Shadow.method", K.NOT_ON_LIST),  # the class body binds the annotation's name (R1223 2)
    ],
)
def test_every_reason(p: Pin, qualname: str, reason: str) -> None:
    got = p.of(qualname)
    assert isinstance(got, K.NotAClass) and got.reason == reason, got


def test_a_same_named_class_imported_from_outside_is_no_corpus_class(p: Pin) -> None:
    """R1217 1: `from somelib import TaskSpec` while the corpus has a TaskSpec -- never the corpus one."""
    got = p.of("f", path="pkg/outside_user.py")
    assert isinstance(got, K.NotAClass) and got.reason == K.NO_CORPUS_CLASS


def test_self_construction_and_same_class_bindings(p: Pin) -> None:
    got = p.of("Holder.method")
    assert _named(got) == "Holder" and isinstance(got, K.ClassAnswer)
    assert got.premises == ((K.SELF_IS_ITS_CLASS, ASSUMED), (K.SUBCLASSES_IN_CORPUS, ASSUMED))
    made = p.of("made")
    assert _named(made) == "TaskSpec" and isinstance(made, K.ClassAnswer)
    assert made.premises == ((K.SUBCLASSES_IN_CORPUS, ASSUMED),)
    assert _named(p.of("same_class")) == "TaskSpec"


def test_a_call_bound_local_on_a_complete_call_site(pin: Path) -> None:
    plain = Pin(pin)
    function = plain.key("pkg/use.py", "call_bound")
    call = next(one for one in ast.walk(plain.view.node_of(function)) if isinstance(one, ast.Call))
    target = CS.Target(plain.key("pkg/use.py", "make_task"))
    site = CS.CallSite(SiteKey(span_of(function.module, call), "call"), function, (CS.Outcome(targets=(target,)),))
    got = Pin(pin, (site,)).of("call_bound")
    assert _named(got) == "TaskSpec" and isinstance(got, K.ClassAnswer)
    assert got.premises == ((K.ANNOTATION_HOLDS, ASSUMED), (K.SUBCLASSES_IN_CORPUS, ASSUMED))
    assert got.via == (f"pkg/use.py:{call.lineno}:{call.col_offset}",)
    opened = CS.CallSite(site.site, function, (CS.Outcome(open=closing.OPEN_REASONS[0]),))
    still = Pin(pin, (opened,)).of("call_bound")
    assert isinstance(still, K.NotAClass) and still.reason == K.OPEN_CALL


@pytest.mark.parametrize(("returns", "bound", "named"), [
    ("tuple[bool, TaskSpec]", "ok, t", "TaskSpec"), ("tuple[bool, TaskSpec | None]", "ok, t", "TaskSpec"),
    ("Tuple[TaskSpec, Any]", "t, ok", "TaskSpec"), ("'tuple[bool, TaskSpec]'", "ok, t", "TaskSpec"),
    ("tuple[bool, TaskSpec] | None", "ok, t", "TaskSpec"), ("Optional[tuple[bool, TaskSpec]]", "ok, t", "TaskSpec"),
    ("tuple[bool, TaskSpec]", "[ok, t]", "TaskSpec"),
    ("tuple[TaskSpec, bool]", "ok, t", None),  # bool: a builtin's name is no corpus class
    ("tuple[bool, TaskSpec]", "ok, u, t", None),  # past its parts: the unpacking raises
    ("tuple[bool, TaskSpec]", "ok, *t", None), ("tuple[bool, TaskSpec]", "*ok, t", None),
    ("tuple[bool, tuple[TaskSpec, bool]]", "ok, (t, u)", None),  # one level alone
    ("tuple[TaskSpec, ...]", "ok, t", None), ("tuple[TaskSpec, ...]", "t, ok", None),
    ("tuple[TaskSpec, *Ts]", "t, ok", None), ("tuple[bool, *Ts]", "ok, t", None), ("list[TaskSpec]", "ok, t", None),
    ("TaskSpec", "ok, t", None), ("Any", "ok, t", None), ("'tuple['", "ok, t", None), ("tuple", "ok, t", None),
    ("tuple[bool, TaskSpec] | tuple[TaskSpec, TaskSpec]", "ok, t", None),
    ("tuple[bool, TaskSpec] | Any", "ok, t", None),
])  # fmt: skip
def test_a_local_unpacked_from_a_call_has_the_class_of_its_place(tmp_path: Path, returns: str, bound: str,
                                                                 named: Optional[str]) -> None:  # fmt: skip
    """``tmpStat, taskSpec = ..getTaskWithID_JEDI(..)``: every target returns ``tuple[bool, JediTaskSpec | None]``."""
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("")
    (tmp_path / "pkg" / "m.py").write_text(
        "from typing import Any, Optional, Tuple\n\n\nclass TaskSpec:\n    pass\n\n\n"
        f"def make() -> {returns}:\n    pass\n\n\ndef asks():\n    {bound} = make()\n    return t.x\n")  # fmt: skip
    plain = Pin(tmp_path)
    function = plain.key("pkg/m.py", "asks")
    call = next(one for one in ast.walk(plain.view.node_of(function)) if isinstance(one, ast.Call))
    target = CS.Target(plain.key("pkg/m.py", "make"))
    site = CS.CallSite(SiteKey(span_of(function.module, call), "call"), function, (CS.Outcome(targets=(target,)),))
    got = Pin(tmp_path, (site,)).of("asks", "pkg/m.py")
    if named is None:
        assert isinstance(got, K.NotAClass)
        return
    assert _named(got) == named and isinstance(got, K.ClassAnswer)
    assert got.premises == ((K.ANNOTATION_HOLDS, ASSUMED), (K.SUBCLASSES_IN_CORPUS, ASSUMED))
    assert got.via == (f"pkg/m.py:{call.lineno}:{call.col_offset}",)
    # without a complete call site, or with a target that says nothing, none
    assert isinstance(Pin(tmp_path).of("asks", "pkg/m.py"), K.NotAClass)
    both = CS.CallSite(site.site, function, (CS.Outcome(targets=(target, CS.Target(function))),))
    assert isinstance(Pin(tmp_path, (both,)).of("asks", "pkg/m.py"), K.NotAClass)


@pytest.mark.parametrize("body", ["for ok, t in make():\n        return t.x",
                                  "pair = make()\n    ok, t = pair\n    return t.x"])  # fmt: skip
def test_a_part_of_an_element_or_of_a_name_is_no_part_of_what_the_call_returns(tmp_path: Path, body: str) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("")
    made = "class TaskSpec:\n    pass\n\n\ndef make() -> tuple[bool, TaskSpec]:\n    pass\n\n\n"
    (tmp_path / "pkg" / "m.py").write_text(f"{made}def asks():\n    {body}\n")
    plain = Pin(tmp_path)
    function = plain.key("pkg/m.py", "asks")
    call = next(one for one in ast.walk(plain.view.node_of(function)) if isinstance(one, ast.Call))
    target = CS.Target(plain.key("pkg/m.py", "make"))
    site = CS.CallSite(SiteKey(span_of(function.module, call), "call"), function, (CS.Outcome(targets=(target,)),))
    got = Pin(tmp_path, (site,)).of("asks", "pkg/m.py")
    assert isinstance(got, K.NotAClass) and got.reason == K.NOT_ON_LIST  # it is no call that is left open


def test_subclasses_and_read_changes(p: Pin) -> None:
    got = p.of("job")
    assert isinstance(got, K.ClassAnswer)
    assert {key.qualname for key in got.classes} == {"JobSpec", "SubJob"}
    changes = p.classes.read_changes(got, "PandaID")
    assert [(one.cls.qualname, one.kind, one.form) for one in changes] == [
        ("SubJob", K.BINDS, ""),  # a subclass giving PandaID another meaning
        ("JobSpec", K.HOOK, K.NONE_AS_NULL),  # the pinned spec classes' exact body
    ]
    odd = p.of("odd")
    assert isinstance(odd, K.ClassAnswer)
    assert [(one.kind, one.form) for one in p.classes.read_changes(odd, "jediTaskID")] == [(K.HOOK, K.UNREAD)]
    plain = p.of("plain")
    assert isinstance(plain, K.ClassAnswer) and p.classes.read_changes(plain, "jediTaskID") == ()


def test_the_named_class_binding_the_attribute_otherwise_than_plainly(p: Pin) -> None:
    """R1223 1: a property or a def on the named class itself makes the read a computed value; a constant does not."""
    prop = p.of("prop")
    assert isinstance(prop, K.ClassAnswer)
    assert [(one.cls.qualname, one.kind) for one in p.classes.read_changes(prop, "jediTaskID")] == [("PropSpec", K.BINDS)]
    assert p.classes.read_changes(prop, "status") == ()
    defined = p.of("defined")
    assert isinstance(defined, K.ClassAnswer)
    assert [(one.cls.qualname, one.kind) for one in p.classes.read_changes(defined, "jediTaskID")] == [
        ("DefSpec", K.BINDS)]  # fmt: skip


def test_a_hook_on_a_base_is_found_through_the_line(p: Pin) -> None:
    sub = p.key("pkg/spec.py", "SubJob")
    answer = K.ClassAnswer(frozenset({sub}), sub, ((K.SUBCLASSES_IN_CORPUS, ASSUMED),))
    assert [(one.cls.qualname, one.kind, one.form) for one in p.classes.read_changes(answer, "status")] == [
        ("JobSpec", K.HOOK, K.NONE_AS_NULL)]  # fmt: skip


def test_classes_are_named_by_their_defkey(p: Pin) -> None:
    """ClassAnswer names classes by DefKey (not ClassBody): the reader joins rows_of by the class's name."""
    got = p.of("plain")
    assert isinstance(got, K.ClassAnswer) and not isinstance(got.named, ClassBody)


def test_closed_reasons() -> None:
    with pytest.raises(ValueError):
        K.NotAClass("unknown")
    assert set(K.PREMISE_TEXTS) == {"annotation-holds", "self-is-its-class", "subclasses-in-corpus"}


def test_readers_import_it_from_the_views() -> None:
    from bamboo.codemap.core import census, frames
    from bamboo.codemap.core import view as core_view
    from bamboo.codemap.panda import view as panda_view

    for name in ("ClassIndex", "ClassAnswer", "NotAClass", "ReadChange"):
        assert getattr(panda_view, name) is getattr(core_view, name) is getattr(K, name)
    for name in ("AMBIGUOUS", "DETAILS", "LIBRARY", "NO_SOURCE", "OTHER", "OTHER_VERSION", "UNREAD_IN_PACKAGE"):
        assert getattr(panda_view, "FRAME_" + name) is getattr(core_view, "FRAME_" + name) is getattr(frames, name)
    for name in ("HOLDS", "BROKEN", "ASSUMED", "VERDICTS"):
        assert getattr(panda_view, "CENSUS_" + name) is getattr(core_view, "CENSUS_" + name) is getattr(census, name)
    assert not hasattr(panda_view, "OTHER") and not hasattr(panda_view, "HOLDS")  # prefixed only (R1223 3)
    for name in ("BINDS", "HOOK", "NONE_AS_NULL", "UNREAD", "NOT_ON_LIST", "NO_CORPUS_CLASS", "AMBIGUOUS_CLASS",
                 "SEVERAL_FORMS", "ANNOTATION_ANY", "TYPE_IGNORE", "CUSTOM_NEW", "OPEN_CALL", "REASONS"):  # R1235 2
        assert getattr(panda_view, "CLASS_" + name) is getattr(core_view, "CLASS_" + name) is getattr(K, name)
    assert set(K.REASONS) == {getattr(panda_view, "CLASS_" + one.upper().replace("-", "_")) for one in K.REASONS}
    from bamboo.codemap.core.flowview import ViewError
    from bamboo.codemap.panda.logfiles import LogFilesReader

    assert panda_view.ViewError is core_view.ViewError is ViewError
    assert panda_view.LogFilesReader is LogFilesReader  # one reader for many prints (DRIVER's cost)
