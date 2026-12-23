"""The value an attribute holds where a test above the read says it (bamboo.codemap.core.knownby; design_v50 A)."""

import ast
import tempfile
import textwrap
from pathlib import Path
from typing import Optional

import pytest

from bamboo.codemap.core.callsites import CallSite, Closed, Outcome, Target
from bamboo.codemap.core.corpus import read_modules, span_of
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import Module, SiteKey
from bamboo.codemap.core.knownby import ATTRIBUTE_ANNOTATION
from bamboo.codemap.core.view import Sites
from bamboo.codemap.panda.view import ClassIndex, KnownByTest, ValuesByTest
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")
_TOP = '''class Spec:
    status: str | None
    title: "Optional[str]"
    count: int | None
    loose = None


class Hooked:
    status: str

    def __getattribute__(self, name):
        return 1


class Nulls:
    status: str

    def __getattribute__(self, name):
        ret = object.__getattribute__(self, name)
        if ret is None:
            return "NULL"
        return ret


class P:
    def begin(self): pass
    def ends(self, spec): spec.status = "x"
    def deep(self, spec): self.ends(spec)
    def by_name(self, spec, name): setattr(spec, name, 1)
    def other(self, spec): spec.note = 1
    def called(self, spec): self.lost()
    def on_a_field(self, spec): setattr(spec, "count", 1)
    def in_itself(self, spec, name): object.__setattr__(spec, name, "status")
    def through(self, spec): spec.__dict__.update(status=1)
    def rests(self): self.db()
    def turns(self): self.turns()
    def half(self, spec): self.note = 1
    def by_half(self): self.half(self)
    def by_nowhere(self): self.nowhere()
    def __mul__(self, other): self.ends(other)
'''
_RULES = {"db": ("assumption", "driver_talks_only_to_db"), "str": ("premise", "builtin_runs_no_corpus_code"),
          "keyless": ("assumption", "no_runtime_methods"), **dict.fromkeys(
              ("Spec", "Nulls", "Hooked", "P"), ("premise", "object_init_runs_nothing"))}  # fmt: skip
_READ = "self.use(spec.status)\n"
_SAID = ("exhausted",)


def _ask(body: str, spec: str = "Spec", read: str = "spec.status", top: str = "") -> Optional[KnownByTest]:
    """known_by_test at the last *read* handed to ``self.use(..)`` of a method with *body*, whose spec is ``spec()``.
    A call of P's own method goes there, and ``half`` may go elsewhere too; ``db``, ``str`` and ``keyless`` are closed
    by a rule; ``nowhere`` has no outcome at all; any other is open but ``use``."""
    method = f"    def f(self, given, items):\n        spec = {spec}()\n"
    method += textwrap.indent(textwrap.dedent(body), " " * 8)
    source = _TOP + method + "\n\n" + textwrap.dedent(top)
    index = read_modules([(M, source.encode())])
    methods = {key.qualname: key for key in index.records}
    flow = FlowView(index)
    sites, asked = [], None
    for scope, record in index.records.items():
        for one in ast.walk(flow.node_of(scope)) if record.kind == "function" else ():
            if isinstance(one, ast.BinOp) and isinstance(one.op, ast.Mult):
                sites.append(CallSite(SiteKey(span_of(M, one), "operator:__mul__"), scope,
                                      (Outcome(targets=(Target(methods["P.__mul__"]),)),)))  # fmt: skip
            if not isinstance(one, ast.Call):
                continue
            said = ast.unparse(one.func).rsplit(".", 1)[-1]
            if said == "use":
                asked = one.args[0] if ast.unparse(one.args[0]) == read else asked
            rule = _RULES.get("str" if said in ("use", "setattr", "__setattr__", "update", "vars") else said)
            out = Outcome(targets=(Target(methods[f"P.{said}"]),)) if f"P.{said}" in methods else (
                Outcome(closed=Closed(rule[0], rule[1], "x")) if rule else Outcome(open="local-called"))  # fmt: skip
            if said == "half":
                out = Outcome(targets=out.targets, open="may-land-elsewhere")
            sites.append(CallSite(SiteKey(span_of(M, one), "call"), scope, () if said == "nowhere" else (out,)))
    assert asked is not None
    view = Sites(sites, index, unheld={})
    with tempfile.TemporaryDirectory() as root:  # the class view reads a def's header text
        (Path(root) / "pkg").mkdir()
        (Path(root) / M.path).write_text(source)
        return ValuesByTest(view, flow, ClassIndex(index, flow, Path(root), sites)).known_by_test(span_of(M, asked))


IF = 'if spec.status == "exhausted":\n    '


@pytest.mark.parametrize(("body", "values"), [
    (IF + _READ, _SAID),
    ('if "exhausted" == spec.status:\n    ' + _READ, _SAID),
    ('if given and spec.status == "exhausted" and items:\n    ' + _READ, _SAID),
    ('if spec.status in ("b", "a"):\n    ' + _READ, ("a", "b")),
    ('if spec.status in ["a", "a"]:\n    ' + _READ, ("a",)),
    # the nearest test that says it
    ('if spec.status in ("a", "b"):\n    if given:\n        if spec.status == "a":\n            ' + _READ, ("a",)),
    # calls between that store no attribute of the name
    (IF + "self.begin()\n    self.other(spec)\n    self.on_a_field(spec)\n    self.str(1)\n    " + _READ, _SAID),
    # what stands behind the read, on another object's other attribute, or where the test comes again
    (IF + _READ + "    self.ends(spec)\n", _SAID),
    (IF + "given.note = 1\n    " + _READ, _SAID),
    ("for one in items:\n    if spec.status == 'exhausted':\n        " + _READ + "        spec.status = None\n", _SAID),
    ("if given:\n    spec = given\n" + IF + _READ, None),  # given has no class
    ("if given:\n    spec = Spec()\n" + IF + _READ, _SAID),
    ("if given:\n    spec = P()\n" + IF + _READ, None),  # one of two classes
    ("def inner():\n    spec = given\n" + IF + _READ, _SAID),  # a name of the inner def's own
    # what a way that does not come to the read does, and a method that calls itself
    (IF + "if given:\n        spec.status = 1\n        return\n    " + _READ, _SAID),
    (IF + "self.turns()\n    " + _READ, _SAID),
])  # fmt: skip
def test_the_test_above_says_the_value(body: str, values: Optional[tuple[str, ...]]) -> None:
    got = _ask(body)
    assert (got.values if got is not None else None) == values


@pytest.mark.parametrize("body", [
    _READ,
    "if spec.status:\n    " + _READ,
    'if spec.status == "exhausted":\n    pass\nelse:\n    ' + _READ,
    'if spec.status != "exhausted":\n    ' + _READ,
    'if spec.status == "exhausted" or given:\n    ' + _READ,
    'if not spec.status == "exhausted":\n    ' + _READ,
    'if given.status == "exhausted":\n    ' + _READ,
    'if spec.title == "exhausted":\n    ' + _READ,
    'if "a" < spec.status == "exhausted":\n    ' + _READ,
    "if spec.status == given:\n    " + _READ,
    "if spec.status == 1:\n    " + _READ,
    'if spec.status in ("a", given):\n    ' + _READ,
    "if spec.status in items:\n    " + _READ,
    "if spec.status in ():\n    " + _READ,
    # changed between: the name, the attribute on any object, by a call, two calls down, by a name nobody knows
    IF + "spec = Spec()\n    " + _READ,
    IF + "if (spec := Spec()):\n        " + _READ,
    IF + "self.use((spec := Spec()), spec.status)\n    self.use(spec.status)\n",
    IF + "for spec in items:\n        " + _READ,
    IF + "given.status = 1\n    " + _READ,
    IF + "del given.status\n    " + _READ,
    IF + "self.ends(spec)\n    " + _READ,
    IF + "self.deep(spec)\n    " + _READ,
    IF + "self.by_name(spec, given)\n    " + _READ,
    IF + "self.in_itself(spec, given)\n    " + _READ,
    IF + "self.through(spec)\n    " + _READ,
    IF + "setattr(spec, given, 1)\n    " + _READ,
    IF + "vars(spec)[given] = 1\n    " + _READ, IF + "spec.__dict__[given] = 1\n    " + _READ,
    IF + "setattr(spec, 'note', *items)\n    " + _READ, IF + "setattr(*items)\n    " + _READ,
    # a call that is open, there or below
    IF + "self.lost()\n    " + _READ,
    IF + "self.called(spec)\n    " + _READ,
    IF + "self.half(spec)\n    " + _READ, IF + "self.half(given)\n    " + _READ, IF + "self.by_half()\n    " + _READ,
    IF + "self.nowhere()\n    " + _READ, IF + "self.by_nowhere()\n    " + _READ,
    # code run with no call written
    IF + "items = self * spec\n    " + _READ,
    # after the comparison, in the test itself; and beside the read, in its own statement
    'if spec.status == "exhausted" and self.ends(spec):\n    ' + _READ,
    IF + "self.use([self.ends(spec), spec.status][1]) or " + _READ,
    # in a loop inside the body, where the turn before changed it
    IF + "for one in items:\n        self.use(spec.status)\n        spec.status = one\n",
    # one way of two
    IF + "if given:\n        self.ends(spec)\n    " + _READ,
    # the name bound again to what others hold, the test and the read below it
    "for spec in items:\n    if spec.status == 'exhausted':\n        " + _READ,
    "with given as spec:\n    if spec.status == 'exhausted':\n        " + _READ,
    "import one as spec\n" + IF + _READ,
    # a def inside may bind the name
    "def inner():\n    nonlocal spec\n    spec = given\n" + IF + _READ,
])  # fmt: skip
def test_it_is_not_known(body: str) -> None:
    assert _ask(body) is None


@pytest.mark.parametrize(("spec", "read", "top", "known"), [
    ("Spec", "spec.title", "", True), ("Nulls", "spec.status", "", True),
    ("Spec", "spec.count", "", False),  # no str
    ("Spec", "spec.loose", "", False),  # declared nothing
    ("Hooked", "spec.status", "", False),  # its read gives anything
    ("P", "spec.status", "", False),  # declares none
    ("Spec", "spec.status", "class Same(str):\n    pass\n", True),
    ("Spec", "spec.status", "class Own(str):\n    def __eq__(self, other):\n        return True\n", False),
    ("Spec", "spec.status",
     "class A(str):\n    pass\n\n\nclass B(A):\n    def __eq__(self, other):\n        return 1\n", False),
    ("Spec", "spec.status", "class Sub(Spec):\n    status = property(lambda self: 1)\n", False),
    ("Spec", "spec.status", "class Sub(Spec):\n    status: int\n", False),
    ("Spec", "spec.status", "class Same(int):\n    def __eq__(self, other):\n        return True\n", True),  # no str
    ("Spec", "spec.status", "class Two(Spec, str):\n    def __eq__(self, other):\n        return True\n", False),
    ("Spec", "spec.status", "class Two(Spec, str):\n    pass\n", True),
    ("Spec", "spec.status", "class Free:\n    def __eq__(self, other):\n        return True\n", True),
    ("Spec", "items", "", False), ("Spec", "spec.part.status", "", False), ("Spec", "items().status", "", False),
])  # fmt: skip
def test_the_object_s_class_reads_the_attribute_as_stored(spec: str, read: str, top: str, known: bool) -> None:
    got = _ask(f'if {read} == "exhausted":\n    self.use({read})\n', spec, read, "from typing import Optional\n" + top)
    assert (got is not None) == known


def test_it_names_what_it_rests_on() -> None:
    got = _ask(IF + "self.db()\n    self.keyless()\n    " + _READ)
    assert got is not None and got.premises == (
        (ATTRIBUTE_ANNOTATION, None), ("driver-talks-only-to-db", "assumed"), ("no_runtime_methods", None),
        ("subclasses-in-corpus", "assumed"))  # fmt: skip
    below = _ask(IF + "self.rests()\n    " + _READ)
    assert below is not None and ("driver-talks-only-to-db", "assumed") in below.premises
    plain = _ask(IF + "self.begin()\n    " + _READ)
    # the attribute's own annotation is no parameter's and no return's: annotation-holds does not say it (R2025 1)
    assert plain is not None and plain.premises == ((ATTRIBUTE_ANNOTATION, None), ("subclasses-in-corpus", "assumed"))
