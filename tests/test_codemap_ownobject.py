"""Whether an object is reached by nothing but the locals of its own run (bamboo.codemap.core.ownobject; R2016 A3)."""

import ast
import tempfile
import textwrap
from pathlib import Path

import pytest

from bamboo.codemap.core.callsites import CallSite, Closed, Outcome, Target
from bamboo.codemap.core.corpus import read_modules, span_of
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import Module, SiteKey
from bamboo.codemap.core.ownobject import OwnObjects
from bamboo.codemap.core.view import Sites
from bamboo.codemap.panda.view import ClassIndex
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")
_TOP = '''HELD = []


class Spec:
    def __init__(self): object.__setattr__(self, "x", 1)
    def looks(self): return self.x
    def sets(self, v): self.x = v
    def itself(self): return self
    def tells(self): HELD.append(self)
    def deeper(self): self.tells()
    def again(self, n): self.again(n - 1) if n else None
    @staticmethod
    def flat(other): HELD.append(other)
    @staticmethod
    def seen(other): return other.x
    @classmethod
    def cls(cls, other): cls.found = other


class Leaks:
    def __init__(self): HELD.append(self)


class New:
    def __new__(cls): return HELD


class Stores:
    def __setattr__(self, name, value): HELD.append(self)


class Below(Stores):
    pass


class Reads:
    def __getattribute__(self, name): return HELD.append(self)


class Truth:
    def __bool__(self): return HELD.append(self) is None


class Quiet:
    def __setattr__(self, name, value): object.__setattr__(self, name, value)
    def __bool__(self): return self.x is None


class Opened:
    def __init__(self): self.x = 1


class HalfOpened(Opened):
    pass


class Two(Opened):
    pass


def looks(o, more=None):
    if o and not o.x:
        return o.x
    return None


def keeps(o): HELD.append(o)
def by_star(*all): return 1
def by_name(one, o): HELD.append(o)
def by_more(**more): HELD.append(more)
def gen(o): yield o.x
def make():
    one = Spec()
    one.sets(1)
    return one
def pair(ok):
    failed = False, None
    if ok is None:
        return failed
    one = Spec()
    looks(one)
    if ok:
        return False, None
    return True, one
def leaky():
    one = Spec()
    keeps(one)
    return one
def cached(): return HELD[0]
def either(ok):
    one = Spec() if ok else HELD[0]
    return one
def turns(n): return turns(n)
def gen2():
    yield 1
    return Spec()
def maybe(ok):
    if ok:
        return
    return Spec()
def loop():
    one = loop()
    return one
def by_failed(ok):
    failed = False, None
    if ok:
        failed = True, HELD[0]
    return failed
def one_failed():
    failed = (None,)
    return failed
def listed():
    one = Spec()
    return [True, one]
def single():
    one = Spec()
    return (one,)
def starred():
    one = Spec()
    return *HELD, one
def leaky_pair():
    one = Spec()
    HELD.append(one)
    return True, one
def later():
    one = Spec()
    if one.x:
        return one
    one = None
    return one
'''


def _ask(body: str, top: str = "", in_def: bool = True, how: str = "made_here", name: str = "o") -> bool:
    """made_here for ``o`` where a def with *body* says ``use(o)`` last, below *top*; the module's own code where not
    *in_def*; or what *how* says there of *name*.  ``both()`` may run make or leaky, ``some(o)`` the def looks or
    keeps, ``o.some()`` the methods looks or tells, ``Two()`` a good ``__init__`` or one that keeps, ``half()`` make or
    what is outside, ``part()`` make or what is not read; ``unsited()`` has no site; ``open`` and the like go
    anywhere."""
    body = textwrap.dedent(body)
    body = "\n\ndef f(given, items):\n" + textwrap.indent(body, "    ") if in_def else "\n\n" + body
    source = _TOP + top + body
    index = read_modules([(M, source.encode())])
    flow, asked_of = FlowView(index), name
    known = {key.qualname: key for key in index.records}
    sites, asked = [], None
    for scope, record in index.records.items():
        for one in ast.walk(flow.node_of(scope)) if record.kind == "function" else ():
            if isinstance(one, ast.Call) and ast.unparse(one.func) == "unsited":
                continue
            if not isinstance(one, ast.Call):
                continue
            said = ast.unparse(one.func)
            name = said.rsplit(".", 1)[-1]
            if said == "use":
                asked = one
            target = known.get(said) or known.get(f"Spec.{name}")
            if target is not None and index.records[target].kind == "class":
                target = known.get(f"{said}.__init__")
            several = {"both": ("make", "leaky"), "some": ("looks", "keeps"), "o.some": ("Spec.looks", "Spec.tells"),
                       "Two": ("Spec.__init__", "Leaks.__init__")}.get(said)  # fmt: skip
            if name in ("half", "part"):
                made = Target(known["make"])
                outside = Outcome(closed=Closed("assumption", "outside_returns_outside", "x"))
                ways = (Outcome(targets=(made,)), outside) if name == "half" else (
                    Outcome(targets=(made,), open="local-called"),)  # fmt: skip
                sites.append(CallSite(SiteKey(span_of(M, one), "call"), scope, ways))
                continue
            if several or name in ("Opened", "HalfOpened"):
                closed = Outcome(closed=Closed("premise", "object_init_runs_nothing", "x"))
                opened = (Outcome(open="local-called"), *((closed,) if name == "HalfOpened" else ()))
                ways = (Outcome(targets=tuple(Target(known[one]) for one in several)),) if several else opened
                sites.append(CallSite(SiteKey(span_of(M, one), "call"), scope, ways))
                continue
            out = Outcome(targets=(Target(target),)) if target is not None else Outcome(open="local-called") if (
                name == "open") else Outcome(closed=Closed("assumption", "outside_returns_outside", "x"))  # fmt: skip
            sites.append(CallSite(SiteKey(span_of(M, one), "call"), scope, (out,)))
    asked = asked or next(one for one in ast.walk(index.trees[M]) if isinstance(one, ast.Call)
                          and ast.unparse(one.func) == "use")  # fmt: skip
    held = next((one for one in ast.walk(asked) if isinstance(one, ast.Name) and one.id == asked_of), None)
    with tempfile.TemporaryDirectory() as root:
        (Path(root) / "pkg").mkdir()
        (Path(root) / M.path).write_text(source)
        owned = OwnObjects(Sites(sites, index, unheld={}), flow, ClassIndex(index, flow, Path(root), sites))
        at = flow._stmt(flow.statement_of(span_of(M, asked)))
        if how != "made_here":
            said_of: bool = getattr(owned, how)(asked_of, at)
            return said_of
        assert held is not None
        return owned.made_here(held, at)


USE = "if o is not None:\n    use(o.x)\n"


@pytest.mark.parametrize("body", [
    "o = Spec()\n", "o = make()\n", "ok, o = pair(given)\n", "o = later()\n", "o = maybe(given)\n",
    "o = Quiet()\no.x = 1\n",
    "if given:\n    o = Spec()\nelse:\n    o = None\n",
    # uses that keep it nowhere
    "o = Spec()\no.x = 1\no.looks()\no.sets(given)\no.again(3)\nlooks(o)\nlooks(given, more=o)\n",
    "o = Spec()\nif o and given or not o:\n    pass\nassert o\nwhile o:\n    break\n",
    "o = Spec()\nisinstance(o, Spec)\nsetattr(o, 'x', 2)\ngetattr(o, 'x')\nobject.__setattr__(o, 'x', 1)\n",
    "o = Spec()\nx = 1 if o else 2\n",
    # another object under the name, kept before this one was made
    "o = Spec()\nkeeps(o)\no = Spec()\n", "for one in items:\n    ok, o = pair(one)\n    use(o.x)\n    keeps(o)\n",
    "for o in items:\n    keeps(o)\no = Spec()\n", "with given as o:\n    keeps(o)\no = Spec()\n",
    "o: Spec = Spec()\nkeeps(o)\no: Spec = Spec()\n",
    # handed to the parameter that looks at it only
    "o = Spec()\nby_name(o, 1)\n", "o = Spec()\ngiven.seen(o)\n", "o = Spec()\nSpec.looks(o)\n",
])  # fmt: skip
def test_an_object_made_in_the_run_and_kept_nowhere(body: str) -> None:
    assert _ask(body if "use(" in body else body + USE)


@pytest.mark.parametrize("body", [
    # not made here
    # a method Python runs at a read, a store or a test keeps it
    "o = Stores()\n", "o = Below()\n", "o = Reads()\n", "o = Truth()\n",
    "o = both()\n", "o = Opened()\n", "o = HalfOpened()\n", "o = Two()\n", "o = gen2()\n", "o = loop()\n",
    "ok, o = by_failed(given)\n", "ok, o = one_failed()\n", "ok, o = listed()\n", "ok, o = single()\n",
    "ok, o = starred()\n", "for ok, o in pair(given):\n    use(o.x)\n", "o = Spec()\ng = lambda: use(o.x)\n",
    "o = Spec()\no.some()\n", "o = Spec()\nx = o is given in items\n",
    "o = Spec()\nclass C(object, meta=o):\n    pass\n",
    "o = given\n", "o = HELD[0]\n", "o = cached()\n", "o = either(given)\n", "o = turns(1)\n", "o = New()\n",
    "o = Leaks()\n", "o = open()\n", "o = outside()\n", "o, ok = given\n", "for o in items:\n    pass\n",
    "o = 'x'\n", "ok, o = make()\n", "o, ok = pair(given)\n", "o = pair(given)\n", "o = leaky()\n",
    "ok, o = leaky_pair()\n", "ok, (o, x) = pair(given)\n", "o = Spec()\nif given:\n    o = given\n",
    "o = [Spec()]\n", "o = gen(given)\n",
    # kept; the last but one by the turn before
    "o = Spec()\nother = o\n", "o = Spec()\nHELD.append(o)\n", "o = Spec()\ngiven.x = o\n",
    "o = Spec()\ngiven[0] = o\n", "o = Spec()\nx = [o]\n", "o = Spec()\nx = {'o': o}\n",
    "o = Spec()\nx = given or o\n", "o = Spec()\nx = o if given else 1\n", "o = Spec()\nx = f'{o}'\n",
    "o = Spec()\nx = o == given\n", "o = Spec()\nx = o in items\n", "o = Spec()\nyield o\n",
    "o = Spec()\nkeeps(o)\n", "o = Spec()\nlooks(given, o)\nkeeps(o=o)\n", "o = Spec()\nby_star(o)\n",
    "o = Spec()\nby_star(*o)\n", "o = Spec()\nby_name(1, o)\n", "o = Spec()\nby_name(*items, o)\n",
    "o = Spec()\nby_name(**o)\n", "o = Spec()\ngen(o)\n", "o = Spec()\nopen(o)\n", "o = Spec()\noutside(o)\n",
    "o = Spec()\nx = o.looks\n", "o = Spec()\no.tells()\n", "o = Spec()\no.deeper()\n",
    "o = Spec()\nx = o.itself()\n", "o = Spec()\ngiven.flat(o)\n", "o = Spec()\nSpec.cls(o)\n",
    "o = Spec()\nsetattr(given, 'x', o)\n", "o = Spec()\nobject.__setattr__(given, 'x', o)\n",
    "o = Spec()\ndef g():\n    return o\n", "o = Spec()\ng = lambda: o\n", "o = Spec()\nx = [o for one in items]\n",
    "o = Spec()\nif given:\n    keeps(o)\n", "for one in items:\n    o = Spec() if one else o\n",
    "o = Spec()\nfor one in items:\n    use(o.x)\n    keeps(o)\n",
    "isinstance = keeps\no = Spec()\nisinstance(o, Spec)\n",
    "object = given\no = Spec()\nobject.__setattr__(o, 'x', 1)\n", "o = Spec()\ngiven.__setattr__(o, 'x', 1)\n",
    "o = Spec()\nsome(o)\n", "o = Spec()\ngiven.sets(o)\n", "o = Spec()\nby_more(z=o)\n", "o = Spec()\nx = -o\n",
    "o = half()\n", "o = part()\n", "o = unsited()\n", "o = Spec()\nkeeps(o)\no: Spec\n",
    "with Spec() as o:\n    use(o.x)\n",
    # made here, and the name bound again to what is not (R2025 2)
    "o = Spec()\nfor o in items:\n    use(o.x)\n", "o = Spec()\nfor o in items:\n    pass\n",
    "o = Spec()\nfor one, o in items:\n    if o is not None:\n        use(o.x)\n",
    "o = Spec()\nwith given as o:\n    use(o.x)\n", "o = Spec()\nwith given as (one, o):\n    pass\n",
    "o = Spec()\nimport o\n", "o = Spec()\nfrom given import one as o\n",
    "o = Spec()\nif given:\n    import one as o\n",
    "o = Spec()\n(o := given)\n", "o = Spec()\ntry:\n    pass\nexcept ValueError as o:\n    use(o.x)\n",
    "o = Spec()\ndef o():\n    pass\n", "o = Spec()\nclass o:\n    pass\n",
    "o = Spec()\nwhile items:\n    use(o.x)\n    for o in items:\n        break\n",
])  # fmt: skip
def test_an_object_that_may_be_held_elsewhere(body: str) -> None:
    assert not _ask(body if "use(" in body else body + USE)


def test_a_name_of_the_module_is_anyones() -> None:
    assert _ask("o = Spec()\n" + USE)
    assert not _ask("o = Spec()\n" + USE, in_def=False)


def test_a_class_may_look_at_what_isinstance_is_handed() -> None:
    """``__instancecheck__`` of a metaclass runs at ``isinstance``, no call written: here it keeps the object."""
    top = "\n\nclass Meta(type):\n    def __instancecheck__(cls, one): return HELD.append(one)\n"
    body = "o = Spec()\n{}\n" + USE
    assert not _ask(body.format("isinstance(o, Spec)"), top)
    assert _ask(body.format("isinstance(o, Spec)")) and _ask(body.format("setattr(o, 'x', 2)"), top)


@pytest.mark.parametrize(("body", "own"), [
    ("o = Spec()\nuse(o.x)\n", True),
    ("o = Spec()\nkeeps(o)\nuse(o.x)\n", False),
    ("o = Spec()\nuse(o.x, (o := given), o.x)\n", False),  # the first read is of the object made here, the last not
    ("o = Spec()\nuse(given)\n", False),  # the statement reads it nowhere
])  # fmt: skip
def test_what_a_statement_reads_of_a_name_is_an_object_of_the_run_s_own(body: str, own: bool) -> None:
    assert _ask(body, how="made_and_kept") is own


@pytest.mark.parametrize(("body", "name", "kept_by_none"), [
    ("use(given.x)\n", "given", True),
    ("looks(given)\nuse(given.x)\n", "given", True),
    ("use(given.x)\nkeeps(given)\n", "given", True),  # kept after
    ("keeps(given)\nuse(given.x)\n", "given", False),
    ("if items:\n    keeps(given)\nuse(given.x)\n", "given", False),
    ("HELD.append(given)\nuse(given.x)\n", "given", False),
    ("given.__dict__['x'] = 1\nuse(given.x)\n", "given", False),
    ("if items:\n    given = Spec()\nuse(given.x)\n", "given", False),  # bound to something else
    ("o = Spec()\nuse(o.x)\n", "o", False), ("use(HELD.x)\n", "HELD", False),  # no parameter: no caller's object
    ("use(items)\n", "given", False),  # the statement reads it nowhere
])  # fmt: skip
def test_a_parameter_s_object_is_as_much_the_caller_s_own_as_at_the_call(
        body: str, name: str, kept_by_none: bool) -> None:  # fmt: skip
    """The def's half of it alone: what the caller did with it is the caller's to ask (made_and_kept at the call)."""
    assert _ask(body, how="kept_by_none", name=name) is kept_by_none
