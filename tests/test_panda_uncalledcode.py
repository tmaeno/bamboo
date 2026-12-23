"""What the code that runs where no call is written writes (panda.uncalledcode; the census uncalled-code, v0.45.43)."""

import ast
import textwrap
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Optional

import pytest

import bamboo.codemap.panda  # noqa: F401  -- sets the SQL dialect, as the build does
from bamboo.codemap.core import census as C
from bamboo.codemap.core.callsites import CallSite, Closed, Outcome, Target
from bamboo.codemap.core.corpus import read_modules, span_of
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import ClassBody, Module, ModuleBody, SiteKey, to_json
from bamboo.codemap.core.view import Sites, census_boundary_of, census_premise_of
from bamboo.codemap.panda import uncalledcode as U
from bamboo.codemap.sql import keys as K
from bamboo.codemap.sql.statement import read_statement, statement_json
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")
FOLLOWED = frozenset({"tasks", "tasks_log"})

#: The defs that the code asked of may reach; ``cur.execute(text)`` runs a text that is not read.
PROXY = """
class Proxy:
    def write(self): cur.execute("UPDATE ATLAS.tasks SET a=:a WHERE taskID=:t")
    def log(self): cur.execute("INSERT INTO ATLAS.tasks_log (a) VALUES(:a)")
    def other(self): cur.execute("DELETE FROM ATLAS.beats WHERE a=:a")
    def reads(self): cur.execute("SELECT a FROM ATLAS.tasks WHERE taskID=:t")
    def nameless(self): cur.execute("UPDATE {}.{} SET a=:a")
    def unread(self): cur.execute(text)
    def deep(self): self.deeper()
    def deeper(self): self.write()
    def copied(self): cur.execute("INSERT INTO ATLAS.tasks_log (a) SELECT a FROM ATLAS.beats WHERE a=:a")
    def turns(self): self.back_again()
    def back_again(self): self.turns(), self.log()
    def aside(self): rows.append(cur.execute("UPDATE ATLAS.tasks SET a=:a"))
"""


def _read(source: str) -> U.UncalledCode:
    """The reading over PROXY and *source*.  A call ``x.N(..)`` or ``N(..)`` runs the def ``N``, a class's its
    ``__init__``; one of ``u``'s is open with no class known, one of ``d``'s is open otherwise; any other goes outside.
    ``u.a`` alone, an attribute read, is open too, and lands at the def ``a``; ``handed(u.f)`` hands a value over.
    A def handed by its name has its own site.  No record of a call stands at a run that ``rows.append`` or
    ``laid.append`` is handed."""
    view = FlowView(read_modules([(M, (PROXY + textwrap.dedent(source)).encode())]))
    records = view.index.records
    known = {key.qualname.rsplit(".", 1)[-1]: key for key, one in records.items() if one.kind == "function"}
    known.update({key.qualname: known_init for key, one in records.items() if one.kind == "class"
                  for known_init in [next((k for k in records if k.qualname == key.qualname + ".__init__"), None)]
                  if known_init is not None})  # fmt: skip
    sites, statements, runs = [], [], []
    called = set()
    nodes = list(ast.walk(view.index.trees[M]))
    for node in sorted((one for one in nodes if isinstance(one, (ast.Call, ast.Attribute))),
                       key=lambda one: isinstance(one, ast.Attribute)):  # fmt: skip
        if isinstance(node, ast.Attribute) and (id(node) in called or not isinstance(node.ctx, ast.Load)):
            continue
        func = view._enclosing_scope(node)
        up = next((one for one in _above(node) if isinstance(one, (ast.ClassDef, *_DEFS))), None)
        inside = view.function_of(view.statement_of(span_of(M, node))) if isinstance(func, _DEFS) else None
        scope = inside or (
            ClassBody(next(key for key in records if key.qualname == up.name)) if isinstance(up, ast.ClassDef)
            else ModuleBody(M))  # fmt: skip
        if isinstance(node, ast.Attribute):
            if ast.unparse(node.value) == "u":
                lands = (Target(known[node.attr]),) if node.attr in known else ()
                way = Outcome(targets=lands, open="receiver-undeclared")
                sites.append(CallSite(SiteKey(span_of(M, node), "getattr"), scope, (way,)))
            continue
        called.add(id(node.func))
        said = ast.unparse(node.func)
        name, on = said.rsplit(".", 1)[-1], said.rsplit(".", 1)[0]
        callee = {"node": "Attribute", "attr": name} if isinstance(node.func, ast.Attribute) else {
            "node": "Name", "id": name} if isinstance(node.func, ast.Name) else {"node": "Other"}  # fmt: skip
        given = [ast.unparse(one) for one in (*node.args, *(two.value for two in node.keywords))]
        reason = {"u": "receiver-undeclared", "d": "dynamic"}.get(
            on if on != said else next((one for one in given if one in ("u", "d")), ""))  # fmt: skip
        out = Outcome(open=reason) if reason else Outcome(targets=(Target(known[name]),)) if name in known else Outcome(
            closed=Closed("assumption", "outside_returns_outside", "x"))  # fmt: skip
        kind = "handed" if name == "handed" else "decorate" if name == "decorated" else "call"
        sites.append(CallSite(SiteKey(span_of(M, node), kind), scope, (out,), callee))
        sites += [CallSite(SiteKey(span_of(M, one), "handed"), scope, (Outcome(targets=(Target(known[one.id]),)),))
                  for one in (*node.args, *(two.value for two in node.keywords))
                  if isinstance(one, ast.Name) and one.id in known]  # fmt: skip
        over = _above(node)[0]
        if isinstance(over, ast.Call) and ast.unparse(over.func) in ("rows.append", "laid.append"):
            sites.pop()
        if said == "cur.execute":
            key, text = SiteKey(span_of(M, node), "call"), node.args[0]
            runs.append({"site": to_json(key), "complete": isinstance(text, ast.Constant)})
            if isinstance(text, ast.Constant):
                what = str(text.value)
                one = read_statement(K.StatementKey(key, K.digest(what)), what, (), lambda column: None)
                statements.append(statement_json(one))
    return U.UncalledCode(Sites(sites, view.index, unheld={}), statements, runs)


_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def _above(node: ast.AST) -> list[ast.AST]:
    found = []
    while (up := getattr(node, "parent", None)) is not None:
        found.append(up)
        node = up
    return found


def _asked(source: str) -> tuple[list[tuple[str, str, tuple[str, ...], bool]], dict[str, int], Optional[str]]:
    """The hits of the code asked of, the number of each other form, and the premise's verdict."""
    hits = _read(source).hits()
    stamp = U.stamp(hits, FOLLOWED)
    assert stamp is not None and stamp.count == len(hits) == len(stamp.hits or ())
    forms = {one: sum(hit.form == one for hit in hits) for one in U.FORMS if one not in U.ASKED}
    return ([(hit.form, hit.def_, hit.tables, hit.unread) for hit in hits if hit.form in U.ASKED],
            {one: count for one, count in forms.items() if count}, stamp.premises[0].verdict)  # fmt: skip


#: The code that runs where no call is written, *{}* what it does.
CODE = {
    "special-method": "class A:\n    def __getitem__(self, k): return {}\n",
    "special-method ": "class A:\n    def __del__(self):\n        if self.p:\n            {}\n",
    "property": "class A:\n    @property\n    def a(self): return {}\n",
    "property ": "class A:\n    @a.setter\n    def a(self, v): {}\n",
    "property  ": "class A:\n    @functools.cached_property\n    def a(self): return {}\n",
    "generator": "def held(p):\n    yield p\n    {}\n",
    "generator ": "class A:\n    def held(self, p):\n        yield from {}\n",
    "generator  ": "def held(ps): return ({} for p in ps)\n",
    "generator   ": "def far(q): return lambda ps: ({} for p in ps)\n",
    "handler": "import signal\ndef held(p, *a): {}\ndef f(): signal.signal(signal.SIGTERM, held)\n",
    "handler ": "from atexit import register as at_end\n@at_end\ndef held(p): {}\n",
    "handler  ": "import atexit, functools\ndef held(p): {}\ndef f(p): atexit.register(functools.partial(held, p))\n",
    "handler   ": "def held(p): return {}\ndef f(ps): return map(held, ps)\n",
    "handler    ": "def held(p): {}\ndef f(loop): loop.add_signal_handler(15, held)\n",
    "handler     ": "import os\ndef held(p): {}\ndef f(): os.register_at_fork(after_in_child=held)\n",
    "exception-init": "class E(ValueError):\n    def __init__(self, p): {}\n",
    "exception-init ": "class F(Mixin, E): pass\nclass E(KeyError): pass\n"
                       "class Mixin:\n    def __init__(self, p): {}\n",
    "module-body": "{}\n", "module-body ": "class A:\n    held = {}\n",
    "module-body  ": "if __name__ == 'pkg.m':\n    {}\n",
    "module-body   ": "if __name__ == '__main__':\n    pass\nelse:\n    {}\n",
}


@pytest.mark.parametrize("code", sorted(CODE))
@pytest.mark.parametrize(("does", "tables", "unread", "verdict"), [
    ("p.write()", ("tasks",), False, "broken"), ("p.log()", ("tasks_log",), False, "broken"),
    ("p.deep()", ("tasks",), False, "broken"), ("p.nameless()", ("?",), False, "broken"),
    ("p.unread()", (), True, "broken"), ("p.other()", ("beats",), False, "holds"),
    ("p.copied()", ("tasks_log",), False, "broken"), ("p.turns()", ("tasks_log",), False, "broken"),
    ("p.aside()", ("tasks",), False, "broken"),
    ("[p.other(), p.log()]", ("beats", "tasks_log"), False, "broken"),
])  # fmt: skip
def test_what_such_code_writes(code: str, does: str, tables: tuple[str, ...], unread: bool, verdict: str) -> None:
    hits, forms, said = _asked(CODE[code].replace("{}", does))
    assert [(form, held, wrote) for form, _def, held, wrote in hits] == [(code.strip(), tables, unread)]
    assert not forms and said == verdict


@pytest.mark.parametrize("code", sorted(CODE))
@pytest.mark.parametrize("does", ["p.reads()", "len(p)", "p"])
def test_code_that_writes_no_row_is_no_hit(code: str, does: str) -> None:
    assert _asked(CODE[code].replace("{}", does)) == ([], {}, "holds")


@pytest.mark.parametrize("source", [
    # what runs by a written call alone
    "class A:\n    def __init__(self, p): p.write()\n", "class A:\n    def __call__(self, p): p.write()\n",
    "def f(p): p.write()\n", "class A:\n    @staticmethod\n    def f(p): p.write()\n",
    "class A(dict):\n    def __init__(self, p): p.write()\n", "def __getitem__(p): p.write()\n",
    "def f(p):\n    def g():\n        yield p\n    p.write()\n", "class A:\n    def _x__(self, p): p.write()\n",
    # an import does not run it
    "if __name__ == '__main__':\n    p.write()\n", "if '__main__' == __name__:\n    for one in p:\n        p.write()\n",
    "if __name__ == '__main__':\n    p.log()\n    p.reads()\n    p.write()\n",
    # no library call keeps it: one of the corpus's, one of another object, one that runs it on a thread of its own
    "def held(p): p.write()\ndef register(f): pass\ndef f(): register(held)\n",
    "def held(p): p.write()\ndef f(pool): pool.register(held)\n",
    "import threading\ndef held(p): p.write()\ndef f(): threading.Thread(target=held)\n",
    # it keeps no function of the corpus
    "import signal\ndef f(): signal.signal(signal.SIGTERM, signal.SIG_DFL)\n", "def f(ps): return filter(None, ps)\n",
    "def f(ps): return map(str, ps)\n", "def f(ps): return iter(ps)\n", "import weakref\ndef f(p): weakref.ref(p)\n",
])  # fmt: skip
def test_code_that_runs_by_a_written_call_is_not_asked(source: str) -> None:
    assert _asked(source) == ([], {}, "holds")


ITEM = "class A:\n    def __getitem__(self, k): return {}\n"


@pytest.mark.parametrize(("does", "more", "tables", "forms", "verdict"), [
    # by name: every def of it, and what making an object of a class so named runs
    ("u.write()", "", ("tasks",), {"open-by-name": 1}, "broken"), ("u.reads()", "", (), {"open-by-name": 1}, "holds"),
    ("u.other()", "def other(): pass\n", ("beats",), {"open-by-name": 1}, "holds"),
    ("u.beat()", "class B:\n    def beat(self, p): p.log()\n", ("tasks_log",), {"open-by-name": 1}, "broken"),
    ("u.debug()", "", (), {"open-by-name": 1}, "holds"),
    ("u.Made()", "class Made:\n    def __init__(self, p): p.write()\n", ("tasks",), {"open-by-name": 1}, "broken"),
    ("u.Made()", "class Made(Base): pass\nclass Base:\n    def __init__(self, p): p.write()\n", ("tasks",),
     {"open-by-name": 1}, "broken"),
    # not where an attribute of the name is stored, which may be any callable, nor where the name runs what it is handed
    *(("u.back()", store, (), {"open-call": 1}, "broken") for store in (
        "def f(x, g): x.back = g\n", "class B:\n    back = len\n", "class B:\n    back: object = len\n",
        "def f(x, g): setattr(x, 'back', g)\n", "def f(x, g): object.__setattr__(x, 'back', g)\n",
        "def f(x, gs):\n    for x.back in gs: pass\n", "class B:\n    a, back = len, len\n")),
    ("u.back()", "class B:\n    back: object\n", (), {"open-by-name": 1}, "holds"),
    ("u.execute(k)", "", (), {"open-call": 1}, "broken"), ("u.executemany(k)", "", (), {"open-call": 1}, "broken"),
    # by use: the special methods such a use runs are asked themselves
    ("u.held", "", (), {"open-by-use": 1}, "holds"), ("len(u)", "", (), {"open-by-use": 1}, "holds"),
    ("dict(u)", "", (), {"open-by-name": 1}, "holds"),
    ("dict(u)", "class B:\n    def keys(self, p): p.write()\n", ("tasks",), {"open-by-name": 1}, "broken"),
    ("print(k, file=u)", "class B:\n    def flush(self, p): p.write()\n", ("tasks",), {"open-by-name": 1}, "broken"),
    # by no rule
    ("d.reads()", "", (), {"open-call": 1}, "broken"), ("k(d)", "", (), {"open-call": 1}, "broken"),
    ("k(u)", "", (), {"open-call": 1}, "broken"), ("k[0](u)", "", (), {"open-call": 1}, "broken"),
    ("handed(u)", "", (), {"open-call": 1}, "broken"),
    ("p.further()", "def further(): d.x()\n", (), {"open-call": 1}, "broken"),
])  # fmt: skip
def test_an_open_call_is_closed_by_a_rule_or_breaks_it(does: str, more: str, tables: tuple[str, ...],
                                                      forms: dict[str, int], verdict: str) -> None:  # fmt: skip
    hits, found, said = _asked(ITEM.replace("{}", does) + more)
    assert [held for _form, _def, held, _unread in hits] == ([tables] if tables else [])
    assert found == forms and said == verdict


@pytest.mark.parametrize("does", [
    "signal.signal(15, h)", "signal.signal(*h)", "signal.signal(15, make(h))", "atexit.register(h[0])",
    "atexit.register(functools.partial(h, 1))", "iter(h, 1)", "map(h, h)", "os.register_at_fork(before=h)",
    "os.register_at_fork(**h)", "sys.excepthook = h", "sys.excepthook, h = h, 1", "threading.excepthook: object = h",
])  # fmt: skip
def test_a_handler_that_is_not_read_breaks_it(does: str) -> None:
    source = f"import atexit, functools, os, signal, sys, threading\ndef f(h):\n    {does}\n"
    assert _asked(source) == ([], {"open-call": 1}, "broken")


def test_a_keyword_that_is_no_function_s_is_not_read() -> None:
    source = "import atexit, os\ndef held(p): p.other()\n"
    assert _asked(source + "def f(h): os.register_at_fork(after_in_child=held, other=h)\n") == (
        [("handler", "held", ("beats",), False)], {}, "holds")  # fmt: skip
    assert _asked(source + "def f(h): atexit.register(held, **h)\n")[1:] == ({}, "holds")  # held is handed them


def test_a_handler_whose_record_is_open_in_part_is_read_and_breaks_it() -> None:
    read = _read("import atexit\ndef held(p): p.other()\ndef f(): atexit.register(held)\n")
    (site,) = (one for one in read._found[M] if one.site.kind == "handed")
    more = replace(site, outcomes=(*site.outcomes, Outcome(open="handed-mode-unread")))
    node = next(one for one in ast.walk(read.index.trees[M])
                if isinstance(one, ast.expr) and span_of(M, one) == site.site.span)  # fmt: skip
    assert read._function(M, node, {site.site.span: more}) == ("open-call", [site.outcomes[0].targets[0].def_])


def test_a_generator_expression_s_hit_names_the_def_around_it() -> None:
    assert _asked("def f(ps): return (p.other() for p in ps)\n")[0] == [("generator", "f", ("beats",), False)]
    assert ("generator", "", ("beats",), False) in _asked("made = (p.other() for p in ps)\n")[0]


def test_a_handler_of_an_object_of_no_known_class_is_read_by_its_name() -> None:
    source = "import atexit\ndef f(u): atexit.register(u.log)\n"
    assert _asked(source) == ([("handler", "Proxy.log", ("tasks_log",), False)], {"open-by-name": 1}, "broken")
    assert _asked(source.replace("log", "stop")) == ([], {"open-by-name": 1}, "holds")
    assert _asked(source + "def g(x, h): x.log = h\n") == ([], {"open-call": 1}, "broken")


def test_an_open_call_of_a_module_s_body_is_counted_and_closes_nothing() -> None:
    assert _asked("made = d.make()\n") == ([], {"open-in-a-body": 1}, "holds")
    assert _asked("made = d.make(p.write())\n")[2] == "broken"  # what its calls land at counts
    both = "def far(): d.make()\nfar()\n" + ITEM.replace("{}", "p.far()")
    assert _asked(both) == ([], {"open-call": 1}, "broken")  # met from a special method too


def test_a_module_s_own_run_with_no_record_of_its_call_is_the_module_s() -> None:
    hits, forms, said = _asked("laid.append(cur.execute('DELETE FROM ATLAS.tasks'))\n")
    assert hits == [("module-body", "", ("tasks",), False)] and not forms and said == "broken"


def test_a_class_with_an_unknown_base_is_counted_with_it() -> None:
    init = "    def __init__(self, p): p.write()\n"
    hits = _read("import threading, typing\nclass C(typing.Protocol): pass\n"
                 f"class A(threading.Thread):\n{init}class B(A): pass\n").hits()  # fmt: skip
    assert [(one.form, one.def_, one.base) for one in hits] == [
        ("init-unknown-base", "A", "threading.Thread"), ("init-unknown-base", "B", "threading.Thread")]  # fmt: skip
    assert _asked(f"class A(object):\n{init}") == ([], {}, "holds")
    # read by what binds the name when Python runs the module: not another class of its last name, nor a checker's
    named = _read(f"import errors\nclass Error: pass\nclass A(errors.Error):\n{init}class B(made()):\n{init}").hits()
    assert {(one.def_, one.base) for one in named} == {("A", "errors.Error"), ("B", "?")}
    checked = ("from typing import TYPE_CHECKING\nimport errors\n"
               "if TYPE_CHECKING:\n    Base = errors.Error\nelse:\n    Base = {}\n")  # fmt: skip
    assert _read(checked.format("object") + f"class A(Base):\n{init}").hits() == ()
    assert _asked(checked.format("ValueError") + f"class A(Base):\n{init}")[0] == [
        ("exception-init", "A.__init__", ("tasks",), False)]  # fmt: skip
    said = U.stamp(hits, FOLLOWED)
    assert said is not None and said.premises[0].verdict == C.HOLDS
    assert said.hits is not None and said.hits[0]["def"] == "A" and said.hits[0]["base"] == "threading.Thread"


def test_classes_that_stand_over_each_other_end() -> None:
    init = "    def __init__(self, p): p.write()\n"
    hits, _forms, _said = _asked(f"class A(B):\n{init}class B(A, KeyError): pass\n")
    assert hits == [("exception-init", "A.__init__", ("tasks",), False)]
    turned = _asked(ITEM.replace("{}", "u.A()") + "class A(B): pass\nclass B(A): pass\n")
    assert turned == ([], {"open-by-name": 1}, "holds")


# --- the stamp --------------------------------------------------------------------------------------------------------


def test_the_tables_are_those_a_followed_history_keeps() -> None:
    def history(owner: str, table: str, followed: Optional[str]) -> Any:
        return SimpleNamespace(attribute=SimpleNamespace(owner=SimpleNamespace(qualname=owner)), followed=followed,
                               table=SimpleNamespace(name=table))  # fmt: skip

    tables = [SimpleNamespace(name=name, rows_of=cls) for name, cls in (
        ("Tasks", "TaskSpec"), ("tasks_old", "TaskSpec"), ("jobs", "JobSpec"), ("beats", ""))]  # fmt: skip
    histories = [history("TaskSpec", "tasks_log", "key"), history("JobSpec", "jobs_log", None)]
    assert U.followed_tables(histories, tables) == {"tasks", "tasks_old", "tasks_log"}
    assert U.followed_tables(histories[1:], tables) == frozenset()
    assert U.stamp(_read(ITEM.replace("{}", "p.write()")).hits(), frozenset()) is None  # nothing is followed


def test_the_premise_is_read_off_the_stamp() -> None:
    stamp = U.stamp(_read(ITEM.replace("{}", "[p.write(), u.reads()]")).hits(), FOLLOWED)
    assert stamp is not None
    held = C.census_from_json(C.census_json(stamp))
    assert held == stamp and held.hits is not None and set(held.forms) >= {one["form"] for one in held.hits}
    hit = next(one for one in held.hits if one["form"] == U.SPECIAL)
    assert (hit["def"], hit["tables"], hit["unread"]) == ("A.__getitem__", ["tasks"], False)
    fragment = SimpleNamespace(censuses=[C.census_json(stamp)], loggers=[], print_sites=[])
    assert census_premise_of(fragment, "uncalled-code-writes-no-followed-row") == C.BROKEN
    assert census_boundary_of(fragment, "uncalled-code-writes-no-followed-row") == (
        "module-bodies", "unknown-bases", "computed-names", "exec-eval", "outside-the-pin", "test-modules")  # fmt: skip
