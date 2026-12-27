"""The calls that run a statement, laid out by their def's parameters or refused (bamboo.codemap.panda.runnerargs), and
the one way a file becomes a tree (bamboo.codemap.core.trees)."""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path

import pytest

import bamboo.codemap
import bamboo.codemap.panda.view  # noqa: F401  -- registers the rule for a reader's trees
from bamboo.codemap.core import trees
from bamboo.codemap.core.astwalk import of_kinds, walk
from bamboo.codemap.core.calls import own_nodes
from bamboo.codemap.core.flowview import read_pin
from bamboo.codemap.core.keys import Corpus
from bamboo.codemap.core.pathcond import attach_parents
from bamboo.codemap.panda import runnerargs
from bamboo.codemap.panda.runnerargs import UnreadRunnerCalls, lay

_CURSOR = """\
class Cursor:
    def execute(self, sql, varDict=None, cur=None): ...
    def executemany(self, sql, params): ...


"""


def _laid(source: str, base: str = _CURSOR) -> tuple[ast.Module, runnerargs.Laid]:
    tree = ast.parse(base + textwrap.dedent(source))
    return tree, lay({"m.py": tree})


def _last(tree: ast.Module) -> str:
    return ast.unparse(tree).splitlines()[-1].strip()


def _why(source: str, base: str = _CURSOR) -> str:
    with pytest.raises(UnreadRunnerCalls) as raised:
        _laid(source, base)
    return str(raised.value)


@pytest.mark.parametrize("call, read", [
    ("c.execute(S, B)", "c.execute(S, B)"),
    ("c.execute(S)", "c.execute(S)"),
    ("c.execute(sql=S, varDict=B)", "c.execute(S, B)"),
    ("c.execute(varDict=B, sql=S)", "c.execute(S, B)"),
    ("c.execute(S, varDict=B)", "c.execute(S, B)"),
    ("c.execute(sql=S)", "c.execute(S)"),
    ("c.execute(sql=S, cur=C)", "c.execute(S, cur=C)"),
    ("c.execute(S, cur=C)", "c.execute(S, cur=C)"),
    ("c.execute(cur=C, varDict=B, sql=S)", "c.execute(S, B, cur=C)"),
    ("c.execute(S, B, cur=C)", "c.execute(S, B, cur=C)"),
    ("c.execute(S, B, *C)", "c.execute(S, B, *C)"),
    ("c.execute(S, B, **C)", "c.execute(S, B, **C)"),
    ("c.executemany(params=B, sql=S)", "c.executemany(S, B)"),
    ("c.execute(sql=text(), varDict=binds())", "c.execute(text(), binds())"),
    ("c.execute(varDict=B, sql=text())", "c.execute(text(), B)"),
    ("c.execute()", "c.execute()"),
    # turned round, what one does cannot reach the other
    ("c.execute(varDict=binds(), sql=S)", "c.execute(S, binds())"),
    ("c.execute(varDict=binds(), sql='x' + S + C)", "c.execute('x' + S + C, binds())"),
    ("c.execute(varDict=self.B, sql=self.S[0])", "c.execute(self.S[0], self.B)"),
    # in the order of the parameters, nothing is turned round
    ("c.execute(sql=self.S, varDict=self.binds())", "c.execute(self.S, self.binds())"),
    ("c.execute(sql=(n := S), varDict=n)", "c.execute((n := S), n)"),
    ("c.execute(varDict=B, sql=S, cur=self.make(self.C))", "c.execute(S, B, cur=self.make(self.C))"),
])  # fmt: skip
def test_a_keyword_stands_where_python_binds_it(call, read):
    tree, found = _laid(f"def f(c):\n    {call}")
    assert _last(tree) == read
    assert bool(found.changed) is (call != read)
    assert lay({"m.py": tree}).changed == [] and _last(tree) == read  # laid out once, it stays


@pytest.mark.parametrize("body, why", [
    ("c.execute(*S)", "a spread where"),
    ("c.execute(S, *B)", "a spread where"),
    ("c.execute(**S)", "a spread of keywords"),
    ("c.execute(S, **B)", "a spread of keywords"),
    ("c.execute(statement=S)", "no method of the name takes the call"),
    ("c.execute(S, sql=B)", "no method of the name takes the call"),
    ("c.execute(varDict=B)", "no statement among the arguments"),
    ("c.execute(varDict=binds(), sql=text())", "in another order"),
    ("c.execute(varDict=(n := B), sql=text())", "in another order"),
    ("c.execute(cur=make(), sql=text())", "in another order"),
    ("c.execute(varDict=self.make(), sql=self.sql)", "in another order"),
    ("c.execute(varDict=self.binds, sql=self.make())", "in another order"),
    ("c.execute(varDict=make(), sql=S[0])", "in another order"),
    ("c.execute(varDict=make(m), sql='x' + '%s' % m)", "in another order"),
    ("c.execute(varDict=make(m), sql=S + self.sql)", "in another order"),
    ("c.execute(varDict=make(m), sql=self.sql + S)", "in another order"),
    ("c.execute(varDict=(x := B), sql=S)", "in another order"),
    ("c.execute(varDict=x, sql=(x := S))", "in another order"),
    ("c.execute(cur=make(), varDict=B, sql=self.sql)", "in another order"),
    ("run = c.execute", "execute taken as a value"),
    ("c.execute = run", "execute taken as a value"),
    ("return c.execute", "execute taken as a value"),
    ("getattr(c, 'execute')(S, B)", "execute by getattr"),
    ("c.__getattribute__('execute')(S, B)", "execute by __getattribute__"),
    ("object.__getattribute__(c, 'execute')(S, B)", "execute by __getattribute__"),
    ("methodcaller('execute', S)(c)", "execute by methodcaller"),
    ("operator.attrgetter('execute')(c)(S)", "execute by attrgetter"),
    ("Cursor.execute(c, S, B)", "execute called through its class"),
    ("Cursor.execute(c, sql=S)", "execute called through its class"),
    ("m.Cursor.execute(c, S, B)", "execute called through its class"),
    ("type(c).execute(c, S, B)", "execute called through its class"),
])  # fmt: skip
def test_what_cannot_be_laid_out_stops_the_build_with_its_place(body, why):
    found = _why(f"def f(c):\n    {body}")
    assert why in found and "m.py:7 " in found


def test_a_class_method_is_called_through_its_class():
    source = "class D:\n    @classmethod\n    def go(cls, q, v):\n        cls.cur.execute(q, v)\ndef f():\n    D.go(v=B, q=S)"
    assert _last(_laid(source)[0]) == "D.go(S, B)"


def test_a_class_by_another_name_is_a_class():
    assert "through its class" in _why("from m import Cursor as K\ndef f(c):\n    K.execute(c, S, B)")


def test_a_refused_call_is_as_it_was():
    tree = ast.parse(_CURSOR + "def f(c):\n    c.execute(varDict=binds(), sql=text())")
    with pytest.raises(UnreadRunnerCalls):
        lay({"m.py": tree})
    assert _last(tree) == "c.execute(varDict=binds(), sql=text())"


_GO = "class D:\n    def go(self, q, v):\n        self.cur.execute(varDict=v, sql=q)\n"


def test_a_def_handing_its_parameter_on_by_keyword_is_a_runner_and_its_calls_are_laid_out():
    tree, found = _laid(_GO + "    def on(self, a, b):\n        self.go(v=b, q=a)\ndef f(d):\n    d.on(b=B, a=S)")
    assert _last(tree) == "d.on(S, B)" and {"go", "on"} <= found.runners.keys()
    assert found.changed == ["m.py:8", "m.py:10", "m.py:12"]


def test_only_the_methods_python_would_bind_the_call_to_say_the_place():
    other = "class E:\n    def go(self, {}):\n        self.cur.execute(q, v)\n"
    use = "def f(d):\n    d.go(q=S, v=B)"
    assert _last(_laid(_GO + other.format("q, v, w=None") + use)[0]) == "d.go(S, B)"
    assert _last(_laid(_GO + other.format("v, x") + use)[0]) == "d.go(S, B)"  # takes no q: the call is not its
    assert "the place of the keyword" in _why(_GO + other.format("v, q") + use)
    assert "the place of the keyword" in _why(_GO + other.format("q, **more") + use)


def test_a_method_taking_any_keyword_says_no_place():
    base = "class Cursor:\n    def execute(self, sql, **more): ...\n"
    assert _last(_laid("def f(c):\n    c.execute(sql=S)", base)[0]) == "c.execute(S)"
    assert "the place of the keyword varDict" in _why("def f(c):\n    c.execute(sql=S, varDict=B)", base)
    assert "no method of the name takes the call" in _why("def f(c):\n    c.execute(S, sql=B)", base)
    # one that has no place for the argument the call gives does not take the call
    assert _last(_laid(_GO + "class E:\n    def go(self, **more): ...\ndef f(d):\n    d.go(S, v=B)")[0]) == "d.go(S, B)"


def test_keywords_to_a_static_runner_are_refused():
    assert "static method" in _why(
        "class D:\n    @staticmethod\n    def go(cur, q):\n        cur.execute(q)\ndef f(d):\n    d.go(cur=C, q=S)")


def test_a_runner_by_another_name_in_its_class_is_refused():
    assert "go taken as a value in its class's body" in _why(_GO + "    run = go")
    assert "go taken as a value in its class's body" in _why(_GO + "    run = partialmethod(go, S)")
    _laid(_GO + "    def other(self, go):\n        return go")  # a name of its own
    _laid("class D:\n    go = None\n    def go(self, q):\n        self.cur.execute(q)")


def test_a_plain_function_running_what_it_is_handed_is_refused():
    assert "go, a plain function" in _why("def go(cur, q):\n    cur.execute(q)")
    assert "inner, a plain function" in _why(
        "class D:\n    def f(self):\n        def inner(q):\n            self.cur.execute(q)")
    # of a runner's name, it runs a text of its own: no runner
    _laid("def execute(cmd, log):\n    log.info(cmd)\n    cur.execute('SELECT 1 FROM t')")
    _laid("class D:\n    if X:\n        def go(self, q):\n            self.cur.execute(q)")


@pytest.mark.parametrize("head", [
    "def go(self, v, q)", "def go(self, *, q)", "def go(self, v, /, q)", "async def go(self, v, q)",
    "@staticmethod\n    def go(cur, q)", "@classmethod\n    def go(cls, v, q)"])  # fmt: skip
def test_a_statement_handed_past_the_first_argument_is_refused(head):
    assert "go runs a statement that is not its first argument" in _why(
        f"class D:\n    {head}:\n        self.cur.execute(q)\ndef f(d):\n    d.go(1, S)")


@pytest.mark.parametrize("head", ["def go(self, q, v)", "def go(self, q, /, v)", "@staticmethod\n    def go(q, v)",
                                  "@classmethod\n    def go(cls, q, v)"])  # fmt: skip
def test_a_statement_handed_first_is_read(head):
    assert "go" in _laid(f"class D:\n    {head}:\n        self.cur.execute(q, v)")[1].runners


def test_a_def_running_a_statement_of_its_own_is_no_runner():
    assert "go" not in _laid("class D:\n    def go(self, q):\n        self.cur.execute('SELECT 1 FROM t', q)")[1].runners


def test_a_runner_handed_to_a_call_is_let_by_for_the_reader_that_follows_it():
    _tree, found = _laid("def f(c):\n    use(c.execute, 1)\n    use(run=c.execute)")
    assert [(one.path, one.call.lineno, ast.unparse(one.runner)) for one in found.handed] == [
        ("m.py", 7, "c.execute"), ("m.py", 8, "c.execute")]  # fmt: skip


def test_the_answer_of_a_getattribute_is_let_by_and_counted():
    source = """\
    class Dumper:
        def my_execute(self, sql, var=None):
            return self.cursor.execute(sql, var)
        def __getattribute__(self, name):
            if name == "execute":
                return {}
            return object.__getattribute__(self, name)
    """
    _tree, found = _laid(source.format('object.__getattribute__(self, "my_execute")'))
    assert found.answered == ["m.py:11"] and found.unnamed == ["m.py:12"]
    assert "my_execute by __getattribute__" in _why(source.format('wrap(object.__getattribute__(self, "my_execute"))'))
    assert "my_execute by __getattribute__" in _why(source.format('object.__getattribute__(self.cursor, "my_execute")'))
    assert "my_execute by __getattribute__" in _why(source.format('object.__getattribute__(name, "my_execute")'))
    assert "my_execute by __getattribute__" in _why(
        source.format('object.__getattribute__(self, "my_execute")').replace("def __getattribute__", "def look"))


def test_a_lookup_whose_name_is_not_written_is_counted():
    _tree, found = _laid("def f(c, n):\n    getattr(c, n)(S)\n    getattr(*n)\n    getattr(c)\n    methodcaller(n)\n    getattr(c, 'x')")
    assert sorted(found.unnamed) == ["m.py:10", "m.py:7", "m.py:8", "m.py:9"]


def test_the_walks_held_of_a_tree_and_the_parents_are_those_of_the_tree_laid_out():
    tree = ast.parse(_CURSOR + "def f(c):\n    c.execute(sql=S, varDict=B)")
    attach_parents(tree)
    func = tree.body[-1]
    assert any(isinstance(one, ast.keyword) for one in walk(tree)) and any(
        isinstance(one, ast.keyword) for one in own_nodes(func))  # fmt: skip
    assert of_kinds(tree, (ast.keyword,))
    lay({"m.py": tree})
    assert not any(isinstance(one, ast.keyword) for one in walk(tree)) and not of_kinds(tree, (ast.keyword,))
    assert not any(isinstance(one, ast.keyword) for one in own_nodes(func))
    call = next(one for one in walk(func) if isinstance(one, ast.Call))
    assert all(one.parent is call for one in call.args)  # type: ignore[attr-defined]


# --- the one way a file becomes a tree -------------------------------------------------------------------------------

_SOURCE = _CURSOR + "def f(c):\n    c.execute(sql=S, varDict=B)\n"


def test_a_readers_trees_are_laid_out(tmp_path: Path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "m.py").write_text(_SOURCE)
    pinned = read_pin(tmp_path, [{"system": "s", "distribution": "d", "packages": ["pkg"]}])
    assert [_last(tree) for tree in pinned.trees.values()] == ["c.execute(S, B)"]
    assert Corpus("s", "d") in {one.corpus for one in pinned.trees}


def test_a_copy_of_a_tree_is_the_tree_with_nothing_of_the_first_in_it():
    tree = ast.parse(_SOURCE)
    attach_parents(tree)
    made = trees.copied(tree)
    assert ast.dump(made, include_attributes=True) == ast.dump(tree, include_attributes=True)
    first = {id(one) for one in ast.walk(tree) if not isinstance(one, ast.expr_context)}
    assert not first & {id(one) for one in ast.walk(made)}
    contexts = [{id(one) for one in ast.walk(each) if isinstance(one, ast.expr_context)} for each in (tree, made)]
    assert contexts[0] == contexts[1]  # one of each in the interpreter, as Python's own trees have them
    assert not any(hasattr(one, "parent") for one in ast.walk(made) if not isinstance(one, ast.expr_context))


#: Where the map parses otherwise: the text of a def already read, and a shape it holds a def to.
_NO_FILES = {("core/trees.py", "parse"), ("panda/columnmethods.py", "body_hash"), ("core/classes.py", "_none_as_null")}


def test_no_other_reader_parses_a_file():
    """A tree made elsewhere would miss what is laid on the corpus's trees: its reader would drop a call the others
    read."""
    root = Path(bamboo.codemap.__file__).parent
    found = set()
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text())
        attach_parents(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or ast.unparse(node.func) not in ("ast.parse", "compile", "builtins.compile"):
                continue
            if any(key.arg == "mode" and ast.unparse(key.value) == "'eval'" for key in node.keywords):
                continue
            at = node
            while not isinstance(at, (ast.FunctionDef, ast.Module)):
                at = at.parent  # type: ignore[attr-defined]
            found.add((path.relative_to(root).as_posix(), getattr(at, "name", "")))
    assert found == _NO_FILES
