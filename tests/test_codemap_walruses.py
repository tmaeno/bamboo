"""Where a ``:=`` binds, as core.reaching and FlowView read it: where Python evaluates it, in the order it evaluates a
statement's parts, and beside the earlier value where it may go unevaluated.  Each source is a def ``f``; the answers
were held against real runs of random defs (2026-12-24)."""

import ast
import itertools

import pytest

from bamboo.codemap.core.corpus import read_modules, span_of
from bamboo.codemap.core.flowview import FlowView, ViewError
from bamboo.codemap.core.keys import DefKey, Module, Span
from bamboo.codemap.core.pathcond import attach_parents
from bamboo.codemap.core.reaching import in_evaluation_order, reaching, reaching_exit
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")


#: ``:=`` in every place an expression has, after ``x = 0`` and before ``return x``: (the line, whether 0 may be read).
WALRUSES = {
    "an if's test": ("if (x := 1): pass", False),
    "the first operand of an and": ("if (x := 1) and p(): pass", False),
    "a later operand of an and": ("if p() and (x := 1): pass", True),
    "a later operand of an or": ("p() or (x := 1)", True),
    "an and inside an and": ("if p() and (p() and (x := 1)): pass", True),
    "a conditional expression's test": ("y = 2 if (x := 1) else 3", False),
    "a conditional expression's branch": ("y = 2 if p() else (x := 1)", True),
    "the second part of a comparison": ("y = p() < (x := 1)", False),
    "the third part of a comparison": ("y = p() < p() < (x := 1)", True),
    "a comprehension's element": ("y = [(x := 1) for i in r()]", True),
    "a comprehension's condition": ("y = [i for i in r() if (x := 1)]", True),
    "an assert's test": ("assert (x := 1)", False),
    "a call's argument": ("y = str((x := 1))", False),
    "a call's argument, an or": ("y = str(p() or (x := 1))", True),
    "a while's test": ("while (x := 1): break", False),
    "a while's test, an and": ("while p() and (x := 1): break", True),
    "a for's iterable": ("for i in str((x := 1)): pass", False),
    "a lambda's default": ("y = lambda a=(x := 1): a", False),
    "two of a statement, one surely": ("y = (p() and (x := 1), (x := 1))", False),
}


@pytest.mark.parametrize("kind", WALRUSES)
def test_a_walrus_its_statement_may_skip_leaves_the_earlier_value(kind):
    """``p() and (x := 1)`` read as if it always ran forgot what x held before."""
    line, earlier = WALRUSES[kind]
    source = f"def f(p, r):\n    x = 0\n    {line}\n    return x\n"
    view = FlowView(read_modules([(M, source.encode())]))
    (last,) = [one for one in ast.walk(view.index.trees[M]) if isinstance(one, ast.Return)]
    assert isinstance(last.value, ast.Name)
    reached = view.expr_of(span_of(M, last.value)).bindings
    values = {ast.unparse(view._expr(one)) for one in map(view.value_of, reached) if isinstance(one, Span)}
    assert values == ({"0", "1"} if earlier else {"1"})


def test_a_walrus_in_a_for_s_iterable_runs_once_so_a_pass_s_own_write_is_read_by_the_next():
    view = FlowView(read_modules([(M, b"""def f(r, use):
    for i in (x := r()):
        use(x)
        x = 2
    return x
""")]))
    first, last = sorted((one for one in ast.walk(view.index.trees[M]) if isinstance(one, ast.Name)
                          and one.id == "x" and isinstance(one.ctx, ast.Load)), key=lambda one: one.lineno)  # fmt: skip
    assert {one.stmt.line for one in view.expr_of(span_of(M, first)).bindings} == {2, 4}
    assert {one.stmt.line for one in view.expr_of(span_of(M, last)).bindings} == {2, 4}  # no pass, or some


#: What each ``use(x)`` may read after ``x = 0``, in the order of the source: a write by what it gives ("0", "1", ..)
#: or by the kind of its statement.  Held against real runs (random defs, 2026-12-24: no write missed).
WHERE_A_WALRUS_BINDS = {
    "a return's, read by its finally": (
        "try:\n        return p((x := 1))\n    finally:\n        use(x)", [{"0", "1"}]),
    "bound before the raise that a handler takes": (
        "try:\n        p((x := 1), p())\n    except ValueError:\n        use(x)", [{"0", "1"}]),
    "a for's iterable, before a raise": (
        "try:\n        for i in p((x := 1)):\n            pass\n    except ValueError:\n        use(x)", [{"0", "1"}]),
    "a while's test, before a raise": (
        "try:\n        while p((x := 1)):\n            x = 2\n    except ValueError:\n        use(x)",
        [{"0", "1", "2"}]),
    "a match's subject, where no case matched": (
        "match p((x := 1)):\n        case 1:\n            pass\n    use(x)", [{"1"}]),
    "a match's subject, before a raise": (
        "try:\n        match p((x := 1)):\n            case _:\n                x = 2\n"
        "    except ValueError:\n        use(x)",
        [{"0", "1"}]),
    "a guard that failed": (
        "match p():\n        case 1 if (x := 1):\n            pass\n    use(x)", [{"0", "1"}]),
    "a guard that raised": (
        "try:\n        match p():\n            case 1 if p((x := 1)):\n                pass\n    except ValueError:\n"
        "        use(x)", [{"0", "1"}]),
    "a guard, read in its case": ("match p():\n        case 1 if (x := 1):\n            use(x)", [{"1"}]),
    "an earlier guard, read by a later one": (
        "match p():\n        case 1 if (x := 1):\n            pass\n        case _ if use(x):\n            pass",
        [{"0", "1"}]),
    "a capture, read by its guard": ("match p():\n        case x if use(x):\n            pass", [{"Match"}]),
    "an earlier case's capture, read by a later guard": (
        "match p():\n        case [x] if p():\n            pass\n        case _ if use(x):\n            pass",
        [{"0", "Match"}]),
    "a capture whose case matched is read by no later guard": (
        "match p():\n        case [x]:\n            pass\n        case _ if use(x):\n            pass", [{"0"}]),
    "a capture whose guard failed, read by a later case": (
        "match p():\n        case x if p():\n            pass\n        case _:\n            use(x)", [{"0", "Match"}]),
    # one way too many: in a case that captures nothing the match is a write as a statement still (below)
    "another case's capture": (
        "match p():\n        case 1:\n            use(x)\n        case x:\n            pass", [{"0", "Match"}]),
    "a case that captures another name": (
        "match p():\n        case [y]:\n            use(x)\n        case x:\n            pass", [{"0", "Match"}]),
    "a conditional expression's test, then its branch": ("y = p((x := 1), use(x)) if (x := 2) else 0", [{"1"}]),
    "an assignment's value, then its target": ("p[(x := 1)] = (x := 2)\n    use(x)", [{"1"}]),
    "a comprehension's condition, then its element": ("y = [p((x := 1), use(x)) for i in p() if (x := 2)]", [{"1"}]),
    "a dict comprehension's condition, key and value": (
        "y = {(x := 1): p((x := 2), use(x)) for i in p() if (x := 3)}", [{"2"}]),
    "a with's later item": ("with p() as x, p((x := 1)):\n        use(x)", [{"With", "1"}]),
    "a with's first item": ("with p((x := 1)) as x:\n        use(x)", [{"With"}]),
    "a while's test, each time": ("while (x := 1):\n        use(x)\n        x = 2", [{"1"}]),
    "an assert's message, before the raise alone": (
        "try:\n        assert p(), (x := 1)\n        use(x)\n    except AssertionError:\n        use(x)",
        [{"0"}, {"0", "1"}]),
    "what a handler catches, its body and a later handler's": (
        "try:\n        p()\n    except (x := p()):\n        use(x)\n    except ValueError:\n        use(x)",
        [{"p()"}, {"p()"}]),
    "a name read where a handler says what it catches, before its :=": (
        "try:\n        p()\n    except p(use(x), (x := p())):\n        pass", [{"0"}]),
    "a name read where a handler says what it catches, after the body": (
        "try:\n        x = 2\n        p()\n    except p(use(x)):\n        pass", [{"2"}]),
    "what a handler catches, where none matched": (
        "try:\n        try:\n            p()\n        except (x := p()):\n            pass\n"
        "    except ValueError:\n        use(x)",
        [{"0", "p()"}]),
    "a with's item is not what its body writes": (
        "with p((x := 1)):\n        use(x)\n        x = p((x := 2))", [{"1"}]),
    # the side of a test that says which of its parts ran
    "an and, true and false": ("if p() and (x := 1):\n        use(x)\n    else:\n        use(x)", [{"1"}, {"0", "1"}]),
    "an or, true and false": ("if p() or (x := 1):\n        use(x)\n    else:\n        use(x)", [{"0", "1"}, {"1"}]),
    "a not of an and": ("if not (p() and (x := 1)):\n        use(x)\n    else:\n        use(x)", [{"0", "1"}, {"1"}]),
    "an and in an or": (
        "if p() or p() and (x := 1):\n        use(x)\n    else:\n        use(x)", [{"0", "1"}, {"0", "1"}]),
    "an or in an and": ("if (p() or (x := 1)) and (x := 2):\n        use(x)\n    else:\n        use(x)",
                        [{"2"}, {"1", "2"}]),
    "a chained comparison": (
        "if p() < p() < (x := 1):\n        use(x)\n    else:\n        use(x)", [{"1"}, {"0", "1"}]),
    "a conditional expression as a test": (
        "if (p() and (x := 1)) if p() else (x := 2):\n        use(x)\n    else:\n        use(x)",
        [{"1", "2"}, {"0", "1", "2"}]),
    "the value of a := as a test": (
        "if (y := p() and (x := 1)):\n        use(x)\n    else:\n        use(x)", [{"1"}, {"0", "1"}]),
    "an and in a call says nothing of its parts": ("if p(p() and (x := 1)):\n        use(x)", [{"0", "1"}]),
    "an and inside an and": ("if (p() and (x := 1)) and p():\n        use(x)", [{"1"}]),
    "a conditional expression whose test holds the and": (
        "if p() if p() and (x := 1) else (x := 2):\n        use(x)", [{"1", "2"}]),
    "a while's or, and what follows": ("while p() or (x := 1):\n        pass\n    use(x)", [{"1"}]),
    "a comprehension, after it": ("y = [(x := 1) for i in p() if (x := 2)]\n    use(x)", [{"0", "1", "2"}]),
    "a dict comprehension, after it": ("y = {(x := 1): (x := 2) for i in p()}\n    use(x)", [{"0", "2"}]),
    "two of a call, before a raise": (
        "try:\n        p((x := 1), (x := 2), p())\n    except ValueError:\n        use(x)", [{"0", "1", "2"}]),
    "a starred argument after a keyword's": ("p(k=(x := 1), *p((x := 2)))\n    use(x)", [{"1"}]),
    "two later items of a with": ("with p(), p((x := 1)), p((x := 2)):\n        use(x)", [{"2"}]),
    "an elif": ("if p():\n        pass\n    elif p() and (x := 1):\n        use(x)\n    else:\n        use(x)",
                [{"1"}, {"0", "1"}]),
    "an and in a while, its body and what follows": (
        "while p() and (x := 1):\n        use(x)\n    use(x)", [{"1"}, {"0", "1"}]),
    "an and in an assert": ("assert p() and (x := 1)\n    use(x)", [{"1"}]),
    "an and in a guard, its case and the next": (
        "match p():\n        case 1 if p() and (x := 1):\n            use(x)\n        case _:\n            use(x)",
        [{"1"}, {"0", "1"}]),
}  # fmt: skip


@pytest.mark.parametrize("kind", WHERE_A_WALRUS_BINDS)
def test_a_walrus_binds_where_python_evaluates_it(kind):
    body, wanted = WHERE_A_WALRUS_BINDS[kind]
    view = FlowView(read_modules([(M, f"def f(p, use):\n    x = 0\n    {body}\n".encode())]))
    uses = sorted((span_of(M, one.args[0]) for one in ast.walk(view.index.trees[M])
                   if isinstance(one, ast.Call) and isinstance(one.func, ast.Name) and one.func.id == "use"),
                  key=lambda one: (one.line, one.col))  # fmt: skip
    held: dict = {one: set() for one in uses}
    for ref in view.bindings_of(DefKey(M, "f")):
        for read in ref.reads:
            if read in held:
                value = view.value_of(ref.binding)
                held[read].add(ast.unparse(view._expr(value)) if isinstance(value, Span)
                               else type(view._binder(ref.binding.stmt)).__name__)  # fmt: skip
    assert [held[one] for one in uses] == wanted


def _parted(source):
    tree = ast.parse(source)
    attach_parents(tree)
    return tree, [one for one in ast.walk(tree) if isinstance(one, ast.NamedExpr)]


def _lines(found):
    return [one.lineno for one in found]


def test_a_match_is_a_statement_too_and_reaches_what_follows_it_whatever_its_cases_capture():
    """order.py hands every statement of a def as a site: can the match run before what its case holds?  (R2174 1)"""
    tree, _none = _parted("def f(v):\n    a = 1\n    match v:\n        case 1:\n            b = 2\n"
                          "        case [2]:\n            return 3\n    d = 4\n")
    first, match, last = tree.body[0].body
    inner, leaves = (case.body[0] for case in match.cases)
    sites = [first, match, inner, leaves]
    for target in (inner, leaves):
        assert reaching(target, [match]) == [match] and _lines(reaching(target, sites, (), sites)) == [2, 3]
    assert reaching(last, [match]) == [match] and _lines(reaching(last, sites, (), sites)) == [2, 3, 5]
    assert _lines(reaching(inner, [first, match])) == [2, 3]  # it kills no name's earlier write there


def test_a_handler_the_run_did_not_enter_is_come_to_by_nothing():
    """Its type is not evaluated and its body does not run (R2174 2)."""
    tree, _none = _parted("def f(f):\n    a = 1\n    try:\n        x = f()\n    except ValueError:\n        y = 2\n"
                          "    except KeyError:\n        z = 3\n")
    first, tried = tree.body[0].body
    one, other = tried.handlers
    assert _lines(reaching(other, [first])) == [2]
    for how in ({"taken": [(tried, "handler", 0)]}, {"raised": [one]}):
        assert _lines(reaching(one, [first], **how)) == [2]
        assert reaching(other, [first], **how) == reaching(other.body[0], [first], **how) == []


def test_what_a_handler_catches_is_read_up_to_the_handler_the_run_entered():
    """A run that entered the second handler evaluated the first one's type before it, and no later one (R2176 1)."""
    tree, _none = _parted("def g(f, x):\n    x = 1\n    try:\n        x = f()\n    except f(x):\n        pass\n"
                          "    except f(x, 2):\n        pass\n    except f(x, 3):\n        pass\n")
    first, tried = tree.body[0].body
    sites = [tree.body[0].args, first, tried.body[0]]
    reads = [handler.type.args[0] for handler in tried.handlers]
    assert [reaching(one, sites) for one in reads] == [[first]] * 3
    for how in ({"taken": [(tried, "handler", 1)]}, {"raised": [tried.handlers[1]]}):
        assert [reaching(one, sites, **how) for one in reads] == [[first], [first], []]
        assert [reaching(one, sites, **how) for one in tried.handlers] == [[], [first], []]


def test_what_an_inner_handler_catches_is_read_where_the_raise_went_on_to_an_outer_one():
    tree, _none = _parted("def g(f, x):\n    try:\n        try:\n            x = f()\n            f()\n"
                          "        except f(x):\n            pass\n    except KeyError:\n        pass\n")
    (outer,) = tree.body[0].body
    (inner,), args = outer.body, tree.body[0].args
    read = inner.handlers[0].type.args[0]
    assert reaching(read, [args, inner.body[0]], raised=outer.handlers) == [args, inner.body[0]]
    assert reaching(inner.handlers[0], [args, inner.body[0]], raised=outer.handlers) == []


def test_a_raise_that_a_suppress_swallowed_is_not_read_where_the_handlers_entered_are_told():
    """They are the raises of the run that its marks show; a ``with`` shows none."""
    tree, _none = _parted("from contextlib import suppress\ndef f(p, x):\n    try:\n        with suppress(OSError):\n"
                          "            x = p()\n        p(x)\n    except ValueError:\n        pass\n")
    (tried,), args = tree.body[1].body, tree.body[1].args
    held, last = tried.body
    assert reaching(last, [args, held.body[0]]) == [args, held.body[0]]
    assert reaching(last, [args, held.body[0]], raised=tried.handlers) == [held.body[0]]


def test_a_return_writes_the_walruses_of_its_value_and_not_itself():
    """What is live where the def returns is what ran before its return; a := of the value is among it (R2174 3)."""
    tree, walruses = _parted("def f(p):\n    a = 1\n    if p:\n        return (x := p)\n    q = 2\n")
    first, branch, last = tree.body[0].body
    sites = [first, branch, branch.body[0], last, *walruses]
    assert reaching_exit(tree.body[0], sites, (), sites) == [first, branch, last, *walruses]


@pytest.mark.parametrize("test, part, reads", [
    ("p and (x := 1)", "body", [False, True]), ("p and (x := 1)", "orelse", [True, True]),
    ("p or (x := 1)", "body", [True, True]), ("p or (x := 1)", "orelse", [False, True])])  # fmt: skip
def test_the_arm_a_reader_says_was_taken_says_which_walrus_ran(test, part, reads):
    tree, walruses = _parted(f"def f(p):\n    x = 0\n    if {test}:\n        pass\n    return x\n")
    first, branch, last = tree.body[0].body
    found = reaching(last, [first, *walruses], taken=[(branch, part, 0)])
    assert [any(one is site for one in found) for site in (first, *walruses)] == reads


def test_a_walrus_of_a_with_whose_later_item_raised_into_its_suppress():
    tree, walruses = _parted("from contextlib import suppress\ndef f(p):\n    x = 0\n"
                             "    with suppress(ValueError), p((x := 1)), p((x := 2)):\n        pass\n    return x\n")
    first, _with, last = tree.body[1].body
    assert reaching(last, [first, *walruses]) == [first, *walruses]


def test_a_walrus_of_a_return_is_live_where_the_def_returns():
    tree = ast.parse("def f(p):\n    x = 0\n    if p:\n        return (x := 1)\n    return x\n")
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            child.parent = node  # type: ignore[attr-defined]
    (func,) = tree.body
    first = func.body[0]
    (walrus,) = [one for one in ast.walk(func) if isinstance(one, ast.NamedExpr)]
    assert reaching_exit(func, [first, walrus]) == [first, walrus]
    assert reaching_exit(func, [first], killers=[walrus]) == [first]
    always = ast.parse("def f():\n    x = 0\n    return (x := 1)\n")
    for node in ast.walk(always):
        for child in ast.iter_child_nodes(node):
            child.parent = node  # type: ignore[attr-defined]
    sites = [one for one in ast.walk(always) if isinstance(one, (ast.Assign, ast.NamedExpr))]
    assert [type(one) for one in reaching_exit(always.body[0], sites)] == [ast.NamedExpr]


#: Statements whose := are named in the order Python evaluates them, a then b then c.
ORDERS = [
    "v = (b := 1) if (a := 1) else (c := 1)",
    "d[(b := 1)] = d[(c := 1)] = (a := 1)",
    "d[(b := 1)]: int = (a := 1)",
    "d[(a := 1)] += (b := 1)",
    "v = [(c := 1) for _ in q if (a := 1) if (b := 1)]",
    "v = {(b := 1): (c := 1) for _ in q if (a := 1)}",
    "v = {(a := 1): (b := 1)}",
    "v = d[(b := 1) if (a := 1) else 0] if (c := 1) else 0",
    "v = g((a := 1), *[(b := 1)], k=(c := 1))",
    "v = (a := 1) < (b := 1) < (c := 1)",
    "v = (b := (a := 1))",
    "v = f'{(a := 1)}{(b := 1)}'",
    "d[(b := 1) if (a := 1) else 0] = d[0]",
]


@pytest.mark.parametrize("line", ORDERS)
def test_walruses_are_ordered_as_python_evaluates_them_however_they_are_handed_in(line):
    tree = ast.parse(line)
    attach_parents(tree)
    nodes = [one for one in ast.walk(tree) if isinstance(one, ast.NamedExpr)]
    wanted = sorted(one.target.id for one in nodes)
    if line.startswith("v = d["):  # the outer test runs first
        wanted = ["c", "a", "b"]
    for handed in itertools.permutations(nodes):
        assert [one.target.id for one in in_evaluation_order(handed)] == wanted


#: After the first statement (line 2) and up to the last, which bindings of x a run may make: (the body, their lines).
BETWEEN = {
    "nothing": ("go()\n    y = 2", []),
    "an assignment": ("go()\n    x = 2", [3]),
    "an assignment on no way to the end": ("go()\n    if y:\n        x = 2\n        return", []),
    "an assignment before the start": ("x = 1\n    go()", []),
    "an assignment before the start, in a loop": ("for i in y:\n        x = 1\n        go()\n        end()", [3]),
    "a :=": ("go()\n    p((x := 2))", [3]),
    "a := bound before its statement raised": (
        "go()\n    try:\n        p((x := 2), q())\n        return\n    except ValueError:\n        pass", [4]),
    "a := in the last statement": ("go()\n    LAST", [3]),
    "an except's name": (
        "go()\n    try:\n        p()\n    except ValueError as x:\n        end()\n        return", [5]),
    "a := of what a handler catches, from the try's body to the handler's": (
        "try:\n        go()\n        p()\n    except (x := p()):\n        end()\n        return", [5]),
    "a for's target": ("go()\n    for x in y:\n        pass", [3]),
    "a match's capture": ("go()\n    match y:\n        case [x]:\n            pass", [3]),
}


@pytest.mark.parametrize("kind", BETWEEN)
def test_bound_between_gives_each_binding_a_run_may_make_on_the_way(kind):
    body, wanted = BETWEEN[kind]
    last = "end((x := 3))" if "LAST" in body else "end()"
    body = body.replace("LAST", last)
    source = f"def f(p, q, y, go, end, x):\n    {body}\n" + ("" if "end(" in body else "    end()\n")
    view = FlowView(read_modules([(M, source.encode())]))
    calls = {one.value.func.id: span_of(M, one) for one in ast.walk(view.index.trees[M]) if isinstance(
        one, ast.Expr) and isinstance(one.value, ast.Call) and isinstance(one.value.func, ast.Name)}  # fmt: skip
    found = view.bound_between(DefKey(M, "f"), "x", calls["go"], calls["end"])
    assert [one.stmt.line for one in found] == wanted


def test_bound_between_refuses_a_name_whose_bindings_are_not_all_the_scope_s():
    view = FlowView(read_modules([(M, b"""def f(go, end):
    global g
    x = 1
    def inner():
        nonlocal x
        x = 2
    go()
    end()
""")]))
    go, end = (span_of(M, one) for one in view.index.trees[M].body[0].body[-2:])
    for name in ("g", "x", "nowhere"):
        with pytest.raises(ViewError):
            view.bound_between(DefKey(M, "f"), name, go, end)
    assert view.bound_between(DefKey(M, "f"), "go", go, end) == ()


#: A statement that may raise with x stored, in ``try: .. / except: use(x)`` after ``x = 0``: is its x read there?
STORED_THEN_RAISED = {
    "x = p()": False,
    "x, y = p()": False,  # the unpacking raises before it stores
    "y, (x, z) = p()": True,  # y may be stored, x not: a flow knows no names, and takes one store for the other
    "x, (y, z) = p()": True,
    "[*x, (y, z)] = p()": True,
    "x = p.y = p()": True,
    "x = y[0] = p()": True,
    "p.y = x = p()": False,
    "x, p.y = p()": True,
    "x += p()": False,
    "x: int = p()": False,
    "for x in p(): pass": True,  # the next turn's next() raises with this one's x
    "for x in p(): break": False,
    "for x, p()[0] in q(): break": True,
    "with p() as x: pass": False,
    "with p() as x, q(): pass": True,
    "with p() as y, q() as x: pass": True,  # as above
    "import x": False,
    "import x, y": True,
    "from p import x": False,
    "from p import x, y": True,
    "del x": False,
    "del x, y": True,
    "del (x, p()[0])": True,
}


@pytest.mark.parametrize("line", STORED_THEN_RAISED)
def test_what_a_statement_stored_before_it_raised_is_read_by_the_handler(line):
    source = f"def f(p, q, y, z, use):\n    x = 0\n    try:\n        {line}\n    except ValueError:\n        use(x)\n"
    view = FlowView(read_modules([(M, source.encode())]))
    (use,) = [span_of(M, one.args[0]) for one in ast.walk(view.index.trees[M])
              if isinstance(one, ast.Call) and isinstance(one.func, ast.Name) and one.func.id == "use"]  # fmt: skip
    read = {ref.binding.stmt.line for ref in view.bindings_of(DefKey(M, "f"))
            if ref.binding.name == "x" and use in ref.reads}  # fmt: skip
    assert read == ({2, 4} if STORED_THEN_RAISED[line] else {2})


@pytest.mark.parametrize("line, part_way", [
    ("del y[0]", False), ("del y.a", False), ("del (y[0],)", False), ("del y[0], y[1]", True), ("del (x, y[0])", True),
    # an attribute's or an element's store counts as a name's does (R2187 1)
    ("y.a = y[0] = x()", True), ("y[0], y.a = x()", True), ("y.a, y.b = x()", True), ("y.a = x = y()", False),
    ("y.a = x()", False), ("(y.a,) = x()", False), ("y.a, (x, z) = y()", True), ("y[0] += x()", False)])
def test_a_statement_that_raised_had_stored_what_it_stores_before_its_last_store(line, part_way):
    tree, _none = _parted(f"def f(x, y):\n    a = 1\n    try:\n        {line}\n    except KeyError:\n        pass\n")
    first, tried = tree.body[0].body
    assert reaching(tried.handlers[0], [first, tried.body[0]], (), [first]) == [first, *tried.body[:part_way]]


def test_bound_between_in_one_turn_of_a_loop():
    """The querier's need: a print may stand before or after what it tells of, in the same turn."""
    view = FlowView(read_modules([(M, b"""def f(rows, log, record):
    for tid in rows:
        log(tid)
        if tid:
            tid = tid + 1
            continue
        record(tid)
    log(0)
""")]))
    loop = view.index.trees[M].body[0].body[0]
    log, test, record = (span_of(M, loop.body[at]) for at in (0, 1, 2))
    after, region, f = span_of(M, view.index.trees[M].body[0].body[1]), span_of(M, loop), DefKey(M, "f")

    def lines(start, to, **how):
        return [one.stmt.line for one in view.bound_between(f, "tid", start, to, **how)]

    assert lines(log, record) == [2, 5]  # the next turn binds it, at the loop's head or at its end
    assert lines(log, record, region=region) == []
    assert lines(record, log) == [2, 5] and lines(record, log, region=region) == []  # 5: past one log, to the next
    assert lines(test, log, region=region) == []
    for start, to in ((log, after), (after, log)):
        with pytest.raises(ViewError):
            view.bound_between(f, "tid", start, to, region=region)
    with pytest.raises(ViewError):
        view.bound_between(f, "tid", log, record, region=test)


def test_bound_between_gives_what_a_compound_statement_binds_while_it_runs():
    """A name read in its test, or in what its handler catches, may be bound in it by then."""
    view = FlowView(read_modules([(M, b"""def f(go, p):
    x = go()
    try:
        x = 1
        p((x := 2))
    except p(x):
        x = 3
    except ValueError as x:
        pass
""")]))
    first, tried = view.index.trees[M].body[0].body
    found = view.bound_between(DefKey(M, "f"), "x", span_of(M, first), span_of(M, tried))
    assert [one.stmt.line for one in found] == [4, 5, 7, 8]


def test_bound_between_a_statement_that_binds_and_the_places_it_refuses():
    view = FlowView(read_modules([(M, b"""def f(go, end, y):
    for i in y:
        x = 1
        go()
        x = end(x)
    if y:
        go()
        end()

def g(go):
    go()
""")]))
    f, tree = DefKey(M, "f"), view.index.trees[M]
    loop, branch = tree.body[0].body
    first, go, end = (span_of(M, one) for one in loop.body)

    def lines(start, to, **how):
        return [one.stmt.line for one in view.bound_between(f, "x", start, to, **how)]

    assert lines(first, end) == [3, 5]  # the turn after: made by the end itself, and again at the top
    assert lines(go, end, region=span_of(M, loop)) == []  # neither the one before the start nor the end's own
    inside, last = (span_of(M, one) for one in branch.body)
    for start, to, region in ((span_of(M, tree.body[1].body[0]), last, None), (inside, span_of(M, tree.body[1]), None),
                              (inside, last, span_of(M, branch))):  # fmt: skip
        with pytest.raises(ViewError):  # another def's statement; a region that is no loop
            view.bound_between(f, "x", start, to, region=region)
