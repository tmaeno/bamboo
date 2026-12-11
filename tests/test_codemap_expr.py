"""Expr (spec 7.2, v0.35) and FlowView.expr_of: 7.6a's design (x13_cx/p226/design_76a.md draft 3) section 2."""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import expr as E
from bamboo.codemap.core import view
from bamboo.codemap.core.keys import Binding, Module
from tests.codemap_roots import FIXTURE, fixture_roots

PACKAGE = "pkg"
MODULE = Module(FIXTURE, f"{PACKAGE}/m.py")

_SOURCE = """\
D = 1

def deco(f):
    return f

@deco
def target(x, flag, v=D):
    a = x
    if flag:
        x = None
    b = x
    c = -1
    d = [y for y in v]
    e = (n := len(v))
    g = f"{x!r:>5} and {flag}"
    h = deco(*v, **{"k": 1}, z=2)[1:2]
    i = 1j
    j = flag if x else not flag
    k = x is None and not (x is None) or a in (1, 2) and {3} != {"s": v}
    return a, b, c, d, e, g, h, i, j, k, n
"""


def _setup(tmp_path: Path) -> view.FlowView:
    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(textwrap.dedent(_SOURCE))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    return view.FlowView(calls.index)


def _value(flow: view.FlowView, line: int):
    """The Expr of the assignment's value at *line*, and the ast node it was built from."""
    tree = flow.index.trees[MODULE]
    (node,) = [one.value for one in ast.walk(tree) if isinstance(one, (ast.Assign, ast.Return)) and one.lineno == line]
    return flow.expr_of(flow._span(node)), node


def test_every_assigned_value_renders_as_unparse_gives_it(tmp_path):
    """render is ast.unparse of the rebuilt node: equal at every value of the fixture (and, by the build's check, at
    every expression of pins s / d / j)."""
    flow = _setup(tmp_path)
    tree = flow.index.trees[MODULE]
    values = [one.value for one in ast.walk(tree) if isinstance(one, (ast.Assign, ast.Return))]
    assert len(values) == 14
    for node in values:
        assert E.render(flow.expr_of(flow._span(node))) == ast.unparse(node), node.lineno


def test_a_name_holds_every_binding_of_its_scope_reaching_the_read(tmp_path):
    """v0.35: ``a = x`` reads the parameter alone; ``b = x`` reads the parameter and ``x = None`` (bound again under
    ``if flag``).  ``binding`` is set only where one reaches."""
    flow = _setup(tmp_path)
    a, _ = _value(flow, 8)
    b, _ = _value(flow, 11)
    assert isinstance(a, E.Name) and isinstance(b, E.Name)
    (parameter,) = a.bindings
    assert a.binding == parameter and parameter.name == "x" and parameter.stmt.line == 7
    assert len(b.bindings) == 2 and b.binding is None
    assert {one.stmt.line for one in b.bindings} == {7, 10}


def test_a_default_and_a_decorator_are_read_in_the_scope_the_def_runs_in(tmp_path):
    """``v=D`` and ``@deco`` run where the def statement runs: their Names hold the module's bindings."""
    flow = _setup(tmp_path)
    tree = flow.index.trees[MODULE]
    func = next(one for one in ast.walk(tree) if isinstance(one, ast.FunctionDef) and one.name == "target")
    default = flow.expr_of(flow._span(func.args.defaults[0]))
    decorator = flow.expr_of(flow._span(func.decorator_list[0]))
    assert isinstance(default, E.Name) and [one.stmt.line for one in default.bindings] == [1]
    assert isinstance(decorator, E.Name) and [one.stmt.line for one in decorator.bindings] == [3]


def test_nothing_is_folded(tmp_path):
    """``-1`` stays a UnaryOp on a Constant (the querier's point: ORIGIN reads an expression's kind)."""
    flow = _setup(tmp_path)
    c, _ = _value(flow, 12)
    assert c == E.UnaryOp("USub", E.Constant(1, "int", c.operand.span), c.span)


def test_other_holds_its_ast_type_and_its_text(tmp_path):
    """A comprehension, a starred value and a complex literal are Other, with ast.unparse's text for display."""
    flow = _setup(tmp_path)
    d, _ = _value(flow, 13)
    h, _ = _value(flow, 16)
    i, _ = _value(flow, 17)
    assert isinstance(d, E.Other) and (d.ast_type, d.text) == ("ListComp", "[y for y in v]")
    assert isinstance(h, E.Subscript) and isinstance(h.value, E.Call)
    call = h.value
    assert isinstance(call.args[0], E.Other) and call.args[0].ast_type == "Starred"
    assert [one.arg for one in call.keywords] == [None, "z"]
    assert call.site is not None and call.site.kind == "call" and call.site.span == call.span
    assert isinstance(h.index, E.Slice)
    assert isinstance(i, E.Other) and (i.ast_type, i.text) == ("Constant", "1j")


def test_a_walrus_binds_its_name_at_itself(tmp_path):
    """``n := len(v)``: the target is the Binding bindings_of gives the ``:=``, and the later read holds it."""
    flow = _setup(tmp_path)
    e, _ = _value(flow, 14)
    assert isinstance(e, E.NamedExpr) and e.target == Binding(e.span, "n")
    returned, _ = _value(flow, 20)
    assert isinstance(returned, E.Container) and returned.kind == "tuple"
    n = returned.elts[-1]
    assert isinstance(n, E.Name) and n.bindings == (e.target,)


def test_an_f_string_is_a_template_of_literals_and_holes(tmp_path):
    flow = _setup(tmp_path)
    g, _ = _value(flow, 15)
    assert isinstance(g, E.Template) and g.style == "fstring"
    first, literal, second = g.parts
    assert isinstance(first, E.Hole) and first.format == "!r:>5" and isinstance(first.value, E.Name)
    assert literal == E.Literal(" and ")
    assert isinstance(second, E.Hole) and second.format == ""


def test_atom_keys_drop_spans_and_keep_bindings(tmp_path):
    """7.2.2: ``x is None`` written twice is one atom with two spans; ``a in (1, 2)`` and the set comparison are
    two more; the same text bound apart would be two keys (a Name keeps its bindings)."""
    flow = _setup(tmp_path)
    k, _ = _value(flow, 19)
    found = E.atoms(k)
    assert [E.render(one.key) for one in found] == ["x is None", "a in (1, 2)", "{3} != {'s': v}"]
    assert [len(one.spans) for one in found] == [2, 1, 1]
    a, _ = _value(flow, 8)
    b, _ = _value(flow, 11)
    assert E.atom_key(a) != E.atom_key(b)
    assert E.atom_key(a).span is None and E.render(E.atom_key(a)) == "x"


def test_an_if_expression_and_a_not_are_built_as_written(tmp_path):
    flow = _setup(tmp_path)
    j, _ = _value(flow, 18)
    assert isinstance(j, E.IfExp) and isinstance(j.orelse, E.UnaryOp) and j.orelse.op == "Not"


_INNER_SOURCE = """\
def shadow(x, v, width):
    f = lambda x: x
    g = [x for x in v]
    s = f"{v:>{width}}"
    return f, g, s
"""


def test_a_read_inside_a_lambda_or_a_comprehension_holds_no_binding(tmp_path):
    """The auditor's Q427: bindings_of does not read a lambda's or a comprehension's own names, so a read there gets
    none (fail closed: unknown) -- not the def's ``x``, which the lambda's parameter and the comprehension's target
    shadow.  The comprehension's iterable ``v`` too, though Python reads it in the def's scope."""
    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(_INNER_SOURCE)
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    flow = view.FlowView(calls.index)
    tree = flow.index.trees[MODULE]
    reads = [one for one in ast.walk(tree) if isinstance(one, ast.Name) and isinstance(one.ctx, ast.Load)]
    lambda_x, comprehension_x, iterable_v = (
        next(one for one in reads if (one.lineno, one.col_offset) == place) for place in ((2, 18), (3, 9), (3, 20))
    )
    for one in (lambda_x, comprehension_x, iterable_v):
        built = flow.expr_of(flow._span(one))
        assert isinstance(built, E.Name) and built.bindings == (), ast.unparse(one)
    returned = flow.expr_of(flow._span(next(one.value for one in ast.walk(tree) if isinstance(one, ast.Return))))
    assert isinstance(returned, E.Container)
    assert all(isinstance(one, E.Name) and len(one.bindings) == 1 for one in returned.elts)


def test_a_nested_format_spec_is_written_from_its_own_parts(tmp_path):
    """Hole.format spells a spec holding a hole as the source does: ``:>{width}``."""
    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(_INNER_SOURCE)
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    flow = view.FlowView(calls.index)
    tree = flow.index.trees[MODULE]
    (node,) = [one.value for one in ast.walk(tree) if isinstance(one, ast.Assign) and one.lineno == 4]
    built = flow.expr_of(flow._span(node))
    assert isinstance(built, E.Template)
    (hole,) = built.parts
    assert isinstance(hole, E.Hole) and hole.format == ":>{width}"
    assert E.render(built) == ast.unparse(node)
