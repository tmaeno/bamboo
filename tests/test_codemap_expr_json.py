"""Expr's JSON form (spec 7.2.1 v0.44, R429 1-4; M1 design 2.10 section 3): to_json / from_json round trips on
objects, the schema's Expr (a pinned copy, its sha256 checked), the refusals from_json plants, and 7.2.2's AtomKey."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import textwrap
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import expr as E
from bamboo.codemap.core import view
from bamboo.codemap.core.keys import (
    AttributeKey,
    Binding,
    DefKey,
    Module,
    SiteKey,
    Span,
)
from tests.codemap_roots import FIXTURE, fixture_roots

PACKAGE = "pkg"
MODULE = Module(FIXTURE, f"{PACKAGE}/m.py")

#: The live keys schema, spec v0.45.34 (handoff/auditor/spec-keys-callsite.schema.json, fixed 2026-12-22), with the
#: BindValues of the provisional supplement v0.45.49: a pinned copy, not a skip-if-missing (R437 7).  A new schema version replaces the file and this hash together.
SCHEMA = Path(__file__).parent / "fixtures" / "spec-keys-callsite.schema.json"
SCHEMA_SHA256 = "4ab50a9265144b834f428af48d119fcd914a603dbef2748b4405840aa8163c94"

_SOURCE = """\
D = 1
B = b"by"

def deco(f):
    return f

class C:
    X = 2

@deco
def target(x, flag, v=D):
    a = x
    if flag:
        x = None
    b = x
    c = -1
    d = [y for y in v]
    e = (n := len(v))
    g = f"{x!r:>5} and {flag:{n}}"
    h = deco(*v, **{"k": 1}, z=2)[1:2:n]
    i = 1j
    j = flag if x else not flag
    k = x is None and not (x is None) or a in (1, 2) and {3} != {"s": v, **v}
    m = [1, 2.5, "s", True, None, ..., B, b"lit", C.X + D * 2, v[0]]
    return a, b, c, d, e, g, h, i, j, k, m, n
"""


def _flow(tmp_path: Path) -> view.FlowView:
    root = tmp_path / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(textwrap.dedent(_SOURCE))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    return view.FlowView(calls.index)


def _values(flow: view.FlowView) -> list[E.Expr]:
    """Every assigned value of the fixture's target, and its return, as the builder makes them."""
    tree = flow.index.trees[MODULE]
    func = next(one for one in ast.walk(tree) if isinstance(one, ast.FunctionDef) and one.name == "target")
    nodes = [one.value for one in ast.walk(func) if isinstance(one, (ast.Assign, ast.Return))]
    return [flow.expr_of(flow._span(node)) for node in nodes if node is not None]


def _kinds(x: object) -> set[str]:
    """The node kinds in *x*, holes' values and specs and a Template's prefix included."""
    found: set[str] = set()
    if isinstance(x, E.Keyword):
        return _kinds(x.value)
    if isinstance(x, E.Hole):
        return _kinds(x.value) | _kinds(x.spec)
    if isinstance(x, tuple):
        return set().union(*(_kinds(one) for one in x)) if x else set()
    if isinstance(x, E.NODES):
        found.add(type(x).__name__)
        for field in x.__dataclass_fields__:  # type: ignore[union-attr]
            found |= _kinds(getattr(x, field))
    return found


def _validator(definition: str) -> jsonschema.Draft202012Validator:
    schema = json.loads(SCHEMA.read_text())
    root = {"$schema": "https://json-schema.org/draft/2020-12/schema", "$defs": schema["$defs"]}
    root["$ref"] = f"#/$defs/{definition}"
    return jsonschema.Draft202012Validator(root)


def _through_text(x: E.Expr) -> E.Expr:
    """to_json, through JSON text, then from_json: what a dump's reader gets back."""
    return E.from_json(json.loads(json.dumps(E.to_json(x))))


def test_the_pinned_schema_is_the_live_v0444_file():
    """R429 1 / R437 7: the copy the tests validate against is the auditor's live file at v0.44.4 (v0.44.1 until the
    hole's optional ``after``, R489)."""
    assert hashlib.sha256(SCHEMA.read_bytes()).hexdigest() == SCHEMA_SHA256


def test_every_value_the_builder_makes_round_trips_on_objects_and_fits_the_schema(tmp_path):
    """R429 1 / 4: each value the builder makes, through to_json, JSON text and from_json, is an equal object (equality
    on objects, not on render), and to_json's output validates against the schema's Expr.  The fixture reaches every
    node kind but a hand-built prefix, which the next test covers."""
    values = _values(_flow(tmp_path))
    kinds = set().union(*(_kinds(one) for one in values))
    assert kinds == {
        "Name", "Attribute", "Constant", "Compare", "BoolOp", "UnaryOp", "BinOp", "Call", "Subscript", "Slice",
        "NamedExpr", "Container", "IfExp", "Template", "Other",
    }  # fmt: skip
    validator = _validator("Expr")
    for one in values:
        assert _through_text(one) == one, E.render(one)
        errors = sorted(validator.iter_errors(E.to_json(one)), key=str)
        assert not errors, (E.render(one), errors[:1])
    # the Name reached by two bindings (x: the parameter and x = None) keeps both, and writes no `binding`
    names = [one for one in values if isinstance(one, E.Name) and one.id == "x" and len(one.bindings) == 2]
    assert names and "binding" not in E.to_json(names[0]) and len(E.to_json(names[0])["bindings"]) == 2


def test_the_hand_built_forms_round_trip_too():
    """The forms the fixture's builder does not make: a Name's ref (a Module, a DefKey, an AttributeKey), an
    Attribute's key, a print record's Template with a prefix and a %-style hole's written format, the Ellipsis, a
    reader-built Call of a table fact carrying the maker call's site (7.2 v0.44)."""
    module = Module(FIXTURE, "pkg/m.py")
    span = Span(module, 3, 4, 3, 9)
    site = SiteKey(span, "call")
    owner = DefKey(module, "C", 0)
    clock = E.Call(E.Name("naive_utcnow"), (), (), site, None)
    mark = E.Template("fstring", (E.Literal("PandaID="), E.Hole(E.Name("PandaID"))))
    forms = [
        E.Name("D", (), module, span),
        E.Name("C", (), owner, span),
        E.Name("X", (), AttributeKey(owner, "X"), span),
        E.Attribute(E.Name("C", (), owner), "X", AttributeKey(owner, "X"), span),
        E.Constant(Ellipsis, "ellipsis", span),
        clock,
        E.Template(
            "percent",
            (
                E.Literal("status="),
                E.Hole(E.Name("status"), written="%s"),
                E.Literal(" n="),
                E.Hole(None, written="%d"),
            ),
            span,
            (E.Literal("method < "), *mark.parts, E.Literal(" > "), E.Hole(clock)),
        ),
    ]
    validator = _validator("Expr")
    for one in forms:
        assert _through_text(one) == one, one
        assert not list(validator.iter_errors(E.to_json(one))), one


def test_render_equal_objects_stay_apart():
    """R429 2: two Names render alike ("x") but are bound apart; each comes back as itself, not as the other."""
    module = Module(FIXTURE, "pkg/m.py")
    one = E.Name("x", (Binding(Span(module, 1, 0, 1, 5), "x"),))
    two = E.Name("x", (Binding(Span(module, 2, 0, 2, 5), "x"),))
    assert E.render(one) == E.render(two) and one != two
    assert _through_text(one) == one and _through_text(two) == two and _through_text(one) != two


def _planted() -> dict[str, Any]:
    """A BinOp's written form, `a + 1`, for the plants."""
    return E.to_json(E.BinOp("Add", E.Name("a"), E.Constant(1, "int")))


@pytest.mark.parametrize(
    "plant, says",
    [
        (lambda d: d.update(node="ListComp"), "unknown node 'ListComp'"),
        (lambda d: d.pop("op"), "missing ['op']"),
        (lambda d: d.update(extra=1), "extra ['extra']"),
        (lambda d: d.update(op="Concat"), "op 'Concat'"),
        (lambda d: d["left"].update(node="Lambda"), "BinOp.left: Lambda: unknown node"),
        (lambda d: d.pop("node"), "no 'node' field"),
    ],
)
def test_from_json_refuses_what_it_does_not_know_naming_the_node(plant, says):
    """R429 2: an unknown node kind, a missing field, an extra field, a value of the wrong kind -- each refused with an
    error naming the node by its path; never an Other."""
    held = _planted()
    plant(held)
    with pytest.raises(E.ExprFormError, match=says.replace("[", r"\[").replace("]", r"\]").replace("(", r"\(")):
        E.from_json(held)


def test_from_json_refuses_a_wrong_binding_a_misspelt_format_a_loose_slice_and_a_sql_template():
    """R429 2: a Name's `binding` must be its one binding; a hole's `format` must spell its conversion and spec, and an
    f-string Template's own hole cannot carry a written %-format; a Slice is read only as a Subscript's index; a sql
    Template is no Expr node (texts.SqlTemplate)."""
    module = Module(FIXTURE, "pkg/m.py")
    bound = Binding(Span(module, 1, 0, 1, 5), "x")
    other = Binding(Span(module, 2, 0, 2, 5), "x")
    two = E.to_json(E.Name("x", (bound, other)))
    two["binding"] = two["bindings"][0]
    one = E.to_json(E.Name("x", (bound,)))
    del one["binding"]
    hole = E.to_json(E.Template("fstring", (E.Hole(E.Name("x"), "r"),)))
    hole["parts"][0]["hole"]["format"] = ""
    written = E.to_json(E.Template("fstring", (E.Hole(E.Name("x")),)))
    written["parts"][0]["hole"]["format"] = "%d"
    sql = E.to_json(E.Template("fstring", (E.Literal("SELECT"),)))
    sql["style"] = "sql"
    loose = E.to_json(E.Slice(None, None, None))
    for held, says in [
        (two, "binding is present only with exactly one binding"),
        (one, "one binding, but no 'binding' field"),
        (hole, "is not the spelling of conversion and spec"),
        (written, "spells no conversion or spec"),
        (sql, "no Expr Template's"),
        (loose, "read only as a Subscript's index"),
    ]:
        with pytest.raises(E.ExprFormError, match=says):
            E.from_json(held)


def test_to_json_refuses_a_call_with_no_site():
    """7.2.1 v0.44: a Call with no site is not written (only a reader builds one; a table fact's carries the maker
    call's site)."""
    with pytest.raises(E.ExprFormError, match="a Call with no site is not written"):
        E.to_json(E.Call(E.Name("f"), (), ()))


def test_the_atom_key_drops_every_span_and_site_and_joins_the_same_text(tmp_path):
    """7.2.2: the AtomKey is the atom's Expr with no span (and no Call site); `x is None`, written twice in the
    fixture's `k`, is one key; it fits the schema's AtomKey."""
    values = _values(_flow(tmp_path))
    joined = next(one for one in values if isinstance(one, E.BoolOp))
    atoms = [one for one in E.atoms(joined) if E.render(one.key) == "x is None"]
    assert len(atoms) == 1 and len(atoms[0].spans) == 2
    key = E.atom_key_json(atoms[0].key)

    def spans(node: Any) -> int:
        if isinstance(node, dict):
            return ("span" in node and "node" in node) + ("site" in node) + sum(spans(one) for one in node.values())
        if isinstance(node, list):
            return sum(spans(one) for one in node)
        return 0

    assert spans(key) == 0
    assert not list(_validator("AtomKey").iter_errors(key))
    call = next(one for one in values if isinstance(one, E.Subscript))
    assert spans(E.atom_key_json(call)) == 0  # a Call inside: its site left out too


def test_the_json_form_is_a_copy_not_a_view(tmp_path):
    """to_json builds a new dict each time: editing one written form changes neither the Expr nor the next form."""
    value = _values(_flow(tmp_path))[0]
    first = E.to_json(value)
    held = copy.deepcopy(first)
    first["node"] = "Changed"
    assert E.to_json(value) == held


def test_the_atom_key_reads_back_as_atom_keys_expr_and_refuses_a_span_or_site(tmp_path):
    """R417 3 (the querier's AtomKey fields: TOOK derived[].key, CAN-MOVE by.leaf, BLOCKED leaf): atom_key_from_json
    of atom_key_json(x), through JSON text, is atom_key(x) for every value the builder makes; the full reader refuses
    an AtomKey (no span), and the AtomKey reader refuses a span or a Call site as extra fields."""
    values = _values(_flow(tmp_path))
    for one in values:
        written = json.loads(json.dumps(E.atom_key_json(one)))
        assert E.atom_key_from_json(written) == E.atom_key(one), E.render(one)
        with pytest.raises(E.ExprFormError, match="missing"):
            E.from_json(written)
    with pytest.raises(E.ExprFormError, match=r"extra \['span'\]"):
        E.atom_key_from_json(E.to_json(E.Name("x")))
    module = Module(FIXTURE, "pkg/m.py")
    sited = E.atom_key_json(E.Call(E.Name("f"), (), (), SiteKey(Span(module, 1, 0, 1, 3), "call")))
    sited["site"] = {"span": {"module": {"corpus": {"system": "x", "distribution": "y"}, "path": "p"}}}
    with pytest.raises(E.ExprFormError, match=r"extra \['site'\]"):
        E.atom_key_from_json(sited)


def test_a_holes_after_fits_the_schema_and_an_empty_one_does_not():
    """v0.44.4 (R482 / R483): a log Template's hole may carry a non-empty ``after`` (LogWrapper's optional mark); every
    other hole writes none."""
    prefix = (E.Literal("method < "), E.Hole(E.Name("mark"), after=" "))
    written = E.to_json(E.Template("concat", (E.Literal("done"),), None, prefix))
    validator = _validator("Expr")
    assert not list(validator.iter_errors(written))
    written["prefix"][1]["hole"]["after"] = ""
    assert list(validator.iter_errors(written))



def test_a_template_s_suffix_is_written_only_where_it_has_parts():
    """Spec 7.4 v0.44.7: ``suffix`` after the parts, written only where the logger writes one; an empty list is a
    form the writer never writes, so the reader refuses it."""
    held = E.Template("concat", (E.Literal("x"),), None, (), (E.Literal(" (mem usage "), E.Hole(None, written="{0}"),
                                                              E.Literal(" MB)")))  # fmt: skip
    written = E.to_json(held)
    assert [one for one in written["suffix"] if "literal" in one] == [{"literal": " (mem usage "}, {"literal": " MB)"}]
    assert E.from_json(written) == held
    plain = E.to_json(E.Template("concat", (E.Literal("x"),)))
    assert "suffix" not in plain and E.from_json(plain).suffix == ()
    with pytest.raises(E.ExprFormError):
        E.from_json({**plain, "suffix": []})
