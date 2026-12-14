"""The map's own expression type (spec 7.2): what a test, an argument or a default is, built by the views from their
own ast (:meth:`~bamboo.codemap.core.flowview.FlowView.expr_of`) and read by the evaluator (7.6) -- 7.6a's design
(x13_cx/p226/design_76a.md, OK'd 2026-12-11), section 2.

- **The nodes** are spec 7.2's rows: :class:`Name`, :class:`Attribute`, :class:`Constant`, :class:`Compare`,
  :class:`BoolOp`, :class:`UnaryOp`, :class:`BinOp`, :class:`Call`, :class:`Subscript`, :class:`Slice`,
  :class:`NamedExpr`, :class:`Container`, :class:`IfExp`, :class:`Template` and :class:`Other`.  Each holds its
  ``span``; a node a reader builds holds None (v0.3).
- **Keys where known** (7.1): a Name holds every binding of its scope that reaches the read (``bindings``, v0.35;
  ``binding`` is the one where there is exactly one); a Call holds its SiteKey.  An Attribute's ``key`` and a Name's
  ``ref`` (where its scope binds no binding) are filled where the builder is handed *keys_of* and it names one
  (switch (2): a declared constant's AttributeKey, by what declares it); else None, as in 7.6a (8.5's resolved table
  is not built).
- **Nothing is folded**: ``-1`` stays a UnaryOp on a Constant, as the source writes it (the querier's point: ORIGIN
  reads an expression's kind).
- **Other** holds what 7.2 does not read -- a comprehension, a generator, a lambda, an await, a yield, a starred
  value, a complex literal -- by its ast type and, for display only, its text (v0.35).  An expression holding Other
  is never decided at that atom (7.1, read at the atom).
- :func:`render` gives Python's source for display, as ``ast.unparse`` gives it (it unparses the node it rebuilds);
  no reader parses it (0.2).  :func:`atom_key` is an expression without its spans (7.2.2), :func:`atoms` the atoms
  ``and`` / ``or`` / ``not`` join.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, fields, replace
from types import EllipsisType
from typing import Any, Callable, Optional, Union, cast

from bamboo.codemap.core.keys import (
    AttributeKey,
    Binding,
    DefKey,
    Module,
    SiteKey,
    Span,
)

#: What a Name refers to where it is no local binding (7.2): a def or class, a module, an attribute; None in 7.6a.
Ref = Union[DefKey, Module, AttributeKey]

#: 7.2's operator names, as Python's ast spells them.
COMPARE_OPS = ("Eq", "NotEq", "Lt", "LtE", "Gt", "GtE", "Is", "IsNot", "In", "NotIn")
UNARY_OPS = ("Not", "USub", "UAdd", "Invert")
BINARY_OPS = ("Add", "Sub", "Mult", "Div", "FloorDiv", "Mod", "Pow", "LShift", "RShift", "BitOr", "BitXor", "BitAnd",
              "MatMult")  # fmt: skip

#: A Constant's type (7.2), by the Python type of its value.  bool before int: a bool is an int to Python.
_CONSTANT_TYPES: tuple[tuple[type, str], ...] = (
    (bool, "bool"), (str, "str"), (int, "int"), (float, "float"), (type(None), "none"), (bytes, "bytes"),
    (type(Ellipsis), "ellipsis"),
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class Name:
    id: str
    bindings: tuple[Binding, ...] = ()
    ref: Optional[Ref] = None
    span: Optional[Span] = None

    @property
    def binding(self) -> Optional[Binding]:
        """The one binding reaching the read, where there is exactly one (7.2's ``binding``)."""
        return self.bindings[0] if len(self.bindings) == 1 else None


@dataclass(frozen=True, slots=True)
class Attribute:
    value: Expr
    attr: str
    key: Optional[AttributeKey] = None
    span: Optional[Span] = None


#: A Constant's value: a complex literal is Other (7.2 lists no complex type).
ConstantValue = Union[str, bytes, bool, int, float, None, EllipsisType]


@dataclass(frozen=True, slots=True)
class Constant:
    value: ConstantValue
    type: str
    span: Optional[Span] = None


@dataclass(frozen=True, slots=True)
class Compare:
    left: Expr
    ops: tuple[str, ...]
    comparators: tuple[Expr, ...]
    span: Optional[Span] = None


@dataclass(frozen=True, slots=True)
class BoolOp:
    op: str  # And / Or
    values: tuple[Expr, ...]
    span: Optional[Span] = None


@dataclass(frozen=True, slots=True)
class UnaryOp:
    op: str
    operand: Expr
    span: Optional[Span] = None


@dataclass(frozen=True, slots=True)
class BinOp:
    op: str
    left: Expr
    right: Expr
    span: Optional[Span] = None


@dataclass(frozen=True, slots=True)
class Keyword:
    """One keyword of a call: *arg* None for a ``**`` spread."""

    arg: Optional[str]
    value: Expr


@dataclass(frozen=True, slots=True)
class Call:
    func: Expr
    args: tuple[Expr, ...]
    keywords: tuple[Keyword, ...]
    site: Optional[SiteKey] = None
    span: Optional[Span] = None


@dataclass(frozen=True, slots=True)
class Slice:
    lower: Optional[Expr]
    upper: Optional[Expr]
    step: Optional[Expr]
    span: Optional[Span] = None


@dataclass(frozen=True, slots=True)
class Subscript:
    value: Expr
    index: Expr  # a Slice too
    span: Optional[Span] = None


@dataclass(frozen=True, slots=True)
class NamedExpr:
    target: Binding
    value: Expr
    span: Optional[Span] = None


@dataclass(frozen=True, slots=True)
class Container:
    """A display: *kind* list / tuple / set / dict; a dict's *keys* beside its values (None for a ``**`` spread)."""

    kind: str
    elts: tuple[Expr, ...]
    keys: Optional[tuple[Optional[Expr], ...]] = None
    span: Optional[Span] = None


@dataclass(frozen=True, slots=True)
class IfExp:
    test: Expr
    body: Expr
    orelse: Expr
    span: Optional[Span] = None


@dataclass(frozen=True, slots=True)
class Literal:
    """A template's written text (7.4 ``{literal}``)."""

    text: str


@dataclass(frozen=True, slots=True)
class Hole:
    """A template's hole (7.4 ``{hole: {value, format}}``): *conversion* (``r`` / ``s`` / ``a``) and *spec* as written,
    *format* the two spelled as the source spells them (``!r:>5``)."""

    value: Optional[Expr]
    conversion: Optional[str] = None
    spec: Optional[Template] = None

    @property
    def format(self) -> str:
        conversion = f"!{self.conversion}" if self.conversion else ""
        return conversion + (f":{_spec_text(self.spec)}" if self.spec is not None else "")


@dataclass(frozen=True, slots=True)
class Template:
    """A text built of parts (7.4).  7.6a builds an f-string's (*style* ``fstring``); ``%``, ``.format`` and
    concatenation stay BinOp / Call until 7.6b."""

    style: str
    parts: tuple[Union[Literal, Hole], ...]
    span: Optional[Span] = None


@dataclass(frozen=True, slots=True)
class Other:
    """What 7.2 does not read, by its ast type, with its text for display only (v0.35)."""

    ast_type: str
    text: str
    span: Optional[Span] = None


Expr = Union[Name, Attribute, Constant, Compare, BoolOp, UnaryOp, BinOp, Call, Subscript, Slice, NamedExpr, Container,
             IfExp, Template, Other]  # fmt: skip
#: The node types, for a walker's isinstance.
NODES = (Name, Attribute, Constant, Compare, BoolOp, UnaryOp, BinOp, Call, Subscript, Slice, NamedExpr, Container,
         IfExp, Template, Other)  # fmt: skip


# --- building (the views' ast in, Expr out) ------------------------------------------------------------------------


class Builder:
    """Builds Expr from a view's ast: *span_of* places a node, *bindings_of* gives a Name read's reaching bindings
    (the view's reads, 8.3), *walrus_of* a ``:=``'s Binding, and *keys_of* (optional) an attribute's or a free name's
    AttributeKey where it names one."""

    def __init__(
        self,
        span_of: Callable[[ast.AST], Optional[Span]],
        bindings_of: Callable[[ast.Name], tuple[Binding, ...]],
        walrus_of: Callable[[ast.NamedExpr], Binding],
        keys_of: Optional[Callable[[ast.AST], Optional[AttributeKey]]] = None,
    ) -> None:
        self.span_of = span_of
        self.bindings_of = bindings_of
        self.walrus_of = walrus_of
        self.keys_of = keys_of

    def build(self, node: ast.AST) -> Expr:
        span = self.span_of(node)
        if isinstance(node, ast.Name):
            bindings = self.bindings_of(node)
            ref = self.keys_of(node) if self.keys_of is not None and not bindings else None
            return Name(node.id, bindings, ref, span)
        if isinstance(node, ast.Attribute):
            key = self.keys_of(node) if self.keys_of is not None else None
            return Attribute(self.build(node.value), node.attr, key, span)
        if isinstance(node, ast.Constant):
            kind = next((name for type_, name in _CONSTANT_TYPES if isinstance(node.value, type_)), None)
            if kind is None:
                return Other("Constant", ast.unparse(node), span)
            return Constant(cast(ConstantValue, node.value), kind, span)
        if isinstance(node, ast.Compare):
            ops = tuple(type(one).__name__ for one in node.ops)
            return Compare(self.build(node.left), ops, tuple(self.build(one) for one in node.comparators), span)
        if isinstance(node, ast.BoolOp):
            return BoolOp(type(node.op).__name__, tuple(self.build(one) for one in node.values), span)
        if isinstance(node, ast.UnaryOp):
            return UnaryOp(type(node.op).__name__, self.build(node.operand), span)
        if isinstance(node, ast.BinOp):
            return BinOp(type(node.op).__name__, self.build(node.left), self.build(node.right), span)
        if isinstance(node, ast.Call):
            keywords = tuple(Keyword(one.arg, self.build(one.value)) for one in node.keywords)
            site = SiteKey(span, "call") if span is not None else None
            return Call(self.build(node.func), tuple(self.build(one) for one in node.args), keywords, site, span)
        if isinstance(node, ast.Subscript):
            return Subscript(self.build(node.value), self.build(node.slice), span)
        if isinstance(node, ast.Slice):
            lower, upper, step = (self.build(one) if one is not None else None for one in (node.lower, node.upper,
                                                                                          node.step))
            return Slice(lower, upper, step, span)
        if isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
            return NamedExpr(self.walrus_of(node), self.build(node.value), span)
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            kind = {ast.List: "list", ast.Tuple: "tuple", ast.Set: "set"}[type(node)]
            return Container(kind, tuple(self.build(one) for one in node.elts), None, span)
        if isinstance(node, ast.Dict):
            keys = tuple(self.build(one) if one is not None else None for one in node.keys)
            return Container("dict", tuple(self.build(one) for one in node.values), keys, span)
        if isinstance(node, ast.IfExp):
            return IfExp(self.build(node.test), self.build(node.body), self.build(node.orelse), span)
        if isinstance(node, ast.JoinedStr):
            return self._template(node, span)
        return Other(type(node).__name__, ast.unparse(node), span)

    def _template(self, node: ast.JoinedStr, span: Optional[Span]) -> Template:
        parts: list[Union[Literal, Hole]] = []
        for one in node.values:
            if isinstance(one, ast.Constant) and isinstance(one.value, str):
                parts.append(Literal(one.value))
            elif isinstance(one, ast.FormattedValue):
                conversion = chr(one.conversion) if one.conversion != -1 else None
                spec = self._template(one.format_spec, None) if isinstance(one.format_spec, ast.JoinedStr) else None
                parts.append(Hole(self.build(one.value), conversion, spec))
            else:  # nothing else is in an f-string's values
                parts.append(Hole(Other(type(one).__name__, ast.unparse(one), None)))
        return Template("fstring", tuple(parts), span)


# --- reading ---------------------------------------------------------------------------------------------------------


def _spec_text(spec: Template) -> str:
    """A hole's format spec as written, from its own parts (no quotes to strip)."""
    return "".join(
        part.text if isinstance(part, Literal)
        else "{" + (render(part.value) if part.value is not None else "") + part.format + "}"
        for part in spec.parts
    )


def render(x: Expr) -> str:
    """Python's source for *x*, as ``ast.unparse`` gives it: for display only (0.2)."""
    return ast.unparse(_to_ast(x))


def _to_ast(x: Expr) -> ast.expr:
    if isinstance(x, Name):
        return ast.Name(x.id, ast.Load())
    if isinstance(x, Attribute):
        return ast.Attribute(_to_ast(x.value), x.attr, ast.Load())
    if isinstance(x, Constant):
        return ast.Constant(x.value)
    if isinstance(x, Compare):
        ops = [getattr(ast, op)() for op in x.ops]
        return ast.Compare(_to_ast(x.left), ops, [_to_ast(one) for one in x.comparators])
    if isinstance(x, BoolOp):
        return ast.BoolOp(getattr(ast, x.op)(), [_to_ast(one) for one in x.values])
    if isinstance(x, UnaryOp):
        return ast.UnaryOp(getattr(ast, x.op)(), _to_ast(x.operand))
    if isinstance(x, BinOp):
        return ast.BinOp(_to_ast(x.left), getattr(ast, x.op)(), _to_ast(x.right))
    if isinstance(x, Call):
        keywords = [ast.keyword(one.arg, _to_ast(one.value)) for one in x.keywords]
        return ast.Call(_to_ast(x.func), [_to_ast(one) for one in x.args], keywords)
    if isinstance(x, Subscript):
        return ast.Subscript(_to_ast(x.value), _to_ast(x.index), ast.Load())
    if isinstance(x, Slice):
        return ast.Slice(*(_to_ast(one) if one is not None else None for one in (x.lower, x.upper, x.step)))
    if isinstance(x, NamedExpr):
        return ast.NamedExpr(ast.Name(x.target.name, ast.Store()), _to_ast(x.value))
    if isinstance(x, Container):
        elts = [_to_ast(one) for one in x.elts]
        if x.kind == "dict":
            assert x.keys is not None
            return ast.Dict([_to_ast(one) if one is not None else None for one in x.keys], elts)
        if x.kind == "set":
            return ast.Set(elts)
        return ast.List(elts, ast.Load()) if x.kind == "list" else ast.Tuple(elts, ast.Load())
    if isinstance(x, IfExp):
        return ast.IfExp(_to_ast(x.test), _to_ast(x.body), _to_ast(x.orelse))
    if isinstance(x, Template):
        return _joined(x)
    if isinstance(x, Other):
        # Its own display text, never the source (0.2).  A starred value parses only where Python allows one.
        if x.ast_type == "Starred":
            return ast.Starred(ast.parse(x.text[1:], mode="eval").body, ast.Load())
        return ast.parse(x.text, mode="eval").body
    raise TypeError(f"not an Expr: {x!r}")


def _joined(x: Template) -> ast.JoinedStr:
    values: list[ast.expr] = []
    for part in x.parts:
        if isinstance(part, Literal):
            values.append(ast.Constant(part.text))
        else:
            value = _to_ast(part.value) if part.value is not None else ast.Constant("")
            conversion = ord(part.conversion) if part.conversion else -1
            spec = _joined(part.spec) if part.spec is not None else None
            values.append(ast.FormattedValue(value, conversion, spec))
    return ast.JoinedStr(values)


def atom_key(x: Expr) -> Expr:
    """*x* with every span dropped (7.2.2): the same expression written twice is one key; a Name keeps its bindings,
    so the same text bound apart is two."""
    changes: dict[str, object] = {}
    for one in fields(cast(Any, x)):
        value = getattr(x, one.name)
        if one.name == "span":
            changes["span"] = None
        elif one.name == "site":
            changes["site"] = None
        elif isinstance(value, tuple):
            changes[one.name] = tuple(_key_of(item) for item in value)
        else:
            changes[one.name] = _key_of(value)
    return cast(Expr, replace(cast(Any, x), **changes))


def _key_of(value: object) -> object:
    if isinstance(value, Keyword):
        return Keyword(value.arg, atom_key(value.value))
    if isinstance(value, Hole):
        spec = cast(Template, atom_key(value.spec)) if value.spec is not None else None
        return Hole(atom_key(value.value) if value.value is not None else None, value.conversion, spec)
    if isinstance(value, NODES):
        return atom_key(value)
    return value


@dataclass(frozen=True, slots=True)
class Atom:
    """An atom ``and`` / ``or`` / ``not`` join (7.2.2): its key, and where it is written."""

    key: Expr
    spans: tuple[Span, ...]


def atoms(x: Expr) -> list[Atom]:
    """*x*'s atoms in order, one per key, with every span it is written at (7.2.2)."""
    found: dict[Expr, list[Span]] = {}
    for one in _atom_nodes(x):
        spans = found.setdefault(atom_key(one), [])
        if one.span is not None:
            spans.append(one.span)
    return [Atom(key, tuple(spans)) for key, spans in found.items()]


def _atom_nodes(x: Expr) -> list[Expr]:
    if isinstance(x, BoolOp):
        return [one for value in x.values for one in _atom_nodes(value)]
    if isinstance(x, UnaryOp) and x.op == "Not":
        return _atom_nodes(x.operand)
    return [x]
