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
- :func:`to_json` / :func:`from_json` (spec 7.2.1 v0.44, R429; M1 step 1) write and read the full JSON form, the
  schema's ``Expr``; :func:`atom_key_json` / :func:`atom_key_from_json` write and read 7.2.2's AtomKey (no span, no
  site).  ``from_json`` refuses an
  unknown node, a missing or extra field and a value of the wrong kind, naming the node (:class:`ExprFormError`), and
  never builds an Other; equality is on objects.  **Two JSON forms coexist:** CallSite.callee's narrow subset
  (:func:`bamboo.codemap.core.callsites.expr_json`: Name / Attribute / Other) and this full form; ``from_json`` reads
  the full form only, and the callee's readers keep the subset's dict (R429 3).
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
    """A template's hole (7.4 ``{hole: {value, format, conversion, spec}}``, v0.44): an f-string hole's *conversion*
    (``r`` / ``s`` / ``a``) and *spec* (a Template: it can hold holes) as written, and *format* the two spelled as the
    source spells them (``!r:>5``).  *written*: a %- or .format-style hole's conversion as written (``%d``, ``{:>5}``),
    with conversion and spec None (M1); None for an f-string hole.  *after*: where set, the hole stands for nothing,
    or its value followed by *after* -- LogWrapper's mark, which may be "" (no mark, no blank) or a text and the blank
    it writes after it (the auditor's R482 2 / R483 2); JSON writes it only where set."""

    value: Optional[Expr]
    conversion: Optional[str] = None
    spec: Optional[Template] = None
    written: Optional[str] = None
    after: Optional[str] = None

    @property
    def format(self) -> str:
        if self.written is not None:
            return self.written
        conversion = f"!{self.conversion}" if self.conversion else ""
        return conversion + (f":{_spec_text(self.spec)}" if self.spec is not None else "")


@dataclass(frozen=True, slots=True)
class Template:
    """A text built of parts (7.4).  7.6a builds an f-string's (*style* ``fstring``); ``%``, ``.format`` and
    concatenation stay BinOp / Call until 7.6b.  *prefix* (7.4): what a logger writes before the message, for a print
    record's Template (M1); empty for a Template the builder reads off an expression.  *suffix* (7.4, v0.44.7): what
    the logger writes after the message (LogWrapper's memory figure); empty where it writes nothing."""

    style: str
    parts: tuple[Union[Literal, Hole], ...]
    span: Optional[Span] = None
    prefix: tuple[Union[Literal, Hole], ...] = ()
    suffix: tuple[Union[Literal, Hole], ...] = ()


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
        held = atom_key(value.value) if value.value is not None else None
        return Hole(held, value.conversion, spec, value.written, value.after)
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


# --- the JSON form (spec 7.2.1 v0.44, R429; M1 step 1) ----------------------------------------------------------------


class ExprFormError(ValueError):
    """A JSON form :func:`from_json` refuses, or an Expr :func:`to_json` cannot write -- naming the node by its path
    (R429 2)."""


#: The Template styles an Expr's Template has (7.4); ``sql`` is :class:`bamboo.codemap.core.texts.SqlTemplate`, no
#: Expr node, so it is neither written nor read here.
TEMPLATE_STYLES = ("fstring", "percent", "format", "concat")
CONTAINER_KINDS = ("list", "tuple", "set", "dict")
_CONVERSIONS = ("r", "s", "a")
_CONSTANT_PYTHON: dict[str, type] = {
    "str": str, "int": int, "float": float, "bool": bool, "none": type(None),
}  # fmt: skip


def to_json(x: Expr) -> dict[str, Any]:
    """*x* in the full JSON form (the schema's ``Expr``; spec 7.2, 7.2.1 v0.44).  A Name writes ``bindings`` and, where
    there is exactly one, ``binding``; a Template writes ``prefix`` (empty for one read off an expression), ``suffix``
    only where it has parts, and each hole's ``value``, ``format``, ``conversion`` and ``spec``.  Raises
    :class:`ExprFormError` for a Call with no site: only a node a reader builds lacks one, and 7.2 gives a table
    fact's reader-built Call the maker call's site."""
    return _write(x, "", atom=False)


def atom_key_json(x: Expr) -> dict[str, Any]:
    """7.2.2's AtomKey: *x*'s :func:`atom_key` in the JSON form, every node's span and a Call's site left out."""
    return _write(atom_key(x), "", atom=True)


def _write(x: Expr, path: str, atom: bool) -> dict[str, Any]:
    from bamboo.codemap.core import keys as K

    name = type(x).__name__
    here = f"{path}{name}"
    out: dict[str, Any] = {"node": name}
    if not atom:
        out["span"] = K.to_json(x.span) if x.span is not None else None

    def sub(value: Expr, field: str) -> dict[str, Any]:
        return _write(value, f"{here}.{field}: ", atom)

    if isinstance(x, Name):
        out["id"] = x.id
        out["bindings"] = [K.to_json(one) for one in x.bindings]
        if len(x.bindings) == 1:
            out["binding"] = K.to_json(x.bindings[0])
        out["ref"] = K.to_json(x.ref) if x.ref is not None else None
    elif isinstance(x, Attribute):
        out.update(value=sub(x.value, "value"), attr=x.attr, key=K.to_json(x.key) if x.key is not None else None)
    elif isinstance(x, Constant):
        out.update(value=_constant_json(x.value, x.type), type=x.type)
    elif isinstance(x, Compare):
        out.update(
            left=sub(x.left, "left"),
            ops=list(x.ops),
            comparators=[sub(one, f"comparators[{i}]") for i, one in enumerate(x.comparators)],
        )
    elif isinstance(x, BoolOp):
        out.update(op=x.op, values=[sub(one, f"values[{i}]") for i, one in enumerate(x.values)])
    elif isinstance(x, UnaryOp):
        out.update(op=x.op, operand=sub(x.operand, "operand"))
    elif isinstance(x, BinOp):
        out.update(op=x.op, left=sub(x.left, "left"), right=sub(x.right, "right"))
    elif isinstance(x, Call):
        out.update(
            func=sub(x.func, "func"),
            args=[sub(one, f"args[{i}]") for i, one in enumerate(x.args)],
            keywords=[{"arg": one.arg, "value": sub(one.value, f"keywords[{i}]")} for i, one in enumerate(x.keywords)],
        )
        if not atom:
            if x.site is None:
                raise ExprFormError(f"{here}: a Call with no site is not written (7.2.1 v0.44)")
            out["site"] = K.to_json(x.site)
    elif isinstance(x, Subscript):
        out.update(value=sub(x.value, "value"), index=sub(x.index, "index"))
    elif isinstance(x, Slice):
        out.update(
            lower=sub(x.lower, "lower") if x.lower is not None else None,
            upper=sub(x.upper, "upper") if x.upper is not None else None,
            step=sub(x.step, "step") if x.step is not None else None,
        )
    elif isinstance(x, NamedExpr):
        out.update(target=K.to_json(x.target), value=sub(x.value, "value"))
    elif isinstance(x, Container):
        out.update(kind=x.kind, elts=[sub(one, f"elts[{i}]") for i, one in enumerate(x.elts)])
        if x.keys is not None:
            out["keys"] = [sub(one, f"keys[{i}]") if one is not None else None for i, one in enumerate(x.keys)]
    elif isinstance(x, IfExp):
        out.update(test=sub(x.test, "test"), body=sub(x.body, "body"), orelse=sub(x.orelse, "orelse"))
    elif isinstance(x, Template):
        out.update(
            style=x.style,
            parts=[_part_json(one, f"{here}.parts[{i}]: ", atom) for i, one in enumerate(x.parts)],
            prefix=[_part_json(one, f"{here}.prefix[{i}]: ", atom) for i, one in enumerate(x.prefix)],
        )
        if x.suffix:
            out["suffix"] = [_part_json(one, f"{here}.suffix[{i}]: ", atom) for i, one in enumerate(x.suffix)]
    elif isinstance(x, Other):
        out.update(ast_type=x.ast_type, text=x.text)
    else:  # pragma: no cover -- Expr is closed
        raise ExprFormError(f"{here}: not an Expr node")
    return out


def _part_json(part: Union[Literal, Hole], path: str, atom: bool) -> dict[str, Any]:
    if isinstance(part, Literal):
        return {"literal": part.text}
    hole = {
        "value": _write(part.value, f"{path}hole.value: ", atom) if part.value is not None else None,
        "format": part.format,
        "conversion": part.conversion,
        "spec": _write(part.spec, f"{path}hole.spec: ", atom) if part.spec is not None else None,
    }
    if part.after is not None:
        hole["after"] = part.after  # only where set: every other hole's JSON is as before (R483 2)
    return {"hole": hole}


def _constant_json(value: ConstantValue, kind: str) -> object:
    """7.2: bytes as their display string (``repr``), the Ellipsis as ``"..."``; the rest as JSON holds them."""
    if kind == "bytes":
        return repr(value)
    if kind == "ellipsis":
        return "..."
    return value


def from_json(value: Any) -> Expr:
    """The Expr *value* writes in the full JSON form (:func:`to_json`'s).  Refuses, with :class:`ExprFormError` naming
    the node by its path: an unknown node, a missing or extra field, a value of the wrong kind, a Name's ``binding``
    that is not its one binding, a hole's ``format`` that does not spell its ``conversion`` and ``spec``, a Slice
    outside a Subscript's index.  Never builds an Other for what it does not know (R429 2)."""
    return _read(value, "", slice_ok=False, atom=False)


def atom_key_from_json(value: Any) -> Expr:
    """7.2.2's AtomKey read back (the inverse of :func:`atom_key_json`): :func:`atom_key`'s Expr, every span and a
    Call's site None.  The same refusals as :func:`from_json`, and a span or a site present is an extra field: an
    AtomKey has neither (R417 3: the querier's AtomKey fields)."""
    return _read(value, "", slice_ok=False, atom=True)


#: Each node's fields: required, and optional (the schema's).
_FIELDS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "Name": (frozenset({"node", "span", "id", "bindings"}), frozenset({"binding", "ref"})),
    "Attribute": (frozenset({"node", "span", "value", "attr"}), frozenset({"key"})),
    "Constant": (frozenset({"node", "span", "value", "type"}), frozenset()),
    "Compare": (frozenset({"node", "span", "left", "ops", "comparators"}), frozenset()),
    "BoolOp": (frozenset({"node", "span", "op", "values"}), frozenset()),
    "UnaryOp": (frozenset({"node", "span", "op", "operand"}), frozenset()),
    "BinOp": (frozenset({"node", "span", "op", "left", "right"}), frozenset()),
    "Call": (frozenset({"node", "span", "func", "args", "keywords", "site"}), frozenset()),
    "Subscript": (frozenset({"node", "span", "value", "index"}), frozenset()),
    "Slice": (frozenset({"node", "span", "lower", "upper", "step"}), frozenset()),
    "NamedExpr": (frozenset({"node", "span", "target", "value"}), frozenset()),
    "Container": (frozenset({"node", "span", "kind", "elts"}), frozenset({"keys"})),
    "IfExp": (frozenset({"node", "span", "test", "body", "orelse"}), frozenset()),
    "Template": (frozenset({"node", "span", "style", "parts", "prefix"}), frozenset({"suffix"})),
    "Other": (frozenset({"node", "span", "ast_type", "text"}), frozenset()),
}


def _read(value: Any, path: str, slice_ok: bool, atom: bool) -> Expr:
    if not isinstance(value, dict) or "node" not in value:
        raise ExprFormError(f"{path or 'the value'}: not an Expr node (no 'node' field)")
    name = value["node"]
    here = f"{path}{name}"
    if name not in _FIELDS:
        raise ExprFormError(f"{here}: unknown node {name!r}")
    if name == "Slice" and not slice_ok:
        raise ExprFormError(f"{here}: a Slice is read only as a Subscript's index")
    required, optional = _FIELDS[name]
    if atom:  # an AtomKey: no span, no Call site
        required = required - {"span", "site"}
    missing, extra = required - set(value), set(value) - required - optional
    if missing or extra:
        raise ExprFormError(f"{here}: missing {sorted(missing)}, extra {sorted(extra)}")
    span = None if atom or value["span"] is None else _key(value["span"], "Span", f"{here}.span")

    def sub(field: str, one: Any, index: Optional[int] = None, slice_ok: bool = False) -> Expr:
        at = f"{field}[{index}]" if index is not None else field
        return _read(one, f"{here}.{at}: ", slice_ok, atom)

    def many(field: str) -> tuple[Expr, ...]:
        held = _list(value[field], f"{here}.{field}")
        return tuple(sub(field, one, i) for i, one in enumerate(held))

    if name == "Name":
        bindings = tuple(
            cast(Binding, _key(one, "Binding", f"{here}.bindings[{i}]"))
            for i, one in enumerate(_list(value["bindings"], f"{here}.bindings"))
        )
        if "binding" in value:
            one = _key(value["binding"], "Binding", f"{here}.binding") if value["binding"] is not None else None
            if len(bindings) != 1 or one != bindings[0]:
                raise ExprFormError(f"{here}: binding is present only with exactly one binding, and is that one")
        elif len(bindings) == 1:
            raise ExprFormError(f"{here}: one binding, but no 'binding' field")
        ref = _ref(value.get("ref"), f"{here}.ref")
        return Name(_text(value["id"], f"{here}.id"), bindings, ref, span)
    if name == "Attribute":
        key = value.get("key")
        return Attribute(
            sub("value", value["value"]),
            _text(value["attr"], f"{here}.attr"),
            cast(AttributeKey, _key(key, "AttributeKey", f"{here}.key")) if key is not None else None,
            span,
        )
    if name == "Constant":
        kind = value["type"]
        if kind not in (*_CONSTANT_PYTHON, "bytes", "ellipsis"):
            raise ExprFormError(f"{here}: unknown constant type {kind!r}")
        return Constant(_constant_from(value["value"], kind, here), kind, span)
    if name == "Compare":
        ops = _list(value["ops"], f"{here}.ops")
        if any(op not in COMPARE_OPS for op in ops):
            raise ExprFormError(f"{here}: an op not in 7.2's list: {ops}")
        return Compare(sub("left", value["left"]), tuple(ops), many("comparators"), span)
    if name == "BoolOp":
        if value["op"] not in ("And", "Or"):
            raise ExprFormError(f"{here}: op {value['op']!r}")
        return BoolOp(value["op"], many("values"), span)
    if name == "UnaryOp":
        if value["op"] not in UNARY_OPS:
            raise ExprFormError(f"{here}: op {value['op']!r}")
        return UnaryOp(value["op"], sub("operand", value["operand"]), span)
    if name == "BinOp":
        if value["op"] not in BINARY_OPS:
            raise ExprFormError(f"{here}: op {value['op']!r}")
        return BinOp(value["op"], sub("left", value["left"]), sub("right", value["right"]), span)
    if name == "Call":
        keywords = []
        for i, one in enumerate(_list(value["keywords"], f"{here}.keywords")):
            if not isinstance(one, dict) or set(one) != {"arg", "value"}:
                raise ExprFormError(f"{here}.keywords[{i}]: a keyword is {{arg, value}}")
            arg = one["arg"]
            if arg is not None and not isinstance(arg, str):
                raise ExprFormError(f"{here}.keywords[{i}].arg: not a string or null")
            keywords.append(Keyword(arg, sub("keywords", one["value"], i)))
        site = None if atom else cast(SiteKey, _key(value["site"], "SiteKey", f"{here}.site"))
        return Call(sub("func", value["func"]), many("args"), tuple(keywords), site, span)
    if name == "Subscript":
        return Subscript(sub("value", value["value"]), sub("index", value["index"], slice_ok=True), span)
    if name == "Slice":
        bounds = [sub(one, value[one]) if value[one] is not None else None for one in ("lower", "upper", "step")]
        return Slice(bounds[0], bounds[1], bounds[2], span)
    if name == "NamedExpr":
        target = cast(Binding, _key(value["target"], "Binding", f"{here}.target"))
        return NamedExpr(target, sub("value", value["value"]), span)
    if name == "Container":
        if value["kind"] not in CONTAINER_KINDS:
            raise ExprFormError(f"{here}: kind {value['kind']!r}")
        keys = None
        if "keys" in value:
            held = _list(value["keys"], f"{here}.keys")
            keys = tuple(sub("keys", one, i) if one is not None else None for i, one in enumerate(held))
        return Container(value["kind"], many("elts"), keys, span)
    if name == "IfExp":
        return IfExp(sub("test", value["test"]), sub("body", value["body"]), sub("orelse", value["orelse"]), span)
    if name == "Template":
        style = value["style"]
        if style not in TEMPLATE_STYLES:
            raise ExprFormError(f"{here}: style {style!r} is no Expr Template's (sql is texts.SqlTemplate)")
        parts = tuple(
            _part_from(one, f"{here}.parts[{i}]: ", style, atom)
            for i, one in enumerate(_list(value["parts"], f"{here}.parts"))
        )
        prefix = tuple(
            _part_from(one, f"{here}.prefix[{i}]: ", None, atom)
            for i, one in enumerate(_list(value["prefix"], f"{here}.prefix"))
        )
        suffix: tuple[Union[Literal, Hole], ...] = ()
        if "suffix" in value:
            suffix = tuple(
                _part_from(one, f"{here}.suffix[{i}]: ", None, atom)
                for i, one in enumerate(_list(value["suffix"], f"{here}.suffix"))
            )
            if not suffix:
                raise ExprFormError(f"{here}.suffix: written only where it has parts")
        return Template(style, parts, span, prefix, suffix)
    return Other(_text(value["ast_type"], f"{here}.ast_type"), _text(value["text"], f"{here}.text"), span)


def _part_from(value: Any, path: str, style: Optional[str], atom: bool) -> Union[Literal, Hole]:
    """A Template part.  A hole's ``format`` must spell its ``conversion`` and ``spec`` where either is set (an
    f-string hole); where both are null, a non-empty format is the written one of a %- or .format-style hole -- which
    an f-string Template's own parts cannot hold.  *style*: the Template's, None for its prefix (a mark's parts, of
    the mark's own style)."""
    if isinstance(value, dict) and set(value) == {"literal"}:
        return Literal(_text(value["literal"], f"{path}literal"))
    if not isinstance(value, dict) or set(value) != {"hole"}:
        got = sorted(value) if isinstance(value, dict) else repr(value)
        raise ExprFormError(f"{path}a part is {{literal}} or {{hole}}, got {got}")
    hole = value["hole"]
    if not isinstance(hole, dict) or set(hole) - {"after"} != {"value", "format", "conversion", "spec"}:
        got = sorted(hole) if isinstance(hole, dict) else type(hole).__name__
        raise ExprFormError(f"{path}hole: the fields are value, format, conversion, spec (and after); got {got}")
    after = hole.get("after")
    if "after" in hole and (not isinstance(after, str) or not after):
        raise ExprFormError(f"{path}hole.after: a text, written only where set; got {after!r}")
    held = _read(hole["value"], f"{path}hole.value: ", False, atom) if hole["value"] is not None else None
    conversion = hole["conversion"]
    if conversion is not None and conversion not in _CONVERSIONS:
        raise ExprFormError(f"{path}hole.conversion: {conversion!r}")
    spec = _read(hole["spec"], f"{path}hole.spec: ", False, atom) if hole["spec"] is not None else None
    if spec is not None and not isinstance(spec, Template):
        raise ExprFormError(f"{path}hole.spec: a spec is a Template")
    written = _text(hole["format"], f"{path}hole.format")
    if conversion is not None or spec is not None or not written:
        made = Hole(held, conversion, spec, None, after)
    elif style == "fstring":
        raise ExprFormError(f"{path}hole: an f-string hole's format {written!r} spells no conversion or spec")
    else:
        made = Hole(held, None, None, written, after)
    if made.format != written:
        spelled = made.format
        raise ExprFormError(f"{path}hole.format {written!r} is not the spelling of conversion and spec ({spelled!r})")
    return made


def _constant_from(value: Any, kind: str, here: str) -> ConstantValue:
    if kind == "bytes":
        held = ast.literal_eval(value) if isinstance(value, str) and value[:2] in ("b'", 'b"') else None
        if not isinstance(held, bytes):
            raise ExprFormError(f"{here}.value: bytes are written as their display string, got {value!r}")
        return held
    if kind == "ellipsis":
        if value != "...":
            raise ExprFormError(f"{here}.value: the Ellipsis is written \"...\", got {value!r}")
        return Ellipsis
    expected = _CONSTANT_PYTHON[kind]
    if type(value) is not expected:
        raise ExprFormError(f"{here}.value: a {kind} constant, got {type(value).__name__}")
    return cast(ConstantValue, value)


def _key(value: Any, kind: Any, path: str) -> Any:
    from bamboo.codemap.core import keys as K

    try:
        return K.from_json(value, kind)
    except K.KeyFormError as error:
        raise ExprFormError(f"{path}: {error}") from error


def _ref(value: Any, path: str) -> Optional[Ref]:
    """A Name's ref: an AttributeKey ({owner, name}), a DefKey (qualname) or a Module ({corpus, path})."""
    if value is None:
        return None
    if isinstance(value, dict) and set(value) == {"owner", "name"}:
        return cast(Ref, _key(value, "AttributeKey", path))
    if isinstance(value, dict) and "qualname" in value:
        return cast(Ref, _key(value, "DefKey", path))
    return cast(Ref, _key(value, "Module", path))


def _list(value: Any, path: str) -> list[Any]:
    if not isinstance(value, list):
        raise ExprFormError(f"{path}: an array, got {type(value).__name__}")
    return value


def _text(value: Any, path: str) -> str:
    if not isinstance(value, str):
        raise ExprFormError(f"{path}: a string, got {type(value).__name__}")
    return value
