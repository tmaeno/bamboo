"""Spec 7.6's Set domain, its first reader (v0.43; the map's design_76b.md 3.2): the texts a call's text expression
may hold, as style ``sql`` Templates (core.texts), each a chain of bindings read off FlowView.

7.6b1a (this module's first step) reads ONE chain: a Name whose read one binding reaches is followed to what that
binding binds (``value_of``), a ``+=`` to the earlier value reaching it (``values_along(local=name)``) and its
operand; a read two or more bindings reach is several chains -- b1b's -- and answered as such (``several``), not
drawn.  Concatenation, f-strings, ``%``, ``str.format`` / ``.join`` / ``.replace`` and the str methods today runs on
a text (case, strip, removeprefix / removesuffix, as sqleval's ``method``) are Template operations; a value read at
run time is a hole; a callee's returned text is read in the callee through the CallSite records, ``hops`` deep
(today's RETURN_HOPS); deeper, a hole.

Every literal keeps the Span of the statement that wrote it (today's ``Via.written``) and the statements of the run's
own function that carried it (today's ``Build.via``).  Core holds no PanDA name: the IN-list helper and the call
targets come from the reader's hooks (:class:`Hooks`).
"""

from __future__ import annotations

import ast
import re
import string
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence, Union

from bamboo.codemap.core import expr as E
from bamboo.codemap.core import texts as T
from bamboo.codemap.core.flowview import ViewError
from bamboo.codemap.core.keys import Binding, DefKey, SiteKey, Span, StmtKey

#: How deep a callee's returned text is read (today's sqleval.RETURN_HOPS).
RETURN_HOPS = 3
#: Calls that change a list or a dict in place: a binding read as their receiver is no constant display.
_MUTATORS = ("append", "extend", "insert", "remove", "update", "setdefault", "pop", "clear")
#: Why a hole is the whole fragment a ``+=`` of the run's own function appends: today's sql._fragments_out cuts it
#: from the text; it is kept here (a hole stands for any string, so a statement that runs it is matched: R287 1).
FRAGMENT = "a += fragment with no text of its own"
#: The notes a drawn rendering carries in ``why`` (complete stays true): a view error the reader caught, by source
#: (decision 9), and an assumption a reading made.
VIEW_ERROR = "view error: "
#: Said after a callee's name in ``several`` where one of its texts is the None a bare return or its end hands back.
NONE_TOO = " (and None)"
ASSUMED = "assumed: "
#: Parses a format string as str.format does (today's sqleval._FORMATTER).
_FORMATTER = string.Formatter()
#: The str methods read as Template operations on the text's characters, holes as ``{}`` (today's sqleval ``method``).
_STR_METHODS = ("upper", "lower", "strip", "lstrip", "rstrip", "removeprefix", "removesuffix", "replace")


@dataclass(frozen=True)
class Hooks:
    """What the reader hands core: the run's function (its statements are the carriers ``via`` names), the targets
    of a call by its site with each target's ``via`` (``instance`` / ``class``; the CallSite records'), and the panda
    layer's reading of a call it knows (the IN-list helper) -- None where it knows none."""

    run: DefKey
    callees: Callable[[SiteKey], Sequence[tuple[DefKey, str]]] = lambda site: ()
    known_call: Callable[[E.Call], Optional[T.SqlTemplate]] = lambda call: None
    known_name: Callable[[E.Name], Optional[T.SqlTemplate]] = lambda name: None
    known_unpacked: Callable[[Binding], Optional[T.SqlTemplate]] = lambda binding: None


@dataclass(frozen=True)
class Rendered:
    """What :func:`renderings` answers: the templates, whether they are every text (``complete``), and why not -- or,
    drawn, the notes the reading made."""

    templates: tuple[T.SqlTemplate, ...]
    complete: bool
    why: tuple[str, ...] = ()


class Several(Exception):
    """A read two or more bindings reach: several chains (b1b's), not drawn in b1a."""


@dataclass
class _Reader:
    view: object  # FlowView (core.flowview imports core.expr; typed loosely to keep the import graph one-way)
    hooks: Hooks
    hops: int = RETURN_HOPS
    seen: set = field(default_factory=set)
    noted: list = field(default_factory=list)

    # --- the parts ---

    def statement(self, span: Optional[Span]) -> Optional[StmtKey]:
        return self.view.statement_of(span) if span is not None else None  # type: ignore[attr-defined]

    def literal(self, text: str, span: Optional[Span]) -> T.SqlTemplate:
        stmt = self.statement(span)
        if stmt is None:
            return T.SqlTemplate((T.Hole(None, "a literal with no place"),))
        part = T.Literal(text, stmt, self.carriers(stmt))
        return T.SqlTemplate((part,))

    def hole(self, value: Optional[E.Expr], why: str) -> T.SqlTemplate:
        return T.SqlTemplate((T.Hole(value, why),))

    def carriers(self, stmt: StmtKey) -> tuple[StmtKey, ...]:
        """*stmt* where it is a statement of the run's own function (today's Build.via), else none."""
        return (stmt,) if self.view.function_of(stmt) == self.hooks.run else ()  # type: ignore[attr-defined]

    # --- reading an expression ---

    def text(self, node: E.Expr, depth: int, params: dict) -> T.SqlTemplate:
        if isinstance(node, E.Constant):
            if isinstance(node.value, str):
                return self.literal(node.value, node.span)
            if node.type in ("int", "float", "bool", "none"):
                return self.literal(str(node.value), node.span)
            return self.hole(node, "a constant that is no text")
        if isinstance(node, E.Template):
            return self.fstring(node, depth, params)
        if isinstance(node, E.BinOp) and node.op == "Add":
            return T.joined(self.text(node.left, depth, params), self.text(node.right, depth, params))
        if isinstance(node, E.BinOp) and node.op == "Mod":
            return self.percent(node, depth, params)
        if isinstance(node, E.Name):
            return self.name(node, depth, params)
        if isinstance(node, E.Call):
            return self.call(node, depth, params)
        if isinstance(node, E.Subscript) and isinstance(node.index, E.Slice):
            return self.sliced(node, depth, params)
        if isinstance(node, E.Subscript):
            return self.looked_up(node, depth, params)
        if isinstance(node, E.IfExp):
            raise Several("an if-expression")  # two values: Set members, b1b's
        if isinstance(node, E.Attribute):
            return self.hole(node, "an attribute")
        return self.hole(node, f"an expression not modeled: {type(node).__name__}")

    def fstring(self, node: E.Template, depth: int, params: dict) -> T.SqlTemplate:
        found: list[T.SqlTemplate] = []
        for part in node.parts:
            if isinstance(part, E.Literal):
                found.append(self.literal(part.text, node.span))
            elif part.value is None or part.spec is not None or part.conversion is not None:
                found.append(self.hole(part.value, "a formatted value"))
            else:
                found.append(self.text(part.value, depth, params))
        return T.joined(*found)

    def name(self, node: E.Name, depth: int, params: dict) -> T.SqlTemplate:
        if node.id in params:  # a callee's parameter: what the call hands it, read in the caller
            caller_node, caller_params = params[node.id]
            return self.text(caller_node, depth, caller_params)
        bindings = list(node.bindings)
        if len(bindings) > 1:
            read_at = self.statement(node.span)
            bindings = self.last_writes(bindings, read_at) if read_at is not None else bindings
        if len(bindings) > 1:
            raise Several(node.id)
        if not bindings:
            # a name the run's function does not bind: the reader's (an IN list imported from elsewhere), else a hole
            known = self.hooks.known_name(node) if depth == 0 else None
            return known if known is not None else self.hole(node, "a name no local binding reaches")
        return self.bound(bindings[0], depth, params)

    def last_writes(self, writes: Sequence[Binding], at: StmtKey) -> list[Binding]:
        """Of the writes reaching *at*, those some way leaves last.  Reaching keeps a value a ``+=`` re-reads (the
        ``+=`` adds to it), so a write every way from which to *at* passes a ``+=`` of the name among *writes* is
        part of that ``+=``'s value -- one chain with it, not a chain of its own."""
        added = [one for one in writes if self.augmented(one)]
        if not added:
            return list(writes)
        out = []
        for one in writes:
            through = [other.stmt for other in added if other != one]
            start = None if self.parameter(one) else one.stmt
            if not through or not self.view.must_pass(through, at, start=start):  # type: ignore[attr-defined]
                out.append(one)
        return out

    def augmented(self, binding: Binding) -> bool:
        value = self.view.value_of(binding)  # type: ignore[attr-defined]
        return not isinstance(value, Span) and value.kind == "augmented"

    def parameter(self, binding: Binding) -> bool:
        value = self.view.value_of(binding)  # type: ignore[attr-defined]
        return not isinstance(value, Span) and value.kind == "parameter"

    def bound(self, binding, depth: int, params: dict) -> T.SqlTemplate:
        key = (binding, depth)
        if key in self.seen:
            return self.hole(None, "a binding met again on its own chain")
        self.seen.add(key)
        try:
            value = self.view.value_of(binding)  # type: ignore[attr-defined]
            stmt = binding.stmt
            if isinstance(value, Span):
                got = self.text(self.view.expr_of(value), depth, params)  # type: ignore[attr-defined]
                return self.carry(got, stmt)
            if value.kind == "augmented" and value.value is not None:
                if self.in_loop(stmt):
                    raise Several(binding.name)  # a text a loop grows: its passes are b1b's (a repeat part, or unrolled)
                # the `+=` puts only what it appends into the name: the earlier value keeps its own carriers (today's
                # sqleval: str_concat keeps the earlier runs' ways; way_of's "writes the piece and puts it at once")
                earlier = self.earlier(binding, depth, params)
                operand = self.text(self.view.expr_of(value.value), depth, params)  # type: ignore[attr-defined]
                if _bare_hole(operand) and self.carriers(stmt):
                    # the whole fragment the run's own `+=` appends is a value read at run time: today's
                    # sql._fragments_out cuts it (class (a) of today's); kept, its reason saying so
                    hole = operand.parts[0]
                    assert isinstance(hole, T.Hole)
                    operand = T.SqlTemplate((T.Hole(hole.value, FRAGMENT, hole.via, hole.made),))
                return T.joined(earlier, self.carry(operand, stmt))
            if value.kind == "loop-target":
                raise Several(binding.name)  # a loop's items: b1b's
            if value.kind == "parameter" and depth == 0 and any(
                    one.name == binding.name and one.default is not None
                    for one in self.view.params_of(self.hooks.run)):  # type: ignore[attr-defined]  # fmt: skip
                raise Several(binding.name)  # its default or what a caller hands: two texts, b1b's
            if value.kind == "unpacked":
                known = self.hooks.known_unpacked(binding)  # the IN-list helper's placeholders, unpacked
                if known is not None:
                    return self.carry(known, stmt)
            return self.hole(None, f"a binding with no value said: {value.kind}")
        finally:
            self.seen.discard(key)

    def earlier(self, binding, depth: int, params: dict) -> T.SqlTemplate:
        """What the name held where the ``+=`` at *binding* reads it: the one write reaching that statement."""
        reached = self.view.values_along((), binding.stmt, local=binding.name).get(binding.name, [])  # type: ignore[attr-defined]
        writes = self.last_writes(list(dict.fromkeys(one.write for one in reached if one.write != binding)), binding.stmt)
        if len(writes) > 1:
            raise Several(binding.name)
        if not writes:
            return self.hole(None, "a += with nothing before it")
        return self.bound(writes[0], depth, params)

    def in_loop(self, stmt: StmtKey) -> bool:
        """Whether *stmt* sits in a for / while body of its own function."""
        node = self.view._stmt(stmt)  # type: ignore[attr-defined]
        current = getattr(node, "parent", None)
        while current is not None and not isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda,
                                                                ast.Module, ast.ClassDef)):  # fmt: skip
            if isinstance(current, (ast.For, ast.AsyncFor, ast.While)) and node is not getattr(current, "iter", None):
                return True
            current = getattr(current, "parent", None)
        return False

    def carry(self, got: T.SqlTemplate, stmt: StmtKey) -> T.SqlTemplate:
        if _bare_hole(got) and not got.parts[0].made:  # type: ignore[union-attr]
            # a value not known at all: it enters the text where it is read (today's way starts there), so the
            # bindings it came through carry nothing
            hole = got.parts[0]
            assert isinstance(hole, T.Hole)
            return T.SqlTemplate((T.Hole(hole.value, hole.why),))
        carriers = self.carriers(stmt)
        return T.carried(got, carriers[0]) if carriers else got

    def call(self, node: E.Call, depth: int, params: dict) -> T.SqlTemplate:
        known = self.hooks.known_call(node)
        if known is not None:
            return known
        func = node.func
        if (isinstance(func, E.Attribute) and func.attr == "sub" and isinstance(func.value, E.Name)
                and func.value.id == "re" and len(node.args) == 3 and not node.keywords):  # fmt: skip
            return self.substituted(node, depth, params)
        if isinstance(func, E.Attribute):
            method = func.attr
            if method in _STR_METHODS and not node.keywords:
                return self.str_method(node, method, depth, params)
            if method == "join" and len(node.args) == 1 and not node.keywords:
                return self.joined_items(func.value, node.args[0], node, depth, params)
            if method == "format" and all(one.arg is not None for one in node.keywords):
                named = {one.arg: one.value for one in node.keywords if one.arg is not None}
                return self.formatted(func.value, node.args, depth, params, named)
        return self.returned(node, depth, params)

    def str_method(self, node: E.Call, method: str, depth: int, params: dict) -> T.SqlTemplate:
        """A str method today's sqleval runs on a text (its ``method``), over the text written with each hole as
        ``{}``: case changed part by part; strip / removeprefix / removesuffix a slice keeping each part's place;
        ``replace`` the slices between the old text's matches joined by the new text, which keeps its own place.
        Arguments must be texts with no hole; a slice through a hole is not read (a hole)."""
        assert isinstance(node.func, E.Attribute)
        plain: list[str] = []
        argument_texts: list[T.SqlTemplate] = []
        for arg in node.args:
            got_arg = self.text(arg, depth, params)
            if not all(isinstance(part, T.Literal) for part in got_arg.parts):
                return self.hole(node, "a str method with an argument not known")
            written = "".join(part.text for part in got_arg.parts)  # type: ignore[union-attr]
            if T.HOLE in written:
                return self.hole(node, "a str method with an argument not known")
            plain.append(written)
            argument_texts.append(got_arg)
        got = self.text(node.func.value, depth, params)
        if any(isinstance(part, T.Repeat) for part in got.parts):
            return self.hole(node, "a str method over a repeat part")
        s = T.reading(got).text
        sliced: Optional[T.SqlTemplate]
        if method in ("upper", "lower") and not plain:
            sliced = _mapped(got, method)
        elif method in ("strip", "lstrip", "rstrip") and len(plain) <= 1:
            out = getattr(s, method)(*plain)
            start = len(s) - len(s.lstrip(*plain)) if method in ("strip", "lstrip") else 0
            sliced = _slice(got, start, start + len(out))
        elif method == "removeprefix" and len(plain) == 1:
            sliced = _slice(got, len(plain[0]), len(s)) if s.startswith(plain[0]) else got
        elif method == "removesuffix" and len(plain) == 1:
            sliced = _slice(got, 0, len(s) - len(plain[0])) if plain[0] and s.endswith(plain[0]) else got
        elif method == "replace" and len(plain) == 2 and plain[0]:
            items: list[T.SqlTemplate] = []
            start = 0
            while True:
                found = s.find(plain[0], start)
                one = _slice(got, start, found if found >= 0 else len(s))
                if one is None:
                    return self.hole(node, "a str method cutting through a hole")
                items.append(one)
                if found < 0:
                    break
                items.append(argument_texts[1])
                start = found + len(plain[0])
            sliced = T.joined(*(one for one in items if one.parts and not _empty(one)))
        else:
            return self.hole(node, "a str method not read")
        return sliced if sliced is not None else self.hole(node, "a str method cutting through a hole")

    def formatted(self, template: E.Expr, args: Sequence[E.Expr], depth: int, params: dict,
                  named: Optional[dict] = None) -> T.SqlTemplate:  # fmt: skip
        """``"...{}...".format(a, b, k=c)`` as today's sqleval reads it: each literal part of the text parsed as a
        format string, the fields numbered across the parts in order; each ``{}`` / ``{n}`` / ``{k}`` its argument's
        text in place, the text between them keeping its part's place (``{{`` / ``}}`` one brace, cut there as today's
        pieces); a field with a spec, a conversion or an index or attribute after its name, a hole there; a field no
        argument fills, or a part that does not parse, the whole a hole.  A hole in the text is a value read at run
        time and takes no field (today's reading, and Python's while the value holds no brace: noted as assumed)."""
        named = named or {}
        written = self.text(template, depth, params)
        if any(isinstance(part, T.Repeat) for part in written.parts):
            return self.hole(template, "a format over a repeat part")
        if any(isinstance(part, T.Hole) for part in written.parts):
            self.noted.append(ASSUMED + "a format's text holds a hole whose value holds no brace")
        pieces: list[T.SqlTemplate] = []
        auto = 0
        for part in written.parts:
            if not isinstance(part, T.Literal):
                pieces.append(T.SqlTemplate((part,)))
                continue
            try:
                parsed = list(_FORMATTER.parse(part.text))
            except ValueError:
                return self.hole(template, "a format whose text does not parse")
            for literal_text, field_name, spec, conversion in parsed:
                if literal_text:
                    pieces.append(T.SqlTemplate((T.Literal(literal_text, part.at, part.via),)))
                if field_name is None:
                    continue
                head = re.match(r"[^.\[]*", field_name).group(0)  # type: ignore[union-attr]  # it matches every text
                if head == "":
                    argument: Optional[E.Expr] = args[auto] if auto < len(args) else None
                    auto += 1
                elif head.isdigit():
                    argument = args[int(head)] if int(head) < len(args) else None
                else:
                    argument = named.get(head)
                if argument is None:
                    return self.hole(template, "a format field with no argument")
                if spec or conversion or head != field_name:
                    pieces.append(self.hole(argument, "a format field with a spec, a conversion or an index"))
                    continue
                pieces.append(self.text(argument, depth, params))
        return T.joined(*(one for one in pieces if one.parts and not _empty(one)))

    def joined_items(self, sep: E.Expr, items: E.Expr, node: E.Call, depth: int, params: dict) -> T.SqlTemplate:
        """``sep.join(items)``: over a list or tuple display of str constants -- written there, or the one binding
        of a name -- each item where the display wrote it, each separator at the join's statement; else a hole the
        join made, entered at its statement (today's str_join of items not known)."""
        join_at = self.statement(node.span)
        if isinstance(items, E.Other) and items.ast_type in ("GeneratorExp", "ListComp", "SetComp"):
            raise Several("a comprehension's items")  # read item by item over what it iterates: b1b's
        separator = self.text(sep, depth, params)
        display = items
        if isinstance(display, E.Name) and len(display.bindings) == 1 and display.id not in params:
            value = self.view.value_of(display.bindings[0])  # type: ignore[attr-defined]
            display = self.view.expr_of(value) if isinstance(value, Span) else display  # type: ignore[attr-defined]
        if isinstance(items, E.Name) and len(items.bindings) == 1 and self.mutated(items.bindings[0]):
            via = self.carriers(join_at) if join_at is not None else ()
            return T.SqlTemplate((T.Hole(node, "a join of a list built along paths", via, made=True),))
        if (join_at is not None and len(separator.parts) == 1 and isinstance(separator.parts[0], T.Literal)
                and isinstance(display, E.Container) and display.kind in ("list", "tuple")
                and all(isinstance(one, E.Constant) and isinstance(one.value, str) for one in display.elts)):  # fmt: skip
            items_at = self.statement(display.span)
            if items_at is None:
                return self.hole(node, "a join of items with no place")
            parts: list[T.Part] = []
            for index, one in enumerate(display.elts):
                if index:
                    parts.append(T.Literal(separator.parts[0].text, join_at, self.carriers(join_at)))  # type: ignore[union-attr]
                parts.append(T.Literal(str(one.value), items_at, self.carriers(items_at)))  # type: ignore[union-attr]
            return T.SqlTemplate(tuple(parts))
        via = self.carriers(join_at) if join_at is not None else ()
        return T.SqlTemplate((T.Hole(node, "a join of items not known", via, made=True),))

    def mutated(self, binding: Binding) -> bool:
        """Whether a read *binding* reaches is changed in place: the receiver of an append / extend / insert /
        remove / update / setdefault / pop call, or a subscript store's container."""
        for span in self.view.uses_of(binding):  # type: ignore[attr-defined]
            node = self.view._expr(span)  # type: ignore[attr-defined]
            parent = getattr(node, "parent", None)
            if isinstance(parent, ast.Attribute) and parent.attr in _MUTATORS and isinstance(
                    getattr(parent, "parent", None), ast.Call):  # fmt: skip
                return True
            if isinstance(parent, ast.Subscript) and isinstance(parent.ctx, (ast.Store, ast.Del)):
                return True
        return False

    def looked_up(self, node: E.Subscript, depth: int, params: dict) -> T.SqlTemplate:
        """A dict display -- written there, or the one binding of a name not changed in place -- read by a constant
        key it holds: that value's text; by a key not known: its values are Set members (b1b's).  Else a hole."""
        display = node.value
        if isinstance(display, E.Name) and len(display.bindings) == 1 and display.id not in params:
            if self.mutated(display.bindings[0]):
                return self.hole(node, "a subscript of a mapping built along paths")
            value = self.view.value_of(display.bindings[0])  # type: ignore[attr-defined]
            display = self.view.expr_of(value) if isinstance(value, Span) else display  # type: ignore[attr-defined]
        if not (isinstance(display, E.Container) and display.kind == "dict" and display.keys is not None):
            return self.hole(node, "a subscript")
        if isinstance(node.index, E.Constant):
            for key, value in zip(display.keys, display.elts, strict=True):
                if isinstance(key, E.Constant) and key.value == node.index.value and key.type == node.index.type:
                    return self.text(value, depth, params)
            return self.hole(node, "a subscript by a key the display does not hold")
        raise Several("a mapping read by a key not known")  # its values: Set members, b1b's

    def substituted(self, node: E.Call, depth: int, params: dict) -> T.SqlTemplate:
        """``re.sub(pattern, repl, text)`` with a constant pattern and replacement, as today's sqleval._resub: the
        pattern run over the whole text written with each hole as ``{}``; what it does not touch keeps where it was
        written, what it writes is the call's statement; a match cutting through a hole is not read (a hole)."""
        pattern, repl, value = node.args
        if not (isinstance(pattern, E.Constant) and isinstance(pattern.value, str)
                and isinstance(repl, E.Constant) and isinstance(repl.value, str)):  # fmt: skip
            return self.hole(node, "a re.sub not written with constants")
        got = self.text(value, depth, params)
        if any(isinstance(part, T.Repeat) for part in got.parts):
            return self.hole(node, "a re.sub over a repeat part")
        s = T.reading(got).text
        try:
            compiled = re.compile(pattern.value)
            matches = list(compiled.finditer(s))
            written = [match.expand(repl.value) for match in matches]
        except (re.error, IndexError):
            return self.hole(node, "a re.sub not read")
        call_at = self.statement(node.span)
        pieces: list[T.SqlTemplate] = []
        at = 0
        for match, one in zip(matches, written, strict=True):
            kept = _slice(got, at, match.start())
            if kept is None:
                return self.hole(node, "a re.sub cutting through a hole")
            pieces.append(kept)
            if one and call_at is not None:
                pieces.append(T.SqlTemplate((T.Literal(one, call_at, self.carriers(call_at)),)))
            at = match.end()
        rest = _slice(got, at, len(s))
        if rest is None:
            return self.hole(node, "a re.sub cutting through a hole")
        pieces.append(rest)
        return T.joined(*(one for one in pieces if one.parts and not _empty(one)))

    def percent(self, node: E.BinOp, depth: int, params: dict) -> T.SqlTemplate:
        """``"... %s ..." % args`` over a text written as one literal: each ``%s`` / ``%d`` / ``%i`` / ``%f`` / ``%r``
        replaced by its argument's text in place, ``%%`` read as ``%``; a mapping key (``%(name)s``) or a count that
        does not fit, a hole."""
        written = self.text(node.left, depth, params)
        if not written.parts:
            return self.hole(node, "a % format of no text")
        args = node.right.elts if isinstance(node.right, E.Container) and node.right.kind == "tuple" else (node.right,)
        pieces: list[T.SqlTemplate] = []
        used = 0
        for literal in written.parts:
            if not isinstance(literal, T.Literal):  # a hole or a repeat part holds no field this code wrote
                pieces.append(T.SqlTemplate((literal,)))
                continue
            text, at, chunk = literal.text, 0, ""
            while at < len(text):
                if text[at] != "%":
                    chunk += text[at]
                    at += 1
                    continue
                spec = text[at + 1 : at + 2]
                if spec == "%":
                    chunk += "%"
                    at += 2
                    continue
                if spec not in ("s", "d", "i", "f", "r") or used >= len(args):
                    return self.hole(node, "a % format not read")
                pieces.append(T.SqlTemplate((T.Literal(chunk, literal.at, literal.via),)))
                pieces.append(self.text(args[used], depth, params))
                used, chunk, at = used + 1, "", at + 2
            pieces.append(T.SqlTemplate((T.Literal(chunk, literal.at, literal.via),)))
        if used != len(args):
            return self.hole(node, "a % format whose arguments do not fit")
        return T.joined(*(one for one in pieces if one.parts and not _empty(one)))

    def returned(self, node: E.Call, depth: int, params: dict) -> T.SqlTemplate:
        """A callee's returned text, read in the callee with what the call hands its parameters."""
        site = node.site if node.site is not None else (SiteKey(node.span, "call") if node.span is not None else None)
        if site is None or depth >= self.hops:
            return self.hole(node, "a call")
        targets = list(self.hooks.callees(site))
        if len(targets) != 1:
            return self.hole(node, "a call with no single target")
        def_, via = targets[0]
        returned_all = self.view.returns_of(def_)  # type: ignore[attr-defined]
        returns = [one for one in returned_all if one.value is not None]
        # a bare return, or a way off the body's end, hands back None: a text of its own ("None"), as today's
        nones = any(one.value is None for one in returned_all) or any(
            one.exit.kind == "fall_off" for one in self.view.exits_of(def_))  # type: ignore[attr-defined]  # fmt: skip
        if len(returns) + nones > 1:
            raise Several(f"{def_.qualname}{NONE_TOO if nones else ''}")  # several returned texts: b1b's
        if not returns:
            return self.hole(node, "a call whose callee returns no text")
        handed = {}
        try:
            arguments = self.view.arguments_at(site, def_, via)  # type: ignore[attr-defined]
        except ViewError as error:  # a call the view cannot bind: the callee's parameters stay holes, counted
            self.noted.append(f"{VIEW_ERROR}arguments_at {type(error).__name__}")
            arguments = {}
        for name, arg in arguments.items():
            if isinstance(arg.expr, Span):
                # a default is the callee's own expression, read where it is written; an argument, in the caller
                handed[name] = (self.view.expr_of(arg.expr), {} if arg.how == "default" else params)  # type: ignore[attr-defined]
        return self.text(self.view.expr_of(returns[0].value), depth + 1, handed)  # type: ignore[attr-defined]

    def sliced(self, node: E.Subscript, depth: int, params: dict) -> T.SqlTemplate:
        """``text[:-k]`` / ``text[k:]`` with constant ints: the text's end / start cut by k characters."""
        index = node.index
        assert isinstance(index, E.Slice)
        got = self.text(node.value, depth, params)
        if index.step is not None:
            return self.hole(node, "a slice with a step")
        lower = _int(index.lower)
        upper = _int(index.upper)
        if index.lower is None and upper is not None and upper < 0:
            return _cut_end(got, -upper) or self.hole(node, "a cut past what is known")
        if index.upper is None and lower is not None and lower >= 0:
            return _cut_start(got, lower) or self.hole(node, "a cut past what is known")
        return self.hole(node, "a slice not read")


def _int(node: Optional[E.Expr]) -> Optional[int]:
    if isinstance(node, E.Constant) and node.type == "int":
        return int(node.value)  # type: ignore[arg-type]
    if isinstance(node, E.UnaryOp) and node.op == "USub" and isinstance(node.operand, E.Constant):
        value = node.operand.value
        return -value if isinstance(value, int) and not isinstance(value, bool) else None
    return None


def _slice(template: T.SqlTemplate, start: int, stop: int) -> Optional[T.SqlTemplate]:
    """*template*'s characters ``[start, stop)``, a hole read as ``{}``: each literal part cut where the bounds fall,
    keeping its place (today's sqleval.str_slice); a hole taken whole or not at all, else None."""
    if stop <= start:
        return T.SqlTemplate(())
    parts: list[T.Part] = []
    position = 0
    for part in template.parts:
        size = len(part.text) if isinstance(part, T.Literal) else len(T.HOLE)
        end = position + size
        low, high = max(start, position), min(stop, end)
        if low < high:
            if isinstance(part, T.Literal):
                parts.append(T.Literal(part.text[low - position : high - position], part.at, part.via))
            elif low == position and high == end:
                parts.append(part)
            else:
                return None
        position = end
        if position >= stop:
            break
    return T.SqlTemplate(tuple(parts))


def _mapped(template: T.SqlTemplate, method: str) -> Optional[T.SqlTemplate]:
    """A case change part by part (today's sqleval.str_map); one that changes a literal's length is not read."""
    parts: list[T.Part] = []
    for part in template.parts:
        if isinstance(part, T.Literal):
            out = getattr(part.text, method)()
            if len(out) != len(part.text):
                return None
            parts.append(T.Literal(out, part.at, part.via))
        else:
            parts.append(part)
    return T.SqlTemplate(tuple(parts))


def _bare_hole(template: T.SqlTemplate) -> bool:
    return len(template.parts) == 1 and isinstance(template.parts[0], T.Hole)


def _empty(template: T.SqlTemplate) -> bool:
    return all(isinstance(part, T.Literal) and not part.text for part in template.parts)


def _cut_end(template: T.SqlTemplate, k: int) -> Optional[T.SqlTemplate]:
    parts = list(template.parts)
    while k > 0 and parts:
        last = parts[-1]
        if not isinstance(last, T.Literal):
            return None
        if len(last.text) > k:
            parts[-1] = T.Literal(last.text[:-k], last.at, last.via)
            k = 0
        else:
            k -= len(last.text)
            parts.pop()
    return T.SqlTemplate(tuple(parts)) if k == 0 else None


def _cut_start(template: T.SqlTemplate, k: int) -> Optional[T.SqlTemplate]:
    parts = list(template.parts)
    while k > 0 and parts:
        first = parts[0]
        if not isinstance(first, T.Literal):
            return None
        if len(first.text) > k:
            parts[0] = T.Literal(first.text[k:], first.at, first.via)
            k = 0
        else:
            k -= len(first.text)
            parts.pop(0)
    return T.SqlTemplate(tuple(parts)) if k == 0 else None


def renderings(view: object, text: Span, hooks: Hooks, *, hops: int = RETURN_HOPS) -> Rendered:
    """The texts the expression at *text* may hold, as style ``sql`` Templates (b1a: one chain).  A read several
    bindings reach answers no template, ``complete`` False and why ``several`` (b1b's).  A drawn answer's why holds its
    notes (:data:`VIEW_ERROR`, :data:`ASSUMED`), complete still true."""
    reader = _Reader(view, hooks, hops)
    try:
        template = reader.text(view.expr_of(text), 0, {})  # type: ignore[attr-defined]
    except Several as several:
        return Rendered((), False, (f"several: {several.args[0]}",))
    return Rendered((template,), True, tuple(dict.fromkeys(reader.noted)))


Result = Union[Rendered]
