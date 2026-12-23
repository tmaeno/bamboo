"""The class of a value where a statement reads a name (spec 11.3 v0.45.17; the querier's P-d2 (A); design_classof
d2, the auditor's R1193 / R1217 / R1220): the corpus classes the name's value has, on a positive list of forms only,
with the premises the answer rests on, or why not.  One level: a reader composes callers itself.

- **The positive list** (R1193 1), over every binding that reaches the read (the map's own ``Name.bindings``): a
  parameter annotated with one class (``C``, ``"C"``, ``Optional[C]``, ``C | None``) -- premise
  :data:`ANNOTATION_HOLDS`; a method's first parameter -- its class, premise :data:`SELF_IS_ITS_CLASS`; a local bound
  to ``C(...)``, a corpus class with no ``__new__`` and no metaclass in its line; a local bound to a call whose call
  site is complete and whose every target returns an annotated class -- premise :data:`ANNOTATION_HOLDS`, the call
  site named in :attr:`ClassAnswer.via` --, or, unpacked from it (``status, spec = self.get()``), the class its place
  has in the ``tuple[..]`` every target returns.  Anything else is not on the list.
- **A class name** (R1217 1) is what the module binds it to at its top level: a ``class`` statement, or an import
  of a corpus module followed through re-exports up to :data:`REEXPORT_HOPS`; an import from outside the corpus, an
  assignment, a def, past the hops: no corpus class.  An enclosing function binding the name shadows it: not on the
  list (R1220 2).
- **C or any subclass** (R1193 2): :attr:`ClassAnswer.classes` holds C and every corpus subclass, by base name
  (over, so stricter); every answer rests on :data:`SUBCLASSES_IN_CORPUS`.  :meth:`ClassIndex.read_changes` names
  what may make a read of an attribute give other than the attribute as stored: a subclass binding it, a
  ``__getattribute__`` / ``__getattr__`` in the line -- read as ``none-as-NULL`` only on the pinned spec classes'
  exact body (None reads "NULL", every other value as stored).

View-only: no dump record, no build step.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Union

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.callsites import CallSite
from bamboo.codemap.core.census import ASSUMED
from bamboo.codemap.core.corpus import DefIndex, NotFound, base_name, span_of
from bamboo.codemap.core.flowview import FlowView, ValueStop, ViewError
from bamboo.codemap.core.keys import Binding, DefKey, Module, SiteKey, Span

#: The premises an answer rests on, by key (view-only PremiseKey values, spec v0.45.17; KEYS_SCHEMA does not move),
#: each with its one text -- rendered at read time.
ANNOTATION_HOLDS = "annotation-holds"
SELF_IS_ITS_CLASS = "self-is-its-class"
SUBCLASSES_IN_CORPUS = "subclasses-in-corpus"
PREMISE_TEXTS: dict[str, str] = {
    ANNOTATION_HOLDS: "a parameter's or a return's annotation is its value's class at run time: Python does not check "
                      "annotations, and a cast, an Any or a '# type: ignore' on the way would break it; the view "
                      "answers none where the annotation itself is Any or object or the def's header carries a "
                      "'# type: ignore', and it reads no caller",
    SELF_IS_ITS_CLASS: "a method's first parameter is an instance of its class or of a subclass: no call hands it "
                       "another object (an unbound K.m(other))",
    SUBCLASSES_IN_CORPUS: "every subclass of the class is in the corpus and names it as a base by its name: no library "
                          "or generated code subclasses it, and no alias or type() call makes one, where the map "
                          "would not see",
}  # fmt: skip
PREMISE_KEYS = tuple(PREMISE_TEXTS)

#: Why a name's value has no class here (closed).
NOT_ON_LIST, NO_CORPUS_CLASS, AMBIGUOUS_CLASS = "not-on-list", "no-corpus-class", "ambiguous-class"
SEVERAL_FORMS, ANNOTATION_ANY, TYPE_IGNORE = "several-forms", "annotation-any", "type-ignore"
CUSTOM_NEW, OPEN_CALL = "custom-new", "open-call"
REASONS = (NOT_ON_LIST, NO_CORPUS_CLASS, AMBIGUOUS_CLASS, SEVERAL_FORMS, ANNOTATION_ANY, TYPE_IGNORE, CUSTOM_NEW,
           OPEN_CALL)  # fmt: skip
#: What a read of an attribute may go through (ReadChange.kind) and a hook's form.
BINDS, HOOK = "binds", "hook"
NONE_AS_NULL, UNREAD = "none-as-NULL", "unread"
#: How many imports a class name is followed through to the module defining it (R1220 1); past them: no corpus class.
REEXPORT_HOPS = 3

_TYPE_IGNORE = re.compile(r"#\s*type:\s*ignore")
_ANY = ("Any", "object")
_HOOKS = ("__getattribute__", "__getattr__")
_NONE_AS_NULL = 'ret = object.__getattribute__({s}, {n})\nif ret is None:\n    return "NULL"\nreturn ret\n'


@dataclass(frozen=True)
class ClassAnswer:
    """The classes a name's value has: *named* the class the form names, *classes* it and every corpus subclass;
    *premises* as (key, verdict) pairs in :data:`PREMISE_KEYS`' order, each verdict assumed (core.census.ASSUMED; R1527:
    view-only keys, judged by the contract's listing); *via* the call sites a call-bound local rests on
    (``path:line:col``)."""

    classes: frozenset[DefKey]
    named: DefKey
    premises: tuple[tuple[str, str], ...]
    via: tuple[str, ...] = ()


@dataclass(frozen=True)
class NotAClass:
    """Why a name's value has no class here: one of :data:`REASONS`, with a free detail for display."""

    reason: str
    detail: str = ""

    def __post_init__(self) -> None:
        if self.reason not in REASONS:
            raise ValueError(f"not a class: {self.reason!r} is none of {REASONS}")


@dataclass(frozen=True)
class ReadChange:
    """What a read of an attribute may go through on a class of an answer: *kind* :data:`BINDS` (a subclass binding
    the attribute in its body; *form* "") or :data:`HOOK` (a ``__getattribute__`` / ``__getattr__``; *form*
    :data:`NONE_AS_NULL` or :data:`UNREAD`)."""

    cls: DefKey
    kind: str
    form: str = ""


ClassResult = Union[ClassAnswer, NotAClass]
_Found = tuple[DefKey, frozenset[str], tuple[str, ...]]


class ClassIndex:
    """class_of against a pin: *index* the reader's read_pin index, *view* a FlowView on it, *root* the pin (for a
    def's header text), *call_sites* the dump's call sites (item 4; none: a call-bound local is open-call)."""

    def __init__(self, index: DefIndex, view: FlowView, root: Path, call_sites: Iterable[CallSite] = ()) -> None:
        self.index = index
        self.view = view
        self.root = Path(root)
        self._sites = {site.site: site for site in call_sites}
        self._top: dict[Module, dict[str, list[tuple]]] = {}
        self._exprs: dict[Module, dict[tuple[int, int, int, int], ast.expr]] = {}
        self._defs: dict[Span, DefKey] = {record.span: key for key, record in index.records.items()}
        self._lines: dict[Module, list[str]] = {}
        self._classes_named: dict[str, list[DefKey]] = {}
        for key, record in index.records.items():
            if record.kind == "class":
                self._classes_named.setdefault(record.name, []).append(key)
        self._base_names: Optional[dict[DefKey, frozenset[str]]] = None

    # --- the answer -------------------------------------------------------------------------------------------------

    def of(self, name: E.Name) -> ClassResult:
        """The classes *name*'s value has where its statement reads it (module docstring), or why not."""
        if name.span is None or not name.bindings:
            return NotAClass(NOT_ON_LIST, "no binding reaches the read")
        found: list[_Found] = []
        for binding in name.bindings:
            one = self._binding(binding)
            if isinstance(one, NotAClass):
                return one
            found.append(one)
        named = {one[0] for one in found}
        if len(named) > 1:
            return NotAClass(SEVERAL_FORMS, ", ".join(sorted(key.qualname for key in named)))
        cls = named.pop()
        premises = {SUBCLASSES_IN_CORPUS}.union(*(one[1] for one in found))
        via = sorted({site for one in found for site in one[2]})
        return ClassAnswer(frozenset({cls} | self._subclasses(cls)), cls,
                           tuple((key, ASSUMED) for key in PREMISE_KEYS if key in premises), tuple(via))  # fmt: skip

    def read_changes(self, answer: ClassAnswer, attr: str) -> tuple[ReadChange, ...]:
        """What may make a read of *attr* on a value of *answer* give other than the attribute as stored: each class of
        *answer* other than *named* binding *attr* in its body, and *named* binding it otherwise than plainly -- a def,
        a property, any value but a constant (R1223 1) -- (binds); and each class of *answer* or corpus base of one
        defining ``__getattribute__`` / ``__getattr__`` (hook), *named* included."""
        changes = [ReadChange(cls, BINDS) for cls in _ordered(answer.classes)
                   if self._binds(cls, attr, plain_too=cls != answer.named)]  # fmt: skip
        line = set(answer.classes).union(*(self._bases(cls) for cls in answer.classes))
        for cls in _ordered(line):
            node = self.view.node_of(cls)
            for statement in getattr(node, "body", []):
                if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)) and statement.name in _HOOKS:
                    changes.append(ReadChange(cls, HOOK, NONE_AS_NULL if _none_as_null(statement) else UNREAD))
        return tuple(changes)

    # --- one binding ------------------------------------------------------------------------------------------------

    def _binding(self, binding: Binding) -> Union[_Found, NotAClass]:
        try:
            value = self.view.value_of(binding)
        except ViewError:
            return NotAClass(NOT_ON_LIST, "the binding is not read")
        if isinstance(value, ValueStop):
            if value.kind == "parameter":
                return self._parameter(binding)
            if value.kind == "unpacked" and value.value is not None and len(value.steps or ()) == 1:
                made = self._expr_at(value.value)
                if isinstance(made, ast.Call) and value.steps is not None:
                    return self._returned(made, value.value.module, value.steps[0])
            return NotAClass(NOT_ON_LIST, f"bound as {value.kind}")
        node = self._expr_at(value)
        if isinstance(node, ast.Call):
            return self._call(node, value.module, binding)
        return NotAClass(NOT_ON_LIST, f"bound to {type(node).__name__ if node is not None else 'an unread value'}")

    def _parameter(self, binding: Binding) -> Union[_Found, NotAClass]:
        key = self._defs.get(binding.stmt)
        if key is None or self.index.records[key].kind != "function":
            return NotAClass(NOT_ON_LIST, "a lambda's or an unread def's parameter")
        node = self.view.node_of(key)
        assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        args = node.args
        positional = [*args.posonlyargs, *args.args]
        arg = next((one for one in (*positional, *args.kwonlyargs) if one.arg == binding.name), None)
        if arg is None:
            return NotAClass(NOT_ON_LIST, "a * or ** parameter")
        record = self.index.records[key]
        decorators = {base_name(one) for one in node.decorator_list}
        if record.cls is not None and positional and positional[0] is arg and "staticmethod" not in decorators:
            if "classmethod" in decorators:
                return NotAClass(NOT_ON_LIST, "a classmethod's first parameter is a class object")
            return record.cls, frozenset({SELF_IS_ITS_CLASS}), ()
        if arg.annotation is None:
            return NotAClass(NOT_ON_LIST, "an unannotated parameter")
        if self._type_ignored(key, node):
            return NotAClass(TYPE_IGNORE, f"{key.module.path}:{node.lineno}")
        cls = self._annotated(arg.annotation, key)
        return cls if isinstance(cls, NotAClass) else (cls, frozenset({ANNOTATION_HOLDS}), ())

    def _call(self, call: ast.Call, module: Module, binding: Binding) -> Union[_Found, NotAClass]:
        holder = self.view.function_of(binding.stmt)
        head = _head(call.func)
        if head is not None and not self._shadowed(holder, head):
            made = self._class_named(module, call.func, 0)
            if isinstance(made, DefKey) and self.index.records[made].kind == "class":
                custom = self._custom_new(made)
                return custom if custom is not None else (made, frozenset(), ())
        return self._returned(call, module, None)

    def _returned(self, call: ast.Call, module: Module, place: Optional[int]) -> Union[_Found, NotAClass]:
        """The one class every target of *call* is annotated to return, or to return at *place* of a tuple."""
        site = self._sites.get(SiteKey(span_of(module, call), "call"))
        if site is None or not site.outcomes or any(one.open or one.closed or not one.targets for one in site.outcomes):
            return NotAClass(OPEN_CALL, f"{module.path}:{call.lineno}")
        classes: set[DefKey] = set()
        for outcome in site.outcomes:
            for target in outcome.targets:
                node = self.view.node_of(target.def_)
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.returns is None:
                    return NotAClass(NOT_ON_LIST, f"{target.def_.qualname} has no return annotation")
                if self._type_ignored(target.def_, node):
                    return NotAClass(TYPE_IGNORE, f"{target.def_.module.path}:{node.lineno}")
                returns = node.returns if place is None else _part_of(node.returns, place)
                if returns is None:
                    return NotAClass(NOT_ON_LIST, f"{target.def_.qualname} returns no tuple of parts")
                cls = self._annotated(returns, target.def_)
                if isinstance(cls, NotAClass):
                    return cls
                classes.add(cls)
        if len(classes) != 1:
            return NotAClass(SEVERAL_FORMS, ", ".join(sorted(key.qualname for key in classes)))
        return classes.pop(), frozenset({ANNOTATION_HOLDS}), (f"{module.path}:{call.lineno}:{call.col_offset}",)

    # --- a class name -----------------------------------------------------------------------------------------------

    def _annotated(self, annotation: ast.expr, def_: DefKey) -> Union[DefKey, NotAClass]:
        """The one class *annotation* (of *def_*'s header) names, through its module's bindings."""
        expr: Optional[ast.expr] = annotation
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            try:
                expr = ast.parse(expr.value, mode="eval").body
            except SyntaxError:
                return NotAClass(NOT_ON_LIST, "a string annotation that does not parse")
        expr = _unwrapped(expr)
        if expr is None:
            return NotAClass(NOT_ON_LIST, "an annotation of no single class")
        if (isinstance(expr, ast.Name) and expr.id in _ANY) or (isinstance(expr, ast.Attribute) and expr.attr == "Any"):
            return NotAClass(ANNOTATION_ANY, ast.unparse(expr))
        head = _head(expr)
        if head is None:
            return NotAClass(NOT_ON_LIST, "an annotation of no single class")
        if self._shadowed(self._enclosing_function(def_), head):
            return NotAClass(NOT_ON_LIST, f"{head} bound by an enclosing function")
        owner = self.index.records[def_].cls
        if owner is not None and self._binds(owner, head, plain_too=True):
            # a method's annotations are evaluated in its class's body at def time (R1223 2)
            return NotAClass(NOT_ON_LIST, f"{head} bound by the class body of {owner.qualname}")
        cls = self._class_named(def_.module, expr, 0)
        if isinstance(cls, DefKey) and self.index.records[cls].kind != "class":
            return NotAClass(NO_CORPUS_CLASS, f"{cls.qualname} is no class")
        return cls

    def _class_named(self, module: Module, expr: ast.expr, hops: int) -> Union[DefKey, NotAClass]:
        """What *expr* (a name or a dotted name) is bound to at *module*'s top level: a corpus class or def, or why
        not (R1217 1)."""
        if isinstance(expr, ast.Name):
            return self._resolved(module, expr.id, hops)
        dotted = _dotted(expr)
        if dotted is None:
            return NotAClass(NOT_ON_LIST, "an annotation of no single class")
        path, attr = dotted.rsplit(".", 1)
        head = path.split(".", 1)[0]
        bound = self._top_of(module).get(head, [])
        if len(bound) != 1 or bound[0][0] not in ("module", "from"):
            return NotAClass(NO_CORPUS_CLASS, f"{head} is no one imported module")
        held = bound[0]
        # `import a.b` binds a to a; `import a.b as m` binds m to a.b; `from a import b` binds b to a.b where a.b is a
        # module
        start = held[1] if held[0] == "module" else f"{held[1]}.{held[2]}"
        target = self._module_named(start + path[len(head):])
        if target is None:
            return NotAClass(NO_CORPUS_CLASS, f"{path} is outside the corpus")
        return self._resolved(target, attr, hops + 1)

    def _resolved(self, module: Module, name: str, hops: int) -> Union[DefKey, NotAClass]:
        if hops > REEXPORT_HOPS:
            return NotAClass(NO_CORPUS_CLASS, f"{name}: re-exported past {REEXPORT_HOPS} hops")
        bound = self._top_of(module).get(name, [])
        if not bound:
            return NotAClass(NO_CORPUS_CLASS, f"{name} is not bound at {module.path}'s top level")
        found: set[DefKey] = set()
        for one in bound:
            if one[0] == "def":
                record = self.index.record_of(one[1])
                if record is None:
                    return NotAClass(NO_CORPUS_CLASS, f"{name}: a definition the index lacks")
                found.add(record.key)
            elif one[0] == "from":
                target = self._module_named(one[1])
                if target is None:
                    return NotAClass(NO_CORPUS_CLASS, f"{name} imported from {one[1] or '.'}, outside the corpus")
                got = self._resolved(target, one[2], hops + 1)
                if isinstance(got, NotAClass):
                    return got
                found.add(got)
            else:
                return NotAClass(NO_CORPUS_CLASS, f"{name} bound by {one[0]} at {module.path}'s top level")
        if len(found) > 1:
            return NotAClass(AMBIGUOUS_CLASS, ", ".join(sorted(key.qualname for key in found)))
        return found.pop()

    def _top_of(self, module: Module) -> dict[str, list[tuple]]:
        """*module*'s top-level bindings by name: ("def", node) for a class or def statement, ("from", module, name)
        for a from-import, ("module", dotted) for an import, (kind,) for any other binding."""
        if module not in self._top:
            found: dict[str, list[tuple]] = {}
            package = module.path[: -len(".py")].split("/")[:-1]
            for statement in _top_statements(self.index.trees[module].body):
                for name, held in _binds_of(statement, package):
                    found.setdefault(name, []).append(held)
            self._top[module] = found
        return self._top[module]

    def _module_named(self, dotted: str) -> Optional[Module]:
        if not dotted:
            return None
        base = dotted.replace(".", "/")
        for path in (f"{base}.py", f"{base}/__init__.py"):
            found = self.index.module_at(path)
            if not isinstance(found, NotFound):
                return found
        return None

    # --- the class's line -------------------------------------------------------------------------------------------

    def _subclasses(self, cls: DefKey) -> set[DefKey]:
        """*cls*'s corpus subclasses, transitively, by base name (every class naming its name as a base: over)."""
        if self._base_names is None:
            self._base_names = {key: frozenset(base_name(one) for one in getattr(self.view.node_of(key), "bases", []))
                                for keys in self._classes_named.values() for key in keys}  # fmt: skip
        found: set[DefKey] = set()
        todo = [cls]
        while todo:
            name = self.index.records[todo.pop()].name
            for key, names in self._base_names.items():
                if key not in found and name in names:
                    found.add(key)
                    todo.append(key)
        found.discard(cls)
        return found

    def _bases(self, cls: DefKey) -> set[DefKey]:
        """*cls*'s corpus bases, transitively, by base name (every corpus class of the name: over)."""
        found: set[DefKey] = set()
        todo = [cls]
        while todo:
            node = self.view.node_of(todo.pop())
            for base in getattr(node, "bases", []):
                for key in self._classes_named.get(base_name(base), []):
                    if key not in found and key != cls:
                        found.add(key)
                        todo.append(key)
        return found

    def _custom_new(self, cls: DefKey) -> Optional[NotAClass]:
        for key in (cls, *_ordered(self._bases(cls))):
            node = self.view.node_of(key)
            if any(one.arg == "metaclass" for one in getattr(node, "keywords", [])):
                return NotAClass(CUSTOM_NEW, f"{key.qualname} names a metaclass")
            if any(isinstance(one, (ast.FunctionDef, ast.AsyncFunctionDef)) and one.name == "__new__"
                   for one in getattr(node, "body", [])):  # fmt: skip
                return NotAClass(CUSTOM_NEW, f"{key.qualname} defines __new__")
        return None

    def _binds(self, cls: DefKey, attr: str, plain_too: bool) -> bool:
        """Whether *cls*'s own body binds *attr*: a def or a class of the name, or an assignment to it whose value is no
        constant (a property(...), a descriptor) -- and, where *plain_too*, also a plain binding: an assignment of a
        constant, an annotation alone, a name in ``__slots__``."""
        for statement in _top_statements(getattr(self.view.node_of(cls), "body", [])):
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and statement.name == attr:
                return True
            targets = statement.targets if isinstance(statement, ast.Assign) else (
                [statement.target] if isinstance(statement, ast.AnnAssign) else [])  # fmt: skip
            value = getattr(statement, "value", None)
            for target in targets:
                if isinstance(target, ast.Name) and target.id == attr:
                    if plain_too or not (value is None or isinstance(value, ast.Constant)):
                        return True
                if plain_too and isinstance(target, ast.Name) and target.id == "__slots__":
                    if any(isinstance(one, ast.Constant) and one.value == attr for one in ast.walk(value or ast.Pass())):
                        return True
            if plain_too and isinstance(statement, (ast.Import, ast.ImportFrom)):
                if any((alias.asname or alias.name).split(".")[0] == attr for alias in statement.names):
                    return True
        return False

    # --- scopes and text --------------------------------------------------------------------------------------------

    def _enclosing_function(self, def_: DefKey) -> Optional[DefKey]:
        """The function scope enclosing *def_* (a def nested in a function), None at a module's or a class's top."""
        parent = self.index.records[def_].parent
        while isinstance(parent, DefKey) and self.index.records[parent].kind == "class":
            parent = self.index.records[parent].parent
        return parent if isinstance(parent, DefKey) else None

    def _shadowed(self, function: Optional[DefKey], name: str) -> bool:
        """Whether *function* or a function scope enclosing it binds *name*."""
        while function is not None:
            if any(one.binding.name == name for one in self.view.bindings_of(function)):
                return True
            function = self._enclosing_function(function)
        return False

    def _type_ignored(self, def_: DefKey, node: Union[ast.FunctionDef, ast.AsyncFunctionDef]) -> bool:
        """Whether a ``# type: ignore`` sits on *node*'s header lines (the ``def`` line to its body's first)."""
        lines = self._lines_of(def_.module)
        end = max(node.lineno, node.body[0].lineno - 1) if node.body else node.lineno
        return any(_TYPE_IGNORE.search(lines[i - 1]) for i in range(node.lineno, end + 1) if i <= len(lines))

    def _lines_of(self, module: Module) -> list[str]:
        if module not in self._lines:
            data = (self.root / module.path).read_bytes()
            encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
            self._lines[module] = io.TextIOWrapper(io.BytesIO(data), encoding=encoding, newline=None).readlines()
        return self._lines[module]

    def _expr_at(self, span: Span) -> Optional[ast.expr]:
        if span.module not in self._exprs:
            self._exprs[span.module] = {}
            for node in ast.walk(self.index.trees[span.module]):
                if isinstance(node, ast.expr):
                    place = (node.lineno, node.col_offset, node.end_lineno or node.lineno,
                             node.end_col_offset if node.end_col_offset is not None else node.col_offset)  # fmt: skip
                    self._exprs[span.module].setdefault(place, node)
        return self._exprs[span.module].get((span.line, span.col, span.end_line, span.end_col))


def _ordered(keys: Iterable[DefKey]) -> list[DefKey]:
    return sorted(keys, key=lambda key: (key.module.path, key.qualname, key.ordinal))


def _part_of(annotation: ast.expr, place: int) -> Optional[ast.expr]:
    """What *annotation*, a ``tuple[A, B]``, says of its part at *place*; None for any other (a None in its place would
    raise where it is unpacked: ``tuple[A, B] | None`` is read as the tuple).  ``tuple[A, ...]`` has no places."""
    expr: Optional[ast.expr] = annotation
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        try:
            expr = ast.parse(expr.value, mode="eval").body
        except SyntaxError:
            return None
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
        sides = [one for one in (expr.left, expr.right) if not (isinstance(one, ast.Constant) and one.value is None)]
        expr = sides[0] if len(sides) == 1 else None
    if isinstance(expr, ast.Subscript) and _dotted(expr.value) == "Optional":
        expr = expr.slice
    if not (isinstance(expr, ast.Subscript) and _dotted(expr.value) in ("tuple", "Tuple")):
        return None
    parts = expr.slice.elts if isinstance(expr.slice, ast.Tuple) else [expr.slice]
    if place >= len(parts) or any(isinstance(one, ast.Starred) or (isinstance(one, ast.Constant) and one.value is ...)
                                  for one in parts):  # fmt: skip
        return None
    return parts[place]


def _unwrapped(expr: Optional[ast.expr]) -> Optional[ast.expr]:
    """``Optional[C]``, ``Union[C, None]`` and ``C | None`` as C; other subscripts and unions: None."""
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
        sides = [one for one in (expr.left, expr.right) if not (isinstance(one, ast.Constant) and one.value is None)]
        return _unwrapped(sides[0]) if len(sides) == 1 else None
    if isinstance(expr, ast.Subscript):
        outer = _dotted(expr.value) or ""
        inner = expr.slice
        if outer.rsplit(".", 1)[-1] == "Optional":
            return _unwrapped(inner)
        if outer.rsplit(".", 1)[-1] == "Union" and isinstance(inner, ast.Tuple):
            sides = [one for one in inner.elts if not (isinstance(one, ast.Constant) and one.value is None)]
            return _unwrapped(sides[0]) if len(sides) == 1 else None
        return None
    return expr if isinstance(expr, (ast.Name, ast.Attribute)) else None


def _dotted(expr: ast.expr) -> Optional[str]:
    parts: list[str] = []
    while isinstance(expr, ast.Attribute):
        parts.append(expr.attr)
        expr = expr.value
    if not isinstance(expr, ast.Name):
        return None
    return ".".join([expr.id, *reversed(parts)])


def _head(expr: ast.expr) -> Optional[str]:
    dotted = _dotted(expr)
    return dotted.split(".", 1)[0] if dotted is not None else None


def _top_statements(body: list[ast.stmt]) -> Iterable[ast.stmt]:
    """A module's top-level statements, those inside top-level if / try / with included (never a def's or class's)."""
    for statement in body:
        yield statement
        if isinstance(statement, (ast.If, ast.While, ast.For, ast.AsyncFor)):
            yield from _top_statements([*statement.body, *statement.orelse])
        elif isinstance(statement, (ast.With, ast.AsyncWith)):
            yield from _top_statements(statement.body)
        elif isinstance(statement, ast.Try):
            yield from _top_statements([*statement.body, *(one for h in statement.handlers for one in h.body),
                                        *statement.orelse, *statement.finalbody])  # fmt: skip


def _binds_of(statement: ast.stmt, package: list[str]) -> Iterable[tuple[str, tuple]]:
    """The names *statement* binds itself (not its nested statements) and how."""
    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        yield statement.name, ("def", statement)
    elif isinstance(statement, ast.Import):
        for alias in statement.names:
            if alias.asname:
                yield alias.asname, ("module", alias.name)
            else:
                yield alias.name.split(".")[0], ("module", alias.name.split(".")[0])
    elif isinstance(statement, ast.ImportFrom):
        if statement.level:
            base = package[: len(package) - (statement.level - 1)] if statement.level > 1 else package
            module = ".".join([*base, *([statement.module] if statement.module else [])])
        else:
            module = statement.module or ""
        for alias in statement.names:
            yield alias.asname or alias.name, ("from", module, alias.name)
    else:
        targets: list[ast.AST] = []
        if isinstance(statement, ast.Assign):
            targets = list(statement.targets)
        elif isinstance(statement, (ast.AnnAssign, ast.AugAssign)):
            targets = [statement.target]
        elif isinstance(statement, (ast.For, ast.AsyncFor)):
            targets = [statement.target]
        elif isinstance(statement, (ast.With, ast.AsyncWith)):
            targets = [one.optional_vars for one in statement.items if one.optional_vars is not None]
        for target in targets:
            for node in ast.walk(target):
                if isinstance(node, ast.Name):
                    yield node.id, (type(statement).__name__.lower(),)


def _none_as_null(node: Union[ast.FunctionDef, ast.AsyncFunctionDef]) -> bool:
    """Whether *node* is ``__getattribute__(self, name)`` with exactly the pinned spec classes' body (JobSpec.py:389,
    FileSpec.py:93, DatasetSpec.py:61 on pin s): None reads "NULL", every other value as stored."""
    args = node.args
    if node.name != "__getattribute__" or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg:
        return False
    if len(args.args) != 2:
        return False
    body = list(node.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]  # a docstring
    want = ast.parse(_NONE_AS_NULL.format(s=args.args[0].arg, n=args.args[1].arg)).body
    return len(body) == len(want) and all(ast.dump(one) == ast.dump(two) for one, two in zip(body, want, strict=True))

