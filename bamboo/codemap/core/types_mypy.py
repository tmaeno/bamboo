"""Types from mypy (spec v0.6 section 3, PY-TYPE; design p216 section 4): the one module of the map that imports mypy.

:func:`check` runs mypy over the corpus's modules once and answers in the map's keys only -- no mypy object leaves
this module:

- :meth:`Types.receiver_classes` -- the classes an expression's value is an instance of, by the expression's Span: a
  union gives each member, ``Optional`` adds ``builtins.None``; a class object (``A`` in ``A.f(a)``, a ``type[A]``) is a
  :class:`ClassObject`;
- :meth:`Types.callee_defs` -- the definitions a call runs, by the call's Span: a method of each class of a union
  receiver, an overloaded function's implementation (the ``@overload`` items are typing's, never run), the class a
  class call makes, an instance's ``__call__``;
- :meth:`Types.value_callees` -- the definitions a call of a name's or an attribute's value would run, where no call
  of it is written: a decorator, which Python calls;
- :meth:`Types.mro` -- a corpus class's method resolution order;
- :meth:`Types.overrides` -- the methods a corpus class runs of the corpus's that a class outside the corpus in its
  order defines too: what outside code calling its own method may run instead (design p216 5.2.2).

A class or function of the corpus is its :class:`DefKey`; one outside it its :class:`OutsideType`, by its fully
qualified name.  Where mypy names no class -- an ``Any``, code mypy did not check -- the answer is :class:`Unknown` with
why, never a guess.  Code mypy finds unreachable -- a branch the annotations rule out, a platform's or a version's
branch, a statement after a ``return`` -- is answered ``Unknown("unreachable")``: mypy does not check it, and Python
runs a branch the annotations rule out wherever an annotation is wrong.

mypy's nodes are joined to the ``ast`` nodes the map reads by their Span and kind.  mypy's own parser
(``native_parser=False``) places every node at ``ast``'s numbers: its native parser (mypy 2's default) counts columns
of lines with non-ASCII text otherwise.  A mypy node no ``ast`` node of its kind sits at -- what mypy makes itself, an
f-string's ``"".join`` -- is skipped and counted in :attr:`Types.report`; the join never raises.

The run: Python 3.11 on Linux, the bodies of unannotated functions checked, the corpus's modules given as text (so
mypy checks each, whatever its cache holds), no site-packages: a module outside the corpus and the standard library is
missing, and its values are ``Any``.  A cache directory, if given, holds only what mypy reads besides the corpus (the
standard library's stubs); it must sit outside every tree.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import os
from collections import Counter, OrderedDict
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Union

import mypy.version
from mypy import build
from mypy.modulefinder import BuildSource
from mypy.nodes import (
    FUNC_NO_INFO,
    Block,
    CallExpr,
    ClassDef,
    Decorator,
    Expression,
    FuncDef,
    LambdaExpr,
    MemberExpr,
    MypyFile,
    NameExpr,
    Node,
    OverloadedFuncDef,
    TypeInfo,
    Var,
)
from mypy.options import Options
from mypy.server.subexpr import get_subexpressions
from mypy.types import (
    AnyType,
    CallableType,
    Instance,
    LiteralType,
    NoneType,
    Overloaded,
    ParamSpecType,
    TupleType,
    Type,
    TypedDictType,
    TypeOfAny,
    TypeType,
    TypeVarTupleType,
    TypeVarType,
    UninhabitedType,
    UnionType,
    get_proper_type,
)

from bamboo.codemap.core.corpus import KEY_ATTRIBUTE, DefIndex
from bamboo.codemap.core.keys import DefKey, Module, OutsideType, Span

#: The Python mypy reads the corpus as (spec 3): the dump's stamp gives it with :data:`MYPY_VERSION`.
PYTHON_VERSION = (3, 11)
PLATFORM = "linux"
MYPY_VERSION = mypy.version.__version__

#: The dump's stamp of the run (``MapFragment.types_from``).
STAMP = f"mypy {MYPY_VERSION}, python {PYTHON_VERSION[0]}.{PYTHON_VERSION[1]} {PLATFORM}"

#: ``None``'s class, as a union member: ``Optional[B]`` is ``B`` and this.
NONE_TYPE = OutsideType("builtins.None")


@dataclass(frozen=True, slots=True)
class Unknown:
    """mypy names no class or definition here, and why:

    - mypy's ``Any``: ``unannotated``, ``explicit``, ``missing-import`` (a module outside the corpus and the standard
      library), ``omitted-generics``, ``error``, ``special-form``, ``artifact``;
    - ``unreachable``: the expression is in code mypy finds unreachable (it reports the statement, or its semantic
      analysis drops the block: ``if sys.platform == "win32":``);
    - ``not-checked``: mypy gave the expression no type (an annotation, a join miss);
    - ``class-without-def``: a corpus class no ``class`` statement makes (``namedtuple(...)``, ``NewType``);
    - ``def-not-indexed``: a corpus definition the definition index does not hold;
    - ``generated``: a method mypy makes for a corpus class (a dataclass's ``__init__``);
    - ``no-definition``: a callable value mypy knows by its signature only (a ``Callable`` parameter, a lambda);
    - ``overload-without-implementation``: ``@overload`` items in the corpus with no implementation after them;
    - ``span-of-two``: two expressions of the corpus share the Span asked of;
    - ``any-class``: a type that says nothing of its object's class (:meth:`Types.store_classes` alone).
    """

    reason: str


@dataclass(frozen=True, slots=True)
class ClassObject:
    """The class itself as a value: ``A`` in ``A.f(a)``, a ``type[A]`` parameter."""

    cls: Union[DefKey, OutsideType]


#: Outside types whose instances need not carry them in their MRO -- protocols (structural), and ABCs (a class may be
#: registered, or match a __subclasshook__).
STRUCTURAL_HEADS = ("collections.abc.", "numbers.", "typing.", "typing_extensions.", "_collections_abc.")
STRUCTURAL = frozenset({"os.PathLike", "abc.ABC", "typing.Protocol", "typing_extensions.Protocol"})

Receiver = Union[DefKey, OutsideType, ClassObject]
Callee = Union[DefKey, OutsideType]
Receivers = Union[tuple[Receiver, ...], Unknown]
Callees = Union[tuple[Callee, ...], Unknown]
#: A class's MRO: its classes in order; an :class:`Unknown` last where a base is ``Any`` (mypy's ``fallback_to_any``).
Mro = Union[tuple[Union[DefKey, OutsideType, Unknown], ...], Unknown]

NOT_CHECKED = Unknown("not-checked")
UNREACHABLE = Unknown("unreachable")
#: mypy's report of a statement it finds unreachable (``warn_unreachable``): the statement and the ones after it in its
#: block are not checked.
_UNREACHABLE_STATEMENT = "Statement is unreachable"

#: How many misses :attr:`Types.misses` keeps for one outcome and kind of expression.
MISSES_KEPT = 50
#: The answers of the last runs, by the exact sources mypy read (:func:`check`; tmaeno 2026-12-07): a reader that
#: builds its Calls again over the same texts -- the build's re-read of each module's stops, derive-strategy --
#: reuses one run.  Only answers are kept (a :class:`Types`: spans, definitions' keys, reasons; no node of any
#: reader's trees).  0 keeps none: the test session sets it, so a test patching the adapter is never answered from
#: another test's run.
MEMO_SIZE = 2
_MEMO: OrderedDict[str, Types] = OrderedDict()
#: ``runs`` and ``reused``: how often :func:`check` ran mypy and how often it answered from :data:`_MEMO`.
memo_report: Counter[str] = Counter()

_ANY_REASONS = {
    TypeOfAny.unannotated: "unannotated",
    TypeOfAny.explicit: "explicit",
    TypeOfAny.from_unimported_type: "missing-import",
    TypeOfAny.from_omitted_generics: "omitted-generics",
    TypeOfAny.from_error: "error",
    TypeOfAny.special_form: "special-form",
    TypeOfAny.implementation_artifact: "artifact",
    TypeOfAny.suggestion_engine: "artifact",
}

#: The ``ast`` kinds a mypy expression may join, by the mypy class's name.  mypy's other expressions (``TypeVarExpr``,
#: ``NamedTupleExpr``, ...) stand for a call it read; the call joins.
_AST_KINDS: dict[str, tuple[type[ast.expr], ...]] = {
    "NameExpr": (ast.Name, ast.Constant),  # ``True``, ``False``, ``None`` are names to mypy
    "MemberExpr": (ast.Attribute,),
    "SuperExpr": (ast.Attribute,),  # ``super().f``
    "CallExpr": (ast.Call, ast.JoinedStr),  # mypy reads an f-string as ``"".join([...])`` or ``"{}".format(x)``
    "CastExpr": (ast.Call,),
    "AssertTypeExpr": (ast.Call,),
    "RevealExpr": (ast.Call,),
    "IndexExpr": (ast.Subscript,),
    "TypeApplication": (ast.Subscript,),
    "OpExpr": (ast.BinOp, ast.BoolOp),
    "ComparisonExpr": (ast.Compare,),
    "UnaryExpr": (ast.UnaryOp,),
    "IntExpr": (ast.Constant,),
    "FloatExpr": (ast.Constant,),
    "ComplexExpr": (ast.Constant,),
    "StrExpr": (ast.Constant,),
    "BytesExpr": (ast.Constant,),
    "EllipsisExpr": (ast.Constant,),
    "ListExpr": (ast.List,),
    "TupleExpr": (ast.Tuple,),
    "DictExpr": (ast.Dict,),
    "SetExpr": (ast.Set,),
    "ListComprehension": (ast.ListComp,),
    "SetComprehension": (ast.SetComp,),
    "DictionaryComprehension": (ast.DictComp,),
    "GeneratorExpr": (ast.GeneratorExp,),
    "ConditionalExpr": (ast.IfExp,),
    "LambdaExpr": (ast.Lambda,),
    "SliceExpr": (ast.Slice,),
    "StarExpr": (ast.Starred,),
    "AwaitExpr": (ast.Await,),
    "YieldExpr": (ast.Yield,),
    "YieldFromExpr": (ast.YieldFrom,),
    "AssignmentExpr": (ast.NamedExpr,),
}

_Place = tuple[int, int, int, int]


class Types:
    """mypy's answers for one corpus, in the map's keys (:func:`check` makes it)."""

    def __init__(
        self,
        receivers: dict[Span, Receivers],
        callees: dict[Span, Callees],
        mros: dict[DefKey, Mro],
        report: Counter[str],
        misses: tuple[str, ...] = (),
        unreachable: Optional[dict[Module, tuple[_Place, ...]]] = None,
        values: Optional[dict[Span, Callees]] = None,
        overrides: Optional[dict[DefKey, tuple[DefKey, ...]]] = None,
        missing_modules: frozenset[str] = frozenset(),
        wrapped: Optional[dict[Span, DefKey]] = None,
        declared: Optional[dict[Span, Receivers]] = None,
        bound: Optional[dict[Span, Receivers]] = None,
        bound_callees: Optional[dict[Span, Callees]] = None,
        metaclasses: frozenset[str] = frozenset(),
        structural: frozenset[DefKey] = frozenset(),
        overridden: Optional[dict[DefKey, tuple[str, ...]]] = None,
        makers: Optional[dict[DefKey, str]] = None,
    ) -> None:
        self._receivers = receivers
        #: The outside classes a receiver named that are metaclasses (``type`` among their bases): an instance of one
        #: is a class (core.bounds.classish_type; R999).
        self.metaclasses = metaclasses
        #: The corpus classes whose instances need not carry them in their MRO: protocols (mypy's is_protocol) and
        #: classes whose metaclass is ABCMeta or a subclass (a class may be registered to them, or match a
        #: __subclasshook__); core typeshed reads dict / list / str subclasses so too (R1012 1).
        self.structural = structural
        self._callees = callees
        self._values = values or {}
        self._overrides = overrides or {}
        self._overridden = overridden or {}
        self._makers = makers or {}
        #: The modules the corpus imports that mypy found nowhere -- neither given (the corpus) nor in the standard
        #: library: a value of one is ``Unknown("missing-import")``.
        self.missing_modules = missing_modules
        self._wrapped = wrapped or {}
        self._declared = declared or {}
        self._bound = bound or {}
        self._bound_callees = bound_callees or {}
        self._mros = mros
        #: The statements of each module mypy finds unreachable, by their places.
        self._unreachable = unreachable or {}
        #: Where the join missed, as ``path:line:col outcome kind name``: every definition that did not join, and up
        #: to :data:`MISSES_KEPT` names, attributes and calls per outcome and kind.
        self.misses = misses
        #: How the join went: ``joined``; ``synthetic`` (a mypy node no ``ast`` node of its kind sits at);
        #: ``untyped``; ``second-on-node`` (mypy's reading of a call the call itself joined); ``ambiguous``;
        #: ``unmapped``; ``span-of-two``; ``defs`` / ``defs-joined``; ``modules-mypy-left-out``; ``mypy-errors``
        #: (mypy's own list, not read).
        self.report = report

    def receiver_classes(self, span: Span) -> Receivers:
        """The classes the value of the expression at *span* is an instance of.  In code mypy finds unreachable, a
        name's or an attribute's: the type mypy binds it to where it is bound (:meth:`bound_receivers`), else
        ``Unknown("unreachable")``."""
        found = self._receivers.get(span)
        if found is None or found == UNREACHABLE:
            bound = self._bound.get(span)
            if bound is not None:
                return bound
        return found if found is not None else self._unchecked(span)

    def any_class(self, one: Receiver) -> bool:
        """Whether an object typed as *one* may be of any class.  ``object``, ``type`` and a metaclass outside the
        corpus say nothing of it; a type variable with no bound, or bound to one of these, is read as it.  A protocol or
        an ABC, of the corpus or not, is no base its objects must have: a class matches a protocol by its members, an
        ABC by ``register()`` or a ``__subclasshook__``."""
        held = one.cls if isinstance(one, ClassObject) else one
        if isinstance(held, OutsideType):
            return (held.fqname in ("builtins.object", "builtins.type") or held.fqname in self.metaclasses
                    or held.fqname in STRUCTURAL or held.fqname.startswith(STRUCTURAL_HEADS))  # fmt: skip
        return held in self.structural

    def store_classes(self, span: Span) -> Receivers:
        """:meth:`receiver_classes` for a store: the classes whose attribute a store on the object at *span* may write,
        by what a class's order holds; ``Unknown("any-class")`` where one of them is no such bound
        (:meth:`any_class`)."""
        found = self.receiver_classes(span)
        return ANY_CLASS if isinstance(found, tuple) and any(self.any_class(one) for one in found) else found

    def bound_receivers(self, span: Span) -> Optional[Receivers]:
        """In code mypy finds unreachable (it checks none of it), the classes of the name or attribute at *span* by the
        type mypy binds the variable to where it is bound -- a module's or a function's variable, an attribute its
        class declares (tmaeno 2026-12-07, D3; Q3a's reading); ``None`` where mypy gives it none."""
        return self._bound.get(span)

    def callee_defs(self, call_span: Span) -> Callees:
        """The definitions the call at *call_span* runs, as mypy binds them.  In code mypy finds unreachable, a call
        on an attribute of a module outside the corpus runs what semantic analysis binds the attribute to, named as
        checked code names it (``posixpath.join`` for ``os.path.join``; tmaeno 2026-12-07, B), else
        ``Unknown("unreachable")``."""
        found = self._callees.get(call_span)
        if found is None or found == UNREACHABLE:
            bound = self._bound_callees.get(call_span)
            if bound is not None:
                return bound
        return found if found is not None else self._unchecked(call_span)

    def value_callees(self, span: Span) -> Callees:
        """The definitions a call of the value of the name or attribute at *span* runs: a function's, a method's, a
        class's (no call is written there: ``@deco`` is called by Python)."""
        found = self._values.get(span)
        return found if found is not None else self._unchecked(span)

    def unreachable(self, span: Span) -> bool:
        """Whether *span* is in code mypy finds unreachable (it checks none of it)."""
        return _inside(span, self._unreachable.get(span.module, ()))

    def _unchecked(self, span: Span) -> Unknown:
        """Why mypy has no answer at *span*: code it finds unreachable, or an expression it gave no type."""
        return UNREACHABLE if self.unreachable(span) else NOT_CHECKED

    def metaclass_of(self, cls: DefKey) -> Optional[str]:
        """What makes the corpus class *cls* beyond ``type``, as mypy computes it: its metaclass (declared or
        inherited) where that is not ``builtins.type``, ``typing.NamedTuple`` for a named tuple; None otherwise (the
        instance-stores census, R1421 2: such a class may run attribute code its body does not spell)."""
        return getattr(self, "_makers", {}).get(cls)  # a Types kept from before the field reads none

    def mro(self, cls: DefKey) -> Mro:
        """The method resolution order of the corpus class *cls*, itself first."""
        return self._mros.get(cls, NOT_CHECKED)

    def wrapped_def(self, span: Span) -> Optional[DefKey]:
        """The corpus definition the decorators of the name or attribute at *span* wrap, where the name's value is an
        object, not a function (``@lru_cache`` makes a ``functools._lru_cache_wrapper``): what a call of it may run is
        the reader's to say (``stdlib_facts.RUNS_THE_WRAPPED``)."""
        return self._wrapped.get(span)

    def declared_receivers(self, span: Span) -> Optional[Receivers]:
        """The classes the attribute at *span* is declared as, where mypy reports an error at a call on it with the
        type it narrowed the attribute to (``self.add_result = None`` ... ``self.add_result.is_temporary()``: mypy keeps
        an attribute's narrowing across calls that may set it); ``None`` elsewhere."""
        return self._declared.get(span)

    def overrides(self, cls: DefKey) -> tuple[DefKey, ...]:
        """The corpus methods an object of *cls* runs whose names a class outside the corpus after them in its order
        defines too (``emit`` of a ``logging.Handler`` subclass): what that class's own code may run in their place.
        ``object``'s names are not counted (every class has them), nor ``__init__`` and ``__new__`` (a class call's)."""
        return self._overrides.get(cls, ())

    def overridden(self, method: DefKey) -> tuple[str, ...]:
        """The classes outside the corpus whose method of the same name the corpus method *method* overrides, in some
        corpus class's order (:meth:`overrides`), by mypy's full names, sorted: ``("logging.Handler",)`` for a
        handler's ``emit``.  Empty where it overrides none."""
        return self._overridden.get(method, ())


def module_id(module: Module) -> str:
    """The name Python imports *module* by: ``pandaserver/taskbuffer/JobSpec.py`` is ``pandaserver.taskbuffer.JobSpec``,
    a package's ``__init__.py`` the package."""
    path = module.path[: -len(".py")] if module.path.endswith(".py") else module.path
    if path.endswith("/__init__"):
        path = path[: -len("/__init__")]
    return path.replace("/", ".")


def _options(cache_dir: Optional[str]) -> Options:
    options = Options()
    options.python_version = PYTHON_VERSION
    options.platform = PLATFORM
    options.native_parser = False
    options.export_types = True
    options.preserve_asts = True
    options.check_untyped_defs = True
    options.warn_unreachable = True  # its reports say which statements mypy did not check (``unreachable``)
    options.follow_imports = "silent"
    options.ignore_missing_imports = True
    options.no_site_packages = True
    options.incremental = cache_dir is not None
    options.cache_dir = cache_dir if cache_dir is not None else os.devnull
    return options


def check(sources: Iterable[tuple[Module, bytes]], index: DefIndex, cache_dir: Optional[str] = None) -> Types:
    """Run mypy over *sources* -- the modules *index* holds, as bytes -- and read its types into the map's keys.

    Two modules Python would import by one name are refused (``ValueError``).  *cache_dir* is mypy's cache, outside
    every tree; ``None`` writes none."""
    modules: dict[str, Module] = {}
    texts: dict[Module, bytes] = {}
    for module, source in sources:
        name = module_id(module)
        if name in modules:
            raise ValueError(f"two modules import as {name}: {modules[name].path}, {module.path}")
        modules[name] = module
        texts[module] = source
    key = _memo_key(texts) if MEMO_SIZE > 0 else None
    if key is not None and key in _MEMO:
        _MEMO.move_to_end(key)
        memo_report["reused"] += 1
        return _MEMO[key]
    memo_report["runs"] += 1
    built = build.build(
        [
            BuildSource(
                f"/{module.corpus.system}/{module.corpus.distribution}/{module.path}",
                name,
                text=importlib.util.decode_source(texts[module]),
            )
            for name, module in modules.items()
        ],
        _options(cache_dir),
    )
    reader = _Reader(modules, index, built.types)
    reader.missing_modules = frozenset(built.manager.missing_modules)
    reader.report["mypy-errors"] = len(built.errors)
    by_path = {f"/{module.corpus.system}/{module.corpus.distribution}/{module.path}": module for module in texts}
    for path, infos in built.manager.errors.error_info_map.items():
        reported = by_path.get(path)
        for info in infos if reported is not None else ():
            if info.code is not None and info.code.code == "unreachable" and info.message == _UNREACHABLE_STATEMENT:
                reader.unreachable_from(reported, info.line, info.column)  # type: ignore[arg-type]
    read = {name: built.files[name] for name in modules if name in built.files}
    reader.report["modules-mypy-left-out"] = len(modules) - len(read)
    for name, tree in read.items():
        reader.read_defs(modules[name], tree)
    for name, tree in read.items():
        reader.join(modules[name], tree)
    answers = reader.answers()
    if key is not None:
        _MEMO[key] = answers
        while len(_MEMO) > MEMO_SIZE:
            _MEMO.popitem(last=False)
    return answers


def _memo_key(texts: dict[Module, bytes]) -> str:
    """What mypy's answers depend on: its version, its options, and every module's text by its place."""
    digest = hashlib.sha256(mypy.version.__version__.encode())
    digest.update(repr(sorted(_options(None).snapshot().items())).encode())
    for module in sorted(texts, key=lambda one: (one.corpus.system, one.corpus.distribution, one.path)):
        digest.update(f"\0{module.corpus.system}/{module.corpus.distribution}/{module.path}\0".encode())
        digest.update(hashlib.sha256(texts[module]).digest())
    return digest.hexdigest()


class _Reader:
    """One run's mypy nodes read into keys; dropped, with every mypy object, when :func:`check` returns."""

    def __init__(self, modules: dict[str, Module], index: DefIndex, types: dict[Expression, Type]) -> None:
        self.modules = modules
        self.index = index
        self.type_map = types
        self.report: Counter[str] = Counter()
        self.func_keys: dict[FuncDef, DefKey] = {}
        self.unkeyed: set[FuncDef] = set()
        self.implementation: dict[FuncDef, FuncDef] = {}  # an ``@overload`` item's implementation
        self.corpus_overloads: set[OverloadedFuncDef] = set()
        self.class_keys: dict[TypeInfo, DefKey] = {}
        self.metaclasses: set[str] = set()
        self.joined: list[tuple[Span, Expression, Type, bool]] = []  # bool: an ``ast.Call`` joined
        self.misses: list[str] = []
        self.module: Optional[Module] = None
        self.interned: dict[Any, Any] = {}
        self.unreachable: dict[Module, list[_Place]] = {}
        #: In code mypy finds unreachable: what it binds each name and attribute to (:meth:`Types.bound_receivers`).
        self.bound: dict[Span, Receivers] = {}
        #: In code mypy finds unreachable: what a call on an attribute of a module outside the corpus runs
        #: (:meth:`Types.callee_defs`).
        self.bound_callees: dict[Span, Callees] = {}
        self.missing_modules: frozenset[str] = frozenset()

    # --- definitions ------------------------------------------------------------------------------------------

    def read_defs(self, module: Module, tree: MypyFile) -> None:
        """Key every ``def`` and ``class`` of *module* by where it starts, as ``ast`` and mypy both place it."""
        keys: dict[tuple[int, int, bool, str], DefKey] = {}
        for written in ast.walk(self.index.trees[module]):
            if isinstance(written, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                place = (written.lineno, written.col_offset, isinstance(written, ast.ClassDef), written.name)
                keys[place] = getattr(written, KEY_ATTRIBUTE)
        pending: list[Node] = list(tree.defs)
        while pending:
            node = pending.pop()
            if isinstance(node, Block):
                if node.is_unreachable and node.body:
                    self.unreachable_from(module, node.body[0].line, node.body[0].column)
                pending.extend(node.body)
            elif isinstance(node, OverloadedFuncDef):
                self.corpus_overloads.add(node)
                implementation = _function(node.impl) if node.impl is not None else None
                for item in node.items:
                    if implementation is not None:
                        self.implementation[_function(item)] = implementation
                    pending.append(item)
                if node.impl is not None:
                    pending.append(node.impl)
            elif isinstance(node, Decorator):
                pending.append(node.func)
            elif isinstance(node, FuncDef):
                if _generated(node):
                    self.report["defs-generated"] += 1  # a method a plugin adds (a dataclass's ``__init__``)
                else:
                    key = keys.get((node.line, node.column, False, node.name))
                    self._key_def(node, key)
                    if key is None:
                        self.misses.append(f"{module.path}:{node.line}:{node.column} unjoined def {node.name}")
                pending.append(node.body)
            elif isinstance(node, ClassDef):
                key = keys.get((node.line, node.column, True, node.name))
                self.report["defs"] += 1
                if key is not None:
                    self.class_keys[node.info] = key
                    self.report["defs-joined"] += 1
                else:
                    self.misses.append(f"{module.path}:{node.line}:{node.column} unjoined class {node.name}")
                pending.append(node.defs)
            else:
                for name in ("body", "else_body", "handlers", "finally_body", "bodies"):
                    value = getattr(node, name, None)
                    if isinstance(value, list):
                        pending.extend(one for one in value if one is not None)
                    elif value is not None:
                        pending.append(value)

    def _key_def(self, node: FuncDef, key: Optional[DefKey]) -> None:
        self.report["defs"] += 1
        if key is None:
            self.unkeyed.add(node)
        else:
            self.func_keys[node] = key
            self.report["defs-joined"] += 1

    def unreachable_from(self, module: Module, line: int, column: int) -> None:
        """The ``ast`` statement of *module* starting at *line*, *column* and the ones after it in its body: code mypy
        does not check."""
        for body in _bodies(self.index.trees[module]):
            at = next((i for i, one in enumerate(body) if (one.lineno, one.col_offset) == (line, column)), None)
            if at is not None:
                held = self.unreachable.setdefault(module, [])
                held.extend(_place(one) for one in body[at:] if _place(one) not in held)  # type: ignore[arg-type]
                self.report["unreachable-statements"] += len(body) - at
                return
        self.misses.append(f"{module.path}:{line}:{column} unjoined unreachable statement")

    # --- expressions ------------------------------------------------------------------------------------------

    def join(self, module: Module, tree: MypyFile) -> None:
        """Join *module*'s typed mypy expressions to its ``ast`` expressions, by Span and kind.

        mypy starts the expression of an f-string's ``{...}`` where the ``{...}`` starts (``FormattedValue``; in
        Python 3.11 the f-string's start) and ends it where ``ast`` does: that expression joins there too."""
        self.module = module
        nodes, formatted = _addressable(self.index.trees[module])
        at: dict[_Place, list[int]] = {}
        lambdas: dict[tuple[int, int], list[int]] = {}
        for number, node in enumerate(nodes):
            at.setdefault(_place(node), []).append(number)
            if isinstance(node, ast.Lambda):
                lambdas.setdefault((node.lineno, node.col_offset), []).append(number)
        for part in formatted:
            moved = (part.lineno, part.col_offset, *_place(part.value)[2:])
            if moved != _place(part.value):
                value = next(i for i in at[_place(part.value)] if nodes[i] is part.value)
                at.setdefault(moved, []).append(value)
        taken: set[int] = set()
        unreachable = self.unreachable.get(module, ())
        for expr in get_subexpressions(tree):
            if unreachable and isinstance(expr, (NameExpr, MemberExpr)) and expr.end_line is not None:
                self._bind_unreachable(module, expr, unreachable, at, nodes)
            if unreachable and isinstance(expr, CallExpr) and isinstance(expr.callee, MemberExpr):
                self._bind_unreachable_callee(module, expr, unreachable, at, nodes)
            typ = self.type_map.get(expr)
            kinds = _AST_KINDS.get(type(expr).__name__)
            if typ is None:
                self._count("untyped", expr)
                continue
            if kinds is None:
                self._count("unmapped", expr)
                continue
            if isinstance(expr, LambdaExpr):
                fits = lambdas.get((expr.line, expr.column), [])  # mypy places a lambda's start only
            elif expr.end_line is None or expr.end_column is None:
                self._count("synthetic", expr)
                continue
            else:
                place = (expr.line, expr.column, expr.end_line, expr.end_column)
                fits = [i for i in at.get(place, ()) if isinstance(nodes[i], kinds) and _same_name(expr, nodes[i])]
            free = [i for i in fits if i not in taken]
            if not fits:
                self._count("synthetic", expr)
            elif not free:
                self._count("second-on-node", expr)
            elif len(free) > 1:
                self._count("ambiguous", expr)
            else:
                node = nodes[free[0]]
                taken.add(free[0])
                self.report["joined"] += 1
                self.joined.append((Span(module, *_place(node)), expr, typ, isinstance(node, ast.Call)))

    def _bind_unreachable(
        self,
        module: Module,
        expr: Union[NameExpr, MemberExpr],
        unreachable: Iterable[_Place],
        at: dict[_Place, list[int]],
        nodes: list[ast.expr],
    ) -> None:
        """Record what mypy binds the name or attribute *expr* to, where *expr* is in code mypy finds unreachable."""
        if expr.end_line is None or expr.end_column is None:
            return
        place = (expr.line, expr.column, expr.end_line, expr.end_column)
        kinds = _AST_KINDS[type(expr).__name__]
        fits = [i for i in at.get(place, ()) if isinstance(nodes[i], kinds) and _same_name(expr, nodes[i])]
        if len(fits) != 1:
            return
        span = Span(module, *_place(nodes[fits[0]]))  # type: ignore[arg-type]
        if not _inside(span, unreachable):
            return
        var = self._bound_variable(expr)
        if var is not None and var.type is not None:
            self.bound[span] = self._receivers(var.type)
            self.report["bound-unreachable"] += 1

    def _bind_unreachable_callee(
        self,
        module: Module,
        expr: CallExpr,
        unreachable: Iterable[_Place],
        at: dict[_Place, list[int]],
        nodes: list[ast.expr],
    ) -> None:
        """Record what a call on an attribute of a module outside the corpus runs, where the call is in code mypy finds
        unreachable: the definition semantic analysis binds the attribute to, as :meth:`_def_ref` names a checked
        call's (``json.dumps``, ``posixpath.join``, ``time.time``).  A corpus module's call is placed by its module."""
        if expr.end_line is None or expr.end_column is None:
            return
        assert isinstance(expr.callee, MemberExpr)
        base = expr.callee.expr
        if not isinstance(base, (NameExpr, MemberExpr)) or not isinstance(base.node, MypyFile):
            return
        if base.node.fullname in self.modules or expr.callee.node is None:
            return
        place = (expr.line, expr.column, expr.end_line, expr.end_column)
        fits = [i for i in at.get(place, ()) if isinstance(nodes[i], ast.Call)]
        if len(fits) != 1:
            return
        span = Span(module, *_place(nodes[fits[0]]))  # type: ignore[arg-type]
        if not _inside(span, unreachable):
            return
        ref = self._def_ref(expr.callee.node)
        if isinstance(ref, OutsideType):
            self.bound_callees[span] = (ref,)
            self.report["bound-unreachable-callee"] += 1

    def _bound_variable(self, expr: Union[NameExpr, MemberExpr]) -> Optional[Var]:
        """The variable mypy binds *expr* to: a name's; an attribute's of a module, or of ``self`` (its class's)."""
        if isinstance(expr.node, Var):
            return expr.node
        if not isinstance(expr, MemberExpr):
            return None
        base = expr.expr
        if isinstance(base, NameExpr) and isinstance(base.node, MypyFile):
            symbol = base.node.names.get(expr.name)
        elif isinstance(base, NameExpr) and isinstance(base.node, Var) and base.node.type is not None:
            owner = get_proper_type(base.node.type)
            symbol = owner.type.get(expr.name) if isinstance(owner, Instance) else None
        else:
            symbol = None
        return symbol.node if symbol is not None and isinstance(symbol.node, Var) else None

    def _count(self, outcome: str, expr: Expression) -> None:
        kind = type(expr).__name__
        self.report[outcome] += 1
        self.report[f"{outcome}:{kind}"] += 1
        if kind in ("NameExpr", "MemberExpr", "CallExpr") and self.report[f"{outcome}:{kind}"] <= MISSES_KEPT:
            name = getattr(expr, "name", "")
            path = self.module.path if self.module is not None else "?"
            self.misses.append(f"{path}:{expr.line}:{expr.column} {outcome} {kind} {name}".rstrip())

    # --- answers ----------------------------------------------------------------------------------------------

    def answers(self) -> Types:
        receivers: dict[Span, Receivers] = {}
        callees: dict[Span, Callees] = {}
        values: dict[Span, Callees] = {}
        wrapped: dict[Span, DefKey] = {}
        declared: dict[Span, Receivers] = {}
        spans = {id(expr): span for span, expr, _typ, _call in self.joined}
        for span, expr, typ, is_call in self.joined:
            if _inside(span, self.unreachable.get(span.module, ())):
                # mypy types the first statement it reports unreachable: what it says there is not a checked answer
                self.report["joined-unreachable"] += 1
                receivers[span] = UNREACHABLE
                if is_call:
                    callees[span] = UNREACHABLE
                continue
            if span in receivers:
                self.report["span-of-two"] += 1
                receivers[span] = Unknown("span-of-two")
                if span in callees or is_call:
                    callees[span] = Unknown("span-of-two")
                continue
            receivers[span] = self._intern(self._receivers(typ))
            if is_call:
                assert isinstance(expr, CallExpr)
                callees[span] = self._intern(self._callee_of_call(expr))
                on = expr.callee.expr if isinstance(expr.callee, MemberExpr) else None
                if callees[span] == Unknown("error") and isinstance(on, MemberExpr) and id(on) in spans:
                    var = self._declared_attribute(on)
                    if var is not None and var.type is not None:
                        declared[spans[id(on)]] = self._intern(self._receivers(var.type))
            elif isinstance(expr, (NameExpr, MemberExpr)) and isinstance(
                get_proper_type(typ), (CallableType, Overloaded)
            ):
                values[span] = self._intern(self._callees(typ))
            elif (
                isinstance(expr, (NameExpr, MemberExpr))
                and isinstance(expr.node, Decorator)
                and isinstance(get_proper_type(typ), Instance)
                and isinstance(ref := self._def_ref(expr.node), DefKey)
            ):
                wrapped[span] = ref
        mros = {key: self._intern(self._mro(info)) for info, key in self.class_keys.items()}
        overriding = {key: found for info, key in self.class_keys.items() if (found := self._overrides(info))}
        overrides = {key: tuple(method for method, _owner in found) for key, found in overriding.items()}
        owners: dict[DefKey, set[str]] = {}
        for found in overriding.values():
            for method, owner in found:
                owners.setdefault(method, set()).add(owner)
        unreachable = {module: tuple(held) for module, held in self.unreachable.items()}
        return Types(
            receivers,
            callees,
            mros,
            self.report,
            tuple(self.misses),
            unreachable,
            values,
            overrides,
            self.missing_modules,
            wrapped,
            declared,
            {span: self._intern(found) for span, found in self.bound.items()},
            self.bound_callees,
            frozenset(self.metaclasses),
            frozenset(key for info, key in self.class_keys.items() if _structural(info)),
            overridden={method: tuple(sorted(held)) for method, held in owners.items()},
            makers={key: maker for info, key in self.class_keys.items() if (maker := _maker(info)) is not None},
        )

    def _declared_attribute(self, on: MemberExpr) -> Optional[Var]:
        """The variable the attribute *on* reads, its type the one mypy gives the variable -- its declaration where it
        is annotated (``self.x: C | None = None``), not the narrowing at *on*.  (``Var.is_inferred`` is set for an
        annotated attribute of ``self`` too, so it does not tell the two apart.)"""
        if isinstance(on.node, Var):
            var: Optional[Var] = on.node
        else:
            owner = get_proper_type(self.type_map.get(on.expr))
            symbol = owner.type.get(on.name) if isinstance(owner, Instance) else None
            var = symbol.node if symbol is not None and isinstance(symbol.node, Var) else None
        return var

    def _intern(self, value: Any) -> Any:
        return self.interned.setdefault(value, value)

    def _receivers(self, typ: Type) -> Receivers:
        t = get_proper_type(typ)
        if isinstance(t, AnyType):
            return _unknown_any(t)
        if isinstance(t, Instance):
            return _one(self._class_ref(t.type))
        if isinstance(t, NoneType):
            return (NONE_TYPE,)
        if isinstance(t, UnionType):
            found: list[Receiver] = []
            for item in t.items:
                one = self._receivers(item)
                if isinstance(one, Unknown):
                    return one
                found.extend(each for each in one if each not in found)
            return tuple(found)
        if isinstance(t, LiteralType):
            return _one(self._class_ref(t.fallback.type))
        if isinstance(t, TupleType):
            return _one(self._class_ref(t.partial_fallback.type))
        if isinstance(t, TypedDictType):
            return (OutsideType("builtins.dict"),)  # a TypedDict is a dict when the code runs
        if isinstance(t, TypeType):
            return self._class_objects(t.item)
        if isinstance(t, (CallableType, Overloaded)):
            if t.is_type_obj():
                ref = self._class_ref(t.type_object())
                return ref if isinstance(ref, Unknown) else (ClassObject(ref),)
            return _one(self._class_ref(t.fallback.type))
        if isinstance(t, TypeVarType):
            return self._receivers(UnionType.make_union(t.values) if t.values else t.upper_bound)
        if isinstance(t, (ParamSpecType, TypeVarTupleType)):
            return self._receivers(t.upper_bound)
        if isinstance(t, UninhabitedType):
            return ()  # ``Never``: no value reaches here
        return Unknown("artifact")

    def _class_objects(self, typ: Type) -> Receivers:
        inner = self._receivers(typ)
        if isinstance(inner, Unknown):
            return inner
        return tuple(ClassObject(one) if not isinstance(one, ClassObject) else one for one in inner)

    def _class_ref(self, info: TypeInfo) -> Union[DefKey, OutsideType, Unknown]:
        key = self.class_keys.get(info)
        if key is not None:
            return key
        if info.module_name in self.modules:
            return Unknown("class-without-def")
        if info.has_base("builtins.type"):
            self.metaclasses.add(info.fullname)
        return OutsideType(info.fullname)

    def _callee_of_call(self, expr: CallExpr) -> Callees:
        if expr.analyzed is not None:
            return Unknown("special-form")  # ``cast(...)``, ``TypeVar(...)``: mypy reads the call itself
        callee = expr.callee
        if isinstance(callee, MemberExpr):
            receiver = get_proper_type(self.type_map.get(callee.expr))
            if isinstance(receiver, UnionType):
                return self._union_methods(receiver, callee.name)
        typ = self.type_map.get(callee)
        return NOT_CHECKED if typ is None else self._callees(typ)

    def _union_methods(self, union: UnionType, name: str) -> Callees:
        """The method *name* of each class of a union receiver: mypy keeps the callee's type of one member only."""
        parts: list[Callees] = []
        for item in union.items:
            t = get_proper_type(item)
            if isinstance(t, NoneType):
                continue  # ``None`` has no such method: the call raises and runs nothing
            if isinstance(t, AnyType):
                return _unknown_any(t)
            info = _info_of(t)
            if info is None:
                return Unknown("artifact")
            method = info.get_method(name)
            if method is None or _is_property(method):
                parts.append(NO_DEFINITION)  # an attribute or a property: the call runs the value it holds
            else:
                parts.append(_one(self._def_ref(method)))
        return _all(parts)

    def _callees(self, typ: Type) -> Callees:
        t = get_proper_type(typ)
        if isinstance(t, AnyType):
            return _unknown_any(t)
        if isinstance(t, (CallableType, Overloaded)) and t.is_type_obj():
            return _one(self._class_ref(t.type_object()))
        if isinstance(t, CallableType):
            return NO_DEFINITION if t.definition is None else _one(self._def_ref(t.definition))
        if isinstance(t, Overloaded):
            return _all(
                [NO_DEFINITION if item.definition is None else _one(self._def_ref(item.definition)) for item in t.items]
            )
        if isinstance(t, UnionType):
            return _all([self._callees(item) for item in t.items])
        if isinstance(t, Instance):
            method = t.type.get_method("__call__")
            return Unknown("error") if method is None else _one(self._def_ref(method))
        if isinstance(t, TypeType):
            inner = self._receivers(t.item)
            if isinstance(inner, Unknown):
                return inner
            return tuple(one for one in inner if not isinstance(one, ClassObject))
        if isinstance(t, TypeVarType):
            return self._callees(UnionType.make_union(t.values) if t.values else t.upper_bound)
        return Unknown("artifact")

    def _def_ref(self, node: Node) -> Union[DefKey, OutsideType, Unknown]:
        if isinstance(node, Decorator):
            node = node.func
        if isinstance(node, OverloadedFuncDef):
            if node.impl is not None:
                node = _function(node.impl)
            elif node in self.corpus_overloads:
                return Unknown("overload-without-implementation")
            else:
                return OutsideType(node.fullname)
        if isinstance(node, TypeInfo):
            return self._class_ref(node)
        if isinstance(node, FuncDef):
            node = self.implementation.get(node, node)
            key = self.func_keys.get(node)
            if key is not None:
                return key
            if node in self.unkeyed:
                return Unknown("def-not-indexed")
            if self._in_corpus(node):
                return Unknown("generated")
            return OutsideType(node.fullname)
        return Unknown("artifact")

    def _in_corpus(self, node: FuncDef) -> bool:
        if node.info is not FUNC_NO_INFO:
            return node.info.module_name in self.modules
        return node.fullname.rpartition(".")[0] in self.modules

    def _overrides(self, info: TypeInfo) -> tuple[tuple[DefKey, str], ...]:
        """``(the corpus method, the first outside class after it in *info*'s order defining its name)`` for each
        method an object of *info* runs that overrides an outside class's (:meth:`Types.overrides`)."""
        found: list[tuple[DefKey, str]] = []
        seen: set[str] = set()
        for position, base in enumerate(info.mro):
            for name, symbol in base.names.items():
                if name in seen or not isinstance(symbol.node, (FuncDef, Decorator, OverloadedFuncDef)):
                    continue
                seen.add(name)  # the first class of the order binding the name is the one whose method runs
                if base not in self.class_keys or name in _CONSTRUCTION:
                    continue
                later = info.mro[position + 1 :]
                outside = [one for one in later if one not in self.class_keys and one.fullname != "builtins.object"]
                owner = next((one for one in outside if name in one.names), None)
                if owner is not None:
                    ref = self._def_ref(symbol.node)
                    if isinstance(ref, DefKey) and all(ref != one for one, _owner in found):
                        found.append((ref, owner.fullname))
        return tuple(found)

    def _mro(self, info: TypeInfo) -> Mro:
        found: list[Union[DefKey, OutsideType, Unknown]] = []
        for base in info.mro:
            ref = self._class_ref(base)
            if isinstance(ref, Unknown):
                return ref
            found.append(ref)
        if info.fallback_to_any:
            found.append(Unknown("base-any"))
        return tuple(found)


NO_DEFINITION = Unknown("no-definition")
ANY_CLASS = Unknown("any-class")
#: A class call's methods: not what outside code calls on an object it is handed (:meth:`Types.overrides`).
_CONSTRUCTION = frozenset({"__init__", "__new__", "__init_subclass__", "__class_getitem__"})


def _info_of(t: Any) -> Optional[TypeInfo]:
    """The class whose methods a value of type *t* -- or the class object *t* -- looks a method up in."""
    if isinstance(t, Instance):
        return t.type
    if isinstance(t, LiteralType):
        return t.fallback.type
    if isinstance(t, TupleType):
        return t.partial_fallback.type
    if isinstance(t, TypeType):
        item = get_proper_type(t.item)
        return item.type if isinstance(item, Instance) else None
    if isinstance(t, (CallableType, Overloaded)) and t.is_type_obj():
        return t.type_object()
    return None


def _inside(span: Span, places: Iterable[_Place]) -> bool:
    start, end = (span.line, span.col), (span.end_line, span.end_col)
    return any((line, col) <= start and end <= (end_line, end_col) for line, col, end_line, end_col in places)


def _bodies(tree: ast.Module) -> Iterable[list[ast.stmt]]:
    """Every statement list of *tree*: a module's, a def's, a class's, a branch's, a handler's."""
    for node in ast.walk(tree):
        for name in ("body", "orelse", "finalbody"):
            held = getattr(node, name, None)
            if isinstance(held, list) and held and isinstance(held[0], ast.stmt):
                yield held
        for case in getattr(node, "cases", ()) or ():
            yield case.body


def _addressable(tree: ast.Module) -> tuple[list[ast.expr], list[ast.FormattedValue]]:
    """The expressions of *tree* a Span names, and its f-strings' ``{...}`` parts.

    Python 3.11 places an f-string's text parts, its ``{...}`` parts and a format spec's f-string at the f-string's
    own Span (the expressions inside ``{...}`` keep theirs): such a part is not one a Span can name."""
    found: list[ast.expr] = []
    formatted: list[ast.FormattedValue] = []
    pending: list[tuple[ast.AST, Optional[_Place]]] = [(tree, None)]
    while pending:
        node, fstring = pending.pop()
        if isinstance(node, ast.FormattedValue):
            formatted.append(node)
        if isinstance(node, ast.expr):
            if fstring is not None and _place(node) == fstring:
                pass  # a part of the f-string at its Span
            else:
                found.append(node)
                if isinstance(node, ast.JoinedStr):
                    fstring = _place(node)
                elif fstring is not None:
                    fstring = None  # an expression inside ``{...}``, at its own place
        pending.extend((child, fstring) for child in ast.iter_child_nodes(node))
    return found, formatted


def _generated(node: FuncDef) -> bool:
    """A method a mypy plugin adds to a corpus class (a dataclass's ``__init__``): no corpus statement makes it."""
    if node.info is FUNC_NO_INFO:
        return False
    symbol = node.info.names.get(node.name)
    if symbol is None or not symbol.plugin_generated:
        return False
    return symbol.node is node or (isinstance(symbol.node, Decorator) and symbol.node.func is node)


def _is_property(method: Node) -> bool:
    if isinstance(method, Decorator):
        return method.func.is_property or method.var.is_property
    return isinstance(method, (FuncDef, OverloadedFuncDef)) and method.is_property


def _function(node: Union[FuncDef, Decorator, Node]) -> FuncDef:
    if isinstance(node, Decorator):
        return node.func
    assert isinstance(node, FuncDef)
    return node


def _place(node: ast.expr) -> _Place:
    return (
        node.lineno,
        node.col_offset,
        node.end_lineno if node.end_lineno is not None else node.lineno,
        node.end_col_offset if node.end_col_offset is not None else node.col_offset,
    )


def _same_name(expr: Expression, node: ast.expr) -> bool:
    """A name or attribute joins only the ``ast`` node that spells it."""
    name = getattr(expr, "name", None)
    if isinstance(node, ast.Name):
        return name == node.id
    if isinstance(node, ast.Attribute):
        return name == node.attr
    if isinstance(node, ast.Constant) and type(expr).__name__ == "NameExpr":
        return node.value in (True, False, None) and name == repr(node.value)
    return True


def _unknown_any(t: AnyType) -> Unknown:
    while t.type_of_any == TypeOfAny.from_another_any and t.source_any is not None:
        t = t.source_any
    return Unknown(_ANY_REASONS.get(t.type_of_any, "artifact"))


def _one(ref: Union[DefKey, OutsideType, Unknown]) -> Union[tuple[Any, ...], Unknown]:
    return ref if isinstance(ref, Unknown) else (ref,)


def _all(parts: list[Callees]) -> Callees:
    found: list[Callee] = []
    for part in parts:
        if isinstance(part, Unknown):
            return part
        found.extend(one for one in part if one not in found)
    return tuple(found)


def _maker(info: TypeInfo) -> Optional[str]:
    """What makes the class at *info* beyond ``type``: a named tuple, or its metaclass where not ``builtins.type``."""
    if info.is_named_tuple:
        return "typing.NamedTuple"
    meta = info.metaclass_type
    return None if meta is None or meta.type.fullname == "builtins.type" else meta.type.fullname


def _structural(info: TypeInfo) -> bool:
    """Whether instances of the class at *info* need not carry it in their MRO: a protocol, or a class whose metaclass
    (declared or inherited, as mypy computes it) is ABCMeta or a subclass of it."""
    if info.is_protocol:
        return True
    meta = info.metaclass_type
    return meta is not None and meta.type.has_base("abc.ABCMeta")
