"""The views of spec 8.3 and 11.3's ``must_pass`` / ``cannot_pass``, made at read time from the pin's source (8.5).

Increment (i) of step 9 (tmaeno 2026-12-08; the map's design x13_cx/p223/inc1/map_design.md, spec v0.18):

- ``stmts_of(scope)``, ``parent(key)``, ``arms_of(stmt)``, ``exits_of(def)`` (8.3); ``path_conditions(site)`` (2.3);
- ``must_pass`` / ``cannot_pass`` (11.3, with v0.17's ``region`` and ``start`` and v0.18's ``to_ran``), built on
  :func:`bamboo.codemap.core.reaching.reaching`;
- ``bindings_of(scope)`` (8.3) and ``uses_of(binding)`` (11.3): plain locals by reaching; an alias through a
  container, an attribute or a call is not followed (11.3 rule 2, ``alias-unread``).

Increment (ii) (tmaeno 2026-12-09; the map's design x13_cx/p223/inc2/ii_design.md 2.5.1, spec v0.20-v0.22):

- ``params_of(def)``, ``constant_value(expr)`` and ``value_of(binding)`` (11.3's value views; constant_value's scope
  and value_of's shape as v0.20 / v0.21 write them);
- ``values_along(arms, at)`` (11.3, rules 1-5): what each local and each chain key holds at a statement along the arms
  taken; rule 6 (a call that may change the root) is the stop ``call-may-change`` until may_change is built.

7.6a1 (tmaeno 2026-12-11; the map's design x13_cx/p226/design_76a.md draft 3, spec v0.35):

- ``expr_of(span)`` (7.2): the expression at a Span as :mod:`~bamboo.codemap.core.expr`'s Expr, each Name with the
  bindings of its scope that reach the read (``bindings``, by :meth:`FlowView.bindings_of`'s reads).

**A named narrowing** (spec v0.17, 8.3; open with its first reader since v0.35): :meth:`FlowView.arms_of` gives an
arm's test as its :class:`Span`, not as a ``PathCondition`` -- its Expr is ``expr_of(arm.test)``; ``PathCondition``'s
``at`` / ``in`` / ``bindings`` wait for a reader that needs them.  No reader re-reads that Span's source text (the
querier design's B.15, rule 6): the Span is a key only.

Nothing here imports the panda layer.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Final,
    Iterable,
    Iterator,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Union,
)

if TYPE_CHECKING:
    from bamboo.codemap.core.models import DistributionStamp

from bamboo.codemap.core import calls as _calls
from bamboo.codemap.core import flagways, trees
from bamboo.codemap.core.calls import is_test_module, left_out
from bamboo.codemap.core.corpus import KEY_ATTRIBUTE, DefIndex, span_of
from bamboo.codemap.core.expr import Builder as ExprBuilder
from bamboo.codemap.core.expr import Expr
from bamboo.codemap.core.expr import Name as ReadName
from bamboo.codemap.core.keys import (
    ArmKey,
    AttributeKey,
    Binding,
    ClassBody,
    Corpus,
    DefKey,
    Exit,
    Module,
    ModuleBody,
    Scope,
    SiteKey,
    Span,
    StmtKey,
)
from bamboo.codemap.core.pathcond import attach_parents
from bamboo.codemap.core.reaching import (
    captured_names,
    in_evaluation_order,
    is_the_builtin,
    reaching,
    reaching_end,
    skips,
    walked,
)

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
#: The scopes a Name read may sit in that bindings_of does not read: a lambda's, a comprehension's.
_INNER_SCOPES = (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_SCOPE_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)
_LOOPS = (ast.For, ast.AsyncFor, ast.While)
#: Arms as core.reaching takes them: the statement, the part and its number.
_Taken = Sequence[tuple[ast.stmt, str, int]]
_TRIES: tuple[type[ast.AST], ...] = (ast.Try,) + ((ast.TryStar,) if hasattr(ast, "TryStar") else ())

#: ``to`` in :meth:`FlowView.must_pass` / :meth:`FlowView.cannot_pass`: where the region's body runs off its end.
END: Final = "end"
#: The stop for a read the view's binders leave out (step 5a-3; spec 8.3 v0.44.11): (a) a read under a lambda or a
#: comprehension whose name a function or an inner scope binds, (b) a variable a nested scope rebinds by ``nonlocal``.
SCOPE_NOT_READ = "scope-not-read"


@dataclass(frozen=True, slots=True)
class StmtRef:
    """One statement of a scope (8.3 ``stmts_of``): its key and its ``ast`` type's name."""

    key: StmtKey
    stmt_type: str


@dataclass(frozen=True, slots=True)
class Arm:
    """One arm a statement sits in (8.3 ``arms_of``): its key, its kind and its test.

    *kind*: ``if-body``, ``if-else``, ``while-body``, ``while-else``, ``for-body``, ``for-else``, ``try-body``,
    ``try-else``, ``except``, ``finally``, ``with-body``, ``case``.  *test*: the Span of what decides the arm -- an
    ``if``'s or ``while``'s test, an ``except``'s type, a ``case``'s pattern --, None where nothing does (a ``try``'s
    body, a ``with``'s body, a bare ``except``, a ``for``'s body).  Until ``Expr`` exists this Span stands where 8.3
    says ``PathCondition``; it is a key, never re-read as text."""

    key: ArmKey
    kind: str
    test: Optional[Span]


@dataclass(frozen=True, slots=True)
class Guard:
    """One ``if`` deciding whether a statement runs (8.3 ``guards_of``, v0.35): its test's Span, the value the
    statement runs on, the ``if`` itself, and whether it decides by an early exit above the statement (True) or by
    holding it in its body or else (False)."""

    test: Span
    runs_on: bool
    at: StmtKey
    exit: bool


@dataclass(frozen=True, slots=True)
class ExitRef:
    """One exit of a function (8.3 ``exits_of``) with the arms it sits in (none for a fall-off)."""

    exit: Exit
    arms: tuple[Arm, ...]


@dataclass(frozen=True, slots=True)
class BindingRef:
    """One binding of a scope (8.3 ``bindings_of``) and the places that read it."""

    binding: Binding
    reads: tuple[Span, ...]


@dataclass(frozen=True, slots=True)
class Param:
    """One parameter of a definition (11.3 ``params_of``): its name, its kind and its default's Span, if any.

    *kind*: ``positional-only``, ``positional``, ``var-positional``, ``keyword-only``, ``var-keyword``."""

    name: str
    kind: str
    default: Optional[Span]


@dataclass(frozen=True, slots=True)
class Arg:
    """What a call hands one parameter (11.3 ``arguments_at``).

    *how*: ``filled`` (an argument the call writes, by position or keyword, or a constant a ``**`` display certainly
    gives), ``default`` (left to the def's default: *expr* is the default), ``spread`` (a ``*X`` / ``**K`` item no
    expression of the source spells: *expr* None), ``keywords-left`` (a ``**kwargs`` parameter: the call's keywords no
    named parameter takes), ``unknown`` (a spread may fill it and nothing says what, or nothing fills it)."""

    expr: Optional[Span]
    how: str


@dataclass(frozen=True, slots=True)
class ValueStop:
    """Why a binding gives no value (11.3 ``value_of``, spec v0.21): ``parameter`` (read it by ``params_of`` /
    ``arguments_at``), ``deleted``, ``unpacked``, ``loop-target``, ``with-target``, ``augmented``, ``annotated-only``,
    ``except-name``, ``imported``, ``defined``, ``match-capture``.

    ``unpacked`` (spec v0.27, tmaeno 2026-12-09): *value* is the expression unpacked -- ``pair()`` for ``m, n =
    pair()`` -- and *steps* the target's place in it, ``(0,)`` for ``m``, ``(1, 0)`` for ``x`` of ``a, (x, y) = e``;
    *steps* None where a starred target sits at or before the target's place, so no index names it.  A reader takes
    the element through core's ``PointStandIns.display_element``; the value stays a Span, not evaluated.

    ``loop-target`` (spec v0.31, tmaeno 2026-12-10): the same two fields for a ``for`` / ``async for`` target --
    *value* the iterable (``arg_list`` for ``for args, kwargs in arg_list``), *steps* the target's place in one of
    its elements, ``()`` for a bare name.  A reader reads that the target is a part of the iterable (the querier's
    B.8 routes with parts); the element's value is not read (a container's contents as values are E1).

    ``augmented`` (spec v0.31, tmaeno 2026-12-10): *value* is the operand added -- ``x`` for ``n += x`` --, *steps*
    None.  What the name held before is values_along's rereads; the operator is the binding statement's own.  A grown
    list or set is a container's contents, E1."""

    kind: str
    value: Optional[Span] = None
    steps: Optional[tuple[int, ...]] = None


class _Unset:
    """:func:`FlowView.constant_value`'s answer for an expression that is no constant."""

    def __repr__(self) -> str:
        return "UNSET"


UNSET = _Unset()


@dataclass(frozen=True, slots=True)
class AttrStep:
    """An attribute step of a chain key (``taskSpec.status``: ``AttrStep("status")``); a subscript step is its
    constant key itself (``var_map[":status"]``: ``":status"``)."""

    name: str


#: A chain key (11.3 rule 2): the root's Binding and the constant steps under it.
ChainKey = tuple[Binding, tuple[object, ...]]


@dataclass(frozen=True, slots=True)
class Reached:
    """One write reaching a statement along the arms taken (11.3 ``values_along``).

    *write*: the Binding for a local's write, the storing statement's Span for a chain key's.  *value*: the expression
    written, where one is (a plain binding's value_of; a store's right-hand side).  *binding*: where that expression is
    a bare local name, the binding of it that reaches the write.  *stop*: why no value is said -- a binding's
    :class:`ValueStop` kind, ``call-may-change`` where a call that may change the root reaches (rule 6, until
    may_change is built), or ``alias-unread`` where a write of a proper prefix of the key reaches -- it replaced the
    container the key is read through, so what the key holds comes through what was stored there (rule 2; the
    key's earlier writes are dead where the prefix is constant).  *needs*: the further arms the write needs to reach -- arms it sits in that neither the arms
    handed nor the statement asked about are in (rule 1).  *selected_by*: for a store under a computed key that may
    select the chain key (rule 2, ``R[k] = v`` reaching ``(R, [':a'])``), the computed key's Span -- the chain key holds
    this value only where the key selects it, and the earlier writes stay as they may still hold; ``None`` for a write
    of the chain key itself."""

    write: Union[Binding, Span]
    value: Optional[Span]
    binding: Optional[Binding]
    stop: str
    needs: tuple[ArmKey, ...]
    selected_by: Optional[Span] = None


@dataclass(frozen=True, slots=True)
class Returned:
    """One value a definition hands back (11.3 ``returns_of``): the ``return`` statement and the expression it returns.

    *value* ``None``: a bare ``return``, which hands back the constant None (as ``calls.returns`` reads it).  Falling
    off the body's end returns None too, but it is no ``return`` statement: :meth:`FlowView.exits_of` has it."""

    at: StmtKey
    value: Optional[Span]


class ViewError(ValueError):
    """A key the views cannot place: not of the corpus read, or of another scope than the call says."""


class ArmsInconsistent(ViewError):
    """The stop ``arms-inconsistent`` (11.3 ``values_along``, rule 4; the querier's ``(PATH, arms-inconsistent)``): no
    way takes the arms handed -- two exclusive arms of one statement, or an arm or the statement asked about that the
    others leave no way to.  Raised, never an empty answer a reader could take for "nothing holds a value"."""

    stop = "arms-inconsistent"


def read_pin(root: Path, distributions: Iterable[Union[Mapping[str, Any], DistributionStamp]]) -> DefIndex:
    """The definition index a reader makes from a pin's tree at read time (spec 8.5): each distribution's packages
    under *root* (``root/<package>/...``), every ``.py`` file but the build's tests and left-out files
    (:func:`bamboo.codemap.core.calls.is_test_module`, :func:`~bamboo.codemap.core.calls.left_out`), each a
    :class:`Module` of its distribution's corpus -- the files and keys the build's own index (``Calls.index``) has.
    *distributions* either as a dump's JSON gives them (``{system, distribution, packages}``) or as a loaded
    fragment holds them (:class:`~bamboo.codemap.core.models.DistributionStamp`, what
    :func:`bamboo.codemap.core.dump.load_dump` gives; R1042 5): one index either way.  The source check of 8.5
    (``source-mismatch``) is not made here."""
    modules: list[tuple[Module, ast.Module]] = []
    for one in distributions:
        if isinstance(one, Mapping):
            corpus, packages = Corpus(one["system"], one["distribution"]), one.get("packages") or []
        else:
            corpus, packages = Corpus(one.system, one.distribution), one.packages or []
        for package in packages:
            base = root / package
            for path in sorted(base.rglob("*.py")):
                file = f"{package}/{path.relative_to(base).as_posix()}"
                if is_test_module(file) or left_out(file):
                    continue
                modules.append((Module(corpus, file), trees.parse(path.read_bytes(), filename=file)))
    trees.laid({module.path: tree for module, tree in modules})
    return DefIndex(modules)


#: The builtins whose dunder runs on their one positional argument (A2's last rows): with more than one, which
#: argument the dunder runs on is not one -- self unknown (``int(x, base)``, ``str(b, encoding)``, ``zip(a, b)``).
_ONE_OPERAND = frozenset({"len", "str", "repr", "hash", "bool", "int", "float", "abs", "list", "tuple", "set", "dict",
                          "any", "all", "vars", "zip", "range", "min", "max", "print"})  # fmt: skip


def _builtin_operand(builtin: str, dunder: str, call: ast.Call) -> tuple[Optional[int], tuple[int, ...]]:
    """The view fix's (A2) table, R921: for *builtin* running *dunder* at *call*, ``(the argument self is, None where
    no one argument can be it; the arguments filling the dunder's next parameters, in order)`` -- an argument not
    named fills nothing (getattr's and next's default, enumerate's / sum's start, a keyword)."""
    count = len(call.args)
    if builtin in ("getattr", "hasattr", "delattr"):
        return 0, (1,)
    if builtin == "setattr":
        return 0, (1, 2)
    if builtin == "format":
        return 0, (1,) if dunder == "__format__" else ()
    if builtin == "round":
        return 0, (1,)
    if builtin == "divmod":
        return (1, (0,)) if dunder == "__rdivmod__" else (0, (1,))
    if builtin == "isinstance":
        return (None, (0,)) if count > 1 and isinstance(call.args[1], ast.Tuple) else (1, (0,))
    if builtin in ("map", "filter"):
        return (1, ()) if count == 2 else (None, ())
    if builtin == "iter":
        return (0, ()) if count == 1 else (None, ())
    if builtin in ("next", "enumerate", "sum", "sorted"):
        return 0, ()
    if builtin in _ONE_OPERAND:
        return (0, ()) if count == 1 else (None, ())
    return None, ()


class FlowView:
    """The 8.3 views and 11.3's must_pass / cannot_pass over one :class:`DefIndex`'s trees."""

    def __init__(
        self,
        index: DefIndex,
        mapping_keys: Optional[Callable[[Span, Span], Optional[dict[object, Optional[Span]]]]] = None,
        keys_changed: Optional[Callable[[Span], Optional[frozenset[object]]]] = None,
        attribute_keys: Optional[Callable[[Module, ast.AST], Optional[AttributeKey]]] = None,
    ) -> None:
        self.index = index
        #: An attribute's or a free name's AttributeKey by what declares it (switch (2), spec v0.43.3: the reader's
        #: hand-in, panda.settle's ``Supplies.key_of``); None: expr_of fills no key, as in 7.6a.
        self.attribute_keys = attribute_keys
        #: The keys (and each key's value, where said) a mapping an update hands holds, beyond a dict display's: the
        #: reader's hand-in, by the update statement's Span and the mapping's (spec v0.28: panda's in-list placeholders,
        #: ``var_map.update(names_map)`` of ``get_sql_IN_bind_variables``); None where it does not say.
        self.mapping_keys = mapping_keys
        #: The keys of a root handed to it as an argument that the call at a Span may change (spec v0.29, under rule
        #: 6): the reader's hand-in -- none for a builtin running only its own dunder (dict's ``str()``); for a DB-API
        #: runner, the binds its statement's ``RETURNING ... INTO`` has the runner write.  None, from the hand-in or
        #: with no hand-in: the call may change any key.
        self.keys_changed = keys_changed
        self._module_of: dict[int, Module] = {}
        self._defs: dict[DefKey, ast.AST] = {}
        self._spans: dict[Module, dict[Span, ast.stmt]] = {}
        self._binders_at: dict[Module, dict[Span, ast.AST]] = {}
        self._exprs: dict[Module, dict[Span, ast.expr]] = {}
        #: callsites' own records of each module's sites (operand, arguments, also), read where arguments_at binds a
        #: dunder run on an operand (the view fix, R912 / R921); and the names a module binds itself (a builtin it
        #: rebinds is not the builtin).
        self._site_parts: dict[Module, dict[SiteKey, Any]] = {}
        self._defined_methods: Optional[frozenset[str]] = None
        self._bound_names: dict[Module, frozenset[str]] = {}
        #: statement_of's reading, per module: every statement once, with the spans that are held by it -- its own,
        #: and a def's / class's decorators' (built on the module's first ask); and its answers per span.  The trees do
        #: not change under a view, so neither do these; a StmtKey is immutable, so an answer is shared safely.
        self._holders: dict[Module, list[tuple[Span, ...]]] = {}
        self._statement_at: dict[Span, StmtKey] = {}
        #: expr_of's answers, and each scope's reads by the bindings reaching them (bindings_of read once per scope).
        self._expr_at: dict[Span, Expr] = {}
        self._reads_of: dict[Scope, dict[Span, tuple[Binding, ...]]] = {}
        #: each scope's binders (_binders), walked once: a view does not change under its readers (the auditor's Q388
        #: reason), and values_along / _reads asked them per write (the querier's s #980 profile)
        self._binders_at_scope: dict[ast.AST, list[tuple[ast.AST, str]]] = {}
        #: the scope stop's reads (step 5a-3): each function's names a scope nested in it rebinds by ``nonlocal``
        self._nonlocal_at: dict[ast.AST, frozenset[str]] = {}
        #: and each statement's own lambdas and comprehensions (its header's: not a nested def's or a block's body)
        self._inner_at: dict[ast.AST, list[ast.AST]] = {}
        self._expr_builder = ExprBuilder(
            self._span,
            self._read_bindings,
            self._walrus_binding,
            (lambda node: attribute_keys(self._span(node).module, node)) if attribute_keys is not None else None,
        )
        for module, tree in index.trees.items():
            attach_parents(tree)
            self._module_of[id(tree)] = module
            for node in ast.walk(tree):
                key = getattr(node, KEY_ATTRIBUTE, None)
                if isinstance(key, DefKey):
                    self._defs[key] = node

    def _shape_allows(
        self, scope: ast.AST, write: "_ChainWrite", pattern: tuple[object, ...], steps: tuple[object, ...]
    ) -> bool:
        """Whether the one computed key of a selecting store may be the chain key's step at its place (rule 2's
        precision, the auditor's Q326 2): yes where the key's shape says nothing (:meth:`_key_shape`), or the pattern
        holds more than one computed step."""
        places = [index for index, one in enumerate(pattern) if one is _SELECTED]
        if len(places) != 1 or write.selected is None:
            return True
        shape = self._key_shape(scope, write.selected, write.statement)
        if shape is None:
            return True
        step = steps[places[0]]
        if not isinstance(step, str):
            return False
        prefix, suffix, exact = shape
        if exact:
            return step == prefix
        return len(step) >= len(prefix) + len(suffix) and step.startswith(prefix) and step.endswith(suffix)

    def _key_shape(self, scope: ast.AST, key: ast.expr, statement: ast.stmt) -> Optional[tuple[str, str, bool]]:
        """``(prefix, suffix, exact)`` every value of a computed key has: a constant string's (exact), or an f-string's
        leading and trailing constant parts -- the key itself, or a bare name's one reaching binding's value.  None
        for anything else (several bindings, a format call, ``+``, ``%``): the key may be any."""
        if isinstance(key, ast.Name):
            bindings = [one for one in self._reads(scope, key, statement) if one is not None]
            if len(bindings) != 1:
                return None
            value = self.value_of(bindings[0])
            if not isinstance(value, Span):
                return None
            key = self._expr(value)
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            return key.value, "", True
        if isinstance(key, ast.JoinedStr) and key.values:
            first, last = key.values[0], key.values[-1]
            prefix = first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else ""
            suffix = last.value if len(key.values) > 1 and isinstance(last, ast.Constant) else ""
            return prefix, suffix if isinstance(suffix, str) else "", False
        return None

    def _may_change(self, name: ast.Name, steps: tuple[object, ...]) -> bool:
        """Whether the call *name* is handed to may change the chain key *steps* of it (rule 6): yes, unless *name* is
        an argument of a call whose changed keys the hand-in says, and the key's first step is not among them (spec
        v0.29, :attr:`keys_changed`).  A call on it as the receiver (``var_map.copy()``) may change it."""
        if self.keys_changed is None:
            return True
        holder = getattr(name, "parent", None)
        if isinstance(holder, ast.keyword):
            holder = getattr(holder, "parent", None)
        if not isinstance(holder, ast.Call):
            return True
        if not any(one is name for one in (*holder.args, *(keyword.value for keyword in holder.keywords))):
            return True
        changed = self.keys_changed(self._span(holder))
        return changed is None or not steps or steps[0] in changed

    def _update_keys(self, statement: ast.stmt, call: ast.Call) -> Optional[dict[object, Optional[ast.expr]]]:
        """The keys ``d.update(x)`` writes, each with the value written where said: x's, where x is a dict display
        of constant keys and no ``**``, or where the reader's hand-in says (:attr:`mapping_keys`); None where they are
        not known, and the update may change any key (rule 6's stop, spec v0.28)."""
        mapping = call.args[0]
        if isinstance(mapping, ast.Dict):
            if not all(isinstance(key, ast.Constant) for key in mapping.keys):
                return None
            pairs = zip(mapping.keys, mapping.values, strict=True)
            return {key.value: value for key, value in pairs if isinstance(key, ast.Constant)}
        if self.mapping_keys is None:
            return None
        module = self._module(statement)
        said = self.mapping_keys(span_of(module, statement), span_of(module, mapping))
        if said is None:
            return None
        return {key: (self._expr(value) if value is not None else None) for key, value in said.items()}

    # --- keys and nodes ---------------------------------------------------------------------------------------

    def _module(self, node: ast.AST) -> Module:
        top = node
        while getattr(top, "parent", None) is not None:
            top = top.parent  # type: ignore[attr-defined]
        module = self._module_of.get(id(top))
        if module is None:
            raise ViewError("a node of no tree this index read")
        return module

    def _span(self, node: ast.AST) -> Span:
        return span_of(self._module(node), node)

    def _stmt(self, key: StmtKey) -> ast.stmt:
        table = self._spans.get(key.module)
        if table is None:
            tree = self.index.trees.get(key.module)
            if tree is None:
                raise ViewError(f"no module {key.module.path!r} in the corpus read")
            table = {span_of(key.module, node): node for node in ast.walk(tree) if isinstance(node, ast.stmt)}
            self._spans[key.module] = table
        found = table.get(key)
        if found is None:
            raise ViewError(f"no statement at {key.module.path}:{key.line}:{key.col}")
        return found

    def node_of(self, def_: DefKey) -> ast.AST:
        """The ``def`` / ``class`` / ``lambda`` node of *def_* in the trees this view reads."""
        return self._scope_node(def_)

    def _scope_node(self, scope: Scope) -> ast.AST:
        if isinstance(scope, DefKey):
            found = self._defs.get(scope)
            if found is None:
                raise ViewError(f"no definition {scope.qualname!r} in {scope.module.path}")
            return found
        if isinstance(scope, ModuleBody):
            return self.index.trees[scope.module]
        return self._scope_node(scope.cls)

    def _scope_key(self, node: ast.AST) -> Scope:
        if isinstance(node, ast.Module):
            return ModuleBody(self._module(node))
        key = getattr(node, KEY_ATTRIBUTE, None)
        if not isinstance(key, DefKey):
            raise ViewError("a scope node with no key")
        return ClassBody(key) if isinstance(node, ast.ClassDef) else key

    @staticmethod
    def _enclosing_scope(node: ast.AST) -> ast.AST:
        current = getattr(node, "parent", None)
        while current is not None and not isinstance(current, _SCOPE_NODES):
            current = getattr(current, "parent", None)
        if current is None:
            raise ViewError("a node outside every scope")
        return current

    # --- 8.3 --------------------------------------------------------------------------------------------------

    def stmts_of(self, scope: Scope) -> list[StmtRef]:
        """The scope's own statements in source order: its blocks' statements, nested ones too; a nested ``def`` or
        ``class`` statement itself, not its body (PY-SCOPE)."""
        node = self._scope_node(scope)
        return [
            StmtRef(self._span(one), type(one).__name__)
            for one in sorted(_own_statements(node), key=lambda one: (one.lineno, one.col_offset))
        ]

    def parent(self, key: Union[StmtKey, DefKey]) -> Union[StmtKey, Scope]:
        """The statement holding *key*'s statement, or its scope where none does; a definition's parent scope."""
        if isinstance(key, DefKey):
            record = self.index.records.get(key)
            if record is None:
                raise ViewError(f"no definition {key.qualname!r}")
            return record.parent
        node = self._stmt(key)
        current = getattr(node, "parent", None)
        while current is not None and not isinstance(current, ast.stmt) and not isinstance(current, ast.Module):
            current = getattr(current, "parent", None)
        if current is None or isinstance(current, _SCOPE_NODES):
            return self._scope_key(self._enclosing_scope(node))
        return self._span(current)

    def arms_of(self, stmt: StmtKey) -> list[Arm]:
        """The arms *stmt* sits in, outer to inner, within its scope (8.3; the test as a Span, see the module)."""
        node = self._stmt(stmt)
        found: list[Arm] = []
        child: ast.AST = node
        current = getattr(node, "parent", None)
        while current is not None and not isinstance(current, _SCOPE_NODES):
            arm = self._arm(current, child)
            if arm is not None:
                found.append(arm)
            child = current
            current = getattr(current, "parent", None)
        found.reverse()
        return found

    def _arm(self, holder: ast.AST, child: ast.AST) -> Optional[Arm]:
        """The arm of *holder* that *child* is in: None where *child* is not in one of its blocks (a handler
        is read at the ``try``; a ``match_case`` at the ``match``)."""
        if isinstance(holder, (ast.ExceptHandler, ast.match_case)):
            return None
        if isinstance(child, ast.ExceptHandler) and isinstance(holder, _TRIES):
            index = holder.handlers.index(child)  # type: ignore[attr-defined]
            test = self._span_of_expr(child.type) if child.type is not None else None
            return Arm(ArmKey(self._span(holder), "handler", index), "except", test)
        if isinstance(child, ast.match_case) and isinstance(holder, ast.Match):
            index = holder.cases.index(child)
            return Arm(ArmKey(self._span(holder), "case", index), "case", self._span_of_expr(child.pattern))
        if not isinstance(child, ast.stmt):
            return None
        stmt_key = self._span(holder)
        if isinstance(holder, ast.If):
            if _in(child, holder.body):
                return Arm(ArmKey(stmt_key, "body"), "if-body", self._span_of_expr(holder.test))
            if _in(child, holder.orelse):
                return Arm(ArmKey(stmt_key, "orelse"), "if-else", self._span_of_expr(holder.test))
        if isinstance(holder, ast.While):
            if _in(child, holder.body):
                return Arm(ArmKey(stmt_key, "body"), "while-body", self._span_of_expr(holder.test))
            if _in(child, holder.orelse):
                return Arm(ArmKey(stmt_key, "orelse"), "while-else", self._span_of_expr(holder.test))
        if isinstance(holder, (ast.For, ast.AsyncFor)):
            if _in(child, holder.body):
                return Arm(ArmKey(stmt_key, "body"), "for-body", None)
            if _in(child, holder.orelse):
                return Arm(ArmKey(stmt_key, "orelse"), "for-else", None)
        if isinstance(holder, _TRIES):
            if _in(child, holder.body):  # type: ignore[attr-defined]
                return Arm(ArmKey(stmt_key, "body"), "try-body", None)
            if _in(child, holder.orelse):  # type: ignore[attr-defined]
                return Arm(ArmKey(stmt_key, "orelse"), "try-else", None)
            if _in(child, holder.finalbody):  # type: ignore[attr-defined]
                return Arm(ArmKey(stmt_key, "finally"), "finally", None)
        if isinstance(holder, (ast.With, ast.AsyncWith)) and _in(child, holder.body):
            return Arm(ArmKey(stmt_key, "body"), "with-body", None)
        return None

    def _span_of_expr(self, node: ast.AST) -> Span:
        return self._span(node)

    def exits_of(self, def_: DefKey) -> list[ExitRef]:
        """The function's ``return`` and ``raise`` statements in source order, each with its arms, and a fall-off
        where some way runs off the body's end (8.3)."""
        node = self._scope_node(def_)
        if not isinstance(node, _FUNCTIONS):
            raise ViewError(f"{def_.qualname!r} is not a function")
        found: list[ExitRef] = []
        for one in sorted(_own_statements(node), key=lambda one: (one.lineno, one.col_offset)):
            if isinstance(one, (ast.Return, ast.Raise)):
                key = self._span(one)
                kind = "return" if isinstance(one, ast.Return) else "raise"
                found.append(ExitRef(Exit(kind, stmt=key), tuple(self.arms_of(key))))
        if reaching_end(node, [node.args]):
            found.append(ExitRef(Exit("fall_off", def_=def_), ()))
        return found

    def guards_of(self, stmt: StmtKey) -> list[Guard]:
        """The tests that decide whether *stmt* runs, innermost first (8.3, v0.35; 7.6a's design 4.1): at each
        statement holding it, the early exits above it in its block -- an ``if`` whose body, or else, ends in a
        ``return``, ``continue``, ``break`` or ``raise`` --, then the ``if`` itself where it is one.  Today's
        ``pathcond.guards`` ported as is (no ``while`` or ``try``).  *stmt* may be a binding's statement (a ``:=``,
        an ``except ... as`` handler).  Nothing above the statement's own function is read, nor above a lambda
        holding it; a statement outside every function has none."""
        node = self._binder(stmt)
        if _enclosing_function(node) is None:
            return []
        found: list[Guard] = []
        child: ast.AST = node
        current = getattr(node, "parent", None)
        while current is not None:
            for field in ("body", "orelse", "finalbody"):
                block = getattr(current, field, None)
                if not isinstance(block, list) or not any(child is one for one in block):
                    continue
                for statement in block[: next(i for i, one in enumerate(block) if one is child)]:
                    if isinstance(statement, ast.If):
                        if _jumps(statement.body):
                            found.append(Guard(self._span(statement.test), False, self._span(statement), True))
                        elif statement.orelse and _jumps(statement.orelse):
                            found.append(Guard(self._span(statement.test), True, self._span(statement), True))
            if isinstance(current, (*_FUNCTIONS, ast.Lambda)):
                break
            if isinstance(current, ast.If):
                if any(child is one for one in current.body):
                    found.append(Guard(self._span(current.test), True, self._span(current), False))
                elif any(child is one for one in current.orelse):
                    found.append(Guard(self._span(current.test), False, self._span(current), False))
            child, current = current, getattr(current, "parent", None)
        return found

    def function_of(self, stmt: StmtKey) -> Optional[DefKey]:
        """The function whose own code *stmt* is (a binding's statement too), as ``pathcond.enclosing_function``
        reads it: the innermost def holding it, a lambda's body being its def's; None outside every function."""
        func = _enclosing_function(self._binder(stmt))
        if func is None:
            return None
        key = getattr(func, KEY_ATTRIBUTE, None)
        return key if isinstance(key, DefKey) else None

    # --- 2.3 --------------------------------------------------------------------------------------------------

    def path_conditions(self, site: SiteKey) -> list[Arm]:
        """The arms of the statement holding *site* (2.3), as :meth:`arms_of` gives them."""
        return self.arms_of(self.statement_of(site.span))

    def statement_of(self, span: Span) -> StmtKey:
        """The innermost statement holding *span*.  A span in a ``def``'s or ``class``'s decorator list is held by
        that statement: a decorator runs when the statement it decorates runs (the auditor's Q385).  The lookup reads
        it so; the statement's own span stays from its ``def`` / ``class`` line, so StmtKeys and the dumps' keys do
        not change.  The rest a ``def`` evaluates when it runs -- defaults, annotations -- is inside its span already,
        so decorators are the one case."""
        found = self._statement_at.get(span)
        if found is not None:
            return found
        best: Optional[StmtKey] = None
        for held in self._holders_of(span.module):
            if any(_within(span, one) for one in held) and (best is None or _within(held[0], best)):
                best = held[0]
        if best is None:
            raise ViewError(f"no statement holds {span.module.path}:{span.line}:{span.col}")
        self._statement_at[span] = best
        return best

    def _holders_of(self, module: Module) -> list[tuple[Span, ...]]:
        """Every statement of *module*, as the spans it holds: its own first, then its decorators'."""
        found = self._holders.get(module)
        if found is None:
            tree = self.index.trees.get(module)
            if tree is None:
                raise ViewError(f"no module {module.path!r} in the corpus read")
            found = [
                (
                    span_of(module, node),
                    *(
                        span_of(module, one)
                        for one in getattr(node, "decorator_list", ())
                        if isinstance(node, (*_FUNCTIONS, ast.ClassDef))
                    ),
                )
                for node in ast.walk(tree)
                if isinstance(node, ast.stmt)
            ]
            self._holders[module] = found
        return found

    # --- 11.3: must_pass / cannot_pass ---------------------------------------------------------------------------

    def must_pass(
        self,
        through: Sequence[StmtKey],
        to: Union[StmtKey, Literal["end"]],
        *,
        region: Optional[Union[DefKey, StmtKey]] = None,
        start: Optional[Union[StmtKey, ArmKey]] = None,
        to_ran: bool = False,
        taken: Sequence[ArmKey] = (),
        entered: bool = False,
        flags: bool = False,
    ) -> bool:
        """Whether every way from *start* to *to* within *region* passes a statement of *through* (11.3, v0.17 /
        v0.18): one statement, "passes it"; several, "passes one of them" (the paper test's ALL with an avoid set).
        False where no way reaches *to*.

        *region*: a def (by default the one holding *to*), or a loop's statement, one turn of it: from the turn's
        start to *to*, the back edge not taken; *to* in the loop's body, not its ``else``.  *start*: the region's
        start by default -- a def's parameters on entry, a loop's top of each pass.  A *start* given as a statement
        is not itself passed: reaching places a simple statement's write after it runs (a compound statement's at
        its header), so the ways start there.  One given as a handler's arm: the ways of the exceptions it takes, from
        before its first statement, which counts as any other.  *to* ``"end"``: where a def's body runs off its end (a
        def region only).
        *to_ran*: *to* itself counts as passed -- a statement of *through* that is *to* (a simple statement whole; a
        compound statement placed at its header, as reaching places it).  Exception edges as
        :func:`bamboo.codemap.core.reaching.reaching` reads them: a loop that may run zero times, a ``try`` body after
        a statement that may raise, are not "every way".

        *taken*: only the ways that take these arms wherever they come to their statements (every turn alike), as
        :meth:`values_along` reads its arms: what a run is known to take (panda.rowsshown.arms_where_changed).
        :class:`ArmsInconsistent` where two exclude each other, or no way of the scope takes them to *to*.

        *entered*: a statement of *through* is passed as it is entered, before it can raise: every way **comes to** one,
        where without it every way gets past one.  ``try: .. log.debug(..); return x / except Exception: return None``:
        the way that comes to the last ``return`` from the print itself has come to the print.  It says that the run
        came there, not that the statement did anything: a reader that takes a print so rests its line on what says that
        a line printed is there, the making of its message included.

        *flags*: only the ways that the def's own flags allow (:mod:`bamboo.codemap.core.flagways`): one on which a test
        goes against the constant that a local name was last given on it is no way.  ``toSkip = True`` in the handler of
        a failed lock, and a write under ``if not toSkip:``: every way to the write passes the lock.  The ways are read
        from the def's entry, so a constant given before *start* counts too."""
        scope, target, origin = self._placed(to, region, start)
        along = self._along_arms(taken, scope, target)
        killers = [self._stmt(one) for one in through]
        reaches = partial(flagways.reaches, near=[one for one in (target, origin, *killers) if one is not None]) if (
            flags) else self._reaches  # fmt: skip
        if not reaches(scope, target, origin, taken=along):
            return False
        if to_ran and target is not None and any(one is target for one in killers):
            return True
        return not reaches(scope, target, origin, killers, taken=along, entered=killers if entered else ())

    def cannot_pass(
        self,
        through: Sequence[StmtKey],
        to: Union[StmtKey, Literal["end"]],
        *,
        region: Optional[Union[DefKey, StmtKey]] = None,
        start: Optional[Union[StmtKey, ArmKey]] = None,
        to_ran: bool = False,
        taken: Sequence[ArmKey] = (),
    ) -> bool:
        """Whether no way from *start* to *to* within *region* passes a statement of *through* (11.3): each is
        either not reached from *start*, or reaches *to* by no way (within one turn, for a loop region).  The
        parameters as :meth:`must_pass`; with *to_ran*, a statement of *through* that is *to* is passed where *to* is
        reached.

        A ``for`` is passed at the head of each turn, where its target is bound anew; as *to* it is reached where it
        begins, once: for the next turn, ask its body's first statement."""
        scope, target, origin = self._placed(to, region, start)
        along = self._along_arms(taken, scope, target)
        if not self._reaches(scope, target, origin, taken=along):
            return True
        loop = origin if start is None and isinstance(origin, _LOOPS) else None  # the region's: one turn of it
        for one in through:
            node = self._stmt(one)
            if target is not None and node is target:
                if to_ran:
                    return False
                continue
            # a ``for`` is passed at the head of each turn, come to again from its body: where its first statement is
            heads = [node, node.body[0]] if isinstance(node, (ast.For, ast.AsyncFor)) and node is not loop else [node]
            if not any(self._reaches(scope, one, origin, taken=along) for one in heads):
                continue
            if self._reaches(scope, target, node, [loop] if loop is not None else [], taken=along):
                return False
        return True

    def bound_between(self, scope: Scope, name: str, start: StmtKey, to: StmtKey, *,
                      region: Optional[StmtKey] = None) -> tuple[Binding, ...]:  # fmt: skip
        """The bindings of *scope*'s *name* that a run may make between *start*, once it has run, and *to*, as it is
        come to or while it runs, in :meth:`bindings_of`'s order: none, and *name* holds at *to* what it held after
        *start*.

        For a reader that asks whether a name kept its value.  :meth:`cannot_pass` does not answer it: a ``:=`` and an
        ``except``'s name are bound by no statement, and one evaluated before its statement raised was bound though no
        way got past the statement.  A binding of *start* or of *to* itself is given where another turn makes it, and
        one inside *to*, whose order against a read there is not asked, always.

        *region*: a loop whose body holds both, one turn of it alone, as :meth:`must_pass` takes it: no way goes round
        it, or leaves it and comes back.

        An ``except .. as``'s name is given up to its handler's end, where Python deletes it: a read past that raises.

        A name that the scope takes from elsewhere (``global``, ``nonlocal``), or that a scope nested in it rebinds by
        ``nonlocal``, is refused (:class:`ViewError`): its bindings are not all here."""
        node, first, last = self._scope_node(scope), self._stmt(start), self._stmt(to)
        if self._enclosing_scope(first) is not node or self._enclosing_scope(last) is not node:
            raise ViewError("a start and an end of the scope")
        turn = [self._stmt(region)] if region is not None else []
        for loop in turn:
            body = getattr(loop, "body", [])
            if not isinstance(loop, _LOOPS) or not all(any(one is held or _below(one, held) for held in body)
                                                       for one in (first, last)):  # fmt: skip
                raise ViewError("a region that is no loop whose body holds the start and the end")
        sites = [site for site, bound in self._binders_of(node) if bound == name]
        if not sites or isinstance(node, _FUNCTIONS) and name in self._nonlocal_names(node):
            raise ViewError(f"{name!r} is not the scope's own name, or a scope inside rebinds it")
        found: list[Binding] = []
        for site in sites:
            if isinstance(site, ast.arguments):
                continue  # bound before every statement
            held = site if isinstance(site, ast.ExceptHandler) else _statement_holding(site)
            assert isinstance(held, (ast.stmt, ast.ExceptHandler))
            if any(held is loop for loop in turn):
                continue  # bound before the turn's first statement
            # A loop writes at its head, come to again from its body: where its first statement is.
            heads = [held, held.body[0]] if isinstance(held, _LOOPS) else [held]
            if not any(reaching(one, [first], turn) for one in heads):
                continue
            within = isinstance(site, ast.NamedExpr) if held is last else _below(held, last)
            if within or reaching(last, [site], turn):
                found.append(Binding(self._span(site), name))
        return tuple(sorted(found, key=lambda one: (one.stmt.line, one.stmt.col)))

    def _along_arms(self, arms: Sequence[ArmKey], scope: ast.AST, target: Optional[ast.stmt]) -> _Taken:
        """*arms* as core.reaching takes them, held consistent (:meth:`_consistent`)."""
        taken = [(self._stmt(arm.stmt), arm.part, arm.index) for arm in arms]
        if taken:  # with none, a place no way comes to is answered, not refused
            self._consistent(arms, taken, scope, target)
        return taken

    def _placed(
        self,
        to: Union[StmtKey, Literal["end"]],
        region: Optional[Union[DefKey, StmtKey]],
        start: Optional[Union[StmtKey, ArmKey]],
    ) -> tuple[ast.AST, Optional[ast.stmt], ast.AST]:
        """(the scope node, *to*'s node or None for the end, the start node)."""
        target = None if to == END else self._stmt(to)  # type: ignore[arg-type]
        if isinstance(region, DefKey):
            scope = self._scope_node(region)
            loop = None
        elif region is not None:
            loop = self._stmt(region)
            if not isinstance(loop, _LOOPS):
                raise ViewError("a region statement that is not a loop")
            scope = self._enclosing_scope(loop)
        elif target is not None:
            scope = self._enclosing_scope(target)
            loop = None
        else:
            raise ViewError('"end" needs a def region')
        if target is not None and self._enclosing_scope(target) is not scope:
            raise ViewError("to is not in the region's scope")
        if loop is not None and target is None:
            raise ViewError('"end" of a loop turn is not read in increment (i)')
        body: list[ast.stmt] = getattr(loop, "body", []) if loop is not None else []
        if loop is not None and target is not None and not any(_below(target, one) or target is one for one in body):
            raise ViewError("to is not in the loop's body (its else is no part of a turn)")
        if isinstance(start, ArmKey):
            handlers = getattr(self._stmt(start.stmt), "handlers", [])
            if start.part != "handler" or start.index >= len(handlers):
                raise ViewError("a start at an arm that is no handler")
            origin: ast.AST = handlers[start.index]
        elif start is not None:
            origin = self._stmt(start)
        elif loop is not None:
            origin = loop
        elif isinstance(scope, _FUNCTIONS):
            origin = scope.args
        else:
            raise ViewError("a region with no start: name one")
        return scope, target, origin

    @staticmethod
    def _reaches(scope: ast.AST, target: Optional[ast.stmt], origin: ast.AST, killers: Sequence[ast.AST] = (),
                 taken: _Taken = (), entered: Sequence[ast.AST] = ()) -> bool:  # fmt: skip
        if isinstance(origin, ast.ExceptHandler):  # to reaching it is the write of its name, gone where it ends
            return flagways.reaches(scope, target, origin, killers, taken, entered, flags=False)
        if target is None:
            return bool(reaching_end(scope, [origin], killers, taken=taken, entered=entered))
        return bool(reaching(target, [origin], killers, taken=taken, entered=entered))

    # --- 8.3 bindings_of, 11.3 uses_of ------------------------------------------------------------------------

    def bindings_of(self, scope: Scope) -> list[BindingRef]:
        """Each name the scope binds, by the statement binding it, with the reads each binding reaches (8.3).  A
        parameter's statement is its ``def``; a ``global`` or ``nonlocal`` name is bound elsewhere and has none
        here.  Reads in nested scopes are not followed (a closure's read is the enclosing view's question)."""
        node = self._scope_node(scope)
        by_name: dict[str, list[ast.AST]] = {}
        for site, name in self._binders_of(node):
            sites = by_name.setdefault(name, [])
            if not any(site is one for one in sites):
                sites.append(site)
        reads: dict[tuple[int, str], list[Span]] = {}
        for load in _own_loads(node):
            written = by_name.get(load.id)
            if not written:
                continue
            for site in _with_walruses_before(load, written, reaching(load, written)):
                reads.setdefault((id(site), load.id), []).append(self._span(load))
        found: list[BindingRef] = []
        for name, sites in by_name.items():
            for site in sites:
                key = self._span(site if not isinstance(site, ast.arguments) else node)
                found.append(BindingRef(Binding(key, name), tuple(reads.get((id(site), name), ()))))
        return sorted(found, key=lambda one: (one.binding.stmt.line, one.binding.stmt.col, one.binding.name))

    def uses_of(self, binding: Binding) -> list[Span]:
        """The reads *binding* reaches (11.3), as :meth:`bindings_of` gives them for its scope.  A ``def`` statement's
        binding of a parameter is the function's own scope's; of the function's name, the enclosing scope's."""
        holder = self._stmt(self.statement_of(binding.stmt))
        if isinstance(holder, _FUNCTIONS) and holder.name != binding.name and _span_is(holder, binding.stmt):
            scope_node: ast.AST = holder
        else:
            scope_node = self._enclosing_scope(holder)
        for one in self.bindings_of(self._scope_key(scope_node)):
            if one.binding == binding:
                return list(one.reads)
        return []

    # --- 7.2: Expr (7.6a1) --------------------------------------------------------------------------------------

    def expr_of(self, span: Span) -> Expr:
        """The outermost expression at *span* as Expr (7.2): built from this view's ast, nothing folded; each Name
        with every binding of its scope reaching the read (v0.35 ``bindings``; none for a name its scope does not
        bind -- a global, a builtin -- where 7.6a leaves ``ref`` None)."""
        found = self._expr_at.get(span)
        if found is None:
            found = self._expr_at[span] = self._expr_builder.build(self._expr(span))
        return found

    def _read_bindings(self, node: ast.Name) -> tuple[Binding, ...]:
        """The bindings of *node*'s scope that reach the read (bindings_of's reads), in bindings_of's order; none for
        a read inside a lambda or a comprehension, whose own names bindings_of does not read (fail closed: unknown;
        the auditor's Q427), and none for a read :meth:`name_stop` stops (a variable a nested scope rebinds by
        ``nonlocal``: the scope's own bindings are not all of them).  So ``()`` is either no binding in the read's
        scope (a global, a builtin) or a read the view cannot place: a reader that goes to the module on ``()`` asks
        :meth:`name_stop` first (step 5a-3)."""
        if self._scope_stop(node) is not None:
            return ()
        holder = self._name_scope(node)
        current = getattr(node, "parent", None)
        while current is not None and current is not holder:
            if isinstance(current, _INNER_SCOPES):
                return ()
            current = getattr(current, "parent", None)
        scope = self._scope_key(holder)
        reads = self._reads_of.get(scope)
        if reads is None:
            held: dict[Span, list[Binding]] = {}
            for ref in self.bindings_of(scope):
                for read in ref.reads:
                    held.setdefault(read, []).append(ref.binding)
            reads = self._reads_of[scope] = {read: tuple(found) for read, found in held.items()}
        return reads.get(self._span(node), ())

    def _walrus_binding(self, node: ast.NamedExpr) -> Binding:
        """A ``:=``'s Binding, as bindings_of keys it: the ``:=`` itself binds the name."""
        assert isinstance(node.target, ast.Name)
        return Binding(self._span(node), node.target.id)

    @staticmethod
    def _name_scope(node: ast.AST) -> ast.AST:
        """The scope a read at *node* is evaluated in: the innermost def, class or module whose body holds it -- a
        default, a decorator, an annotation, a base is evaluated where the def or class statement runs."""
        child: ast.AST = node
        current = getattr(node, "parent", None)
        while current is not None:
            if isinstance(current, ast.Module):
                return current
            if isinstance(current, (*_FUNCTIONS, ast.ClassDef)) and any(child is one for one in current.body):
                return current
            child, current = current, getattr(current, "parent", None)
        raise ViewError("a node outside every scope")

    # --- the scope stop (step 5a-3; spec 8.3 v0.44.11; the auditor's R606 / R607 / R615 / R618 / R619) ----------------

    def name_stop(self, span: Span) -> Optional[str]:
        """:data:`SCOPE_NOT_READ` where the Name read at *span* is one the view's binders leave out, None otherwise.

        (a) The read sits under a lambda or a comprehension (a lambda's defaults and a comprehension's first iterable
        run outside it), and a function or an inner scope from the read out to the module binds its name -- the inner
        scope's own parameter or target, or an enclosing function's local read deferred or unplaced (Q427).  A class
        body is passed over, as Python passes over it; a ``global`` declaration ends the walk at the module.  A name
        only the module binds is not stopped: it is the module's.
        (b) The function binding the name, as Python resolves it, holds a scope that rebinds it by ``nonlocal``: a read
        in that function or in any closure misses that write.

        A reader that takes a Name with no bindings (``()``) as a module global or a builtin asks this first."""
        node = self._expr(span)
        return self._scope_stop(node) if isinstance(node, ast.Name) else None

    def is_python_s(self, name: Expr) -> bool:
        """Whether *name*, a name read, is Python's own builtin: nothing of the scopes around it, nor of its
        file, binds the name (:func:`bamboo.codemap.core.reaching.is_the_builtin`; :meth:`name_stop`)."""
        if not isinstance(name, ReadName) or name.span is None or self.name_stop(name.span) is not None:
            return False
        return is_the_builtin(self._expr(name.span), name.id)

    def _scope_stop(self, node: ast.Name) -> Optional[str]:
        name = node.id
        holder = self._name_scope(node)
        child: ast.AST = node
        current = getattr(node, "parent", None)
        inner = False
        while current is not None and current is not holder:
            if isinstance(current, _INNER_SCOPES) and not _runs_outside(current, child, node):
                inner = True
            child, current = current, getattr(current, "parent", None)
        if inner:
            return SCOPE_NOT_READ if _bound_outward(node, name) else None
        binder = _binding_function(holder, name)
        if binder is not None and name in self._nonlocal_names(binder):
            return SCOPE_NOT_READ
        return None

    def rebinds_nonlocal(self, def_: DefKey, name: str) -> bool:
        """Whether a scope nested in the function *def_* rebinds its *name* by ``nonlocal`` (the scope stop's (b),
        asked by a function: a write :meth:`bindings_of` leaves out; step 5a-3)."""
        node = self._scope_node(def_)
        return isinstance(node, _FUNCTIONS) and name in self._nonlocal_names(node)

    def _nonlocal_names(self, function: ast.AST) -> frozenset[str]:
        """The names a scope nested in *function* declares ``nonlocal``, resolves to *function* (Python's rule: the
        nearest enclosing function binding the name) and stores to -- a declaration that only reads rebinds nothing
        (R621 1)."""
        held = self._nonlocal_at.get(function)
        if held is None:
            from bamboo.codemap.core.declared import rebinds_nonlocal

            found: set[str] = set()
            for node in ast.walk(function):
                if not isinstance(node, ast.Nonlocal) or node is function:
                    continue
                declaring = _enclosing_function(node)
                for name in node.names:
                    # a declaration that only reads the name rebinds nothing: the scope must also bind it (R621 1)
                    if (declaring is not None and _binding_function(declaring, name) is function
                            and rebinds_nonlocal(declaring, name)):
                        found.add(name)
            held = self._nonlocal_at[function] = frozenset(found)
        return held

    def _statement_scope_stops(self, scope: ast.AST, target: ast.stmt, names: Iterable[str]) -> dict[str, str]:
        """values_along's (a) and (b) per local of the statement's scope (step 5a-3): "alone" where the statement holds
        a lambda or a comprehension that binds the name or reads it deferred (a lambda's body, a generator's), "beside"
        where a scope nested in the statement's function rebinds it by ``nonlocal``.  An immediate comprehension's read
        of the local is not stopped here: it runs in the statement, so the writes reaching the statement are what it
        reads (R618 Q4; only the by-read path cannot place it)."""
        inner = self._inner_at.get(target)
        if inner is None:
            inner = self._inner_at[target] = [one for one in _header_nodes(target) if isinstance(one, _INNER_SCOPES)]
        rebound = self._nonlocal_names(scope) if isinstance(scope, _FUNCTIONS) else frozenset()
        found: dict[str, str] = {}
        for name in names:
            if any(_takes(one, name) for one in inner):
                found[name] = "alone"
            elif name in rebound:
                found[name] = "beside"
        return found

    def _with_scope_stops(
        self, scope: ast.AST, target: ast.stmt, found: dict[Union[str, ChainKey], list[Reached]], names: Iterable[str]
    ) -> dict[Union[str, ChainKey], list[Reached]]:
        """*found* with values_along's scope stop (step 5a-3; R619): the stop alone in place of a local's writes for
        (a), the writes and the stop side by side for (b) -- and the same for each chain key rooted at that local.
        The stop's ``write`` is the statement's Span (where a reader places it), its value None."""
        how = self._statement_scope_stops(scope, target, names)
        if how:
            stop = Reached(self._span(target), None, None, SCOPE_NOT_READ, ())
            for name, kind in how.items():
                found[name] = [stop] if kind == "alone" else [*found.get(name, ()), stop]
            # a chain key under such a local holds what the local's container holds: the same stop (a nested
            # rebind replaces the container; an inner scope's own binding of the root is another container)
            for key in [one for one in found if not isinstance(one, str) and one[0].name in how]:
                found[key] = [stop] if how[key[0].name] == "alone" else [*found[key], stop]
        return found

    # --- 11.3: values (increment (ii)) ---------------------------------------------------------------------------

    def params_of(self, def_: DefKey) -> list[Param]:
        """The function's parameters in order, with their kinds and their defaults' Spans (11.3)."""
        node = self._scope_node(def_)
        if not isinstance(node, (*_FUNCTIONS, ast.Lambda)):
            raise ViewError(f"{def_.qualname!r} is not a function")
        args = node.args
        positional = [*args.posonlyargs, *args.args]
        defaults: list[Optional[ast.expr]] = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
        found = [
            Param(one.arg, "positional-only" if index < len(args.posonlyargs) else "positional",
                  self._span(default) if default is not None else None)
            for index, (one, default) in enumerate(zip(positional, defaults, strict=True))
        ]  # fmt: skip
        if args.vararg is not None:
            found.append(Param(args.vararg.arg, "var-positional", None))
        for one, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
            found.append(Param(one.arg, "keyword-only", self._span(default) if default is not None else None))
        if args.kwarg is not None:
            found.append(Param(args.kwarg.arg, "var-keyword", None))
        return found

    def arguments_at(
        self, site: SiteKey, def_: DefKey, via: str = "instance", *, launched: bool = False
    ) -> dict[str, Arg]:
        """What the call at *site* hands each parameter of *def_*, one of its targets (11.3): as Python binds it,
        *via* the target's (spec v0.22: ``class`` where the method was read off its class, so the first argument goes
        to the first parameter) with the def's own kind -- a plain method, a classmethod, a staticmethod.  Read as
        today's ``calls.bind`` / ``said`` and its spread readings (``spread_constant``, ``spread_items``).

        *launched*: the site is a handed site whose target's rule is ``python:launched`` (spec v0.23, 11.3 "arguments_at
        at a launch"): bound as if ``target(*args, **kwargs)`` were called at the construction (:func:`calls.launch_call`:
        ``args=`` a display by position, else a ``*`` spread; ``kwargs=`` a display with string keys by name, else a
        ``**`` spread), with the handed target's *via*.  The caller derives it from the target's rule
        (``target.rule == calls.RULE_LAUNCHED``), as *via* from the Target.  At any other handed site, and where the
        construction is not of a launch's shape (a positional argument, an unnamed keyword), there is no call, and no
        binding."""
        node = self._expr(site.span)
        operand = None if launched else self._operand_binding(site, def_, node)
        if operand is not None:
            return operand
        call: Optional[ast.expr] = self._launch_at(node) if launched and not isinstance(node, ast.Call) else node
        if not isinstance(call, ast.Call):
            raise ViewError(f"no call at {site.span.module.path}:{site.span.line}:{site.span.col}")
        func = self._scope_node(def_)
        record = self.index.records.get(def_)
        owner = self._scope_node(record.cls) if record is not None and record.cls is not None else None
        target = _calls.Target(def_.module.path, func, owner if isinstance(owner, ast.ClassDef) else None)
        on_class = via == "class"
        bound = _calls.bind(call, target, on_class)
        caller = self._enclosing_scope(call)
        spreads = [keyword.value for keyword in call.keywords if keyword.arg is None]
        if len(spreads) == 1 and isinstance(spreads[0], ast.Name):
            for name, value in bound.items():
                constant = _calls.spread_constant(caller, call, spreads[0].id, name) if value is None else None
                if constant is not None:
                    bound[name] = constant
        defaults = {id(one) for one in _calls._defaults_of(func)}
        said = _calls.said(call, target, on_class)
        if any(value is None for value in bound.values()):
            for name, item in _calls.spread_items(caller, call, target, on_class).items():
                if name in bound and bound[name] is None:
                    bound[name] = item
                    if id(item) not in defaults:
                        said.add(name)
        held = getattr(func, "args", None)
        kwarg = held.kwarg.arg if held is not None and held.kwarg is not None else None
        found: dict[str, Arg] = {}
        for name, value in bound.items():
            if value is None:
                found[name] = Arg(None, "unknown")
            elif name == kwarg and not self._in_tree(value):
                found[name] = Arg(None, "keywords-left")
            elif id(value) in defaults and name not in said:
                found[name] = Arg(self._span(value), "default")
            elif not self._in_tree(value):
                found[name] = Arg(None, "spread")
            else:
                found[name] = Arg(self._span(value), "filled")
        return found

    def _operand_binding(self, site: SiteKey, def_: DefKey, node: ast.AST) -> Optional[dict[str, Arg]]:
        """The view fix (R912 / R913 3 / R921): a target that is a dunder run on an operand is bound from that operand
        -- self <- the operand, the next parameters <- what the dunder is given -- not read as ``receiver.m(args)``,
        which bound ``setattr(o, n, v)``'s *o* to ``__setattr__``'s *name*.  None where today's reading stands.

        - (A1) An implicit site whose node is a Call (callsites' kinds but call / decorate / handed: the implicit
          ``setattr`` of a builtin setattr call, ``pickle``, ``post_init``, a ``format`` / ``truth`` / ``contains`` /
          ``with`` / compare operand that is itself a call): callsites' own record of the site
          (:func:`callsites.operand_runs`) -- the target's name picks the operand whose dunders it is (the site's own,
          or an ``also`` pair: a comparison's reflected dunder, self its right operand, other its left); none matching,
          self unknown.  A ``post_init``'s recorded operand is the class constructed, not the new instance: self
          unknown.
        - (A2) A ``call`` site of a builtin of ``stdlib_facts.DUNDERS_RUN`` the module does not rebind, the target one
          of the dunders it runs on an argument: :func:`_builtin_operand`'s table -- self where one argument can be
          it, the parameters after it from the arguments it names; an element dunder (an iterated item's, a compare
          in sorted), self unknown.
        - Every other site (an instance called, ``x(a)`` -> ``__call__``; a handed site; ``__init__`` / ``__new__``):
          today's reading.  The implicit kinds whose node is no Call (an attribute load or store, an operator, a
          compare, ``with``, ``del``, a truth test, an f-string part -- 7,711 / 7,758 sites on the pins, getattr
          6,064 and setattr ~1,533 of them on s) keep raising, as today: binding them is a precision item, carried
          (R920 (B))."""
        name = def_.qualname.rsplit(".", 1)[-1]
        if isinstance(node, ast.Call) and site.kind == "call":
            keyed = self._keyword_binding(site, def_, name, node)
            if keyed is not None:
                return keyed
        if not (len(name) > 4 and name.startswith("__") and name.endswith("__")) or name in ("__init__", "__new__"):
            return None
        if not isinstance(node, ast.Call) or site.kind in ("decorate", "handed"):
            return None
        if site.kind == "call":
            return self._builtin_binding(site, def_, name, node)
        parts = self._parts_of(site)
        if parts is None:
            return self._bind_operand(def_, None, ())
        from bamboo.codemap.core import callsites as _callsites

        for operand, given, dunders in _callsites.operand_runs(parts):
            if name in dunders:
                return self._bind_operand(def_, operand, given)
        return self._bind_operand(def_, None, ())

    def _keyword_binding(self, site: SiteKey, def_: DefKey, name: str, call: ast.Call) -> Optional[dict[str, Arg]]:
        """(A2) A builtin's call site whose target is a name it runs on a keyword's value
        (``stdlib_facts.KEYWORD_RUNS``: ``print(..., file=w)`` -> ``w.write``): self is the keyword's value, the next
        parameters unknown (what print writes is no argument named); a ``**`` spread, self unknown.  None where the
        callee is no such builtin (or the module rebinds it) or the name is none it runs on a keyword."""
        from bamboo.codemap.core import stdlib_facts

        callee = call.func.id if isinstance(call.func, ast.Name) else None
        if callee is None or callee in self._names_bound(site.span.module):
            return None
        words = {word for (builtin, word), held in stdlib_facts.KEYWORD_RUNS.items()
                 if builtin == callee and any(name in chain for chain in held)}  # fmt: skip
        if not words:
            return None
        values = [one.value for one in call.keywords if one.arg in words]
        if len(values) == 1 and not any(one.arg is None for one in call.keywords):
            return self._bind_operand(def_, values[0], ())
        return self._bind_operand(def_, None, ())

    def _builtin_binding(self, site: SiteKey, def_: DefKey, name: str, call: ast.Call) -> Optional[dict[str, Arg]]:
        """(A2) A builtin's call site: None where the callee is no such builtin (or the module rebinds it) or the
        target is no dunder it runs, else the table's binding (:func:`_builtin_operand`)."""
        from bamboo.codemap.core import stdlib_facts

        callee = call.func.id if isinstance(call.func, ast.Name) else None
        if callee is None or callee not in stdlib_facts.DUNDERS_RUN or callee in self._names_bound(site.span.module):
            return None
        own, elements = stdlib_facts.DUNDERS_RUN[callee]
        own = (*own, *(one for chain in stdlib_facts.ALSO_RUN.get(callee, ()) for one in chain))
        if callee in stdlib_facts.COMPARING_SEVERAL and len(call.args) > 1:
            own, elements = stdlib_facts.COMPARED
        if name not in own:
            return self._bind_operand(def_, None, ()) if name in elements else None
        place, rest = _builtin_operand(callee, name, call)
        named = [one for one in (place, *rest) if one is not None]
        if any(isinstance(one, ast.Starred) for one in call.args[: max(named, default=-1) + 1]):
            return self._bind_operand(def_, None, ())
        operand = call.args[place] if place is not None and place < len(call.args) else None
        given = tuple(call.args[one] if one < len(call.args) else None for one in rest)
        return self._bind_operand(def_, operand, given)

    def _bind_operand(self, def_: DefKey, operand: Optional[ast.expr],
                      given: tuple[Optional[ast.expr], ...]) -> dict[str, Arg]:  # fmt: skip
        """*def_*'s parameters bound as a dunder run on an operand: the first <- *operand*, the next <- *given* in
        order; a value not in the tree (a constant callsites builds, None) or none, the parameter's default where it
        has one, else unknown; ``*args`` / ``**kwargs`` and keyword-only parameters, unknown (or their default)."""
        func = self._scope_node(def_)
        held = getattr(func, "args", None)
        found: dict[str, Arg] = {}
        if held is None:
            return found
        positional = [*held.posonlyargs, *held.args]
        defaults = dict(zip([one.arg for one in positional[len(positional) - len(held.defaults):]], held.defaults,
                            strict=True))  # fmt: skip
        for index, param in enumerate(positional):
            value = operand if index == 0 else (given[index - 1] if index - 1 < len(given) else None)
            if value is not None and self._in_tree(value):
                found[param.arg] = Arg(self._span(value), "filled")
            elif param.arg in defaults:
                found[param.arg] = Arg(self._span(defaults[param.arg]), "default")
            else:
                found[param.arg] = Arg(None, "unknown")
        for param, default in zip(held.kwonlyargs, held.kw_defaults, strict=True):
            found[param.arg] = Arg(self._span(default), "default") if default is not None else Arg(None, "unknown")
        for param in (held.vararg, held.kwarg):
            if param is not None:
                found[param.arg] = Arg(None, "unknown")
        return found

    def _parts_of(self, site: SiteKey) -> Optional[Any]:
        """callsites' own record of *site* (:func:`callsites.sites`, per module once), None where it holds none."""
        module = site.span.module
        held = self._site_parts.get(module)
        if held is None:
            from bamboo.codemap.core import callsites as _callsites

            if self._defined_methods is None:
                self._defined_methods = _callsites.defined_methods(self.index)
            held = {}
            if module in self.index.trees:
                for one in _callsites.sites(self.index, module, self._defined_methods):
                    held.setdefault(one.key, one)
            self._site_parts[module] = held
        return held.get(site)

    def _names_bound(self, module: Module) -> frozenset[str]:
        """The names *module* binds anywhere (a def or class, an import, a store, a parameter, global / nonlocal): a
        builtin's name among them is not the builtin there."""
        held = self._bound_names.get(module)
        if held is None:
            tree = self.index.trees.get(module)
            names: set[str] = set()
            for node in ast.walk(tree) if tree is not None else ():
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names.add(node.name)
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    names.update((one.asname or one.name.split(".", 1)[0]) for one in node.names)
                elif isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
                    names.add(node.id)
                elif isinstance(node, ast.arg):
                    names.add(node.arg)
                elif isinstance(node, (ast.Global, ast.Nonlocal)):
                    names.update(node.names)
            held = self._bound_names[module] = frozenset(names)
        return held

    @staticmethod
    def _launch_at(value: ast.AST) -> Optional[ast.Call]:
        """The call a launch makes, for the ``target=`` value *value* of a construction of a launch's shape; ``None``
        where *value* is no ``target=`` keyword's value, or the construction has another shape."""
        keyword = getattr(value, "parent", None)
        construction = getattr(keyword, "parent", None)
        if not (isinstance(keyword, ast.keyword) and keyword.arg == "target" and isinstance(construction, ast.Call)):
            return None
        return _calls.launch_call(construction)

    def _in_tree(self, node: ast.AST) -> bool:
        """Whether *node* is an expression of the tree this view reads, not one a reading made up (a spread's item,
        the keywords a ``**kwargs`` parameter is left)."""
        if getattr(node, "spread_item", False) or not hasattr(node, "lineno"):
            return False
        try:
            return self._expr(span_of(self._module(node), node)) is node
        except ViewError:
            return False

    def constant_value(self, expr: Span) -> object:
        """The value of the expression at *expr* where it is a constant (11.3, spec v0.20): a literal, or a list,
        tuple or set display with no star whose elements are all constants, as its value; else :data:`UNSET`.  No
        name is read (module-level names and class constants wait with GuardFrom)."""
        return _constant(self._expr(expr))

    def value_of(self, binding: Binding) -> Union[Span, ValueStop]:
        """The expression *binding* binds its name to, as a Span until ``Expr`` (11.3, spec v0.21): a plain
        single-name binding as Python binds it -- ``name = e``, each target of ``a = b = e``, ``name: T = e``,
        ``name := e``; in ``x = (y := e)``, ``y`` gives ``e`` and ``x`` the ``:=``.  Every other binding gives a
        :class:`ValueStop`."""
        node = self._binder(binding.stmt)
        name = binding.name
        # A def's own name (bound in the enclosing scope) and its parameters share the def's span: a parameter of the
        # def's own name (``def f(f):``) answers ``parameter`` for both -- rare, and named here.
        if isinstance(node, (*_FUNCTIONS, ast.Lambda)):
            args = node.args
            names = [one.arg for one in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg)
                     if one is not None]  # fmt: skip
            return ValueStop("parameter" if name in names else "defined")
        if isinstance(node, ast.ClassDef):
            return ValueStop("defined")
        if isinstance(node, ast.NamedExpr):
            return self._span(node.value)
        if isinstance(node, ast.Assign):
            if any(isinstance(one, ast.Name) and one.id == name for one in node.targets):
                return self._span(node.value)
            for target in node.targets:
                placed = _unpacked_at(target, name)
                if placed is not None:
                    return ValueStop("unpacked", self._span(node.value), placed[0])
            return ValueStop("unpacked")
        if isinstance(node, ast.AnnAssign):
            return self._span(node.value) if node.value is not None else ValueStop("annotated-only")
        if isinstance(node, (ast.For, ast.AsyncFor)):
            # Spec v0.31: the iterable and the target's place in one of its elements, as v0.27's unpacked; the
            # element's value is not read (a container's contents are E1).
            placed = _unpacked_at(node.target, name)
            return ValueStop("loop-target", self._span(node.iter), placed[0] if placed is not None else None)
        if isinstance(node, ast.AugAssign):
            # Spec v0.31: the operand added (``x`` of ``n += x``); the earlier value is values_along's rereads, the
            # operator the binding statement's own.
            return ValueStop("augmented", self._span(node.value))
        kinds: tuple[tuple[tuple[type, ...], str], ...] = (
            ((ast.With, ast.AsyncWith), "with-target"),
            ((ast.Delete,), "deleted"),
            ((ast.ExceptHandler,), "except-name"),
            ((ast.Import, ast.ImportFrom), "imported"),
            ((ast.Match,), "match-capture"),
        )
        for types, kind in kinds:
            if isinstance(node, types):
                return ValueStop(kind)
        raise ViewError(f"no binding of {name!r} at {binding.stmt.module.path}:{binding.stmt.line}")

    def returns_of(self, def_: DefKey) -> list[Returned]:
        """The ``return`` statements of *def_*'s own body, in source order, each with what it returns (11.3; the map's
        7.5 design: the whole value -- an element of a returned tuple display is the display_shape stand-in's
        ``display_element``).  A nested definition's returns are its own; a generator's ``yield`` is no return (a gap
        element).  What a returned name holds is :meth:`value_of`'s, and the walk across calls is the reader's."""
        func = self.node_of(def_)
        module = def_.module
        found = [
            Returned(span_of(module, node), span_of(module, node.value) if node.value is not None else None)
            for node in _own_nodes(func)
            if isinstance(node, ast.Return)
        ]
        return sorted(found, key=lambda one: (one.at.line, one.at.col))

    def values_along(
        self, arms: Sequence[ArmKey], at: StmtKey, *, local: Optional[str] = None
    ) -> dict[Union[str, ChainKey], list[Reached]]:
        """What each local and each chain key holds at *at* when the run takes *arms* (11.3, rules 1-6): for each, the
        writes reaching *at* along them, as :class:`Reached`.  An arm set no way takes raises :class:`ArmsInconsistent`
        (rule 4).  A local is keyed by its name, a chain key (rule 2) by
        its root's Binding and its constant steps; a store under a computed key that may select a chain key reaches it
        as a selection (``Reached.selected_by``), never dropped and killing none of the key's writes.  A test the arms do not decide stays open: a write it holds comes
        back with the arm it needs (rule 1).  A loop's body is one turn's, what comes round the back edge joined
        (rule 3); a ``try`` handler's arm takes every write of the body (rule 5).  A call that may change a chain's
        root is the stop ``call-may-change`` (rule 6, until may_change).

        *local*: only that local's writes (no other local, no chain key) -- what a reader of one name asks (Handed's
        reaching, 7.6a2's commit 1): the same list values_along gives it in full, at a fraction of the cost.

        The scope stop (step 5a-3; R619): a local of the statement's scope that the statement reads through a lambda
        or a comprehension binding it, or reads deferred (a lambda's body, a generator's), answers one Reached with
        stop :data:`SCOPE_NOT_READ` (value None, write the statement's Span) in place of its writes; a local a nested
        scope rebinds by ``nonlocal`` answers its writes and that stop side by side (the answer is incomplete, not
        narrowed).  An immediate comprehension's read of the local is not stopped: it runs in the statement.  The
        stop is per statement, so it also covers a read of the local outside the inner scope (fail closed).  A reader
        that keeps only Binding writes (``isinstance(write, Binding)``) or compares ``write`` with a Binding checks for
        the stop first -- else it narrows (R620); :meth:`reaching_bindings` is the shared part for "which of these
        bindings reach"."""
        target = self._stmt(at)
        scope = self._enclosing_scope(target)
        taken = [(self._stmt(arm.stmt), arm.part, arm.index) for arm in arms]
        self._consistent(arms, taken, scope, target)
        skip = set(arms) | {arm.key for arm in self.arms_of(at)}
        by_name: dict[str, list[ast.AST]] = {}
        for site, name in self._binders_of(scope):
            held = by_name.setdefault(name, [])
            if not any(site is one for one in held):
                held.append(site)
        found: dict[Union[str, ChainKey], list[Reached]] = {}
        if local is not None:
            sites = by_name.get(local, [])
            rereads = [one for one in sites if isinstance(one, ast.AugAssign)]
            reached = reaching(target, sites, (), rereads, taken=taken) if sites else []
            if reached:
                found[local] = [one for site in reached for one in self._reached_local(scope, site, local, skip)]
            return self._with_scope_stops(scope, target, found, [local] if local in by_name else [])
        roots: dict[str, list[ast.AST]] = {}
        for name, sites in by_name.items():
            rereads = [one for one in sites if isinstance(one, ast.AugAssign)]
            reached = reaching(target, sites, (), rereads, taken=taken)
            if reached:
                roots[name] = reached
                found[name] = [one for site in reached for one in self._reached_local(scope, site, name, skip)]
        chained, calls_on, selected, updates = _chain_writes(scope)
        for root, root_sites in roots.items():
            for root_site in root_sites:
                for key in _display_keys(root_site):
                    chained.setdefault((root, (key,)), [])
        # spec v0.28: a key an update with known keys writes is a chain key even where no store wrote it.
        for root in roots:
            for statement, call in updates.get(root, ()):
                for key in self._update_keys(statement, call) or ():
                    chained.setdefault((root, (key,)), [])
        for (root, steps), writes in chained.items():
            sites = by_name.get(root, [])
            on_root = [
                _ChainWrite(statement, "call", None, name)
                for statement, name in calls_on.get(root, ())
                if not any(one.statement is statement for one in writes) and self._may_change(name, steps)
            ]
            # Rule 2: a store under a computed key that may select this key -- added beside the key's own writes,
            # killing none of them (the key may not be the one selected), killed by a later write of the key itself.
            may = [
                write if len(pattern) == len(steps) else replace(write, above=True)
                for pattern, write in selected.get(root, ())
                if _may_select(pattern, steps)
                and self._shape_allows(scope, write, pattern, steps)
                and not any(one.statement is write.statement for one in writes)
            ]
            # A write of a proper prefix of the key replaced (or deleted) the container the key is read through: the
            # key's earlier writes are dead, and what it holds after comes through what was stored there -- rule 2's
            # alias-unread (the auditor's Q276).  An augmented prefix changes the container in place: a keep.
            above = [
                replace(write, above=True)
                for depth in range(1, len(steps))
                for write in chained.get((root, steps[:depth]), ())
                if not any(one.statement is write.statement for one in (*writes, *may))
            ]
            # spec v0.28: ``d.update(x)`` with x's keys known writes the key where x holds it (a store of x's value;
            # of a proper prefix, the container replaced) and passes it where x lacks it; with x's keys not known it
            # is a call that may change the root (rule 6's stop).
            updated: list[_ChainWrite] = []
            for statement, call in updates.get(root, ()):
                keys = self._update_keys(statement, call)
                if keys is None:
                    assert isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)
                    updated.append(_ChainWrite(statement, "call", None, call.func.value))
                elif steps and steps[0] in keys:
                    assert isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)
                    value = keys[steps[0]] if len(steps) == 1 else None
                    updated.append(_ChainWrite(statement, "store", value, call.func.value, above=len(steps) > 1))
            for root_site in roots.get(root, ()):
                own = [
                    one for one in (*writes, *on_root, *may, *above, *updated)
                    # not what the binding does itself (``d = copy.copy(d)``, met again in a loop): that is the object
                    # the name held before
                    if one.statement is not root_site and any(site is root_site for site in one.root_sites(sites))
                ]
                if not any(one.how != "call" and one.selected is None for one in own) and (
                    one_display(root_site, steps) is None
                ):
                    continue
                stores = [one.statement for one in own if one.how != "call"]
                calls = [one.statement for one in own if one.how == "call"]
                keeps = [
                    one.statement for one in own if one.how in ("augmented", "call") or one.selected is not None
                ]
                displayed = [root_site] if one_display(root_site, steps) else []
                # met again in a loop, it binds a new object: what the turn before put in its own is not in this one
                anew = _begins_anew(root_site, steps)
                killers = [one for one in sites if one is not root_site or anew] + [
                    one.statement for one in own if one.how == "deleted" and one.selected is None
                ]
                reached = reaching(target, [*displayed, *stores, *calls], killers, keeps, taken=taken)
                if not reached:
                    continue
                key = (Binding(self._binding_span(scope, root_site), root), steps)
                found[key] = [
                    one
                    for site in reached
                    for one in self._reached_chain(scope, site, root_site, steps, own, by_name, skip)
                ]
        return self._with_scope_stops(scope, target, found, list(by_name))

    def reaching_bindings(
        self, arms: Sequence[ArmKey], at: StmtKey, name: str, bindings: Iterable[Binding]
    ) -> Optional[list[Binding]]:
        """The bindings among *bindings* that values_along says reach *at* along *arms*, in their order; None where
        the views cannot say -- a ViewError (ArmsInconsistent among them) or the scope stop (step 5a-3; R620: the
        shared part for Handed's reaching and the renderings' narrowing, which filtered Binding writes by hand)."""
        try:
            reached = self.values_along(arms, at, local=name).get(name, [])
        except ViewError:
            return None
        if any(one.stop == SCOPE_NOT_READ for one in reached):
            return None
        writes = {one.write for one in reached if isinstance(one.write, Binding)}
        return [one for one in bindings if one in writes]

    # --- values: helpers ---------------------------------------------------------------------------------------

    @staticmethod
    def _consistent(
        arms: Sequence[ArmKey], taken: _Taken, scope: ast.AST, target: Optional[ast.stmt]
    ) -> None:
        """Rule 4: raise :class:`ArmsInconsistent` where no way takes *arms* to *target* -- two exclusive arms of one
        statement (an ``if``'s body and else, two handlers or two cases, a handler and a ``try``'s else), or an arm or
        *target* the others leave no way to (``reaching.walked``)."""
        held: dict[int, tuple[ast.stmt, set[tuple[str, int]]]] = {}
        for node, part, index in taken:
            held.setdefault(id(node), (node, set()))[1].add((part, index))
        for node, parts in held.values():
            names = {part for part, _index in parts}
            exclusive = (
                (isinstance(node, ast.If) and {"body", "orelse"} <= names)
                or len({index for part, index in parts if part == "handler"}) > 1
                or len({index for part, index in parts if part == "case"}) > 1
                or {"handler", "orelse"} <= names
            )
            if exclusive:
                raise ArmsInconsistent(f"exclusive arms of the statement at line {node.lineno}: {sorted(parts)}")
        statements = [*([] if target is None else [target]), *(node for node, _part, _index in taken)]
        if not all(walked(scope, statements, taken)):
            where = "the end" if target is None else f"line {target.lineno}"
            raise ArmsInconsistent(f"no way takes the arms {sorted(set(arms), key=str)} to {where}")

    def _binding_span(self, scope: ast.AST, site: ast.AST) -> Span:
        """The Span a Binding names for the write *site*: a parameter's is its def (bindings_of)."""
        return self._span(scope if isinstance(site, ast.arguments) else site)

    def _needs(self, site: ast.AST, skip: set[ArmKey]) -> tuple[ArmKey, ...]:
        if isinstance(site, ast.arguments):
            return ()
        statement = site if isinstance(site, (ast.stmt,)) else _statement_holding(site)
        if not isinstance(statement, ast.stmt):
            return ()
        return tuple(arm.key for arm in self.arms_of(self._span(statement)) if arm.key not in skip)

    def _binders_of(self, scope: ast.AST) -> list[tuple[ast.AST, str]]:
        """*scope*'s binders (:func:`_binders`), in its order, walked once per scope."""
        found = self._binders_at_scope.get(scope)
        if found is None:
            found = self._binders_at_scope[scope] = list(_binders(scope))
        return found

    def _reads(self, scope: ast.AST, value: ast.expr, at: ast.AST) -> list[Optional[Binding]]:
        """The bindings a bare local name *value* reads at *at*; ``[None]`` for any other expression."""
        if not isinstance(value, ast.Name):
            return [None]
        sites = [site for site, name in self._binders_of(scope) if name == value.id]
        unique: list[ast.AST] = []
        for one in sites:
            if not any(one is held for held in unique):
                unique.append(one)
        statement = at if isinstance(at, ast.stmt) else _statement_holding(at)
        reached = reaching(statement, unique) if statement is not None else []
        return [Binding(self._binding_span(scope, one), value.id) for one in reached] or [None]

    def _reached_local(self, scope: ast.AST, site: ast.AST, name: str, skip: set[ArmKey]) -> list[Reached]:
        write = Binding(self._binding_span(scope, site), name)
        held = self.value_of(write)
        needs = self._needs(site, skip)
        if isinstance(held, ValueStop):
            return [Reached(write, None, None, held.kind, needs)]
        value = self._expr(held)
        return [Reached(write, held, one, "", needs) for one in self._reads(scope, value, site)]

    def _reached_chain(
        self,
        scope: ast.AST,
        site: ast.AST,
        root_site: ast.AST,
        steps: tuple[object, ...],
        own: list["_ChainWrite"],
        by_name: dict[str, list[ast.AST]],
        skip: set[ArmKey],
    ) -> list[Reached]:
        needs = self._needs(site, skip)
        if site is root_site:
            value = one_display(root_site, steps)
            assert value is not None
            return [
                Reached(self._span(site), self._span(value), one, "", needs) for one in self._reads(scope, value, site)
            ]
        write = next(one for one in own if one.statement is site)
        if write.how == "call":
            return [Reached(self._span(site), None, None, "call-may-change", needs)]
        selected_by = self._span(write.selected) if write.selected is not None else None
        if write.above:
            stop = "deleted" if write.how == "deleted" else "alias-unread"
            return [Reached(self._span(site), None, None, stop, needs, selected_by)]
        if write.value is None:
            # A store with no value said is an update whose mapping holds the key but not what it holds (spec v0.28,
            # the reader's hand-in): written, value unread -- the value views' stop source-unread (the auditor's Q320).
            stop = "source-unread" if write.how == "store" else write.how
            return [Reached(self._span(site), None, None, stop, needs, selected_by)]
        return [
            Reached(self._span(site), self._span(write.value), one, "", needs, selected_by)
            for one in self._reads(scope, write.value, site)
        ]

    def _binder(self, span: Span) -> ast.AST:
        """The statement, ``:=`` or handler at *span* (a Binding's ``stmt``)."""
        table = self._binders_at.get(span.module)
        if table is None:
            tree = self.index.trees.get(span.module)
            if tree is None:
                raise ViewError(f"no module {span.module.path!r} in the corpus read")
            table = {}
            for node in ast.walk(tree):
                if isinstance(node, (ast.stmt, ast.NamedExpr, ast.ExceptHandler, ast.Lambda)):
                    table.setdefault(span_of(span.module, node), node)
            self._binders_at[span.module] = table
        found = table.get(span)
        if found is None:
            raise ViewError(f"no binding statement at {span.module.path}:{span.line}:{span.col}")
        return found

    def _expr(self, span: Span) -> ast.expr:
        """The outermost expression at *span*."""
        table = self._exprs.get(span.module)
        if table is None:
            tree = self.index.trees.get(span.module)
            if tree is None:
                raise ViewError(f"no module {span.module.path!r} in the corpus read")
            table = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.expr):
                    table.setdefault(span_of(span.module, node), node)
            self._exprs[span.module] = table
        found = table.get(span)
        if found is None:
            raise ViewError(f"no expression at {span.module.path}:{span.line}:{span.col}")
        return found


# --- helpers ----------------------------------------------------------------------------------------------------


def _enclosing_function(node: ast.AST) -> Optional[ast.AST]:
    """The innermost def holding *node* (a lambda is no def: its body is its def's), as pathcond reads it."""
    current = getattr(node, "parent", None)
    while current is not None:
        if isinstance(current, _FUNCTIONS):
            return current
        current = getattr(current, "parent", None)
    return None


def _jumps(body: list[ast.stmt]) -> bool:
    """Whether entering *body* leaves the block it is in: its last statement is a return, continue, break or
    raise (pathcond's rule)."""
    return bool(body) and isinstance(body[-1], (ast.Continue, ast.Break, ast.Return, ast.Raise))


def _unpacked_at(target: ast.expr, name: str) -> Optional[tuple[Optional[tuple[int, ...]]]]:
    """Where *name* sits in the unpacking *target*: ``((index, ...),)``, or ``(None,)`` where a starred item sits at or
    before it on its way down; None where *target* does not bind *name* (spec v0.27)."""
    if isinstance(target, ast.Name):
        return ((),) if target.id == name else None
    if isinstance(target, ast.Starred):
        return (None,) if _unpacked_at(target.value, name) is not None else None
    if isinstance(target, (ast.Tuple, ast.List)):
        for index, element in enumerate(target.elts):
            inner = _unpacked_at(element, name)
            if inner is None:
                continue
            starred = any(isinstance(one, ast.Starred) for one in target.elts[: index + 1])
            if starred or inner[0] is None:
                return (None,)
            return ((index, *inner[0]),)
    return None


def _span_is(node: ast.AST, span: Span) -> bool:
    return (node.lineno, node.col_offset) == (span.line, span.col)  # type: ignore[attr-defined]


def _in(node: ast.AST, block: list[ast.stmt]) -> bool:
    return any(node is one for one in block)


def _below(node: ast.AST, holder: ast.AST) -> bool:
    current = getattr(node, "parent", None)
    while current is not None:
        if current is holder:
            return True
        current = getattr(current, "parent", None)
    return False


def _within(inner: Span, outer: Span) -> bool:
    """Whether *inner* lies within *outer*: from its start to its end, by line and column."""
    return (outer.line, outer.col) <= (inner.line, inner.col) and (inner.end_line, inner.end_col) <= (
        outer.end_line,
        outer.end_col,
    )


def _blocks(node: ast.AST) -> Iterator[list[ast.stmt]]:
    for field in ("body", "orelse", "finalbody"):
        block = getattr(node, field, None)
        if isinstance(block, list) and block and isinstance(block[0], ast.stmt):
            yield block
    for handler in getattr(node, "handlers", None) or []:
        yield handler.body
    for case in getattr(node, "cases", None) or []:
        yield case.body


def _own_statements(scope: ast.AST) -> Iterator[ast.stmt]:
    """Every statement of *scope*'s own blocks; a nested def or class statement, not its body."""
    stack = [one for block in _blocks(scope) for one in block]
    while stack:
        one = stack.pop()
        yield one
        if not isinstance(one, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            stack.extend(inner for block in _blocks(one) for inner in block)


def _runs_outside(scope: ast.AST, child: ast.AST, node: ast.AST) -> bool:
    """Whether *node*, reached from *scope* through its child *child*, runs in the scope around *scope*: a def's
    decorators, defaults and annotations, a lambda's defaults, a comprehension's first iterable."""
    if isinstance(scope, _FUNCTIONS):
        return not any(child is one for one in scope.body)
    if isinstance(scope, ast.Lambda):
        return child is scope.args
    if isinstance(scope, _COMPREHENSIONS):
        first = scope.generators[0]
        return child is first and any(one is node for one in ast.walk(first.iter))
    return False


def _bound_outward(node: ast.AST, name: str) -> bool:
    """Whether a function or an inner scope from *node* out to the module binds *name* (the scope stop's (a)): a
    class body is passed over, as Python passes over it for a nested scope's read; a ``global`` ends the walk (the
    module's); a ``nonlocal`` sends it further out."""
    from bamboo.codemap.core.declared import bound_in

    child, current = node, getattr(node, "parent", None)
    while current is not None and not isinstance(current, ast.Module):
        if isinstance(current, (*_FUNCTIONS, *_INNER_SCOPES)) and not _runs_outside(current, child, node):
            held = bound_in(current).get(name, ())
            if any(isinstance(one, ast.Global) for one in held):
                return False
            if held and not any(isinstance(one, ast.Nonlocal) for one in held):
                return True
        child, current = current, getattr(current, "parent", None)
    return False


def _binding_function(scope: Optional[ast.AST], name: str) -> Optional[ast.AST]:
    """The function that binds *name* for a read whose own scope is *scope*, as Python resolves it; None where the
    module (or the class whose body holds the read) does.  A ``nonlocal`` sends the walk outward; a ``global`` ends
    it at the module; an enclosing class body is passed over."""
    from bamboo.codemap.core.declared import bound_in

    first = True
    while scope is not None and not isinstance(scope, ast.Module):
        if isinstance(scope, ast.ClassDef):
            if first and bound_in(scope).get(name):
                return None
        elif isinstance(scope, _FUNCTIONS):
            held = bound_in(scope).get(name, ())
            if any(isinstance(one, ast.Global) for one in held):
                return None
            if held and not any(isinstance(one, ast.Nonlocal) for one in held):
                return scope
        first = False
        scope = _enclosing_function_or_class(scope)
    return None


def _enclosing_function_or_class(node: ast.AST) -> Optional[ast.AST]:
    current = getattr(node, "parent", None)
    while current is not None and not isinstance(current, (*_FUNCTIONS, ast.ClassDef, ast.Module)):
        current = getattr(current, "parent", None)
    return current


def _header_nodes(statement: ast.stmt) -> list[ast.AST]:
    """Every node a statement evaluates itself: not its blocks' statements, handlers or match cases (a def's
    decorators, defaults and annotations, a class's bases, an ``if``'s test, a ``for``'s target and iterable)."""
    stack = [one for one in ast.iter_child_nodes(statement)
             if not isinstance(one, (ast.stmt, ast.ExceptHandler, ast.match_case))]  # fmt: skip
    found: list[ast.AST] = []
    while stack:
        node = stack.pop()
        found.append(node)
        stack.extend(ast.iter_child_nodes(node))
    return found


def _takes(scope: ast.AST, name: str) -> bool:
    """Whether a lambda or a comprehension in a statement binds *name*, or reads it deferred (a lambda's body, a
    generator's parts but its first iterable): values_along's (a)."""
    from bamboo.codemap.core.declared import bound_in

    if bound_in(scope).get(name):
        return True
    if isinstance(scope, ast.Lambda):
        later: list[ast.AST] = [scope.body]
    elif isinstance(scope, ast.GeneratorExp):
        first = scope.generators[0]
        later = [scope.elt, first.target, *first.ifs, *scope.generators[1:]]
    else:
        return False
    return any(isinstance(one, ast.Name) and one.id == name and isinstance(one.ctx, ast.Load)
               for part in later for one in ast.walk(part))  # fmt: skip


def _own_nodes(scope: ast.AST) -> Iterator[ast.AST]:
    """Every node of *scope*'s own code: not a nested def's, class's or lambda's body (their decorators, defaults
    and bases run here)."""
    stack: list[ast.AST] = list(scope.body) if isinstance(scope, _SCOPE_NODES) else list(ast.iter_child_nodes(scope))
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            stack.extend(node.decorator_list)
            stack.extend(d for d in node.args.defaults + node.args.kw_defaults if d is not None)
            continue
        if isinstance(node, ast.ClassDef):
            stack.extend(node.decorator_list)
            stack.extend(node.bases)
            stack.extend(k.value for k in node.keywords)
            continue
        if isinstance(node, ast.Lambda):
            stack.extend(d for d in node.args.defaults + node.args.kw_defaults if d is not None)
            continue
        stack.extend(ast.iter_child_nodes(node))


def _statement_holding(node: ast.AST) -> Optional[ast.AST]:
    current: Optional[ast.AST] = node
    while current is not None and not isinstance(current, (ast.stmt, ast.ExceptHandler)):
        current = getattr(current, "parent", None)
    return current


def _binders(scope: ast.AST) -> Iterator[tuple[ast.AST, str]]:
    """(the write reaching reads -- a statement, an ``except ... as``'s handler, a ``:=``, the parameter list --,
    the name) for each binding of *scope*'s own code.  A name the scope declares ``global`` or ``nonlocal`` is bound
    elsewhere: its stores here write the outer name, and none is a binding of this scope (today's reaching makes the
    declaration the binder; the auditor's Q327 5)."""
    if isinstance(scope, _FUNCTIONS):
        args = scope.args
        for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
            if arg is not None:
                yield args, arg.arg
    # At module scope ``global`` is legal and does nothing: the module's own stores stay its bindings.
    declared = (
        set()
        if isinstance(scope, ast.Module)
        else {name for node in _own_nodes(scope) if isinstance(node, (ast.Global, ast.Nonlocal)) for name in node.names}
    )
    for holder, name in _own_binders(scope):
        if name not in declared:
            yield holder, name


def _own_binders(scope: ast.AST) -> Iterator[tuple[ast.AST, str]]:
    for node in _own_nodes(scope):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            holder = getattr(node, "parent", None)
            while holder is not None and not isinstance(holder, (ast.stmt, ast.NamedExpr, ast.comprehension)):
                holder = getattr(holder, "parent", None)
            if isinstance(holder, ast.comprehension):
                continue  # a comprehension's target is its own scope's
            if holder is not None:
                yield holder, node.id
        elif isinstance(node, ast.alias):
            holder = _statement_holding(node)
            if holder is not None and node.name != "*":
                yield holder, node.asname or node.name.split(".")[0]
        elif isinstance(node, ast.ExceptHandler) and node.name:
            yield node, node.name
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield node, node.name
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            holder = _statement_holding(node)
            if holder is not None:
                yield holder, node.name


def _with_walruses_before(load: ast.Name, written: list[ast.AST], reached: Iterable[ast.AST]) -> list[ast.AST]:
    """*reached*, the bindings reaching *load* across statements, with the walruses of *load*'s own statement that run
    before it (8.3: a read later in a ``:=``'s own statement, in evaluation order, reads it).  Where one of them
    certainly runs before the load, no binding before it reaches the load: the last such walrus and the ones after it.

    Evaluation order at the lowest node holding both: an ``IfExp``'s test before its branches; an ``Assign``'s or
    ``AnnAssign``'s value before its targets (``a[n] = (n := f())`` reads the walrus at the target's ``n``, while an
    ``AugAssign`` loads its target first, in source order); in one iteration of a comprehension its generators before
    its element (``[q for x in xs if (q := g(x))]`` reads the walrus at the element's ``q``), a walrus later in the
    iteration reaching the load on the next iterations only, and none reaching the first iterable, which runs before
    the loop; else source order.  Certainly: no ``and`` / ``or`` operand but the first, no ``IfExp`` branch and no
    comprehension between the walrus and that node; at a BoolOp the walrus's operand comes first, at an IfExp the
    walrus is in the test.

    Two limits, named: a walrus in a later operand of an ``and`` filter (``if x and (q := g(x))``) has certainly run
    when the element runs, yet reads as not certain -- a superset, not a wrong answer; and a generator expression runs
    when it is consumed, not where it is written, so a walrus inside one reaches a later statement's read here though
    at run time it may not have run (0 generator expressions holding a walrus on pins s, d and j)."""
    statement = _statement_holding(load)
    found: list[tuple[ast.AST, bool]] = []
    for site in written:
        if not isinstance(site, ast.NamedExpr) or _statement_holding(site) is not statement:
            continue
        common = _lowest_common(site, load)
        if common is None:
            continue
        site_child, load_child = _child_toward(common, site), _child_toward(common, load)
        if isinstance(common, ast.IfExp):
            if site_child is not common.test or load_child is common.test:
                continue
        elif isinstance(common, (ast.Assign, ast.AnnAssign)):
            if site_child is not common.value or load_child is common.value:
                continue
        elif isinstance(common, _COMPREHENSIONS):
            # One iteration runs its generators (iterables and ``if``s, in source order) before its element (a
            # DictComp's key before its value).  A walrus earlier in the iteration than the load runs before it; one
            # later reaches it on the next iterations only, not certainly.  The first iterable runs once, outside,
            # before any iteration: no walrus of the comprehension reaches it.
            first = common.generators[0].iter
            if load is first or _below(load, first):
                continue
            site_at, load_at = _iteration_place(common, site_child, site), _iteration_place(common, load_child, load)
            found.append((site, site_at < load_at and _runs_whenever(site, common)))
            continue
        elif (site.end_lineno, site.end_col_offset) > (load.lineno, load.col_offset):  # type: ignore[operator]
            continue
        found.append((site, _runs_whenever(site, common)))
    # A capture binds before its case's guard reads it, and before a later case's where its own guard failed.
    captures: list[tuple[ast.AST, bool]] = []
    if any(site is statement for site in written):
        cases = _cases_to(load, statement)
        captures = [(case.pattern, case is cases[-1]) for case in cases if load.id in captured_names(case)]
    if not found and not captures:
        return list(reached)
    made: dict[int, ast.AST] = {id(pattern): statement for pattern, _ in captures if statement is not None}
    certainly = {id(site): sure for site, sure in [*found, *captures]}
    ordered = in_evaluation_order([site for site, _ in [*found, *captures]])
    found = [(made.get(id(site), site), certainly[id(site)]) for site in ordered]
    certain = [index for index, (_, sure) in enumerate(found) if sure]
    if certain:
        return [site for site, _ in found[certain[-1] :]]
    kept = list(reached)
    return kept + [site for site, _ in found if not any(site is one for one in kept)]


_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)


def _iteration_place(comprehension: ast.AST, child: ast.AST, node: ast.AST) -> tuple[int, int, int]:
    """Where *node* (under *child*, a direct child of *comprehension*) runs in one iteration: the generators first,
    then the element (a DictComp's key, then its value), in source order within each."""
    if isinstance(comprehension, ast.DictComp):
        rank = 1 if child is comprehension.key else 2 if child is comprehension.value else 0
    else:
        rank = 0 if any(child is one for one in comprehension.generators) else 1  # type: ignore[attr-defined]
    return (rank, node.lineno, node.col_offset)  # type: ignore[attr-defined]


def _ancestors(node: ast.AST) -> list[ast.AST]:
    found, current = [], getattr(node, "parent", None)
    while current is not None:
        found.append(current)
        if isinstance(current, ast.stmt):
            break
        current = getattr(current, "parent", None)
    return found


def _lowest_common(one: ast.AST, other: ast.AST) -> Optional[ast.AST]:
    theirs = {id(node) for node in _ancestors(other)}
    return next((node for node in _ancestors(one) if id(node) in theirs), None)


def _child_toward(holder: ast.AST, node: ast.AST) -> ast.AST:
    current = node
    while getattr(current, "parent", None) is not holder:
        current = current.parent  # type: ignore[attr-defined]
    return current


def _cases_to(load: ast.AST, statement: Optional[ast.AST]) -> list[ast.match_case]:
    """The cases of *statement*, a ``match``, up to the one whose guard holds *load*; none where no guard does."""
    if not isinstance(statement, ast.Match):
        return []
    held = next((at for at, case in enumerate(statement.cases)
                 if case.guard is not None and (load is case.guard or _below(load, case.guard))), None)  # fmt: skip
    return [] if held is None else [case for case in statement.cases[: held + 1] if case.guard is not None]


def _runs_whenever(site: ast.AST, common: ast.AST) -> bool:
    """Whether *site* runs whenever *common*'s part after it runs: no conditional edge between them, and at *common*
    a BoolOp's earlier operand or an IfExp's test."""
    current = site
    while True:
        parent = current.parent  # type: ignore[attr-defined]
        if parent is common:
            if isinstance(common, ast.BoolOp):
                return True
            if isinstance(common, ast.IfExp):
                return current is common.test
            return True
        if skips(parent, current):
            return False
        current = parent


def _own_loads(scope: ast.AST) -> Iterator[ast.Name]:
    for node in _own_nodes(scope):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if _in_comprehension_scope(node, scope):
                continue
            yield node


def _in_comprehension_scope(node: ast.AST, scope: ast.AST) -> bool:
    """Whether *node* reads inside a comprehension a name the comprehension binds itself (its own scope)."""
    current = getattr(node, "parent", None)
    while current is not None and current is not scope:
        if isinstance(current, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            bound = {
                one.id
                for generator in current.generators
                for one in ast.walk(generator.target)
                if isinstance(one, ast.Name)
            }
            if isinstance(node, ast.Name) and node.id in bound:
                return True
        current = getattr(current, "parent", None)
    return False


# --- values (increment (ii)) --------------------------------------------------------------------------------------


def _constant(node: ast.expr) -> object:
    """spec v0.20's constant_value of *node*: a literal, or a star-less list / tuple / set display of constants."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)) and not any(isinstance(one, ast.Starred) for one in node.elts):
        items = [_constant(one) for one in node.elts]
        if any(one is UNSET for one in items):
            return UNSET
        return {ast.List: list, ast.Tuple: tuple, ast.Set: set}[type(node)](items)
    return UNSET


def _chain_of(node: ast.expr) -> Optional[tuple[str, tuple[object, ...]]]:
    """``(root name, constant steps)`` of a subscript / attribute chain on a local name; None where a step is no
    constant (a computed key is a selection, not a chain key: :func:`_selection_of`) or the root is not a name."""
    steps: list[object] = []
    current = node
    while isinstance(current, (ast.Subscript, ast.Attribute)):
        if isinstance(current, ast.Attribute):
            steps.append(AttrStep(current.attr))
        else:
            index = current.slice
            if not isinstance(index, ast.Constant):
                return None
            steps.append(index.value)
        current = current.value
    if not isinstance(current, ast.Name) or not steps:
        return None
    return current.id, tuple(reversed(steps))


#: A computed subscript step in a store's pattern (11.3 rule 2: a selection): it may select any constant subscript step.
_SELECTED = object()


def _selection_of(node: ast.expr) -> Optional[tuple[str, tuple[object, ...], ast.expr]]:
    """``(root name, steps, the first computed key)`` of a subscript / attribute chain on a local name with at least
    one computed subscript step (``R[k]``, ``R[k][':x']``), each computed step :data:`_SELECTED`; None for any other
    target (a chain key's, :func:`_chain_of`)."""
    steps: list[object] = []
    first: Optional[ast.expr] = None
    current = node
    while isinstance(current, (ast.Subscript, ast.Attribute)):
        if isinstance(current, ast.Attribute):
            steps.append(AttrStep(current.attr))
        elif isinstance(current.slice, ast.Constant):
            steps.append(current.slice.value)
        else:
            steps.append(_SELECTED)
            first = current.slice
        current = current.value
    if not isinstance(current, ast.Name) or first is None:
        return None
    return current.id, tuple(reversed(steps)), first


def _may_select(pattern: tuple[object, ...], steps: tuple[object, ...]) -> bool:
    """Whether a store under *pattern* may write the chain key *steps*: no longer than the key, and step by step the
    same constant, or a computed step against a subscript step (never an attribute)."""
    if len(pattern) > len(steps):
        return False
    return all(
        (one is _SELECTED and not isinstance(theirs, AttrStep)) or (one is not _SELECTED and one == theirs)
        for one, theirs in zip(pattern, steps[: len(pattern)], strict=True)
    )


@dataclass
class _ChainWrite:
    """A statement writing a chain key: a store, an augmented store, a ``del``, or a call that may change the root.
    *selected*: a store under a computed key that may select the key, its computed key (rule 2).  *above*: it writes a
    proper prefix of the key asked."""

    statement: ast.stmt
    how: str  # store | augmented | deleted | call
    value: Optional[ast.expr]
    root: ast.Name
    selected: Optional[ast.expr] = None
    #: A write of a proper prefix of the key asked (a constant one, or a selection shorter than the key): it reaches
    #: the key with no value, stop ``alias-unread`` (``deleted`` for a ``del``).
    above: bool = False

    def root_sites(self, sites: list[ast.AST]) -> list[ast.AST]:
        """Every binding of the root name that reaches this write: it writes the key of the one the run came by, so it
        counts for each."""
        return reaching(self.statement, sites) if sites else []


def _chain_writes(
    scope: ast.AST,
) -> tuple[
    dict[tuple[str, tuple[object, ...]], list[_ChainWrite]],
    dict[str, list[tuple[ast.stmt, ast.Name]]],
    dict[str, list[tuple[tuple[object, ...], _ChainWrite]]],
    dict[str, list[tuple[ast.stmt, ast.Call]]],
]:
    """Every chain key *scope*'s own statements write, with the writes -- stores, augmented stores, ``del`` --; by root
    name each statement calling a method on the root (or a chain under it) or handing the root to a call: it may change
    the root (11.3 rule 6, a stop until may_change); and by root name each store under a computed key, with its
    pattern (rule 2: a selection, :func:`_may_select`); and by root name each ``d.update(x)`` on it, kept apart from
    the other calls (spec v0.28: rule 6's stop does not hold where x's keys are known,
    :meth:`FlowView._update_keys`)."""
    found: dict[tuple[str, tuple[object, ...]], list[_ChainWrite]] = {}
    calls_on: dict[str, list[tuple[ast.stmt, ast.Name]]] = {}
    selected: dict[str, list[tuple[tuple[object, ...], _ChainWrite]]] = {}
    updates: dict[str, list[tuple[ast.stmt, ast.Call]]] = {}
    for statement in _own_statements(scope):
        targets: list[tuple[ast.expr, str, Optional[ast.expr]]] = []
        if isinstance(statement, ast.Assign):
            targets = [(one, "store", statement.value) for one in statement.targets]
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
            targets = [(statement.target, "store", statement.value)]
        elif isinstance(statement, ast.AugAssign):
            targets = [(statement.target, "augmented", None)]
        elif isinstance(statement, ast.Delete):
            targets = [(one, "deleted", None) for one in statement.targets]
        for target, how, value in targets:
            root = target
            while isinstance(root, (ast.Subscript, ast.Attribute)):
                root = root.value
            chain = _chain_of(target)
            if chain is not None:
                found.setdefault(chain, []).append(_ChainWrite(statement, how, value, root))  # type: ignore[arg-type]
                continue
            selection = _selection_of(target)
            if selection is not None:
                root_name, pattern, key = selection
                write = _ChainWrite(statement, how, value, root, key)  # type: ignore[arg-type]
                selected.setdefault(root_name, []).append((pattern, write))
        for node in _own_expressions_of(statement):
            if not isinstance(node, ast.Call):
                continue
            if _updates_root(node):
                assert isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                updates.setdefault(node.func.value.id, []).append((statement, node))
                handed = [one for one in node.args if isinstance(one, ast.Name)]
                for name in handed:
                    calls_on.setdefault(name.id, []).append((statement, name))
                continue
            receiver = node.func.value if isinstance(node.func, ast.Attribute) else None
            while isinstance(receiver, (ast.Subscript, ast.Attribute)):
                receiver = receiver.value
            handed = [one for one in (*node.args, *(k.value for k in node.keywords)) if isinstance(one, ast.Name)]
            for name in ([receiver] if isinstance(receiver, ast.Name) else []) + handed:
                calls_on.setdefault(name.id, []).append((statement, name))
    return found, calls_on, selected, updates


def _updates_root(call: ast.Call) -> bool:
    """Whether *call* is ``d.update(x)`` on a bare name: one positional mapping, no keyword (spec v0.28)."""
    return (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "update"
        and isinstance(call.func.value, ast.Name)
        and len(call.args) == 1
        and not isinstance(call.args[0], ast.Starred)
        and not call.keywords
    )


def _display_keys(root_site: ast.AST) -> list[object]:
    """The constant keys of the dict display a root's binding writes (``var_map = {":k": v}``)."""
    value = root_site.value if isinstance(root_site, (ast.Assign, ast.AnnAssign)) else None
    if not isinstance(value, ast.Dict):
        return []
    return [key.value for key in value.keys if isinstance(key, ast.Constant)]


def one_display(root_site: ast.AST, steps: tuple[object, ...]) -> Optional[ast.expr]:
    """The value a root's binding writes under a one-step constant key in its dict display (``var_map = {":k": v}``),
    else None."""
    value = root_site.value if isinstance(root_site, (ast.Assign, ast.AnnAssign)) else None
    if not isinstance(value, ast.Dict) or len(steps) != 1:
        return None
    for key, held in zip(value.keys, value.values, strict=True):
        if isinstance(key, ast.Constant) and key.value == steps[0]:
            return held
    return None


def _begins_anew(root_site: ast.AST, steps: tuple[object, ...]) -> bool:
    """Whether a root's binding makes a new object each time it runs, whose text says that nothing is held at *steps*:
    a display spreading nothing, or the builtin ``dict()`` / ``list()`` / ``set()`` handed nothing.  A copy
    (``d = dict(e)``, ``{**e}``, ``copy.copy(d)``) may hold what the turn before stored, an object bound again
    (``d = base``, a loop's target) does; and below a key of the display stands the object put there."""
    held: Optional[ast.expr] = root_site.value if isinstance(root_site, (ast.Assign, ast.AnnAssign)) else None
    for step in steps:
        if isinstance(held, (ast.List, ast.Set)):
            return not held.elts
        if isinstance(held, ast.Call):
            return (
                not held.args and not held.keywords and isinstance(held.func, ast.Name)
                and held.func.id in ("dict", "list", "set") and is_the_builtin(held.func, held.func.id)
            )  # fmt: skip
        if not isinstance(held, ast.Dict) or not all(isinstance(key, ast.Constant) for key in held.keys):
            return False
        under = [value for key, value in zip(held.keys, held.values, strict=True)
                 if isinstance(key, ast.Constant) and key.value == step]  # fmt: skip
        if not under:
            return True
        held = under[-1]
    return False


def _own_expressions_of(statement: ast.stmt) -> Iterator[ast.AST]:
    """The expression nodes *statement* itself evaluates: not its blocks' statements, not a nested scope."""
    stack: list[ast.AST] = [
        child for child in ast.iter_child_nodes(statement) if not isinstance(child, (ast.stmt, ast.ExceptHandler))
    ]
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, (ast.Lambda, ast.GeneratorExp, ast.ListComp, ast.SetComp, ast.DictComp)):
            stack.extend(ast.iter_child_nodes(node))
