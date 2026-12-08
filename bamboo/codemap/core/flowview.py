"""The views of spec 8.3 and 11.3's ``must_pass`` / ``cannot_pass``, made at read time from the pin's source (8.5).

Increment (i) of step 9 (tmaeno 2026-12-08; the map's design x13_cx/p223/inc1/map_design.md, spec v0.18):

- ``stmts_of(scope)``, ``parent(key)``, ``arms_of(stmt)``, ``exits_of(def)`` (8.3); ``path_conditions(site)`` (2.3);
- ``must_pass`` / ``cannot_pass`` (11.3, with v0.17's ``region`` and ``start`` and v0.18's ``to_ran``), built on
  :func:`bamboo.codemap.core.reaching.reaching`;
- ``bindings_of(scope)`` (8.3) and ``uses_of(binding)`` (11.3): plain locals by reaching; an alias through a
  container, an attribute or a call is not followed (11.3 rule 2, ``alias-unread``).

**A named, time-limited narrowing** (spec v0.17, 8.3): until ``Expr`` (7.2) exists, :meth:`FlowView.arms_of` gives an
arm's test as its :class:`Span`, not as a ``PathCondition``.  No reader re-reads that Span's source text (the querier
design's B.15, rule 6): the Span is a key only.

Nothing here imports the panda layer.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Literal, Mapping, Optional, Sequence, Union

from bamboo.codemap.core.calls import is_test_module, left_out
from bamboo.codemap.core.corpus import KEY_ATTRIBUTE, DefIndex, span_of
from bamboo.codemap.core.keys import (
    ArmKey,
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
from bamboo.codemap.core.reaching import reaching, reaching_end

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_SCOPE_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)
_LOOPS = (ast.For, ast.AsyncFor, ast.While)
_TRIES: tuple[type[ast.AST], ...] = (ast.Try,) + ((ast.TryStar,) if hasattr(ast, "TryStar") else ())

#: ``to`` in :meth:`FlowView.must_pass` / :meth:`FlowView.cannot_pass`: where the region's body runs off its end.
END = "end"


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
class ExitRef:
    """One exit of a function (8.3 ``exits_of``) with the arms it sits in (none for a fall-off)."""

    exit: Exit
    arms: tuple[Arm, ...]


@dataclass(frozen=True, slots=True)
class BindingRef:
    """One binding of a scope (8.3 ``bindings_of``) and the places that read it."""

    binding: Binding
    reads: tuple[Span, ...]


class ViewError(ValueError):
    """A key the views cannot place: not of the corpus read, or of another scope than the call says."""


def read_pin(root: Path, distributions: Iterable[Mapping]) -> DefIndex:
    """The definition index a reader makes from a pin's tree at read time (spec 8.5): each distribution's packages
    under *root* (``root/<package>/...``), every ``.py`` file but the build's tests and left-out files
    (:func:`bamboo.codemap.core.calls.is_test_module`, :func:`~bamboo.codemap.core.calls.left_out`), each a
    :class:`Module` of its distribution's corpus -- the files and keys the build's own index (``Calls.index``) has.
    *distributions* as a dump's ``distributions`` gives them: ``{system, distribution, packages}``.  The source
    check of 8.5 (``source-mismatch``) is not made here."""
    modules: list[tuple[Module, ast.Module]] = []
    for one in distributions:
        corpus = Corpus(one["system"], one["distribution"])
        for package in one.get("packages") or []:
            base = root / package
            for path in sorted(base.rglob("*.py")):
                file = f"{package}/{path.relative_to(base).as_posix()}"
                if is_test_module(file) or left_out(file):
                    continue
                modules.append((Module(corpus, file), ast.parse(path.read_bytes(), filename=file)))
    return DefIndex(modules)


class FlowView:
    """The 8.3 views and 11.3's must_pass / cannot_pass over one :class:`DefIndex`'s trees."""

    def __init__(self, index: DefIndex) -> None:
        self.index = index
        self._module_of: dict[int, Module] = {}
        self._defs: dict[DefKey, ast.AST] = {}
        self._spans: dict[Module, dict[Span, ast.stmt]] = {}
        for module, tree in index.trees.items():
            attach_parents(tree)
            self._module_of[id(tree)] = module
            for node in ast.walk(tree):
                key = getattr(node, KEY_ATTRIBUTE, None)
                if isinstance(key, DefKey):
                    self._defs[key] = node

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

    # --- 2.3 --------------------------------------------------------------------------------------------------

    def path_conditions(self, site: SiteKey) -> list[Arm]:
        """The arms of the statement holding *site* (2.3), as :meth:`arms_of` gives them."""
        return self.arms_of(self.statement_of(site.span))

    def statement_of(self, span: Span) -> StmtKey:
        """The innermost statement holding *span*."""
        tree = self.index.trees.get(span.module)
        if tree is None:
            raise ViewError(f"no module {span.module.path!r} in the corpus read")
        best: Optional[ast.stmt] = None
        for node in ast.walk(tree):
            if isinstance(node, ast.stmt) and _holds(node, span):
                if best is None or _holds(best, span_of(span.module, node)):
                    best = node
        if best is None:
            raise ViewError(f"no statement holds {span.module.path}:{span.line}:{span.col}")
        return span_of(span.module, best)

    # --- 11.3: must_pass / cannot_pass ---------------------------------------------------------------------------

    def must_pass(
        self,
        through: Sequence[StmtKey],
        to: Union[StmtKey, Literal["end"]],
        *,
        region: Optional[Union[DefKey, StmtKey]] = None,
        start: Optional[StmtKey] = None,
        to_ran: bool = False,
    ) -> bool:
        """Whether every way from *start* to *to* within *region* passes a statement of *through* (11.3, v0.17 /
        v0.18): one statement, "passes it"; several, "passes one of them" (the paper test's ALL with an avoid set).
        False where no way reaches *to*.

        *region*: a def (by default the one holding *to*), or a loop's statement, one turn of it: from the turn's
        start to *to*, the back edge not taken; *to* in the loop's body, not its ``else``.  *start*: the region's
        start by default -- a def's parameters on entry, a loop's top of each pass.  A *start* given as a statement
        is not itself passed: reaching places a simple statement's write after it runs (a compound statement's at
        its header), so the ways start there.  *to* ``"end"``: where a def's body runs off its end (a def region only).
        *to_ran*: *to* itself counts as passed -- a statement of *through* that is *to* (a simple statement whole; a
        compound statement placed at its header, as reaching places it).  Exception edges as
        :func:`bamboo.codemap.core.reaching.reaching` reads them: a loop that may run zero times, a ``try`` body after
        a statement that may raise, are not "every way"."""
        scope, target, origin = self._placed(to, region, start)
        killers = [self._stmt(one) for one in through]
        if not self._reaches(scope, target, origin):
            return False
        if to_ran and target is not None and any(one is target for one in killers):
            return True
        return not self._reaches(scope, target, origin, killers)

    def cannot_pass(
        self,
        through: Sequence[StmtKey],
        to: Union[StmtKey, Literal["end"]],
        *,
        region: Optional[Union[DefKey, StmtKey]] = None,
        start: Optional[StmtKey] = None,
        to_ran: bool = False,
    ) -> bool:
        """Whether no way from *start* to *to* within *region* passes a statement of *through* (11.3): each is
        either not reached from *start*, or reaches *to* by no way (within one turn, for a loop region).  The
        parameters as :meth:`must_pass`; with *to_ran*, a statement of *through* that is *to* is passed where *to* is
        reached."""
        scope, target, origin = self._placed(to, region, start)
        if not self._reaches(scope, target, origin):
            return True
        loop = origin if isinstance(origin, _LOOPS) else None
        for one in through:
            node = self._stmt(one)
            if target is not None and node is target:
                if to_ran:
                    return False
                continue
            if not reaching(node, [origin]):
                continue
            if self._reaches(scope, target, node, [loop] if loop is not None else []):
                return False
        return True

    def _placed(
        self,
        to: Union[StmtKey, Literal["end"]],
        region: Optional[Union[DefKey, StmtKey]],
        start: Optional[StmtKey],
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
        if start is not None:
            origin: ast.AST = self._stmt(start)
        elif loop is not None:
            origin = loop
        elif isinstance(scope, _FUNCTIONS):
            origin = scope.args
        else:
            raise ViewError("a region with no start: name one")
        return scope, target, origin

    @staticmethod
    def _reaches(scope: ast.AST, target: Optional[ast.stmt], origin: ast.AST, killers: Sequence[ast.AST] = ()) -> bool:
        if target is None:
            return bool(reaching_end(scope, [origin], killers))
        return bool(reaching(target, [origin], killers))

    # --- 8.3 bindings_of, 11.3 uses_of ------------------------------------------------------------------------

    def bindings_of(self, scope: Scope) -> list[BindingRef]:
        """Each name the scope binds, by the statement binding it, with the reads each binding reaches (8.3).  A
        parameter's statement is its ``def``; a ``global`` or ``nonlocal`` name is bound elsewhere and has none
        here.  Reads in nested scopes are not followed (a closure's read is the enclosing view's question)."""
        node = self._scope_node(scope)
        by_name: dict[str, list[ast.AST]] = {}
        for site, name in _binders(node):
            sites = by_name.setdefault(name, [])
            if not any(site is one for one in sites):
                sites.append(site)
        reads: dict[tuple[int, str], list[Span]] = {}
        for load in _own_loads(node):
            written = by_name.get(load.id)
            if not written:
                continue
            for site in reaching(load, written):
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


# --- helpers ----------------------------------------------------------------------------------------------------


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


def _holds(node: ast.AST, span: Span) -> bool:
    start = (node.lineno, node.col_offset)  # type: ignore[attr-defined]
    end = (node.end_lineno or node.lineno, node.end_col_offset or 0)  # type: ignore[attr-defined]
    return start <= (span.line, span.col) and (span.end_line, span.end_col) <= end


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
    the name) for each binding of *scope*'s own code."""
    if isinstance(scope, _FUNCTIONS):
        args = scope.args
        for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
            if arg is not None:
                yield args, arg.arg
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
