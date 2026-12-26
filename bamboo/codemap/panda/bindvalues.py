"""What values a bind may have when its statement runs, read off the stores that may fill it (M9 stage 1a, design d5).

:class:`~bamboo.codemap.panda.bindfills.BindFills` says which expressions may stand under a bind.  Here each is read to
the constants it may be, by the text of its own function alone:

- a constant, a conditional expression of such, or a local whose every binding that reaches the read is one of these;
- the target of a ``for`` over a display of constants, or over a local that is one and is only read
  (:meth:`BindConstants._elements`);
- an entry, by constant keys, of what a call gives, where each def the call goes into is one ``return`` of a dict of
  constants (:meth:`BindConstants._entry`): ``JediTaskSpec.commandStatusMap()["kill"]["doing"]``.  By a key that is no
  constant it is every entry of that depth, and the list is left open; so it is where the call's dict was put in a local
  first, which may have been changed since.

A name read in the body of an ``if`` that asks it to differ from a constant is not that constant
(:meth:`BindConstants._ruled_out`): ``if status != "dummy": varMap[":status"] = status``.

Anything else -- a parameter, an attribute, a call -- leaves the list open, with the constants found.

A way to the run with no store under the key opens the list as well (``bindfills.HOLE``), but in two shapes:

- **the text names the bind only where the store was made** (:meth:`BindConstants._written_together`): the statement that
  writes the bind into the text stands in an arm, and every way to the run that takes that arm passes a store:

      if days:
          var_map[":days"] = 3
          sql += "AND d<:days "

- **another statement ran on the cursor in between** (:meth:`BindConstants._other_between`): the driver then refuses the
  run (the premise ``movers.MISSING_BIND_REFUSED``).  A cursor that runs the *same* text again keeps the bind's value
  from the run before, so a loop running one text alone stays open.  A call whose way down is not known counts as one
  that may run the text, and so does a ``with``, whose entry and exit are no written call; a property that runs a
  statement is not seen.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from typing import Any, Optional

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.calls import own_nodes
from bamboo.codemap.core.flowview import ArmsInconsistent, ViewError
from bamboo.codemap.core.keys import DefKey, SiteKey, Span, StmtKey
from bamboo.codemap.core.reaching import is_the_builtin
from bamboo.codemap.panda.bindfills import HOLE, BindFills, Fills
from bamboo.codemap.panda.movers import MISSING_BIND_REFUSED
from bamboo.codemap.panda.writes import BindValues, Write
from bamboo.codemap.sql.statement import Statement

_LOOPS = (ast.For, ast.AsyncFor, ast.While)
_FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
#: Builtins that read a sequence of constants and keep no hold on it.
_READERS = ("len", "max", "min", "print", "sorted", "str", "sum")
_KINDS = ((bool, "bool"), (int, "int"), (float, "float"), (str, "str"), (type(None), "none"))


@dataclass(frozen=True)
class Said:
    """The constants a bind may hold, *closed* where they are every one, and the assumed keys that rests on."""

    values: tuple[E.Constant, ...] = ()
    closed: bool = False
    premises: tuple[str, ...] = ()


@dataclass(frozen=True)
class Unsaid:
    """The constants the SetFroms gave a bind and its stores do not say; *closed* where the stores' list is whole."""

    path: str
    line: int
    bind: str
    values: tuple[E.Constant, ...]
    closed: bool


class BindConstants:
    """The answers over one fragment's :class:`BindFills`."""

    def __init__(self, fills: BindFills) -> None:
        self.fills = fills
        self.flow = fills.flow
        self._reads: dict[DefKey, dict[tuple[str, Span], list[Any]]] = {}
        self._quiet: dict[DefKey, bool] = {}

    def of(self, statement: Statement, bind: str) -> Said:
        """What *bind* (``:status``) may hold when *statement* runs."""
        if bind not in self.fills.binds_of(statement):
            return Said()
        found = self.fills.of(statement, bind)
        values: dict[E.Constant, None] = {}
        whole = bool(found.fills)
        for one in found.fills:
            whole = self._constants(one.value, values, frozenset()) and whole
        premises: tuple[str, ...] = ()
        if whole and found.why == (HOLE,):
            if not self._written_together(statement, bind, found):
                premises = (MISSING_BIND_REFUSED,)
                whole = self._other_between(statement)
        elif found.why:
            whole = False
        return Said(tuple(values), whole, premises if whole else ())

    # --- the constants an expression may be ---

    def _constants(self, value: Span, into: dict[E.Constant, None], seen: frozenset[Span]) -> bool:
        """Puts the constants the expression *value* may be *into*, and says whether they are every one."""
        node = self.flow._expr(value)
        constant = _constant(node)
        if constant is not None:
            into[constant] = None
            return True
        if isinstance(node, ast.IfExp):
            ways = [self._constants(self.flow._span(one), into, seen) for one in (node.body, node.orelse)]
            return all(ways)
        if isinstance(node, ast.Subscript):
            entries, every = self._entry(node)
            into.update(dict.fromkeys(entries))
            return every
        if not isinstance(node, ast.Name) or value in seen:
            return False
        bindings = self._bindings(node, value)
        said = [self.flow.value_of(one) for one in bindings]
        if any(not isinstance(held, Span) and held.kind == "augmented" for held in said):
            return False  # the bindings before a ``+=`` reach the read as well: each a part of the value, not one
        whole = bool(bindings)
        found: dict[E.Constant, None] = {}
        for one, held in zip(bindings, said, strict=True):
            if isinstance(held, Span):
                whole = self._constants(held, found, seen | {value}) and whole
                continue
            elements = self._elements(one) if held.kind != "parameter" else None
            found.update(dict.fromkeys(elements or ()))
            whole = whole and elements is not None
        out = self._ruled_out(node) if found else []
        into.update(dict.fromkeys(one for one in found if all(one.value != other.value for other in out)))
        return whole

    def _ruled_out(self, name: ast.Name) -> list[E.Constant]:
        """The constants *name* is not where it is read: it stands in the body of an ``if`` that asks no more than
        ``name != constant``, and nothing in that body binds it."""
        found: list[E.Constant] = []
        below: ast.AST = name
        up: Any = getattr(name, "parent", None)
        while up is not None and not isinstance(up, (*_FUNCS, ast.ClassDef)):
            if isinstance(up, ast.If) and any(one is below for one in up.body):
                other = _differs_from(up.test, name.id)
                if other is not None and not self._binds(up, name.id):
                    found.append(other)
            below, up = up, getattr(up, "parent", None)
        return found

    def _binds(self, block: ast.AST, name: str) -> bool:
        """Whether a statement in *block* binds its function's *name*."""
        def_ = self.flow.function_of(self.flow._span(block))
        inside = {id(one) for one in ast.walk(block)}
        return def_ is None or any(ref.binding.name == name and id(self.flow._stmt(ref.binding.stmt)) in inside
                                   for ref in self.flow.bindings_of(def_))  # fmt: skip

    def _entry(self, node: ast.Subscript) -> tuple[list[E.Constant], bool]:
        """The constants *node* reads out of what a call gives, and whether they are every one: each def the call goes
        into is one ``return`` of a dict written there, new at every call.

        By constant keys, off the call itself, it is one for each def.  A key that is no constant may be any of its
        depth, and a dict held in a local may have been changed since: those lists are left open."""
        keys: list[Optional[E.Constant]] = []
        call: ast.expr = node
        while isinstance(call, ast.Subscript):
            keys.insert(0, _constant(call.slice))
            call = call.value
        sure = None not in keys
        if isinstance(call, ast.Name):
            held = [self.flow.value_of(one) for one in self._bindings(call, self.flow._span(call))]
            if len(held) != 1 or not isinstance(held[0], Span):
                return [], False
            call, sure = self.flow._expr(held[0]), False
        site = self.fills.site_at(self.flow._span(call)) if isinstance(call, ast.Call) else None
        below = self._below(site)
        if site is None or not below or not all(one.targets for one in site.outcomes):
            return [], False
        found = [_looked_up(_only_return(self.flow.node_of(one)), keys) for one in below]
        return [value for one in found for value in one], sure and all(found)

    def _bindings(self, node: ast.Name, at: Span) -> list[Any]:
        """The bindings of the name *node* that reach it; none where the name is not its function's own alone."""
        def_ = self.flow.function_of(self.flow.statement_of(at))
        if def_ is None or node.id in self.flow._nonlocal_names(self.flow.node_of(def_)):
            return []
        if def_ not in self._reads:
            held: dict[tuple[str, Span], list[Any]] = {}
            for ref in self.flow.bindings_of(def_):
                for read in ref.reads:
                    held.setdefault((ref.binding.name, read), []).append(ref.binding)
            self._reads[def_] = held
        return self._reads[def_].get((node.id, at), [])

    def _elements(self, binding: Any) -> Optional[list[E.Constant]]:
        """The constants the ``for`` that binds a name gives it, one a turn: it goes over a display of constants, or a
        local that is one by every binding and that its function only reads."""
        loop = self.flow._binder(binding.stmt)
        if not isinstance(loop, (ast.For, ast.AsyncFor)) or not isinstance(loop.target, ast.Name):
            return None
        displays = [loop.iter]
        if isinstance(loop.iter, ast.Name):
            held = [self.flow.value_of(one) for one in self._bindings(loop.iter, self.flow._span(loop.iter))]
            displays = [self.flow._expr(one) for one in held if isinstance(one, Span)]
            if not held or len(displays) < len(held) or not self._only_read(loop.iter):
                return None
        found: list[E.Constant] = []
        for display in displays:
            if not isinstance(display, (ast.List, ast.Tuple, ast.Set)):
                return None
            for element in display.elts:
                constant = _constant(element)
                if constant is None:
                    return None
                found.append(constant)
        return found

    def _only_read(self, name: ast.Name) -> bool:
        """Whether every use of *name* in its function, and in the scopes inside, reads the list and lets it out
        nowhere."""
        def_ = self.flow.function_of(self.flow.statement_of(self.flow._span(name)))
        return def_ is not None and all(
            _reads_only(one) for one in ast.walk(self.flow.node_of(def_))
            if isinstance(one, ast.Name) and one.id == name.id and isinstance(one.ctx, ast.Load))  # fmt: skip

    # --- a way to the run with no store of the key ---

    def _hole(self, statement: Statement, found: Fills) -> tuple[ast.Call, StmtKey, list[StmtKey], list[StmtKey]]:
        """The run's call and statement, the stores of the key alone, and the dicts a way with none of them begins
        at."""
        site = statement.key.site.span
        call, at = self.flow._expr(site), self.flow.statement_of(site)
        assert isinstance(call, ast.Call) and isinstance(call.args[1], ast.Name)
        plain = list(dict.fromkeys(one.at for one in found.fills if one.key is None))
        return call, at, plain, self.fills.holes(call.args[1], at, plain)

    def _written_together(self, statement: Statement, bind: str, found: Fills) -> bool:
        """Whether the text names *bind* only on ways that put a value under it: from each dict with a hole, in one
        turn of the loops around it, the text is begun anew, and every way through the arms of the statement that
        writes the bind into the text -- as the def's own flags allow -- passes a store.

        The text is one local, set and added to (``sql = ..``, ``sql += ..``), and no other statement that adds to it
        writes the bind."""
        call, at, plain, holes = self._hole(statement, found)
        text = _leftmost(call.args[0])
        if text is None:
            return False
        name, rest = text
        def_ = self.flow.function_of(at)
        if def_ is None or name.id in self.flow._nonlocal_names(self.flow.node_of(def_)) or any(
                isinstance(one, ast.Global) and name.id in one.names for one in own_nodes(self.flow.node_of(def_))):  # fmt: skip
            return False
        writes = [one for one in own_nodes(self.flow.node_of(def_))
                  if isinstance(one, ast.Name) and one.id == name.id and not isinstance(one.ctx, ast.Load)]  # fmt: skip
        sets: list[Any] = []
        adds: list[Any] = []
        for one in writes:
            up: Any = getattr(one, "parent", None)
            if isinstance(up, ast.Assign) and up.targets == [one] and not _names(up.value, name.id):
                sets.append(up)
            elif isinstance(up, ast.AugAssign) and up.target is one and isinstance(up.op, ast.Add):
                adds.append(up)
            else:
                return False
        named = re.compile(re.escape(bind) + r"(?!\w)", re.IGNORECASE)
        says = [one for one in (*sets, *adds) if any(named.search(text) for text in _texts(one.value))]
        if not says or not all(self._adds_no_bind(one, bind, named) for one in rest):
            return False
        if any(not _plain_text(one.value) or _begins(one.value, bind) for one in (*sets, *adds) if one not in says):
            return False  # what fills it, or what comes next, may name the bind
        begun = [self.flow._span(one) for one in sets]
        around = _loops(self.flow._stmt(at))
        for hole in holes:
            if hole == at or _loops(self.flow._stmt(hole)) != around:
                return False
            if not self.flow.must_pass(begun, at, start=hole):
                return False
            for write in says:
                if _loops(write) != around:
                    return False
                arms = [arm.key for arm in self.flow.arms_of(self.flow._span(write))]
                try:
                    if not self.flow.must_pass(plain, at, start=hole, taken=arms, flags=True):
                        return False
                except (ArmsInconsistent, ViewError):
                    return False
        return True

    def _adds_no_bind(self, part: ast.expr, bind: str, named: re.Pattern[str]) -> bool:
        """Whether *part*, added to the text in the call, is a text of constants, or a local that is one by every
        binding (``comment``), and does not name *bind*."""
        values: dict[E.Constant, None] = {}
        if not self._constants(self.flow._span(part), values, frozenset()):
            return False
        return all(isinstance(one.value, str) and not named.search(one.value) and not _part_of(one.value, bind)
                   for one in values)  # fmt: skip

    def _other_between(self, statement: Statement) -> bool:
        """Whether, on every way to the run, the last run of its cursor is of another text: from the def's entry, from
        the run itself, and from every call that may run a statement unseen."""
        site = statement.key.site.span
        call, at = self.flow._expr(site), self.flow.statement_of(site)
        def_ = self.flow.function_of(at)
        cursor = _cursor(call)
        if def_ is None or cursor is None:
            return False
        node = self.flow.node_of(def_)
        others: list[StmtKey] = []
        unseen: list[StmtKey] = []
        withs: list[ast.AST] = []
        for one in own_nodes(node):
            if isinstance(one, ast.Call) and one is not call:
                stmt = self.flow.statement_of(self.flow._span(one))
                if self._runs_other(one, cursor, statement):
                    others.append(stmt)
                elif not self._runs_nothing(one, cursor):
                    unseen.append(stmt)
            elif isinstance(one, (ast.Attribute, ast.Name)) and not isinstance(one.ctx, ast.Load) and (
                    ast.unparse(one) in _prefixes(cursor)):  # fmt: skip
                return False  # another cursor under the name
            elif isinstance(one, (ast.With, ast.AsyncWith)):
                withs.append(one)
        if not others or at in unseen or not self.flow.must_pass(others, at):
            return False
        if _loops(self.flow._stmt(at)) and not self.flow.must_pass(others, at, start=at):
            return False
        return all(self.flow.cannot_pass([one], at) or self.flow.must_pass(others, at, start=one)
                   for one in dict.fromkeys(unseen)) and all(
                   self._passed_after(one, others, at) for one in withs)  # fmt: skip

    def _passed_after(self, block: ast.AST, others: list[StmtKey], at: StmtKey) -> bool:
        """Whether every way from the ``with`` *block* to *at* passes one of *others* past what the block runs unseen:
        its entry where *at* stands in it, else its exit, which comes after what is written in it."""
        start = self.flow._span(block)
        if self.flow.cannot_pass([start], at):
            return True
        inside = {id(one) for one in ast.walk(block)}
        if id(self.flow._stmt(at)) not in inside:
            others = [one for one in others if id(self.flow._stmt(one)) not in inside]
        return bool(others) and self.flow.must_pass(others, at, start=start)

    def _runs_other(self, call: ast.Call, cursor: str, statement: Statement) -> bool:
        """Whether *call* surely runs, on *cursor*, statements none of which is *statement*'s text."""
        site = SiteKey(self.flow._span(call), "call")
        up = getattr(call, "parent", None)
        texts = self.fills.statements_at(site)
        return (_cursor(call) == cursor and isinstance(up, (ast.Expr, ast.Assign)) and up.value is call
                and site in self.fills.whole_runs and bool(texts)
                and all(one.text != statement.text for one in texts))  # fmt: skip

    def _runs_nothing(self, call: ast.Call, cursor: str) -> bool:
        """Whether *call* surely runs no statement: a method of the cursor that is no run, or a call each way of which
        ends outside the corpus or in a def that calls only such."""
        func = call.func
        if isinstance(func, ast.Attribute) and ast.unparse(func.value) == cursor:
            return func.attr.startswith("fetch")
        below = self._below(self.fills.site_at(self.flow._span(call)))
        return below is not None and all(map(self._def_quiet, below))

    def _below(self, site: Any) -> Optional[list[DefKey]]:
        """The defs the call at *site* goes into; None where it is a run, or a way of it is not known."""
        if site is None or self.fills.statements_at(site.site) or not site.outcomes:
            return None
        if any(one.open is not None for one in site.outcomes):
            return None
        return [target.def_ for one in site.outcomes for target in one.targets]

    def _def_quiet(self, def_: DefKey) -> bool:
        """Whether nothing *def_* calls, however far down, runs a statement or is not known."""
        if def_ not in self._quiet:
            seen, left = {def_}, [def_]
            quiet = True
            while left and quiet:
                for site in self.fills.sites.calls_from(left.pop()):
                    below = self._below(site)
                    if below is None:
                        quiet = False
                        break
                    new = set(below) - seen
                    seen |= new
                    left.extend(new)
            self._quiet[def_] = quiet
        return self._quiet[def_]


def with_fill_values(writes: Iterable[Write], read: BindConstants
                     ) -> tuple[list[Write], dict[str, int], list[Unsaid]]:  # fmt: skip
    """*writes* with each SQL Write's bind values as the stores into its run's dict say them (*by* "fills"), and
    nothing else: what the SetFroms said (sqlwrites.with_bind_values) is no part of the record.

    Also the counts, and each value the SetFroms gave that the stores do not say, for the build's log.  In an open list
    that is a value the Write is no longer known to write, never one ruled out.  Where the stores' own list is whole one
    of the two is wrong."""
    counts: Counter[str] = Counter()
    unsaid: dict[Unsaid, None] = {}
    out: list[Write] = []
    for one in writes:
        bind = one.value.bind
        statement = read.fills.statement(one.statement) if one.statement is not None and bind else None
        if statement is None or bind is None:
            counts["binds of a statement not held"] += bind is not None
            out.append(one)
            continue
        said, before = read.of(statement, bind), one.value.bind_values
        left = tuple(value for value in (before.values if before is not None else ()) if value not in said.values)
        if left:
            span = statement.key.site.span
            unsaid[Unsaid(span.module.path, span.line, bind, left, said.closed)] = None
        counts["closed" if said.closed else "open"] += 1
        counts["open with a value of the SetFroms not said"] += bool(left) and not said.closed
        counts["values of the SetFroms not said"] += len(left)
        out.append(replace(one, value=replace(one.value, bind_values=BindValues(
            said.values, said.closed, "fills", (), said.premises))))  # fmt: skip
    return out, dict(sorted(counts.items())), sorted(unsaid, key=lambda one: (one.path, one.line, one.bind))


def _constant(node: ast.AST) -> Optional[E.Constant]:
    """*node* as a constant of the five types, a number's sign included."""
    try:
        value = ast.literal_eval(node) if isinstance(node, (ast.Constant, ast.UnaryOp)) else ...
    except ValueError:
        return None
    kind = next((name for type_, name in _KINDS if isinstance(value, type_)), None)
    return E.Constant(value, kind) if kind is not None else None


def _only_return(node: ast.AST) -> Optional[ast.expr]:
    """What the def *node* gives where its body is one ``return`` after its docstring, and nothing wraps it but
    ``classmethod`` or ``staticmethod``."""
    if not isinstance(node, ast.FunctionDef) or any(
            not isinstance(one, ast.Name) or one.id not in ("classmethod", "staticmethod")
            or not is_the_builtin(one, one.id) for one in node.decorator_list):  # fmt: skip
        return None
    body = node.body[1:] if ast.get_docstring(node, clean=False) is not None else node.body
    return body[0].value if len(body) == 1 and isinstance(body[0], ast.Return) else None


def _looked_up(node: Optional[ast.expr], keys: list[Optional[E.Constant]]) -> list[E.Constant]:
    """The constants under *keys* in the dict display *node*, each of whose keys is a constant; None is any key."""
    if not keys:
        constant = _constant(node) if node is not None else None
        return [constant] if constant is not None else []
    if not isinstance(node, ast.Dict):
        return []
    said = [_constant(one) if one is not None else None for one in node.keys]
    if None in said:
        return []
    last = dict(zip(said, node.values, strict=True))  # the last of a key written twice is the one it has
    values = last.values() if keys[0] is None else [last[keys[0]]] if keys[0] in last else []
    return [found for value in values for found in _looked_up(value, keys[1:])]


def _differs_from(test: ast.expr, name: str) -> Optional[E.Constant]:
    """The constant that *test* asks *name* to differ from, where it asks no more."""
    if (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.NotEq)
            and isinstance(test.left, ast.Name) and test.left.id == name):  # fmt: skip
        return _constant(test.comparators[0])
    return None


def _reads_only(name: ast.Name) -> bool:
    up: Any = getattr(name, "parent", None)
    if isinstance(up, ast.Subscript):
        return up.value is name and isinstance(up.ctx, ast.Load)
    if isinstance(up, ast.Call):
        return isinstance(up.func, ast.Name) and up.func.id in _READERS and is_the_builtin(up.func, up.func.id)
    return isinstance(up, (ast.Compare, ast.FormattedValue)) or (
        isinstance(up, (ast.For, ast.AsyncFor, ast.comprehension)) and up.iter is name)


def _leftmost(node: ast.expr) -> Optional[tuple[ast.Name, list[ast.expr]]]:
    """The local a run's text begins with, and what is added to it in the call (``sql + comment``)."""
    rest: list[ast.expr] = []
    while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        rest.append(node.right)
        node = node.left
    return (node, rest) if isinstance(node, ast.Name) else None


def _names(node: ast.AST, name: str) -> bool:
    return any(isinstance(one, ast.Name) and one.id == name for one in ast.walk(node))


def _texts(node: ast.AST) -> Iterator[str]:
    return (one.value for one in ast.walk(node) if isinstance(one, ast.Constant) and isinstance(one.value, str))


def _plain_text(node: ast.AST) -> bool:
    """Whether *node* is a text of constants and of attributes read off a module's name (a schema's)."""
    if isinstance(node, ast.JoinedStr):
        return all(isinstance(one.value, ast.Attribute) and _plain_text(one.value)
                   if isinstance(one, ast.FormattedValue) else _plain_text(one) for one in node.values)  # fmt: skip
    if isinstance(node, ast.BinOp):
        return isinstance(node.op, ast.Add) and _plain_text(node.left) and _plain_text(node.right)
    if isinstance(node, ast.Attribute):
        return isinstance(node.value, ast.Name) and node.attr.startswith("schema")
    return isinstance(node, ast.Constant)


def _part_of(text: str, bind: str) -> bool:
    """Whether *text* ends in the beginning of *bind* (``x=:`` or ``x=:sta``), which what is added next may end."""
    tail = re.search(r":\w*$", text)
    return tail is not None and tail[0].lower() != bind.lower() and bind.lower().startswith(tail[0].lower())


def _begins(node: ast.AST, bind: str) -> bool:
    return any(_part_of(text, bind) for text in _texts(node))


def _loops(node: Optional[ast.AST]) -> list[ast.AST]:
    """The loops of its function that *node* stands in the body of, inner to outer."""
    found: list[ast.AST] = []
    while node is not None and not isinstance(node, _FUNCS):
        node = getattr(node, "parent", None)
        if isinstance(node, _LOOPS):
            found.append(node)
    return found


def _cursor(call: ast.AST) -> Optional[str]:
    """The cursor a run is a call of, as written: ``self.cur``."""
    func = call.func if isinstance(call, ast.Call) else None
    if not isinstance(func, ast.Attribute) or func.attr != "execute":
        return None
    said = ast.unparse(func.value)
    return said if re.fullmatch(r"\w+(\.\w+)*", said) else None


def _prefixes(said: str) -> set[str]:
    """*said* and the names it is read off: ``self.cur`` and ``self``."""
    parts = said.split(".")
    return {".".join(parts[: one + 1]) for one in range(len(parts))}
