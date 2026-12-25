"""Which writes can be what a statement reads: reaching definitions, one variable at a time.

The question every reader of a local asks -- the walk explaining a name, the
SQL slice asking which bind a run takes, the crossing asking whether the rows
that arrived are still in the name a call takes -- is the same one: of these
writes, which can still be what this statement reads?  It is answered here by
following the function's structure, the way it runs.

**Why structure and not a comparison of two writes.**  The rule this replaces
cancelled a write when a later one sat between it and the read, under no loop
the read was outside of and under no condition the read was not under.  Each
clause was a correct observation and the sum was wrong in both directions.
Over every read of a name with two or more writes in the corpus:

* It kept writes that cannot be read.  The loop's way round was invisible to
  it -- a write at the foot of a body reaching the head with the overwrite at
  the head in between -- and so were branches that cover the read between
  them (``if``/``else`` both assigning, an ``elif`` chain ending in
  ``return``).  24,898 and 344 (read, write) pairs, and noise in one walk in
  five.
* It dropped writes that can be.  ``retVal = False; try: ...; retVal = True;
  except: return retVal`` answered ``True`` on the path where the ``try``
  failed; ``match`` cases cancelled one another; a test spelt the same as an
  earlier one, on a name rebound in between, was read as the same condition
  (``JobSplitter.doSplit``'s ``maxSize``, ``getOriginalConsumers`` deciding
  which table to read).  50 pairs, wrong answers in 183 walks.

**What it gives up.**  The flow is path-insensitive: every branch both ways,
every loop any number of times, including none.  The old rule knew that two
``if taskSpec.useHS06():`` on an unchanged ``taskSpec`` take the same arm, and
this does not -- 31 pairs where a value is offered that only an impossible
path delivers.  That is the safe side: a value offered in excess is one a
later step can rule out, and a value dropped is one nothing brings back.  The
loop that runs no times is real Python (``i = -1; for i in items: ...; use(i)``)
and stays -- except a ``for`` over a list or tuple literal with an element and
no ``*``, which runs at least once: ``reserve_old_attributes`` resets each of
nine names it spells, and the way past the loop with none reset is not one.
And a ``for`` over ``range(1)``, or ``range(n)`` with ``n`` a name its scope
binds only to the literal ``1``, runs exactly once, with no way round:
``updateJobStatus``'s ``nTry = 1; for iTry in range(nTry):`` tries once, and
the bind map its corrupted-files arm fills is not read by a next try's write.
:func:`pathcond.can_reach` still filters the answer by the conditions on the
write and the read, as before.

**One variable at a time, and the caller says what it is.**  The writes are
handed in, not found: a name's assignments, a map's key, the names a row
arrived in.  So a statement either is one of them or is not, and the state is
which of them can be live -- a set of bits.  Two conventions carry over from
the old rule because they are about the reader, not the flow:

* ``x += y`` keeps what was there (it gens and kills nothing).
  :func:`pathcond.assigned_expressions` returns the right-hand side alone, so
  the walk can only reconstruct ``x`` as "the earlier writes, and this"; read
  as an overwrite, ``copyArchive.py``'s holding limit came out as sixty
  minutes and two SQL strings built with ``+=`` lost their ``SELECT``.
  ``x = f(x)`` does overwrite: once it has run, it is the whole answer.
  Handed in as a killer, a ``+=`` kills like any killer: a reader asking
  where a literal goes as itself (:func:`pathcond.replacements`) knows that
  past a ``+=`` it surely meets, the name holds another value.
* *rereads* are writes the caller knows keep what was there and a statement
  cannot show -- ``keyList.add(tmpKey)``, ``varMap[":diag"] = trunc(varMap[":diag"])``.

**Exceptions.**  The state at the entry of every statement that can raise
flows to the handlers of the ``try`` around it, and on outwards unless one
catches everything.  ``try: nRanges = int(nRanges) / except: nRanges = 8``
is two answers, not "always eight".  ``finally`` runs on every way out --
normal, raised, returned, broken -- and each continues where it was going.
``except ... as e`` unbinds ``e`` at the handler's end, as Python does.

A ``with`` whose manager may swallow what its body raises -- ``contextlib.suppress``
with an argument, resolved by the module's imports (:func:`swallowing_item`) --
is read as ``try: body except: pass``: every raise in its body (and in the
``__enter__`` of an item after the suppress) also goes on past the ``with``.
A manager from outside the corpus is read as not swallowing (a premise); a
corpus manager that may swallow is watched instead: the build lists each
(:func:`bamboo.codemap.panda.flow.swallowing_managers`), and the
``with-exits-are-read`` gate fails on one.

Not modelled: a call that never returns, a generator's suspension,
``global``/``nonlocal``.
"""

from __future__ import annotations

import ast
from collections import OrderedDict
from functools import cmp_to_key
from typing import Any, Collection, Iterable, Iterator, Optional, Sequence, TypeVar

from bamboo.codemap.core import callfacts
from bamboo.codemap.core.astwalk import walk

_Node = TypeVar("_Node", bound=ast.AST)

#: The nodes whose body is a scope of its own.
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)

#: Expression nodes that cannot raise on their own.
_SAFE = (
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Del,
    ast.List,
    ast.Tuple,
    ast.Set,
    ast.Dict,
    ast.expr_context,
    ast.Starred,
)

#: Statements that can raise whatever they hold.
_RAISING = (ast.Raise, ast.Assert, ast.Delete, ast.Import, ast.ImportFrom)

_CATCH_ALL = callfacts.CATCH_ALL

#: How many site sets a scope keeps flows for.
_KEPT = 32


def reaching(
    target: ast.AST,
    sites: Sequence[ast.AST],
    killers: Sequence[ast.AST] = (),
    rereads: Sequence[ast.AST] = (),
    *,
    entered: Sequence[ast.AST] = (),
    once: Sequence[ast.AST] = (),
    raised: Optional[Sequence[ast.ExceptHandler]] = None,
    passing: Sequence[ast.stmt] = (),
    taken: Sequence[tuple[ast.AST, str, int]] = (),
) -> list[ast.AST]:
    """Of *sites*, the writes that can be what *target* reads, in the order given.

    *sites* and *killers* are writes to one variable: statements, or the
    ``ExceptHandler`` for ``except ... as``.  A killer overwrites like any
    other write and is never an answer -- the walk passes the writes outside
    the stretch it owns that way, since they still ran.  *rereads* add to the
    variable and kill nothing, as ``x += y`` does.

    Where a site writes is decided by what it is: a ``for`` at the top of
    each pass, a ``with``, a ``try`` or a handler on entering its body, a ``while`` or
    ``if`` holding ``:=`` at its test, a ``match`` on entering a case, any
    other statement once it has run -- and the function's parameter list
    (its ``args``) on entry, where the call hands the parameters their
    values.  So a parameter rebound on some paths only comes back beside
    the rebinding: ``if days is None: days = 3`` leaves both.  A ``:=``
    handed in as itself, the expression :func:`pathcond.bindings` names,
    writes where Python evaluates it (:meth:`_Flow._outcomes`), and comes
    back as itself; one that may go unevaluated (``p and (x := e)``) leaves
    beside it what was there, but where the test's outcome says it ran: in
    the body of ``if p and (x := e):``.

    The scope is the one *target* is in.  A write inside a nested function is
    to another variable and reaches nothing here.  If no write is in this
    scope, the name is one an enclosing scope binds, read whenever this one
    runs, and every enclosing write comes back.

    Two readers of where control goes rather than what a statement wrote
    (:mod:`bamboo.codemap.panda.flow`) hand two more.  *entered* are writes
    among *sites* and *killers* that happen as their statement is entered:
    before it can raise, and a loop's before its first pass.  *once* are
    loops a run went round exactly once, read as a ``for`` over ``range(1)``
    is.

    *raised* is a third: the handlers a run's marks show it entered.  Handed
    them, a statement raises by where it is, not by what it holds -- any
    statement of a ``try`` body holding one of them, unless a catch-all
    handler not among them is met first (:func:`catching_try`) -- and only
    those handlers are entered; a raise out of the scope is not read.  None
    reads every expression but a literal, a name or a display of them as
    able to raise (:func:`may_raise`).

    *passing* are a fourth, for a reader asking where a run would have gone had it not left: ``return``,
    ``raise``, ``continue`` and ``break`` statements read as a ``pass`` -- the run goes on to the next statement,
    raising nothing (:func:`bamboo.codemap.panda.flow.kept_from`).

    *taken* are the arms a reader says the run took (spec 11.3's ``values_along``): ``(compound statement, part,
    index)`` as an ``ArmKey`` names them -- an ``if``'s ``body`` or ``orelse``, a loop's ``body`` (it ran at least once)
    or ``orelse`` (it ended with no ``break``), a ``try``'s n-th ``handler`` (its body raised into that one) or
    ``orelse`` (it raised nothing), a ``match``'s n-th ``case``.  The other ways of those statements are not walked.
    """
    return reaching_each(
        [target], sites, killers, rereads, entered=entered, once=once, raised=raised, passing=passing, taken=taken
    )[0]


def reaching_each(
    targets: Sequence[ast.AST],
    sites: Sequence[ast.AST],
    killers: Sequence[ast.AST] = (),
    rereads: Sequence[ast.AST] = (),
    *,
    entered: Sequence[ast.AST] = (),
    once: Sequence[ast.AST] = (),
    raised: Optional[Sequence[ast.ExceptHandler]] = None,
    passing: Sequence[ast.stmt] = (),
    taken: Sequence[tuple[ast.AST, str, int]] = (),
) -> list[list[ast.AST]]:
    """:func:`reaching` for each of *targets*, the writes read once per scope: what a reader asking of many
    statements with the same writes asks."""
    found: list[list[ast.AST]] = []
    read: dict[int, Optional[tuple[_Flow, dict[int, int]]]] = {}
    for target in targets:
        scope = _scope_of(target)
        if scope is None:
            found.append(list(sites))
            continue
        statement = (
            target
            if isinstance(target, (ast.stmt, ast.ExceptHandler))
            else _statement_of(target)
        )
        if statement is None:
            found.append(list(sites))
            continue
        if id(scope) not in read:
            read[id(scope)] = _writes(scope, sites, killers, rereads, entered, once, raised, passing, taken)
        held = read[id(scope)]
        if held is None:
            found.append([site for site in sites if _encloses(_scope_of(site), scope)])
            continue
        flow, bits = held
        state = flow.entry.get(id(statement))
        found.append(
            [site for site in sites if state and state & bits.get(id(site), 0)]
        )
    return found


def walked(
    scope: ast.AST, statements: Sequence[ast.AST], taken: Sequence[tuple[ast.AST, str, int]] = ()
) -> list[bool]:
    """Whether a run of *scope* taking the arms *taken* (:func:`reaching`'s) can come to each of *statements*: what a
    reader asks to tell an arm set no way takes (spec 11.3's ``values_along``, rule 4, ``arms-inconsistent``)."""
    flow = _Flow(scope, {}, 0, taken=frozenset((id(node), part, index) for node, part, index in taken))
    return [id(one) in flow.entry for one in statements]


def reaching_from(start: ast.AST, target: ast.AST, sites: Sequence[ast.AST]) -> list[ast.AST]:
    """Of *sites*, the writes that can be what *target* reads on a way from the statement *start* within one turn of
    each loop holding both -- *start* first where such a way runs none of them: :func:`reaching` with *start* read as
    a write too, kept where *start* reaches it with the loops' heads ending the turn.  A count read after the run it
    counts (:func:`bamboo.codemap.panda.rowcounts.tests_from`); a value an arm binds, read at a test after it."""
    held = {id(one) for one in _turning(target)}
    loops = [one for one in _turning(start) if id(one) in held]
    found: list[ast.AST] = []
    for site in reaching(target, [start, *sites], loops):
        if site is start:
            if not any(one is start for one in found):
                found.insert(0, start)
        elif reaching(bound_at(site), [start], loops, entered=[start]):
            found.append(site)
    return found


def bound_at(site: ast.AST) -> ast.AST:
    """Where a reader asks whether control comes to the binding *site*: a ``for``'s target is bound at the head of each
    turn, so at its body's first statement, and not where its iterable is read, once; any other site is its own place.
    :func:`reaching` takes a ``for`` as a target for what it reads: asked from inside its body, nothing reaches it."""
    return site.body[0] if isinstance(site, (ast.For, ast.AsyncFor)) else site


def _turning(node: ast.AST) -> Iterator[ast.AST]:
    """The loops around *node*, inside out, but those in whose ``else`` it stands: the ``else`` runs past the last
    turn.  A ``while``'s test and a ``for``'s target and iterable count as in the loop."""
    child = node
    for up in _ancestors(node):
        if isinstance(up, (ast.For, ast.AsyncFor, ast.While)) and not any(one is child for one in up.orelse):
            yield up
        child = up


def _ancestors(node: ast.AST) -> Iterator[ast.AST]:
    current = getattr(node, "parent", None)
    while current is not None:
        yield current
        current = getattr(current, "parent", None)


_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
#: By the id of each node from a ``:=`` up to its place (:func:`_evaluated_at`): when the last ``:=`` in it runs, among
#: them all, and the bits of those in it.
_Held = dict[int, tuple[int, int]]


def skips(parent: ast.AST, child: ast.AST) -> bool:
    """Whether *parent*, an expression or a statement, may be evaluated without *child*, a direct child of it: a later
    operand of an ``and`` / ``or``, a branch of a conditional expression, a part of a comprehension (Python allows no
    ``:=`` in an iterable of one), a lambda's body, a comparison past its second operand, an ``assert``'s message, a
    case's guard."""
    if isinstance(parent, ast.BoolOp):
        return child is not parent.values[0]
    if isinstance(parent, ast.IfExp):
        return child is not parent.test
    if isinstance(parent, ast.Compare):
        return any(child is one for one in parent.comparators[1:])
    if isinstance(parent, ast.Assert):
        return child is parent.msg
    if isinstance(parent, ast.Lambda):
        return child is parent.body
    return isinstance(parent, (*_COMPREHENSIONS, ast.match_case))


def _evaluated_at(node: ast.NamedExpr) -> ast.AST:
    """The expression or statement :class:`_Flow` evaluates that holds *node*: the test of an ``if``, a ``while`` or an
    ``assert`` and its message, a ``for``'s iterable, a ``match``'s subject, a case's guard, what a handler catches;
    else its statement."""
    child: ast.AST = node
    while not isinstance(child, ast.stmt):
        parent = getattr(child, "parent", None)
        if parent is None or any(child is part for part in _parts(parent)):
            return child
        child = parent
    return child


def _held_by(walruses: Iterable[ast.NamedExpr], bits: dict[int, int]) -> _Held:
    found: _Held = {}
    for at, node in enumerate(in_evaluation_order({id(one): one for one in walruses}.values())):
        place = _evaluated_at(node)
        current: ast.AST = node
        while True:
            found[id(current)] = at, found.get(id(current), (0, 0))[1] | bits[id(node)]
            if current is place:
                break
            current = current.parent  # type: ignore[attr-defined]
    return found


def in_evaluation_order(nodes: Iterable[_Node]) -> list[_Node]:
    """*nodes*, expressions, those of one statement as Python evaluates them: in source order (a node when it is done,
    after what it holds), but for a conditional expression's test, an assignment's value and a comprehension's
    generators, each before the rest, and a call's keywords after its other arguments."""
    return sorted(nodes, key=cmp_to_key(_first_of))


def _first_of(one: ast.AST, other: ast.AST) -> int:
    ours, theirs = _within_statement(one), _within_statement(other)
    held = {id(node): at for at, node in enumerate(theirs)}
    at = next((index for index, node in enumerate(ours) if id(node) in held), None)
    if at:  # the lowest node holding both, and its child toward each; 0 or none: one holds the other, or no such node
        common, first = ours[at], ours[at - 1]
        if held[id(common)]:
            ranks = (_rank(common, first), _rank(common, theirs[held[id(common)] - 1]))
            if ranks[0] != ranks[1]:
                return -1 if ranks[0] < ranks[1] else 1
    ours_at, theirs_at = _done_at(one), _done_at(other)
    return (ours_at > theirs_at) - (ours_at < theirs_at)


def _done_at(node: Any) -> tuple[int, int, int, int]:
    """Where *node* ends in the source, and of two that end there the inner first."""
    return node.end_lineno or 0, node.end_col_offset or 0, -node.lineno, -node.col_offset


def _within_statement(node: ast.AST) -> list[ast.AST]:
    """*node* and what holds it, up to its statement."""
    found: list[ast.AST] = []
    current: Optional[ast.AST] = node
    while current is not None:
        found.append(current)
        current = None if isinstance(current, ast.stmt) else getattr(current, "parent", None)
    return found


def _rank(holder: ast.AST, child: ast.AST) -> int:
    """When *holder* evaluates its direct child *child*, where that is not the order they are written in."""
    if isinstance(child, ast.keyword):
        return 1
    if isinstance(holder, ast.IfExp):
        return int(child is not holder.test)
    if isinstance(holder, (ast.Assign, ast.AnnAssign)):
        return int(child is not holder.value)
    if isinstance(holder, ast.DictComp):
        return 1 if child is holder.key else 2 if child is holder.value else 0
    if isinstance(holder, _COMPREHENSIONS):
        return int(child is holder.elt)  # type: ignore[union-attr]
    return 0


#: The flows :func:`_writes` read last, by what it was asked: readers ask one scope with the same writes again and
#: again (a build asks some 1.3 million times for some 90 thousand flows).  Keyed by the nodes themselves, so a
#: node's id is never taken for another's, and bounded, so a long run does not hold every tree it read.  A flow
#: is only read once made.
_FLOWS: OrderedDict[tuple, Optional[tuple[_Flow, dict[int, int]]]] = OrderedDict()
_FLOWS_KEPT = 8192


def _writes(
    scope: ast.AST,
    sites: Sequence[ast.AST],
    killers: Sequence[ast.AST],
    rereads: Sequence[ast.AST],
    entered: Sequence[ast.AST] = (),
    once: Sequence[ast.AST] = (),
    raised: Optional[Sequence[ast.ExceptHandler]] = None,
    passing: Sequence[ast.stmt] = (),
    taken: Sequence[tuple[ast.AST, str, int]] = (),
) -> Optional[tuple[_Flow, dict[int, int]]]:
    """The flow of *scope* for these writes, and each write's bit; None where none is the scope's own.  Read once
    while kept (:data:`_FLOWS`)."""
    key = (
        scope,
        tuple(sites),
        tuple(killers),
        tuple(rereads),
        tuple(entered),
        tuple(once),
        None if raised is None else tuple(raised),
        tuple(passing),
        tuple((id(node), part, index) for node, part, index in taken),
    )
    if key in _FLOWS:
        _FLOWS.move_to_end(key)
        return _FLOWS[key]
    held = _writes_read(scope, sites, killers, rereads, entered, once, raised, passing, taken)
    _FLOWS[key] = held
    if len(_FLOWS) > _FLOWS_KEPT:
        _FLOWS.popitem(last=False)
    return held


def _writes_read(
    scope: ast.AST,
    sites: Sequence[ast.AST],
    killers: Sequence[ast.AST],
    rereads: Sequence[ast.AST],
    entered: Sequence[ast.AST],
    once: Sequence[ast.AST],
    raised: Optional[Sequence[ast.ExceptHandler]],
    passing: Sequence[ast.stmt],
    taken: Sequence[tuple[ast.AST, str, int]] = (),
) -> Optional[tuple[_Flow, dict[int, int]]]:
    own = [node for node in (*sites, *killers) if _scope_of(node) is scope]
    if not own:
        return None
    again = {id(node) for node in rereads if _scope_of(node) is scope}
    ids = sorted({id(node) for node in own} | again)
    bits = {key: 1 << index for index, key in enumerate(ids)}
    # A ``+=`` handed in as a killer kills, as every killer does: the caller
    # knows the value goes no further as itself.
    killed = {id(node) for node in killers} - again
    keeps = 0
    for node in own:
        adds = isinstance(node, ast.AugAssign) and id(node) not in killed
        if adds or id(node) in again:
            keeps |= bits[id(node)]
    for key in again:
        keeps |= bits[key]
    on_entry = frozenset(id(node) for node in entered if id(node) in bits)
    entered_handlers = None if raised is None else frozenset(id(node) for node in raised)
    return (
        _flow(
            scope,
            bits,
            keeps,
            on_entry,
            frozenset(id(node) for node in once),
            entered_handlers,
            frozenset(id(node) for node in passing),
            frozenset((id(node), part, index) for node, part, index in taken),
            _held_by([node for node in own if isinstance(node, ast.NamedExpr)], bits),
        ),
        bits,
    )


def reaching_exit(
    scope: ast.AST,
    sites: Sequence[ast.AST],
    killers: Sequence[ast.AST] = (),
    rereads: Sequence[ast.AST] = (),
) -> list[ast.AST]:
    """Of *sites*, the writes that can be live where *scope* returns normally: at a ``return``, or off its end.

    As :func:`reaching` reads them, a function's own.  A raise out of the
    function is not a normal return: the caller goes on from there only
    through a handler of its own, which its flow reads from the state before
    the call.
    """
    held = _writes(scope, sites, killers, rereads)
    if held is None:
        return []
    flow, bits = held
    state = flow.exit
    if not state:
        return []
    return [site for site in sites if state & bits.get(id(site), 0)]


def reaching_end(
    scope: ast.AST,
    sites: Sequence[ast.AST],
    killers: Sequence[ast.AST] = (),
    rereads: Sequence[ast.AST] = (),
    *,
    entered: Sequence[ast.AST] = (),
    once: Sequence[ast.AST] = (),
    raised: Optional[Sequence[ast.ExceptHandler]] = None,
    taken: Sequence[tuple[ast.AST, str, int]] = (),
) -> list[ast.AST]:
    """Of *sites*, the writes that can be live where *scope*'s body runs off its end: not at a ``return``, not by
    a raise.  The rest as :func:`reaching` reads them, *taken* too.

    A reader of where control goes asks it (:func:`bamboo.codemap.panda.flow.ends_after`): a call that ends
    there took none of the function's ``return`` statements it may be choosing among.
    """
    held = _writes(scope, sites, killers, rereads, entered, once, raised, (), taken)
    if held is None:
        return []
    flow, bits = held
    state = flow.end
    if not state:
        return []
    return [site for site in sites if state & bits.get(id(site), 0)]


def _scope_of(node: ast.AST) -> Optional[ast.AST]:
    current = getattr(node, "parent", None)
    while current is not None and not isinstance(current, _SCOPES):
        current = getattr(current, "parent", None)
    return current


def _encloses(outer: Optional[ast.AST], scope: ast.AST) -> bool:
    current: Optional[ast.AST] = scope
    while current is not None:
        if current is outer:
            return True
        current = getattr(current, "parent", None)
    return False


def _statement_of(node: ast.AST) -> Optional[ast.AST]:
    """The statement that reads *node*; for a name in what a handler catches that expression, evaluated once the body
    has raised."""
    current: Optional[ast.AST] = node
    while current is not None and not isinstance(current, ast.stmt):
        parent = getattr(current, "parent", None)
        if isinstance(parent, ast.ExceptHandler):
            return current
        current = parent
    return current


def _flow(
    scope: ast.AST,
    bits: dict[int, int],
    keeps: int,
    entered: frozenset[int] = frozenset(),
    once: frozenset[int] = frozenset(),
    raised: Optional[frozenset[int]] = None,
    passing: frozenset[int] = frozenset(),
    taken: frozenset[tuple[int, str, int]] = frozenset(),
    walruses: Optional[_Held] = None,
) -> _Flow:
    """The flow for this set of writes, kept on the scope -- by everything that makes it, *passing* and *taken* too.

    The walk asks about one name from every statement that reads it, the SQL
    slice about one key from every run, so the same writes come back with a
    new target many times.
    """
    held: Optional[dict[tuple, _Flow]] = getattr(
        scope, "_reaching_flows", None
    )
    if held is None:
        held = {}
        scope._reaching_flows = held  # type: ignore[attr-defined]
    key = (tuple(bits), keeps, entered, once, raised, passing, taken)
    flow = held.get(key)
    if flow is None:
        if len(held) >= _KEPT:
            del held[next(iter(held))]
        flow = held[key] = _Flow(scope, bits, keeps, entered, once, raised, passing, taken, walruses)
    return flow


def _join(one: Optional[int], other: Optional[int]) -> Optional[int]:
    if one is None:
        return other
    if other is None:
        return one
    return one | other


def _own_expressions(statement: ast.AST) -> list[ast.AST]:
    """The expression nodes *statement* evaluates itself -- not its blocks, not a nested scope."""
    found: list[ast.AST] = []
    stack = [
        child
        for child in ast.iter_child_nodes(statement)
        if not isinstance(child, (ast.stmt, ast.ExceptHandler, ast.match_case))
    ]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Lambda):
            continue
        found.append(node)
        stack.extend(ast.iter_child_nodes(node))
    return found


def _unpacks(statement: ast.AST) -> bool:
    """Whether *statement* binds by unpacking, which raises on a wrong length or type."""
    if isinstance(statement, ast.Assign):
        targets = statement.targets
    elif isinstance(statement, (ast.For, ast.AsyncFor)):
        targets = [statement.target]
    elif isinstance(statement, (ast.With, ast.AsyncWith)):
        targets = [
            item.optional_vars
            for item in statement.items
            if item.optional_vars is not None
        ]
    else:
        return False
    return any(isinstance(target, (ast.Tuple, ast.List)) for target in targets)


def _raises(statement: ast.AST) -> bool:
    """Whether *statement* can raise before it is done -- its own expressions, not its blocks."""
    held = getattr(statement, "_reaching_raises", None)
    if held is None:
        held = (
            isinstance(statement, _RAISING)
            or _unpacks(statement)
            or any(not isinstance(node, _SAFE) for node in _own_expressions(statement))
        )
        statement._reaching_raises = held  # type: ignore[attr-defined]
    return held


def may_raise(node: ast.AST) -> bool:
    """Whether *node* can raise before it is done, as this flow reads exceptions: a statement by its own
    expressions, not its blocks -- a ``raise``, ``assert``, ``del`` or ``import``, an unpacking, any expression
    but a literal, a name or a display of them --, an expression by any part of it.  The walker forks the
    ways out of its paths by it."""
    if isinstance(node, ast.stmt):
        return _raises(node)
    stack = [node]
    while stack:
        here = stack.pop()
        if isinstance(here, ast.Lambda):
            continue
        if not isinstance(here, _SAFE):
            return True
        stack.extend(ast.iter_child_nodes(here))
    return False


def _runs_once(node: ast.For | ast.AsyncFor) -> bool:
    """Whether the loop runs at least once: over a list or tuple literal with an element and no ``*``."""
    items = node.iter
    return (
        isinstance(items, (ast.List, ast.Tuple))
        and bool(items.elts)
        and not any(isinstance(one, ast.Starred) for one in items.elts)
    )


def runs_exactly_once(node: ast.AST) -> bool:
    """Whether *node* is a loop that runs its body exactly once: over ``range(1)``, or ``range(n)`` with *n* a name its
    scope binds only to the literal ``1`` (where a way binds it not, the loop raises) -- and ``range`` the builtin, by
    what binds the name where the loop stands (:func:`is_the_builtin`)."""
    return isinstance(node, (ast.For, ast.AsyncFor)) and _runs_exactly_once(node)


def is_the_builtin(node: ast.AST, name: str) -> bool:
    """Whether the builtin's *name* read at *node* is the builtin: no def around it binds the name, nested ones counted,
    nor does the top of its file, by a statement there, a ``global`` in any def or an ``import *``.  A store into the
    file's global from another file is the build's to refuse (core.rebound.refuse_builtins)."""
    around = [one for one in _ancestors(node) if isinstance(one, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module))]
    if any(_binds(one, name) for one in around if not isinstance(one, ast.Module)):
        return False
    return not any(_top_binds(one, name) for one in around if isinstance(one, ast.Module))


def _top_binds(module: ast.Module, name: str) -> bool:
    held: dict[str, bool] = module.__dict__.setdefault("_reaching_top", {})
    if name not in held:
        held[name] = any(
            isinstance(one, ast.Global) or isinstance(_scope_of(one), (ast.Module, type(None)))
            for one in _binders(module, name)
        ) or any(isinstance(one, ast.alias) and one.name == "*" for one in walk(module))
    return held[name]


def _runs_exactly_once(node: ast.For | ast.AsyncFor) -> bool:
    """:func:`runs_exactly_once`, kept on the loop."""
    held = getattr(node, "_reaching_once", None)
    if held is None:
        items = node.iter
        scope = _scope_of(node)
        held = (
            scope is not None
            and isinstance(items, ast.Call)
            and isinstance(items.func, ast.Name)
            and items.func.id == "range"
            and len(items.args) == 1
            and not items.keywords
            and is_the_builtin(node, "range")
            and (
                _is_one(items.args[0])
                or (
                    isinstance(items.args[0], ast.Name)
                    and _bound_only_to_one(scope, items.args[0].id)
                )
            )
        )
        node._reaching_once = held  # type: ignore[union-attr]
    return held


def _is_one(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant) and type(node.value) is int and node.value == 1
    )


def _bound_only_to_one(scope: ast.AST, name: str) -> bool:
    """Whether *scope* binds *name*, and only by plain assignments of the literal ``1`` -- in its nested scopes
    neither, nor declared global or nonlocal."""
    allowed = {
        id(one)
        for node in walk(scope)
        if isinstance(node, ast.Assign) and _is_one(node.value)
        for one in node.targets
        if isinstance(one, ast.Name) and one.id == name
    }
    return bool(allowed) and not _binds(scope, name, allowed)


def bound_once(scope: ast.AST, name: str) -> bool:
    """Whether *scope* binds *name* at one place only, its nested scopes counted -- a parameter, an assignment's or a
    loop's target, an ``except`` or ``with`` name, an import, a ``global`` or ``nonlocal`` saying it is bound
    elsewhere: within one run of that place the name holds one value."""
    found = _binders(scope, name)
    return next(found, None) is not None and next(found, None) is None


def _binds(
    scope: ast.AST, name: str, allowed: frozenset[int] | set[int] = frozenset()
) -> bool:
    """Whether anything inside *scope* -- its nested scopes too -- binds *name*, besides the nodes in *allowed*."""
    return any(id(node) not in allowed for node in _binders(scope, name))


def _binders(scope: ast.AST, name: str) -> Iterator[ast.AST]:
    """Each node inside *scope* -- its nested scopes too -- that binds *name*, in :func:`walk`'s order."""
    for node in walk(scope):
        if (
            isinstance(node, ast.Name)
            and node.id == name
            and not isinstance(node.ctx, ast.Load)
        ):
            yield node
        if isinstance(node, ast.arg) and node.arg == name:
            yield node
        if isinstance(node, (ast.Global, ast.Nonlocal)) and name in node.names:
            yield node
        if (
            isinstance(node, ast.alias)
            and (node.asname or node.name.split(".")[0]) == name
        ):
            yield node
        if (
            isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar))
            and node.name == name
        ):
            yield node
        if isinstance(node, ast.MatchMapping) and node.rest == name:
            yield node
        if (
            node is not scope
            and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.name == name
        ):
            yield node


#: ``try`` and ``except*``, which hold the same fields.  Python 3.10, which the project still runs on, has no
#: ``ast.TryStar``.
_TRIES: tuple[type[ast.Try], ...] = (ast.Try, getattr(ast, "TryStar", ast.Try))


def catching_try(node: ast.AST, raised: Collection[ast.ExceptHandler]) -> Optional[ast.Try]:
    """The ``try`` a raise at *node* reaches a handler of *raised* in -- the handlers a run's marks show it entered
    --: the innermost holding *node* in its body, in *node*'s own scope, with one of them; None where a ``try``
    with a catch-all handler not among them comes first, or no such ``try`` holds it.  :func:`reaching` with
    *raised* reads its raises so; a reader of one statement asks this."""
    entered = {id(handler) for handler in raised}
    child: ast.AST = node
    current = getattr(node, "parent", None)
    while current is not None and not isinstance(current, _SCOPES):
        if isinstance(current, _TRIES) and any(child is one for one in current.body):
            if any(id(handler) in entered for handler in current.handlers):
                return current  # type: ignore[return-value]
            if any(catches_all(handler) for handler in current.handlers):
                return None
        child = current
        current = getattr(current, "parent", None)
    return None


def swallowing_item(node: ast.With | ast.AsyncWith) -> Optional[int]:
    """The index of the first item of *node* whose manager may swallow what the body raises, or None: a call of
    ``contextlib.suppress`` with at least one argument, resolved by the module's imports (``from contextlib import
    suppress [as s]``, ``import contextlib [as c]``), not by its spelling.  Its arguments are not read: any one may
    name what is raised, so the ``with`` may catch (never surely catches); ``suppress()`` with none catches nothing.
    A manager from outside the corpus is read as not swallowing (a premise); a corpus one that may is the
    ``with-exits-are-read`` gate's failure, so none is read here.  The one predicate core reaching and the renderings'
    pruning read (R287 2, R313 4)."""
    module: Optional[ast.AST] = node
    while module is not None and not isinstance(module, ast.Module):
        module = getattr(module, "parent", None)
    names, modules = _suppress_names(module)
    for index, item in enumerate(node.items):
        call = item.context_expr
        if not isinstance(call, ast.Call) or not call.args:
            continue
        func = call.func
        if isinstance(func, ast.Name) and func.id in names:
            return index
        if isinstance(func, ast.Attribute) and func.attr == "suppress" and isinstance(func.value, ast.Name) and (
            func.value.id in modules
        ):  # fmt: skip
            return index
    return None


def _suppress_names(module: Optional[ast.AST]) -> tuple[frozenset[str], frozenset[str]]:
    """The names *module* binds to ``contextlib.suppress`` and to the ``contextlib`` module, read once (kept on it)."""
    if module is None:
        return frozenset(), frozenset()
    held = getattr(module, "_reaching_suppress", None)
    if held is None:
        names: set[str] = set()
        modules: set[str] = set()
        for one in ast.walk(module):
            if isinstance(one, ast.ImportFrom) and one.module == "contextlib" and not one.level:
                names.update(alias.asname or alias.name for alias in one.names if alias.name == "suppress")
            elif isinstance(one, ast.Import):
                modules.update(alias.asname or alias.name for alias in one.names if alias.name == "contextlib")
        held = (frozenset(names), frozenset(modules))
        module._reaching_suppress = held  # type: ignore[attr-defined]
    return held


def catches_all(handler: ast.ExceptHandler) -> bool:
    """Whether *handler* catches every exception: a bare ``except``, or one naming ``Exception`` or
    ``BaseException`` (alone or in a tuple)."""
    kind = handler.type
    if kind is None:
        return True
    names = kind.elts if isinstance(kind, ast.Tuple) else [kind]
    return any(isinstance(name, ast.Name) and name.id in _CATCH_ALL for name in names)


def _stores_then_raises(statement: ast.AST) -> bool:
    """Whether *statement* may raise with one of its stores made, a name, an attribute or an element: a later store of
    its own can raise -- an attribute, an element, an unpacking inside another --, a ``with``'s later item, a later name
    of an ``import`` or of a ``del``.  A statement that stores once stores last."""
    if isinstance(statement, (ast.Import, ast.ImportFrom)):
        return len(statement.names) > 1
    if isinstance(statement, ast.Delete):
        gone = [one for target in statement.targets for one in _stores(target)]
        return sum(not isinstance(one, (ast.Tuple, ast.List)) for one in gone) > 1
    if isinstance(statement, ast.Assign):
        targets: list[ast.expr] = statement.targets
    elif isinstance(statement, (ast.For, ast.AsyncFor)):
        targets = [statement.target]
    elif isinstance(statement, (ast.With, ast.AsyncWith)):
        targets = [item.optional_vars for item in statement.items if item.optional_vars is not None]
        if any(item.optional_vars is not None for item in statement.items[:-1]):
            return True
    else:
        return False
    stores = [one for target in targets for one in _stores(target)]
    made = next((at for at, one in enumerate(stores) if not isinstance(one, (ast.Tuple, ast.List))), None)
    return made is not None and any(not isinstance(one, ast.Name) for one in stores[made + 1 :])


def _stores(target: ast.expr) -> Iterator[ast.expr]:
    """What storing to *target* does, in order: a name, an attribute, an element, or the unpacking of a display."""
    if isinstance(target, ast.Starred):
        yield from _stores(target.value)
        return
    yield target
    if isinstance(target, (ast.Tuple, ast.List)):
        for one in target.elts:
            yield from _stores(one)


def _parts(statement: ast.AST) -> tuple[ast.AST, ...]:
    """The expressions of *statement*, of a ``match``'s case or of a handler that are evaluated apart from the rest
    (:func:`_evaluated_at`)."""
    if isinstance(statement, (ast.For, ast.AsyncFor)):
        return (statement.iter,)
    if isinstance(statement, (ast.If, ast.While)):
        return (statement.test,)
    if isinstance(statement, ast.Assert):
        return (statement.test,) if statement.msg is None else (statement.test, statement.msg)
    if isinstance(statement, ast.Match):
        return (statement.subject,)
    if isinstance(statement, ast.match_case):
        return () if statement.guard is None else (statement.guard,)
    return (statement.type,) if isinstance(statement, ast.ExceptHandler) and statement.type is not None else ()


def captured_names(case: ast.match_case) -> set[str]:
    """The names that the pattern of *case* binds."""
    return {name for node in ast.walk(case.pattern)
            if (name := node.rest if isinstance(node, ast.MatchMapping) else getattr(node, "name", None)) is not None}


def _irrefutable(case: ast.match_case) -> bool:
    pattern = case.pattern
    return (
        case.guard is None
        and isinstance(pattern, ast.MatchAs)
        and pattern.pattern is None
    )


class _Handlers:
    """A ``try``'s handlers, collecting the state at every point that can raise into them; *opens*, whether a
    raise can be caught by one (one of a run's *raised*, or any where none are handed)."""

    __slots__ = ("catches_all", "opens", "state")

    def __init__(self, catches_all: bool, opens: bool = True) -> None:
        self.catches_all = catches_all
        self.opens = opens
        self.state: Optional[int] = None


class _Finally:
    """A ``finally``, collecting each way out that passes through it."""

    __slots__ = ("raised", "returned", "jumps")

    def __init__(self) -> None:
        self.raised: Optional[int] = None
        self.returned: Optional[int] = None
        # id(loop) -> (loop, [breaks, continues])
        self.jumps: dict[int, tuple[_Loop, list[Optional[int]]]] = {}


class _Loop:
    __slots__ = ("depth", "breaks", "continues")

    def __init__(self, depth: int) -> None:
        # How many catchers were open when the loop started: a ``break``
        # leaves the ``finally`` blocks above that and no others.
        self.depth = depth
        self.breaks: Optional[int] = None
        self.continues: Optional[int] = None


class _Flow:
    """The state at the entry of every statement in one scope, for one set of writes.

    A state is the set of writes that can be live, as bits; ``None`` is a
    point nothing runs to.  Loops are iterated to a fixpoint, so the entry of
    a statement in a loop holds what any pass brings to it.
    """

    def __init__(
        self,
        scope: ast.AST,
        bits: dict[int, int],
        keeps: int,
        entered: frozenset[int] = frozenset(),
        once: frozenset[int] = frozenset(),
        raised: Optional[frozenset[int]] = None,
        passing: frozenset[int] = frozenset(),
        taken: frozenset[tuple[int, str, int]] = frozenset(),
        walruses: Optional[_Held] = None,
    ) -> None:
        self.bits = bits
        #: what holds the ``:=`` among the writes; which ones they are is in *bits*, so a flow is kept without it
        self.walruses: _Held = walruses or {}
        self.keeps = keeps
        #: the arms a reader says the run took (:func:`reaching`'s *taken*): ``(id(node), part, index)``
        self.taken = taken
        #: writes made as their statement is entered (:func:`reaching`'s *entered*)
        self.entered = entered
        #: loops a run went round exactly once
        self.once = once
        #: statements read as a ``pass`` (:func:`reaching`'s *passing*)
        self.passing = passing
        #: the handlers a run entered (:func:`reaching`'s *raised*), by id; None reads (a)
        self.raised = raised
        self.entry: dict[int, int] = {}
        #: The state where the scope returns normally: each ``return`` that leaves it, and off its end.
        self.exit: Optional[int] = None
        #: The state where the scope's body runs off its end: no ``return``, no raise.
        self.end: Optional[int] = None
        self._catchers: list[_Handlers | _Finally] = []
        self._loops: list[_Loop] = []
        # A parameter list among the writes holds at entry: the call wrote it.
        self.end = self._block(scope.body, bits.get(id(getattr(scope, "args", None)), 0))  # type: ignore[attr-defined]
        self.exit = _join(self.exit, self.end)

    # -- plumbing -------------------------------------------------------------
    def _gen(self, state: Optional[int], node: ast.AST) -> Optional[int]:
        """*state* once *node* is evaluated and has written."""
        return self._written(self._evaluated(state, node), node)

    def _written(self, state: Optional[int], node: ast.AST) -> Optional[int]:
        own = self.bits.get(id(node))
        if own is None or state is None:
            return state
        return state | own if own & self.keeps else own

    def _evaluated(self, state: Optional[int], node: ast.AST) -> Optional[int]:
        return _join(*self._outcomes(state, node))

    def _outcomes(self, state: Optional[int], node: ast.AST) -> tuple[Optional[int], Optional[int]]:
        """*state* once *node*, an expression or a statement's own, is evaluated: where it is true, and where false.
        ``p and (x := e)`` is true only where the ``:=`` ran."""
        if state is None or id(node) not in self.walruses:
            return state, state
        if isinstance(node, ast.BoolOp):
            on = int(isinstance(node.op, ast.Or))  # the outcome that goes on to the next operand
            ended: Optional[int] = None
            for value in node.values:
                sides = self._outcomes(state, value)
                state, ended = sides[on], _join(ended, sides[1 - on])
            return (ended, state) if on else (state, ended)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            true, false = self._outcomes(state, node.operand)
            return false, true
        if isinstance(node, ast.IfExp):
            true, false = self._outcomes(state, node.test)
            body, orelse = self._outcomes(true, node.body), self._outcomes(false, node.orelse)
            return _join(body[0], orelse[0]), _join(body[1], orelse[1])
        if isinstance(node, ast.Compare):
            ended = state = self._evaluated(self._evaluated(state, node.left), node.comparators[0])
            for value in node.comparators[1:]:
                state = self._evaluated(state, value)
                ended = _join(ended, state)
            return state, ended
        if isinstance(node, ast.NamedExpr):
            true, false = self._outcomes(state, node.value)
            return self._written(true, node), self._written(false, node)
        if isinstance(node, _COMPREHENSIONS):  # any number of turns, and Python allows no ``:=`` in an iterable of one
            ended = state
            for test in [test for one in node.generators for test in one.ifs]:
                state, false = self._outcomes(state, test)
                ended = _join(ended, false)
            for value in [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]:
                state = self._evaluated(state, value)
            return _join(ended, state), _join(ended, state)
        own = (one for one in ast.iter_child_nodes(node) if id(one) in self.walruses and not isinstance(one, ast.stmt))
        for part in sorted(own, key=lambda one: self.walruses[id(one)][0]):
            state = self._evaluated(state, part)
        return state, state

    def _part_way(self, state: Optional[int], *places: ast.AST) -> Optional[int]:
        """The state where the evaluation of *places* raises: before it, after any ``:=`` of them, or after a store of a
        statement that has another to make (:func:`_stores_then_raises`)."""
        if state is None:
            return state
        for place in places:
            state |= self.walruses.get(id(place), (0, 0))[1]
            own = self.bits.get(id(place))
            if own is not None and _stores_then_raises(place):
                state |= own
        return state

    def _record(self, node: ast.AST, state: Optional[int]) -> None:
        if state is None:
            return
        held = self.entry.get(id(node))
        self.entry[id(node)] = state if held is None else held | state

    def _raise(self, state: Optional[int]) -> None:
        if state is None or (self.raised is not None and not self._opens()):
            return
        for catcher in reversed(self._catchers):
            if isinstance(catcher, _Finally):
                catcher.raised = _join(catcher.raised, state)
                return
            catcher.state = _join(catcher.state, state)
            if catcher.catches_all:
                return

    def _opens(self) -> bool:
        """Whether a raise here can reach a handler a run entered: a ``try`` holding one, inside out, before a
        catch-all not entered; never out of the scope."""
        for catcher in reversed(self._catchers):
            if isinstance(catcher, _Handlers):
                if catcher.opens:
                    return True
                if catcher.catches_all:
                    return False
        return False

    def _return(self, state: Optional[int]) -> None:
        if state is None:
            return
        for catcher in reversed(self._catchers):
            if isinstance(catcher, _Finally):
                catcher.returned = _join(catcher.returned, state)
                return
        self.exit = _join(self.exit, state)

    def _jump(self, state: Optional[int], loop: _Loop, which: int) -> None:
        """A ``break`` (0) or ``continue`` (1): through any ``finally`` inside the loop first."""
        if state is None:
            return
        for catcher in reversed(self._catchers[loop.depth :]):
            if isinstance(catcher, _Finally):
                _held, jumps = catcher.jumps.setdefault(id(loop), (loop, [None, None]))
                jumps[which] = _join(jumps[which], state)
                return
        if which == 0:
            loop.breaks = _join(loop.breaks, state)
        else:
            loop.continues = _join(loop.continues, state)

    def _block(self, statements: list[ast.stmt], state: Optional[int]) -> Optional[int]:
        for statement in statements:
            if state is None:
                break
            state = self._statement(statement, state)
        return state

    def _statement(self, node: ast.stmt, state: Optional[int]) -> Optional[int]:
        self._record(node, state)
        if id(node) in self.entered:
            state = self._gen(state, node)
        # A statement read as a ``pass`` raises only as a ``pass`` would, and goes on to the next.
        passing = id(node) in self.passing
        if self.raised is not None or (not passing and _raises(node)):
            self._raise(self._part_way(state, node, *_parts(node)))
        method = None if passing else getattr(self, "_" + type(node).__name__, None)
        if method is None:
            return self._gen(state, node)
        handled: Optional[int] = method(node, state)
        return handled

    # -- leaving a block ------------------------------------------------------
    def _Return(self, node: ast.Return, state: Optional[int]) -> Optional[int]:
        self._return(self._evaluated(state, node))
        return None

    def _Raise(self, node: ast.Raise, state: Optional[int]) -> Optional[int]:
        return None

    def _Break(self, node: ast.Break, state: Optional[int]) -> Optional[int]:
        if self._loops:
            self._jump(state, self._loops[-1], 0)
        return None

    def _Continue(self, node: ast.Continue, state: Optional[int]) -> Optional[int]:
        if self._loops:
            self._jump(state, self._loops[-1], 1)
        return None

    def _Assert(self, node: ast.Assert, state: Optional[int]) -> Optional[int]:
        return self._gen(self._outcomes(state, node.test)[0], node)

    # -- compound statements --------------------------------------------------
    def _If(self, node: ast.If, state: Optional[int]) -> Optional[int]:
        true, false = (self._gen(side, node) for side in self._outcomes(state, node.test))
        if (id(node), "body", 0) in self.taken:
            return self._block(node.body, true)
        if (id(node), "orelse", 0) in self.taken:
            return self._block(node.orelse, false)
        return _join(self._block(node.body, true), self._block(node.orelse, false))

    def _With(
        self, node: ast.With | ast.AsyncWith, state: Optional[int]
    ) -> Optional[int]:
        entered = self._gen(state, node)
        if id(node) in self.bits:  # a later item's ``:=`` runs after an earlier one's target
            entered = self._part_way(entered, *node.items[1:])
        first = swallowing_item(node)
        if first is None:
            return self._block(node.body, entered)
        # ``try: body except: pass`` (R287 2): a raise in the body, or in the __enter__ of an item after the
        # suppress, may go on past the ``with`` -- and may not (the manager catches some types only), so outwards too
        swallowed = _Handlers(False, self.raised is None)
        self._catchers.append(swallowed)
        if first < len(node.items) - 1:
            # a later item's __enter__: its targets bound or not yet
            self._raise(self._part_way(_join(state, entered), node))
        body = self._block(node.body, entered)
        self._catchers.pop()
        return _join(body, swallowed.state if swallowed.opens else None)

    _AsyncWith = _With

    def _loop(
        self, node: ast.For | ast.AsyncFor | ast.While, before: int, rounds: bool = True
    ) -> tuple[int, Optional[int], Optional[int]]:
        """Iterate the body to a fixpoint, or once where it has no way round: (the state at the head, the
        ``break`` paths, the state after a pass)."""
        head = before
        while True:
            loop = _Loop(len(self._catchers))
            self._loops.append(loop)
            into = self._outcomes(head, node.test)[0] if isinstance(node, ast.While) else head
            end = self._block(node.body, self._gen(into, node))
            self._loops.pop()
            passed = _join(end, loop.continues)
            again = before | (passed or 0)
            if again == head or not rounds:
                return head, loop.breaks, passed
            head = again

    def _For(self, node: ast.For | ast.AsyncFor, state: Optional[int]) -> Optional[int]:
        state = self._evaluated(state, node.iter)
        if state is None:
            return None
        once = id(node) in self.once or _runs_exactly_once(node)
        head, breaks, passed = self._loop(node, state, rounds=not once)
        self._raise(head)  # ``next()`` on the iterator, every time round
        # Over a literal with an element, or range(1), the loop ends after a pass, never before the first; so too a
        # loop whose body a reader says the run took.
        done = passed if once or _runs_once(node) or (id(node), "body", 0) in self.taken else head
        if (id(node), "orelse", 0) in self.taken:
            return self._block(node.orelse, done)
        return _join(self._block(node.orelse, done), breaks)

    _AsyncFor = _For

    def _While(self, node: ast.While, state: Optional[int]) -> Optional[int]:
        if state is None:
            return None
        once = id(node) in self.once
        head, breaks, passed = self._loop(node, state, rounds=not once)
        # The test is read at the head, every time round; gone round once, again after the pass, and false then.
        tested = _join(head, passed) if once else head
        self._record(node, tested)
        if self.raised is not None or _raises(node):
            self._raise(tested)
        if isinstance(node.test, ast.Constant) and node.test.value:
            return breaks
        ended = passed if once or (id(node), "body", 0) in self.taken else head
        ended = self._gen(self._outcomes(ended, node.test)[1], node)
        if (id(node), "orelse", 0) in self.taken:
            return self._block(node.orelse, ended)
        return _join(self._block(node.orelse, ended), breaks)

    def _Try(self, node: ast.Try, state: Optional[int]) -> Optional[int]:
        state = self._gen(state, node)  # it binds nothing: a reader's start, or a statement passed
        guard = _Finally() if node.finalbody else None
        if guard is not None:
            self._catchers.append(guard)
        caught = (
            _Handlers(
                any(catches_all(h) for h in node.handlers),
                self.raised is None or any(id(h) in self.raised for h in node.handlers),
            )
            if node.handlers
            else None
        )
        if caught is not None:
            self._catchers.append(caught)
        body = self._block(node.body, state)
        if caught is not None:
            self._catchers.pop()
        # A handler a reader says the run took leaves the body by a raise into it: no way past the ``else``.
        into = {index for index in range(len(node.handlers)) if (id(node), "handler", index) in self.taken}
        normal = None if into else self._block(node.orelse, body)
        if caught is not None and caught.state is not None and (id(node), "orelse", 0) not in self.taken:
            unmatched = self._part_way(caught.state, *(part for one in node.handlers for part in _parts(one)))
            if unmatched != caught.state:
                self._raise(unmatched)  # with what the handlers' own ``:=`` wrote
            entered = [index for index, handler in enumerate(node.handlers) if (index in into if into else True)
                       and (self.raised is None or id(handler) in self.raised)]  # fmt: skip
            tried: Optional[int] = caught.state
            # What a handler catches is evaluated where none before it matched: up to the last one entered, or each one.
            for index, handler in enumerate(node.handlers[: entered[-1] + 1 if entered else None]):
                if handler.type is not None:
                    self._record(handler.type, tried)
                    tried = self._evaluated(tried, handler.type)
                if index not in entered:
                    continue
                self._record(handler, tried)
                out = self._block(handler.body, self._gen(tried, handler))
                if out is not None and handler.name and id(handler) in self.bits:
                    out = 0  # Python deletes the name at the handler's end
                normal = _join(normal, out)
        if guard is None:
            return normal
        self._catchers.pop()
        # Each way out runs the ``finally`` and goes on where it was going.
        if guard.raised is not None:
            self._raise(self._block(node.finalbody, guard.raised))
        if guard.returned is not None:
            self._return(self._block(node.finalbody, guard.returned))
        for loop, (breaks, continues) in guard.jumps.values():
            if breaks is not None:
                self._jump(self._block(node.finalbody, breaks), loop, 0)
            if continues is not None:
                self._jump(self._block(node.finalbody, continues), loop, 1)
        if normal is not None:
            normal = self._block(node.finalbody, normal)
        return normal

    _TryStar = _Try

    def _Match(self, node: ast.Match, state: Optional[int]) -> Optional[int]:
        state = self._evaluated(state, node.subject)
        chosen = [index for index in range(len(node.cases)) if (id(node), "case", index) in self.taken]
        out: Optional[int] = None
        for index, case in enumerate(node.cases):
            # A capture binds before the guard is read, and stays where the guard, or the rest of the pattern, fails.
            # The statement stands for its captures, as a site, and for itself, as one of a def's statements: it is
            # written in every case, and kills only in one that captures the one name the cases bind.
            captured = self._gen(state, node)
            if not captured_names(case) or len(set().union(*(captured_names(one) for one in node.cases))) > 1:
                captured = _join(captured, state)
            entered, failed = captured, None
            if case.guard is not None:
                if self.raised is not None or may_raise(case.guard):
                    self._raise(self._part_way(captured, case.guard))
                entered, failed = self._outcomes(captured, case.guard)
            if not chosen or index in chosen:
                out = _join(out, self._block(case.body, entered))
            if _irrefutable(case):
                return out
            state = _join(_join(state, captured), failed)
        return out if chosen else _join(out, state)  # no case matched
