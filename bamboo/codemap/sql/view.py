"""The sql layer's views (spec 11.3, sql): the statements on a table, and the matching of a statement to its runs.

A reader's one door to the sql layer's records (spec 0.7): the statement record's types are re-exported here.

Read at read time over the dump's statement records and the core views
(:class:`~bamboo.codemap.core.flowview.FlowView`).
The database's own spellings -- which calls run a statement beyond the DB-API's ``execute`` -- are handed in by the
layer that knows them: the sql layer names no dialect and no PanDA name.
"""

from __future__ import annotations

import ast
import re
from typing import (
    Any,
    Callable,
    Collection,
    Iterable,
    Iterator,
    NamedTuple,
    Optional,
    Sequence,
)

from bamboo.codemap.core.callsites import CallSite
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.flowview import SCOPE_NOT_READ, FlowView, Reached, ViewError
from bamboo.codemap.core.keys import ArmKey, Binding, SiteKey, Span
from bamboo.codemap.core.stdlib_facts import RUNS_A_DUNDER
from bamboo.codemap.sql import text as sqltext
from bamboo.codemap.sql.keys import TableKey
from bamboo.codemap.sql.statement import BindUse as BindUse
from bamboo.codemap.sql.statement import Cond as Cond
from bamboo.codemap.sql.statement import Item as Item
from bamboo.codemap.sql.statement import Limit as Limit
from bamboo.codemap.sql.statement import Pair as Pair
from bamboo.codemap.sql.statement import Piece as Piece
from bamboo.codemap.sql.statement import Rows as Rows
from bamboo.codemap.sql.statement import SetItem as SetItem
from bamboo.codemap.sql.statement import Statement as Statement
from bamboo.codemap.sql.statement import Subject as Subject
from bamboo.codemap.sql.statement import TextSpan as TextSpan
from bamboo.codemap.sql.statement import UsedTable as UsedTable
from bamboo.codemap.sql.statement import Value as Value
from bamboo.codemap.sql.statement import entry_text, reads_whole
from bamboo.codemap.sql.statement import filled_at_all as filled_at_all

#: The keys-schema versions whose statements hold in ``where`` what its reading leaves out (:func:`whole_where`).
WHERE_KEYS = ("0.45.35", "0.45.36", "0.45.37", "0.45.38", "0.45.39", "0.45.41", "0.45.42", "0.45.43", "0.45.45",
              "0.45.46", "0.45.47", "0.45.48", "0.45.49", "0.45.50", "0.45.51", "0.45.52", "0.45.53", "0.45.54", "0.45.55", "0.45.56", "0.45.57")  # fmt: skip

#: The calls that run a statement in every DB-API driver: the cursor's own.  The database's layer adds its own runners
#: (a function that runs a statement it is handed) by name.
DB_API_RUNNERS = frozenset({"execute", "executemany"})

_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, ast.Module)


class WhereNotKept(LookupError):
    """The fragment's keys schema does not say what a statement's ``where`` leaves out (an older or unstamped dump)."""


def whole_where(fragment: Any, statement: "Statement") -> bool:
    """Whether *statement*'s ``where`` says all it asks of a row (:func:`bamboo.codemap.sql.statement.reads_whole`):
    nothing is left out, which is not that one term is all it asks.  A True rests on filled-part-stays-in-place
    (assumed) where the text has a part the code fills (:func:`filled_at_all`).  Raises :class:`WhereNotKept` on another
    keys schema's *fragment*, whose trees leave parts out and do not say so."""
    version = getattr(fragment, "keys_schema", None)
    if version not in WHERE_KEYS:
        raise WhereNotKept(f"keys schema {version!r} does not say what a statement's where leaves out ({WHERE_KEYS})")
    return reads_whole(statement)


def statements_on(statements: Iterable["Statement"], table: TableKey) -> list["Statement"]:
    """The statements that name *table* -- in a FROM, a JOIN, a subquery or as the table they write -- in the order
    given (spec 11.3 sql)."""
    return [one for one in statements if any(use.table == table for use in one.tables)]


def _node(view: FlowView, span: Span) -> ast.AST:
    for node in ast.walk(view.index.trees[span.module]):
        if isinstance(node, ast.stmt) and span_of(span.module, node) == span:
            return node
    raise ValueError(f"no statement at {span.module.path}:{span.line}:{span.col}")


def _scope(node: ast.AST) -> ast.AST:
    current = getattr(node, "parent", None)
    while current is not None and not isinstance(current, _SCOPES):
        current = getattr(current, "parent", None)
    if current is None:
        raise ValueError("a statement outside any scope")
    return current


def _own(scope: ast.AST) -> Iterator[ast.AST]:
    """The nodes of *scope*'s own body: not a nested definition's."""
    pending = list(ast.iter_child_nodes(scope))
    while pending:
        node = pending.pop()
        yield node
        if not isinstance(node, _SCOPES):
            pending.extend(ast.iter_child_nodes(node))


def _runner_name(call: ast.Call) -> Optional[str]:
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


def runner_calls(view: FlowView, scope_node: ast.AST, module, runners: Collection[str]) -> list[ast.Call]:
    """The calls of *scope_node*'s own body that run a statement: by a runner's name, with the statement first."""
    return sorted(
        (
            node
            for node in _own(scope_node)
            if isinstance(node, ast.Call) and (node.args or node.keywords) and _runner_name(node) in runners
        ),
        key=lambda call: (call.lineno, call.col_offset),
    )


def _in_arm(view: FlowView, at: Span, arm: ArmKey) -> bool:
    return any(one.key == arm for one in view.arms_of(view.statement_of(at)))


def _write_span(reached: Reached) -> Span:
    return reached.write.stmt if isinstance(reached.write, Binding) else reached.write


def _names(view: FlowView, expr: Optional[Span]) -> set[str]:
    if expr is None:
        return set()
    node = _expr(view, expr)
    return {one.id for one in ast.walk(node) if isinstance(one, ast.Name) and isinstance(one.ctx, ast.Load)}


def _expr(view: FlowView, span: Span) -> ast.AST:
    for node in ast.walk(view.index.trees[span.module]):
        if isinstance(node, ast.expr) and span_of(span.module, node) == span:
            return node
    raise ValueError(f"no expression at {span.module.path}:{span.line}:{span.col}")


def _fed(view: FlowView, arm: ArmKey, writes: Iterable[Reached]) -> bool:
    """Whether one of *writes* lies in *arm*, or reads a local one of whose reaching writes does, followed back to the
    locals' bindings with no cap: a write is visited once, so a cycle (``x = x + 1`` in a loop) ends."""
    pending = list(writes)
    seen: set[Span] = set()
    held_at: dict[Span, dict] = {}
    while pending:
        reached = pending.pop()
        if reached.stop == SCOPE_NOT_READ:
            return True  # the view cannot say what feeds it (step 5a-3; R620): a run missed is the unsafe side
        at = _write_span(reached)
        if at in seen:
            continue
        seen.add(at)
        if _in_arm(view, at, arm):
            return True
        names = _names(view, reached.value)
        if not names:
            continue
        statement = view.statement_of(at)
        held = held_at.get(statement)
        if held is None:
            held = held_at[statement] = view.values_along([], statement)
        # A local's writes, and the writes of the chain keys under it (``kw = {"parameters": var_map}`` reads what
        # ``var_map[":status"] = ...`` put there).
        pending.extend(
            one
            for key, ones in held.items()
            if (key in names if isinstance(key, str) else key[0].name in names)
            for one in ones
        )
    return False


def keys_changed(
    sites: Iterable[CallSite],
    statements_at: Callable[[SiteKey], Optional[Sequence[Statement]]],
    runners: Collection[str] = DB_API_RUNNERS,
) -> Callable[[Span], Optional[frozenset[object]]]:
    """FlowView's ``keys_changed`` hand-in (spec v0.29, under rule 6): the keys of a root handed to the call at a Span
    that the call may change.

    - A builtin of ``RUNS_A_DUNDER`` whose every way the CallSite records close as running no corpus dunder
      (``python:no-corpus-dunder``: dict's ``str()`` / ``repr()``) changes none.  No corpus ``__repr__`` can run
      there, so v0.29's premise (i) is not needed for it.
    - A DB-API runner (*runners*, by name) changes the output binds its statements' ``RETURNING ... INTO`` names
      (:func:`sqltext.returning_into`, over every statement *statements_at* says the call runs), whatever the
      database -- or any key where an INSERT / UPDATE / DELETE of them holds a hole where such a clause can sit
      (:func:`sqltext.into_under_a_hole`; R288's fix (1)).  It must run no corpus code: every way of its CallSite
      closed, with no target; a corpus class's own ``execute`` is corpus code.  v0.29's premise (ii) -- the runner
      changes no other key -- is an assumption (the auditor's Q324: PanDA's WrappedCursor.execute writes the INTO
      binds).
    - Anything else (``querySQL(S)``, the corpus's other functions, a runner whose statements are not all known):
      None, any key.

    Each span's answer is read once and kept, so *statements_at* must answer the same for the same site for as long
    as the hand-in lives (panda's ``sqlruns.run_statements`` is a dict built once): one that fills in progressively
    would have its early answer kept.  *sites* are read once when the hand-in is made and
    :func:`sqltext.returning_into` reads only a statement's text, so then a span's answer never changes, while
    FlowView asks it once per chain key and binding (about 240,000 asks on a pin, re-reading the statements' texts
    each time before; perf, 2026-12-11)."""
    by_span = {one.site.span: one for one in sites}
    known: dict[Span, Optional[frozenset[object]]] = {}

    def changed(span: Span) -> Optional[frozenset[object]]:
        if span not in known:
            known[span] = _changed(span)
        return known[span]

    def _changed(span: Span) -> Optional[frozenset[object]]:
        site = by_span.get(span)
        callee = site.callee if site is not None else None
        if site is None or not callee or not site.outcomes:
            return None
        if callee.get("node") == "Attribute" and callee.get("attr") in runners:
            if any(one.targets or one.closed is None for one in site.outcomes):
                return None
            held = statements_at(site.site)
            if held is None:
                return None
            if any(one.op in ("insert", "update", "delete") and sqltext.into_under_a_hole(one.text) for one in held):
                return None  # a hole where a RETURNING ... INTO can sit: its binds unknown (R288, fix (1))
            return frozenset(key for statement in held for key in sqltext.returning_into(statement.text))
        own = all(
            not one.targets and one.closed is not None and one.closed.rule == "python:no-corpus-dunder"
            for one in site.outcomes
        )
        if callee.get("node") == "Name" and callee.get("id") in RUNS_A_DUNDER and own:
            return frozenset()
        return None

    return changed


def runs_fed_by(view: FlowView, arm: ArmKey, runners: Collection[str] = DB_API_RUNNERS) -> list[SiteKey]:
    """The calls that run a statement *arm* feeds -- a piece of its text, or a value filling one of its binds -- in the
    arm's function, in source order (spec 11.3 sql, 7.5: the matching of a statement to each call that runs it).

    A call runs a statement by a runner's name (*runners*), its text the first argument and its binds the second, or
    either by a keyword (``execute(sql=text, parameters=var_map)``, ``**kw``: every keyword value is read).  The
    arm feeds it where a write in the arm reaches what the call reads there: the text's names, the bind map's keys (a
    chain key, values_along rule 2) or its root, or a local a reaching write reads, followed back to its bindings
    with no cap (``new_status = "broken"`` in the arm, ``var_map[":status"] = new_status`` below it): a run missed
    would let PATH keep a print a way to that run avoids (the auditor's Q304 4).  Read with no arm forced: the writes
    that reach the call along any way."""
    test = _node(view, arm.stmt)
    scope = _scope(test)
    module = arm.stmt.module
    found: list[SiteKey] = []
    for call in runner_calls(view, scope, module, runners):
        site = SiteKey(span_of(module, call), "call")
        at = view.statement_of(site.span)
        held = view.values_along([], at)
        handed = [*call.args[:2], *(keyword.value for keyword in call.keywords)]
        read = set().union(*(_names(view, span_of(module, one)) for one in handed))
        writes = [
            one
            for key, ones in held.items()
            for one in ones
            if (key in read if isinstance(key, str) else key[0].name in read)
        ]
        if _fed(view, arm, writes):
            found.append(site)
    return found


# --- the per-call fold (spec 7.5, the per-call matching; today's read_side, over the rebuilt builds) --------------

class Bound(NamedTuple):
    """What a bind is filled with in one build: its values, and whether they are one list the function states, every
    member held on every run (today's ``stated_list``: ``status NOT IN ({names})`` of one declared list passes over
    all of them at once)."""

    values: tuple[str, ...]
    stated: bool = False


#: What fills a bind of one statement: a :class:`Bound`, or ``None`` where one way into it is not known (today's
#: ``bound`` gives no value then: the rest would read as every value).
BindValues = Callable[["Statement", str], Optional[Bound]]

#: The value a value-less pair stands for: the statement passes over (or asks for) values the map cannot name.
UNNAMED = "{}"


class Folded(NamedTuple):
    """What a call asks of rows over every statement it runs: the fields today's read-site record holds, by subject.

    Values are as today's fields spell them (a constant bare, ``{}`` for one the map cannot name)."""

    selects: frozenset[tuple[Subject, str]]
    excludes: frozenset[tuple[Subject, str]]
    consults: frozenset[tuple[Subject, str]]
    keys: frozenset[Subject]
    refuses: frozenset[tuple[Subject, str]]
    restricts: frozenset[tuple[Subject, str]]
    tables: frozenset[str]
    order_by: frozenset[str]
    limits: frozenset[str]
    unresolved: frozenset[str]


def _literal(statement: "Statement", pair: "Pair") -> Optional[str]:
    if pair.value is None or pair.bind is not None:
        return None
    text = statement.text[pair.value.start : pair.value.end]
    return text[1:-1] if len(text) >= 2 and text[0] == text[-1] == "'" else text


def _terms(statement: "Statement") -> dict[int, list["Pair"]]:
    found: dict[int, list[Pair]] = {}
    for pair in statement.pairs:
        found.setdefault(pair.term, []).append(pair)
    return found


def _ways(statement: "Statement") -> tuple[tuple[int, ...], ...]:
    """Each way a row of *statement* comes back, as the places of the terms every row of it meets
    (:func:`bamboo.codemap.sql.text.outright` read off the record's text).

    The record's pairs name their term by its place in this listing, read inside the schema's context
    (``sqltext.with_schema``), as :func:`~bamboo.codemap.sql.statement.read_statement` is.  Read outside it, an
    unqualified column of a statement on two tables has no owner and its term is not listed, so the places name other
    terms: that raises rather than fold misplaced terms (the auditor's Q329)."""
    listed = sqltext.terms(statement.text).terms
    for pair in statement.pairs:
        term = listed[pair.term] if pair.term < len(listed) else None
        if term is None or (term.table.lower(), term.column.lower()) != (pair.column.table.name, pair.column.column):
            raise ViewError(
                f"term {pair.term} of a statement at {statement.key.site.span.module.path}:"
                f"{statement.key.site.span.line} names another column here: read outside sqltext.with_schema?"
            )
    return tuple(
        tuple(index for term in way for index, one in enumerate(listed) if one == term)
        for way in sqltext.outright(statement.text)
    )


def fold(statements: Sequence["Statement"], bound: BindValues) -> Folded:
    """The call's fields over the *statements* it runs, each with its own binds' values (*bound*) -- today's
    read_side's reading (``reading_of``, ``run_refuses``, ``run_restricts``, ``file_run``), over the rebuilt builds.

    selects, excludes, consults, keys, tables, order_by, limits and unresolved are unions over the statements --
    tables the ones read (:func:`sqltext.read_tables`), not a write's target; refuses and restricts hold over every
    way a row of every statement comes back.  Run it inside ``sqltext.with_schema``, as the records were read: the
    ways are read off each statement's text, and outside the schema a term the record holds may not be listed."""
    selects: set[tuple[Subject, str]] = set()
    excludes: set[tuple[Subject, str]] = set()
    consults: set[tuple[Subject, str]] = set()
    keys: set[Subject] = set()
    tables: set[str] = set()
    orders: set[str] = set()
    limits: set[str] = set()
    unresolved: set[str] = set()
    refused: Optional[set[tuple[Subject, str]]] = None
    restricted: Optional[dict[Subject, set[str]]] = None
    for statement in statements:
        terms = _terms(statement)
        values: dict[int, tuple[set[str], bool]] = {}
        by_bind: dict[tuple[int, str], set[str]] = {}
        stated: set[tuple[int, str]] = set()
        for index, pairs in terms.items():
            first = pairs[0]
            named: set[str] = set()
            unsaid = False
            for pair in pairs:
                if pair.bind is not None:
                    got = bound(statement, pair.bind)
                    filled = list(got.values) if got is not None else []
                    by_bind[(index, pair.bind)] = set(filled)
                    if got is not None and got.stated:
                        stated.add((index, pair.bind))
                    unsaid = unsaid or not filled
                    named.update(filled)
                elif pair.value is not None:
                    literal = _literal(statement, pair)
                    if literal is not None:
                        named.add(literal)
                else:
                    unsaid = True
            values[index] = (named, unsaid)
            if first.scope in ("negated", "picks"):
                continue
            if first.scope == "consult":
                if not first.excluding:
                    consults.update((first.subject, value) for value in named)
                continue
            if first.excluding:
                if first.verb == "read":
                    excludes.update((first.subject, value) for value in named)
                    if unsaid:
                        excludes.add((first.subject, UNNAMED))
                continue
            if first.verb == "read":
                selects.update((first.subject, value) for value in named)
                if any(pair.bind is not None and not by_bind[(index, pair.bind)] for pair in pairs):
                    keys.add(first.subject)
        here_refused, here_restricted = _outright(statement, terms, values, by_bind, stated)
        refused = here_refused if refused is None else refused & here_refused
        restricted = here_restricted if restricted is None else _restricted_both(restricted, here_restricted)
        tables.update(one.lower() for one in sqltext.read_tables(statement.text))
        orders.update(statement.order_by)
        for limit in statement.limits:
            text = statement.text[limit.value.start : limit.value.end] if limit.value is not None else ""
            got = bound(statement, text) if text.startswith(":") else None
            filled = list(got.values) if got is not None else [text] if text and not text.startswith(":") else []
            limits.update(f"{'<' if limit.op == 'lt' else '<='} {value}" for value in filled or [text])
        unresolved.update(statement.unresolved)
    return Folded(
        frozenset(selects), frozenset(excludes), frozenset(consults), frozenset(keys),
        frozenset(refused or ()), frozenset((s, v) for s, vs in (restricted or {}).items() for v in vs),
        frozenset(tables), frozenset(orders), frozenset(limits), frozenset(unresolved),
    )  # fmt: skip


def _outright(
    statement: "Statement",
    terms: dict[int, list["Pair"]],
    values: dict[int, tuple[set[str], bool]],
    by_bind: dict[tuple[int, str], set[str]],
    stated: set[tuple[int, str]],
) -> tuple[set[tuple[Subject, str]], dict[Subject, set[str]]]:
    """What no row of *statement* holds, and what every row holds one of, over every way a row comes back
    (today's ``run_refuses`` / ``run_restricts``; ``None`` there, nothing read, is empty here).  An excluding bind
    passes over its one value, or every member of a list the function states (*stated*)."""
    refused: Optional[set[tuple[Subject, str]]] = None
    restricted: Optional[dict[Subject, set[str]]] = None
    for way in _ways(statement):
        passed: set[tuple[Subject, str]] = set()
        asked: dict[Subject, set[str]] = {}
        unnamed: set[Subject] = set()
        for index in way:
            pairs = terms.get(index)
            if not pairs or pairs[0].verb != "read" or pairs[0].scope != "row":
                continue
            first = pairs[0]
            named, _unsaid = values[index]
            literals = {_literal(statement, one) for one in pairs if one.bind is None and one.value is not None}
            literals.discard(None)
            if first.excluding:
                for pair in pairs:
                    if pair.bind is not None:
                        filled = by_bind.get((index, pair.bind), set())
                        if (index, pair.bind) in stated:
                            passed.update((first.subject, value) for value in filled)
                        elif len(filled) == 1:
                            passed.add((first.subject, next(iter(filled))))
                passed.update((first.subject, value) for value in literals if value is not None)
            else:
                if any(pair.bind is not None and not by_bind.get((index, pair.bind)) for pair in pairs):
                    unnamed.add(first.subject)
                asked.setdefault(first.subject, set()).update(named)
        for subject in unnamed:
            asked.pop(subject, None)
        refused = passed if refused is None else refused & passed
        restricted = asked if restricted is None else _restricted_both(restricted, asked)
    return refused or set(), restricted or {}


def _restricted_both(one: dict[Subject, set[str]], other: dict[Subject, set[str]]) -> dict[Subject, set[str]]:
    """What two ways both restrict: the subjects both do, to any value either asks (today's ``_restricted_both``)."""
    return {subject: one[subject] | other[subject] for subject in one.keys() & other.keys()}


#: Where a bind of one statement is filled: the lines of its reaching writes (today's ``@<line>`` seeds).
BindLines = Callable[["Statement", str], list[int]]


class Entry(NamedTuple):
    """One entry of the call's ``conditions``: as the map spells it (``@<line>`` seeds placed), and the condition trees
    of each statement that holds it (an OR entry: an ``any`` of each remainder's ``all``, built by the reader)."""

    text: str
    trees: tuple[tuple["Statement", "Cond"], ...] = ()
    #: For the disjunction of the remainders: each remainder's entries, in order.
    shapes: tuple[tuple[str, ...], ...] = ()


def _render(entry: "Cond", statement: "Statement", lines: BindLines) -> str:
    """*entry* as today's ``_render_condition`` writes it: each bind a reaching write fills marked ``@<lines>``."""
    text = entry.entry
    for key in sorted(set(sqltext.bind_keys(text)), key=len, reverse=True):
        at = lines(statement, key)
        if at:
            text = re.sub(re.escape(key) + r"\b", f"{key}@{','.join(map(str, at))}", text)
    return text


def conditions_of(statement: "Statement") -> list["Cond"]:
    """The entries of the statement's where that today's ``conditions`` lists -- every term but a column compared with
    one bind (``status=:status``), which ``selects`` says -- in that order: the record holds the whole WHERE (spec
    11.1), and this field is a call's (the auditor's Q308 2)."""
    held = {entry.entry: entry for entry in statement.where.items}
    return [held[text] for text in (entry_text(one) for one in sqltext.conditions(statement.text)) if text in held]


def fold_conditions(statements: Sequence["Statement"], lines: BindLines, complete: bool) -> list[Entry]:
    """What every statement the call runs requires, and what they require between them -- today's
    ``sqlwrite._folded``, over the rebuilt builds (the map's design draft 6, section 3; the auditor's Q306):

    - the entries every statement holds;
    - each statement's remainder beyond them, a remainder holding another one dropped ("A or (A and B) is A");
    - one remainder shape left: its entries;
    - several, every one non-empty, and *complete* (every statement the call runs: not the cover past the
      renderings' set-bound, nor any other answer short of every text): one more entry, their disjunction;
    - an empty remainder makes the disjunction free, and nothing is added for it."""
    rendered: list[list[tuple[str, Statement, Cond]]] = [
        [(_render(entry, statement, lines), statement, entry) for entry in conditions_of(statement)]
        for statement in statements
    ]
    trees: dict[str, list[tuple[Statement, Cond]]] = {}
    for one in rendered:
        for text, statement, entry in one:
            trees.setdefault(text, []).append((statement, entry))
    if not rendered:
        return []
    entries = [[text for text, _statement, _entry in one] for one in rendered]
    common = set.intersection(*(set(one) for one in entries))
    folded = [Entry(text, tuple(trees[text])) for text in sorted(common)]
    remainders: list[tuple[str, ...]] = []
    for listed in entries:
        shape = tuple(text for text in listed if text not in common)
        if shape not in remainders:
            remainders.append(shape)
    remainders = [one for one in remainders if not any(set(other) < set(one) for other in remainders)]
    if len(remainders) == 1:
        folded.extend(Entry(text, tuple(trees[text])) for text in remainders[0])
    elif all(remainders) and complete:
        text = " OR ".join(f"({' AND '.join(shape)})" if len(shape) > 1 else shape[0] for shape in remainders)
        folded.append(
            Entry(text, tuple(pair for shape in remainders for one in shape for pair in trees[one]), tuple(remainders))
        )
    return folded
