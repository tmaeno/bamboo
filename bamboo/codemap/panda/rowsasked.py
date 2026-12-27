"""The columns by which every run of an UPDATE or a DELETE asks for its rows (the querier's 3.15.142, "no such line").

``updateTask_JEDI`` makes its ``WHERE`` of a dict its caller hands it::

    sql = "WHERE "
    for tmpKey, tmpVal in criteria.items():
        crKey = f":cr_{tmpKey}"
        sql += f"{tmpKey}={crKey} AND "
        varMap[crKey] = tmpVal

A reader who takes "no line holds the row's id" for "no run changed the row" has to know that every run asks for its
rows by the id.  :class:`AskedRows` answers for the run as a whole: each column that every text it may execute asks to
equal one bind, whatever else the text asks.

- **What a text writes itself**: a term ``column = :bind`` on the ``AND`` chain at the top of its ``WHERE``.
- **What a loop writes**, one term for each key of a dict that the def is handed: the loop's body is run on the keys of
  each call (:meth:`AskedRows._written`), plain statements alone, and has to give terms ``key = :bind`` joined by
  ``AND``; the part of the record's text that comes from it has to be made of such terms, none cut.  They are put in its
  place, and the text is read anew.
- **The keys** are those of the display that every call writes as the argument, each a string constant; a def that hands
  its own parameter on whole, once, is followed to its callers.  Neither def may bind the name again or use it for
  anything but reading (:meth:`AskedRows._only_read`).  Each list of callers has to be every one
  (``Sites.callers_of``); what the lists rest on is in :attr:`RowsAsked.premises`: callers-seen, with its census's
  verdict, for each of them, and what each names of its own.

Any other part that the code fills in the ``WHERE`` leaves the answer open: it may be filled with an ``OR``.  Not read:
what value a bind holds, and whether the row asked for was there.
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional, Union

from bamboo.codemap.core import calls as C
from bamboo.codemap.core import flagways, pathcond
from bamboo.codemap.core.callsites import CallSite
from bamboo.codemap.core.census import ASSUMED, CALLERS_SEEN, premise_of
from bamboo.codemap.core.closing import is_assumption, premise_key
from bamboo.codemap.core.flowview import FlowView, ViewError
from bamboo.codemap.core.keys import DefKey, SiteKey, from_json
from bamboo.codemap.core.reaching import is_the_builtin, reaching
from bamboo.codemap.core.view import Sites
from bamboo.codemap.panda.movers import (
    _on_chain,
    identity_unique_answer,
    text_rests,
)
from bamboo.codemap.sql import text as sqltext
from bamboo.codemap.sql.keys import ColumnKey, TableKey
from bamboo.codemap.sql.statement import (
    Statement,
    _leaves,
    read_statement,
    statement_from_json,
    where_is_filled,
)

#: What leaves an answer open (closed, in this order).
TEXTS = "not every text of the run is read"
LATER = "put aside to run later"
NO_WHERE = "no UPDATE and no DELETE"
TABLE = "not of one table named"
FILLED = "the code fills a part of the WHERE"
LOOP = "a loop that writes a part of the WHERE is not read"
CHANGED = "the dict a loop writes from is changed or handed on"
CALLERS = "a caller may be missing"
KEYS = "a call hands no display of constant keys"
WHYS = (TEXTS, LATER, NO_WHERE, TABLE, FILLED, LOOP, CHANGED, CALLERS, KEYS)

_Function = Union[ast.FunctionDef, ast.AsyncFunctionDef]
#: An UPDATE's or a DELETE's head: the table named first is that of its rows, any other stands in a subquery.
_GAP = r"(?:\s|/\*.*?\*/)+"
_HEAD = re.compile(rf"\s*(?:UPDATE|DELETE{_GAP}FROM){_GAP}(?:[\w{{}}]+\.)?(\w+)", re.IGNORECASE)
_TERM = r"\w+\s*=\s*:\w+"
#: What a loop writes: terms joined by AND, one before the first or after the last.
_TERMS = re.compile(rf"\s*(?:AND\s+)?{_TERM}(?:\s+AND\s+{_TERM})*(?:\s+AND)?\s*", re.IGNORECASE)
_AND = re.compile(r"\bAND\b", re.IGNORECASE)
#: The dict's methods, and the builtins, that read it and hand it to nobody.
_READS = frozenset({"keys", "items", "values", "get", "copy"})
_BUILTINS = frozenset({"len", "bool", "str", "repr", "list", "tuple", "set", "sorted", "dict"})
#: What hands out every name of the def at once.
_BY_ANY_NAME = frozenset({"locals", "vars", "eval", "exec"})
#: What a loop read here holds nowhere: another binding, or another's turn, inside an expression.
_NOT_PLAIN = (ast.NamedExpr, ast.Yield, ast.YieldFrom, ast.Await, ast.Lambda)
_TURNS = (ast.For, ast.AsyncFor, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


@dataclass(frozen=True)
class RowsAsked:
    """What every text of a run asks of its rows: *columns*, each with the one bind it equals, sorted; *identity*,
    whether they hold every column that names a row of *table*, and then *unique*, whether the DDL lets no second row
    have it (:func:`movers.identity_unique_answer`; None where the DDL has no key, or the identity is not asked).
    *premises* as (key, verdict) pairs, the verdict of callers-seen None where no census was recorded: a rule of a
    callers' list by its key, one with none by its own name and None.
    *calls*: those whose dicts were read, a def's that hands its own on too.  *why* it is open (:data:`WHYS`), with
    *place*; then the rest says nothing."""

    table: Optional[TableKey] = None
    columns: tuple[tuple[ColumnKey, str], ...] = ()
    identity: bool = False
    unique: Optional[bool] = None
    premises: tuple[tuple[str, Optional[str]], ...] = ()
    calls: tuple[SiteKey, ...] = ()
    why: str = ""
    place: str = ""

    @property
    def whole(self) -> bool:
        return not self.why


class _Open(Exception):
    """The answer is open: why, and where."""


@dataclass
class _Rests:
    premises: set[tuple[str, Optional[str]]] = field(default_factory=set)
    calls: set[SiteKey] = field(default_factory=set)


@dataclass(frozen=True)
class _Loop:
    """A loop over the keys of the def's parameter *handed*, *key* its name for one, adding to the text in *text*."""

    func: _Function
    node: ast.For
    handed: str
    key: str
    text: str


class AskedRows:
    """The answers over one fragment."""

    def __init__(self, sites: Sites, statements: Mapping[SiteKey, Sequence[Statement]], whole_runs: frozenset[SiteKey],
                 tables: Mapping[str, Any], callers_seen: Optional[str]) -> None:  # fmt: skip
        """*statements*: by the run's site; *whole_runs*: the runs whose texts are every one (StatementRun.complete);
        *tables*: the TableRecords by name; *callers_seen*: the verdict of that premise."""
        assert sites.index is not None
        self.sites, self.flow = sites, FlowView(sites.index)
        self._statements, self._whole_runs, self._tables = statements, whole_runs, tables
        self._callers_seen = callers_seen

    @classmethod
    def of_fragment(cls, fragment: Any, sites: Sites) -> AskedRows:
        """Over *fragment*, a build's or a dump's, and its *sites* (``core.view.sites_of_dump``)."""
        statements: dict[SiteKey, list[Statement]] = defaultdict(list)
        for raw in fragment.statements:
            one = raw if isinstance(raw, Statement) else statement_from_json(raw)
            statements[one.key.site].append(one)
        runs = (one if isinstance(one, dict) else one.model_dump() for one in fragment.statement_runs)
        whole = (from_json(one["site"], "SiteKey") for one in runs if one["complete"])
        tables = {str(one.name).lower(): one for one in fragment.tables}
        return cls(sites, dict(statements), frozenset(one for one in whole if isinstance(one, SiteKey)), tables,
                   premise_of(fragment, CALLERS_SEEN))  # fmt: skip

    def of(self, run: SiteKey) -> RowsAsked:
        """What every text that the run at *run* may execute asks of its rows."""
        try:
            return self._of(run)
        except _Open as found:
            return RowsAsked(why=found.args[0], place=found.args[1])

    def _of(self, run: SiteKey) -> RowsAsked:
        here, texts = _place(run.span), self._statements.get(run, ())
        if not texts or run not in self._whole_runs:
            raise _Open(TEXTS, here)
        if any(one.deferred is not None or one.queued is not None for one in texts):
            raise _Open(LATER, here)
        if any(one.op not in ("update", "delete") for one in texts):
            raise _Open(NO_WHERE, here)
        heads = {(head := _HEAD.match(one.text)) and head.group(1).lower() for one in texts}
        named, rests = heads.pop(), _Rests()
        if named is None or heads:
            raise _Open(TABLE, here)
        table = TableKey(named)
        columns = frozenset.intersection(*(found for one in texts for found in self._asked(run, one, table, rests)))
        for one in texts:
            rests.premises.update((key, self._callers_seen if key == CALLERS_SEEN else verdict)
                                  for key, verdict in text_rests(one))  # fmt: skip
        record = self._tables.get(table.name)
        by = {str(one).lower() for one in getattr(record, "identity", None) or ()}
        identity, unique = bool(by) and by <= {column.column for column, _bind in columns}, None
        if identity:
            unique, premises = identity_unique_answer(record)
            rests.premises.update(premises)
        return RowsAsked(table, tuple(sorted(columns, key=str)), identity, unique,
                         tuple(sorted(rests.premises, key=str)), tuple(sorted(rests.calls, key=str)))  # fmt: skip

    # --- one text ---------------------------------------------------------------------------------------------------

    def _asked(self, run: SiteKey, statement: Statement, table: TableKey, rests: _Rests
               ) -> Iterator[frozenset[tuple[ColumnKey, str]]]:  # fmt: skip
        """The columns that *statement* asks to equal a bind, for each set of keys its loops may be handed."""
        text, here = statement.text, _place(run.span)
        where = re.search(r"(?i)\bwhere\b", text)
        parts = [one for one in sqltext.repeated_parts(text) if where is not None and one[0] >= where.end()]
        if where is not None and text.count(sqltext.REPEAT_OPEN, where.end()) != len(parts):
            raise _Open(FILLED, here)  # one repeated part in another
        loops = [self._loop_of(run, statement, one) for one in parts]
        if where is None or not loops:
            if where_is_filled(text):
                raise _Open(FILLED, here)
            yield _equal(statement, table)
            return
        if len({(id(one.func), one.handed) for one in loops}) != 1:
            raise _Open(FILLED, here)
        func, name = loops[0].func, loops[0].handed
        if not self._only_read(func, name):
            raise _Open(CHANGED, here)
        handed = sorted(self._handed(self._key_of(func), name, rests, ()))
        if not handed:  # its callers are called by themselves alone
            raise _Open(CALLERS, here)
        for keys in handed:
            said = text  # the text of these keys, read anew: only so has each term its place among the others
            for (start, end), loop in reversed(list(zip(parts, loops, strict=True))):
                terms = _terms(self._written(loop, keys), loop)
                if not terms:
                    said = ""
                    break
                before, after = _joined_by(text[start + 1 : end - 1])
                said = said[:start] + before + " AND ".join(terms) + after + said[end:]
            if where_is_filled(said):
                raise _Open(FILLED, here)
            yield _equal(read_statement(statement.key, said, (), lambda _column: None), table) if said else frozenset()

    # --- the loop ---------------------------------------------------------------------------------------------------

    def _loop_of(self, run: SiteKey, statement: Statement, part: tuple[int, int]) -> _Loop:
        """The loop of the run's def that writes all of *part* of the text, which is made of its terms, none cut."""
        call = self.flow._expr(run.span)
        func, at = self.flow._enclosing_scope(call), pathcond.site_of(call)
        spans = [one.span for one in statement.text_spans
                 if part[0] <= one.at.start < part[1] and one.kind == "literal"]  # fmt: skip
        here = _place(run.span)
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            raise _Open(FILLED, here)
        inside = [one for one in C.own_nodes(func) if isinstance(one, ast.For) and all(
            span is not None and span.module == run.span.module and _within(span, one) for span in spans)]  # fmt: skip
        if not inside:
            raise _Open(FILLED, here)
        node = max(inside, key=lambda one: (one.lineno, one.col_offset))
        handed, key = _over(node)
        texts = {one.target.id for one in ast.walk(node) if isinstance(one, ast.AugAssign) and isinstance(
            one.target, ast.Name) and any(span is not None and _within(span, one) for span in spans)}  # fmt: skip
        if handed is None or key is None or handed not in C.parameter_names(func) or len(texts) != 1:
            raise _Open(FILLED, here)
        loop = _Loop(func, node, handed, key, texts.pop())
        if node.orelse or not _comes_whole(node, at, func):
            raise _Open(LOOP, _line(run, node))
        term = re.escape(_AND.sub(" ", self._written(loop, ("{}",))).strip())
        passes = rf"\s*(?:AND\s+)?{term}(?:\s+(?:AND\s+)?{term})*(?:\s+AND)?\s*"  # each way of a turn, run together
        if re.fullmatch(passes, statement.text[part[0] + 1 : part[1] - 1], re.IGNORECASE) is None:
            raise _Open(FILLED, here)
        return loop

    def _written(self, loop: _Loop, keys: Sequence[str]) -> str:
        """What *loop* adds to its text for a dict of *keys*, its body run on them."""
        node, module = loop.node, self._key_of(loop.func).module.path
        declared = {name for one in ast.walk(loop.func) if isinstance(one, (ast.Global, ast.Nonlocal))
                    for name in one.names}  # fmt: skip
        names = [one for one in ast.walk(node) if isinstance(one, ast.Name)]
        # what stood in the text before the loop is not known here: a loop that reads it is not run
        if any(one.id in declared or (one.id == loop.text and isinstance(one.ctx, ast.Load)) for one in names) or any(
                isinstance(one, _NOT_PLAIN) for one in ast.walk(node)):  # fmt: skip
            raise _Open(LOOP, f"{module}:{node.lineno}")
        env: dict[str, object] = {**self._before(loop), loop.text: ""}
        for key in keys:
            env = {name: value for name, value in env.items() if name not in _names_of(node.target)}
            env[loop.key] = key
            self._run(node.body, env, loop.text, module)
        return str(env[loop.text])

    def _before(self, loop: _Loop) -> dict[str, object]:
        """The constants that the def's names hold where the loop begins, those it reads: ``useAND = False``."""
        found: dict[str, object] = {}
        plain, _other = flagways.plain_bindings(loop.func)
        for name in {one.id for one in ast.walk(loop.node) if isinstance(one, ast.Name)} & set(plain):
            by = plain[name]
            values = {by.get(one) for one in reaching(loop.node, [loop.func.args, *by])}
            value = values.pop() if len(values) == 1 else None
            if value is not None:
                found[name] = value[1]
        return found

    def _run(self, body: Sequence[ast.stmt], env: dict[str, object], text: str, module: str) -> None:
        """Run *body* on *env*, the strings and constants known.  A turn that a ``continue`` or a ``break`` ends is not
        read: the record has a text without it then, which asks for nothing."""
        for one in body:
            if isinstance(one, ast.If) and isinstance(told := pathcond.decided(one.test, env), bool):
                self._run(one.body if told else one.orelse, env, text, module)
            elif isinstance(one, (ast.Assign, ast.AnnAssign)):
                value = _said(one.value, env)
                for target in one.targets if isinstance(one, ast.Assign) else [one.target]:
                    for name in _names_of(target):
                        if name == text:
                            raise _Open(LOOP, f"{module}:{one.lineno}")
                        env.pop(name, None)
                        if value is not None and isinstance(target, ast.Name):
                            env[name] = value
            elif isinstance(one, ast.AugAssign):
                if isinstance(one.target, ast.Name):
                    value, before = _said(one.value, env), env.pop(one.target.id, None)
                    if isinstance(one.op, ast.Add) and value is not None and isinstance(before, str):
                        env[one.target.id] = before + value
                    elif one.target.id == text:
                        raise _Open(LOOP, f"{module}:{one.lineno}")
            elif not isinstance(one, (ast.Expr, ast.Pass)):
                raise _Open(LOOP, f"{module}:{one.lineno}")

    # --- the keys ---------------------------------------------------------------------------------------------------

    def _handed(self, key: DefKey, name: str, rests: _Rests, under_way: tuple[tuple[DefKey, str], ...]
                ) -> set[tuple[str, ...]]:  # fmt: skip
        """The keys of each dict that a call hands the parameter *name* of *key*, in their order."""
        callers = self.sites.callers_of(key)
        if not callers.complete:
            raise _Open(CALLERS, f"{key.qualname}: {', '.join(callers.stops)}")
        rests.premises.add((CALLERS_SEEN, self._callers_seen))
        rests.premises.update((one, self.sites.premise_status.get(one)) for one in callers.premises)
        rests.premises.update((premise_key(one) or one, ASSUMED if premise_key(one) else None)
                              for one in callers.closed_by if is_assumption(one))  # fmt: skip
        found: set[tuple[str, ...]] = set()
        for call in callers.calls:
            site, at = call.site.site, _place(call.site.site.span)
            try:
                given = self.flow.arguments_at(site, key, call.via, launched=call.launched).get(name)
            except ViewError:
                given = None
            if given is None or given.how != "filled" or given.expr is None:
                raise _Open(KEYS, at)
            rests.calls.add(site)
            value = self.flow._expr(given.expr)
            if isinstance(value, ast.Dict):
                keys = [one.value if isinstance(one, ast.Constant) else None for one in value.keys]
                said = [one for one in keys if isinstance(one, str)]
                if len(said) != len(keys):
                    raise _Open(KEYS, at)
                found.add(tuple(dict.fromkeys(said)))
                continue
            func = self.flow._enclosing_scope(value)
            if not isinstance(value, ast.Name) or not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)) or (
                    value.id not in C.parameter_names(func)):  # fmt: skip
                raise _Open(KEYS, at)
            if not self._only_read(func, value.id, value) or (_again(value) and len(_ways(call.site)) != 1):
                raise _Open(CHANGED, at)
            way = (self._key_of(func), value.id)
            if way not in under_way:  # a def that calls itself hands on what it was handed
                found |= self._handed(*way, rests, (*under_way, way))
        return found

    def _only_read(self, func: _Function, name: str, handed: Optional[ast.Name] = None) -> bool:
        """Whether *func* does nothing with its parameter *name* but read it, *handed* apart: no binding, and each use
        of the name one of a closed list that keeps the dict as it is and gives it to nobody."""
        plain, other = flagways.plain_bindings(func)
        names = [one for one in ast.walk(func) if isinstance(one, ast.Name)]
        if name in plain or name in other or any(one.id in _BY_ANY_NAME for one in names):
            return False
        return all(one is handed or (self.flow._enclosing_scope(one) is func and _reads(one))
                   for one in names if one.id == name)  # fmt: skip

    def _key_of(self, func: _Function) -> DefKey:
        key = self.flow.function_of(self.flow._span(func.body[0]))
        assert key is not None
        return key


def _ways(site: CallSite) -> set[Optional[DefKey]]:
    """The defs a call at *site* may run; None for one not known."""
    known: set[Optional[DefKey]] = {target.def_ for one in site.outcomes for target in one.targets}
    return known | {None for one in site.outcomes if not one.targets or one.open}


def _again(node: ast.AST) -> bool:
    """Whether its def may come to *node* more than once: what it hands on then may be back from another callee."""
    return any(isinstance(up, _TURNS) for up in pathcond.ancestors(node))


def _place(span: Any) -> str:
    return f"{span.module.path}:{span.line}"


def _line(run: SiteKey, node: ast.stmt) -> str:
    return f"{run.span.module.path}:{node.lineno}"


def _within(span: Any, node: ast.stmt) -> bool:
    return (node.lineno, node.col_offset) <= (span.line, span.col) and (
        span.end_line, span.end_col) <= (node.end_lineno or 0, node.end_col_offset or 0)  # fmt: skip


def _equal(statement: Statement, table: TableKey) -> frozenset[tuple[ColumnKey, str]]:
    """The terms ``column = :bind`` of *table* that every row *statement* takes meets: those on the ``AND`` chain of its
    WHERE's tree.  What the tree leaves out stands beside it, with no entry, and not at its place (sqltext.left_out)."""
    found: set[tuple[ColumnKey, str]] = set()
    for item in statement.where.items:
        for path, leaf in _leaves(item) if item.entry else ():
            if leaf.op == "=" and leaf.column is not None and leaf.column.table == table and _on_chain(item, path):
                said = [statement.text[one.at.start : one.at.end] for one in leaf.values if one.at is not None]
                found.update((leaf.column, one) for one in said if re.fullmatch(r":\w+", one))
    return frozenset(found)


def _terms(text: str, loop: _Loop) -> list[str]:
    """The terms of what *loop* wrote, ``key=:bind`` each."""
    if not text.strip():
        return []
    if _TERMS.fullmatch(text) is None:
        raise _Open(LOOP, f"line {loop.node.lineno}: {text.strip()}")
    return [one.group() for one in re.finditer(_TERM, text)]


def _joined_by(part: str) -> tuple[str, str]:
    """What stands before the first term of *part*, and after its last: blanks, and an AND."""
    ends = re.fullmatch(r"(\s*(?:AND\s+)?).*?((?:\s+AND)?\s*)", part, re.IGNORECASE)
    assert ends is not None
    return ends.group(1), ends.group(2)


def _over(node: ast.For) -> tuple[Optional[str], Optional[str]]:
    """The name of the dict that *node* takes the keys of, and its name for one."""
    of, target = node.iter, node.target
    if isinstance(of, ast.Name):
        return of.id, target.id if isinstance(target, ast.Name) else None
    if not (isinstance(of, ast.Call) and not of.args and not of.keywords and isinstance(of.func, ast.Attribute)
            and isinstance(of.func.value, ast.Name)):  # fmt: skip
        return None, None
    if of.func.attr == "items" and isinstance(target, ast.Tuple) and len(target.elts) == 2:
        target = target.elts[0]
    elif of.func.attr != "keys":
        return None, None
    return of.func.value.id, target.id if isinstance(target, ast.Name) else None


def _comes_whole(loop: ast.For, at: ast.AST, func: _Function) -> bool:
    """Whether the run at the statement *at* stands beside *loop*, not in it, and where no raise out of the loop leads:
    in every ``with`` around the loop, and in the same part of every ``try`` around it, or its ``else``."""
    if _part(loop, at):
        return False
    for up in pathcond.ancestors(loop):
        if up is func:
            break
        there, here = _part(up, at), _part(up, loop)
        if isinstance(up, (ast.With, ast.AsyncWith)) and not there:
            return False
        if hasattr(up, "handlers") and there != here and (here, there) != ("body", "orelse"):
            return False
    return True


def _part(up: ast.AST, node: ast.AST) -> str:
    """The part of the statement *up* that holds *node*; "" where none does."""
    path = [node, *pathcond.ancestors(node)]
    return next((name for name, value in ast.iter_fields(up) if isinstance(value, list)
                 and any(one is two for one in value for two in path)), "")  # fmt: skip


def _names_of(target: ast.expr) -> list[str]:
    """The names that a binding of *target* binds."""
    return [one.id for one in ast.walk(target) if isinstance(one, ast.Name) and not isinstance(one.ctx, ast.Load)]


def _said(value: Optional[ast.expr], env: Mapping[str, object]) -> Any:
    """The string or the constant that *value* gives, by what *env* knows; None where that is not known, or None."""
    if isinstance(value, ast.Constant):
        return value.value
    if isinstance(value, ast.Name):
        return env.get(value.id)
    if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add):
        sides = _said(value.left, env), _said(value.right, env)
        return "".join(sides) if all(isinstance(one, str) for one in sides) else None
    if isinstance(value, ast.JoinedStr):
        parts = [_said(one.value, env) if isinstance(one, ast.FormattedValue) and one.conversion == -1
                 and one.format_spec is None else _said(one, env) for one in value.values]  # fmt: skip
        return "".join(parts) if all(isinstance(one, str) for one in parts) else None
    return None


def _reads(name: ast.Name) -> bool:
    """Whether the use *name* of a dict reads it, changes nothing of it and hands it to nobody."""
    up: Any = getattr(name, "parent", None)
    if isinstance(up, ast.Attribute):
        call = getattr(up, "parent", None)
        return up.attr in _READS and isinstance(call, ast.Call) and call.func is up
    if isinstance(up, ast.Compare):
        if len(up.ops) > 1:
            return False
        (op,), other = up.ops, up.comparators[0] if up.left is name else up.left
        if isinstance(op, (ast.Eq, ast.NotEq)):
            return isinstance(other, (ast.Constant, ast.Dict))  # another's __eq__ would be handed it
        return isinstance(op, (ast.Is, ast.IsNot)) or (isinstance(op, (ast.In, ast.NotIn)) and up.left is other)
    if isinstance(up, ast.Call):
        return isinstance(up.func, ast.Name) and up.func.id in _BUILTINS and is_the_builtin(up.func, up.func.id)
    if isinstance(up, ast.Subscript):
        return up.value is name and isinstance(up.ctx, ast.Load)
    if isinstance(up, (ast.For, ast.comprehension)):
        return up.iter is name
    if isinstance(up, ast.FormattedValue):
        return True
    while isinstance(up, ast.BoolOp):
        up = getattr(up, "parent", None)
    return isinstance(up, (ast.If, ast.While)) or (isinstance(up, ast.UnaryOp) and isinstance(up.op, ast.Not))
