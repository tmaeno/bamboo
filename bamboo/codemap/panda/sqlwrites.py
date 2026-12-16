"""The SQL Writes: what each row-writing statement a call runs writes (spec v0.45.3 11.1 Write; M2 step 3, R760-R761).

One Write per (run, write statement, set): the run's call is its site (a deferred run's stays at the run until step 5
moves it to the put), the statement its ``statement``, the set's column its ``columns`` and table.  A run that may run
one of several texts has each text's Writes; the Writes with the same ``statement`` are each other's co-writes (a site
holds alternatives that do not happen together), so an SQL Write carries no co_writes of its own (R760 1).

- kind: update / insert / delete / merge, ``copy`` for an INSERT ... SELECT; ``many`` for a run by executemany.
- value (7.3, R760 1 / 6): a bind is runtime with its ``bind`` as the text names it (its value read later, the
  BindReader); a literal
  is literal; an expression is runtime with its text, a database clock (CURRENT_DATE, SYSDATE, CURRENT_TIMESTAMP,
  SYSTIMESTAMP, LOCALTIMESTAMP, NOW()) with ``clock`` "db" and ``offset`` its added term; a column is runtime with
  it.
- if_changed: the set stands in a repeated part of the text (SetItem.may: the census's changed columns, a loop).
- Open, fail-closed (role ``open``, no column: every column of its table): a SET whose column is a hole (``{}=``,
  R761 B), an INSERT's column list with a hole (R763 2), a SET form the reader does not read (``SET (a, b) = (SELECT ...)``), a MERGE (its clauses not read), an
  INSERT with no column list on a table the DDL does not hold.  A table the text names by a hole is read from the
  filling parameter's default where every call passes none and the callers are every one (R767 2); else the Write is
  open with no table, which writers_of reads as every table.  An INSERT with no column list on a known table writes
  each of its DDL columns (d4's premise: it leaves no column unset).  ``UPDATE ... SET WHERE`` (an empty changed set)
  writes nothing: the DB refuses the text.
- A DELETE is one Write on its table with no column: it ends the row.
- persisted_by / persisted_open are empty: an SQL Write is its own flush.
- records_history (W7, R760 7, R762 4): the call sites in the Write's scope whose callees reach, within four hops and
  2,000 definitions, a recorder -- a function running an INSERT into an attribute-history table (HISTORY_TABLES; spec
  1.4's HistoryOf at M3).  [] reads "no recorder known": a walk cut short (an open call, the cap, the depth) leaves
  it as found.
"""

from __future__ import annotations

import ast
import re
from typing import Any, Callable, Iterable, Optional, Union

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.keys import DefKey, ModuleBody, SiteKey, StmtKey
from bamboo.codemap.panda.writes import Write, WriteValue
from bamboo.codemap.sql import statement as sqlstatement
from bamboo.codemap.sql import text as sqltext
from bamboo.codemap.sql.keys import StatementKey, TableKey
from bamboo.codemap.sql.statement import SetItem, Statement

WRITE_OPS = ("insert", "update", "delete", "merge")
MANY_RUNNERS = ("executemany", "executemanySQL")
#: The tables that keep an attribute's history (jobs_statuslog: JobSpec.jobStatus; tasks_statuslog: JediTaskSpec.status).
#: JEDI_Job_Retry_History is a retry log, not an attribute's history.
HISTORY_TABLES = ("jobs_statuslog", "tasks_statuslog")
HISTORY_DEPTH = 4
HISTORY_CAP = 2000

_CLOCK = re.compile(r"^\s*(current_date|sysdate|current_timestamp|systimestamp|localtimestamp|now\s*\(\s*\))\s*"
                    r"(?:([-+])\s*(.+?))?\s*$", re.I | re.S)  # fmt: skip
_EMPTY_SET = re.compile(r"\bset\s+where\b", re.I)
_HOLE_COLUMN = re.compile(r"\{\}\s*=")
_COPY = re.compile(r"^\s*insert\s+into\s+\S+\s*(\([^)]*\))?\s*select\b", re.I | re.S)
_MARKS = re.compile(f"[{sqltext.REPEAT_OPEN}{sqltext.REPEAT_CLOSE}]")
#: A write whose table the text names by a hole (``INSERT INTO {}``), not a schema (``{}.T``).
_TABLE_HOLE = re.compile(r"\s*(insert\s+into|update|delete\s+from)\s+\{\}(?![\w.$#])", re.I)
_TABLE_NAME = re.compile(r"[A-Za-z_$#][\w$#]*(\.[A-Za-z_$#][\w$#]*)?")


class SqlWriteBuilder:
    """The SQL Writes of one build.  *view*: the FlowView (statement_of, function_of); *statements*: the Statement
    records by key; *runs*: the run records; *many*: the sites run by executemany; *table_columns*: a table's DDL
    columns (empty where the DDL does not hold it); *calls_from*: a scope's CallSite records (core.view Sites)."""

    def __init__(self, view: Any, statements: dict[StatementKey, Statement], runs: Iterable[Any], many: set[SiteKey],
                 table_columns: Callable[[str], frozenset[str]],
                 calls_from: Optional[Callable[[Any], list[Any]]] = None,
                 callers_of: Optional[Callable[[DefKey], Any]] = None) -> None:  # fmt: skip
        self.view = view
        self.statements = statements
        self.runs = list(runs)
        self.many = many
        self.table_columns = table_columns
        self.calls_from = calls_from
        self.callers_of = callers_of
        self._recorders: Optional[set[DefKey]] = None
        self._history: dict[Any, tuple[SiteKey, ...]] = {}

    def writes(self) -> list[Write]:
        out: list[Write] = []
        for run in self.runs:
            scope = self._scope(run.site)
            for key in run.statements:
                statement = self.statements.get(key)
                if statement is None or statement.op not in WRITE_OPS:
                    continue
                out.extend(self._of(run.site, scope, key, statement))
        return out

    def _scope(self, site: SiteKey) -> Union[DefKey, ModuleBody]:
        try:
            func = self.view.function_of(self.view.statement_of(site.span))
        except Exception:  # noqa: BLE001 -- a site the view does not place
            func = None
        return func if func is not None else ModuleBody(site.span.module)

    def _of(self, site: SiteKey, scope: Union[DefKey, ModuleBody], key: StatementKey, statement: Statement) -> list[Write]:
        many = site in self.many
        history = self._records_history(scope)
        marked, used, sets = statement.text, statement.tables, statement.sets
        if not used:
            filled = self._filled(statement, scope)
            if filled is not None:
                marked, used, sets = filled  # the table's hole read as the filling parameter's default (R767 2)
        text = _MARKS.sub("", marked)
        tables = [one.table for one in used]
        table = tables[0] if tables else None
        op = statement.op
        kind = "copy" if op == "insert" and _COPY.search(text) else op

        def write(columns: tuple, value: WriteValue, role: Optional[str] = None, on: Optional[TableKey] = None,
                  if_changed: bool = False) -> Write:  # fmt: skip
            return Write(site, scope, None, None, kind, value, None, role, None, many, columns, on or table,
                         records_history=history, statement=key, if_changed=if_changed,
                         persisted_open=())  # fmt: skip

        out: list[Write] = []
        if op == "delete":
            return [write((), WriteValue("runtime"))]
        if op == "merge":
            return [write((), WriteValue("runtime"), "open", one) for one in tables] or [write((), WriteValue("runtime"), "open")]
        for one in sets:
            out.append(write((one.column,), _value(marked, one), None, one.column.table, one.may))
        set_part = _set_part(text) if op == "update" else ""
        if op == "update" and _HOLE_COLUMN.search(set_part):
            out.append(write((), WriteValue("runtime"), "open"))  # a column the text does not name (R761 B)
        if op == "insert" and "{}" in _column_list(text):
            out.append(write((), WriteValue("runtime"), "open"))  # an INSERT's column list with a hole (R763 2)
        if not sets:
            if op == "update" and _EMPTY_SET.search(text):
                return out  # the empty changed set: no column, the DB refuses the text
            if op == "insert" and table is not None and not _COPY.search(text):
                columns = sorted(self.table_columns(table.name))
                if columns:
                    from bamboo.codemap.sql.keys import ColumnKey

                    return [write((ColumnKey(table, one),), WriteValue("runtime")) for one in columns]
            out.append(write((), WriteValue("runtime"), "open"))  # a write the reader does not read
        return out

    # --- a table named by a parameter's default (R767 2) ---

    def _filled(self, statement: Statement, scope: Any) -> Optional[tuple[str, tuple, tuple[SetItem, ...]]]:
        """The text, tables and sets of a write whose text names its table by a hole (``f"INSERT INTO {tablename}
        "``), the hole filled with the filling parameter's default and the text read again as the statement reader
        reads one -- where the hole is a bare parameter of the run's own function (its one reaching binding), whose
        default is a constant table name, and every call into the function leaves it to that default (callers_of
        complete, arguments_at ``default`` at each); else None: the Write stays open with no table, every table."""
        lead = _TABLE_HOLE.match(statement.text)
        if lead is None or not isinstance(scope, DefKey) or self.callers_of is None:
            return None
        hole = [one for one in statement.text_spans if one.kind == "hole" and one.at.start == lead.end() - 2]
        before = [one.span for one in statement.text_spans if hole and one.kind == "literal"
                  and one.span is not None and one.at.end == hole[0].at.start]  # fmt: skip
        name = self._filling_parameter(before[0], lead.group(1), scope) if len(before) == 1 else None
        if name is None:
            return None
        default = self._constant_default(scope, name)
        if default is None or not self._every_call_leaves(scope, name):
            return None
        text, used, sets = sqlstatement.filled(
            statement.text[: hole[0].at.start] + default + statement.text[hole[0].at.end :], lambda column: None
        )
        return (text, used, sets) if len(used) == 1 else None

    def _filling_parameter(self, span: Any, keyword: str, scope: DefKey) -> Optional[str]:
        """The parameter of *scope* an f-string fills right after *keyword*, in the statement (or expression) at
        *span* that wrote the text before the hole -- a bare name whose one reaching binding is *scope*'s parameter;
        else None (a name bound again, a closure's, another function's)."""
        try:
            node: ast.AST = self.view._stmt(span)
        except Exception:  # noqa: BLE001 -- an expression's span, not a statement's
            try:
                node = self.view._expr(span)
            except Exception:  # noqa: BLE001 -- a span the view does not hold
                return None
        names = [one for joined in ast.walk(node) if isinstance(joined, ast.JoinedStr)
                 for one in [_filled_after(joined, keyword)] if one is not None]  # fmt: skip
        record = self.view.index.records.get(scope)
        if len(names) != 1 or record is None:
            return None
        try:
            read = self.view.expr_of(span_of(span.module, names[0]))
            binding = read.binding if isinstance(read, E.Name) else None
            value = self.view.value_of(binding) if binding is not None and binding.stmt == record.span else None
        except Exception:  # noqa: BLE001 -- a name the view does not read
            return None
        return binding.name if binding is not None and getattr(value, "kind", None) == "parameter" else None

    def _constant_default(self, scope: DefKey, name: str) -> Optional[str]:
        """*scope*'s parameter *name*'s default, where it is a constant table name (``"ATLAS_PANDA.Datasets"``)."""
        param = next((one for one in self.view.params_of(scope) if one.name == name), None)
        try:
            node = self.view._expr(param.default) if param is not None and param.default is not None else None
        except Exception:  # noqa: BLE001
            return None
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and _TABLE_NAME.fullmatch(node.value):
            return node.value
        return None

    def _every_call_leaves(self, scope: DefKey, name: str) -> bool:
        """Whether every call into *scope* is known (callers_of complete, at least one) and leaves *name* to its
        default, as Python binds the call (arguments_at: positional, keyword, ``*`` / ``**`` spreads, the via)."""
        callers = self.callers_of(scope) if self.callers_of is not None else None
        if callers is None or not callers.complete or not callers.calls:
            return False
        for caller in callers.calls:
            try:
                bound = self.view.arguments_at(caller.site.site, scope, caller.via, launched=caller.launched)
            except Exception:  # noqa: BLE001 -- a call the view does not bind
                return False
            if getattr(bound.get(name), "how", None) != "default":
                return False
        return True

    # --- records_history ---

    def _records_history(self, scope: Any) -> tuple[SiteKey, ...]:
        """The call sites of *scope* whose callees reach a recorder (R762 4: [] is "no recorder known")."""
        if scope in self._history:
            return self._history[scope]
        found: tuple[SiteKey, ...] = ()
        if self.calls_from is not None and isinstance(scope, DefKey):
            recorders = self._recorder_set()
            found = tuple(dict.fromkeys(call.site for call in self.calls_from(scope) if self._reaches(call, recorders)))
        self._history[scope] = found
        return found

    def _reaches(self, call: Any, recorders: set[DefKey]) -> bool:
        """Whether *call* reaches a recorder within HISTORY_DEPTH hops and HISTORY_CAP definitions."""
        seen: set[DefKey] = set()
        todo: list[tuple[Any, int]] = [(call, 1)]
        while todo:
            one, depth = todo.pop()
            for outcome in one.outcomes:
                for target in outcome.targets:
                    callee = target.def_
                    if callee in recorders:
                        return True
                    if callee in seen or len(seen) >= HISTORY_CAP:
                        continue
                    seen.add(callee)
                    if depth < HISTORY_DEPTH and self.calls_from is not None:
                        todo.extend((inner, depth + 1) for inner in self.calls_from(callee))
        return False

    def _recorder_set(self) -> set[DefKey]:
        if self._recorders is None:
            found: set[DefKey] = set()
            for run in self.runs:
                for key in run.statements:
                    statement = self.statements.get(key)
                    if (statement is not None and statement.op == "insert"
                            and any(one.table.name in HISTORY_TABLES for one in statement.tables[:1])):  # fmt: skip
                        scope = self._scope(run.site)
                        if isinstance(scope, DefKey):
                            found.add(scope)
            self._recorders = found
        return self._recorders


def _column_list(text: str) -> str:
    """An INSERT's column list: the parenthesized names after its table, or "" where it names none."""
    match = re.search(r"\binsert\s+into\s+\S+?\s*\(([^)]*)\)", text, re.I | re.S)
    return match.group(1) if match else ""


def _filled_after(node: ast.JoinedStr, keyword: str) -> Optional[ast.Name]:
    """The bare name an f-string fills right after *keyword* (``f"INSERT INTO {tablename} ..."``), else None."""
    words = keyword.lower().split()
    for before, part in zip(node.values, node.values[1:]):  # noqa: B905 -- pairs of neighbours
        if (isinstance(before, ast.Constant) and isinstance(before.value, str)
                and before.value.lower().split()[-len(words):] == words and before.value[-1:].isspace()
                and isinstance(part, ast.FormattedValue) and isinstance(part.value, ast.Name)
                and part.conversion == -1 and part.format_spec is None):  # fmt: skip
            return part.value
    return None


def _set_part(text: str) -> str:
    match = re.search(r"\bset\b(.*?)(\bwhere\b|$)", text, re.I | re.S)
    return match.group(1) if match else ""


def _value(marked: str, one: SetItem) -> WriteValue:
    """The WriteValue of a set, by its kind (R760 6 (a)), off the text its spans are of."""
    text = marked[one.value.start : one.value.end] if one.value is not None else ""
    text = _MARKS.sub("", text).strip()
    if one.kind == "bind":
        return WriteValue("runtime", bind=text or None)  # as the text names it (":jobStatus"), the varMap's key
    if one.kind == "literal":
        quoted = one.value is not None and one.value.start > 0 and marked[one.value.start - 1] == "'"
        constant = E.Constant(text, "str") if quoted else _literal(text)
        if constant is not None:
            return WriteValue("literal", constant)
        return WriteValue("runtime", E.Other("SQL", text))
    clock = _CLOCK.match(text)
    if clock is not None:
        offset: Optional[E.Expr] = None
        if clock.group(2):
            offset = E.Other("SQL", f"{clock.group(2)}{clock.group(3).strip()}")
        return WriteValue("runtime", E.Other("SQL", text), clock="db", offset=offset)
    return WriteValue("runtime", E.Other("SQL", text) if text else None)


def _literal(text: str) -> Optional[E.Constant]:
    """A SQL literal as a Constant: a quoted string, a number, NULL; else None."""
    if len(text) >= 2 and text[0] == text[-1] == "'":
        return E.Constant(text[1:-1].replace("''", "'"), "str")
    if text.upper() == "NULL":
        return E.Constant(None, "none")
    try:
        number = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return None
    if isinstance(number, bool) or not isinstance(number, (int, float)):
        return None
    return E.Constant(number, "int" if isinstance(number, int) else "float")


def tableless_sites(writes: Iterable[Write]) -> list[str]:
    """Where the SQL Writes whose table is not read run (``path:line``, sorted): each opens every class's columns
    (writes.on_tables), so the build warns on any (R772 4)."""
    found = set()
    for one in writes:
        if one.statement is not None and one.table is None:
            at = one.site.span if isinstance(one.site, SiteKey) else one.site
            found.add(f"{at.module.path}:{at.line}")
    return sorted(found)


def many_sites(runs: Iterable[tuple[ast.AST, ast.AST, Any]], span_of: Callable[[Any, ast.AST], Any]) -> set[SiteKey]:
    """The sites of the runs whose call is an executemany (the corpus_runs triples)."""
    out: set[SiteKey] = set()
    for _func, call, module in runs:
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr in MANY_RUNNERS:
            out.add(SiteKey(span_of(module, call), "call"))
    return out


__all__ = ["HISTORY_TABLES", "SqlWriteBuilder", "many_sites", "tableless_sites", "StmtKey"]
