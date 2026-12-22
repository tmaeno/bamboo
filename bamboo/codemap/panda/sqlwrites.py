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
- changed_set: that part is the spec object's own changed columns (``bindUpdateChangesExpression``), the names its
  changed set holds when the statement is made; an if_changed Write without it is a loop's or a computed column's
  (R1675 4).
- A SET whose column is a hole (``{}=``, R761 B) writes the columns the hole's name may be, each if_changed, its value
  runtime (panda.columnnames; M3 row 3).
- Open, fail-closed (role ``open``, no column: every column of its table): such a SET whose names are not every one, an
  INSERT's column list with a hole (R763 2), a SET form the reader does not read (``SET (a, b) = (SELECT ...)``), a
  MERGE (its clauses not read), an INSERT with no column list on a table the DDL does not hold.  A table the text names
  by a hole is read from the filling parameter's default where every call passes none and the callers are every one
  (R767 2); else the Write is open with no table, which writers_of reads as every table.  An INSERT with no column list
  on a known table writes each of its DDL columns (d4's premise: it leaves no column unset).  ``UPDATE ... SET WHERE``
  (an empty changed set) writes nothing: the DB refuses the text.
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
from collections import Counter
from dataclasses import replace
from typing import Any, Callable, Collection, Iterable, Optional, Union

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.keys import DefKey, ModuleBody, SiteKey, Span, StmtKey
from bamboo.codemap.panda.columnmethods import apply_kinds, flush_kinds
from bamboo.codemap.panda.columnnames import ColumnNames
from bamboo.codemap.panda.writes import BindValues, Write, WriteValue
from bamboo.codemap.sql import statement as sqlstatement
from bamboo.codemap.sql import text as sqltext
from bamboo.codemap.sql.keys import ColumnKey, StatementKey, TableKey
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
#: One item of a SET whose column is computed and whose value holds no comma: ``merge{}=:{}``, ``{}={}+{}``.
_HOLE_ITEM = re.compile(r"\s*[\w$#]*\{\}\s*=[^,()]*$")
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
                 callers_of: Optional[Callable[[DefKey], Any]] = None,
                 changed_at: Collection[Span] = ()) -> None:  # fmt: skip
        #: the calls whose text is an object's changed columns (ColumnMethods.changed_at)
        self.changed_at = changed_at
        self.view = view
        self.statements = statements
        self.runs = list(runs)
        self.many = many
        self.table_columns = table_columns
        self.calls_from = calls_from
        self.callers_of = callers_of
        #: the names a computed column may have (M3 row 3); None without the CallSites
        self.columns = ColumnNames(view, calls_from, callers_of) if calls_from is not None and callers_of is not None \
            else None  # fmt: skip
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
                  if_changed: bool = False, changed_set: bool = False) -> Write:  # fmt: skip
            return Write(site, scope, None, None, kind, value, None, role, None, many, columns, on or table,
                         records_history=history, statement=key, if_changed=if_changed, persisted_open=(),
                         changed_set=changed_set)  # fmt: skip

        out: list[Write] = []
        if op == "delete":
            return [write((), WriteValue("runtime"))]
        if op == "merge":
            return [write((), WriteValue("runtime"), "open", one) for one in tables] or [write((), WriteValue("runtime"), "open")]
        for one in sets:
            out.append(write((one.column,), _value(marked, one), None, one.column.table, one.may,
                             one.may and self._of_the_changed_set(statement, one)))  # fmt: skip
        set_part = _set_part(text) if op == "update" else ""
        if op == "update" and _HOLE_COLUMN.search(set_part):
            named, closed = self._computed(statement, table)
            out.extend(write((one,), WriteValue("runtime"), None, one.table, True) for one in named)
            if not closed:
                out.append(write((), WriteValue("runtime"), "open"))  # a column the text does not name (R761 B)
            elif not sets and all(_HOLE_ITEM.match(one) for one in set_part.strip().strip(",").split(",")):
                return out  # the SET is its computed columns alone, every name read: nothing of it is left unread
        if op == "insert" and "{}" in _column_list(text):
            out.append(write((), WriteValue("runtime"), "open"))  # an INSERT's column list with a hole (R763 2)
        if not sets:
            if op == "update" and _EMPTY_SET.search(text):
                return out  # the empty changed set: no column, the DB refuses the text
            if op == "insert" and table is not None and not _COPY.search(text):
                columns = sorted(self.table_columns(table.name))
                if columns:
                    return [write((ColumnKey(table, one),), WriteValue("runtime")) for one in columns]
            out.append(write((), WriteValue("runtime"), "open"))  # a write the reader does not read
        return out

    def _of_the_changed_set(self, statement: Statement, one: SetItem) -> bool:
        """Whether every place the SET part of an UPDATE names the column of the set *one*, one in a repeated part
        (SetItem.may), was written by a call giving an object's changed columns."""
        if statement.op != "update" or not self.changed_at:
            return False
        part = _set_part(statement.text)
        start = statement.text.find(part) if part else -1
        named = re.compile(rf"(?<![\w$#.:]){re.escape(one.column.column)}\s*=", re.I)
        places = [start + found.start() for found in named.finditer(part)] if start >= 0 else []
        return bool(places) and all(
            any(piece.span in self.changed_at for piece in statement.text_spans
                if piece.span is not None and piece.at.start <= place < piece.at.end)
            for place in places)  # fmt: skip

    def _computed(self, statement: Statement, table: Optional[TableKey]) -> tuple[list[ColumnKey], bool]:
        """The columns *statement*'s SET may name by its holes, and whether they are every one (panda.columnnames).  A
        name the table has no column for is none: the database refuses the statement.  Where the DDL does not hold the
        table, every name stays."""
        read = self.columns.of_statement(statement) if self.columns is not None and table is not None else None
        if read is None or table is None:
            return [], False
        held = self.table_columns(table.name)
        names = {one.lower() for one in read.names}
        return [ColumnKey(table, one) for one in sorted(names & held if held else names)], read.closed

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


# --- the bind stand-in's closure rule (M2 step 3b, R773 / R775) ---

#: The calls that read a dict handed them as an argument and do not change it: the DB runners and str / repr / len
#: (R778 / R779: the names the closed lists' dicts reach on the pins).  Matched by the callee's name, not its resolved
#: definition: the premise "a callee named execute / executemany / executemanySQL only reads the dict it is handed"
#: (the DB runner's contract) -- a writer of that name would leave a list closed (the stated limit).  The bind
#: stand-in's closure rule allows the dict only there among calls.
DICT_READERS = frozenset({"execute", "executemany", "executemanySQL", "str", "repr", "len"})
#: The methods of a dict that do not change it.
DICT_READ_METHODS = frozenset({"get", "keys", "items", "values", "copy", "__contains__"})
_NESTED = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef, ast.ListComp, ast.SetComp, ast.DictComp,
           ast.GeneratorExp)  # fmt: skip


def _dict_display(node: Optional[ast.AST]) -> bool:
    return (isinstance(node, ast.Dict) and None not in node.keys) or (
        isinstance(node, ast.Call) and getattr(node.func, "id", "") == "dict" and not node.args and not node.keywords)


def dict_let_out(func: ast.AST, call: ast.Call,
                 reaching: Optional[Callable[[ast.Name], Optional[tuple[Any, ...]]]] = None,
                 binder: Optional[Callable[[Any], Optional[ast.AST]]] = None) -> Optional[str]:  # fmt: skip
    """Why the dict *call* (a run in *func*) hands as its second argument may hold a value its function's own
    constant stores do not say, else None -- an allow-list (R775): every other use of the dict opens.

    The dict is the one binding reaching the run (*reaching*: a name's reaching bindings, FlowView's; *binder*: a
    binding's statement), which binds it from a dict display or ``dict()`` (``varMap: dict = {}`` too).  Each read of
    the name that binding reaches is allowed only as: a subscript store under a constant key; a subscript load;
    ``in`` / ``not in``; an argument of a call in DICT_READERS (the run itself among them; by name); a method in
    DICT_READ_METHODS.  A read another binding reaches is another dict's (PanDA binds ``varMap`` afresh for each
    statement).  Any use of the name in a nested scope (a closure, a lambda, a comprehension, a class) opens.  Without
    *reaching*, every binding of the name in *func* must be that one."""
    if len(call.args) < 2 or not isinstance(call.args[1], ast.Name):
        return "the run's dict is no bare name"
    name = call.args[1].id
    parents: dict[int, ast.AST] = {}
    stack = [func]
    while stack:
        here = stack.pop()
        for child in ast.iter_child_nodes(here):
            parents[id(child)] = here
            stack.append(child)
    the_binding: Any = None
    if reaching is not None:
        found = reaching(call.args[1])
        if not found or len(found) != 1:
            return "not one binding reaches the run"
        the_binding = found[0]
        stmt = binder(the_binding) if binder is not None else None
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 or isinstance(stmt, ast.AnnAssign)) \
                or not _dict_display(getattr(stmt, "value", None)):  # fmt: skip
            return "the binding reaching the run is no dict display"
    made = 0
    for node in ast.walk(func):
        if not isinstance(node, ast.Name) or node.id != name:
            continue
        up = parents.get(id(node))
        scope = up
        while scope is not None and scope is not func:
            if isinstance(scope, _NESTED):
                return "used in a nested scope"
            scope = parents.get(id(scope))
        if not isinstance(node.ctx, ast.Load):
            if reaching is not None:
                continue  # another binding, or the one: what is read is judged at its reads
            if isinstance(node.ctx, ast.Store) and isinstance(up, (ast.Assign, ast.AnnAssign)) \
                    and getattr(up, "targets", [getattr(up, "target", None)]) == [node] and _dict_display(up.value):
                made += 1
                continue
            return "bound otherwise than by one dict display"
        if reaching is not None and node is not call.args[1]:
            read = reaching(node)
            if read is None:
                return "a read the view does not place"
            if the_binding not in read:
                continue  # another dict
        if isinstance(up, ast.Subscript) and up.value is node:
            if isinstance(up.ctx, ast.Load) or (isinstance(up.ctx, ast.Store) and isinstance(up.slice, ast.Constant)):
                continue
            return "a store under a computed key" if isinstance(up.ctx, ast.Store) else "a subscript deleted"
        if isinstance(up, ast.Compare) and node in up.comparators and all(
                isinstance(op, (ast.In, ast.NotIn)) for op in up.ops):  # fmt: skip
            continue
        if isinstance(up, ast.Call) and node in up.args:
            callee = up.func.attr if isinstance(up.func, ast.Attribute) else getattr(up.func, "id", None)
            if up is call or callee in DICT_READERS:
                continue
            return f"handed to {callee or 'a call'}"
        if isinstance(up, ast.Attribute) and up.value is node:
            outer = parents.get(id(up))
            if up.attr in DICT_READ_METHODS and isinstance(outer, ast.Call) and outer.func is up:
                continue
            return f"its {up.attr}"
        return f"used in {type(up).__name__}"
    if reaching is None and made != 1:
        return f"{made} dict displays bind it"
    return None


_LOOPS = (ast.For, ast.AsyncFor, ast.While)


def loop_carried(func: ast.AST, call: ast.Call, bind: str,
                 reaching: Callable[[ast.Name], Optional[tuple[Any, ...]]],
                 binder: Callable[[Any], Optional[ast.AST]]) -> bool:  # fmt: skip
    """Whether a store of *bind*'s key (its case ignored) through the dict *call* runs with may reach the run on a
    later pass of a loop (R776 2): a subscript store the run's one binding reaches, after the run inside a loop that
    holds the run but not that binding (the dict is not made afresh each pass).  Whether the old reading's ways see
    such a store is not checked, so the stand-in opens the list (fail-closed).  True also where the run's binding is
    not one.  A store in a nested scope reads no bindings (the view places none there) and is skipped here: sound
    only after dict_let_out, which opens on any use of the name in a nested scope (R806 2)."""
    if len(call.args) < 2 or not isinstance(call.args[1], ast.Name):
        return True
    found = reaching(call.args[1])
    if not found or len(found) != 1:
        return True
    made = binder(found[0])
    parents: dict[int, ast.AST] = {}
    stack = [func]
    while stack:
        here = stack.pop()
        for child in ast.iter_child_nodes(here):
            parents[id(child)] = here
            stack.append(child)
    loops = []
    up = parents.get(id(call))
    while up is not None and up is not func:
        if isinstance(up, _LOOPS) and not any(one is made for one in ast.walk(up)):
            loops.append(up)
        up = parents.get(id(up))
    name, after = call.args[1].id, (call.lineno, call.col_offset)
    for loop in loops:
        for node in ast.walk(loop):
            if not (isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store)
                    and isinstance(node.value, ast.Name) and node.value.id == name
                    and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)
                    and node.slice.value.lower() == bind.lower()):  # fmt: skip
                continue
            if (node.lineno, node.col_offset) <= after:
                continue
            read = reaching(node.value)
            if read is None or found[0] in read:
                return True
    return False


# --- the bind stand-in (M2 step 3b, R773 / R775) ---

_TYPES = ((bool, "bool"), (str, "str"), (int, "int"), (float, "float"), (type(None), "none"))


def _typed(text: str) -> Optional[E.Constant]:
    """A constant source's repr (the SetFrom sources write a constant so) as a typed Constant, else None."""
    try:
        value = ast.literal_eval(text)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return None
    kind = next((name for type_, name in _TYPES if isinstance(value, type_)), None)
    return E.Constant(value, kind) if kind is not None else None


def _bind_key(one: Write) -> Optional[tuple[str, int, str, str, str]]:
    """An SQL Write's bind set as a SetFrom names it: (file, the run's line, table, column, bind)."""
    if one.statement is None or not one.value.bind or one.table is None or len(one.columns) != 1:
        return None
    if not isinstance(one.site, SiteKey):
        return None
    span = one.site.span
    return (span.module.path, span.line, one.table.name, one.columns[0].column, one.value.bind)


def _let_out_at(view: Any, site: SiteKey, scope: Any, bind: Optional[str] = None) -> Optional[str]:
    """dict_let_out at the run *site* in *scope*, with the view's reaching bindings; with *bind*, also loop_carried
    for its key."""
    try:
        call = view._expr(site.span)
        func = view.node_of(scope) if isinstance(scope, DefKey) else None
    except Exception:  # noqa: BLE001 -- a site the view does not hold
        return "a run the view does not place"
    if not isinstance(call, ast.Call) or func is None:
        return "a run that is no call in a function"
    module = site.span.module

    def reaching(node: ast.Name) -> Optional[tuple[Any, ...]]:
        try:
            read = view.expr_of(span_of(module, node))
        except Exception:  # noqa: BLE001
            return None
        return tuple(read.bindings) if isinstance(read, E.Name) else None

    def binder(binding: Any) -> Optional[ast.AST]:
        try:
            found = view._stmt(binding.stmt)
        except Exception:  # noqa: BLE001
            return None
        return found if isinstance(found, ast.AST) else None

    why = dict_let_out(func, call, reaching, binder)
    if why is None and bind is not None and loop_carried(func, call, bind, reaching, binder):
        return "a store a loop carries to the run"
    return why


def _bound_values(froms: Iterable[Any]) -> tuple[list[E.Constant], bool]:
    """The constants the SetFroms of one bind give it, typed, each once, and whether they are every value: not where a
    SetFrom stops, has no source or its transforms are not read, or a source is no constant whose repr reads.  A
    constant that went through a call or an operation (*through*) or took a step (*steps*) is an operand or a part,
    not the value, and opens the list (R891): ``n = 0 ... n += 1`` gives the constants 0 and 1, the value a count;
    ``"abc"[0]`` is "a".  So does a source whose get-time kinds are not read (its *transforms_unknown*, R897).  A
    source read through a class's kinds (``transforms``: a get-time "none-to-null" ...) gives
    the value after them, and opens the list where a kind is not one :func:`columnmethods.apply_kinds` applies (R851
    (iii))."""
    values: list[E.Constant] = []
    closed = True
    for each in froms:
        if each.stops or not each.sources or getattr(each, "transforms_unknown", ""):
            closed = False
        for source in each.sources:
            constant = _typed(source.name) if source.kind == "constant" else None
            if getattr(source, "through", None) or getattr(source, "steps", None) or getattr(
                source, "transforms_unknown", ""
            ):
                constant = None
            kinds = getattr(source, "transforms", ())
            if constant is not None and kinds:
                value, applied = apply_kinds(constant.value, kinds)
                constant = _typed(repr(value)) if applied else None
            if constant is None:
                closed = False
            elif constant not in values:
                values.append(constant)
    return values, closed


def with_bind_values(writes: list[Write], set_froms: Iterable[Any], view: Any
                     ) -> tuple[list[Write], dict[str, int], list[tuple[str, int, str, str, str]]]:  # fmt: skip
    """*writes* with each SQL Write's bind values as the old map's SetFroms (value "bind") read them: the stand-in
    until the map reads binds itself (spec 7.3 v0.45.4; M2 step 3b, R773 / R775).

    A SetFrom holds the Writes of its key: the owner's file, its statement line (the run's call), its table without
    schema, its column, its bind exactly as written.  The SetFroms on one key are united: their constant sources'
    values, typed; *closed* only where every SetFrom has sources, every source is a constant whose repr reads, taken
    whole through nothing (:func:`_bound_values`), none
    stops, the run's dict is let out nowhere in its function (dict_let_out) and no loop carries a store of the bind's
    key to the run (loop_carried); else open, with the constants found.
    A Write no SetFrom holds keeps ``bind`` alone.  Also the counts, and the SetFroms' keys no Write holds."""
    held: dict[tuple[str, int, str, str, str], list[Any]] = {}
    for one in set_froms:
        if getattr(one, "value", None) != "bind":
            continue
        place = (one.owner.split("::", 1)[0], one.statement, one.table.rsplit(".", 1)[-1].lower(),
                 one.column.split(".", 1)[-1], one.text)  # fmt: skip
        held.setdefault(place, []).append(one)
    counts: Counter = Counter()
    used: set[tuple[str, int, str, str, str]] = set()
    let_out: dict[tuple[SiteKey, str], Optional[str]] = {}
    out: list[Write] = []
    for one in writes:
        key = _bind_key(one)
        froms = held.get(key) if key is not None else None
        if key is None or not froms:
            counts["bind writes no SetFrom holds"] += key is not None
            out.append(one)
            continue
        used.add(key)
        values, closed = _bound_values(froms)
        if closed and isinstance(one.site, SiteKey) and one.value.bind:
            run = (one.site, one.value.bind)
            if run not in let_out:
                let_out[run] = _let_out_at(view, one.site, one.scope, one.value.bind)
            why = let_out[run]
            if why is not None:
                closed = False
                counts[f"opened: {why}"] += 1
        counts["closed" if closed else "open"] += 1
        out.append(replace(one, value=replace(one.value, bind_values=BindValues(tuple(values), closed))))
    missed = sorted(key for key in held if key not in used)
    counts["set_froms"] = sum(len(froms) for froms in held.values())
    counts["set_froms holding a Write"] = sum(len(held[key]) for key in used)
    counts["set_froms holding none"] = sum(len(held[key]) for key in missed)
    return out, dict(sorted(counts.items())), missed


def with_set_transforms(set_froms: Iterable[Any], census: Any) -> dict[str, int]:
    """R851 (ii) / R879: each SetFrom of *value* ``object`` -- a column written from the object's attribute through
    its class's valuesMap -- gets what the class does to the value on its way (``transforms``: set-time, get-time, the
    valuesMap body's kinds, as persisted reads a flush, columnmethods.flush_kinds) or why that is not read
    (``transforms_unknown``: the class not one census class, "a class below differs", or flush_kinds' reasons).  The
    counts by outcome."""
    counts: Counter = Counter()
    for one in set_froms:
        if getattr(one, "value", None) != "object":
            continue
        attr = one.text.rsplit(".", 1)[-1]
        name = getattr(one, "_obj_class", None)
        cls = census.class_named(name) if name else None
        if cls is None:
            one.transforms_unknown = "no values-map read"
        elif census.differs_below(cls):
            one.transforms_unknown = "a class below differs"
        else:
            kinds, why = flush_kinds(census.values_map(cls), attr)
            if why is not None:
                one.transforms_unknown = why
            else:
                one.transforms = list(kinds)
        counts[f"unknown: {one.transforms_unknown}" if one.transforms_unknown else
               ("transformed" if one.transforms else "as stored")] += 1  # fmt: skip
    return dict(sorted(counts.items()))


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


__all__ = ["HISTORY_TABLES", "SqlWriteBuilder", "dict_let_out", "many_sites", "tableless_sites", "with_bind_values",
           "StmtKey"]
