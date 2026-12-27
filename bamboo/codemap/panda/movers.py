"""moving_off (spec 11.3, W8; M2 step 6, design_step6 d3) and its two shared parts, which the querier's B.5 calls too
(3.15.72 / 3.15.73): :func:`values_of`, the values a Write may write, and :func:`chain_truth`, a statement's where read
on its root AND chain with an Env.

- values_of(write, table=None, statements=None) -> :class:`WriteValues`: a literal as each flush writes it (the
  flush's transforms), a closed or open bind list, the empty outcome and no_transition (closed, no values), anything
  else open; the five-type lock (a value outside bool / str / int / float / None opens the set).  may_write(V) and
  only_writes(V) are three-valued, with :func:`equal`: a pair backends store differently ('' and NULL, a bool, a number
  and a text) decides nothing (3.15.61).
- chain_truth(statement, env, binds=None) -> :class:`Verdict`: over the pairs on the where tree's root AND chain (every
  node above a leaf an ``all``, or an ``any`` with one item; and the pair's term ``decided``), each with a column in
  *env*.  A column absent from *env* is unknown, never NULL; only a value given as None is NULL (R1126 2).  False where
  some pair decides False, naming it; True where every pair on the chain decides True and the chain holds nothing
  else; else None.
- moving_off(writers, writes, attribute, value, statements, view=None) -> :class:`Movers`: writers_of's Writes
  and the DELETEs on A's tables, each with its verb, conditions and can_run (chain_truth with A = V for an SQL Write;
  a store's Python guards are listed, never deciding -- R1114 3).  A Write is dropped only where only_writes(V) is
  True.  None for can_run reads "not ruled out by A = V": the mover is kept.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.census import ASSUMED
from bamboo.codemap.core.keys import AttributeKey
from bamboo.codemap.panda import ddlwriters
from bamboo.codemap.panda import persisted as PR
from bamboo.codemap.panda import writes as W
from bamboo.codemap.sql.statement import Statement, filled_at_all, filled_where

#: The types a value fit closes on (R1076 / R1077): any other opens the set.
FIVE_TYPES = (bool, str, int, float, type(None))
#: The premise a closed bind list rests on (sqlwrites.DICT_READERS, the bind stand-in's closure; 3.15.61, R1149): an
#: assumed key, its one text here.
RUNNER_READS_ONLY = "bind-runner-reads-only"
#: The premises a reading of a table's key and identity rests on (R1501, R1517, R1519; spec 11.3, keys v0.45.24):
#: assumed keys, carried by :func:`identity_unique_answer`.
SCHEMA_IS_STAMPED_DDL = "schema-is-stamped-ddl"
IDENTITY_NAMES_ONE_OBJECT = "identity-names-one-object"
#: The premise what is said of a statement's rows rests on where the code fills a part of its text (R1799, R1806): an
#: assumed key, carried by what :func:`chain_truth` decides, and by a reader of panda.view.whole_where's True.
FILLED_STAYS = "filled-part-stays-in-place"
#: The premise a bind's values rest on where a way to the run puts none under its key, and another statement ran on the
#: cursor since the text last did (panda.bindvalues; keys v0.45.49): an assumed key.
MISSING_BIND_REFUSED = "missing-bind-refused"
PREMISE_TEXTS = {
    MISSING_BIND_REFUSED: "the driver refuses a run whose dict lacks a bind of its text, where the cursor's last run "
                          "was of another text: it then holds no value of the bind from before (assumed; read in "
                          "oracledb 26.2.0's Python source; the deployed version is not known, and neither is what the "
                          "client library below it does in thick mode, which PanDA runs in, its statement cache "
                          "included).  A cursor that runs one text "
                          "twice in a row does keep the last run's value, and no answer rests on this there",
    RUNNER_READS_ONLY: "the driver, handed the bind dict, reads it and changes none of its values (assumed).  PanDA's "
                       "own runners pass it on unchanged on Oracle and build a new list on Postgres (read); on MySQL a "
                       "RETURNING INTO run rewrites the returned column's key and the INTO keys, so a closed list on "
                       "such a key does not rest on this there; the deployed dialect is Oracle",
    SCHEMA_IS_STAMPED_DDL: "the deployed database schema is the panda-database DDL at the build's stamped schema "
                           "commit, so a table's key and identity columns are the deployed ones (assumed)",
    IDENTITY_NAMES_ONE_OBJECT: "a row's identity names one logical object (one job) across its table family -- a "
                               "table with no family is its own family -- and rows sharing it at one time are copies "
                               "of that object (assumed)",
    FILLED_STAYS: "Where the code fills a part of an SQL text -- a schema's name anywhere in it, or a part outside"
                  " its WHERE -- the part stays in its place: a schema's name, a column's name or a bind's name is"
                  " a name, and what a SET item is given ends no SET (it adds no WHERE or other clause); "
                  "what the code fills inside a comment holds no `*/`. On both "
                  "pins every schema name the code fills comes from the deployment's configuration "
                  "(panda_config.schema*, jedi_config.db.schemaJEDI); what the configuration holds is not checked."
                  " What fills the other parts outside a WHERE (42 writes on each pin: a SET's column names, bind "
                  "names and values) is not read; in harvesterIsAlive (worker_module.py) the column and bind names"
                  " are the keys a client sends.",
}  # fmt: skip
#: The verbs a mover is read by (R1126 1), from the Write's kind.
VERBS = {"assign": "store", "setattr": "store", "insert": "insert", "update": "update", "delete": "delete",
         "copy": "copy", "merge": "merge", "move": "move"}  # fmt: skip

_STRING = re.compile(r"'((?:[^']|'')*)'")
_INT = re.compile(r"-?\d+")
_FLOAT = re.compile(r"-?\d+\.\d*|-?\.\d+")


def equal(left: object, right: object) -> Optional[bool]:
    """``left == right`` as a backend stores them: None where backends differ -- '' against NULL (None) either way, a
    bool on either side, a number against a text -- else Python's equality (3.15.61)."""
    if isinstance(left, bool) or isinstance(right, bool):
        return None
    if (left == "" and right is None) or (left is None and right == ""):
        return None
    if isinstance(left, str) != isinstance(right, str) and left is not None and right is not None:
        return None
    return left == right


# --- values_of -------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class WriteValues:
    """The values a Write may write: *values* (the constants read), *closed* (they are every value it may write),
    *reasons* why the set is open, *premises* a closed set rests on, as (key, verdict) pairs."""

    values: tuple[Any, ...] = ()
    closed: bool = False
    reasons: tuple[str, ...] = ()
    premises: tuple[tuple[str, str], ...] = ()

    def may_write(self, value: object) -> Optional[bool]:
        """INTO: True where *value* is among the values; False where the set is closed and it is surely none of
        them; else None."""
        held = [equal(one, value) for one in self.values]
        if any(one is True for one in held):
            return True
        if self.closed and all(one is False for one in held):
            return False
        return None

    def only_writes(self, value: object) -> Optional[bool]:
        """NOT-OUT: True where the set is closed and every value is *value*; False where some value is surely not
        *value*; else None (an open set of only *value*, a backend pair)."""
        held = [equal(one, value) for one in self.values]
        if any(one is False for one in held):
            return False
        if self.closed and all(one is True for one in held):
            return True
        return None


def _apply(transforms: Iterable[str], value: object) -> tuple[bool, object]:
    """*value* through a flush's transforms (columnmethods.value_of's names), or (False, None) where one is not read."""
    for one in transforms:
        if one == "none-to-null":
            value = "NULL" if value is None else value
        elif one == "none-to-zero":
            value = 0 if value is None else value
        elif one in ("null-sentinel:zero", "null-sentinel:none"):
            value = (0 if one.endswith(":zero") else None) if value == "NULL" else value
        elif one.startswith("truncate:") and one[len("truncate:"):].isdigit():
            if value is None:
                continue
            if not isinstance(value, str):
                return False, None
            value = value[: int(one[len("truncate:"):])]
        else:
            return False, None
    return True, value


def _entry_tables(entry: Any, statements: Optional[Mapping[Any, Any]]) -> Optional[set[str]]:
    statement = statements.get(entry.statement) if statements is not None else None
    if statement is None:
        return None
    return {used.table.name.lower() for used in statement.tables}


def values_of(write: W.Write, table: Optional[str] = None,
              statements: Optional[Mapping[Any, Any]] = None) -> WriteValues:  # fmt: skip
    """The values *write* may write (design_step6 d3 1.1): with *table* (lowered), only the flushes whose statement
    is on it -- a flush whose statement *statements* does not hold is kept, its table not read."""
    value = write.value
    if value.kind == "no_transition":
        return WriteValues((), True)
    if write.statement is None and not write.persisted_by and not write.persisted_open:
        return WriteValues((), True)  # the empty outcome: made here, never let out
    if value.kind == "literal" and isinstance(value.value, E.Constant):
        constant = value.value.value
        if not isinstance(constant, FIVE_TYPES):
            return WriteValues((), False, ("a value outside the five types",))
        if write.statement is not None:
            return WriteValues((constant,), True)
        if write.persisted_open:
            return WriteValues((constant,), False, tuple(sorted({one["cause"] for one in write.persisted_open})))
        entries = [one for one in write.persisted_by
                   if table is None or (tables := _entry_tables(one, statements)) is None or table in tables]
        out: list[Any] = []
        for entry in entries:
            if entry.kind == PR.AS_STORED:
                out.append(constant)
            elif entry.kind == PR.TRANSFORMED:
                read, made = _apply(entry.transforms, constant)
                if not read or not isinstance(made, FIVE_TYPES):
                    return WriteValues(tuple(dict.fromkeys(out)), False, ("a transform not read",))
                out.append(made)
            else:
                return WriteValues(tuple(dict.fromkeys(out)), False, ("a flush's value not read",))
        return WriteValues(tuple(dict.fromkeys(out)), True)
    if write.statement is not None and value.bind_values is not None:
        listed = value.bind_values.plain
        if not all(isinstance(one, FIVE_TYPES) for one in listed):
            return WriteValues(tuple(one for one in listed if isinstance(one, FIVE_TYPES)), False,
                               ("a value outside the five types",))  # fmt: skip
        if value.bind_values.closed:
            rests = (RUNNER_READS_ONLY, *value.bind_values.premises)
            return WriteValues(listed, True, (), tuple((one, ASSUMED) for one in rests))
        return WriteValues(listed, False, ("an open bind list",))
    return WriteValues((), False, (f"value {value.kind}",))


# --- chain_truth -----------------------------------------------------------------------------------------------------

#: Why a term false for the row does not decide the statement (Verdict.reasons).
FILLED = "the WHERE has a part the code fills, which may hold an OR"


@dataclass(frozen=True)
class Verdict:
    """True / False / None, with the Reasons and the premises it rests on, as (key, verdict) pairs."""

    value: Optional[bool]
    reasons: tuple[str, ...] = ()
    premises: tuple[tuple[str, Optional[str]], ...] = ()


def _literal(text: str) -> tuple[bool, object]:
    """A SQL literal's value: a quoted text, an integer, a decimal, NULL; (False, None) for anything else."""
    text = text.strip()
    found = _STRING.fullmatch(text)
    if found:
        return True, found.group(1).replace("''", "'")
    if _INT.fullmatch(text):
        return True, int(text)
    if _FLOAT.fullmatch(text):
        return True, float(text)
    if text.upper() == "NULL":
        return True, None
    return False, None


def _on_chain(where: Any, leaf: Optional[tuple[int, ...]]) -> bool:
    """Whether the leaf at path *leaf* sits on *where*'s root AND chain: every node above it an ``all``, or an ``any``
    with one item (the tree's wrapper for a plain conjunct)."""
    if leaf is None:
        return False
    node = where
    for index in leaf:
        items = getattr(node, "items", ())
        if node.node == "any" and len(items) != 1:
            return False
        if node.node not in ("all", "any") or index >= len(items):
            return False
        node = items[index]
    return True


def _null_leaves(where: Any) -> list[tuple[Any, str]]:
    """The IS NULL / IS NOT NULL leaves on *where*'s root AND chain: (their column, their node)."""
    found: list[tuple[Any, str]] = []

    def walk(node: Any) -> None:
        if node.node in ("null", "not_null"):
            found.append((node.column, node.node))
        elif node.node == "all" or (node.node == "any" and len(node.items) == 1):
            for one in node.items:
                walk(one)

    walk(where)
    return found


def columns_of(statement: Any, column: str, tables: Optional[set[str]] = None) -> set[Any]:
    """The ColumnKeys of *statement* named *column* (lowered) -- in its pairs and its IS NULL / IS NOT NULL leaves --,
    on one of *tables* where given: the keys an Env gives a value for."""
    found = {pair.column for pair in statement.pairs if pair.column.column == column}

    def walk(node: Any) -> None:
        if node.node in ("null", "not_null") and node.column is not None and node.column.column == column:
            found.add(node.column)
        for one in node.items:
            walk(one)

    walk(statement.where)
    return {one for one in found if tables is None or one.table.name.lower() in tables}


def _term_verdict(value: object, excluding: bool, listed: list[Any]) -> Optional[bool]:
    """Whether a row whose column holds *value* passes ``= / IN`` (*excluding* False) or ``<> / NOT IN`` of *listed*."""
    if value is None:
        return False  # SQL compares NULL as unknown: the row is not taken
    if any(one is None for one in listed):
        if excluding:
            return False  # NOT IN / <> with a NULL: no row passes
        listed = [one for one in listed if one is not None]  # = NULL takes no row: the other values decide
    held = [equal(value, one) for one in listed]
    if any(one is True for one in held):
        return not excluding
    if held and all(one is False for one in held):
        return excluding
    return None


def chain_truth(statement: Any, env: Mapping[Any, object], binds: Optional[Mapping[str, Any]] = None) -> Verdict:
    """*statement*'s where on its root AND chain with *env* ({ColumnKey: value}, None for NULL; a column absent is
    unknown).  *binds*: a where bind's values where known (writes.BindValues), else the bind is open (design_step6 d3
    1.2).  True where every leaf of the chain is; False where one is, and the code fills no part of the WHERE
    (statement.filled_where)."""
    where = statement.where
    terms: dict[int, list[Any]] = {}
    for pair in statement.pairs:
        if pair.scope == "row" and pair.column in env and pair.decided and _on_chain(where, pair.leaf):
            terms.setdefault(pair.term, []).append(pair)
    falses: list[str] = []
    undecided: list[str] = []
    false_premises: list[tuple[str, str]] = []
    true_premises: list[tuple[str, str]] = []
    trues = 0
    for pairs in terms.values():
        column, excluding = pairs[0].column, pairs[0].excluding
        value = env[column]
        listed: list[Any] = []
        read = True
        term_premises: list[tuple[str, str]] = []
        for pair in pairs:
            if pair.bind is not None:
                known = binds.get(pair.bind) if binds else None
                if known is None or not known.closed:
                    read = False
                    continue
                held_values = [one for one in known.plain if isinstance(one, FIVE_TYPES)]
                read = read and len(held_values) == len(known.plain)
                listed.extend(held_values)
                term_premises.extend((one, ASSUMED) for one in (RUNNER_READS_ONLY, *known.premises))
            elif pair.value is not None:
                ok, made = _literal(statement.text[pair.value.start : pair.value.end])
                if not ok:
                    read = False
                    continue
                listed.append(made)
            else:
                read = False
        said = f"{column.table.name}.{column.column} {'NOT IN' if excluding else 'IN'} {listed}"
        if value == "":  # one backend stores '' as NULL, others keep it: decided only where both readings agree
            verdicts = {_term_verdict(None, excluding, listed), _term_verdict("", excluding, listed) if read else None}
            got = verdicts.pop() if len(verdicts) == 1 else None
        elif value is None:
            got = False
        else:
            got = _term_verdict(value, excluding, listed)
            if not read and got is not (not excluding):
                got = None  # a value not read may be the one: only a value found among those read decides
        if got is False:
            falses.append(f"{column.table.name}.{column.column} compared with NULL: SQL takes no row" if value is None
                          else f"{said} with {value!r}")  # fmt: skip
            false_premises.extend(term_premises)  # a False names only the premises of the terms deciding it (R1149)
        elif got is True:
            trues += 1
            true_premises.extend(term_premises)
        else:
            undecided.append(said)
    for column, node in _null_leaves(where):
        if column not in env:
            continue
        value = env[column]
        said = f"{column.table.name}.{column.column} {'IS NULL' if node == 'null' else 'IS NOT NULL'}"
        if value == "":
            undecided.append(said)  # True as NULL, False as a text, or the reverse
            continue
        held = (value is None) == (node == "null")
        if held:
            trues += 1
        else:
            falses.append(f"{said} with {value!r}")
    if falses and filled_where(statement):
        return Verdict(None, (*undecided, *(f"{one}: {FILLED}" for one in falses)))
    stays = text_rests(statement)
    if falses:
        return Verdict(False, tuple(falses), tuple(dict.fromkeys((*false_premises, *stays))))
    if trues and not undecided and trues == _chain_size(where):
        return Verdict(True, (), tuple(dict.fromkeys((*true_premises, *stays))))
    return Verdict(None, tuple(undecided))


def text_rests(statement: Statement) -> list[tuple[str, Optional[str]]]:
    """What it rests on that *statement*'s text says what it runs, as (key, verdict): filled-part-stays-in-place where
    the code fills a part of it, and what reading its comments stood on (Statement.rests).  A census key's verdict is
    the build's to say (core.census.premise_of): None here."""
    filled = [FILLED_STAYS] if filled_at_all(statement) else []
    return [(one, ASSUMED if one == FILLED_STAYS else None) for one in dict.fromkeys((*filled, *statement.rests))]


def _chain_size(where: Any) -> int:
    """How many leaves *where*'s root AND chain holds."""
    if where.node == "all" or (where.node == "any" and len(where.items) == 1):
        return sum(_chain_size(one) for one in where.items)
    return 1  # a leaf, or an OR of several: one element the chain holds


# --- the primary-key fact a reader names for an INSERT mover (B.5 (f); d3 1.4 as corrected, R1156) ---------------


def identity_unique(table: Any) -> Optional[bool]:
    """Whether the DDL makes a row's identity unique in *table* (a TableRecord): True where its key is its identity
    (no dated partition column in the key -- jobsactive4 ``pandaid``); False where the key holds a column the identity
    does not (jobsarchived4 ``modificationtime, pandaid``: a second row with the same identity and another
    modificationtime is allowed); None where the DDL states no key.  The uniqueness the DDL promises is over *key*;
    *identity* is the value a family shares (R1155 / R1156)."""
    key, identity = list(getattr(table, "key", ()) or ()), list(getattr(table, "identity", ()) or ())
    if not key:
        return None
    return set(key) == set(identity)  # the same columns in any order (R1157)


def identity_unique_answer(table: Any) -> tuple[Optional[bool], tuple[tuple[str, str], ...]]:
    """:func:`identity_unique`'s answer for *table* (a TableRecord) with the premises reading a row by its identity
    rests on (R1501, R1517, R1519), as (key, verdict) pairs, each verdict assumed (core.census.ASSUMED), (a) before
    (b):

    - (a) schema-is-stamped-ddl where the table has a key (the answer reads the DDL's key);
    - (b) identity-names-one-object where the key is not the identity (False), there is no key (None), or the table
      has a family (other tables read in its place, TableRecord.family): the identity may then name more than one row
      at a time, copies of one object.

    A table whose key is its identity and that has no family rests on (a) alone (jedi_tasks).  A reader tying a row of
    a family takes the union of its tables' answers (the querier's DRIVER)."""
    answer = identity_unique(table)
    premises: list[tuple[str, str]] = []
    if answer is not None:
        premises.append((SCHEMA_IS_STAMPED_DDL, ASSUMED))
    if answer is not True or getattr(table, "family", None):
        premises.append((IDENTITY_NAMES_ONE_OBJECT, ASSUMED))
    return answer, tuple(premises)


# --- moving_off -----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Condition:
    """One condition a mover runs under, with its source: ``arm`` (path_conditions), ``early-exit`` (guards_of's
    early exits), ``where`` (a pair on the statement's chain)."""

    source: str
    at: Any
    text: str


@dataclass(frozen=True)
class Mover:
    write: W.Write
    verb: str
    conditions: tuple[Condition, ...]
    can_run: Verdict


@dataclass(frozen=True)
class Movers:
    movers: tuple[Mover, ...]
    complete: bool
    premises: tuple[str, ...]  # writers_of's own, each judged by a census
    opened: tuple[str, ...] = ()
    unresolved: tuple[Any, ...] = ()
    #: the Writes dropped as writing only V, for the reader to name
    dropped: tuple[W.Write, ...] = field(default=())
    #: the Writes that make it not complete: writers_of's, and the DELETEs on a table not read or not of the DDL
    open_writes: tuple[W.Write, ...] = ()
    #: whether the Python conditions were read (a FlowView was given): where not, a store's empty ``conditions`` says
    #: nothing of what it runs under
    conditions_read: bool = False
    #: the assumptions, as (key, verdict) pairs: writers_of's, a dropped Write's and a False can_run's
    assumed: tuple[tuple[str, Optional[str]], ...] = ()
    #: writers_of's: the tables whose rows some other client writes
    written_outside: tuple[str, ...] = ()
    #: the windows of A's tables: a job of the database may take the row away.  No mover: it writes no value.  None: the
    #: facts were not read, never "no window"
    windows: Optional[tuple[ddlwriters.Window, ...]] = None
    #: why the statements among *movers* are not surely every one that takes A off V or the row away: writers_of's
    #: (Writers.statements_open), and a DELETE on a table not read
    statements_open: tuple[str, ...] = ()
    #: writers_of's: the write premises nothing checked
    unchecked: tuple[str, ...] = ()

    @property
    def statements_complete(self) -> bool:
        """Whether they are, under *assumed*; *windows* are apart from it."""
        return not self.statements_open

    @property
    def statements_assumed(self) -> tuple[tuple[str, Optional[str]], ...]:
        """The pairs of *assumed* a claim of which statement moved the row rests on: it rests on no store."""
        return tuple(one for one in self.assumed if one[0] not in W.STORE_KEYS)

    @property
    def values_open(self) -> tuple[str, ...]:
        """Why *movers* are not surely every Write that may take A off V, stores among them (writes.values_open); empty
        exactly where *complete*."""
        return W.values_open(self.statements_open, self.open_writes, (*self.opened, *self.unchecked))


def _conditions(write: W.Write, statement: Any, view: Any, column: str) -> tuple[Condition, ...]:
    found: list[Condition] = []
    if view is not None:
        span = getattr(write.site, "span", write.site)
        try:
            stmt = view.statement_of(span)
            found.extend(Condition("arm", one.test, one.kind) for one in view.arms_of(stmt) if one.test is not None)
            found.extend(Condition("early-exit", one.test, f"runs on {one.runs_on}")
                         for one in view.guards_of(stmt) if one.exit)  # fmt: skip
        except Exception as error:  # noqa: BLE001 -- a place the view does not hold: no condition read, said so
            found.append(Condition("arm", None, f"not read: {type(error).__name__}"))
    if statement is not None:
        for pair in statement.pairs:
            if pair.scope == "row" and pair.column.column == column and _on_chain(statement.where, pair.leaf):
                said = statement.text[pair.value.start : pair.value.end] if pair.value is not None else pair.bind
                found.append(Condition("where", pair.leaf, f"{pair.column.column} {'<>' if pair.excluding else '='} "
                                                           f"{said}"))  # fmt: skip
    return tuple(found)


def moving_off(writers: W.Writers, writes: Iterable[W.Write], attribute: AttributeKey, value: object,
               statements: Mapping[Any, Any], view: Any = None, facts: Optional[Mapping[str, Any]] = None) -> Movers:
    """The writers that may move *attribute* off *value* (spec 11.3 W8; design_step6 d3 1.3): writers_of's Writes
    (*writers*) and the DELETEs on the tables it read them on (``writers.tables``), each with its verb, its conditions
    and can_run; complete where writers_of is and no DELETE's table is unread; premises writers_of's; assumed
    writers_of's, a drop's and a False can_run's; *facts*: the database's own writers (MapFragment.ddl_writers), for the
    windows."""
    column = attribute.name.lower()
    tables = set(writers.tables)
    deletes = [one for one in writes
               if one.statement is not None and one.kind == "delete"
               and W.on_tables(one, tables, writers.undeclared) in (True, None)]  # fmt: skip
    unread = [one for one in deletes if W.on_tables(one, tables, writers.undeclared) is None]
    complete = writers.complete and not unread
    assumed: list[tuple[str, Optional[str]]] = list(writers.assumed)
    movers: list[Mover] = []
    dropped: list[W.Write] = []
    for write in (*writers.writes, *deletes):
        statement = statements.get(write.statement) if write.statement is not None else None
        if write.kind != "delete":
            held = values_of(write, statements=statements)
            if held.only_writes(value) is True:
                dropped.append(write)
                assumed.extend(held.premises)
                continue
        if write.statement is not None:
            if statement is None:
                can_run = Verdict(None, ("its statement is not held",))
            else:
                can_run = chain_truth(statement, dict.fromkeys(columns_of(statement, column, tables), value))
        else:
            can_run = Verdict(True, ("a store: its Python guards are listed, never deciding",))
        if can_run.value is False:
            assumed.extend(can_run.premises)
        movers.append(Mover(write, VERBS.get(write.kind, write.kind), _conditions(write, statement, view, column),
                            can_run))  # fmt: skip
    return Movers(tuple(movers), complete, tuple(writers.premises), tuple(writers.opened), tuple(writers.unresolved),
                  tuple(dropped), (*writers.open_writes, *unread), view is not None,
                  tuple(dict.fromkeys(assumed)), tuple(writers.written_outside),
                  ddlwriters.windows_of(facts, tables) if facts else None,
                  tuple(one for one in W.STATEMENT_CAUSES
                        if one in writers.statements_open or (unread and one == W.OPEN_SQL_WRITE)),
                  writers.unchecked)  # fmt: skip
