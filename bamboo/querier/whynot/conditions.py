"""The conditions of one SELECT worked out on the rows read, each condition once.

A def builds one SELECT in hundreds of texts that differ in a condition or a value, so each different condition is
worked out once for a question and kept as TWO sets of row pairings: those that meet it and those that fail it (a
pairing in neither is open).  A text's answer lays its conditions' sets over each other, pairing by pairing: two
conditions met on different rows never make a row that meets both.  What cannot be taken apart (a WITH, a SELECT
inside FROM, an outer join) is worked out as it stands, text by text.

SQLite works the conditions out.  A condition with a word outside :data:`WORDS` is said to be not read.
"""

from __future__ import annotations

import itertools
import re
import sqlite3
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlglot import exp

from .statement import NOW, Reader, Statement, conjuncts, from_of, is_limit, joins_of

#: More row pairings than this are not worked out: the SELECT is said to be open.
MOST_PAIRINGS = 400_000

WORDS = tuple(
    getattr(exp, name)
    for name in (
        "Column Identifier Literal Placeholder Boolean Null EQ NEQ GT GTE LT LTE In Is Between Like And Or Not Paren "
        "Add Sub Mul Neg Tuple Select From Where Table TableAlias Exists Subquery Star Alias Distinct"
    ).split()
)
COMPARISONS = (
    exp.EQ,
    exp.NEQ,
    exp.GT,
    exp.GTE,
    exp.LT,
    exp.LTE,
    exp.In,
    exp.Between,
    exp.Like,
)

#: Why a condition is open: (kind, words); kind is ``text``, ``row`` or ``value``.
Why = tuple[str, str]


@dataclass
class Condition:
    """One condition of one SELECT: the pairings that meet and that fail it, as bits, or why it is open."""

    text: str
    met: int = 0
    failed: int = 0
    why: Why | None = None
    now: dict[str, list] = field(default_factory=dict)
    binds: dict[str, Any] = field(default_factory=dict)


@dataclass
class Outcome:
    """What one SELECT (or a set of them) does with the rows: ``picked``, ``open``, ``not`` or ``empty``."""

    state: str
    kind: str = "select"
    inner: list[Outcome] = field(default_factory=list)
    conditions: list[Condition] = field(default_factory=list)
    limits: list[str] = field(default_factory=list)
    empty: list[str] = field(default_factory=list)
    unread: list[str] = field(default_factory=list)
    pairings: int = 0

    def selects(self) -> list[Outcome]:
        below = [s for k in self.inner for s in k.selects()]
        return [self, *below] if self.kind == "select" else below


def _like(pattern: Any, text: Any) -> int | None:
    if pattern is None or text is None:
        return None
    parts = (
        ".*" if c == "%" else "." if c == "_" else re.escape(c) for c in str(pattern)
    )
    return int(re.fullmatch("".join(parts), str(text), re.S) is not None)


def _inside(node: exp.Expression) -> exp.Expression:
    while isinstance(node, (exp.Subquery, exp.Paren)):
        node = node.this
    return node


def _placeholders(node: exp.Expression) -> set[str]:
    return {str(b.this).lower() for b in node.find_all(exp.Placeholder)}


def _within(node: exp.Expression, tree: exp.Expression) -> bool:
    return any(node is one for one in tree.walk())


def both_ways(
    condition: exp.Expression, known: Mapping[str, Any]
) -> list[exp.Expression] | None:
    """The condition with each comparison that holds a value not known taken as met and as failed, in all ways; a
    NULL column keeps it NULL.  The condition alone where nothing is unknown, None where there are too many ways.
    """

    def unknown(node: Any) -> bool:
        return any(b not in known for b in _placeholders(node))

    if not unknown(condition):
        return [condition]
    copy = exp.Paren(this=condition.copy())
    compared: list[Any] = [
        c
        for c in copy.find_all(*COMPARISONS)
        if unknown(c)
        and not any(unknown(x) for x in c.find_all(*COMPARISONS) if x is not c)
    ]
    # a value not known inside an inner SELECT: the whole EXISTS or IN round it is taken as met and as failed
    taken: list[Any] = []
    for one in compared:
        top: Any = None
        node = one
        while node.parent is not None:
            node = node.parent
            if isinstance(node, exp.Select):
                top = node
        if top is not None:
            one = top
            while one.parent is not None and not isinstance(
                one, (exp.Exists, *COMPARISONS)
            ):
                one = one.parent
            if not isinstance(one, (exp.Exists, exp.In)):
                return None
        if not any(one is t for t in taken):
            taken.append(one)
    taken = [t for t in taken if not any(t is not o and _within(t, o) for o in taken)]
    loose = [
        b
        for b in copy.find_all(exp.Placeholder)
        if b.find_ancestor(*COMPARISONS) is None
    ]
    if len(taken) > 4 or any(str(b.this).lower() not in known for b in loose):
        return None
    for i, one in enumerate(taken):
        if isinstance(one, exp.Exists):
            columns = []
        else:
            side = one.this if isinstance(one, (exp.Between, exp.In)) else one
            columns = list(side.find_all(exp.Column))
        value: exp.Expression = exp.Placeholder(this=f"at_{i}")
        for col in columns:
            null = exp.If(
                this=exp.Is(this=col.copy(), expression=exp.Null()), true=exp.Null()
            )
            value = exp.Case(ifs=[null], default=value)
        one.replace(exp.Paren(this=value))
    out: list[exp.Expression] = []
    for way in itertools.product((1, 0), repeat=len(taken)):
        made = copy.copy()
        for b in list(made.find_all(exp.Placeholder)):
            m = re.fullmatch(r"at_(\d+)", str(b.this))
            if m:
                b.replace(exp.Literal.number(way[int(m[1])]))
        out.append(made)
    return out


class _Changed:
    def __repr__(self) -> str:
        return "(written before by the same run)"


#: What a column holds after a write whose value is not known.
CHANGED = _Changed()


class Rows:
    """The rows read for one question, ``{table: [row]}``; a time is ``{"ago": minutes}``.  A table that is not a key,
    or a column that is not a key of its row, was not read."""

    def __init__(self, rows: Mapping[str, Sequence[Mapping[str, Any]]]):
        self.given = {
            t.lower(): [{c.lower(): v for c, v in r.items()} for r in found]
            for t, found in rows.items()
        }
        self._structured = {
            c
            for found in self.given.values()
            for r in found
            for c, v in r.items()
            if isinstance(v, dict) and "ago" not in v
        }
        self._views: dict[frozenset, View] = {}
        self.pairings: dict[tuple, Any] = {}
        self.alone = itertools.count()

    def view(self, text: str) -> View:
        """The rows as this text sees them: a JSON column's fields under the names the statement's reader gives them."""
        keys = set()
        for col in self._structured:
            named = set(re.findall(rf"(?i)\b{re.escape(col)}\.\"?(?-i:(\w+))", text))
            if any(n > 1 for n in Counter(k.lower() for k in named).values()):
                raise ValueError("two JSON keys that differ in case only")
            keys |= {(col, k) for k in named}
        key = frozenset(keys)
        if key not in self._views:
            self._views[key] = View(len(self._views), self.given, keys)
        return self._views[key]


class View:
    """One reading of the rows, with a database for each set of columns the statements ask."""

    def __init__(
        self,
        number: int,
        given: Mapping[str, list[dict]],
        keys: set[tuple[str, str]],
    ):
        self.number = number
        self.rows = {
            t: [self._row(r, keys) for r in found] for t, found in given.items()
        }
        self._databases: dict[tuple, sqlite3.Connection] = {}

    @staticmethod
    def _row(row: Mapping[str, Any], keys: set[tuple[str, str]]) -> dict[str, Any]:
        out = {}
        for col, value in row.items():
            if isinstance(value, dict) and "ago" not in value:
                for of, key in keys:
                    if of == col:
                        out[f"j_{col.lower()}_{key.lower()}"] = value.get(key)
            else:
                out[col.lower()] = value
        return out

    def database(self, statement: Statement) -> tuple[tuple, sqlite3.Connection]:
        columns = tuple(
            (
                t,
                tuple(
                    sorted(
                        statement.own.get(t, set())
                        | {k for r in self.rows.get(t, []) for k in r}
                        | {"dummy_"}
                    )
                ),
            )
            for t in sorted(statement.tables)
        )
        if columns not in self._databases:
            db = self._databases[columns] = sqlite3.connect(":memory:")
            db.create_function("like", 2, _like)
            for table, names in columns:
                db.execute(
                    f'create table "{table}" ({",".join(_quoted(n) for n in names)})'
                )
                for row in self.rows.get(table, []):
                    values = [
                        (
                            NOW - v["ago"] / 1440
                            if isinstance(v, dict)
                            else None if v is CHANGED else v
                        )
                        for v in row.values()
                    ]
                    names_, marks = ",".join(_quoted(k) for k in row), ",".join(
                        "?" * len(row)
                    )
                    db.execute(
                        f'insert into "{table}" ({names_}) values ({marks})', values
                    )
        return columns, self._databases[columns]


def _quoted(name: str) -> str:
    return f'"{name}"'


def _always_a_row(node: exp.Expression) -> bool:
    """Whether it adds rows up without a GROUP BY: one row comes back though none is met."""
    return (
        isinstance(node, exp.Select)
        and not node.args.get("group")
        and any(e.find(exp.AggFunc) for e in node.expressions)
    )


def _loosen(outcome: Outcome) -> None:
    """What stands in a SELECT whose rows are not needed for the outer row to come back says nothing of that row."""
    for one in outcome.selects():
        one.state, one.empty = "open", []
        for condition in one.conditions:
            condition.met = condition.failed = 0
            condition.why = condition.why or (
                "text",
                "it takes no row away by itself",
            )
    outcome.state = "open"


class Worked:
    """One statement worked out with the values known, on one question's rows."""

    def __init__(
        self,
        statement: Statement,
        known: Mapping[str, Any],
        rows: Rows,
        view: View,
    ):
        self.statement, self.rows, self.view = statement, rows, view
        self.known = {k.lower(): v for k, v in known.items()}
        self.columns, self.db = view.database(statement)
        self._shown = 0
        self._entered: set[str] = set()
        self.outcome = self._node(statement.query)
        if self._shown != statement.conditions:
            raise ValueError(
                f"conditions lost: {self._shown} shown, {statement.conditions} in the text"
            )

    # ---------------------------------------------------------------------- what a condition needs that is not there

    def _lack(
        self, condition: exp.Expression, alias: Mapping[str, str], inside: set[str]
    ) -> Why | None:
        rows, own = self.view.rows, self.statement.own
        for node in condition.walk():
            if (
                not isinstance(node, WORDS)
                or isinstance(node, exp.Like)
                and node.args.get("escape")
            ):
                return "text", f"a word not read here: {type(node).__name__}"
            if isinstance(node, exp.Column) and node.name.lower() == "rownum":
                return "text", "ROWNUM inside a condition"
        inner = list(condition.find_all(exp.Select))
        for one in inner:
            if (
                one.args.get("group")
                or one.args.get("having")
                or any(j.side for j in joins_of(one))
            ):
                return "text", "an inner SELECT with GROUP BY or an outer join"
        for table in condition.find_all(exp.Table):
            if table.name.lower() in self.statement.named:
                return "text", "an inner SELECT on a WITH"
            if table.name.lower() not in rows:
                return "row", f"the rows of {table.name} were not read"
        names = dict(alias)
        for one in inner:
            for table in one.find_all(exp.Table):
                names.setdefault(table.alias_or_name.lower(), table.name.lower())
        for col in condition.find_all(exp.Column):
            of, name = col.table.lower(), col.name.lower()
            whose = names.get(of)
            if self._changed(whose, name):
                return "written", f"the same run writes {col.name} before it"
            if whose is None and (
                of in inside or not of and len(inside) == 1 and not alias
            ):
                if any(
                    name in own.get(t, ())
                    and any(name not in r for r in rows.get(t, []))
                    for t in self.statement.tables
                ):
                    return "row", f"the column {col.name} was not read"
                continue
            if whose is None:
                return "text", f"a column whose table is not read: {col.sql()}"
            if any(name not in r for r in rows.get(whose, [])):
                return "row", f"the column {col.name} of {whose} was not read"
            if any(r.get(name) == "" for r in rows.get(whose, [])):
                return "row", f"{col.name} is an empty text, which Oracle reads as NULL"
        compared: Any
        for compared in condition.find_all(*COMPARISONS):
            if isinstance(compared, exp.In):
                sides = [compared.this, *compared.expressions]
            elif isinstance(compared, exp.Between):
                sides = [
                    compared.this,
                    compared.args.get("low"),
                    compared.args.get("high"),
                ]
            else:
                sides = [compared.this, compared.expression]
            if (
                len(
                    set().union(
                        *(self._kinds(s, names) for s in sides if s is not None)
                    )
                )
                > 1
            ):
                return "row", "a number against a text"
        unknown = sorted(_placeholders(condition) - set(self.known))
        if unknown and both_ways(condition, self.known) is None:
            return "value", _not_known(unknown)
        if any(self.known.get(b) == "" for b in _placeholders(condition)) or any(
            x.is_string and x.this == "" for x in condition.find_all(exp.Literal)
        ):
            return "text", "an empty text, which Oracle reads as NULL"
        return None

    def _changed(self, table: str | None, name: str) -> bool:
        """Whether an earlier write of the run left the column with a value not known.  A column whose table is not
        read may be any of them under another name."""
        if table is not None:
            return any(r.get(name) is CHANGED for r in self.view.rows.get(table, ()))
        return any(
            value is CHANGED
            for of in self.statement.tables
            for row in self.view.rows.get(of, ())
            for value in row.values()
        )

    def _kinds(self, side: exp.Expression, names: Mapping[str, str]) -> set[str]:
        """``number`` and/or ``text``: what the values on this side are."""
        if isinstance(side, exp.Paren):
            return self._kinds(side.this, names)
        if isinstance(side, exp.Literal):
            return {"text"} if side.is_string else {"number"}
        if isinstance(side, exp.Placeholder):
            values = [self.known.get(str(side.this).lower())]
        elif isinstance(side, exp.Column):
            values = [
                r.get(side.name.lower())
                for r in self.view.rows.get(names.get(side.table.lower(), ""), [])
            ]
        else:
            return set()
        return {
            "text" if isinstance(v, str) else "number" for v in values if v is not None
        }

    # ------------------------------------------------------------------------------------------------ the text's tree

    def _node(self, node: exp.Expression) -> Outcome:
        node = _inside(node)
        if isinstance(node, exp.Union):
            both = [self._node(node.this), self._node(node.expression)]
            states = {b.state for b in both}
            state = next(
                (s for s in ("picked", "open") if s in states),
                "empty" if states == {"empty"} else "not",
            )
            return Outcome(state, "union", both)
        if isinstance(node, (exp.Except, exp.Intersect)):
            both = [self._node(node.this), self._node(node.expression)]
            first, second = both[0].state, both[1].state
            surely = (
                first in ("not", "empty")
                or isinstance(node, exp.Except)
                and second in ("not", "empty")
            )
            return Outcome(
                first if surely else "open", type(node).__name__.lower(), both
            )
        if not isinstance(node, exp.Select):
            raise ValueError(f"a set of rows not read: {type(node).__name__}")
        return self._select(node)

    def _select(self, node: exp.Select) -> Outcome:
        rows, start, joins = self.view.rows, from_of(node), joins_of(node)
        sources = ([start.this] if start else []) + [j.this for j in joins]
        alias: dict[str, str] = {}
        inside: set[str] = set()
        out = Outcome("open")
        added_up = False
        outer = any(j.side for j in joins)
        for source in sources:
            name = source.name.lower() if isinstance(source, exp.Table) else ""
            if name and name not in self.statement.named:
                alias[source.alias_or_name.lower()] = name
                if name not in rows:
                    out.unread.append(source.name)
                elif not rows[name]:
                    out.empty.append(source.name)
                continue
            if not isinstance(source, (exp.Table, exp.Subquery)):
                raise ValueError(f"a source not read: {type(source).__name__}")
            made = self.statement.named[name] if name else source.this
            got = Outcome("open", "seen") if name in self._entered else self._node(made)
            out.inner.append(got)
            if name:
                self._entered.add(name)
            inside.add(source.alias_or_name.lower())
            base = _inside(made)
            if outer or _always_a_row(base):
                _loosen(got)
            added_up = (
                added_up or bool(base.find(exp.AggFunc)) or bool(base.args.get("group"))
            )
        where = node.args.get("where")
        chosen = conjuncts(where.this) if where is not None else []
        everything = chosen + [
            c
            for j in joins
            if j.args.get("on") is not None
            for c in conjuncts(j.args["on"])
        ]
        self._shown += len(everything)
        beside: list[tuple[str, str]] = []
        for word, part in (("having", None), ("connect", "connect")):
            clause = node.args.get(word)
            if clause is not None:
                parts = conjuncts(
                    clause.this if part is None else clause.args.get(part)
                )
                self._shown += len(parts)
                beside += [(p.sql("oracle"), word.upper()) for p in parts]
        out.unread += [t for k in out.inner for s in k.selects() for t in s.unread]
        left = outer and all(self._plain_left(j, alias, inside) for j in joins)
        if left:  # its ON takes no row away
            everything, outer = chosen, False
            may_miss = {j.this.name.lower() for j in joins}
            out.empty = [e for e in out.empty if e.lower() not in may_miss]
        out.limits = [c.sql("oracle") for c in everything if is_limit(c)]
        conditions = [c for c in everything if not is_limit(c)]
        blind: Why | None = None
        if outer:
            blind = ("text", "an outer join")
        elif any(word == "CONNECT" for _, word in beside):
            blind = ("text", beside[0][1])
        elif out.unread:
            blind = ("row", f"the rows of {', '.join(out.unread)} were not read")
        elif added_up:
            blind = ("text", "it reads rows that are added up inside")
        elif any(k.state != "picked" for k in out.inner):
            blind = ("value", "the SELECT inside is not settled")
        whys = [blind or self._lack(c, alias, inside) for c in conditions]
        sets: dict[int, tuple[int, int]] = {}
        if not blind and not out.empty:
            read = [i for i, why in enumerate(whys) if why is None or why[0] == "value"]
            try:
                found, out.pairings = self._sets(
                    [conditions[i] for i in read],
                    sources,
                    joins if left else [],
                    bool(out.inner),
                )
                sets = dict(zip(read, found, strict=True))
            except sqlite3.Error as err:
                blind = ("text", f"SQLite does not take it: {str(err)[:60]}")
            except OverflowError:
                blind = ("row", "too many row pairings to work out")
        for i, one in enumerate(conditions):
            why = blind or whys[i]
            out.conditions.append(self._condition(one, alias, why, sets.get(i, (0, 0))))
        out.conditions += [
            Condition(f"{word} {text}", why=("text", word)) for text, word in beside
        ]
        out.state = self._state(out, outer, blind)
        return out

    def _plain_left(
        self, join: exp.Join, alias: Mapping[str, str], inside: set[str]
    ) -> bool:
        """Whether the join is a LEFT JOIN of a table whose ON can be worked out."""
        on = join.args.get("on")
        return (
            isinstance(join.this, exp.Table)
            and join.this.name.lower() not in self.statement.named
            and (join.side or "").upper() == "LEFT"
            and on is not None
            and not _placeholders(on)
            and self._lack(on, alias, inside) is None
        )

    def _condition(
        self,
        one: exp.Expression,
        alias: Mapping[str, str],
        why: Why | None,
        sets: tuple[int, int],
    ) -> Condition:
        binds = _placeholders(one)
        unknown = sorted(binds - set(self.known))
        met, failed = (0, 0) if why else sets
        now = {}
        for col in one.find_all(exp.Column):
            table = alias.get(col.table.lower())
            if table in self.view.rows:
                found = self.view.rows[table][:4]
                now[f"{table}.{col.name.lower()}"] = [
                    str(v) if v is CHANGED else v
                    for r in found
                    for v in [r.get(col.name.lower(), "(not read)")]
                ]
        known = {b: self.known[b] for b in sorted(binds & set(self.known))}
        out = Condition(one.sql("oracle"), met, failed, why, now, known)
        if why is None and unknown:
            out.why = ("value", _not_known(unknown))
        return out

    @staticmethod
    def _state(out: Outcome, outer: bool, blind: Why | None) -> str:
        if outer:
            return "open"
        inner = [k.state for k in out.inner]
        if any(s in ("not", "empty") for s in inner):
            return "not" if "not" in inner else "empty"
        if out.empty:
            return "empty"
        if blind:
            return "open"
        if not out.pairings:
            return "empty"
        alive = sure = (1 << out.pairings) - 1
        for one in out.conditions:
            alive &= ~one.failed
            sure &= one.met
        return "picked" if sure else "open" if alive else "not"

    # ----------------------------------------------------------------------------------- the pairings, once each

    def _sets(
        self,
        conditions: list[exp.Expression],
        sources: list[exp.Expression],
        left: list[exp.Join],
        inner: bool,
    ) -> tuple[list[tuple[int, int]], int]:
        """For each condition the pairings that meet and that fail it, and how many pairings there are.  Every
        condition is worked out over the same pairings in the same order, so the sets can be laid over each other.
        """
        real = [
            s
            for s in sources
            if isinstance(s, exp.Table) and s.name.lower() in self.view.rows
        ]
        size = 1
        for table in real:
            size *= max(1, len(self.view.rows[table.name.lower()]))
        if size > MOST_PAIRINGS:
            raise OverflowError
        ids = ", ".join(f"{t.alias_or_name}.rowid" for t in real)
        if left:
            on = [
                f" LEFT JOIN {j.this.sql('sqlite')} ON {j.args['on'].sql('sqlite')}"
                for j in left
            ]
            pairs = sources[0].sql("sqlite") + "".join(on)
        else:
            pairs = ", ".join(s.sql("sqlite") for s in sources)
        tail = f" FROM {pairs}" + (f" ORDER BY {ids}" if ids else "")
        of: tuple = (self.view.number, self.columns, self.statement.with_clause, tail)
        if (
            inner
        ):  # rows of a SELECT inside have no order of their own: all its conditions in one go, never shared
            of += (next(self.rows.alone),)
        known = self.rows.pairings
        counted = (*of, "count")
        count = known.get(counted)
        if count is None:
            count = len(self._run("1", tail))
            known[counted] = count
        keys, asked = [], {}
        for one in conditions:
            ways = [f"({w.sql('sqlite')})" for w in both_ways(one, self.known) or [one]]
            key = (*of, tuple(ways), self._used(" ".join(ways)))
            keys.append(key)
            if key not in known:
                asked[key] = ways
        if asked:
            self._work_out(asked, tail, count)
        return [known[k] for k in keys], count

    def _used(self, sql: str) -> tuple:
        return tuple(
            (b, repr(self.known.get(b)))
            for b in sorted(set(re.findall(r":(\w+)", sql)))
        )

    def _run(self, what: str, tail: str) -> list[tuple]:
        sql = f"{self.statement.with_clause}SELECT {what}{tail}"
        return self.db.execute(
            sql, {b: self.known.get(b) for b in set(re.findall(r":(\w+)", sql))}
        ).fetchall()

    def _work_out(
        self, asked: Mapping[tuple, list[str]], tail: str, count: int
    ) -> None:
        found = self._run(", ".join(w for ways in asked.values() for w in ways), tail)
        at = 0
        for key, ways in asked.items():
            met, failed = bytearray(count), bytearray(count)
            for i, row in enumerate(found):
                truth = {
                    bool(v) for v in row[at : at + len(ways)]
                }  # a NULL condition picks no row, as a failed one
                if len(truth) == 1:  # two ways that differ leave it open
                    (met if truth.pop() else failed)[count - 1 - i] = 1
            self.rows.pairings[key] = (_bits(met), _bits(failed))
            at += len(ways)


def _bits(marks: bytearray) -> int:
    """The marks as one number, the first pairing its lowest bit."""
    return int(marks.translate(_DIGITS), 2) if marks else 0


_DIGITS = bytes([48, 49]) + bytes(range(2, 256))


def _not_known(names: list[str]) -> str:
    return f"the value of {', '.join(names)} is not known"


def worked(
    reader: Reader,
    text: str,
    known: Mapping[str, Any],
    rows: Rows,
) -> Outcome:
    """The outcome of a text; where a part of it is not read, one open condition that is the whole text."""
    said: Exception
    got = reader.read(text)
    if isinstance(got, Statement):
        try:
            return Worked(got, known, rows, rows.view(text)).outcome
        except (ValueError, KeyError, AttributeError, sqlite3.Error) as err:
            said = err
    else:
        said = got
    whole = "(the whole text) " + re.sub(r"\s+", " ", text)[:160]
    return Outcome(
        "open",
        conditions=[
            Condition(whole, why=("text", f"{type(said).__name__}: {str(said)[:90]}"))
        ],
    )


if sys.getrecursionlimit() < 10_000:  # long chains of AND in one text
    sys.setrecursionlimit(10_000)
