"""One SELECT's text as a tree whose conditions can be worked out on rows: what the text leaves open made into
values that have to be handed in, and every column given its own table.

What this cannot read raises :class:`NotRead`; nothing is guessed."""

from __future__ import annotations

import functools
import itertools
import re
from collections.abc import Collection, Mapping
from typing import Any, NamedTuple

import sqlglot
from sqlglot import exp

#: The present moment, in days: every time is a number of days, and a row's time is this less its age.
NOW = 1000.0


class Clock(NamedTuple):
    """The time of the run and so many seconds."""

    seconds: float

    @property
    def day(self) -> float:
        return NOW + self.seconds / 86400


_MARKS = re.compile("[\ue000-\uf8ff]")
_COMMENT = re.compile(r"/\*.*?\*/", re.S)
_HOLE = re.compile(r"\{\w*\}")
_UNIT = {"DAY": 1, "HOUR": 24, "MINUTE": 1440, "SECOND": 86400}


class NotRead(ValueError):
    """The text has a part this does not read."""


# ---------------------------------------------------------------------------------------------- the text's holes


def _outermost(text: str) -> str:
    """The text with what stands in brackets or quotes blanked, letter for letter as long."""
    out, depth, quoted = [], 0, False
    for ch in text:
        if ch == "'":
            quoted = not quoted
            out.append(" ")
            continue
        if quoted:
            out.append(" ")
            continue
        if ch == ")":
            depth -= 1
        out.append(ch if depth == 0 and ch not in "()" else " ")
        if ch == "(":
            depth += 1
    return "".join(out)


_AFTER_WHERE = re.compile(r"\b(GROUP|ORDER)\s+BY\b|\bHAVING\b|\bFOR\s+UPDATE\b", re.I)
_COLUMN_HOLE = re.compile(
    r"\s*(?:\w+\.)?\{\w*\}\s*(?:=|<>|!=|<=?|>=?)\s*(?::\w*\{\w*\}|:\w+|'[^']*'|\d+)\s*"
)


def unread_columns_apart(text: str) -> str:
    """A condition whose COLUMN the code fills (``t.{} = :{}``) made one condition nobody can say, so that it alone
    stays open.  Only where it is one of the outermost conditions joined by AND; else the text as it was.
    """
    bare = _MARKS.sub("", text)
    flat = _outermost(bare)
    where = list(re.finditer(r"\bWHERE\b", flat, re.I))
    if len(where) != 1 or re.search(r"\b(UNION|MINUS|INTERSECT)\b", flat, re.I):
        return text
    start = where[0].end()
    end = _AFTER_WHERE.search(flat, start)
    stop = end.start() if end else len(flat)
    if re.search(r"\bOR\b", flat[start:stop], re.I):
        return text
    ands = [
        start + at
        for m in re.finditer(r"\bAND\b", flat[start:stop], re.I)
        for at in m.span()
    ]
    cuts = [start, *ands, stop]
    out, count = bare[:start], itertools.count()
    hit = False
    for i in range(0, len(cuts) - 1, 2):
        part = bare[cuts[i] : cuts[i + 1]]
        if _COLUMN_HOLE.fullmatch(part):
            part, hit = f" :column_unread_{next(count)} = 1 ", True
        out += part + (bare[cuts[i + 1] : cuts[i + 2]] if i + 2 < len(cuts) else "")
    return out + bare[stop:] if hit else text


def filled(text: str) -> str:
    """A hole where a VALUE stands becomes a value that must be handed in; one in the list of what is returned does
    not matter; any other raises."""
    text = _MARKS.sub("", text)
    text = re.sub(r"\{\w*\}\.", "S.", text)
    text = re.sub(r"(rownum\s*<=?\s*)\{\w*\}", r"\g<1>1", text, flags=re.I)
    count = itertools.count()

    def value(m: re.Match) -> str:
        return f"{m[1]}:hole_{next(count)}"

    text = re.sub(r"(\bIN\s*\(\s*):\w*\{\w*\}", value, text, flags=re.I)
    text = re.sub(r"(=\s*):\w*\{\w*\}", value, text)
    text = re.sub(r"([-+*/<>=]\s*)\{\w*\}", value, text)
    head = re.match(r"\s*SELECT\b.*?\bFROM\b", text, flags=re.S | re.I)
    if head and "(" not in head[0]:
        text = (
            _HOLE.sub("rownum", head[0]).replace(".rownum", ".x_") + text[head.end() :]
        )
    hole = _HOLE.search(text)
    if hole:
        before = text[max(0, hole.start() - 40) : hole.start()]
        table = re.search(r"\bFROM\s*$", before, re.I)
        column = re.search(r"\bWHERE\s*$", before, re.I)
        what = (
            "table name"
            if table
            else "column name" if column else "a piece of the conditions"
        )
        raise NotRead(f"hole: {what}")
    return text


# ----------------------------------------------------------------------------------------------- the text's tree


def _days(node: exp.Expression) -> exp.Expression:
    if isinstance(node, (exp.CurrentDate, exp.CurrentTimestamp)) or (
        isinstance(node, exp.Column) and node.name.lower() == "sysdate"
    ):
        return exp.Literal.number(NOW)
    if isinstance(node, exp.Interval):
        unit = (node.unit.name if node.unit else "DAY").upper()
        return exp.Literal.number(float(node.this.name) / _UNIT[unit])
    return node


def _parsed(text: str) -> exp.Expression:
    query = sqlglot.parse_one(text, read="oracle")
    for one in query.find_all(exp.Select):
        for part in ("locks", "hint", "order"):
            one.set(part, None)
    for table in query.find_all(exp.Table):
        table.set("db", None)
    return query.transform(_days)


def from_of(select: exp.Select) -> exp.Expression | None:
    return select.args.get("from") or select.args.get("from_")


def joins_of(select: exp.Select) -> list[exp.Join]:
    return select.args.get("joins") or []


def _scopes(node: exp.Expression) -> list[list[exp.Table]]:
    """The tables of each SELECT round the node, the nearest first."""
    out = []
    select = node.find_ancestor(exp.Select)
    while select is not None:
        sources = [from_of(select), *joins_of(select)]
        out.append(
            [s.this for s in sources if s is not None and isinstance(s.this, exp.Table)]
        )
        select = select.find_ancestor(exp.Select)
    return out


def _qualify(
    query: exp.Expression, schema: Mapping[str, Collection[str]]
) -> dict[str, set[str]]:
    """Give each table only its own columns, and put a JSON field into one name; table -> the columns it is asked for."""
    for one in list(query.find_all(exp.Dot)):
        if not isinstance(one.parent, exp.Dot):
            one.replace(exp.column("j_" + re.sub(r"\W", "_", one.sql()).lower()))
    names = {t.name.lower() for t in query.find_all(exp.Table)}
    for select in query.find_all(exp.Select):
        for col in select.find_all(exp.Column):
            if not col.args.get("db"):
                continue
            if col.table.lower() in names:
                col.set("db", None)
            else:
                field = f"j_{col.table.lower()}_{col.name.lower()}"
                col.replace(exp.column(field, table=col.args["db"].name))
    own: dict[str, set[str]] = {}
    for col in list(query.find_all(exp.Column)):
        name, scopes = col.name.lower(), _scopes(col)
        if col.table:
            for tables in scopes:
                hit = [
                    t for t in tables if t.alias_or_name.lower() == col.table.lower()
                ]
                if hit:
                    own.setdefault(hit[0].name.lower(), set()).add(name)
                    break
            continue
        if name in ("rownum", "sysdate", "x_"):
            continue
        for tables in scopes:
            hit = [t for t in tables if name in schema.get(t.name.lower(), ())]
            if len(hit) > 1:
                raise NotRead(f"name fits two tables: {name}")
            if hit:
                col.set("table", exp.to_identifier(hit[0].alias_or_name))
                own.setdefault(hit[0].name.lower(), set()).add(name)
                break
        else:
            if scopes and len(scopes[0]) == 1:
                own.setdefault(scopes[0][0].name.lower(), set()).add(name)
            elif (
                scopes
                and len(scopes[0]) > 1
                and col.find_ancestor(exp.Where, exp.Join, exp.Having) is not None
            ):
                raise NotRead(f"table of a column not known: {name}")
    return own


def conjuncts(node: exp.Expression) -> list[exp.Expression]:
    while isinstance(node, exp.Paren):
        node = node.this
    if isinstance(node, exp.And):
        return conjuncts(node.this) + conjuncts(node.expression)
    return [node]


def conditions_in(query: exp.Expression) -> int:
    """How many conditions have to be shown: every AND-part of every WHERE, ON, HAVING and CONNECT BY that stands in
    no other condition."""
    count = 0
    said: Any
    for node in query.find_all(exp.Where, exp.Having, exp.Join, exp.Connect):
        parent, inside = node.parent, False
        while parent is not None:
            on = isinstance(parent, exp.Join) and parent.args.get("on") is not None
            if (
                isinstance(parent, (exp.Where, exp.Having))
                or on
                and node.find_ancestor(exp.Subquery) is None
            ):
                inside = True
            parent = parent.parent
        if inside:
            continue
        if isinstance(node, exp.Join):
            said = node.args.get("on")
        elif isinstance(node, exp.Connect):
            said = node.args.get("connect")
        else:
            said = node.this
        if said is not None:
            count += len(conjuncts(said))
    return count


def is_limit(condition: exp.Expression) -> bool:
    """``ROWNUM < n`` and its like, standing alone: a cut by number, no word on the row.  Any other use of ROWNUM is a
    condition that is not read."""
    if not isinstance(condition, (exp.LT, exp.LTE, exp.EQ)):
        return False
    value = condition.expression
    if isinstance(condition, exp.EQ) and value.sql() != "1":
        return False
    return _is_rownum(condition.this) and isinstance(
        value, (exp.Literal, exp.Placeholder)
    )


def _is_rownum(node: exp.Expression) -> bool:
    return isinstance(node, exp.Column) and node.name.lower() == "rownum"


def _joins_read(query: exp.Expression) -> None:
    """The ways of joining that are read: a comma or CROSS JOIN, a JOIN with ON, and one with a side and ON, which
    :mod:`.conditions` works out or leaves open.  Any other raises."""
    for one in query.find_all(exp.Join):
        side, on = one.side, one.args.get("on")
        kind = (one.kind or "").upper()
        if (
            one.args.get("using")
            or one.args.get("method")
            or kind not in ("", "INNER", "OUTER", "CROSS")
            or bool(side) != (on is not None)
            and (side or kind == "CROSS")
        ):
            raise NotRead(f"a join not read: {one.sql('oracle')[:60]}")
    for col in query.find_all(exp.Column):
        if col.args.get("join_mark"):
            raise NotRead(f"a join not read: {col.sql('oracle')}")


class Statement:
    """A text read once: its tree, the columns it asks of each table, its WITH names and how many conditions it has."""

    def __init__(self, text: str, schema: Mapping[str, Collection[str]]):
        text = _COMMENT.sub(" ", text)
        text = re.sub(
            r"'[^']*'|:(\w+)", lambda m: ":" + m[1].lower() if m[1] else m[0], text
        )
        self.text = text
        self.query = _parsed(filled(unread_columns_apart(text)))
        _joins_read(self.query)
        self.own = _qualify(self.query, schema)
        self.conditions = conditions_in(self.query)
        self.named = {c.alias.lower(): c.this for c in self.query.find_all(exp.CTE)}
        self.tables = {t.name.lower() for t in self.query.find_all(exp.Table)} - set(
            self.named
        )
        clause = self.query.args.get("with") or self.query.args.get("with_")
        self.with_clause = clause.sql("sqlite") + " " if clause is not None else ""


class Reader:
    """Statements of one map, each text read once."""

    def __init__(self, schema: Mapping[str, Collection[str]]):
        self.schema = schema
        self.read = functools.lru_cache(maxsize=None)(self._read)

    def _read(self, text: str) -> Statement | Exception:
        try:
            return Statement(text, self.schema)
        except (
            NotRead,
            sqlglot.errors.SqlglotError,
            KeyError,
            ValueError,
            AttributeError,
            TypeError,
        ) as err:
            return err
