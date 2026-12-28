"""Where the parts a program fills into a statement's text stand, by the text alone.

A part that is filled in is a hole, ``{}``.  Most stand for a value, a name or a list, and the readers of the text say so.
Two kinds of places are asked about here, as a hole there may hold what no reader of the text sees:

- **where a statement may begin** (:func:`begins_at`): what is filled in may be a statement of its own.
  ``"UPDATE a SET b=:c; " + sql`` writes what ``sql`` does, and so does ``"WITH x AS (" + sql + ") SELECT ..."``.
  In a text whose first word is none of :data:`VERBS` any hole that is no name may: ``BEGIN {}; END;``,
  ``EXPLAIN PLAN FOR {}``, or the rest of a statement with no beginning, ``AND a=1 {}``.
- **after a part that is whole** (:func:`loose`): a value, a table, an order needs nothing behind it, so what is filled in
  goes on with the statement: ``UPDATE a SET b=:c {}`` may be told there which rows it changes, and other columns.

Neither looks at how the text was put together: a word is a word and a bracket a bracket, comments and the marks of a
repeated part are blanks, and what stands in quotes is a value.  A comment to the line's end ends at a hole: a text whose
blanks were made one no longer says where its line did."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import NamedTuple, Optional

#: The first words of the statements whose texts are read.
VERBS = frozenset({"SELECT", "INSERT", "UPDATE", "DELETE", "MERGE", "WITH", "SET", "ALTER"})
#: The words that begin what a WITH stands before.
_MAIN = VERBS - {"WITH", "SET", "ALTER"}
#: The words that part one query's rows from another's.
_PARTS = frozenset({"UNION", "MINUS", "INTERSECT", "EXCEPT"})
#: Each word that begins a clause, and the clause: those of rows, those of a statement's columns, and the condition.
_CLAUSES = {
    **dict.fromkeys(("FROM", "JOIN", "GROUP", "HAVING", "ORDER", "LIMIT", "OFFSET", "FETCH", "CONNECT", "START"), "rows"),
    **dict.fromkeys(("SELECT", "INSERT", "VALUES", "RETURNING", "WITH", "FOR"), "other"),
    "UPDATE": "rows", "DELETE": "rows", "SET": "set", "WHERE": "where",
}  # fmt: skip
#: The words after which something has to come: a hole behind one is that.
_ASKS = frozenset({
    "ALL", "AND", "ANY", "AS", "BETWEEN", "BY", "CASE", "CROSS", "DISTINCT", "ELSE", "ESCAPE", "EXISTS", "FIRST", "FULL", "IN",
    "INNER", "INTO", "IS", "LEFT", "LIKE", "MATERIALIZED", "NATURAL", "NEXT", "NOT", "NULLS", "ON", "ONLY", "OR", "OUTER",
    "PRIOR", "RIGHT", "SOME", "THEN", "TO", "UNIQUE", "USING", "WHEN", *_PARTS, *_CLAUSES,
})  # fmt: skip
_TOKEN = re.compile(
    r"(?P<blank>\s+|/\*.*?\*/|--[^\n{}]*|[\ue000\ue001])|(?P<quoted>'(?:[^']|'')*'|\"[^\"]*\")"
    r"|(?P<hole>\{\d*\})|(?P<word>:?[\w$#]+)|(?P<sign>.)",
    re.DOTALL,
)


class _Token(NamedTuple):
    kind: str
    text: str
    start: int
    end: int


def _tokens(text: str) -> list[_Token]:
    return [_Token(str(one.lastgroup), one.group().upper(), *one.span()) for one in _TOKEN.finditer(text)
            if one.lastgroup != "blank"]  # fmt: skip


def _names(tokens: list[_Token], at: int) -> bool:
    """Whether the hole at *at* is a name or a part of one: beside a dot, or right behind TABLE."""
    before = tokens[at - 1].text if at else ""
    return before in ("TABLE", ".") or at + 1 < len(tokens) and tokens[at + 1].text == "."


def begins_at(text: str) -> Optional[int]:
    """Where a hole of *text* stands at which a statement may begin, past the text's own beginning (a text that begins with
    a hole says nothing at all, and is asked about elsewhere); None where none does."""
    tokens = _tokens(text)
    first = next((one for one in tokens if one.text != "("), None)
    if first is None or first.kind == "hole":
        return None
    if first.text not in VERBS:
        return next((one.start for at, one in enumerate(tokens) if one.kind == "hole" and not _names(tokens, at)), None)
    depth, new, headed = 0, True, False  # *new*: no word of the statement yet; *headed*: a WITH whose statement is to come
    heads: list[bool] = []  # of each open bracket: whether a WITH's query begins right behind it
    for at, one in enumerate(tokens):
        before = tokens[at - 1] if at else None
        if one.kind == "hole" and not _names(tokens, at):
            behind = before is not None and before.text == "(" and heads[-1:] == [True]
            if new or behind or headed and depth == 0 and before is not None and before.text == ")":
                return one.start
        elif one.text == "(":
            depth += 1
            heads.append(headed and before is not None and (before.text in ("AS", "MATERIALIZED")
                                                            or before.text == "(" and heads[-1:] == [True]))  # fmt: skip
        elif one.text == ")":
            depth -= 1
            del heads[-1:]
        elif one.text == ";":
            depth, new, headed = 0, True, False
            heads.clear()
            continue
        elif one.kind == "word" and depth == 0:
            headed = one.text == "WITH" if new else headed and one.text not in _MAIN
        new = new and one.text == "("
    return None


class Loose(NamedTuple):
    """A hole behind a part that is whole: where it stands, and whether it may go on with a SET's columns (*sets*) and with
    which rows are meant (*rows*)."""

    at: int
    sets: bool
    rows: bool


@dataclass
class _Block:
    """A query, or what else stands between two brackets.  *asks*: whether its rows are the statement's."""

    asks: bool
    clause: str = ""
    where: bool = False
    found: list[tuple[int, str]] = field(default_factory=list)

    def ended(self) -> Iterator[Loose]:
        for at, clause in self.found if self.asks else ():
            rows = clause == "rows" or not self.where
            if clause == "set" or rows:  # a set's hole behind a value, and any where no WHERE follows
                yield Loose(at, clause == "set", rows)
        self.clause, self.where, self.found = "", False, []


def loose(text: str) -> list[Loose]:
    """The holes of *text* that go on with the statement behind a part that is whole, but those of a WHERE, which its own
    reading says.  Of a query inside, only where its rows are the statement's: in a FROM, a WITH, or a query in brackets;
    what is asked in a condition, or set, is read where it stands."""
    tokens = _tokens(text)
    found: list[Loose] = []
    blocks = [_Block(True)]
    for at, one in enumerate(tokens):
        block, before = blocks[-1], tokens[at - 1] if at else None
        if one.text == "(":
            named = before is not None and before.kind == "word" and before.text not in _ASKS  # a function's, a column list's
            query = block.clause in ("", "rows") or block.clause == "other" and before is not None and before.text in (
                "AS", "MATERIALIZED", "(", ")")  # fmt: skip
            blocks.append(_Block(block.asks and query and not named))
        elif one.text == ")" and len(blocks) > 1:
            found += blocks.pop().ended()
        elif one.text in _PARTS or one.text == ";":
            found += block.ended()
        elif one.text in _CLAUSES and not (before is not None and before.text in (".", "FOR")):
            block.clause = _CLAUSES[one.text]
            block.where = block.where or block.clause == "where"
        elif one.kind == "hole" and before is not None and not _names(tokens, at) and block.clause in ("rows", "set"):
            whole = before.kind in ("quoted", "hole") or before.text == ")" or (
                before.kind == "word" and before.text not in _ASKS)  # fmt: skip
            # right behind a word it may be the word's end: where the word's part ends there too, it may as well be a WHERE
            ends = at + 1 == len(tokens) or tokens[at + 1].text in (")", ";", *_PARTS, *_CLAUSES)
            if block.clause == "set" and before.text in ("SET", ","):  # assignments, which the reading of the SET says
                block.found.append((one.start, "assignments"))
            elif whole and (before.kind != "word" or before.end < one.start or at + 1 == len(tokens) and block.clause == "set"):
                block.found.append((one.start, block.clause))
            elif whole and ends:
                block.found.append((one.start, "word"))
    while blocks:
        found += blocks.pop().ended()
    return found
