"""The answer: every line that is left, each with its formula, the conditions round it and its inputs.

It rests on one thing that it does not check: that the statement named is the one that wrote the value.
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple, Optional

from .book import Book, ItemTable
from .calls import DefKey
from .formula import Formula, Meaning, assigned, head_of, never_empty
from .inputs import NO, Input, inputs_of
from .line import NO_THING, Line
from .panda import ENTITIES
from .pin import Pin
from .place import ATTRIBUTE, METHOD, OF_STATEMENT, OPEN_BIND, SETATTR, SQL, Place
from .rows import Rows
from .source import ancestors, targets
from .which import Left, narrow

RESTS_ON = "the statement is the one that wrote it"
#: How a condition round a line stands to the rows.
FITS, FITS_TODAY, AGAINST_TODAY, NOT_TOLD, LOOP = (
    "fits the row",
    "fits the values of today",
    "does NOT fit the values of today",
    "not told",
    "in a loop",
)


@dataclass(frozen=True)
class Question:
    """Why the column holds the value its row was written with.

    row: the row as it was written, as PanDA prints it
    statement: path, def and, where known, line of the statement that wrote it
    before: the row in the print before this one
    task, site, parameters: as they are today"""

    entity: str
    column: str
    row: Mapping[str, Any]
    path: str
    of: str
    line: Optional[int] = None
    before: Optional[Mapping[str, Any]] = None
    task: Optional[Mapping[str, Any]] = None
    site: Optional[Mapping[str, Any]] = None
    parameters: Optional[Mapping[str, Any]] = None

    @property
    def writer(self) -> DefKey:
        return DefKey(self.path, self.of)


class Condition(NamedTuple):
    line: int
    test: str
    went: bool  #: the way it must have gone
    stands: str


def _conditions(line: Line, statement: Any) -> list[Condition]:
    """From the outside in."""
    found = []
    for q, held, _, n in ancestors(statement, line.d):
        if isinstance(q, ast.If) and n is not q.test:
            body = held == "body"
            found.append(
                Condition(q.lineno, ast.unparse(q.test), body, _stands(line, q, body))
            )
        elif isinstance(q, ast.ExceptHandler):
            caught = ast.unparse(q.type) if q.type else "any"
            found.append(
                Condition(q.lineno, f"an error was caught: {caught}", True, NOT_TOLD)
            )
        elif isinstance(q, (ast.For, ast.While)):
            found.append(
                Condition(q.lineno, ast.unparse(q).partition("\n")[0], True, LOOP)
            )
        elif isinstance(q, ast.match_case):
            found.append(
                Condition(
                    q.pattern.lineno, f"case {ast.unparse(q.pattern)}", True, NOT_TOLD
                )
            )
    return found[::-1]


def _stands(line: Line, q: ast.If, body: bool) -> str:
    if line.told(q.test, q.lineno) is not None:
        return FITS
    line.rows.today = True
    try:
        told = line.told(q.test, q.lineno)
    finally:
        line.rows.today = False
    if told is None:
        return NOT_TOLD
    return FITS_TODAY if told == body else AGAINST_TODAY


class Answerer:
    def __init__(self, pin: Pin, book: Book) -> None:
        self.pin, self.book = pin, book
        self._added_to = self._heads_added_to()

    def answer(self, asked: Question) -> dict[str, Any]:
        found = _One(self, asked).answered()
        if found["answers"] == [] and "items" not in found and asked.line is not None:
            # no bind stands at that line: the def without it
            wide = _One(self, Question(**{**vars(asked), "line": None})).answered()
            if wide["answers"]:
                return {**wide, "line_not_matched": asked.line}
        return found

    def meaning(self, place: Place, column: str) -> Meaning:
        found: Meaning = self.pin.once(
            ("meaning", place, column),
            lambda: Formula(self.pin, place, column).meaning(),
        )
        return found

    def head_may_be_added(self, column: str) -> bool:
        return column in self._added_to

    def _heads_added_to(self) -> frozenset[str]:
        """The columns to whose head another line may add: some line of the code puts something and the column itself."""
        found = set()
        for columns in self.book.places.values():
            for column, places in columns.items():
                for place in places:
                    if place.how == ATTRIBUTE and self._puts_itself(
                        place.path, place.line, column
                    ):
                        found.add(column)
        for k, puts in self.pin.calls.puts.items():
            spec = k.name.partition(".")[0]
            for put in puts:
                if spec == ENTITIES[put.entity].spec and self._puts_itself(
                    k.path, put.line, put.column
                ):
                    found.add(put.column)
        return frozenset(found)

    def _puts_itself(self, path: str, line: int, column: str) -> bool:
        value = getattr(self.pin.statement(path, line), "value", None)
        return value is not None and any(
            isinstance(z, ast.Attribute) and z.attr.lower() == column
            for z in ast.walk(value)
        )


#: The lines of one candidate: one, and those that go on from it.
Candidate = list[dict[str, Any]]


class _One:
    """One question."""

    def __init__(self, answerer: Answerer, asked: Question) -> None:
        self.answerer, self.pin, self.asked = answerer, answerer.pin, asked
        self.column = asked.column.lower()
        spec = self.pin.panda.specs[ENTITIES[asked.entity].spec]
        self.elsewhere = {a.lower() for a in getattr(spec, "_suppAttrs", None) or ()}
        row = dict(asked.row)
        self.printed = (
            self.column in {name.lower() for name in row}
            and self.column not in self.elsewhere
        )
        if not self.printed:
            row[self.column] = None
        task = asked.task if asked.entity == "job" else None
        self.rows = Rows(self.pin, spec, row, task, asked.site, asked.parameters)
        self.value = self.rows.shown(self.column)
        self.left_out: list[tuple[str, int, str]] = []
        declared = {name.lower() for name in self.pin.panda.columns(spec)}
        self.places = answerer.book.of(
            asked.entity, self.column, self.column in declared
        )
        self.by_statement = [p for p in self.places if self._of_statement(p)]
        #: a bind of this very statement says it by itself; without the line it is only one of the candidates
        self.settled = bool(self.by_statement) and asked.line is not None
        self.candidates = (
            self.by_statement
            if self.settled
            else self.by_statement + self._from_elsewhere()
        )

    def _of_statement(self, p: Place) -> bool:
        if p.how not in OF_STATEMENT or p.path != self.asked.path:
            return False
        if (p.statement_of or p.of or "").split(".")[-1] != self.asked.writer.last:
            return False
        return self.asked.line is None or self.asked.line in (p.statements or (p.line,))

    def _from_elsewhere(self) -> list[Place]:
        """The lines that put it into the thing that the statement then writes."""
        by = f"{self.asked.path}::{self.asked.writer.last}"
        return [
            p
            for p in self.places
            if p.how in (ATTRIBUTE, METHOD, SETATTR)
            and (not self.printed or not p.written_by or by in p.written_by)
            and (p.how != SETATTR or p.written_by)
        ]

    def answered(self) -> dict[str, Any]:
        found: dict[str, Any] = {
            "column": self.asked.column,
            "rests_on": RESTS_ON,
            "value": self.value if self.printed else None,
            "printed": self.printed,
            "lines_in_code": len(self.places),
        }
        if self.asked.before is not None:
            found["changed"] = self._changed(self.asked.before)
        table = self.answerer.book.items_of(self.asked.entity, self.column)
        if table and self.printed and not self.settled:
            return found | self._by_items(table)
        candidates = self._candidates()
        answers = self._grouped(candidates)
        found["left_out"] = self.left_out
        found["answers"] = [{"lines": one[0], "same": one[1:]} for one in answers]
        found["lines_left"] = sum(len(c) for one in answers for c in one)
        if not answers:
            found["not_found"] = (
                "no line of the code that puts this column was found for this statement"
            )
        return found

    def _changed(self, before: Mapping[str, Any]) -> dict[str, list[Any]]:
        """What this write changed, as the two prints show it: a copy of another column's old value is read from here."""
        was = {name.lower(): value for name, value in before.items()}
        return {
            name: [was[name.lower()], value]
            for name, value in self.asked.row.items()
            if name.lower() in was
            and name.lower() not in self.elsewhere
            and repr(was[name.lower()]) != repr(value)
        }

    # --- a column of items

    def _by_items(self, table: ItemTable) -> dict[str, Any]:
        """Each item is said for itself."""
        before = self.asked.before
        was = None
        if before is not None:
            was = _items(
                next(
                    (v for name, v in before.items() if name.lower() == self.column),
                    None,
                )
            )
        now = _items(self.value)
        items = [
            {
                "item": item,
                "since": (
                    "not known"
                    if was is None
                    else "before this write" if item in was else "this write"
                ),
                "lines": table.items.get(_name(item), []),
                "any": table.any,
                "known": _name(item) in table.items,
            }
            for item in now
        ]
        held = {_name(item) for item in now}
        gone = [item for item in was or () if _name(item) not in held]
        found: dict[str, Any] = {
            "items": items,
            "taken_away": [
                {"item": item, "lines": table.taken_away.get(_name(item), [])}
                for item in gone
            ],
            "carried_by": table.whole,
            "answers": len(items),
        }
        if self.by_statement:
            found["or_by_the_sql"] = [self._aside(p) for p in self.by_statement]
        found["not_found"] = [
            one["item"]
            for one in items
            if not one["lines"] and one["since"] != "before this write"
        ]
        return found

    # --- the lines

    def _candidates(self) -> list[Candidate]:
        attributes = [p for p in self.candidates if p.how == ATTRIBUTE]
        others = [p for p in self.candidates if p.how != ATTRIBUTE]
        if not self.printed:  # no line can be left out on its value
            return [
                self._unprinted(p) if p.how == ATTRIBUTE else [self._aside(p)]
                for p in self.candidates
            ]
        found = self._narrowed(attributes) if attributes else []
        for p in others:
            constant = p.constant if p.how == SETATTR else None
            if constant and not self.rows.fits(self.column, constant[1]):
                self._leave_out(p, f"puts {constant[1]!r}")
            else:
                found.append([self._aside(p)])
        return found

    def _leave_out(self, p: Place, why: str) -> None:
        self.left_out.append((p.path, p.line, why))

    def _narrowed(self, places: Sequence[Place]) -> list[Candidate]:
        narrowed = narrow(self.rows, self.column, places, self.asked.writer)
        self.left_out += [
            (one.place.path, one.place.line, one.why) for one in narrowed.out
        ]
        found = []
        for group in _groups(narrowed.left, self.column):
            lines = []
            for one in group:
                if one.line is None:
                    lines.append(
                        _line(one.place, one.place.formula, [], [_not_read(one.place)])
                    )
                    continue
                e = assigned(one.statement)
                ast.fix_missing_locations(e)
                lines.append(
                    _line(
                        one.place,
                        ast.unparse(e),
                        *self._round(one.line, one.statement, e),
                    )
                    | {"today": narrowed.against_today.get(one.place.at)}
                )
            found.append(lines)
        return found

    def _round(
        self, line: Line, statement: Any, e: Any
    ) -> tuple[list[Condition], list[Input]]:
        return _conditions(line, statement), inputs_of(
            line, e, statement.lineno, self.asked.before
        )

    def _unprinted(self, p: Place) -> Candidate:
        statement = self.pin.statement(p.path, p.line)
        into = [t for t in targets(statement) if isinstance(t, ast.Attribute)]
        line = Line(
            self.rows, p.path, p.line, ast.unparse(into[0].value) if into else NO_THING
        )
        value = getattr(statement, "value", None)
        given = (
            inputs_of(line, value, statement.lineno, self.asked.before)
            if value is not None
            else [_not_read(p)]
        )
        return [_line(p, p.formula, _conditions(line, statement), given)]

    def _aside(self, p: Place) -> dict[str, Any]:
        """A line that the narrowing does not read: a bind, the statement's own text, or a call of a method."""
        if p.how == SQL:
            return _line(
                p, p.formula, [], [Input(p.formula, NO, "worked out by the DB")]
            )
        statement = self.pin.statement(p.path, p.line)
        given = self._given(p, statement)
        more: dict[str, Any] = {}
        if p.how in (OPEN_BIND, SETATTR):
            more = {
                "name": p.name,
                "how_named": p.how_named,
                "any_column": p.any_column,
            }
            if p.callers:
                more["callers"] = p.callers
        if given is None:
            return _line(p, p.formula, [], [_not_read(p)]) | more
        line = Line(self.rows, p.path, statement.lineno, NO_THING)
        parts = [given]
        if p.how == METHOD and isinstance(given, ast.Call):
            parts = [*given.args, *(k.value for k in given.keywords)]
            more["puts"] = list(self.answerer.meaning(p, self.column).formulas)
        handed = [
            one
            for e in parts
            for one in inputs_of(line, e, statement.lineno, self.asked.before)
        ]
        return _line(p, ast.unparse(given), _conditions(line, statement), handed) | more

    def _given(self, p: Place, statement: Any) -> Any:
        """The expression that the line gives: of a method, the call itself."""
        calls = [n for n in ast.walk(statement) if isinstance(n, ast.Call)]
        if p.how == METHOD:
            last = p.formula.split(".")[-1]
            return next(
                (n for n in calls if getattr(n.func, "attr", None) == last), None
            )
        if p.how == SETATTR:
            return next(
                n
                for n in calls
                if getattr(n.func, "id", None) == "setattr" and n.lineno == p.line
            ).args[2]
        for n in ast.walk(statement):
            if isinstance(n, ast.Dict):
                for key, value in zip(n.keys, n.values, strict=False):
                    if isinstance(key, ast.Constant) and key.lineno <= p.line <= (
                        value.end_lineno or 0
                    ):
                        if str(key.value).lower() == p.bind:
                            return value
        return getattr(statement, "value", None)

    # --- the same answer

    def _grouped(self, candidates: list[Candidate]) -> list[list[Candidate]]:
        """The same formula on the same inputs is one answer.  A text whose fixed head is not the head of the value was not
        it."""
        places = {p.at: p for p in self.candidates}
        found: dict[Any, list[Candidate]] = defaultdict(list)
        for lines in candidates:
            at = [(one["path"], one["line"]) for one in lines]
            p = places.get(at[0])
            why = (
                self._another_text(p)
                if p and len(lines) == 1 and p.how == ATTRIBUTE and self.printed
                else None
            )
            if p and why:
                self._leave_out(p, why)
                continue
            first = self._says(p) if p and p.how not in (OPEN_BIND, SETATTR) else ()
            rest = tuple(self._says(places[one]) for one in at[1:] if one in places)
            found[(first, rest) if first else at[0]].append(lines)
        return list(found.values())

    def _says(self, p: Place) -> tuple[str, ...]:
        return tuple(sorted(self.answerer.meaning(p, self.column).formulas))

    def _another_text(self, p: Place) -> Optional[str]:
        """Why the line put another text than the row shows."""
        value = self.value
        if value is not None and not isinstance(value, str):
            return None
        if not self.answerer.head_may_be_added(self.column):
            said = self.answerer.meaning(p, self.column)
            heads = [head_of(text) for text in sorted(said.formulas)]
            if said.whole and heads:
                if value is None and all(h.strip() and h not in "NULL" for h in heads):
                    return "puts a text that is never empty"
                if (
                    value
                    and all(heads)
                    and not any(self._may_begin(value, h) for h in heads)
                ):
                    return f"puts {heads[0]!r}"[:85]
        statement = self.pin.statement(p.path, p.line)
        if (
            value is None
            and isinstance(statement, ast.Assign)
            and never_empty(statement.value)
        ):
            return "puts a text that is never empty"
        return None

    def _may_begin(self, value: str, head: str) -> bool:
        cut = self.rows.cut_at(self.column)
        return (
            value.startswith(head)
            or head.startswith(value)
            and cut is not None
            and len(value) >= cut
        )


def _not_read(p: Place) -> Input:
    return Input(p.formula, NO, "the line could not be read")


def _line(
    p: Place, formula: str, conditions: list[Condition], given: list[Input]
) -> dict[str, Any]:
    return {
        "path": p.path,
        "line": p.line,
        "def": p.of,
        "formula": formula,
        "conditions": conditions,
        "inputs": given,
    }


def _goes_on(one: Left, column: str) -> bool:
    """Whether the line hangs on what the very thing it puts held, not on the same column of another."""
    line: Any = one.line
    return isinstance(one.statement, ast.AugAssign) or any(
        isinstance(z, ast.Attribute)
        and isinstance(z.ctx, ast.Load)
        and z.attr.lower() == column
        and ast.unparse(z.value) == line.thing
        for z in ast.walk(one.statement.value)
    )


def _groups(left: Sequence[Left], column: str) -> list[list[Left]]:
    """The lines of one def that go together: one, and the later ones that hang on what it put."""
    by_def: dict[tuple[str, Optional[str]], list[Left]] = defaultdict(list)
    for one in sorted(left, key=lambda x: x.place.at):
        by_def[(one.place.path, one.place.of)].append(one)
    found = []
    for several in by_def.values():
        hangs = [one for one in several if one.line and _goes_on(one, column)]
        first = [one for one in several if one not in hangs]
        # with none of the others before it, a line has nothing here to hang on
        alone = [
            h for h in hangs if not any(f.place.line < h.place.line for f in first)
        ]
        if alone:
            found.append(alone)
        for one in first:
            found.append([one, *(h for h in hangs if h.place.line > one.place.line)])
    return found


def _items(value: Any) -> list[str]:
    return (
        [] if value in (None, "", "NULL") else [i for i in str(value).split(",") if i]
    )


def _name(item: str) -> str:
    return re.split("[=:]", item)[0]
