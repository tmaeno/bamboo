"""INTAKE (design B.1, draft 3.15.105): a run's question, five strings, to the keys the parts read.

:func:`intake` gives a :class:`Question` or a :class:`Stop`.  It reads the question (the output contract's Question),
the rows file, the map's views (:class:`Views`) and ROWS (laidrows).  It decides nothing among candidates.

- The kind gives the reading: default INTO, late and stuck NOT-OUT.
- The row is named by its class's identity and every table of the family life_of names, never by one table: the rows
  file does not say which table held it, and in a past window it may have been in another (R1623 6).
- V, the value asked about, is the question's text typed by the first of these whose ``str()`` equals it (R1623 5):
  - with a since on an attribute whose history is followed: the row the since names, and nothing else;
  - else the laid value (a laid NULL equals the text "None");
  - else, for a followed attribute, a value of its history: the question is about the latest stay of it.  Not for a
    stuck question, which asks about the stay open at the fetch: a row that holds another value then has none.
  Where none is equal the answer is the stop value-not-held.  The text is never decoded, and a laid value never takes
  its place.
- A since names a row that begins a stay in its class's status log; a row that repeats the value before it begins none.
  On an attribute with no followed history it is a point there (A.5; R1625 2, R1628 3): V comes from the laid value, and
  the value at that point is not shown (``since_shows_value`` False).  A late question with no since names no stay.
- ``held`` is ROWS' own answer for the laid value (R1): the claim "the row holds V at the fetch" rests on it.  A copy
  that may be ARCH-only types V all the same, and withholds that claim: a step that needs it withholds where ``held``
  does, and the reading's FETCH does not stand for it (DRIVER's to keep; R1628).
- ``premises``: where V, or the later row that ends the window, is read off a history row, the question rests on the
  premise the history is followed on, by the verdict the views give it (PinViews.record_holds); on nothing else.
- The window ends at a MOVE for late, at the FETCH for stuck.  For INTO it is MOVE where the followed history shows a
  later row with another value after the stay asked about, else FETCH; with no followed history FETCH says only that
  the row holds V at the fetch, never that it did not move (R1625 3).
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Protocol, Sequence, Union

from bamboo.codemap.core.keys import AttributeKey
from bamboo.codemap.sql.keys import ColumnKey, TableKey
from bamboo.querier import laidrows as R

DEFAULT, LATE, STUCK = "default", "late", "stuck"
INTO, NOT_OUT = "INTO", "NOT-OUT"
MOVE, FETCH = "MOVE", "FETCH"
READING = {DEFAULT: INTO, LATE: NOT_OUT, STUCK: NOT_OUT}

#: INTAKE's STOP forms (B.16; the output contract's appendix A)
SUBJECT_UNKNOWN, SUBJECT_AMBIGUOUS = "subject-unknown", "subject-ambiguous"
ROW_MISSING, SINCE_NOT_FOUND = "row-missing", "since-not-found"
#: and of a stuck question that says where the row should have gone (v0.10.21)
TO_NOT_A_STATUS, TO_IS_HELD = "to-not-a-status", "to-is-held"
SINCE_ON_STUCK, VALUE_NOT_HELD = "since-on-stuck", "value-not-held"

#: what a rows ask would have to bring before the stop is final
ROW, HISTORY = "row", "history"


class NamedLike(Protocol):
    """The map's answer to a subject's text: the attribute, or None with the candidates and the reason."""

    @property
    def attribute(self) -> Optional[AttributeKey]: ...
    @property
    def candidates(self) -> Sequence[AttributeKey]: ...
    @property
    def reason(self) -> str: ...


class Views(Protocol):
    """The map's views INTAKE reads: attribute_named, columns_of (no ``key`` column), a class's HistoryOf records, and
    the names of life_of's family tables."""

    def attribute_named(self, text: str) -> NamedLike: ...
    def columns_of(self, attribute: AttributeKey) -> Sequence[ColumnKey]: ...
    def histories_of(self, spec_class: str) -> Sequence[R.HistoryLike]: ...
    def family_of(self, spec_class: str) -> Sequence[str]: ...
    def record_holds(self, history: Any) -> str: ...


@dataclass(frozen=True)
class Stop:
    """A question INTAKE cannot take: its *form*, *why* for a reader, what a rows ask would have to bring (*need*), the
    subject's *candidates*, and for value-not-held the *found* value with its time and token."""

    form: str
    why: str
    need: Optional[str] = None
    candidates: tuple[AttributeKey, ...] = ()
    found: Any = None
    found_at: Optional[str] = None
    token: Optional[R.RowsToken] = None


@dataclass(frozen=True)
class Question:
    """The question in the parts' terms (module docstring).  *token* is where V was read, *since* the time asked;
    *premises*: what reading it so rests on."""

    reading: str
    window_end: str
    attribute: AttributeKey
    identity: tuple[tuple[AttributeKey, Any], ...]
    tables: tuple[TableKey, ...]
    value: Any
    token: R.RowsToken
    since: Optional[datetime.datetime] = None
    since_shows_value: bool = True
    held: Optional[R.ValueAnswer] = None
    premises: tuple[tuple[str, Optional[str]], ...] = ()


def _off_the_history(views: Views, own: R.HistoryLike) -> tuple[tuple[str, Optional[str]], ...]:
    return ((str(own.followed), views.record_holds(own)),)


def _class_name(attribute: AttributeKey) -> str:
    return str(getattr(attribute.owner, "qualname", "")).rsplit(".", 1)[-1]


def _identity(rows: Mapping[str, Any], attribute: AttributeKey, tables: Sequence[R.RowsTableLike], key: str,
              round_: int, file: str) -> Union[tuple[tuple[AttributeKey, Any], ...], str]:
    """The asked row's identity by attribute, one value each; or why it is not had.  The attributes are those the
    class's own tables spell in identity_attrs, their values R0's."""
    spec = _class_name(attribute)
    own = [t for t in tables if t.rows_of == spec and t.identity]
    laid = R.key_values(rows, own, round_, file)
    found: dict[str, Any] = {}
    for table in own:
        for spelled in table.identity_attrs:
            name = spelled.split(".", 1)[-1]
            column = R.identity_column(table, name)
            got = laid.value(ColumnKey(TableKey(table.name.lower()), column.lower())) if column is not None else None
            if got is not None:
                found[name] = got.value
    if not found:
        return "; ".join(laid.why()) or f"no table's rows_of names {spec!r} with an identity"
    if len(found) != 1:
        return f"an identity of {len(found)} attributes, and the question gives one key"
    if str(next(iter(found.values()))) != key:
        return "the laid row is another key's"
    return tuple((AttributeKey(attribute.owner, name), value) for name, value in found.items())


def _moved_after(rows: Sequence[R.HistoryRow], start: int) -> bool:
    """Whether a row after the one at *start* holds another value than it: the stay it begins has ended."""
    return any(one.value != rows[start].value for one in rows[start + 1:])


def intake(question: Mapping[str, Any], rows: Mapping[str, Any], views: Views, tables: Sequence[R.RowsTableLike],
           archive: R.ArchiveRuleLike, round_: int, file: str) -> Union[Question, Stop]:
    """The question in the parts' terms, or the stop it ends at (module docstring)."""
    kind, observed, since = question["kind"], question["observed"], question.get("since")
    if kind == STUCK and since:
        return Stop(SINCE_ON_STUCK, "a stuck question asks about the stay open at the fetch, and names no other")
    if kind == LATE and not since:
        return Stop(SINCE_NOT_FOUND, "a late question asks about one stay, and gives no since to name it")
    named = views.attribute_named(question["subject"])
    attribute = named.attribute
    if attribute is None:
        form = SUBJECT_AMBIGUOUS if len(named.candidates) > 1 else SUBJECT_UNKNOWN
        return Stop(form, named.reason, candidates=tuple(named.candidates))
    spec = _class_name(attribute)
    identity = _identity(rows, attribute, tables, question["key"], round_, file)
    if isinstance(identity, str):
        return Stop(ROW_MISSING, identity, need=ROW)
    # sorted, each once (the output contract's RowRef): they go into step ids, and lower-casing may move their order
    family = tuple(TableKey(name) for name in sorted({name.lower() for name in views.family_of(spec)}))
    if not family:
        return Stop(ROW_MISSING, f"no table of {spec}'s family is known, so the row has no table to be in")
    histories = views.histories_of(spec)
    own = next((h for h in histories if h.followed and h.attribute == attribute), None)

    def made(value: Any, token: R.RowsToken, end: str, **more: Any) -> Question:
        return Question(READING[kind], MOVE if kind == LATE else FETCH if kind == STUCK else end, attribute, identity,
                        family, value, token, **more)

    at: Optional[datetime.datetime] = None
    if since:
        followed = own or next((h for h in histories if h.followed), None)
        if followed is None:
            return Stop(SINCE_NOT_FOUND, f"no followed history of {spec}")
        read = R.history_rows(rows, spec, followed, round_, file)
        at = R.when(since)
        hits = [n for n, one in enumerate(read.rows) if one.time == at]
        if len(hits) != 1:
            return Stop(SINCE_NOT_FOUND, read.why or f"{len(hits)} history rows at the since", need=HISTORY)
        n = hits[0]
        row = read.rows[n]
        if n and read.rows[n - 1].value == row.value:
            return Stop(SINCE_NOT_FOUND, "the row at the since repeats the value before it, so it begins no stay")
        if own is not None:
            if str(row.value) != observed:
                return Stop(VALUE_NOT_HELD, "the row at the since holds another value", found=row.value,
                            found_at=str(row.time), token=row.token)
            return made(row.value, row.token, MOVE if _moved_after(read.rows, n) else FETCH, since=at,
                        premises=_off_the_history(views, own))  # fmt: skip

    columns = [c for c in views.columns_of(attribute)
               if any(t.rows_of == spec and t.name.lower() == c.table.name for t in tables)]
    laid = R.raw_value(rows, spec, columns[0].column, round_, file) if columns else None
    if laid is not None and str(laid.laid.value) == observed:
        held = R.value(rows, tables, columns[0], archive, round_, file)
        return made(laid.laid.value, laid.laid.token, FETCH, since=at, since_shows_value=not since, held=held)
    if own is not None and kind != STUCK:
        read = R.history_rows(rows, spec, own, round_, file)
        stays = [n for n, one in enumerate(read.rows) if str(one.value) == observed
                 and (not n or read.rows[n - 1].value != one.value)]
        if stays:
            row = read.rows[stays[-1]]
            return made(row.value, row.token, MOVE if _moved_after(read.rows, stays[-1]) else FETCH,
                        premises=_off_the_history(views, own))  # fmt: skip
    if laid is None:
        return Stop(ROW_MISSING, f"the row lays no {attribute.name}", need=ROW)
    return Stop(VALUE_NOT_HELD, "the row at the fetch holds another value", found=laid.laid.value, found_at=laid.as_of,
                token=laid.laid.token)
