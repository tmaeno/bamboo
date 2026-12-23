"""Which print shows the binds a statement is handed, and what a line of it says (design_v44 d2, part B).

PanDA often logs a statement with its binds beside the run of it: ``tmpLog.debug(sqlU + sql + comment + str(varMap))``,
then ``self.cur.execute(sqlU + sql + comment, varMap)``.  A line of that print says what the run was given: the columns
the statement sets, the row it takes and the value of each bind.  :meth:`BindPrints.of` gives the prints of a run whose
dict is the one the run is handed; :meth:`BindPrints.read` reads a line of one.

**The dict is the same** where the print's hole is the run's second argument, a name, printed whole (``str(varMap)``,
``{varMap}``), and nothing on any way from the one to the other, past neither again, may have changed what the name
holds: no binding of it, no store into the dict, no call it is handed to that may change it, and, where another name may
hold the dict (:mod:`bamboo.codemap.panda.bindfills`), nothing that runs at all.

**The text is the run's** where the message holds, right before the dict, the pieces of the run's first argument: the
same strings and names, no name of them bound on any way between.  It may lack the comment that ends the run's text.

What a line does **not** say: that the print must come before every run, that the run came after the line, that it
changed a row, or that its transaction was committed.  Taken: the log call, and the ``repr`` of a value, change no dict,
and a name in the text holds a string, which nothing changes in place.
A dict written into the call has no name, and one printed in parts is not whole: neither is given.
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.flowview import (
    _header_nodes,
    _own_statements,
    _statement_holding,
)
from bamboo.codemap.core.keys import DefKey, Scope, SiteKey, Span, from_json
from bamboo.codemap.core.prints import Part, PrintSite, print_site_from_json
from bamboo.codemap.core.reaching import is_the_builtin, reaching
from bamboo.codemap.core.texts import HoleKey, match, sole_holes
from bamboo.codemap.core.view import Sites
from bamboo.codemap.panda.bindfills import BindFills
from bamboo.codemap.panda.sqlwrites import _value
from bamboo.codemap.sql import text as sqltext
from bamboo.codemap.sql.keys import ColumnKey, StatementKey, digest, normalized
from bamboo.codemap.sql.statement import Statement, read_statement, statement_from_json

BEFORE, AFTER = "before", "after"
#: The builtins whose text of a dict is the dict's own.
_SPELLED = ("str", "repr")
#: The methods of a dict that change nothing.
_READS = frozenset({"copy", "get", "items", "keys", "values", "__contains__", "__getitem__", "__len__"})
#: How a text a run is handed begins.
_BEGINS = re.compile(r"\s*(?:/\*.*?\*/\s*)*(?:select|insert|update|delete|merge|with)\b", re.I | re.S)
#: The comment that ends a text: a run may be handed one with it and print it without.
_COMMENT = re.compile(r"\s*/\*[^*]*\*/\s*$")
#: What stands for any text in the record's, beside a repeated part: a part the code fills, and the one bind an ``IN``
#: list is spelled as (``type IN (:type___in)``, where a run writes ``:type_input,:type_pseudo_input``).
_ANY = re.compile(r"\{\d*\}|:\w+" + sqltext.IN_LIST_SUFFIX + r"\b")


@dataclass(frozen=True)
class PrintedText:
    """Where the run's text stands in the message: *lead*, the string right before it, *first* where nothing but that
    string is before it; *gap*, the string between it and the dict; *whole*, or less the comment that ends it."""

    lead: str
    first: bool
    gap: str
    whole: bool


@dataclass(frozen=True)
class BindPrint:
    """A log call, *print*, that shows the dict *run* is handed, *where* it stands (:data:`BEFORE`, :data:`AFTER`).
    *hole*: the dict's hole among the message's (HoleKey.index), one in every template of the call.  *text*: where the
    run's text stands; None where the message does not hold it, or a name of it may be another's by then."""

    print: SiteKey
    run: SiteKey
    where: str
    hole: int
    text: Optional[PrintedText]


@dataclass(frozen=True)
class Shown:
    """What a line says: *binds*, the dict by its keys, a time as a datetime and a value with no literal spelling as its
    text; *statement*, the printed text read as the build reads one, None where BindPrint.text is; *of*, the texts of
    the run that the printed one is, their filled and repeated parts being any -- none: the line is another print's.
    None where that is not known: no text, or one of a run whose texts are not every one and that is none of them.
    *written*: each column the statement sets to a bind or a literal, with the value; *computed*: each it sets to what
    the line does not say (another column, an expression, a clock); *unread*: what of it sets columns that are not read,
    as the text spells it (``SET (a,b)=(SELECT ..)``).  Where that is empty it sets no other column."""

    binds: Mapping[str, object]
    statement: Optional[Statement]
    of: Optional[tuple[StatementKey, ...]]
    written: Mapping[ColumnKey, object] = field(default_factory=dict)
    computed: frozenset[ColumnKey] = frozenset()
    unread: tuple[str, ...] = ()


class BindPrints:
    """The answers over one fragment."""

    def __init__(self, fills: BindFills, prints: Iterable[PrintSite], statements: Mapping[SiteKey, Sequence[Statement]],
                 whole_runs: frozenset[SiteKey]) -> None:  # fmt: skip
        """*statements*: by the run's site; *whole_runs*: the runs whose texts are every one (StatementRun.complete)."""
        self.fills = fills
        self.flow = fills.flow
        self._statements = statements
        self._whole_runs = whole_runs
        self._prints: dict[Scope, dict[SiteKey, list[PrintSite]]] = defaultdict(lambda: defaultdict(list))
        for one in prints:
            self._prints[one.scope][one.key.site].append(one)
        self._found: dict[SiteKey, tuple[BindPrint, ...]] = {}

    @classmethod
    def of_fragment(cls, fragment: Any, sites: Sites) -> BindPrints:
        """Over *fragment*, a build's or a dump's, and its *sites* (``core.view.sites_of_dump``)."""
        statements: dict[SiteKey, list[Statement]] = defaultdict(list)
        for raw in fragment.statements:
            one = raw if isinstance(raw, Statement) else statement_from_json(raw)
            statements[one.key.site].append(one)
        prints = (one if isinstance(one, PrintSite) else print_site_from_json(one) for one in fragment.print_sites)
        runs = (one if isinstance(one, dict) else one.model_dump() for one in fragment.statement_runs)
        whole = (from_json(one["site"], "SiteKey") for one in runs if one["complete"])
        return cls(BindFills.of_fragment(fragment, sites), prints, dict(statements),
                   frozenset(one for one in whole if isinstance(one, SiteKey)))  # fmt: skip

    # --- which print ---

    def of(self, run: SiteKey) -> tuple[BindPrint, ...]:
        """The prints that show the dict *run* is handed, by place; none where it is handed no name."""
        if run not in self._found:
            self._found[run] = tuple(sorted(self._of(run), key=lambda one: (one.print.span.line, one.print.span.col)))
        return self._found[run]

    def _of(self, run: SiteKey) -> Iterator[BindPrint]:
        call = self.flow._expr(run.span)
        if not isinstance(call, ast.Call) or len(call.args) < 2 or not isinstance(call.args[1], ast.Name) \
                or isinstance(call.args[0], ast.Starred):  # fmt: skip
            return
        given, at = call.args[1], self.flow.statement_of(run.span)
        def_ = self.flow.function_of(at)
        if def_ is None:
            return
        executed = self.flow._stmt(at)
        for site, templates in self._prints.get(def_, {}).items():
            holes = {self._hole_of(one.template, given.id) for one in templates}
            hole = next(iter(holes)) if len(holes) == 1 else None
            printed = self.flow._stmt(self.flow.statement_of(site.span))
            if hole is None or printed is executed:
                continue
            for where, first, last in ((BEFORE, printed, executed), (AFTER, executed, printed)):
                if reaching(last, [first]) and not self._bound_between(def_, {given.id}, first, last) \
                        and self._same_dict(given, first, last, executed if where == AFTER else None):  # fmt: skip
                    yield BindPrint(site, run, where, hole, self._text(def_, call.args[0], site, given.id, first, last))

    def _whole(self, value: Optional[E.Expr]) -> Optional[str]:
        """The name *value* prints whole: ``varMap``, or ``str(varMap)`` by the builtin."""
        if isinstance(value, E.Call) and isinstance(value.func, E.Name) and value.func.id in _SPELLED \
                and len(value.args) == 1 and not value.keywords and value.func.span is not None:  # fmt: skip
            func = value.func.span
            if is_the_builtin(self.flow._expr(func), value.func.id) and self.flow.name_stop(func) is None:
                value = value.args[0]
        return value.id if isinstance(value, E.Name) else None

    def _hole_of(self, template: E.Template, name: str) -> Optional[int]:
        """The place among the message's holes of the one that prints *name* whole; None where none or several do."""
        holes = [one for one in template.parts if isinstance(one, E.Hole)]
        found = [i for i, one in enumerate(holes) if self._whole(one.value) == name]
        return found[0] if len(found) == 1 else None

    def _bound_between(self, def_: DefKey, names: set[str], first: ast.stmt, last: ast.stmt) -> bool:
        """Whether one of *names* is no name of *def_*'s own, or may be bound on a way from *first* to *last* that
        passes neither again -- by *first* itself, or within *last* before what it hands on."""
        binders = self.flow._binders_of(self.flow._scope_node(def_))
        if names - {name for _site, name in binders} or any(self.flow.rebinds_nonlocal(def_, one) for one in names):
            return True
        for site, name in binders:
            if name not in names or isinstance(site, ast.arguments):
                continue
            place = site if isinstance(site, ast.stmt) else (
                site.body[0] if isinstance(site, ast.ExceptHandler) else _statement_holding(site))  # fmt: skip
            if place is None or place is first or (place is last and place is not site):
                return True
            if place is not last and reaching(place, [first], [last]) and reaching(last, [site], [first]):
                return True
        return False

    def _between(self, first: ast.stmt, last: ast.stmt) -> list[ast.stmt]:
        """The statements on a way from *first* to *last* that passes neither again."""
        scope = self.flow._enclosing_scope(last)
        return [one for one in _own_statements(scope) if one is not first and one is not last
                and reaching(one, [first], [last]) and reaching(last, [one], [first])]  # fmt: skip

    def _same_dict(self, given: ast.Name, first: ast.stmt, last: ast.stmt, ran: Optional[ast.stmt]) -> bool:
        """Whether nothing from *first* to *last* may change the dict *given* names, nor *ran*, a run handed it."""
        between = self._between(first, last)
        if any(self._changes(one, given.id) for one in (*between, *([ran] if ran is not None else []))):
            return False
        runs = any(isinstance(node, (ast.Call, ast.Subscript, ast.Attribute, ast.Await))
                   for one in between for node in _of_itself(one))  # fmt: skip
        return not runs or not self.fills._apart(given, self.flow.statement_of(self.flow._span(given)))[0]

    def _changes(self, stmt: ast.stmt, name: str) -> bool:
        """Whether *stmt* itself, of a compound one its header alone, may change the dict *name* holds."""
        for node in _of_itself(stmt):
            if not (isinstance(node, ast.Name) and node.id == name):
                continue
            up: Any = getattr(node, "parent", None)
            above: Any = getattr(up, "parent", None)
            if isinstance(up, ast.Subscript) and up.value is node and not isinstance(up.ctx, ast.Load):
                return True
            if isinstance(up, ast.Attribute) and not (up.attr in _READS and isinstance(above, ast.Call)
                                                      and above.func is up):  # fmt: skip
                return True
            if isinstance(up, ast.keyword) and up.arg is None:
                continue  # ``f(**varMap)``: copied into the call
            call = above if isinstance(up, ast.keyword) else up
            if isinstance(call, ast.Call) and self.fills._changed(self.flow._span(call)) != frozenset():
                return True
        return False

    # --- the text ---

    def _text(self, def_: DefKey, handed: ast.expr, site: SiteKey, name: str, first: ast.stmt, last: ast.stmt
              ) -> Optional[PrintedText]:  # fmt: skip
        """Where the run's text, *handed*, stands in the message of the call at *site*, before the dict *name*; None
        too where a name of it may be bound from *first* to *last*."""
        call = self.flow._expr(site.span)
        assert isinstance(call, ast.Call)  # a PrintSite's is one
        run, message = self._pieces(handed), self._pieces(call.args[0])
        places = [i for i, one in enumerate(message) if isinstance(one, E.Hole) and self._whole(one.value) == name]
        names = {one.value.id for one in run if isinstance(one, E.Hole) and isinstance(one.value, E.Name)}
        if len(places) != 1 or None in map(_bare, run) or self._bound_between(def_, names, first, last):
            return None  # a piece that is neither a string nor a name may be another text when it is read again
        (dict_at,) = places
        said = [_bare(one) for one in message]
        for whole in (True, False):
            text = [_bare(one) for one in (run if whole else run[:-1])]
            if not text or not (whole or self._is_comment(run[-1])):
                continue
            for at in range(dict_at - len(text), -1, -1):
                gap = message[at + len(text) : dict_at]
                if said[at : at + len(text)] != text or not all(isinstance(one, E.Literal) for one in gap):
                    continue
                before = message[at - 1] if at else None
                lead = before.text if isinstance(before, E.Literal) else ""
                return PrintedText(lead, at == (1 if lead else 0), _joined(gap), whole)
        return None

    def _pieces(self, node: ast.expr) -> list[Part]:
        """What *node*, a text, joins, in order."""
        return _parts(self.flow.expr_of(self.flow._span(node)))

    def _is_comment(self, piece: Part) -> bool:
        """Whether *piece* is surely a comment alone: such a string, or a name one binding gives one."""
        text: object = piece.text if isinstance(piece, E.Literal) else None
        if isinstance(piece, E.Hole) and isinstance(piece.value, E.Name) and len(piece.value.bindings) == 1:
            value = self.flow.value_of(piece.value.bindings[0])
            node = self.flow._expr(value) if isinstance(value, Span) else None
            text = node.value if isinstance(node, ast.Constant) else None
        return isinstance(text, str) and re.fullmatch(r"\s*/\*[^*]*\*/\s*", text) is not None

    # --- a line ---

    def read(self, shown: BindPrint, site: PrintSite, message: str) -> Optional[Shown]:
        """What *message*, a line's after its form (``Cut.message``), says as one of *site*, a PrintSite of *shown*'s
        print; None where it does not read as one."""
        found = match(site.template, message, site.key)
        if found is None or site.key.site != shown.print:
            return None
        if shown.text is None:
            hole = HoleKey(site.key, False, shown.hole)
            binds = _by_key(found[hole]) if hole in sole_holes(site.template, message, site.key) else None
            return None if binds is None else Shown(binds, None, None)
        for end in _ends(site.template, message):
            for start in _starts(site.template, shown.text, message[:end]):
                cut = sqltext.cut(message[start:end], "", shown.text.gap)
                binds = _strings(cut[1]) if cut is not None else None
                if cut is None or binds is None:
                    continue
                text = normalized(_COMMENT.sub("", cut[0]))
                if sqltext.parsed(text).tree is None:
                    continue
                statement = read_statement(StatementKey(shown.run, digest(text)), text, (), lambda _column: None)
                of = tuple(one.key for one in self._statements.get(shown.run, ())
                           if _may_be(_COMMENT.sub("", one.text), text))  # fmt: skip
                written, computed = _set_to(statement, binds)
                unread = [what for what, _why in sqltext.unread_columns(text)]
                if statement.op == "merge":
                    unread.append("MERGE")  # none of its columns is read
                return Shown(binds, statement, of if of or shown.run in self._whole_runs else None, written, computed,
                             tuple(unread))  # fmt: skip
        return None


# --- helpers ---


def _of_itself(stmt: ast.stmt) -> Iterator[ast.AST]:
    """What *stmt* runs itself: of a compound one its header alone."""
    for top in _header_nodes(stmt):
        yield from ast.walk(top)


def _parts(value: E.Expr) -> list[Part]:
    """The operands of a ``+`` chain, an f-string's parts in place."""
    if isinstance(value, E.BinOp) and value.op == "Add":
        return [*_parts(value.left), *_parts(value.right)]
    if isinstance(value, E.Template) and value.style == "fstring":
        return list(value.parts)
    if isinstance(value, E.Constant) and isinstance(value.value, str):
        return [E.Literal(value.value)]
    return [E.Hole(value)]


def _bare(part: Part) -> object:
    """*part* without its place: a string, or a name as it is; None for any other piece."""
    if isinstance(part, E.Literal):
        return part.text
    return (part.value.id,) if isinstance(part.value, E.Name) and not part.format else None


def _set_to(statement: Statement, binds: Mapping[str, object]) -> tuple[dict[ColumnKey, object], frozenset[ColumnKey]]:
    """The value of each column *statement* sets to a bind of *binds* or to a literal; and the other columns it sets.
    A literal None is among the others: the record does not tell NULL from the string yet."""
    said: dict[ColumnKey, object] = {}
    for one in statement.sets:
        value = _value(statement.text, one)
        if value.bind in binds:
            said[one.column] = binds[str(value.bind)]
        elif isinstance(value.value, E.Constant) and value.value.value not in (None, "None"):
            said[one.column] = value.value.value
    return said, frozenset(one.column for one in statement.sets) - said.keys()


def _may_be(text: str, printed: str) -> bool:
    """Whether *printed* may be *text*, a record's, with what stands for any text in it written: the strings between
    stand in it in their order, the first at its start and the last at its end."""
    said, at = [], 0
    for start, end in sqltext.repeated_parts(text):
        said += [*_ANY.split(text[at:start])]
        at = end
    said += _ANY.split(text[at:])
    if len(said) == 1:
        return printed == text
    if not printed.startswith(said[0]) or not printed.endswith(said[-1]):
        return False
    place, last = len(said[0]), len(printed) - len(said[-1])
    for one in said[1:-1]:
        place = printed.find(one, place, last)
        if place < 0:
            return False
        place += len(one)
    return place <= last


def _joined(parts: Sequence[Part]) -> str:
    return "".join(one.text for one in parts if isinstance(one, E.Literal))


def _by_key(text: str) -> Optional[dict[str, object]]:
    read = sqltext.cut(text)
    return _strings(read[1]) if read is not None and not read[0].strip() else None


def _strings(binds: Mapping[object, object]) -> Optional[dict[str, object]]:
    found = {key: value for key, value in binds.items() if isinstance(key, str)}
    return found if len(found) == len(binds) else None


def _ends(template: E.Template, message: str) -> list[int]:
    """Where the message itself may end in *message*, the logger's suffix after it."""
    if not template.suffix:
        return [len(message)]
    after = E.Template("concat", template.suffix)
    head = template.suffix[0].text if isinstance(template.suffix[0], E.Literal) else ""
    return [at for at in _places(message, head) if match(after, message[at:], None) is not None]


def _starts(template: E.Template, text: PrintedText, message: str) -> list[int]:
    """Where the run's text may begin in *message*, the leftmost first: past the *lead*, itself past the logger's
    prefix where it is *first*."""
    last = template.prefix[-1] if template.prefix else None
    before = (last.text if isinstance(last, E.Literal) and text.first else "") + text.lead
    places = _places(message, before)
    if text.first and not template.prefix:
        places = [at for at in places if at == 0]
    return [at + len(before) for at in places if _BEGINS.match(message, at + len(before))]


def _places(message: str, needle: str) -> list[int]:
    """Every place *needle* stands at in *message*; of an empty one, every place."""
    return [at for at in range(len(message) + 1) if message.startswith(needle, at)]


__all__ = ["AFTER", "BEFORE", "BindPrint", "BindPrints", "PrintedText", "Shown"]
