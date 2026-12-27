"""What a print inside the cursor's own ``execute`` says of the statement it was handed (design "written-value", d3).

Every statement of PanDA runs through one class around the driver's cursor (``callfacts.DRIVER_CLASSES``), by its
``execute`` or ``executemany`` (:data:`sql.CURSOR_RUNNERS`).  A line written there after the driver ran the statement is
a line of the statement handed in, whichever it was and wherever it was handed from.  :attr:`CursorPrints.prints` gives
the prints that are read so, each with:

- **which statements it is of** (:meth:`CursorPrint.surely_of`): the tests on its way, asked of a statement's text as it
  is handed in.  They are run, not matched against a form: ``in``, ``and``, ``or``, ``any``, ``all``, the methods of a
  ``str`` that change nothing, slices by constants, and defs of the module made of these;
- **which binds it shows** (:meth:`CursorPrint.shows`): the hole that holds the handed dict whole, or a copy of it made
  entry by entry, under a test on the name;
  An entry may be left out where its value is None, and then a missing one says that (:meth:`CursorPrint.may_lack`);
- **how many rows** the statement changed: the hole of the ``rowcount`` of the cursor that ran it;
- **which transaction** it ran in: the hole of an attribute of the cursor, whose name another print of the class shows
  with a word it is handed, how the transaction ended (:attr:`CursorPrints.ends`).  That such a line is written at every
  end, and by its word, is not read here;
- **how far up** the place it was handed from is: the frames above the def that prints (:attr:`CursorPrint.frames`).

**The line is there whenever the statement ran.**  From the driver's call every way to the end of the method comes to the
print: no other test stands on it, a loop on it goes over the handed sets of binds, and a ``try`` that holds it writes a
line of its own whatever is raised (:attr:`CursorPrint.failed`).  A print with no such ``try`` is not read: what it raises
is taken by the statement's caller for the statement's own failure, and the row was changed with no line.
Of arms on ``self.backend`` the one for Oracle is read (runner-runs-only-sql).

A test may ask a setting, ``getattr(config, name, value)`` in a constant of the module: it is read as the *value* it has
where nothing sets it, and :attr:`CursorPrint.settings` names it.

Any other form is not read, and :attr:`CursorPrints.unread` says where.  What a line does not say: that the change was
committed; and of ``executemany``, how many rows each set of binds changed: the count is of them all.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Optional

from bamboo.codemap.core import callfacts
from bamboo.codemap.core import expr as E
from bamboo.codemap.core.keys import DefKey, SiteKey
from bamboo.codemap.core.prints import PrintSite, print_site_from_json
from bamboo.codemap.core.texts import HoleKey, match, sole_holes
from bamboo.codemap.core.view import FlowView
from bamboo.codemap.panda import sql
from bamboo.codemap.panda.bindprints import printed_binds
from bamboo.codemap.sql import text as sqltext

#: the attribute that says which database a cursor is of, and what it says of production's
BACKEND, ORACLE = "backend", "oracle"
#: the class around the cursor that logs a statement and hands it on (runner-runs-only-sql names it)
HANDS_ON = frozenset({"SQLDumper"})
#: the methods of a ``str`` that a test may call
_OF_STR = frozenset({"upper", "lower", "split", "rsplit", "partition", "rpartition", "join", "strip", "lstrip", "rstrip",
                     "startswith", "endswith", "replace", "casefold", "splitlines"})  # fmt: skip
_SPELLED = frozenset({"str", "repr", "dict"})
#: how deep a call is followed: past any that is written, so that one that comes round to itself ends
_DEPTH = 12
_LEAVES = (ast.Return, ast.Raise, ast.Break, ast.Continue, ast.Yield, ast.YieldFrom, ast.Await)
_Function = ast.FunctionDef


class _Unread(Exception):
    """A form that is not read."""


@dataclass(frozen=True)
class _Told:
    """The prints one of which some statements write; *first*: nothing before it there may raise."""

    sites: frozenset[SiteKey]
    first: bool


@dataclass(frozen=True)
class _Role:
    """What a name holds: the handed text (SQL), the handed binds (BINDS), the handed sets of them (SETS), or an
    expression (*node*) read where the names hold *env*."""

    what: str
    node: Optional[ast.expr] = None
    env: Mapping[str, _Role] = field(default_factory=dict, compare=False)


_SQL, _BINDS, _SETS = _Role("sql"), _Role("binds"), _Role("sets")
_Env = Mapping[str, _Role]


@dataclass(frozen=True)
class _Test:
    """A *test* on the way to a print, read where the names hold *env*, and the side taken (*holds*)."""

    test: ast.expr
    env: _Env
    holds: bool


@dataclass(frozen=True)
class CursorLine:
    """What one line of a CursorPrint says: how many rows the statement changed (*count*, None where no number is
    printed) and the *binds* shown; and the *template*, those two written into it, with what its other holes show."""

    count: Optional[int]
    binds: Mapping[str, object]
    template: E.Template
    captures: Mapping[HoleKey, str]
    sole: frozenset[HoleKey]
    #: the name of the transaction, None where none is shown, or not told from what stands beside it
    transaction: Optional[str] = None


@dataclass(frozen=True)
class CursorEnd:
    """A print of the cursor's class that says how a transaction ended: the holes of its template that show the
    transaction's name (*transaction*) and the word it is handed (*word*), by their numbers."""

    site: SiteKey
    transaction: int
    word: int

    def said(self, captures: Mapping[HoleKey, str], sole: frozenset[HoleKey], owner: object) -> Optional[tuple[str, str]]:
        """The transaction a line names and the word it says of it; None where they are not told from what stands beside."""
        keys = [HoleKey(owner, False, one) for one in (self.transaction, self.word)]
        return (captures[keys[0]], captures[keys[1]]) if sole.issuperset(keys) else None


@dataclass(frozen=True)
class _Copy:
    """What a dict shows of the handed binds: whether that of a name (*shows*), and whether one that is None may be left
    out, the handed text being so (*lacks*); *every*: whether it shows those of all names."""

    shows: Callable[[str], bool]
    lacks: Callable[[str], bool]
    every: bool


@dataclass(frozen=True)
class CursorPrint:
    """A print of the cursor's *method* (module docstring).  *binds*: the hole of its template that shows the binds, by
    its number; *count*: that of the row count, None where it shows none that is read; *failed*: the prints one of which
    is written where this one is not; *many*: whether the method runs a statement for several sets of binds."""

    site: SiteKey
    method: DefKey
    frames: int
    binds: int
    count: Optional[int]
    failed: frozenset[SiteKey]
    many: bool
    _tests: tuple[_Test, ...] = field(repr=False, compare=False)
    _keys: Any = field(repr=False, compare=False)
    _reader: Any = field(repr=False, compare=False)
    #: the hole that shows the transaction's name, None where none does
    transaction: Optional[int] = None
    #: the settings its tests may ask, each with the value it is read as
    settings: tuple[tuple[str, object], ...] = ()

    def surely_of(self, text: str) -> bool:
        """Whether a run of a statement whose text is *text*, as the map writes one, surely writes this line.  The map's
        text has one space for each run of white space, so the tests are asked with a line break in its place too."""
        try:
            return all(bool(self._reader.value(one.test, one.env, given)) == one.holds
                       for one in self._tests for given in (text, text.replace(" ", "\n  ")))  # fmt: skip
        except _Unread:
            return False

    def shows(self, bind: str) -> bool:
        """Whether the line shows the bind of this name, where the statement is handed one."""
        try:
            return bool(self._keys.shows(bind))
        except _Unread:
            return False

    @property
    def shows_every(self) -> bool:
        """Whether the line shows every bind, whatever its name."""
        return bool(self._keys.every)

    def may_lack(self, text: str) -> bool:
        """Whether a line of a statement whose text is *text* may lack a bind it shows else, handed as None."""
        return bool(self._keys.lacks(text))

    def said(self, template: E.Template, captures: Mapping[HoleKey, str], owner: object) -> Optional[CursorLine]:
        """What a line says that *template*, the print's, matched with *captures*; None where it can be read in two ways,
        or in none.  A dict and a number beside each other can be split at any space where each is any text, so each is
        read as what it is: the binds as a dict written by ``str``, the count as a number or None."""
        parts = {name: list(getattr(template, name) or ()) for name in ("prefix", "parts", "suffix")}
        if any(isinstance(one, E.Hole) and one.after is not None for each in parts.values() for one in each):
            return None
        text = "".join(one.text if key is None else captures.get(key, "") for one, key in _keyed(parts, owner))
        found = []
        for start in (one.start() for one in re.finditer(r"\{", text)):
            for end in (one.end() for one in re.finditer(r"\}", text) if one.end() > start):
                binds = printed_binds(text[start:end])
                one = self._filled(template, {self.binds: text[start:end]}) if binds is not None else None
                shown = match(one, text, owner) if one is not None else None
                if binds is None or one is None or shown is None:
                    continue
                sole = sole_holes(one, text, owner)
                at = self._key(self.count, owner)
                count = shown[at] if at in sole else None
                if at is not None and (count is None or not re.fullmatch(r"-?\d+|None", count)):
                    continue
                named = self._key(self.transaction, owner)
                found.append(CursorLine(int(count) if count not in (None, "None") else None, binds, one, shown, sole,
                                        shown[named] if named in sole else None))  # fmt: skip
        return found[0] if len(found) == 1 else None

    def _key(self, number: Optional[int], owner: object) -> Any:
        """The hole of this number, in the template with the binds written into it."""
        return None if number is None else HoleKey(owner, False, number - (number > self.binds))

    @staticmethod
    def _filled(template: E.Template, held: Mapping[int, str]) -> E.Template:
        """*template* with the holes of its message that *held* gives, by their number, written out."""
        number, parts = 0, []
        for one in template.parts:
            parts.append(E.Literal(held[number]) if isinstance(one, E.Hole) and number in held else one)
            number += isinstance(one, E.Hole)
        return replace(template, parts=tuple(parts))


def named_binds(text: str) -> tuple[frozenset[str], bool]:
    """The names of the binds written in a statement's *text*, and whether they are every one: a part that is written
    once for each of a list's entries has more, and so has one with a name that the code fills in."""
    if sqltext.repeated_parts(text):
        return frozenset(), False
    bare = re.sub(r"'[^']*'", "''", text)
    return frozenset(re.findall(r":\w+(?![\w{])", bare)), re.search(r":\w*\{", bare) is None


def _keyed(parts: Mapping[str, list[Any]], owner: object) -> Iterable[tuple[Any, Optional[HoleKey]]]:
    """The parts of a template in the line's order, each hole with its key."""
    for name in ("prefix", "parts", "suffix"):
        number = 0
        for one in parts[name]:
            yield one, HoleKey(owner, name == "prefix", number, name == "suffix") if isinstance(one, E.Hole) else None
            number += isinstance(one, E.Hole)


class CursorPrints:
    """The prints of the corpus's cursor that are read (module docstring), over a fragment's prints."""

    def __init__(self, flow: FlowView, prints: Iterable[Any]) -> None:
        self.flow = flow
        self._templates: dict[SiteKey, list[Any]] = {}
        for raw in prints:
            one = raw if isinstance(raw, PrintSite) else print_site_from_json(raw)
            self._templates.setdefault(one.key.site, []).append(one.template)
        #: why a print of a cursor's method is not read, by where it stands
        self.unread: dict[SiteKey, str] = {}
        self.prints: tuple[CursorPrint, ...] = tuple(self._found())
        self.ends: tuple[CursorEnd, ...] = tuple(self._told_ends())

    def of(self, site: SiteKey) -> tuple[CursorPrint, ...]:
        """The prints of the cursor's method that the call *site* hands its statement to: the one it names, else execute."""
        name = getattr(getattr(self.flow._expr(site.span), "func", None), "attr", None)
        name = name if name in sql.CURSOR_RUNNERS else "execute"
        return tuple(one for one in self.prints if one.method.qualname.rpartition(".")[2] == name)

    def hands_on(self, file: str, line: int) -> bool:
        """Whether *line* of a file with this last name stands in a class that hands a statement on (:data:`HANDS_ON`)."""
        index = self.flow.index
        assert index is not None
        return any(record.span.module.path.rpartition("/")[2] == file and record.span.line <= line <= (record.span.end_line or 0)
                   for key, record in index.records.items() if key.qualname in HANDS_ON)  # fmt: skip

    def _found(self) -> Iterable[CursorPrint]:
        index = self.flow.index
        assert index is not None
        for key in sorted(index.records, key=str):
            owner, _, name = key.qualname.rpartition(".")
            if owner in callfacts.DRIVER_CLASSES and name in sql.CURSOR_RUNNERS:
                yield from _Method(self, key, name).prints()

    def _told_ends(self) -> Iterable[CursorEnd]:
        """The prints that say how a transaction ended, of those a print of a runner names."""
        index = self.flow.index
        assert index is not None
        named = {(one.method.module, one.method.qualname.rpartition(".")[0], at) for one in self.prints
                 if (at := one._reader.shown_of_self(one.site, one.transaction)) is not None}  # fmt: skip
        for module, owner, attribute in sorted(named, key=str):
            for key in sorted(index.records, key=str):
                if key.module == module and key.qualname.rpartition(".")[0] == owner and key.qualname.rpartition(".")[2] not in sql.CURSOR_RUNNERS:
                    yield from _Method(self, key, "").ends(attribute)


class _Method:
    """One runner of the cursor's class, read from its first statement on."""

    def __init__(self, over: CursorPrints, key: DefKey, name: str) -> None:
        self.over, self.key, self.many = over, key, name == "executemany"
        index = over.flow.index
        assert index is not None
        tree = index.trees[key.module]
        self.defs = {one.name: one for one in tree.body if isinstance(one, _Function)}
        self.constants = {one.targets[0].id: one.value for one in tree.body if isinstance(one, ast.Assign)
                          and len(one.targets) == 1 and isinstance(one.targets[0], ast.Name)}  # fmt: skip
        holder = next(one for one in tree.body if isinstance(one, ast.ClassDef) and one.name == key.qualname.split(".")[0])
        self.methods = {one.name: one for one in holder.body if isinstance(one, _Function)}
        self.sites = {(at.span.line, at.span.col, at.span.end_line, at.span.end_col): at
                      for at in over._templates if at.span.module == key.module}  # fmt: skip
        #: the constants that hold a setting, by their name: the setting's, and the value it is read as
        self.settings = {name: (str(node.args[1].value), node.args[2].value) for name, node in self.constants.items()
                         if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr"
                         and len(node.args) == 3 and isinstance(node.args[0], ast.Name) and not node.keywords
                         and isinstance(node.args[1], ast.Constant) and isinstance(node.args[2], ast.Constant)}  # fmt: skip
        self.ran: Optional[str] = None
        self.out: list[CursorPrint] = []

    def prints(self) -> list[CursorPrint]:
        func = self.methods[self.key.qualname.rpartition(".")[2]]
        names = [one.arg for one in func.args.args]
        if len(names) >= 3:
            self._block(func.body, {names[1]: _SQL, names[2]: _SETS if self.many else _BINDS}, 1, (), None)
        return self.out

    def ends(self, attribute: str) -> Iterable[CursorEnd]:
        """The prints of this method that show *attribute* of the cursor, or a name that took it, and a parameter."""
        func = self.methods.get(self.key.qualname.rpartition(".")[2])
        if func is None:
            return
        handed = {one.arg for one in func.args.args[1:]}
        stored = {node.id for node in ast.walk(func) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
        took = [to.id for node in ast.walk(func) if isinstance(node, ast.Assign) and len(node.targets) == 1
                for to, value in _pairs(node.targets[0], node.value) if isinstance(to, ast.Name) and self._of_self(value) == attribute]  # fmt: skip
        names = {one for one in took if sum(isinstance(node, ast.Name) and node.id == one and isinstance(node.ctx, ast.Store)
                                            for node in ast.walk(func)) == 1}  # fmt: skip
        for node in ast.walk(func):
            site = self._site(node) if isinstance(node, ast.Call) else None
            if site is None or len(self.over._templates[site]) != 1:
                continue
            shown = self._hole_nodes(site)
            tran = [at for at, one in shown.items() if self._of_self(one) == attribute or isinstance(one, ast.Name) and one.id in names]
            word = [at for at, one in shown.items() if isinstance(one, ast.Name) and one.id in handed - stored]
            if len(tran) == 1 and len(word) == 1:
                yield CursorEnd(site, tran[0], word[0])

    @staticmethod
    def _of_self(node: Optional[ast.expr]) -> Optional[str]:
        return node.attr if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self" else None

    def shown_of_self(self, site: SiteKey, number: Optional[int]) -> Optional[str]:
        """The attribute of the cursor that the hole of this *number* shows."""
        return None if number is None else self._of_self(self._hole_nodes(site).get(number))

    def _hole_nodes(self, site: SiteKey) -> dict[int, ast.expr]:
        """What stands in the holes of the message of the print at *site*, by their number, where it is shown as it is."""
        found = {}
        for number, hole in enumerate(one for one in self.over._templates[site][0].parts if isinstance(one, E.Hole)):
            span = getattr(hole.value, "span", None)
            node = self.over.flow._expr(span) if span is not None else None
            if isinstance(node, ast.expr) and hole.conversion in (None, "s", "r") and hole.spec is None:
                found[number] = node
        return found

    # --- the way to a print ---

    def _block(self, body: Iterable[ast.stmt], env: _Env, frames: int, tests: tuple[_Test, ...],
               failed: Optional[frozenset[SiteKey]]) -> None:  # fmt: skip
        """Go through *body*, a def's or an arm's, up to the first statement past which a print is no longer sure."""
        held = dict(env)
        for stmt in body:
            if isinstance(stmt, ast.If) and (told := self._of_the_backend(stmt.test)) is not None:
                self._block(taken := stmt.body if told else stmt.orelse, held, frames, tests, failed)
                if any(isinstance(node, _LEAVES) for one in taken for node in ast.walk(one)):
                    return
                self._changed(taken, held)
                continue
            if isinstance(stmt, ast.If) and self._gives_where_none(stmt):
                continue
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                self._call(stmt.value, held, frames, tests, failed)
            elif isinstance(stmt, ast.Try):
                told_by = self._told_by(stmt)
                if told_by is not None and not stmt.orelse:
                    self._block(stmt.body, held, frames, tests, told_by | (failed or frozenset()))
            elif isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name) and not stmt.orelse \
                    and self._role(stmt.iter, held) == _SETS:  # fmt: skip
                self._block(stmt.body, {**held, stmt.target.id: _BINDS}, frames, tests, failed)
            elif isinstance(stmt, ast.If):
                ends = [self._ends(arm) for arm in (stmt.body, stmt.orelse)]
                for arm, side in ((stmt.body, True), (stmt.orelse, False)):
                    self._block(arm, held, frames, (*tests, _Test(stmt.test, dict(held), side)), failed)
                other = stmt.orelse if ends[0] else stmt.body
                if ends[0] != ends[1] and not any(isinstance(node, _LEAVES) for one in other for node in ast.walk(one)):
                    # only a run that took the other arm comes past it
                    tests = (*tests, _Test(stmt.test, dict(held), ends[1]))
                    self._runs(stmt)
                    self._changed([stmt], held)
                    continue
            self._runs(stmt)
            if self._leaves(stmt):
                return
            self._changed([stmt], held)

    @staticmethod
    def _ends(arm: list[ast.stmt]) -> bool:
        """Whether every way through *arm* leaves the def by the ``return`` at its end."""
        return bool(arm) and isinstance(arm[-1], ast.Return) and not any(
            isinstance(node, _LEAVES) for one in arm[:-1] for node in ast.walk(one))  # fmt: skip

    @staticmethod
    def _leaves(stmt: ast.stmt) -> bool:
        """Whether a way through *stmt* may not come to the statement after it."""
        inside = [node for node in ast.walk(stmt) if isinstance(node, _LEAVES)]
        # past a ``raise`` before the driver ran, no statement did
        return any(not isinstance(node, ast.Raise) for node in inside)

    def _runs(self, stmt: ast.stmt) -> None:
        """Note the cursor on which *stmt* has the driver run the statement."""
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in sql.CURSOR_RUNNERS:
                self.ran = ast.dump(node.func.value)

    def _of_the_backend(self, test: ast.expr) -> Optional[bool]:
        """Whether *test* holds for Oracle, None where it does not ask which database it is."""
        if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.left, ast.Attribute) \
                and test.left.attr == BACKEND and isinstance(test.comparators[0], ast.Constant):  # fmt: skip
            same = test.comparators[0].value == ORACLE
            return same if isinstance(test.ops[0], ast.Eq) else not same if isinstance(test.ops[0], ast.NotEq) else None
        return None

    @staticmethod
    def _gives_where_none(stmt: ast.If) -> bool:
        """``if x is None: x = ...``, or a raise there: what a name that was handed holds is left as it is."""
        test = stmt.test
        if not (isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and isinstance(test.ops[0], ast.Is)
                and isinstance(test.comparators[0], ast.Constant) and test.comparators[0].value is None) or stmt.orelse:  # fmt: skip
            return False
        return all(isinstance(one, ast.Raise) or isinstance(one, ast.Assign) and len(one.targets) == 1
                   and isinstance(one.targets[0], ast.Name) and one.targets[0].id == test.left.id for one in stmt.body)  # fmt: skip

    def _told_by(self, stmt: ast.Try) -> Optional[frozenset[SiteKey]]:
        """The prints one of which is written whatever *stmt*'s body raises; None where one may be raised with none."""
        found, whole = set[SiteKey](), False
        for handler in stmt.handlers:
            told = self._told(handler.body)
            if told is None:
                return None
            found |= told.sites
            types = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
            whole |= any(one is None or isinstance(one, ast.Name) and one.id in ("Exception", "BaseException") for one in types)
        return frozenset(found) if whole and not stmt.finalbody else None

    def _told(self, body: Iterable[ast.stmt], left: int = _DEPTH) -> Optional[_Told]:
        """The prints one of which every way through *body* comes to; None where a way may come to none.  What a print
        itself raises loses its own line and no other (log-lines-not-lost)."""
        body, first = [*body], True
        if not left or any(isinstance(node, ast.Raise) for one in body for node in ast.walk(one)):
            return None
        for stmt in body:
            if isinstance(stmt, ast.Pass) or isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
                continue
            told = self._told_at(stmt, left)
            if told is not None:
                return _Told(told.sites, told.first and first)
            if any(isinstance(node, _LEAVES) for node in ast.walk(stmt)):
                return None
            first = False
        return None

    def _told_at(self, stmt: ast.stmt, left: int) -> Optional[_Told]:
        """What :meth:`_told` says of the one statement *stmt*."""
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            site, found = self._site(stmt.value), self._def_of(stmt.value)
            if site is not None:
                return _Told(frozenset({site}), True)
            if found is None or any(isinstance(node, (ast.Yield, ast.YieldFrom)) for node in ast.walk(found[0])):
                return None  # not a def of these classes, or one whose call alone runs nothing
            told = self._told(found[0].body, left - 1)
            handed = (*stmt.value.args, *(one.value for one in stmt.value.keywords))
            return told and _Told(told.sites, told.first and all(map(_only_named, handed)))
        if isinstance(stmt, ast.If):
            arms = [self._told(arm, left - 1) for arm in (stmt.body, stmt.orelse)]
            return None if None in arms else _Told(frozenset().union(*(one.sites for one in arms if one)), False)
        if isinstance(stmt, (ast.Try, ast.With)):
            told = self._told(stmt.body, left - 1)
            # what is raised before the print may be taken here, and nothing told
            if told is None or not told.first and (isinstance(stmt, ast.With) or self._told_by(stmt) is None):
                return None
            if isinstance(stmt, ast.With):
                entered = [_suppresses(one.context_expr) for one in stmt.items]
                return None if entered != sorted(entered) else _Told(told.sites, all(entered))
            return told
        return None

    def _site(self, node: ast.Call) -> Optional[SiteKey]:
        return self.sites.get((node.lineno, node.col_offset, node.end_lineno or 0, node.end_col_offset or 0))

    def _call(self, call: ast.Call, env: _Env, frames: int, tests: tuple[_Test, ...],
              failed: Optional[frozenset[SiteKey]]) -> None:  # fmt: skip
        site = self._site(call)
        if site is not None:
            if self.ran is not None:
                self._print(site, env, frames, tests, failed)
            return
        found = self._def_of(call)
        if found is not None and frames < _DEPTH:
            func, mine = found
            handed = self._handed(call, func, mine, env)
            if handed is not None:
                self._block(func.body, handed, frames + 1, tests, failed)

    def _def_of(self, call: ast.Call) -> Optional[tuple[_Function, bool]]:
        """The def *call* runs, of the class or of the module, and whether it is a method."""
        func = call.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "self":
            got = self.methods.get(func.attr)
            return (got, True) if got is not None and not got.decorator_list else None
        got = self.defs.get(func.id) if isinstance(func, ast.Name) else None
        return (got, False) if got is not None and not got.decorator_list else None

    @staticmethod
    def _handed(call: ast.Call, func: _Function, mine: bool, env: _Env) -> Optional[dict[str, _Role]]:
        names = [one.arg for one in func.args.args][1 if mine else 0:]
        if any(isinstance(one, ast.Starred) for one in call.args) or any(one.arg is None for one in call.keywords) \
                or len(call.args) > len(names):  # fmt: skip
            return None
        given = {**dict(zip(names, call.args, strict=False)), **{str(one.arg): one.value for one in call.keywords}}
        return {name: _Role("is", node, env) for name, node in given.items()}

    def _changed(self, stmts: Iterable[ast.stmt], held: dict[str, _Role]) -> None:
        """What *held* says after *stmts*: a name bound once at their top is the value; any other bound in them, or whose
        entries they may change, is not known."""
        stmts = list(stmts)
        for stmt in stmts:
            before = dict(held)
            for node in ast.walk(stmt):
                if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                    held.pop(node.id, None)
                elif isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
                    self._lost(node.value, held)
                elif isinstance(node, ast.Call):
                    self._changes(node, held)
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                held[stmt.targets[0].id] = _Role("is", stmt.value, before)

    def _changes(self, call: ast.Call, held: dict[str, _Role]) -> None:
        func = call.func
        if isinstance(func, ast.Attribute) and func.attr in callfacts.CHANGING:
            self._lost(func.value, held)
        if self._site(call) is not None or isinstance(func, ast.Attribute) and func.attr in sql.CURSOR_RUNNERS \
                or isinstance(func, ast.Name) and func.id not in self.defs:  # fmt: skip
            return  # a log call, the driver, and a builtin or a class change no dict they are handed
        found = self._def_of(call)
        for number, one in enumerate(call.args):
            if self._role(one, held) in (_BINDS, _SETS) and (found is None or not self._leaves_alone(found, number)):
                self._lost(one, held)

    @staticmethod
    def _leaves_alone(found: tuple[_Function, bool], number: int) -> bool:
        """Whether the def reads its parameter *number* and neither changes it nor hands it to a def that may."""
        func, mine = found
        names = [one.arg for one in func.args.args][1 if mine else 0:]
        if number >= len(names):
            return False
        for node in ast.walk(func):
            if isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)) or isinstance(
                    node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in callfacts.CHANGING:  # fmt: skip
                changed = node.value if isinstance(node, ast.Subscript) else node.func.value  # type: ignore[attr-defined]
                if isinstance(changed, ast.Name) and changed.id == names[number]:
                    return False
        return True

    @staticmethod
    def _lost(node: ast.expr, held: dict[str, _Role]) -> None:
        if isinstance(node, ast.Name):
            held.pop(node.id, None)

    # --- what a print says ---

    def _print(self, site: SiteKey, env: _Env, frames: int, tests: tuple[_Test, ...],
               failed: Optional[frozenset[SiteKey]]) -> None:  # fmt: skip
        templates = self.over._templates[site]
        if failed is None or len(templates) != 1:
            self.over.unread[site] = "what it raises is told by no line" if failed is None else "more than one text"
            return
        binds, count, named, keys = [], [], [], None
        for number, node in self._hole_nodes(site).items():
            if isinstance(node, ast.Attribute) and node.attr == "rowcount" and self._same(node.value, env) == self.ran:
                count.append(number)
            elif self._of_self(node) is not None:
                named.append(number)
            elif (got := self._copy(node, env)) is not None:
                binds.append(number)
                keys = got
        if len(binds) == 1:
            self.out.append(CursorPrint(site, self.key, frames, binds[0], count[0] if len(count) == 1 else None, failed,
                                        self.many, tests, keys, self, named[0] if len(named) == 1 else None,
                                        tuple(self.settings.values())))  # fmt: skip
        else:
            self.over.unread[site] = "no one hole shows the binds"

    def _same(self, node: ast.expr, env: _Env) -> str:
        """*node* as the method that ran the statement writes it."""
        for _ in range(_DEPTH):
            role = env.get(node.id) if isinstance(node, ast.Name) else None
            if role is None or role.node is None:
                break
            node, env = role.node, role.env
        return ast.dump(node)

    def _role(self, node: ast.expr, env: _Env) -> Optional[_Role]:
        """SQL, BINDS or SETS where *node* holds just that; None for anything else."""
        for _ in range(_DEPTH):
            if isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) == 1:
                return _SETS if self._role(node.elts[0], env) == _BINDS else None
            role = env.get(node.id) if isinstance(node, ast.Name) else None
            if role is None or role.node is None:
                return role
            node, env = role.node, role.env
        return None

    def _copy(self, node: ast.expr, env: _Env) -> Any:
        """The test of a bind's name under which *node* holds its entry, where it is the handed dict or a copy of its
        entries; None where it is neither."""
        if self._role(node, env) == _BINDS:
            return _Copy(lambda _name: True, lambda _text: False, True)
        if isinstance(node, ast.Name) and (role := env.get(node.id)) is not None and role.node is not None:
            return self._copy(role.node, role.env)
        if isinstance(node, ast.DictComp) and len(node.generators) == 1:
            one = node.generators[0]
            names = self._entries(one.target, one.iter, env)
            if names is None or not (isinstance(node.key, ast.Name) and node.key.id == names[0]) \
                    or not _is_entry(node.value, names[1]):  # fmt: skip
                return None
            return self._entry_tests([(test, True) for test in one.ifs], names, env)
        if not isinstance(node, ast.Call):
            return None
        if isinstance(node.func, ast.Name) and node.func.id in _SPELLED and node.func.id not in self.defs and len(node.args) == 1:
            return self._copy(node.args[0], env)
        found = self._def_of(node)
        handed = self._handed(node, *found, env) if found is not None else None
        return self._copied_by(found[0], handed) if found is not None and handed is not None else None

    def _entries(self, target: ast.expr, source: ast.expr, env: _Env) -> Optional[tuple[str, str]]:
        """The names of the key and the value, in a loop over the handed dict's items."""
        if isinstance(target, ast.Tuple) and len(target.elts) == 2 and all(isinstance(one, ast.Name) for one in target.elts) \
                and isinstance(source, ast.Call) and isinstance(source.func, ast.Attribute) and source.func.attr == "items" \
                and self._role(source.func.value, env) == _BINDS:  # fmt: skip
            return str(getattr(target.elts[0], "id", "")), str(getattr(target.elts[1], "id", ""))
        return None

    def _copied_by(self, func: _Function, env: dict[str, _Role]) -> Any:
        """As :meth:`_copy`, of the dict that *func* returns: a new one that one loop fills, or an expression."""
        body = [one for one in func.body if not (isinstance(one, ast.Expr) and isinstance(one.value, ast.Constant))]
        if not body or not isinstance(body[-1], ast.Return) or body[-1].value is None:
            return None
        given = body[-1].value
        loops = [one for one in body[:-1] if isinstance(one, ast.For)]
        if not loops:
            self._changed(body[:-1], env)
            return self._copy(given, env)
        made = body[0]
        if len(body) != 3 or len(loops) != 1 or body[1] is not loops[0] or not isinstance(given, ast.Name) \
                or not isinstance(made, (ast.Assign, ast.AnnAssign)) or not isinstance(made.value, ast.Dict) or made.value.keys:  # fmt: skip
            return None
        target = made.targets[0] if isinstance(made, ast.Assign) else made.target
        names = self._entries(loops[0].target, loops[0].iter, env)
        if names is None or not isinstance(target, ast.Name) or target.id != given.id or loops[0].orelse:
            return None
        tests = _stored(loops[0].body, given.id, names)
        return None if tests is None else self._entry_tests(tests, names, env)

    def _entry_tests(self, tests: Iterable[tuple[ast.expr, bool]], names: tuple[str, str], env: _Env) -> _Copy:
        """The copy that stores an entry *names* where each of *tests* holds, or does not, as it says.  A test that keeps
        out no entry but one whose value is None is no test of the name."""
        of_name: list[tuple[ast.expr, bool]] = []
        of_none: list[list[tuple[ast.expr, bool]]] = []
        for test, holds in tests:
            rest = _keeps_out_none(test, holds, names[1])
            if rest is None:
                of_name.append((test, holds))
            else:
                of_none.append(rest)

        def shows(name: str) -> bool:
            return all(bool(self.value(test, {}, "", {names[0]: name})) == holds for test, holds in of_name)

        def every() -> bool:
            try:  # the name is not told, so a test that asks it is not read
                return all(bool(self.value(test, {}, "", {})) == holds for test, holds in of_name)
            except _Unread:
                return False

        def may_be(test: ast.expr, holds: bool, text: str) -> bool:
            try:
                return bool(self.value(test, env, text)) == holds
            except _Unread:
                return True

        return _Copy(shows, lambda text: any(all(may_be(*one, text) for one in rest) for rest in of_none), every())

    # --- the tests, run ---

    def value(self, node: ast.expr, env: _Env, text: str, local: Optional[Mapping[str, Any]] = None, left: int = _DEPTH) -> Any:
        """What *node* gives where the handed text is *text* and the names hold *env* and *local*."""
        local = local or {}
        if left == 0:
            raise _Unread

        def of(one: ast.expr, more: Optional[Mapping[str, Any]] = None) -> Any:
            return self.value(one, env, text, {**local, **(more or {})}, left)

        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return self._held(node.id, env, text, local, left)
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            return tuple(of(one) for one in node.elts)
        if isinstance(node, ast.BoolOp):
            return all(of(one) for one in node.values) if isinstance(node.op, ast.And) else any(of(one) for one in node.values)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not of(node.operand)
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            one, other = of(node.left), of(node.comparators[0])
            if isinstance(node.ops[0], (ast.In, ast.NotIn)):
                return (one in other) == isinstance(node.ops[0], ast.In)
            if isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
                return (one == other) == isinstance(node.ops[0], ast.Eq)
        if isinstance(node, ast.Subscript) and isinstance(node.slice, (ast.Constant, ast.UnaryOp)):
            at = ast.literal_eval(node.slice)
            held = of(node.value)
            if isinstance(at, int) and isinstance(held, (str, tuple, list)) and -len(held) <= at < len(held):
                return held[at]
        if isinstance(node, ast.Call) and not node.keywords:
            return self._called(node, of, left)
        raise _Unread

    def _held(self, name: str, env: _Env, text: str, local: Mapping[str, Any], left: int) -> Any:
        if name in local:
            return local[name]
        role = env.get(name)
        if role == _SQL:
            return text
        if role is not None and role.node is not None:
            return self.value(role.node, role.env, text, {}, left - 1)
        if role is None and name in self.settings:
            return self.settings[name][1]
        if role is None and name in self.constants:
            return self.value(self.constants[name], {}, "", {}, left - 1)
        raise _Unread

    def _called(self, node: ast.Call, of: Any, left: int) -> Any:
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in _OF_STR:
            held = of(func.value)
            if isinstance(held, str):
                return getattr(held, func.attr)(*(of(one) for one in node.args))
        elif isinstance(func, ast.Name) and func.id in ("any", "all") and func.id not in self.defs and len(node.args) == 1 \
                and isinstance(node.args[0], (ast.GeneratorExp, ast.ListComp)) and len(node.args[0].generators) == 1:  # fmt: skip
            each = node.args[0].generators[0]
            if isinstance(each.target, ast.Name):
                name = each.target.id
                said = [of(node.args[0].elt, {name: one}) for one in of(each.iter) if all(of(test, {name: one}) for test in each.ifs)]
                return any(said) if func.id == "any" else all(said)
        elif isinstance(func, ast.Name) and func.id in self.defs and not self.defs[func.id].decorator_list:
            run = self.defs[func.id]
            names = [one.arg for one in run.args.args]
            if len(names) == len(node.args):
                return self._run(run.body, dict(zip(names, map(of, node.args), strict=True)), left - 1)
        raise _Unread

    def _run(self, body: Iterable[ast.stmt], local: dict[str, Any], left: int) -> Any:
        """What a def of these statements returns: names bound to values, tests, and returns."""
        for stmt in body:
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
                continue
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                local[stmt.targets[0].id] = self.value(stmt.value, {}, "", local, left)
            elif isinstance(stmt, ast.Return) and stmt.value is not None:
                return self.value(stmt.value, {}, "", local, left)
            elif isinstance(stmt, ast.If):
                arm = stmt.body if self.value(stmt.test, {}, "", local, left) else stmt.orelse
                if arm:
                    if not any(isinstance(node, ast.Return) for one in arm for node in ast.walk(one)):
                        raise _Unread
                    return self._run(arm, local, left)
            else:
                raise _Unread
        raise _Unread


def _only_named(node: ast.expr) -> bool:
    """Whether *node* is a constant, a name or a field of one: to read it raises nothing."""
    return isinstance(node, (ast.Constant, ast.Name)) or isinstance(node, ast.Attribute) and _only_named(node.value)


def _suppresses(node: ast.expr) -> bool:
    """``contextlib.suppress(..)`` of named types: to enter it raises nothing."""
    name = node.func if isinstance(node, ast.Call) and not node.keywords and all(map(_only_named, node.args)) else None
    return isinstance(name, ast.Name) and name.id == "suppress" or isinstance(name, ast.Attribute) and name.attr == "suppress"


def _keeps_out_none(test: ast.expr, holds: bool, value: str) -> Optional[list[tuple[ast.expr, bool]]]:
    """Where an entry is kept only if *test* comes out as *holds*, and it is kept out only if its *value* is None: what
    else has to be so for that, each a test with its side.  None where another value may be kept out."""
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return _keeps_out_none(test.operand, not holds, value)
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or if holds else ast.And):
        for number, one in enumerate(test.values):
            rest = _keeps_out_none(one, holds, value)
            if rest is not None:
                return [*rest, *((other, not holds) for at, other in enumerate(test.values) if at != number)]
        return None
    asks = isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.left, ast.Name) and test.left.id == value \
        and isinstance(test.comparators[0], ast.Constant) and test.comparators[0].value is None  # fmt: skip
    return [] if asks and isinstance(test.ops[0], ast.IsNot if holds else ast.Is) else None  # type: ignore[attr-defined]


def _pairs(target: ast.expr, value: ast.expr) -> list[tuple[ast.expr, ast.expr]]:
    """What an assignment stores where, each part of a written tuple by itself."""
    if isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple) and len(target.elts) == len(value.elts) \
            and not any(isinstance(one, ast.Starred) for one in (*target.elts, *value.elts)):  # fmt: skip
        return list(zip(target.elts, value.elts, strict=True))
    return [(target, value)]


def _is_entry(node: ast.expr, value: str) -> bool:
    """Whether *node* is the entry's *value*, or, for an object the database puts a value into, what it holds."""
    if isinstance(node, ast.IfExp) and _asks_what_it_is(node.test, value):
        return any(isinstance(one, ast.Name) and one.id == value for one in (node.body, node.orelse))
    return isinstance(node, ast.Name) and node.id == value


def _asks_what_it_is(test: ast.expr, value: str) -> bool:
    """``hasattr(value, "getvalue")``: whether it is the driver's variable, which takes what the database returns."""
    return isinstance(test, ast.Call) and isinstance(test.func, ast.Name) and test.func.id == "hasattr" and len(
        test.args) == 2 and isinstance(test.args[0], ast.Name) and test.args[0].id == value and isinstance(
        test.args[1], ast.Constant) and test.args[1].value == "getvalue"  # fmt: skip


def _stored(body: list[ast.stmt], into: str, names: tuple[str, str]) -> Optional[list[tuple[ast.expr, bool]]]:
    """The tests, each with its side, under which a pass of a loop with this *body* stores the entry *names* into *into*
    as it is; None where it does more, or it is not read."""
    key, value = names
    tests: list[tuple[ast.expr, bool]] = []
    while body:
        stmt, rest = body[0], body[1:]
        if isinstance(stmt, ast.If) and _asks_what_it_is(stmt.test, value) and not stmt.orelse:
            bound = {node.id for one in stmt.body for node in ast.walk(one)
                     if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}  # fmt: skip
            if not bound <= {value} or any(isinstance(node, (*_LEAVES, ast.Subscript)) and not isinstance(
                    getattr(node, "ctx", None), ast.Load) for one in stmt.body for node in ast.walk(one)):  # fmt: skip
                return None
            body = rest
        elif isinstance(stmt, ast.If) and len(stmt.body) == 1 and isinstance(stmt.body[0], ast.Continue) and not stmt.orelse:
            tests.append((stmt.test, False))
            body = rest
        elif isinstance(stmt, ast.If) and not rest and not stmt.orelse:
            tests.append((stmt.test, True))
            body = stmt.body
        elif isinstance(stmt, ast.Assign) and not rest and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Subscript):
            to = stmt.targets[0]
            stored = isinstance(to.value, ast.Name) and to.value.id == into and isinstance(to.slice, ast.Name) \
                and to.slice.id == key and _is_entry(stmt.value, value)  # fmt: skip
            return tests if stored else None
        else:
            return None
    return None
