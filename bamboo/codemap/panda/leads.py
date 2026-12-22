"""The first word of every text a run may run, for a run whose texts are not read (row 41; the auditor's R1827, R1841;
design_leads d1).

A run with no statement, or one read in part, writes nothing where every text it may run starts with SELECT and no
function the database defines may write: :func:`panda.sqlqueue.refuse_unread_runs` lets such a run by and stops the
build at any other.  Here each text is read back to its first word, after blanks and comments, by its form:

- a literal, ``+``, an f-string, ``%``, ``.format`` and a strip of blanks: their first part's, the next one's where that
  may be blank;
- ``re.sub(pattern, text, x)`` of two literals: x's, where no match may begin in the word or right behind it;
- a name: that of every write that reaches it, back through the ``+=`` ones; a parameter: that of what every caller
  hands, where the callers are all seen; a loop's target: the items of a literal list, by their place;
- ``x.field``: what the object was made with, where a plain def of the files makes it and gives it back, and its class
  is one of fields nobody can change: a frozen dataclass with no base, a NamedTuple.

Any other form is not read, by its name.  No arm is followed: a text of two verbs gives both.  A word counts only where
the text shows its end, by a blank, a bracket or a star: a hole may go on with it.  One text is one statement, as the
Oracle driver has it; a ``;`` behind the first word is not looked for.

:meth:`LeadingWords.held_to` holds the reading to the runs whose statements are read, at every build.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Optional, Union

from bamboo.codemap.core.declared import bound_in, shadowed
from bamboo.codemap.core.flowview import FlowView, ViewError, _own_nodes
from bamboo.codemap.core.keys import Binding, SiteKey, Span, StmtKey
from bamboo.codemap.core.view import Sites

#: The word of a text that only reads.
SELECT = "SELECT"
_BEFORE = re.compile(r"\A(?:\s+|/\*.*?\*/|--[^\n]*\n)*", re.S)
#: A word and what shows its end; at the end of a whole text nothing does more.
_WORD = re.compile(r"([A-Za-z]+)(?:(?=[\s(*])|\Z)")
_STRIPS = frozenset({"strip", "rstrip", "lstrip"})
#: The decorators under which a call of a def gives what the def returns.
_AS_WRITTEN = frozenset({"staticmethod", "classmethod"})
#: What a dataclass may be asked for and still take its fields by their place, and be changed by nobody.
_FROZEN_WITH = frozenset({"frozen", "eq", "order", "repr", "slots", "unsafe_hash"})
#: What a pattern may hold and still be the text it says: no character with a meaning of its own.
_PLAIN = re.compile(r"[\w\s=:,;/<>'\"%@!~`&-]*\Z")


@dataclass(frozen=True)
class Leads:
    """The first *words* the texts may have, in capitals, and why there may be others (*unread*); a text that may be
    blank to its end is not read."""

    words: tuple[str, ...]
    unread: tuple[str, ...] = ()

    @property
    def only_select(self) -> bool:
        return self.words == (SELECT,) and not self.unread


class LeadsDisagree(AssertionError):
    """The first words read of a run's texts lack a verb of the statements read of the same run."""


_Found = frozenset[str]  # words; "" where the text may be blank
_BLANK = frozenset({""})


class LeadingWords:
    """The reading over one build's views."""

    def __init__(self, flow: FlowView, sites: Sites) -> None:
        self.flow, self.sites = flow, sites
        self._at = {one.site: one for scope in sites.scopes() for one in sites.calls_from(scope)}
        self._why: list[str] = []
        self._under_way: set[tuple[int, bool]] = set()

    def of(self, site: SiteKey) -> Leads:
        """What the texts of the run at *site* start with."""
        self._why, self._under_way = [], set()
        call = self.flow._expr(site.span)
        text = _text_argument(call) if isinstance(call, ast.Call) else None
        words = self._of(text, True) if text is not None else self._not("a run with no text argument")
        if "" in words:
            self._why.append("a text that may be blank")
        return Leads(tuple(sorted(words - _BLANK)), tuple(sorted(set(self._why))))

    def held_to(self, runs: Iterable[tuple[SiteKey, frozenset[str]]]) -> Counter[str]:
        """The reading held to *runs*, each with the verbs of its statements, in capitals: how many it reads as those,
        as more, and not.  One it reads as less raises :class:`LeadsDisagree`: the rule is wrong, there and at a run
        nobody else reads."""
        counts: Counter[str] = Counter()
        wrong = []
        for site, verbs in runs:
            found = self.of(site)
            words = {SELECT if one == "WITH" else one for one in found.words}
            if found.unread:
                counts["not read"] += 1
            elif verbs <= words:
                counts["the records' verbs" if verbs == words else "more"] += 1
            else:
                wrong.append(f"{site.span.module.path}:{site.span.line}: {sorted(words)}, not {sorted(verbs)}")
        if wrong:
            raise LeadsDisagree(f"{len(wrong)} run(s) whose texts start otherwise than their statements: {wrong[:20]}")
        return counts

    # --- by the form of the text ---

    def _not(self, why: str) -> _Found:
        self._why.append(why)
        return frozenset()

    def _of(self, node: ast.expr, whole: bool) -> _Found:
        """The words the text at *node* may start with; *whole*: nothing is joined to its end."""
        key = (id(node), whole)
        if key in self._under_way:
            return frozenset()  # come back to itself: what else it may be is read where it was first met
        self._under_way.add(key)
        try:
            return self._by_form(node, whole)
        except ViewError as error:
            return self._not(f"not in view: {type(error).__name__}")
        finally:
            self._under_way.discard(key)

    def _by_form(self, node: ast.expr, whole: bool) -> _Found:
        if isinstance(node, ast.Constant):
            return self._word(node.value, whole) if isinstance(node.value, str) else self._not("a value, no text")
        if isinstance(node, ast.JoinedStr):
            return self._joined(node.values, whole)
        if isinstance(node, ast.FormattedValue):
            plain = node.conversion == -1 and node.format_spec is None
            return self._of(node.value, False) if plain else self._not("a value written in a form of its own")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return self._joined([node.left, node.right], whole)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
            return self._of(node.left, False)
        if isinstance(node, ast.IfExp):
            return self._of(node.body, whole) | self._of(node.orelse, whole)
        if isinstance(node, ast.Name):
            return self._named(node.id, self.flow.statement_of(self.flow._span(node)), whole)
        if isinstance(node, ast.Attribute):
            return self._field(node, whole)
        if isinstance(node, ast.Call):
            return self._called(node, whole)
        return self._not(f"a text by {type(node).__name__}")

    def _word(self, text: str, whole: bool) -> _Found:
        rest = text[_BEFORE.match(text).end() :]  # type: ignore[union-attr]
        if not rest:
            return _BLANK
        if not rest[0].isalpha():
            return self._not(f"a text that starts with {rest[:1]!r}")
        word = _WORD.match(rest)
        if word is None or (word.end() == len(rest) and not whole):
            return self._not("a word that what follows may go on with")
        return frozenset({word[1].upper()})

    def _joined(self, parts: list[ast.expr], whole: bool) -> _Found:
        found: _Found = _BLANK
        for i, part in enumerate(parts):
            if "" not in found:
                break
            found = found - _BLANK | self._of(part, whole and i == len(parts) - 1)
        return found

    def _called(self, call: ast.Call, whole: bool) -> _Found:
        plain = not call.args and not call.keywords  # a strip of blanks
        if isinstance(call.func, ast.Attribute) and (call.func.attr == "format" or (
                call.func.attr in _STRIPS and plain)):  # fmt: skip
            return self._of(call.func.value, False)
        if ast.unparse(call.func) == "re.sub" and self._is_the_library(call.func):
            return self._replaced(call) if len(call.args) == 3 and not call.keywords else self._not(
                "re.sub with more than a pattern, a text and what it is done to")  # fmt: skip
        return self._given(call, lambda value: self._of(value, whole))

    def _is_the_library(self, func: ast.expr) -> bool:
        """Whether *func*, ``re.<..>``, is read off the module: its file binds the name by ``import re`` alone."""
        bound = bound_in(self._tree_of(func)).get("re", [])
        return bool(bound) and not shadowed(func, "re") and all(isinstance(one, ast.Import) and any(
            alias.name == "re" and alias.asname is None for alias in one.names) for one in bound)  # fmt: skip

    def _tree_of(self, node: ast.expr) -> ast.Module:
        assert self.sites.index is not None
        return self.sites.index.trees[self.flow._span(node).module]

    def _replaced(self, call: ast.Call) -> _Found:
        pattern, text = (one.value if isinstance(one, ast.Constant) else None for one in call.args[:2])
        if not isinstance(pattern, str) or not isinstance(text, str) or not _PLAIN.match(pattern) or not pattern:
            return self._not("re.sub of what is no plain text")
        words = self._of(call.args[2], False)
        touched = {word for word in words if word and any(
            _begins(word[i:] + " ", pattern.upper()) for i in range(len(word) + 1))}  # fmt: skip
        return words - touched if not touched else words - touched | self._not("re.sub that may change the word")

    # --- by what a name, a parameter or a field holds ---

    def _named(self, name: str, at: Union[Span, StmtKey], whole: bool) -> _Found:
        """The words of every write of *name* that reaches *at* and is no ``+=``, back through those that are; and
        where one of them may be blank, those of what each ``+=`` on the way adds."""
        found: _Found = frozenset()
        added: list[ast.expr] = []
        given: list[tuple[Optional[Span], ast.stmt]] = []
        met: set[Binding] = set()
        todo: list[Union[Span, StmtKey]] = [at]
        while todo:
            reached = self.flow.values_along((), todo.pop(), local=name).get(name, [])
            if not reached:
                found |= self._not("a name no write reaches")
            for one in reached:
                if not isinstance(one.write, Binding):
                    found |= self._not("a name bound in a scope not read")
                    continue
                if one.write in met:
                    continue
                met.add(one.write)
                node = self.flow._stmt(self.flow.statement_of(one.write.stmt))
                if isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Add):
                    added.append(node.value)
                    todo.append(one.write.stmt)
                else:
                    given.append((one.value, node))
        whole = whole and not added  # a ``+=`` on one way may go on with the word of any of them
        for value, node in given:
            if value is not None:
                found |= self._of(self.flow._expr(value), whole)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                found |= self._handed(node, name, whole)
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                found |= self._item(node, name, whole)
            else:
                found |= self._not(f"a name bound by {type(node).__name__}")
        if "" in found and added:
            found = found - _BLANK
            for one_added in added:
                found |= self._of(one_added, False)
        return found

    def _handed(self, def_: Union[ast.FunctionDef, ast.AsyncFunctionDef], name: str, whole: bool) -> _Found:
        assert self.sites.index is not None
        record = self.sites.index.record_of(def_)
        callers = self.sites.callers_of(record.key) if record is not None else None
        if record is None or callers is None or callers.stops or not callers.calls:
            return self._not("a parameter whose callers are not all seen")
        found: _Found = frozenset()
        for one in callers.calls:
            given = self.flow.arguments_at(one.site.site, record.key, one.via, launched=one.launched).get(name)
            found |= self._of(self.flow._expr(given.expr), whole) if given is not None and given.expr is not None else (
                self._not("a parameter a caller hands in a way not read"))  # fmt: skip
        return found

    def _item(self, loop: Union[ast.For, ast.AsyncFor], name: str, whole: bool) -> _Found:
        """The items a loop over a literal list gives *name*, or one over a name that holds such a list and is read
        nowhere else."""
        shown = [loop.iter]
        if isinstance(loop.iter, ast.Name):
            at, called = self.flow.statement_of(self.flow._span(loop.iter)), loop.iter.id
            reached = self.flow.values_along((), at, local=called).get(called, [])
            def_ = self.flow.function_of(at)
            around = self.flow.node_of(def_) if def_ is not None else None
            read_again = around is None or any(
                isinstance(one, ast.Name) and one.id == called and isinstance(one.ctx, ast.Load)
                and one is not loop.iter for one in ast.walk(around))  # fmt: skip
            if read_again or not reached or any(one.value is None for one in reached):
                return self._not("a loop over what is not read")
            shown = [self.flow._expr(one.value) for one in reached if one.value is not None]
        found: _Found = frozenset()
        for display in shown:
            for item in display.elts if isinstance(display, (ast.List, ast.Tuple)) else [None]:
                part = _place(loop.target, name, item) if item is not None else None
                found |= self._of(part, whole) if part is not None else self._not("a loop over no literal list")
        return found

    def _field(self, node: ast.Attribute, whole: bool) -> _Found:
        if not isinstance(node.value, ast.Name):
            return self._not("an attribute of what is no name")
        at = self.flow.statement_of(self.flow._span(node))
        reached = self.flow.values_along((), at, local=node.value.id).get(node.value.id, [])
        made = [self.flow._expr(one.value) for one in reached if one.value is not None]
        if not made or len(made) != len(reached):
            return self._not("an attribute of what is not read")
        found: _Found = frozenset()
        for one in made:
            found |= self._given(one, lambda value: self._filled(value, node.attr, whole)) if isinstance(
                one, ast.Call) else self._not("an attribute of what no call gives")  # fmt: skip
        return found

    def _given(self, call: ast.Call, then: Callable[[ast.expr], _Found]) -> _Found:
        """*then* of every value a def of the files *call* runs gives back; None has no text and no field."""
        placed = self._at.get(SiteKey(self.flow._span(call), "call"))
        outcomes = placed.outcomes if placed is not None else ()
        if not outcomes or any(one.open is not None or not one.targets for one in outcomes):
            return self._not("what a call gives that is not placed")
        found: _Found = frozenset()
        given = False
        for def_ in {target.def_ for one in outcomes for target in one.targets}:
            node = self.flow.node_of(def_)
            if not isinstance(node, ast.FunctionDef) or any(
                    ast.unparse(one) not in _AS_WRITTEN for one in node.decorator_list) or any(
                    isinstance(one, (ast.Yield, ast.YieldFrom)) for one in _own_nodes(node)):  # fmt: skip
                found |= self._not("what a def gives that is no plain one: decorated, a generator, async")
                continue
            for one in self.flow.returns_of(def_):
                value = self.flow._expr(one.value) if one.value is not None else None
                if value is not None and not (isinstance(value, ast.Constant) and value.value is None):
                    found |= then(value)
                    given = True
        return found if given else found | self._not("what a call gives that gives nothing back")

    def _filled(self, made: ast.expr, field: str, whole: bool) -> _Found:
        """What the object *made* of a class of fields was given as *field*."""
        cls = self._class_of(made.func) if isinstance(made, ast.Call) else None
        if cls is None or not isinstance(made, ast.Call) or any(isinstance(one, ast.Starred) for one in made.args):
            return self._not("an object of no class of fields nobody changes, made there")
        names = [one.target.id for one in cls.body
                 if isinstance(one, ast.AnnAssign) and isinstance(one.target, ast.Name)]  # fmt: skip
        by_name = next((one.value for one in made.keywords if one.arg == field), None)
        place = names.index(field) if field in names else len(made.args)
        value = by_name if by_name is not None else made.args[place] if place < len(made.args) else None
        return self._of(value, whole) if value is not None else self._not("a field not given where the object is made")

    def _class_of(self, func: ast.expr) -> Optional[ast.ClassDef]:
        """The class of fields nobody changes (but by ``object.__setattr__``) that *func* names in its own module,
        which binds the name once; None for any other: its fields may not stand in the order of its body, or may be
        stored after it is made."""
        named = bound_in(self._tree_of(func)).get(func.id, []) if isinstance(func, ast.Name) else []
        cls = named[0] if len(named) == 1 else None
        if not isinstance(cls, ast.ClassDef) or not isinstance(func, ast.Name) or shadowed(func, func.id):
            return None
        bases = [ast.unparse(one).rsplit(".", 1)[-1] for one in cls.bases]
        frozen = not bases and not cls.keywords and len(cls.decorator_list) == 1 and _frozen(cls.decorator_list[0])
        tuple_ = bases == ["NamedTuple"] and not cls.keywords and not cls.decorator_list
        fields = [one for one in cls.body if isinstance(one, ast.AnnAssign)]
        plain = all(isinstance(one.target, ast.Name) and not re.search(
            r"ClassVar|InitVar|KW_ONLY|\bfield\(", ast.unparse(one)) for one in fields)  # fmt: skip
        own = {one.name for one in cls.body if isinstance(one, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
        own |= {name for name in bound_in(cls) if len(bound_in(cls)[name]) > 1}
        free = not own & {"__init__", "__new__", "__post_init__", "__getattribute__", *(
            one.target.id for one in fields if isinstance(one.target, ast.Name))}  # fmt: skip
        return cls if (frozen or tuple_) and plain and free else None


def _frozen(decorator: ast.expr) -> bool:
    """Whether *decorator* is ``@dataclass(frozen=True)``, with nothing that moves a field's place."""
    return isinstance(decorator, ast.Call) and ast.unparse(decorator.func).rsplit(".", 1)[-1] == "dataclass" and (
        not decorator.args and {one.arg for one in decorator.keywords} <= _FROZEN_WITH and any(
            one.arg == "frozen" and isinstance(one.value, ast.Constant) and one.value.value is True
            for one in decorator.keywords))  # fmt: skip


def verbs_of(statements: Iterable[Any], runs: Iterable[Any]) -> list[tuple[SiteKey, frozenset[str]]]:
    """Each run whose every text is read, with the verbs of its *statements*, in capitals; not one with a statement of
    a kind the reading of statements does not tell."""
    verbs: dict[SiteKey, set[str]] = {}
    for one in statements:
        verbs.setdefault(one.key.site, set()).add(one.op.upper())
    whole = [one.site for one in runs if one.statements and one.source != "rendered incomplete"]
    return [(site, frozenset(verbs[site])) for site in whole if "OTHER" not in verbs.get(site, {"OTHER"})]


def _text_argument(call: ast.Call) -> Optional[ast.expr]:
    if call.args:
        return call.args[0] if not isinstance(call.args[0], ast.Starred) else None
    return next((one.value for one in call.keywords if one.arg in ("sql", "statement", "query")), None)


def _begins(text: str, pattern: str) -> bool:
    """Whether *pattern* may match from the start of *text*, which goes on in a way not known."""
    return text.startswith(pattern) or pattern.startswith(text)


def _place(target: ast.expr, name: str, item: ast.expr) -> Optional[ast.expr]:
    """What *item* of a list gives the *name* in a loop's *target*: itself, or its own item at the name's place."""
    if isinstance(target, ast.Name):
        return item if not isinstance(item, ast.Starred) else None
    if not isinstance(target, ast.Tuple) or not isinstance(item, ast.Tuple) or len(target.elts) != len(item.elts):
        return None
    if any(isinstance(one, ast.Starred) for one in (*target.elts, *item.elts)):
        return None
    at = [i for i, one in enumerate(target.elts) if isinstance(one, ast.Name) and one.id == name]
    return item.elts[at[0]] if len(at) == 1 else None
