"""PATH, increment (i): the ways a pass of a def, or one turn of a loop, falls off its end, and the print sites every
way to a statement passes -- composed from the map's views alone.

The querier's design draft 3.9, B.7 PATH, as increment (i)'s design narrows it (querier-inc1-design.draft3-1.md;
tmaeno 2026-12-08: the five flow fields, Q1 (a), Q2 yes; no port of today's querier, so no reader of it switches to
this module: it is checked by its tests, level 1 against every FallOff record, and the unseen question):

- :meth:`Path.ways_out` returns the ``fall-off`` ways only (Q2).  The other kinds (``return``, ``raise``,
  ``continue``, ``break``) join in the ExitKeeps / TurnKeeps increment.  ``from`` / ``avoiding`` are not built: no
  reader in (i).
- A :class:`Way` carries ``at``, ``before``, ``must_calls`` and ``may_calls`` (Q1 (a)).  ``under`` and
  ``target_holes`` are not composed in (i) (FallOff's ``tests`` and ``names`` stay read from the record): they are
  absent, not empty, so that no reader takes an empty list for "none".
- :meth:`Path.must_show` returns ``before`` only; ``after``, ``cannot`` and ``cut_at`` are absent for the same reason.

Increment 7.5 (querier-inc75-design.draft3.md, tmaeno 2026-12-09) adds :meth:`Path.must_prints`: the prints an SQL
arm's statement has on every way to the runs of the statements it feeds, today's ``panda/mustprints.py``
``_on_the_way`` over the sql layer's ``runs_fed_by``.  No reader of today's querier switches to it (beta).

Callees (B.18.1 and the map's stand-ins, map_design.md 2b): the 8.3 views and 11.3's must_pass / cannot_pass
(:class:`~bamboo.codemap.core.view.FlowView`), 2.3's calls_from and closure (:class:`~bamboo.codemap.core.view.Sites`),
and the panda layer's prints_of and write_holders (:class:`~bamboo.codemap.panda.view.Holders`); for must_prints, the sql
layer's ``runs_fed_by`` (B.18.1's sql line, draft 3.11) and the panda layer's ``runner_names`` (the map's design
1b, read at read time); imported from the published modules only (spec 0.7).  No source is read here (B.15
rule 6): every statement's kind, block and arm comes from the views, and whether a ``while``'s header falls through
(it does not for ``while True``) is asked of must_pass / cannot_pass, as core.reaching reads the loop (tmaeno's
"change it", draft 3.1 section 3).

Every must_pass / cannot_pass call about the way's statement passes ``to_ran=True``: a run falling off after a
statement ran it, so its own part counts (a simple statement whole, a compound one by its header, as reaching places
it; spec v0.18 11.3).

The rule for the statements a run falls off after is the one today's FallOff records are built by
(``codemap/panda/exitkeeps.py`` ``_fall_offs`` / ``_ends_of``): the last statement of a block whose fall-through is
the body's end -- each side of an ``if`` (the ``if`` itself where a side is missing), a ``try``'s ``else`` or body and
each handler, or its ``finally``, a ``with``'s body, a loop's own ``break`` statements, its ``else``, and its header
(a ``for``'s always; a ``while``'s where a way leaves it by its test, so not ``while True``'s), each ``case`` of a
``match`` and the ``match`` itself -- kept where a way from the def's entry reaches it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Collection, Literal, Mapping, Optional, Protocol, Sequence, Union

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.keys import (
    ArmKey,
    Binding,
    DefKey,
    SiteKey,
    Span,
    StmtKey,
    display,
)
from bamboo.codemap.core.view import (
    CENSUS_ASSUMED,
    ArmsInconsistent,
    CallSite,
    FlowView,
    Sites,
    StmtRef,
    ViewError,
    is_assumption,
    premise_key,
)
from bamboo.codemap.panda.view import runner_names
from bamboo.codemap.sql.view import runs_fed_by
from bamboo.querier.place import PremisePair

#: :attr:`Way.kind` of a way off the end of a body.  The only kind :meth:`Path.ways_out` returns in increment (i).
FALL_OFF = "fall-off"

Body = Union[DefKey, StmtKey]

_LOOPS = frozenset({"For", "AsyncFor", "While"})
_TRIES = frozenset({"Try", "TryStar"})
_WITHS = frozenset({"With", "AsyncWith"})
_EXITS = frozenset({"Return", "Raise", "Continue", "Break"})
_LOOP_BODIES = frozenset({"for-body", "while-body"})
#: what leaves a def, or the turn of a loop, by itself; and what raises nothing
_LEAVES = frozenset({"Return", "Continue", "Break"})
_QUIET = frozenset({"Pass", "Continue", "Break", "Global", "Nonlocal", *_TRIES})

#: core.closing's word for a rule Python itself guarantees; a call any other rule closed rests on an assumption
_PREMISE = "premise"

#: A block: the statement (or the def, for its body) and which of its blocks -- the ArmKey's part and index.
_Block = tuple[Union[StmtKey, DefKey], str, int]


@dataclass(frozen=True)
class Way:
    """One way a pass of the body ends (B.7), as increment (i) composes it.

    *at*: the statement the run falls off after.  *before*: the print sites on every way from the body's start to
    it (``must_show(at, body).before``).  *must_calls*: each callee into an arm or a table's write that every way
    there runs a call of, with its sites on a way there.  *may_calls*: each such callee some way there runs a call of
    and not every way, with those sites."""

    kind: str
    at: StmtKey
    before: tuple[SiteKey, ...]
    must_calls: Mapping[DefKey, tuple[SiteKey, ...]]
    may_calls: Mapping[DefKey, tuple[SiteKey, ...]]


@dataclass(frozen=True)
class Shown:
    """``must_show``'s answer in increment (i): *before* only (B.7's ``after``, ``cannot``, ``cut_at`` are not built)."""

    before: tuple[SiteKey, ...]


class _Def:
    """One def's statements as the views give them: kinds, blocks, the loops each sits in."""

    def __init__(self, view: FlowView, def_: DefKey) -> None:
        self.def_ = def_
        self.refs: list[StmtRef] = view.stmts_of(def_)
        self.kind: dict[StmtKey, str] = {one.key: one.stmt_type for one in self.refs}
        self.blocks: dict[_Block, list[StmtKey]] = {}
        #: the loops whose body holds the statement (``flow.loops_around``), outer to inner
        self.loops: dict[StmtKey, list[StmtKey]] = {}
        for one in self.refs:
            arms = view.arms_of(one.key)
            holder = view.parent(one.key)
            if isinstance(holder, DefKey):
                block: _Block = (holder, "body", 0)
            else:
                inner = arms[-1] if arms else None
                if inner is None or inner.key.stmt != holder:
                    raise ViewError(
                        f"no arm of {display(holder)} holds {display(one.key)}"
                    )
                block = (holder, inner.key.part, inner.key.index)
            self.blocks.setdefault(block, []).append(one.key)
            self.loops[one.key] = [
                arm.key.stmt for arm in arms if arm.kind in _LOOP_BODIES
            ]

    def has(self, stmt: StmtKey, part: str) -> bool:
        return bool(self.blocks.get((stmt, part, 0)))

    def indices(self, stmt: StmtKey, part: str) -> list[int]:
        return sorted(
            index
            for (holder, one, index) in self.blocks
            if holder == stmt and one == part
        )

    def within(self, loop: StmtKey) -> list[StmtKey]:
        """The statements *loop*'s blocks hold, nested ones too."""
        return [
            one.key for one in self.refs if one.key != loop and _inside(one.key, loop)
        ]


def leads(view: FlowView, start: StmtKey, to: StmtKey, turn: Optional[StmtKey]) -> bool:
    """Whether some way leads from *start*, once it ran, to *to*; with *turn*, a loop that holds both, without another
    turn of it.  The flow view does not hold a *start* it is given to one turn by the region, so the loop's header is
    asked for as passed."""
    if view.cannot_pass([to], to, start=start, to_ran=True):
        return False
    return turn is None or not view.must_pass([turn], to=to, start=start)


def _way(view: FlowView, start: StmtKey, to: StmtKey, avoiding: Sequence[StmtKey],
         turn: Optional[StmtKey] = None) -> bool:  # fmt: skip
    """:func:`leads`, by a way that passes none of *avoiding* on it."""
    return leads(view, start, to, turn) and not view.must_pass(
        [*avoiding, *([] if turn is None else [turn])], to=to, start=start)  # fmt: skip


def premises_of(names: Collection[str]) -> tuple[PremisePair, ...]:
    """What an answer rests on that rests on the closing rules *names* (:meth:`Path.alone`, :meth:`Path.committed_by`,
    the map's Callers.closed_by): each by its premise key, assumed, and one that has none by its own name with no
    verdict, so that a claim on it is withheld.  A rule Python itself guarantees is no assumption, and says nothing."""
    return tuple((key, CENSUS_ASSUMED) if (key := premise_key(name)) is not None else (name, None)
                 for name in sorted(names) if is_assumption(name))  # fmt: skip


def _plain(value: E.Expr) -> bool:
    """Whether to read *value* cannot fail: a constant, a name the def binds, or a display of them, whose keys and set
    members are constants (any other is hashed by its own code)."""
    if isinstance(value, E.Container):
        hashed = value.elts if value.kind == "set" else value.keys or ()
        return all(isinstance(one, E.Constant) for one in hashed) and all(_plain(one) for one in value.elts)
    return isinstance(value, E.Constant) or isinstance(value, E.Name) and bool(value.bindings)


def _inside(key: Span, outer: Span) -> bool:
    return (outer.line, outer.col) <= (key.line, key.col) and (
        key.end_line,
        key.end_col,
    ) <= (
        outer.end_line,
        outer.end_col,
    )


class Holds(Protocol):
    """Which def holds a print, and which a write (the map's :class:`~bamboo.codemap.panda.view.Holders`)."""

    def prints_of(self, def_: DefKey) -> list[SiteKey]: ...

    def write_holders(self) -> set[DefKey]: ...


class Path:
    """PATH's Outs of increment (i) over one reader's views (a FlowView and the Sites of the same index, and the
    stand-ins over the same view)."""

    def __init__(self, view: FlowView, stand_in: Holds, sites: Sites) -> None:
        self.view = view
        self.stand_in = stand_in
        self.sites = sites
        self._defs: dict[DefKey, _Def] = {}
        self._statements: dict[SiteKey, StmtKey] = {}
        self._runners: Optional[frozenset[str]] = None
        self._writes: dict[DefKey, bool] = {}
        self._holders: Optional[set[DefKey]] = None

    # --- Outs ---------------------------------------------------------------------------------------------------

    def ways_out(self, body: Body) -> list[Way]:
        """The fall-off ways of *body*: a def's pass, or one turn of the loop whose StmtKey is given (increment (i):
        no other kind), in source order of *at*."""
        def_, region, _loop = self._placed(body)
        held = self._def(def_)
        ends = self._ends(held, (region, "body", 0), region)
        found = []
        for at in sorted(dict.fromkeys(ends), key=lambda one: (one.line, one.col)):
            if not self._reached(def_, at):
                continue
            must, may = self._callees(held, at, region)
            found.append(Way(FALL_OFF, at, self._before(def_, at, region), must, may))
        return found

    def must_show(self, target: StmtKey, body: Optional[Body] = None) -> Shown:
        """The print sites on every way from *body*'s start (the target's def by default, or one turn of a loop given
        as its StmtKey) to *target*, *target*'s own part counted as passed (``to_ran``)."""
        def_, region, _loop = self._placed(
            body if body is not None else self._def_of(target)
        )
        return Shown(self._before(def_, target, region))

    def reached_by(self, target: StmtKey) -> tuple[SiteKey, ...]:
        """The print sites of *target*'s def that no run prints without *target* completing (design 3.15.101; the
        auditor's R1574 / R1576): every way from the def's start to the print passes *target* (``must_pass`` the other
        way round from ``must_show``), and where *target* sits in a try body -- the innermost ``try`` whose body arm
        holds it -- the print sits in that same body arm, since a raise from *target* leaves the body (a print after
        the try, in a handler or in ``finally`` may be reached through the raise).  With no enclosing try a raise
        leaves the def, and every dominated print counts.  "Completed" is not "the row changed": a statement that
        matched no row completes too.  A context manager that swallows an exception is not read (the flow view's
        reading of ``with`` is the premise)."""
        def_ = self._def_of(target)
        held = self._def(def_)
        inner = next(
            (
                arm.key
                for arm in reversed(self.view.arms_of(target))
                if arm.key.part == "body" and held.kind.get(arm.key.stmt) in _TRIES
            ),
            None,
        )
        found = []
        for site in self.stand_in.prints_of(def_):
            stmt = self._statement(site)
            if stmt == target or not self.view.must_pass([target], to=stmt, region=def_):
                continue
            if inner is not None and not any(arm.key == inner for arm in self.view.arms_of(stmt)):
                continue
            found.append(site)
        return tuple(found)

    def committed_by(self, target: StmtKey, commits: Sequence[StmtKey], ends: Optional[Collection[StmtKey]]
                     ) -> tuple[tuple[SiteKey, ...], tuple[str, ...]]:  # fmt: skip
        """The print sites a run prints only after a commit that itself runs only after *target* completed (design
        3.15.103; the auditor's R1596 2 / R1599): for each of *commits* (the map's transactions record, by called name)
        that every way to it passes *target* -- from *target*'s completed edge, reached_by's same-body-arm rule -- the
        prints every way to which passes that commit, both within the same loop turn (the innermost loop holding
        *target*, else the def).  A commit or print outside that turn, or one the views cannot place, counts for
        nothing.  "Committed" is the statement's transaction committing, not the row's value now, and it covers a run
        that matched no row.

        Nor does a commit count where one of *ends* may stand from *target* to it, their own statements included, since
        which runs first within a statement is not read (design 3.15.137): the def's own rollbacks, and its statements
        with a call that may end the transaction below it (None: not known which, and nothing counts).  What was written
        may be undone there, and the commit and its print follow all the same: updateTask_JEDI's do.  A call that may
        only commit is refused too, and so is one whose target is not known.

        Second: the names of the rules that closed a call from *target* to a commit counted (core.closing), as
        :meth:`alone` gives them: that none of these ends the transaction rests on them (:func:`premises_of`)."""
        if ends is None:
            return (), ()
        def_ = self._def_of(target)
        held = self._def(def_)
        loops = held.loops.get(target) or []
        turn = loops[-1] if loops else None
        region: Body = turn if turn is not None else def_
        inner = next(
            (
                arm.key
                for arm in reversed(self.view.arms_of(target))
                if arm.key.part == "body" and held.kind.get(arm.key.stmt) in _TRIES
            ),
            None,
        )

        def between(stmt: StmtKey, commit: StmtKey) -> bool:
            return stmt in (target, commit) or (
                leads(self.view, target, stmt, turn) and self._comes(held, stmt, commit, turn))  # fmt: skip

        calls = self.sites.calls_from(def_)
        kept: dict[StmtKey, tuple[str, ...]] = {}
        for commit in commits:
            try:
                if commit == target or not self.view.must_pass([target], to=commit, region=region):
                    continue
            except ViewError:
                continue
            if inner is not None and not any(arm.key == inner for arm in self.view.arms_of(commit)):
                continue
            if any(between(end, commit) for end in ends):
                continue
            closed = self._writes_nothing([one for one in calls if between(self._statement(one.site), commit)], ())
            if closed is not None:
                kept[commit] = closed
        found = []
        names: set[str] = set()
        for site in self.stand_in.prints_of(def_):
            stmt = self._statement(site)
            for commit in kept:
                try:
                    if stmt != commit and self.view.must_pass([commit], to=stmt, region=region):
                        found.append(site)
                        names.update(kept[commit])
                        break
                except ViewError:
                    continue
        return tuple(found), tuple(sorted(names))

    def in_a_loop(self, stmt: StmtKey) -> bool:
        return bool(self._def(self._def_of(stmt)).loops.get(stmt))

    def may_follow(self, target: StmtKey, stmt: StmtKey) -> bool:
        """Whether a run may come from *target* to *stmt* within one turn of the innermost loop that holds *target*."""
        around = self._def(self._def_of(target)).loops.get(target) or []
        return leads(self.view, target, stmt, around[-1] if around else None)

    def after(self, target: StmtKey, statements: Collection[StmtKey], *, commits: Collection[StmtKey],
              rollbacks: Collection[StmtKey], taken: Sequence[ArmKey]) -> bool:  # fmt: skip
        """Whether every run that leaves *target* along the arms *taken* comes to one of *statements* before its write
        can stand (design 3.15.142): before each of *commits* -- the def's own, and its statements with a call that may
        end the transaction -- and before the def hands the transaction to its caller, by a return, by its end or by an
        exception that may leave it.  A way that rolled back first left no write.  Within one turn of the innermost loop
        that holds *target*, whose next turn is another row's: before the turn ends as well, and what an exception leads
        to past the loop is the def's as before.  A statement counts as the run comes to it, before it can raise: that a
        print come to wrote its line is for the reader to rest on.  A *target* that a ``finally`` holds is not read: what
        brought the run there, an exception or a return, goes on when it ends, and no statement shows it.  The ways begin
        once *target* ran, so nothing is said of a run in which it raised itself (:meth:`may_stand_raised`)."""
        def_ = self._def_of(target)
        held = self._def(def_)
        around = held.loops.get(target) or []
        turn = around[-1] if around else None

        def reached(to: StmtKey, past: Collection[StmtKey] = (), entered: Sequence[StmtKey] = ()) -> bool:
            """Whether a way along the arms leads from *target* to *to* that passes none of *past*, or one that comes
            to none of *entered*."""
            try:
                return not self.view.cannot_pass([to], to, start=target, to_ran=True, taken=taken) and not (
                    past and self.view.must_pass([*past], to=to, start=target, taken=taken)) and not (
                    entered and self.view.must_pass(entered, to=to, start=target, taken=taken, entered=True))  # fmt: skip
            except ArmsInconsistent:  # no way takes the arms and comes to it
                return False

        inside = [one for one in statements if self.may_follow(target, one)]
        if any(arm.kind == "finally" for arm in self.view.arms_of(target)) or not any(
                reached(one) for one in inside):  # nor where no way takes the arms at all  # fmt: skip
            return False
        region = [one.key for one in held.refs if one.key != target and (turn is None or _inside(one.key, turn))]
        # an ``if`` with no ``else`` is a way off the end by itself, but not where its body is the arm taken
        bodies = {one.stmt for one in taken if one.part == "body" and held.kind.get(one.stmt) == "If"}
        falls = [way.at for body in dict.fromkeys((def_, def_ if turn is None else turn)) for way in self.ways_out(body)
                 if way.at not in bodies]  # fmt: skip
        leaves = [*commits, *(one for one in region if held.kind[one] in _LEAVES), *falls, *(
            one.key for one in held.refs if one.stmt_type == "Return" and one.key not in region)]  # fmt: skip
        gone = {*inside, *rollbacks}
        # an ``if`` that runs the target in its test is itself a way off the end
        if target in falls or any(reached(one, gone, inside) for one in leaves if one not in gone):
            return False
        # past the loop too: an exception may lead there, and what runs there may raise again
        return not any(reached(one.key, gone, inside) for one in held.refs
                       if one.key != target and one.key not in gone and self._may_leave(held, one.key))  # fmt: skip

    def may_stand_raised(self, target: StmtKey, commits: Collection[StmtKey], rollbacks: Collection[StmtKey]) -> bool:
        """Whether what *target* did may be committed where it raised itself (design 3.15.147): the exception may leave the
        def, whose caller is not read here, or it is caught, and a way from there that the def's own flags allow comes
        with no rollback to a commit, to an end of the def, out of a loop's turn, or to what may raise out of the def.
        A reader that takes :meth:`after`'s word for such a one rests on it that a statement that raised did nothing."""
        held = self._def(self._def_of(target))
        ends = [*commits, *(way.at for way in self.ways_out(held.def_)), *(
            one.key for one in held.refs if one.stmt_type in _LEAVES or self._may_leave(held, one.key))]  # fmt: skip

        def comes(start: StmtKey, end: StmtKey) -> bool:  # a way does not count the statement it starts at
            return start == end or self.view.must_pass([end], to=end, start=start, to_ran=True, flags=True) \
                and not self.view.must_pass([*rollbacks], to=end, start=start, flags=True)  # fmt: skip

        return self._may_leave(held, target) or any(
            comes(one, end) for one in self._raised_to(held, target) if one not in rollbacks
            for end in ends if end not in rollbacks)

    def _may_leave(self, held: _Def, stmt: StmtKey) -> bool:
        """Whether an exception *stmt* raises may leave its def: no ``try`` whose body holds it catches every one."""
        if held.kind[stmt] in _QUIET:
            return False
        return not any(arm.kind == "try-body" and self._takes_every(held, arm.key.stmt) for arm in self.view.arms_of(stmt))

    def _takes_every(self, held: _Def, try_: StmtKey) -> bool:
        """Whether a handler of *try_* takes every exception."""
        return any(arm.kind == "except" and arm.key.stmt == try_ and (arm.test is None or self._is_every(arm.test))
                   for one in held.refs for arm in self.view.arms_of(one.key))  # fmt: skip

    def _raised_to(self, held: _Def, stmt: StmtKey) -> list[StmtKey]:
        """The statements that a run may come to next where *stmt* raises: the first of each handler and ``finally`` of the
        tries around it, out to one that takes every exception, and so on from these, which may raise as well."""
        found: list[StmtKey] = []
        for at in (left := [stmt]):  # it grows as it is read
            for arm in reversed(self.view.arms_of(at)):
                if held.kind.get(arm.key.stmt) not in _TRIES or arm.kind == "finally":
                    continue
                parts = ("handler", "finally") if arm.kind == "try-body" else ("finally",)
                for (holder, part, _index), block in held.blocks.items():
                    if holder == arm.key.stmt and part in parts:
                        first = block[0]
                        while held.kind[first] in _TRIES:  # a ``try`` does nothing by itself: its body's first runs
                            first = held.blocks[first, "body", 0][0]
                        if first not in found:
                            found.append(first)
                            left.append(first)
                if arm.kind == "try-body" and self._takes_every(held, arm.key.stmt):
                    break
        return found

    def comes(self, stmt: StmtKey, to: StmtKey) -> bool:
        """Whether a run that came to *stmt* may come on to *to*, once *stmt* ran or where it raised part way."""
        return self._comes(self._def(self._def_of(stmt)), stmt, to, None)

    def comes_raised(self, stmt: StmtKey, to: StmtKey) -> bool:
        """Whether a run in which *stmt* raised may come on to *to* in its def."""
        return any(one == to or _way(self.view, one, to, ())
                   for one in self._raised_to(self._def(self._def_of(stmt)), stmt))  # fmt: skip

    def _comes(self, held: _Def, stmt: StmtKey, to: StmtKey, turn: Optional[StmtKey], avoiding: Sequence[StmtKey] = ()
               ) -> bool:  # fmt: skip
        """Whether a run that came to *stmt* may come on to *to* by a way that passes none of *avoiding*, as
        :func:`_way` reads it: once *stmt* ran, or where it raised part way.  What a call did before it raised stands."""
        return _way(self.view, stmt, to, avoiding, turn) or any(
            one == to or one not in avoiding and _way(self.view, one, to, avoiding, turn)
            for one in self._raised_to(held, stmt))  # fmt: skip

    def _is_every(self, test: Span) -> bool:
        caught = self.view.expr_of(test)
        return isinstance(caught, E.Name) and caught.id in ("Exception", "BaseException") and not caught.bindings

    def comes_first(self, site: SiteKey) -> bool:
        """Whether every run of its def comes to the print at *site* before it does anything that may fail but the making
        of the logger the print goes to.  What leads to it stands in a row: the docstring, ``pass``, the one statement
        that binds that logger's name, and one name bound to a constant, to a name of the def's own, or to a display of
        them.  Anything else may raise with no call written: an attribute read, a subscript, a sum, a format."""
        place = self._statement(site)
        def_ = self._def_of(place)
        said = self.view.expr_of(site.span)
        to = said.func.value if isinstance(said, E.Call) and isinstance(said.func, E.Attribute) else None
        making = {one.stmt for one in to.bindings} if isinstance(to, E.Name) else set()
        bound: dict[StmtKey, list[str]] = {}
        for ref in self.view.bindings_of(def_):
            bound.setdefault(ref.binding.stmt, []).append(ref.binding.name)
        held = self._def(def_)
        return self._reached(def_, place) and all(
            one.key in making or self._raises_nothing(one, bound.get(one.key, [])) for one in held.refs
            if one.key != place and self._comes(held, one.key, place, None))  # fmt: skip

    def _raises_nothing(self, one: StmtRef, names: Sequence[str]) -> bool:
        """Whether *one*, which binds *names*, is one of those that cannot fail (:meth:`comes_first`)."""
        if one.stmt_type == "Pass" or one.stmt_type in _TRIES:  # a ``try`` does nothing by itself: its body is asked about
            return True
        if one.stmt_type == "Expr":
            try:
                return isinstance(self.view.expr_of(one.key), E.Constant)
            except ViewError:  # in brackets: the statement is no expression's own place
                return False
        if one.stmt_type not in ("Assign", "AnnAssign") or len(names) != 1:
            return False
        value = self.view.value_of(Binding(one.key, names[0]))
        # a plain ``name = value``: with another target between them, an object's attribute, the value stands further on
        return isinstance(value, Span) and (one.stmt_type == "AnnAssign" or (value.line, value.col) == (
            one.key.line, one.key.col + len(names[0]) + len(" = "))) and _plain(self.view.expr_of(value))  # fmt: skip

    def past_lock(self, target: StmtKey, stmt: StmtKey, locks: Collection[StmtKey], ends: Collection[StmtKey],
                  runs: Collection[StmtKey], runners: Collection[DefKey]) -> Optional[tuple[str, ...]]:  # fmt: skip
        """Whether *stmt* runs while the transaction holds the row, and *target* is the next thing it does to any
        (design 3.15.142): every way to *target* passes *stmt*, and every way to that one of *locks*, with none of *ends*,
        the def's commits and rollbacks and its statements with a call that may end the transaction, from the lock to
        *target*; and from *stmt* to *target* runs no other SQL, by one of *runs*, the def's own statements that do, or
        by a call that may reach a def of *runners* or whose target is not known.  Without the last the run may have put
        a row into a history, or another value into this one, past *stmt* and before *target*.  The ways are those that
        the def's own flags allow: that a lock failed is often told by one.  None where not; else the assumptions the
        calls read rest on, as :meth:`quiet` gives them."""
        def_ = self._def_of(target)
        held = self._def(def_)
        around = held.loops.get(target) or []
        turn = around[-1] if around else None
        region: Body = def_ if turn is None else turn
        if not self.view.must_pass([stmt], to=target, region=region, flags=True):
            return None

        def between(start: StmtKey, one: StmtKey) -> bool:
            return leads(self.view, start, one, turn) and self._comes(held, one, target, turn)

        if not any(self.view.must_pass([lock], to=stmt, region=region, flags=True) and not any(
                one in (lock, target) or between(lock, one) for one in ends) for lock in locks):  # fmt: skip
            return None
        if any(one not in (stmt, target) and between(stmt, one) for one in runs):
            return None
        return self._writes_nothing([one for one in self.sites.calls_from(def_) if (
            at := self._statement(one.site)) not in (stmt, target) and between(stmt, at)], runners)  # fmt: skip

    def next_after(self, target: StmtKey, to: StmtKey, stops: Collection[StmtKey], runners: Collection[DefKey]
                   ) -> Optional[tuple[str, ...]]:  # fmt: skip
        """Whether *to* is the next that a run comes to of what matters here once *target* ran (design 3.15.148): some way
        leads there, and on none that does not run *target* again stands one of *stops*, the def's ends, its other SQL
        and its other prints, or a call, *to*'s own included, that may reach a def of *runners* or whose target is not
        known.  Another turn of a loop is a way.  None where not; else the assumptions the calls read rest on."""
        def_ = self._def_of(target)
        held = self._def(def_)
        if target == to or to in stops or not leads(self.view, target, to, None):
            return None

        def between(one: StmtKey) -> bool:
            return one not in (target, to) and leads(self.view, target, one, None) and self._comes(
                held, one, to, None, [target])

        if any(between(one) for one in stops):
            return None
        return self._writes_nothing([one for one in self.sites.calls_from(def_) if (
            at := self._statement(one.site)) == to or between(at)], runners)  # fmt: skip

    def only_through(self, target: StmtKey, start: StmtKey, to: StmtKey) -> bool:
        """Whether a run that came to *to* past *start* ran *target* between them (design 3.15.142): *to* may follow
        *target* in the turn of the innermost loop that holds *target*, and every way from *start* to it passes
        *target*.  Past the loop another turn may have ended before *to*."""
        def_ = self._def_of(target)
        around = self._def(def_).loops.get(target) or []
        turn = around[-1] if around else None
        if turn is not None and not _inside(to, turn) or not leads(self.view, target, to, turn):
            return False
        return leads(self.view, start, target, turn) and self.view.must_pass([target], to=to, start=start)

    def last_before(self, target: StmtKey, statements: Sequence[StmtKey], ends: Sequence[StmtKey], *,
                    sure: Collection[StmtKey]) -> tuple[StmtKey, ...]:
        """Those of *statements* that may be the last of them to write before *target* in its transaction (designs
        3.15.121, 3.15.130): some way from the statement, once it ran, reaches *target* and passes no other of *sure*
        and none of *ends* (the def's commits and rollbacks, the map's transactions record, by called name).  *sure*:
        those of them that write whenever they run; one that may leave the attribute out of its text hides nothing
        before it.  Within one turn of the innermost loop that holds both, else the def: a loop's next turn is another
        row's.  All are statements of *target*'s def.  Whether every way to *target* passes one is not said."""
        def_ = self._def_of(target)
        held = self._def(def_)
        around = held.loops.get(target) or []
        found = []
        for one in statements:
            shared = [loop for loop in around if loop in (held.loops.get(one) or [])]
            region: Body = shared[-1] if shared else def_
            if self.view.cannot_pass([one], target, region=region):
                continue
            # a start inside a loop is not held to one turn by the region, so the loop's header counts as passed
            others = [stmt for stmt in (*(two for two in statements if two in sure), *ends, *shared[-1:])
                      if stmt not in (one, target)]  # fmt: skip
            if not self.view.must_pass(others, to=target, region=region, start=one):
                found.append(one)
        return tuple(found)

    def alone(self, call: SiteKey, statements: Sequence[StmtKey], ends: Sequence[StmtKey],
              writers: Collection[DefKey], *, may_end: Optional[Collection[StmtKey]], sure: Collection[StmtKey],
              handed: bool) -> Optional[tuple[str, ...]]:  # fmt: skip
        """Whether, of all the writes of an attribute, only those of *call*'s own def may be the last before *call* in
        its transaction (design 3.15.128; the auditor's R1781): None where another's may, else the assumptions the
        answer rests on, by the names of the rules that closed the calls read (core.closing), () for none.
        *statements*, *ends* and *sure* are what :meth:`last_before` is asked with; *may_end*: the def's statements
        with a call that may end the transaction below it, None where they are not known; *writers*: every def with a
        statement that writes the attribute; *handed*: *call* hands the value over, and does not leave it to be read
        off the row.

        - Every way from the def's start to *call* passes one of last_before's answer that is *sure*.  So what a
          caller wrote, or a run that left its transaction open on this connection, comes before it.
        - No call that may run between the last of those sure ones and *call* reaches a def of *writers* or, there or
          deeper, a call whose target is not known.  The other calls of their own statements and of *call*'s count
          too: which runs first within a statement is not read.  What *call* itself runs is :meth:`quiet`'s.
        - Nothing there ends the transaction, or may: none of *ends* and *may_end*, *call*'s own statement included.
          Past an end another run may write the row before *call* records it.  That the last history row is the row's
          status after every commit is a premise, and this is where the code itself breaks it.  A statement before an
          end that only may come stays in last_before's answer: if it ended nothing, that statement is the last.
        - Where the value is *handed*, no statement of the def follows *call* in the transaction: it might write only
          then what *call* recorded.

        It says which statement wrote last, if it matched the row: that is ownwrite.matched's.  Not read: code the
        language runs with no call written (a property, a dunder method)."""
        target = self._statement(call)
        def_ = self._def_of(target)
        last = [one for one in self.last_before(target, statements, ends, sure=sure) if one in sure]
        if may_end is None or not self.view.must_pass(last, target, region=def_):
            return None
        held = self._def(def_)
        around = held.loops.get(target) or []
        turn = around[-1] if around else None
        # one past the loop is no other turn's, though the way there leaves a ``while`` by its header
        if handed and any(self._comes(held, target, one, turn if turn is not None and _inside(one, turn) else None, ends)
                          for one in statements):  # fmt: skip
            return None

        def between(stmt: StmtKey) -> bool:
            return (stmt in last or any(leads(self.view, one, stmt, None) for one in last)) and (
                stmt == target or self._comes(held, stmt, target, None, last))  # fmt: skip

        if any(between(one) for one in (*ends, *may_end)):
            return None
        return self._writes_nothing([one for one in self.sites.calls_from(def_)
                                     if one.site != call and between(self._statement(one.site))], writers)  # fmt: skip

    def quiet(self, target: StmtKey, writers: Collection[DefKey]) -> Optional[tuple[str, ...]]:
        """The same of what *target*'s def runs before *target*, with no statement of its own to look for: None where a
        call on a way to it, or one of its own statement, may reach a def of *writers* or a call whose target is not
        known; else the assumptions.  Asked of a recorder's INSERT, it is the rest of :meth:`alone`'s answer."""
        def_ = self._def_of(target)
        held = self._def(def_)
        return self._writes_nothing([
            one for one in self.sites.calls_from(def_)
            if (at := self._statement(one.site)) == target or self._comes(held, at, target, None)
        ], writers)  # fmt: skip

    def _writes_nothing(self, calls: Sequence[CallSite], writers: Collection[DefKey]) -> Optional[tuple[str, ...]]:
        """None where one of *calls* may reach a def of *writers* or, there or deeper, a call whose target is not known;
        else the names of the assumptions that closed a call among all of these."""
        reached = self.sites.closure({to.def_ for one in calls for outcome in one.outcomes for to in outcome.targets})
        outcomes = [outcome for one in (*calls, *(two for key in reached for two in self.sites.calls_from(key)))
                    for outcome in one.outcomes]  # fmt: skip
        if any(one in writers for one in reached) or any(outcome.open for outcome in outcomes):
            return None
        return tuple(sorted({outcome.closed.name for outcome in outcomes
                             if outcome.closed is not None and outcome.closed.by != _PREMISE}))  # fmt: skip

    def between(self, start: StmtKey, to: StmtKey) -> frozenset[StmtKey]:
        """The statements of the def that may run, whole or part way, on a way from *start*, once it ran, to *to* that does
        not come to *start* again; the two themselves are among them (design 3.15.150).  Round a loop too: its header is
        passed again on the way to its body's first statement."""
        def_ = self._def_of(start)
        held = self._def(def_)

        def on_the_way(one: StmtKey) -> bool:
            return leads(self.view, start, one, None) and (one == to or self._comes(held, one, to, None, [start]))

        found = {start}
        for one in held.refs:
            first = held.blocks[one.key, "body", 0][0] if one.stmt_type in _LOOPS else None
            if one.key not in found and (on_the_way(one.key) or first is not None and first != start and on_the_way(first)):
                found.add(one.key)
        return frozenset(found)

    def reached_from(self, statements: Collection[StmtKey]) -> tuple[frozenset[DefKey], tuple[CallSite, ...]]:
        """The defs that a call of one of *statements*, all of one def, may reach, and every call that may run there: the
        statements' own and those of the defs."""
        own = [call for def_ in {self._def_of(one) for one in statements} for call in self.sites.calls_from(def_)
               if self._statement(call.site) in statements]  # fmt: skip
        reached = self.sites.closure({to.def_ for one in own for outcome in one.outcomes for to in outcome.targets})
        return frozenset(reached), (*own, *(one for key in reached for one in self.sites.calls_from(key)))

    def past(self, target: StmtKey) -> tuple[SiteKey, ...]:
        """The print sites of *target*'s def after which *target* cannot run any more in the pass (design 3.15.123): no
        way leads from the print to it, within the turn of its innermost loop where the print is in that turn too.
        Such a line ends a pass whether *target* ran in it or not.  It never shows that *target* ran: that is
        :meth:`reached_by`'s."""
        def_ = self._def_of(target)
        held = self._def(def_)
        around = held.loops.get(target) or []
        found = []
        for site in self.stand_in.prints_of(def_):
            stmt = self._statement(site)
            inner = around[-1] if around and around[-1] in (held.loops.get(stmt) or []) else None
            if self._reached(def_, stmt) and not leads(self.view, stmt, target, inner):
                found.append(site)
        return tuple(found)

    def must_prints(
        self, fed: StmtKey, runners: Optional[Collection[str]] = None
    ) -> tuple[SiteKey, ...]:
        """The print sites of an SQL arm's statement *fed* (today's ``site.statement``): ``must_show(fed).before``,
        and each print on every way from *fed* to every run of the statements its arm feeds (today's
        ``_on_the_way``), in ``prints_of`` order.

        The arm is the innermost one holding *fed* (``arms_of``), as ``runs_fed_by`` takes it; *runners* are the
        names it reads a run by: by default the corpus's own, the panda layer's ``runner_names`` over the view's index
        (the DB-API's and each function running a parameter as its statement; the querier holds none of them,
        B.18.1).  A run by a name not among them is not found, and a print the way to it avoids would be kept (the
        auditor's R89): an explicit set is for a fixture's own runner, not the DB-API's alone.  A run is
        kept where it is not *fed* itself and some way from *fed* reaches it (reaching with no killers, in FlowView's
        form: core.reaching takes AST nodes, which the querier does not hold).  With no run kept -- *fed* in no arm,
        an arm feeding no statement, or none of its runs reached -- the answer is ``before`` alone, as today's ``if
        not runs: return []``.  A print is on every way to a run where ``must_pass([print], to=run, start=fed)``:
        *start* given as a statement is not itself passed, so the ways start after *fed* runs."""
        def_ = self._def_of(fed)
        before = set(self._before(def_, fed, def_))
        runs: list[StmtKey] = []
        arms = self.view.arms_of(fed)
        if arms:
            if runners is None:
                if self._runners is None:
                    self._runners = runner_names(self.view.index)
                runners = self._runners
            for site in runs_fed_by(self.view, arms[-1].key, runners):
                run = self._statement(site)
                if run == fed or run in runs:
                    continue
                if not self.view.cannot_pass([run], run, start=fed, to_ran=True):
                    runs.append(run)
        return tuple(
            site
            for site in self.stand_in.prints_of(def_)
            if site in before
            or (
                runs
                and all(
                    self.view.must_pass([self._statement(site)], to=run, start=fed)
                    for run in runs
                )
            )
        )

    # --- the composition ------------------------------------------------------------------------------------------

    def _placed(self, body: Body) -> tuple[DefKey, Body, Optional[StmtKey]]:
        """(the def, the region for must_pass / cannot_pass, the loop or None)."""
        if isinstance(body, DefKey):
            return body, body, None
        def_ = self._def_of(body)
        if self._def(def_).kind.get(body) not in _LOOPS:
            raise ViewError(f"{display(body)} is not a loop of {display(def_)}")
        return def_, body, body

    def _def_of(self, stmt: StmtKey) -> DefKey:
        holder = self.view.parent(stmt)
        while not isinstance(holder, DefKey):
            if not isinstance(holder, Span):
                raise ViewError(f"{display(stmt)} is in no def")
            holder = self.view.parent(holder)
        return holder

    def _def(self, def_: DefKey) -> _Def:
        held = self._defs.get(def_)
        if held is None:
            held = self._defs[def_] = _Def(self.view, def_)
        return held

    def _ends(self, held: _Def, block: _Block, region: Body) -> list[StmtKey]:
        """The statements a run falls off the end of *block* after (exitkeeps ``_ends``), within *region*."""
        statements = held.blocks.get(block, [])
        return self._ends_of(held, statements[-1], region) if statements else []

    def _ends_of(self, held: _Def, stmt: StmtKey, region: Body) -> list[StmtKey]:
        kind = held.kind[stmt]
        if kind in _EXITS:
            return []
        if kind == "If":
            sides = self._ends(held, (stmt, "body", 0), region)
            return sides + (
                self._ends(held, (stmt, "orelse", 0), region)
                if held.has(stmt, "orelse")
                else [stmt]
            )
        if kind in _TRIES:
            if held.has(stmt, "finally"):
                return self._ends(held, (stmt, "finally", 0), region)
            part = "orelse" if held.has(stmt, "orelse") else "body"
            found = self._ends(held, (stmt, part, 0), region)
            for index in held.indices(stmt, "handler"):
                found += self._ends(held, (stmt, "handler", index), region)
            return found
        if kind in _WITHS:
            return self._ends(held, (stmt, "body", 0), region)
        if kind in _LOOPS:
            breaks = [
                one.key
                for one in held.refs
                if one.stmt_type == "Break" and held.loops[one.key][-1:] == [stmt]
            ]
            if held.has(stmt, "orelse"):
                # under ``while True`` the else runs on no way: its statements are dropped as unreached
                fall = self._ends(held, (stmt, "orelse", 0), region)
            elif kind == "While":
                fall = [stmt] if self._falls_through(held, stmt, region) else []
            else:
                # a ``for`` may run out of items before any turn and after each
                fall = [stmt]
            return fall + breaks
        if kind == "Match":
            found = []
            for index in held.indices(stmt, "case"):
                found += self._ends(held, (stmt, "case", index), region)
            return found + [stmt]
        return [stmt]

    def _falls_through(self, held: _Def, loop: StmtKey, region: Body) -> bool:
        """Whether a way leaves the ``while`` *loop* by its test, not by a ``break`` (none does for ``while True``).

        core.reaching writes a ``while`` at the top of each pass and, where its test can be false, on its way out:
        so a way leaves by the test where the loop's write reaches a point past it and not every such way passes a
        statement of the loop's own.  The points asked: the def's end; for a turn of a loop, also the ``while``
        itself, read at its header again in the region's next turn (the write at the top of a pass is placed after
        the header is read, so a way back to the header that passes none of the loop's own statements left it by its
        test).  A ``for``'s header is read only before its first turn, so it is not asked for.  Named limit: a turn of
        a ``for`` core.reaching reads as running exactly once (``range(1)``) has no next turn, and a turn's end is not
        a point the view answers in increment (i); there, with nothing past the ``for`` reaching the def's end, the
        header is not counted, where FallOff counts it."""
        targets: list[Union[StmtKey, Literal["end"]]] = ["end"]
        if isinstance(region, Span):
            targets.append(loop)
        for one in targets:
            if one == loop:
                reached = not self.view.cannot_pass(
                    [loop], loop, region=held.def_, start=loop, to_ran=True
                )
            else:
                reached = not self.view.cannot_pass([loop], one, region=held.def_)
            if reached and not self.view.must_pass(
                held.within(loop), one, region=held.def_, start=loop
            ):
                return True
        return False

    def _reached(self, def_: DefKey, stmt: StmtKey) -> bool:
        """Whether some way from *def_*'s entry reaches *stmt*."""
        return not self.view.cannot_pass([stmt], stmt, region=def_, to_ran=True)

    def _statement(self, site: SiteKey) -> StmtKey:
        found = self._statements.get(site)
        if found is None:
            found = self._statements[site] = self.view.statement_of(site.span)
        return found

    def _before(
        self, def_: DefKey, target: StmtKey, region: Body
    ) -> tuple[SiteKey, ...]:
        return tuple(
            site
            for site in self.stand_in.prints_of(def_)
            if self.view.must_pass(
                [self._statement(site)], target, region=region, to_ran=True
            )
        )

    def _callees(
        self, held: _Def, at: StmtKey, region: Body
    ) -> tuple[dict[DefKey, tuple[SiteKey, ...]], dict[DefKey, tuple[SiteKey, ...]]]:
        """(must_calls, may_calls) of the way off *at* (exitkeeps ``_callees_before``).  A call's statement is on a
        way there where some way from the region's start through it reaches *at*, or where *at* is a loop's header
        around it (a run falling off after the loop went through its body any number of times: may, never must)."""
        sites: dict[DefKey, list[SiteKey]] = {}
        for one in self.sites.calls_from(held.def_):
            for outcome in one.outcomes:
                for target in outcome.targets:
                    listed = sites.setdefault(target.def_, [])
                    if one.site not in listed:
                        listed.append(one.site)
        must: dict[DefKey, tuple[SiteKey, ...]] = {}
        may: dict[DefKey, tuple[SiteKey, ...]] = {}
        for callee in sorted(sites, key=lambda key: display(key)):
            if not self._reaches_write(callee):
                continue
            statements = list(
                dict.fromkeys(self._statement(site) for site in sites[callee])
            )
            on_way = {
                stmt for stmt in statements if self._on_way(held, stmt, at, region)
            }
            if not on_way:
                continue
            kept = tuple(
                sorted(
                    (site for site in sites[callee] if self._statement(site) in on_way),
                    key=lambda site: (site.span.line, site.span.col, site.kind),
                )
            )
            if self.view.must_pass(statements, at, region=region, to_ran=True):
                must[callee] = kept
            else:
                may[callee] = kept
        return must, may

    def _on_way(self, held: _Def, stmt: StmtKey, at: StmtKey, region: Body) -> bool:
        if not self.view.cannot_pass([stmt], at, region=region, to_ran=True):
            return True
        if at not in held.loops.get(stmt, []):
            return False
        # the loops_around clause: *stmt* reached from the region's start, in the body of the loop *at* heads
        return not self.view.cannot_pass([stmt], stmt, region=region, to_ran=True)

    def _reaches_write(self, callee: DefKey) -> bool:
        """Whether *callee* holds a writer arm or a table's write, or reaches one (``closure``)."""
        found = self._writes.get(callee)
        if found is None:
            if self._holders is None:
                self._holders = self.stand_in.write_holders()
            holders = self._holders
            found = callee in holders or any(
                one in holders for one in self.sites.closure([callee])
            )
            self._writes[callee] = found
        return found
