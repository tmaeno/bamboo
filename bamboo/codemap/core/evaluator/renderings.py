"""Spec 7.6's Set domain, its first reader (v0.43; the map's design_76b.md 3.2): the texts a call's text expression
may hold, as style ``sql`` Templates (core.texts), each a chain of bindings read off FlowView.

7.6b1a (this module's first step) reads ONE chain: a Name whose read one binding reaches is followed to what that
binding binds (``value_of``), a ``+=`` to the earlier value reaching it (``values_along(local=name)``) and its
operand; a read two or more bindings reach is several chains -- b1b's -- and answered as such (``several``), not
drawn.  Concatenation, f-strings, ``%``, ``str.format`` / ``.join`` / ``.replace`` and the str methods today runs on
a text (case, strip, removeprefix / removesuffix, as sqleval's ``method``) are Template operations; a value read at
run time is a hole; a callee's returned text is read in the callee through the CallSite records, ``hops`` deep
(today's RETURN_HOPS); deeper, a hole.

Every literal keeps the Span of the statement that wrote it (today's ``Via.written``) and the statements of the run's
own function that carried it (today's ``Build.via``).  Core holds no PanDA name: the IN-list helper and the call
targets come from the reader's hooks (:class:`Hooks`).
"""

from __future__ import annotations

import ast
import copy
import re
import string
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Optional, Sequence, TypeVar, Union

from bamboo.codemap.core import expr as E
from bamboo.codemap.core import texts as T
from bamboo.codemap.core.evaluator.domains import UNKNOWN
from bamboo.codemap.core.evaluator.run import NOT_KNOWN, Env, EnvKey, Known, truth
from bamboo.codemap.core.flowview import SCOPE_NOT_READ, UNSET, Returned, ViewError
from bamboo.codemap.core.keys import ArmKey, Binding, DefKey, SiteKey, Span, StmtKey
from bamboo.codemap.core.reaching import swallowing_item

#: How deep a callee's returned text is read (today's sqleval.RETURN_HOPS).
RETURN_HOPS = 3
#: Calls that change a list or a dict in place: a binding read as their receiver is no constant display.
_MUTATORS = ("append", "extend", "insert", "remove", "update", "setdefault", "pop", "clear")
#: Why a hole is the whole fragment a ``+=`` of the run's own function appends: today's sql._fragments_out cuts it
#: from the text; it is kept here (a hole stands for any string, so a statement that runs it is matched: R287 1).
FRAGMENT = "a += fragment with no text of its own"
#: The notes a drawn rendering carries in ``why`` (complete stays true): a view error the reader caught, by source
#: (decision 9), and an assumption a reading made.
VIEW_ERROR = "view error: "
#: The hole where the view's scope stop says a local's writes cannot be placed (step 5a-3): a lambda or a
#: comprehension of the statement binds or defers it, or a nested scope rebinds it by nonlocal.
SCOPE_HOLE = "a name the view cannot place (scope not read)"
#: The items of a known sequence a loop is unrolled over (today's sqleval.MAX_UNROLL); past it, an unknown loop.
MAX_UNROLL = 64
#: The texts one pass may append that a repeat part keeps (today's sqleval.MAX_TEMPLATES); past it, none (any text).
MAX_TEMPLATES = 64
#: Said in why where a covering text stands for the passes past the ones unrolled (R297): counted, (a) of today's.
COVERED = "covered: a loop reading its text past UNKNOWN_PASSES passes"
#: The option standing for the passes before the ones unrolled (chosen_write).
_COVER = object()
#: The passes a loop of unknown length is read at (today's sqleval.UNKNOWN_PASSES); never zero (UNKNOWN_EMPTY False).
UNKNOWN_PASSES = 2
#: How many texts a call's renderings hold at most (today's sql.EVERY_CAP); past it, unknown (spec 7.6 set-bound).
EVERY_CAP = 512
SET_BOUND = "set-bound"
#: Beside SET_BOUND where the chains walked passed 8 x the bound, not the texts (R300 1: counted apart).
RUNS_BOUND = "set-bound by the chains walked"
#: How many texts the cover past set-bound draws per call at most (today's sqleval.COVER_CAP).
COVER_CAP = 64
#: How many chains the cover walks for one (choice, option) pair the greedy pass left, at most (R309 1, R310 1): a
#: pair not found within it is counted per site, apart from those COVER_CAP cuts (spec v0.43.1) -- 512 would keep a
#: helper called three times (1716's shape) whole, at five times the cost at 1716.
COVER_SEARCH = 64
#: Why a cover answers: some texts, each (choice, option) a feasible chain was found taking in at least one (b1c).
COVER = "cover"
ASSUMED = "assumed: "
#: One of the options a choice point offers.
_O = TypeVar("_O")
#: Parses a format string as str.format does (today's sqleval._FORMATTER).
_FORMATTER = string.Formatter()
#: The str methods read as Template operations on the text's characters, holes as ``{}`` (today's sqleval ``method``).
_STR_METHODS = ("upper", "lower", "strip", "lstrip", "rstrip", "removeprefix", "removesuffix", "replace")


@dataclass(frozen=True)
class Hooks:
    """What the reader hands core: the run's function (its statements are the carriers ``via`` names), the targets
    of a call by its site with each target's ``via`` (``instance`` / ``class``; the CallSite records'), and the panda
    layer's reading of a call it knows (the IN-list helper) -- None where it knows none."""

    run: DefKey
    callees: Callable[[SiteKey], Sequence[tuple[DefKey, str]]] = lambda site: ()
    known_call: Callable[[E.Call], Optional[T.SqlTemplate]] = lambda call: None
    known_name: Callable[[E.Name], Optional[T.SqlTemplate]] = lambda name: None
    known_unpacked: Callable[[Binding], Optional[T.SqlTemplate]] = lambda binding: None
    #: The classes a Name's value is an instance of where it is read, by their qualified names (mypy's, from the
    #: build's types: "builtins.str", "builtins.None", ...), or None where no type is known (Any, unchecked) -- what
    #: decides whether a Name atom keeps one key across two tests (R294 / R295).
    name_types: Callable[[Span], Optional[tuple[str, ...]]] = lambda span: None
    #: Whether a value the reader does not read (a parameter's binding, or a name or an attribute whose value was put
    #: outside the function) can only be an SQL comment: the premises that rests on, or None where that is not shown.
    only_comment: Callable[[Union[E.Expr, Binding]], Optional[tuple[str, ...]]] = lambda value: None


@dataclass(frozen=True)
class Rendered:
    """What :func:`renderings` answers: the templates, whether they are every text (``complete``), and why not -- or,
    drawn, the notes the reading made."""

    templates: tuple[T.SqlTemplate, ...]
    complete: bool
    why: tuple[str, ...] = ()
    #: The readings of a loop at zero passes, never drawn (UNKNOWN_EMPTY False): the Python check's exemption.
    zero_passes: tuple[T.SqlTemplate, ...] = ()


class Several(Exception):
    """A read two or more bindings reach: several chains (b1b's), not drawn in b1a.  ``args[0]`` names what (a name,
    a callee), *kind* says which shape it is (counted apart by the checks)."""

    def __init__(self, detail: str, kind: str) -> None:
        super().__init__(detail)
        self.kind = kind


@dataclass
class _Reader:
    view: object  # FlowView (core.flowview imports core.expr; typed loosely to keep the import graph one-way)
    hooks: Hooks
    hops: int = RETURN_HOPS
    seen: set = field(default_factory=set)
    noted: list = field(default_factory=list)
    #: The choices this run follows, by order met (the driver's prefix); past it, the first option.
    plan: list = field(default_factory=list)
    #: Each choice met on this run: the option taken and how many there were, in order.
    taken: list = field(default_factory=list)
    options: list = field(default_factory=list)
    #: A choice met again in this run (the same read in the same call context) takes the same option.
    memo: dict = field(default_factory=dict)
    #: The chain this run reads: (the choice's key, what was chosen, the options) per choice -- 3.2b's input.
    picks: list = field(default_factory=list)
    #: The bindings this chain reads, each with its call context (the id of the parameters' dict a callee's read is
    #: given; the run's own function's is the top one) and how many choices the run had made when it read it: 3.2b
    #: (a), per context (R299 2); a prefix of the chain holds the ones read within it.
    visited: list = field(default_factory=list)
    #: Per callee context: the def read, the constants its parameters are handed (R299 1), the return statement the
    #: chain reads (its guards hold, as the call's do at the top), and how many choices the run had made by then.
    contexts: dict = field(default_factory=dict)
    #: Per loop (by its node's id), how many passes back the chain is reading on the current path (3.3: unrolled to
    #: UNKNOWN_PASSES passes at most).
    passes: dict = field(default_factory=dict)
    #: Whether this chain reads a loop at zero passes (today never draws them: listed apart for the Python check).
    zero_pass: bool = False
    #: Reading one pass of a loop for a repeat part (3.3): (loop node's id, name) -- a write reaching the pass's start
    #: (from before the loop, or the pass before) reads as the empty start.
    pass_of: Optional[tuple] = None
    #: Whether this chain read a repeat part; and a run reading each repeat part's loop at zero passes instead.
    used_repeat: bool = False
    zero_mode: bool = False
    #: Per loop over a known sequence (by its node's id), the item this chain reads its target as (3.3: unrolled).
    targets: dict = field(default_factory=dict)
    #: The run's own function's parameters whose str default this chain took, by name (its tests read it: 3.2b).
    defaults: dict = field(default_factory=dict)
    #: Each read this chain resolved to one write: (name, the read's statement, the write, the call context, the
    #: passes on the path, how many choices the run had made) -- what a test in the same pass knows (R300).
    reads: list = field(default_factory=list)
    #: The values this chain took that no write spells (R300 (i)), each with the choices made by then: by ("item",
    #: the loop target's binding, the context), its item's element; by ("return", the call's span, the context),
    #: the callee's chosen return -- an immutable builtin constant only.
    took: dict = field(default_factory=dict)
    #: One renderings call's store, shared by every reader it makes: what a pass reads, by what decides it (the
    #: ender, the pass, the depth, the calls that handed the parameters, the items) -- the same in every run.
    shared: dict = field(default_factory=dict)
    #: Per parameters' dict (by id), the calls that handed it, from the run's own function down.
    paths: dict = field(default_factory=dict)
    #: The cover (b1c): the pairs to prefer -- each choice past the plan takes its first option not yet covered nor
    #: lost; and a (choice, option) pair forced wherever its choice is met (the targeted search, R309 1).
    cover_state: Optional["_CoverState"] = None
    forced: Optional[tuple] = None
    #: The id of the run's own parameters' dict (the top context), so a choice's key can name its context stably.
    top_id: Optional[int] = None
    #: Each choice met, as (its key with the context named by the calls that handed it, the option taken, how many):
    #: what the cover counts across runs.
    stable_picks: list = field(default_factory=list)

    # --- choosing: one chain per run, the driver walks every run (renderings) ---

    def choose(self, key: tuple, options: Sequence[_O]) -> _O:
        """One of *options* at the choice *key*: the plan's where it reaches, else the first; the same key twice in a
        run gives the same option (one execution reads one write at one read)."""
        if key in self.memo:
            remembered: int = self.memo[key]
            return options[remembered]
        at = len(self.taken)
        stable = self.stable(key) if self.cover_state is not None or self.forced is not None else None
        walked = len(options)
        picked: int
        if self.forced is not None and stable == self.forced[0] and self.forced[1] < len(options):
            picked, walked = self.forced[1], 1  # the pair searched for: no other option of it walked
        elif at < len(self.plan):
            picked = self.plan[at]
        elif self.cover_state is not None:
            picked = next((i for i in range(len(options)) if self.cover_state.wants((stable, i))), 0)
        else:
            picked = 0
        if stable is not None:
            self.stable_picks.append((stable, picked, len(options)))
        self.taken.append(picked)
        self.options.append(walked)
        self.memo[key] = picked
        self.picks.append((key, options[picked], tuple(options)))
        return options[picked]

    def stable(self, key: tuple) -> tuple:
        """*key* with each call context's id (a parameters' dict) named by the calls that handed it -- the top one by
        () -- and its passes without a loop back at 0 (pass_now's rule: a counter its passes left at 0 is no pass;
        the raw key holds it or not by the run's history), so one choice has one key in every run."""
        return tuple((self.paths[one] if one in self.paths else () if one == self.top_id else one)
                     if isinstance(one, int) and not isinstance(one, bool) else
                     tuple(pair for pair in one if pair[1]) if _passes_items(one) else one for one in key)  # fmt: skip

    def pass_now(self) -> tuple:
        """The passes on the path, a loop at its own pass left out: one pass's identity (3.2b within a pass)."""
        return tuple(sorted((loop, back) for loop, back in self.passes.items() if back))

    # --- the parts ---

    def statement(self, span: Optional[Span]) -> Optional[StmtKey]:
        return self.view.statement_of(span) if span is not None else None  # type: ignore[attr-defined]

    def literal(self, text: str, span: Optional[Span]) -> T.SqlTemplate:
        stmt = self.statement(span)
        if stmt is None:
            return T.SqlTemplate((T.Hole(None, "a literal with no place"),))
        part = T.Literal(text, stmt, self.carriers(stmt))
        return T.SqlTemplate((part,))

    def hole(self, value: Optional[E.Expr], why: str) -> T.SqlTemplate:
        return T.SqlTemplate((T.Hole(value, why),))

    def comment(self, value: Union[E.Expr, Binding], at: Optional[StmtKey]) -> Optional[T.SqlTemplate]:
        """The part for a *value* the reader does not read, met at *at*, where it can only be an SQL comment
        (:attr:`Hooks.only_comment`); None where that is not shown."""
        rests = self.hooks.only_comment(value) if at is not None else None
        return None if rests is None or at is None else T.SqlTemplate((T.Literal(T.COMMENT, at, comment=rests),))

    def _along(self, at: StmtKey, name: str) -> Optional[list]:
        """values_along's writes of the local *name* at *at* (no arm), or None where the view's scope stop says it
        cannot place them -- a lambda or a comprehension of the statement binds or defers the name, a nested scope
        rebinds it by nonlocal (step 5a-3; R620: a reader keeping Binding writes checks the stop first)."""
        reached = self.view.values_along((), at, local=name).get(name, [])  # type: ignore[attr-defined]
        return None if any(one.stop == SCOPE_NOT_READ for one in reached) else reached

    def carriers(self, stmt: StmtKey) -> tuple[StmtKey, ...]:
        """*stmt* where it is a statement of the run's own function (today's Build.via), else none."""
        return (stmt,) if self.view.function_of(stmt) == self.hooks.run else ()  # type: ignore[attr-defined]

    # --- reading an expression ---

    def text(self, node: E.Expr, depth: int, params: dict) -> T.SqlTemplate:
        if isinstance(node, E.Constant):
            if isinstance(node.value, str):
                return self.literal(node.value, node.span)
            if node.type in ("int", "float", "bool", "none"):
                return self.literal(str(node.value), node.span)
            return self.hole(node, "a constant that is no text")
        if isinstance(node, E.Template):
            return self.fstring(node, depth, params)
        if isinstance(node, E.BinOp) and node.op == "Add" and (self.numeric(node.left, params)
                                                               or self.numeric(node.right, params)):
            # a number added: arithmetic, not text -- its sum where both are numbers written, else a value read at run
            # time (today's sqleval adds numbers; `rownum<={nRanges + 1}` is "rownum<=9", never "...{}1"; and
            # `n - m + margin`, margin bound to numbers, is one value, never "{}200000": str + int raises)
            left, right = self.number(node.left, depth, params), self.number(node.right, depth, params)
            if left is not None and right is not None:
                return self.literal(str(left + right), node.span)  # today's lit of the value, at the statement
            return self.hole(node, "an arithmetic value")
        if isinstance(node, E.BinOp) and node.op == "Add":
            return T.joined(self.text(node.left, depth, params), self.text(node.right, depth, params))
        if isinstance(node, E.BinOp) and node.op == "Mod":
            return self.percent(node, depth, params)
        if isinstance(node, E.Name):
            return self.name(node, depth, params)
        if isinstance(node, E.Call):
            return self.call(node, depth, params)
        if isinstance(node, E.Subscript) and isinstance(node.index, E.Slice):
            return self.sliced(node, depth, params)
        if isinstance(node, E.Subscript):
            return self.looked_up(node, depth, params)
        if isinstance(node, E.IfExp):
            # two values, Set members (design 3.2): one per chain, the chain's tests reading its test as the value
            # taken says (today decides the test where it can, else reads both)
            key = ("if-expression", node.span if node.span is not None else id(node), node.test.span, depth, id(params))
            return self.text(self.choose(key, (node.body, node.orelse)), depth, params)
        if isinstance(node, E.Attribute):
            return self.comment(node, self.statement(node.span)) or self.hole(node, "an attribute")
        return self.hole(node, f"an expression not modeled: {type(node).__name__}")

    def fstring(self, node: E.Template, depth: int, params: dict) -> T.SqlTemplate:
        found: list[T.SqlTemplate] = []
        for part in node.parts:
            if isinstance(part, E.Literal):
                found.append(self.literal(part.text, node.span))
            elif part.value is None or part.spec is not None or part.conversion is not None:
                found.append(self.hole(part.value, "a formatted value"))
            else:
                found.append(self.text(part.value, depth, params))
        return T.joined(*found)

    def name(self, node: E.Name, depth: int, params: dict) -> T.SqlTemplate:
        if node.id in params:  # a callee's parameter: what the call hands it, read in the caller
            caller_node, caller_params = params[node.id]
            return self.text(caller_node, depth, caller_params)
        bindings = list(node.bindings)
        if len(bindings) > 1:
            read_at = self.statement(node.span)
            bindings = self.last_writes(bindings, read_at) if read_at is not None else bindings
        read_at = self.statement(node.span) if node.span is not None else None
        if len(bindings) > 1 or (bindings and read_at is not None and self.read_after_its_loop(bindings[0], read_at)):
            if node.span is None or read_at is None:
                raise Several(node.id, "two writes reach the read")
            # several chains: one per write (b1b), each run reading one; a loop's passes counted, a known loop
            # unrolled, a loop that only appends read as a repeat part (3.3)
            return self.chosen_write(("read", node.id, node.span), read_at, bindings, depth, params)
        if not bindings:
            # a name the run's function does not bind: the reader's (an IN list imported from elsewhere), else a hole
            known = self.hooks.known_name(node) if depth == 0 else None
            if known is not None:
                return known
            return self.comment(node, read_at) or self.hole(node, "a name no local binding reaches")
        if read_at is not None:
            self.reads.append((node.id, read_at, bindings[0], id(params), self.pass_now(), len(self.taken)))
        return self.bound(bindings[0], depth, params)

    def numeric(self, node: E.Expr, params: Optional[dict] = None) -> bool:
        """Whether *node* is a number, by its own shape: a number written, arithmetic text has no meaning for (``-``,
        ``/``, ``//``, ``**``; a sign), a name mypy types int / float, a name every binding of which binds a number
        written -- read without a choice, so a ``+`` with it is a sum, not text (str + int raises) -- or a parameter
        read only through its own binding that the context (*params*) hands a number (a default the call omits
        included: R2, h_callee_number)."""
        if _numeric(node):
            return True
        if isinstance(node, E.BinOp) and node.op in ("Sub", "Div", "FloorDiv", "Pow"):
            return True
        if isinstance(node, E.UnaryOp) and node.op in ("USub", "UAdd"):
            return self.numeric(node.operand, params)
        if not isinstance(node, E.Name):
            return False
        types = self.hooks.name_types(node.span) if node.span is not None else None
        if types and set(types) <= {"builtins.int", "builtins.float"}:
            return True
        bindings = list(node.bindings)
        if not bindings:
            return False
        value_of = self.view.value_of  # type: ignore[attr-defined]
        only_handed = all(getattr(value_of(one), "kind", None) == "parameter" for one in bindings)
        if params and node.id in params and only_handed:
            handed, its = params[node.id]
            return self.numeric(handed, its)
        for binding in bindings:
            value = self.view.value_of(binding)  # type: ignore[attr-defined]
            got = self.view.constant_value(value) if isinstance(value, Span) else None  # type: ignore[attr-defined]
            if not isinstance(got, (int, float)) or isinstance(got, bool):
                return False
        return True

    def number(self, node: E.Expr, depth: int, params: dict) -> Optional[Union[int, float]]:
        """The number *node* holds on this chain: a number written, or a name whose write (the one this chain reads
        there, chosen as :meth:`name` chooses it) binds a number written; else None."""
        if _numeric(node):
            return node.value  # type: ignore[union-attr,return-value]
        if not isinstance(node, E.Name):
            return None
        if node.id in params:
            caller_node, caller_params = params[node.id]
            return self.number(caller_node, depth, caller_params)
        bindings = list(node.bindings)
        if len(bindings) > 1:
            read_at = self.statement(node.span)
            bindings = self.last_writes(bindings, read_at) if read_at is not None else bindings
        if len(bindings) > 1:
            if node.span is None:
                return None
            bindings = [self.choose(("read", node.id, node.span, depth, id(params)), bindings)]  # type: ignore[list-item]
        if not bindings:
            return None
        value = self.view.value_of(bindings[0])  # type: ignore[attr-defined]
        if not isinstance(value, Span):
            return None
        got = self.view.constant_value(value)  # type: ignore[attr-defined]
        return got if isinstance(got, (int, float)) and not isinstance(got, bool) else None

    def last_writes(self, writes: Sequence[Binding], at: StmtKey) -> list[Binding]:
        """Of the writes reaching *at*, those some way leaves last.  Reaching keeps a value a ``+=`` re-reads (the
        ``+=`` adds to it), so a write every way from which to *at* passes a ``+=`` of the name among *writes* is
        part of that ``+=``'s value -- one chain with it, not a chain of its own."""
        added = [one for one in writes if self.augmented(one)]
        if not added:
            return list(writes)
        out = []
        for one in writes:
            if not isinstance(self.view._binder(one.stmt), ast.stmt):  # type: ignore[attr-defined]
                out.append(one)  # a `:=` or an except's name: no statement's ways start at it, so it is kept
                continue
            through = [other.stmt for other in added if other != one]
            start = None if self.parameter(one) else one.stmt
            if not through or not self.view.must_pass(through, at, start=start):  # type: ignore[attr-defined]
                out.append(one)
        return out

    def augmented(self, binding: Binding) -> bool:
        value = self.view.value_of(binding)  # type: ignore[attr-defined]
        return not isinstance(value, Span) and value.kind == "augmented"

    def parameter(self, binding: Binding) -> bool:
        value = self.view.value_of(binding)  # type: ignore[attr-defined]
        return not isinstance(value, Span) and value.kind == "parameter"

    def bound(self, binding, depth: int, params: dict) -> T.SqlTemplate:
        key = (binding, depth, tuple(sorted(self.passes.items())))
        if key in self.seen:
            return self.hole(None, "a binding met again on its own chain")
        self.seen.add(key)
        self.visited.append((binding, id(params), len(self.taken), self.pass_now()))
        try:
            value = self.view.value_of(binding)  # type: ignore[attr-defined]
            stmt = binding.stmt
            if isinstance(self.view._binder(stmt), ast.NamedExpr):  # type: ignore[attr-defined]
                # a `:=` binds inside a statement, in a test's part or a loop's test: no statement's run stands for it
                return self.hole(None, "a name bound inside an expression")
            if isinstance(value, Span):
                got = self.text(self.view.expr_of(value), depth, params)  # type: ignore[attr-defined]
                return self.carry(got, stmt, binding.name)
            if value.kind == "augmented" and value.value is not None:
                # the `+=` puts only what it appends into the name: the earlier value keeps its own carriers (today's
                # sqleval: str_concat keeps the earlier runs' ways; way_of's "writes the piece and puts it at once")
                earlier = self.earlier(binding, depth, params)
                operand = self.text(self.view.expr_of(value.value), depth, params)  # type: ignore[attr-defined]
                if _bare_hole(operand) and self.carriers(stmt):
                    # the whole fragment the run's own `+=` appends is a value read at run time: today's
                    # sql._fragments_out cuts it (class (a) of today's); kept, its reason saying so
                    hole = operand.parts[0]
                    assert isinstance(hole, T.Hole)
                    operand = T.SqlTemplate((T.Hole(hole.value, FRAGMENT, hole.via, hole.made),))
                return T.joined(earlier, self.carry(operand, stmt, binding.name))
            if value.kind == "loop-target":
                loop = self.view._stmt(stmt)  # type: ignore[attr-defined]
                items = self.known_items(loop)
                if items is None or value.steps is None:  # None: a starred target, its place not an index
                    return self.hole(None, "a loop's item")  # a value read at run time
                if id(loop) not in self.targets:  # one pass per item: this chain reads one (the same at every read)
                    self.targets[id(loop)] = self.choose(("item", id(loop), depth, id(params)), items)
                item = self.targets[id(loop)]
                for step in value.steps:  # an unpacked target: its place in the item, a display's element
                    if not (isinstance(item, E.Container) and item.kind in ("list", "tuple") and step < len(item.elts)
                            and not any(isinstance(one, E.Other) and one.ast_type == "Starred" for one in item.elts[: step + 1])):  # fmt: skip
                        return self.hole(None, "an unpacked item not read")
                    item = item.elts[step]
                if isinstance(item, E.Constant) and _builtin_constant(item):
                    self.took[("item", binding, id(params))] = (item.value, len(self.taken))
                # the item is where the display wrote it; the for statement carries nothing (today's way)
                return T.carried(self.text(item, depth, params), None, binding.name)
            if value.kind == "parameter" and (tag := self.comment(binding, stmt)) is not None:
                return self.carry(tag, stmt, binding.name)
            if value.kind == "parameter" and depth == 0:
                default = next((one.default for one in self.view.params_of(self.hooks.run)  # type: ignore[attr-defined]
                                if one.name == binding.name), None)  # fmt: skip
                constant = self.view.constant_value(default) if default is not None else UNSET  # type: ignore[attr-defined]
                if isinstance(constant, str):
                    # a str default (today's make_choice): the default, which a caller leaving the argument out runs,
                    # or what a caller hands, a hole (below); one per chain, its tests reading the default taken
                    if self.choose(("default", binding.name, None, depth, id(params)), (True, False)):
                        self.defaults[binding.name] = constant
                        got = self.text(self.view.expr_of(default), depth, params)  # type: ignore[attr-defined]
                        return self.carry(got, stmt, binding.name)
            if value.kind == "unpacked":
                known = self.hooks.known_unpacked(binding)  # the IN-list helper's placeholders, unpacked
                if known is not None:
                    return self.carry(known, stmt, binding.name)
            return self.hole(None, f"a binding with no value said: {value.kind}")
        finally:
            self.seen.discard(key)

    def earlier(self, binding, depth: int, params: dict) -> T.SqlTemplate:
        """What the name held where the ``+=`` at *binding* reads it: one write reaching that statement -- in a loop
        the ``+=`` itself among them, as the pass before (3.3)."""
        reached = self._along(binding.stmt, binding.name)
        if reached is None:
            return self.hole(None, SCOPE_HOLE)
        writes = self.last_writes(list(dict.fromkeys(one.write for one in reached)), binding.stmt)
        if not writes:
            return self.hole(None, "a += with nothing before it")
        return self.chosen_write(("augmented", binding.name, binding.stmt), binding.stmt, writes, depth, params)

    def chosen_write(self, key: tuple, at: StmtKey, writes: Sequence[Binding], depth: int, params: dict) -> T.SqlTemplate:
        """One of *writes* (each reaching the read at *at*) read as this chain's (3.3 with 3.2): a write a loop holding
        *at* makes at or after it comes from the pass before, UNKNOWN_PASSES passes at most; a write before a loop
        that holds another of *writes* but not *at*, every way from which to *at* passes the loop, is the loop at zero
        passes (never drawn, listed apart)."""
        loop = self.loop_of(at)
        name = writes[0].name
        if self.pass_of is not None and loop is not None and self.pass_of == (id(loop), name):
            # one pass read for a repeat part: a write from before the loop or from the pass before is its start
            same: list = [one for one in writes if self.within(loop, one.stmt) and _before(one.stmt, at)]
            if len(same) < len(writes):
                same.append(None)  # a write from before the loop or the pass before: the pass's start, empty
            picked = same[0] if len(same) == 1 else self.choose((*key, depth, id(params), "pass"), same)
            return T.SqlTemplate(()) if picked is None else self.bound(picked, depth, params)
        # a loop that does not hold the read and runs over a known sequence (unrolled) or only appends to the name
        # (a repeat part, 3.3, today's marks) is read whole: what the name held before it, then its passes.  Beside
        # it, each other write reaching the read is a chain of its own; a write before the loop that reaches the read
        # only through the loop at zero passes is none (a known sequence has passes; a repeat part lists them apart)
        whole: dict[int, ast.AST] = {}
        for one in writes:
            inner = self.loop_of(one.stmt)
            if inner is not None and not self.within(inner, at) and (
                    self.known_items(inner) is not None or name in self.grown_names(inner)):  # fmt: skip
                whole.setdefault(id(inner), inner)
        if any(self.known_items(one) is not None and not self.adds_up(name, one) for one in whole.values()):
            return self.hole(None, "a loop over known items that does more than add to the name")
        if whole:
            rest = [one for one in writes if not any(self.within(inner, one.stmt) for inner in whole.values())
                    and not self.zero_passes_of(one, at, writes)]  # fmt: skip
            ways: list = [*whole.values(), *rest]
            way = ways[0] if len(ways) == 1 else self.choose((*key, depth, id(params), "whole"), ways)
            if not isinstance(way, Binding):
                return self.after_whole(name, way, depth, params)
            writes = [way]
        options: list[tuple[Any, bool, bool]] = []  # (write, from the pass before, the loop at zero passes)
        for one in writes:
            back = loop is not None and self.within(loop, one.stmt) and not _before(one.stmt, at)
            if back and loop is not None and self.known_items(loop) is not None:
                # the pass before had another item than the one this chain took: its text is not read
                return self.hole(None, "what an earlier pass of a loop over known items left")
            if back and self.passes.get(id(loop), 0) >= UNKNOWN_PASSES - 1:
                # past the passes unrolled (today's any_pass reads UNKNOWN_PASSES): the passes before are one covering
                # repeat part, so a run of more passes still matches (spec v0.43's complete; R297)
                if not any(option[0] is _COVER for option in options):
                    options.append((_COVER, True, False))
                continue
            options.append((one, back, not back and self.zero_passes_of(one, at, writes)))
        if not options:
            return self.hole(None, "a write past the passes read")
        if len(options) == 1:
            write, back, zero = options[0]
        else:
            passes = tuple(sorted(self.passes.items()))
            write, back, zero = self.choose((*key, depth, id(params), passes), options)  # type: ignore[misc]
            self.picks[-1] = (self.picks[-1][0], write, tuple(one[0] for one in options))
        if isinstance(write, Binding):
            self.reads.append((name, at, write, id(params), self.pass_now(), len(self.taken)))
        if zero:
            self.zero_pass = True
        if write is _COVER:
            assert loop is not None
            return self.covering(name, loop, depth, params)
        if not back:
            return self.bound(write, depth, params)
        assert loop is not None
        self.passes[id(loop)] = self.passes.get(id(loop), 0) + 1
        try:
            return self.bound(write, depth, params)
        finally:
            self.passes[id(loop)] -= 1

    def after_whole(self, name: str, loop: ast.AST, depth: int, params: dict) -> T.SqlTemplate:
        """*name* after *loop*, read whole.  A loop met again while it is read, by this reader or by the reader of a
        pass, is a hole, as a binding is (:meth:`bound`): two loops in a third that both add to *name* each start from
        what the other left, round and round."""
        under_way = self.shared.setdefault(_UNDER_WAY, set())
        key = (id(loop), name, depth, self.paths.get(id(params), ()), tuple(sorted(self.passes.items())))
        if key in under_way:
            return self.hole(None, "a loop met again on its own chain")
        under_way.add(key)
        try:
            items = self.known_items(loop)
            return (self.repeated(name, loop, depth, params) if items is None else
                    self.unrolled(name, loop, items, depth, params))  # fmt: skip
        finally:
            under_way.discard(key)

    def may_append_nothing(self, loop: ast.AST, appends: list) -> bool:
        """Whether a pass of *loop* may append nothing: no append among *appends* (nodes) sits in the body itself, or
        the body may leave a pass early (continue / break / return / raise) -- then the text with nothing appended
        is one the loop gives at one pass or more, drawn (today's restart: a pass that appended nothing)."""
        if any(isinstance(node, (ast.Continue, ast.Break, ast.Return, ast.Raise)) for part in loop.body for node in ast.walk(part)):  # type: ignore[attr-defined]
            return True
        own = {id(one) for one in (_statement_node(node) for node in appends) if one is not None}
        return not _always(loop.body, own)  # type: ignore[attr-defined]

    def known_items(self, loop: ast.AST) -> Optional[list]:
        """A for over a list or tuple display of at most MAX_UNROLL constants, or of list / tuple displays of them
        (unpacked by the target): its items as Expr (today unrolls it); else None."""
        if not isinstance(loop, (ast.For, ast.AsyncFor)):
            return None
        display = self.view.expr_of(self.view._span(loop.iter))  # type: ignore[attr-defined]
        if isinstance(display, E.Name) and len(display.bindings) == 1 and not self.mutated(display.bindings[0]):
            value = self.view.value_of(display.bindings[0])  # type: ignore[attr-defined]
            display = self.view.expr_of(value) if isinstance(value, Span) else display  # type: ignore[attr-defined]
        if not isinstance(display, E.Container) or len(display.elts) > MAX_UNROLL or not all(
                _constant_display(one) for one in display.elts):  # fmt: skip
            return None
        return list(display.elts)

    def starts(self, name: str, loop: ast.AST, loop_at: StmtKey) -> Optional[list[Binding]]:
        """The writes of *name* from before *loop* reaching its start (*loop_at*), those some way leaves last: a write
        every way from which passes a ``+=`` of the name among them is part of that ``+=``'s value (last_writes).
        None where the view's scope stop cannot place them (step 5a-3)."""
        reached = self._along(loop_at, name)
        if reached is None:
            return None
        return self.last_writes([one for one in dict.fromkeys(r.write for r in reached) if isinstance(one, Binding)
                                 and not self.within(loop, one.stmt)], loop_at)  # fmt: skip

    def adds_up(self, name: str, loop: ast.AST) -> bool:
        """Whether *name* after *loop*, a for over a known sequence, is what it held before the loop and then what each
        pass adds, once (:meth:`unrolled`): the body binds it by ``+=`` alone, and the loop is not come to again
        holding what an earlier run of it left there -- an enclosing loop's pass binds the name anew on every way
        to it."""
        own = [ref.binding for ref in self.view.bindings_of(self.view._scope_key(self.view._enclosing_scope(loop)))  # type: ignore[attr-defined]
               if ref.binding.name == name and self.within(loop, ref.binding.stmt)]  # fmt: skip
        if not own or not all(self.augmented(one) for one in own):
            return False
        loop_at = self.view._span(loop)  # type: ignore[attr-defined]
        outer = self._outer_loop(loop)
        while outer is not None:
            top = self._along(self.view._span(outer.body[0]), name)  # type: ignore[attr-defined]
            if top is None:
                return False
            if any(one.write in own for one in top):  # the next pass begins with what this loop left
                anew = [ref.binding.stmt for ref in self.view.bindings_of(self.view._scope_key(self.view._enclosing_scope(loop)))  # type: ignore[attr-defined]
                        if ref.binding.name == name and self.within(outer, ref.binding.stmt)
                        and not self.augmented(ref.binding) and isinstance(self.view._binder(ref.binding.stmt), ast.stmt)]  # type: ignore[attr-defined]  # fmt: skip
                if not anew or not self.view.must_pass(anew, loop_at, region=self.view._span(outer)):  # type: ignore[attr-defined]
                    return False
            outer = self._outer_loop(outer)
        return True

    def pass_premises(self, loop: ast.AST) -> tuple[dict, dict]:
        """Spec 7.4 v0.43.2's pass-position premise (R1 / R3): for each name a test in *loop*'s body reads and the
        body rebinds or fills, its value at the first pass and at a later one -- name -> ("const", value) or
        ("empty", bool) -- where every way agrees; a name with no premise stays unknown in a pass (R2's rule).
        First: every way into the loop's head from outside it, an outer loop's back edge included (R330 1).  Later:
        every way from the pass's start to the back edge, each continue and a handler that falls through included
        (R330 2).  Read once per renderings call."""
        key = ("premises", id(loop))
        if key in self.shared:
            return self.shared[key]  # type: ignore[no-any-return]
        tested = {node.id for test in _tests_in(loop.body) for node in ast.walk(test)  # type: ignore[attr-defined]
                  if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}  # fmt: skip
        first: dict = {}
        later: dict = {}
        for name in sorted(tested):
            writes = _writes_of(loop.body, name)  # type: ignore[attr-defined]
            if writes is None or not any(writes.values()):
                continue  # not rebound or filled in the loop (or bound in a way not read): nothing to premise
            at_first = self._first_value(loop, name)
            if (writes["fill"] or at_first is not None and at_first[0] == "empty") and not _grown_only(
                    loop.body, name):  # type: ignore[attr-defined]  # fmt: skip
                continue  # a container the body may change past the fills read (a call takes it): no premise
            at_later = self._later_value(loop, name, writes, at_first)
            if at_first is not None:
                first[name] = at_first
            if at_later is not None:
                later[name] = at_later
        self.shared[key] = (first, later)
        return first, later

    def _first_value(self, loop: ast.AST, name: str) -> Optional[tuple]:
        """*name*'s value at *loop*'s first pass, every way into its head from outside agreeing; None where not known.
        Inside an enclosing loop a write in this loop reaches its head again through the outer back edge, so only a
        constant written just before the loop, in its block, is read there (R330 1, h_nested_accum)."""
        if self._outer_loop(loop) is not None:
            block = _block_of(loop)
            index = next((i for i, one in enumerate(block) if one is loop), 0)
            before = block[index - 1] if index else None
            if (isinstance(before, ast.Assign) and len(before.targets) == 1 and isinstance(before.targets[0], ast.Name)
                    and before.targets[0].id == name):  # fmt: skip
                return _display_value(before.value)
            return None
        loop_at = self.view._span(loop)  # type: ignore[attr-defined]
        reached = self.view.values_along((), loop_at, local=name).get(name, [])  # type: ignore[attr-defined]
        values = []
        for write in dict.fromkeys(one.write for one in reached):
            if not isinstance(write, Binding) or self.within(loop, write.stmt):
                if isinstance(write, Binding) and self.within(loop, write.stmt):
                    continue  # this loop's own back edge: not the first pass
                return None
            node = self.view._binder(write.stmt)  # type: ignore[attr-defined]
            if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
                return None
            value = _display_value(node.value)
            if value is None or (value[0] == "empty" and self._changed_outside(write, loop)):
                return None
            values.append(value)
        if not values or any(one != values[0] for one in values):
            return None
        return values[0]

    def _changed_outside(self, binding: Binding, loop: ast.AST) -> bool:
        """Whether a container *binding* writes may be changed in place before *loop*'s first pass: a use of it
        outside the loop's body and before it (its header included) that may change it (_may_change)."""
        first = loop.body[0]  # type: ignore[attr-defined]
        for span in self.view.uses_of(binding):  # type: ignore[attr-defined]
            node = self.view._expr(span)  # type: ignore[attr-defined]
            after = (node.lineno, node.col_offset) >= (first.lineno, first.col_offset)
            if after or _within(node, loop.body):  # type: ignore[attr-defined]
                continue  # in a pass, or after the loop: not on a way to its head
            if _may_change(node):
                return True
        return False

    def _later_value(self, loop: ast.AST, name: str, writes: dict, first: Optional[tuple]) -> Optional[tuple]:
        """*name*'s value at a later pass: the same constant every way to the back edge assigns, or non-empty where
        every way appends a text known non-empty / fills the container, or where the first pass found it non-empty
        and the loop only appends to it or fills it (it only grows).  None where not known."""
        body = loop.body  # type: ignore[attr-defined]
        assigns, appends, fills = writes["assign"], writes["append"], writes["fill"]
        if assigns and (appends or fills):
            return None
        if assigns:
            values = [_display_value(one.value) for one in assigns]
            if any(one is None or one[0] != "const" for one in values) or any(one != values[0] for one in values):
                return None
            return values[0] if _every_pass(body, {id(one) for one in assigns}) else None
        grows = appends or fills
        if first is not None and (first == ("empty", False) or first[0] == "const" and first[1] not in ("", None)):
            return ("empty", False)
        sure = {id(one) for one in appends if _appends_text(one.value)} | {id(one) for one in fills}
        return ("empty", False) if grows and sure and _every_pass(body, sure) else None

    def unrolled(self, name: str, loop: ast.AST, items: list, depth: int, params: dict) -> T.SqlTemplate:
        """*name* after a for over a known sequence: what it held where the loop starts, then each pass in order, the
        target read as that pass's item (today unrolls it; one text per way through each pass, chosen per pass)."""
        loop_at = self.view._span(loop)  # type: ignore[attr-defined]
        before = self.starts(name, loop, loop_at)
        if before is None:
            return self.hole(None, SCOPE_HOLE)
        out = [self.chosen_write(("loop start", name, loop_at), loop_at, before, depth, params) if before else
               self.hole(None, "a name a loop appends to with nothing before it")]  # fmt: skip
        first = self.view._span(loop.body[0])  # type: ignore[attr-defined]
        again = self._along(first, name)
        if again is None:
            return self.hole(None, SCOPE_HOLE)
        enders = self.last_writes([one for one in dict.fromkeys(r.write for r in again) if isinstance(one, Binding)
                                   and self.within(loop, one.stmt)], first)  # fmt: skip
        appends = [node for node in ast.walk(loop) if isinstance(node, ast.AugAssign)
                   and isinstance(node.target, ast.Name) and node.target.id == name]  # fmt: skip
        empty = self.may_append_nothing(loop, appends)
        at_first, at_later = self.pass_premises(loop)
        for index, item in enumerate(items):
            texts: dict[str, T.SqlTemplate] = {}
            premise = at_first if index == 0 else at_later  # R3: the first item is the first pass, the rest later ones
            for ender in enders:
                for one in _passes(self, ender, (id(loop), name), depth, params, {id(loop): item}, loop, premise):
                    texts.setdefault(T.reading(one).text, one)
            if empty and texts:
                texts.setdefault("", T.SqlTemplate(()))  # a way through the pass that appends nothing (3.3)
            if not texts:
                continue
            options = list(texts.values())
            out.append(options[0] if len(options) == 1 else self.choose(("pass", id(loop), index, depth, id(params)), options))
        return T.joined(*out)

    def grown_names(self, loop: ast.AST) -> frozenset:
        """The names *loop*'s body only appends to -- ``name += ...`` -- and reads nowhere else (nor a ``while``'s
        test): today's sqleval.grown_names, read on the source (its text-name slice is the reader's: a name read for
        the text)."""
        held = getattr(loop, "_grown_names", None)
        if held is not None:
            return held  # type: ignore[no-any-return]
        parts = [*loop.body, loop.test] if isinstance(loop, ast.While) else [*loop.body, loop.target]  # type: ignore[attr-defined]
        appended: set[str] = set()
        allowed: set[int] = set()
        for part in parts:
            for node in ast.walk(part):
                if isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Add) and isinstance(node.target, ast.Name):
                    appended.add(node.target.id)
                    allowed.add(id(node.target))
        used: set[str] = set()
        for part in parts:
            for node in ast.walk(part):
                if isinstance(node, ast.Name) and id(node) not in allowed:
                    used.add(node.id)
                elif isinstance(node, (ast.Global, ast.Nonlocal)):
                    used.update(node.names)
        found = frozenset(appended - used)
        loop._grown_names = found  # type: ignore[attr-defined]
        return found

    def covering(self, name: str, loop: ast.AST, depth: int, params: dict) -> T.SqlTemplate:
        """The passes before the ones unrolled, as one part (R297, 3.3 with v0.43's complete): what *name* held where
        the loop starts, then a repeat part holding every text one pass may append, its tests unread -- an empty pass
        among them where a pass may append nothing, so no interleaving of passes escapes it."""
        self.noted.append(COVERED)
        loop_at = self.view._span(loop)  # type: ignore[attr-defined]
        before = self.starts(name, loop, loop_at)
        if before is None:
            return self.hole(None, SCOPE_HOLE)
        start = (self.chosen_write(("cover start", name, loop_at), loop_at, before, depth, params) if before else
                 self.hole(None, "a name a loop appends to with nothing before it"))  # fmt: skip
        first = self.view._span(loop.body[0])  # type: ignore[attr-defined]
        again = self._along(first, name)
        if again is None:
            return self.hole(None, SCOPE_HOLE)
        enders = self.last_writes([one for one in dict.fromkeys(r.write for r in again) if isinstance(one, Binding)
                                   and self.within(loop, one.stmt)], first)  # fmt: skip
        appends = [node for node in ast.walk(loop) if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name)
                   and node.target.id == name]  # fmt: skip
        empty_pass = self.may_append_nothing(loop, appends)
        # the cover's passes are the loop's first ones: its first pass read with the first-pass premise, the others
        # with the later-pass one (spec 7.4 v0.43.2: the covering Template reads what the premise decides)
        at_first, at_later = self.pass_premises(loop)
        kept = self._pass_alternatives(enders, loop, name, depth, params, at_later, cover=True, empty_pass=empty_pass)
        firsts = (self._pass_alternatives(enders, loop, name, depth, params, at_first, cover=True,
                                          empty_pass=empty_pass) if at_first != at_later else kept)  # fmt: skip
        repeat = T.Repeat(kept, via=self.carriers(loop_at), holder=name, first=_first_of(firsts, kept))
        return T.joined(start, T.SqlTemplate((repeat,)))

    def repeated(self, name: str, loop: ast.AST, depth: int, params: dict) -> T.SqlTemplate:
        """*name* after *loop*, which only appends to it: what it held where the loop starts, then one Repeat whose
        alternatives are the texts one pass may append (each read from an empty start, every way through the body,
        at most MAX_TEMPLATES; past it, none -- any text)."""
        loop_at = self.view._span(loop)  # type: ignore[attr-defined]
        before = self.starts(name, loop, loop_at)
        if before is None:
            return self.hole(None, SCOPE_HOLE)
        if not before:
            start = self.hole(None, "a name a loop appends to with nothing before it")
        else:
            start = self.chosen_write(("loop start", name, loop_at), loop_at, before, depth, params)
        if isinstance(loop, ast.While) and not self.choose(("while passes", id(loop), depth, id(params)), (True, False)):
            return start  # a while's test false from the start: no pass (drawn, as today's)
        appends = [node for node in ast.walk(loop) if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name)
                   and node.target.id == name]  # fmt: skip
        empty = self.may_append_nothing(loop, appends)
        if empty and not self.choose(("appends", id(loop), depth, id(params)), (True, False)):
            return start  # passes that each appended nothing: the start alone (drawn)
        self.used_repeat = isinstance(loop, (ast.For, ast.AsyncFor))
        if self.zero_mode and self.used_repeat:
            self.zero_pass = True
            return start  # a for at zero passes: listed apart, never drawn
        # a pass ends with the writes that reach the body's first statement again, by the back edge
        first = self.view._span(loop.body[0])  # type: ignore[attr-defined]
        again = self._along(first, name)
        if again is None:
            return self.hole(None, SCOPE_HOLE)
        enders = [one for one in dict.fromkeys(r.write for r in again) if isinstance(one, Binding)
                  and self.within(loop, one.stmt)]  # fmt: skip
        enders = self.last_writes(enders, first)  # a += another always follows ends no pass
        at_first, at_later = self.pass_premises(loop)
        kept = self._pass_alternatives(enders, loop, name, depth, params, at_later)
        # the first pass may append nothing and a later one the later passes' text (`AND x` after an empty first
        # pass): `first` holds the empty text then (an empty later pass adds nothing to the string)
        firsts = (self._pass_alternatives(enders, loop, name, depth, params, at_first, empty_pass=empty)
                  if at_first != at_later else kept)  # fmt: skip
        # the passes' part is one value the loop wrote (today's HoleAt at the loop): the loop statement carries it
        carriers = self.carriers(loop_at)
        repeat = T.Repeat(kept, via=carriers, holder=name, first=_first_of(firsts, kept))
        return T.joined(start, T.SqlTemplate((repeat,)))  # held by the name

    def _pass_alternatives(self, enders: list, loop: ast.AST, name: str, depth: int, params: dict, premise: dict,
                           cover: bool = False, empty_pass: bool = False) -> tuple:
        """The texts one pass of *loop* may append to *name*, read under a pass position's *premise* (spec 7.4
        v0.43.2): each pass way ending at one of *enders*, every way not ruled out (R2 / R1) -- the cover's (*cover*)
        keeping a way's empty text, and an empty pass where *empty_pass*; past MAX_TEMPLATES, none -- any text."""
        alternatives: dict[str, tuple] = {}
        for ender in enders:
            for one in _passes(self, ender, (id(loop), name), depth, params, loop=loop, premise=premise):
                text = T.reading(one).text
                if (text or cover) and text not in alternatives:
                    alternatives[text] = one.parts
            if len(alternatives) > MAX_TEMPLATES:
                break
        if empty_pass:
            alternatives.setdefault("", ())  # an empty pass
        return () if len(alternatives) > MAX_TEMPLATES or not alternatives else tuple(alternatives.values())

    def read_after_its_loop(self, binding: Binding, at: StmtKey) -> bool:
        """Whether *binding* is written in a loop that does not hold the read at *at*."""
        loop = self.loop_of(binding.stmt)
        return loop is not None and not self.within(loop, at)

    def loop_of(self, stmt: StmtKey) -> Optional[ast.AST]:
        """The innermost for / while of *stmt*'s function whose body holds *stmt*, a statement or what binds a name (a
        ``:=``, an ``except``'s handler)."""
        node = self.view._binder(stmt)  # type: ignore[attr-defined]
        child, current = node, getattr(node, "parent", None)
        while current is not None and not isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda,
                                                                ast.Module, ast.ClassDef)):  # fmt: skip
            if isinstance(current, (ast.For, ast.AsyncFor, ast.While)) and child in current.body:
                return current
            child, current = current, getattr(current, "parent", None)
        return None

    def within(self, loop: ast.AST, stmt: StmtKey) -> bool:
        return _within(self.view._binder(stmt), loop.body)  # type: ignore[attr-defined]

    def zero_passes_of(self, write: Binding, at: StmtKey, writes: Sequence[Binding]) -> bool:
        """Whether reading *write* at *at* is a loop at zero passes: another of *writes* sits in a loop that holds
        neither *write* nor *at*, and every way from *write* to *at* passes that loop's statement."""
        for other in writes:
            if other == write:
                continue
            loop = self.loop_of(other.stmt)
            while loop is not None:
                if not self.within(loop, at) and not self.within(loop, write.stmt):
                    # a for over a sequence not known runs a pass at least (today's UNKNOWN_EMPTY False); a while
                    # follows its test, false from the start included
                    return isinstance(loop, (ast.For, ast.AsyncFor)) and self._on_every_way(loop, write.stmt, at)
                loop = self._outer_loop(loop)
        return False

    def _on_every_way(self, loop: ast.AST, start: StmtKey, at: StmtKey) -> bool:
        """Whether every way from *start* to *at* passes *loop*'s statement, read by structure (FlowView's must_pass
        counts a for as passed only where its target is bound): *start* before the loop, *at* after it, and every
        block holding the loop holds *at* too (no branch, try or with skips it)."""
        loop_at = self.view._span(loop)  # type: ignore[attr-defined]
        if not (_before(start, loop_at) and _before(loop_at, at)):
            return False
        read = self.view._stmt(at)  # type: ignore[attr-defined]
        child, current = loop, getattr(loop, "parent", None)
        while current is not None and not isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda,
                                                                ast.Module, ast.ClassDef)):  # fmt: skip
            for block in ("body", "orelse", "finalbody", "handlers"):
                part = getattr(current, block, None)
                if isinstance(part, list) and any(one is child for one in part):
                    if not _within(read, part):
                        return False
            child, current = current, getattr(current, "parent", None)
        return True

    def _outer_loop(self, loop: ast.AST) -> Optional[ast.AST]:
        child, current = loop, getattr(loop, "parent", None)
        while current is not None and not isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda,
                                                                ast.Module, ast.ClassDef)):  # fmt: skip
            if isinstance(current, (ast.For, ast.AsyncFor, ast.While)) and child in current.body:
                return current
            child, current = current, getattr(current, "parent", None)
        return None

    def in_loop(self, stmt: StmtKey) -> bool:
        """Whether *stmt* sits in a for / while body of its own function."""
        node = self.view._stmt(stmt)  # type: ignore[attr-defined]
        current = getattr(node, "parent", None)
        while current is not None and not isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda,
                                                                ast.Module, ast.ClassDef)):  # fmt: skip
            if isinstance(current, (ast.For, ast.AsyncFor, ast.While)) and node is not getattr(current, "iter", None):
                return True
            current = getattr(current, "parent", None)
        return False

    def carry(self, got: T.SqlTemplate, stmt: StmtKey, name: Optional[str] = None) -> T.SqlTemplate:
        if _bare_hole(got) and not got.parts[0].made:  # type: ignore[union-attr]
            # a value not known at all: it enters the text where it is read (today's way starts there), so the
            # bindings it came through carry nothing
            hole = got.parts[0]
            assert isinstance(hole, T.Hole)
            return T.SqlTemplate((T.Hole(hole.value, hole.why),))
        carriers = self.carriers(stmt)
        return T.carried(got, carriers[0] if carriers else None, name)

    def call(self, node: E.Call, depth: int, params: dict) -> T.SqlTemplate:
        known = self.hooks.known_call(node)
        if known is not None:
            return known
        func = node.func
        if (isinstance(func, E.Attribute) and func.attr == "sub" and isinstance(func.value, E.Name)
                and func.value.id == "re" and len(node.args) == 3 and not node.keywords):  # fmt: skip
            return self.substituted(node, depth, params)
        if isinstance(func, E.Attribute):
            method = func.attr
            if method in _STR_METHODS and not node.keywords:
                return self.str_method(node, method, depth, params)
            if method == "join" and len(node.args) == 1 and not node.keywords:
                return self.joined_items(func.value, node.args[0], node, depth, params)
            if method == "format" and all(one.arg is not None for one in node.keywords):
                named = {one.arg: one.value for one in node.keywords if one.arg is not None}
                return self.formatted(func.value, node.args, depth, params, named)
        return self.returned(node, depth, params)

    def str_method(self, node: E.Call, method: str, depth: int, params: dict) -> T.SqlTemplate:
        """A str method today's sqleval runs on a text (its ``method``), over the text written with each hole as
        ``{}``: case changed part by part; strip / removeprefix / removesuffix a slice keeping each part's place;
        ``replace`` the slices between the old text's matches joined by the new text, which keeps its own place.
        Arguments must be texts with no hole; a slice through a hole is not read (a hole)."""
        assert isinstance(node.func, E.Attribute)
        plain: list[str] = []
        argument_texts: list[T.SqlTemplate] = []
        for index, arg in enumerate(node.args):
            got_arg = self.text(arg, depth, params)
            if method != "replace" or index != 1:
                got_arg = _uncommented(got_arg)  # a text looked for or cut by: not known
            if not all(isinstance(part, T.Literal) for part in got_arg.parts):
                return self.hole(node, "a str method with an argument not known")
            written = "".join(part.text for part in got_arg.parts)  # type: ignore[union-attr]
            if T.HOLE in written:
                return self.hole(node, "a str method with an argument not known")
            plain.append(written)
            argument_texts.append(got_arg)
        got = self.text(node.func.value, depth, params)
        if not (method in ("upper", "lower", "strip", "lstrip", "rstrip") and not plain
                or method == "replace" and not any(one in text for text in plain for one in ("*", "/", T.COMMENT))):  # fmt: skip
            got = _uncommented(got)  # the change may take the ends off a comment not read
        if any(isinstance(part, T.Repeat) for part in got.parts):
            return self.hole(node, "a str method over a repeat part")
        s = T.reading(got).text
        sliced: Optional[T.SqlTemplate]
        if method in ("upper", "lower") and not plain:
            sliced = _mapped(got, method)
        elif method in ("strip", "lstrip", "rstrip") and len(plain) <= 1:
            out = getattr(s, method)(*plain)
            start = len(s) - len(s.lstrip(*plain)) if method in ("strip", "lstrip") else 0
            sliced = _slice(got, start, start + len(out))
        elif method == "removeprefix" and len(plain) == 1:
            sliced = _slice(got, len(plain[0]), len(s)) if s.startswith(plain[0]) else got
        elif method == "removesuffix" and len(plain) == 1:
            sliced = _slice(got, 0, len(s) - len(plain[0])) if plain[0] and s.endswith(plain[0]) else got
        elif method == "replace" and len(plain) == 2 and plain[0]:
            items: list[T.SqlTemplate] = []
            start = 0
            while True:
                found = s.find(plain[0], start)
                one = _slice(got, start, found if found >= 0 else len(s))
                if one is None:
                    return self.hole(node, "a str method cutting through a hole")
                items.append(one)
                if found < 0:
                    break
                items.append(argument_texts[1])
                start = found + len(plain[0])
            sliced = T.joined(*(one for one in items if one.parts and not _empty(one)))
        else:
            return self.hole(node, "a str method not read")
        return sliced if sliced is not None else self.hole(node, "a str method cutting through a hole")

    def formatted(self, template: E.Expr, args: Sequence[E.Expr], depth: int, params: dict,
                  named: Optional[dict] = None) -> T.SqlTemplate:  # fmt: skip
        """``"...{}...".format(a, b, k=c)`` as today's sqleval reads it: each literal part of the text parsed as a
        format string, the fields numbered across the parts in order; each ``{}`` / ``{n}`` / ``{k}`` its argument's
        text in place, the text between them keeping its part's place (``{{`` / ``}}`` one brace, cut there as today's
        pieces); a field with a spec, a conversion or an index or attribute after its name, a hole there; a field no
        argument fills, or a part that does not parse, the whole a hole.  A hole in the text is a value read at run
        time and takes no field (today's reading, and Python's while the value holds no brace: noted as assumed); a
        repeat part the same (F4), unless its own text holds a brace -- then the whole is a hole."""
        named = named or {}
        written = _uncommented(self.text(template, depth, params))  # a brace in it would take a field
        repeats = [part for part in written.parts if isinstance(part, T.Repeat)]
        if any(_braced(part) for part in repeats):
            return self.hole(template, "a format over a repeat part whose text holds a brace")
        if repeats:
            # spec 7.6 v0.43.2 (F4): a repeat part is read as a hole is -- the fields read in the literal parts only,
            # the part kept whole -- while its value holds no brace (Python's format would read one as a field)
            self.noted.append(ASSUMED + "a format's text holds a repeat part whose value holds no brace")
        if any(isinstance(part, T.Hole) or isinstance(part, T.Literal) and part.comment is not None
               for part in written.parts):  # fmt: skip
            self.noted.append(ASSUMED + "a format's text holds a hole whose value holds no brace")
        pieces: list[T.SqlTemplate] = []
        auto = 0
        for part in written.parts:
            if not isinstance(part, T.Literal):
                pieces.append(T.SqlTemplate((part,)))
                continue
            try:
                parsed = list(_FORMATTER.parse(part.text))
            except ValueError:
                return self.hole(template, "a format whose text does not parse")
            for literal_text, field_name, spec, conversion in parsed:
                if literal_text:
                    pieces.append(T.SqlTemplate((replace(part, text=literal_text),)))
                if field_name is None:
                    continue
                head = re.match(r"[^.\[]*", field_name).group(0)  # type: ignore[union-attr]  # it matches every text
                if head == "":
                    argument: Optional[E.Expr] = args[auto] if auto < len(args) else None
                    auto += 1
                elif head.isdigit():
                    argument = args[int(head)] if int(head) < len(args) else None
                else:
                    argument = named.get(head)
                if argument is None:
                    return self.hole(template, "a format field with no argument")
                if spec or conversion or head != field_name:
                    pieces.append(self.hole(argument, "a format field with a spec, a conversion or an index"))
                    continue
                pieces.append(self.text(argument, depth, params))
        return T.joined(*(one for one in pieces if one.parts and not _empty(one)))

    def joined_items(self, sep: E.Expr, items: E.Expr, node: E.Call, depth: int, params: dict) -> T.SqlTemplate:
        """``sep.join(items)``: over a list or tuple display of str constants -- written there, or the one binding
        of a name -- each item where the display wrote it, each separator at the join's statement; else a hole the
        join made, entered at its statement (today's str_join of items not known)."""
        join_at = self.statement(node.span)
        if isinstance(items, E.Other) and items.ast_type in ("GeneratorExp", "ListComp", "SetComp"):
            # a comprehension's items: the hole the join makes (today's, its iterable not a known sequence; over a known
            # sequence today reads its items -- no run on s / d / j does, left until a case needs it)
            via = self.carriers(join_at) if join_at is not None else ()
            return T.SqlTemplate((T.Hole(node, "a join of a comprehension's items", via, made=True),))
        separator = _uncommented(self.text(sep, depth, params))
        display = items
        if isinstance(display, E.Name) and len(display.bindings) == 1 and display.id not in params:
            value = self.view.value_of(display.bindings[0])  # type: ignore[attr-defined]
            display = self.view.expr_of(value) if isinstance(value, Span) else display  # type: ignore[attr-defined]
        if isinstance(items, E.Name) and len(items.bindings) == 1 and self.mutated(items.bindings[0]):
            listed = self.appended_list(items.bindings[0], separator, depth, params)
            if listed is not None:
                return listed
            via = self.carriers(join_at) if join_at is not None else ()
            return T.SqlTemplate((T.Hole(node, "a join of a list built along paths", via, made=True),))
        if (join_at is not None and len(separator.parts) == 1 and isinstance(separator.parts[0], T.Literal)
                and isinstance(display, E.Container) and display.kind in ("list", "tuple")
                and all(isinstance(one, E.Constant) and isinstance(one.value, str) for one in display.elts)):  # fmt: skip
            items_at = self.statement(display.span)
            if items_at is None:
                return self.hole(node, "a join of items with no place")
            parts: list[T.Part] = []
            for index, one in enumerate(display.elts):
                if index:
                    parts.append(T.Literal(separator.parts[0].text, join_at, self.carriers(join_at)))  # type: ignore[union-attr]
                parts.append(T.Literal(str(one.value), items_at, self.carriers(items_at)))  # type: ignore[union-attr]
            return T.SqlTemplate(tuple(parts))
        via = self.carriers(join_at) if join_at is not None else ()
        return T.SqlTemplate((T.Hole(node, "a join of items not known", via, made=True),))

    def appended_list(self, binding: Binding, separator: T.SqlTemplate, depth: int, params: dict) -> Optional[T.SqlTemplate]:
        """A list written empty and changed only by one-argument appends inside one loop, read by a join: a listed
        repeat part, one pass per item, each pass one of the appended values, joined by the separator (today's
        joined_by); over a known sequence, unrolled item by item.  None where it is not that shape."""
        value = self.view.value_of(binding)  # type: ignore[attr-defined]
        if not isinstance(value, Span) or self.view.constant_value(value) != []:  # type: ignore[attr-defined]
            return None
        if not (len(separator.parts) == 1 and isinstance(separator.parts[0], T.Literal)):
            return None
        calls: list[ast.Call] = []
        for span in self.view.uses_of(binding):  # type: ignore[attr-defined]
            node = self.view._expr(span)  # type: ignore[attr-defined]
            parent = getattr(node, "parent", None)
            call = getattr(parent, "parent", None)
            if isinstance(parent, ast.Attribute) and parent.attr == "append" and isinstance(call, ast.Call) and len(
                    call.args) == 1 and not call.keywords:  # fmt: skip
                calls.append(call)
            elif isinstance(parent, ast.Attribute) or isinstance(parent, ast.Subscript) and isinstance(parent.ctx, ast.Store):
                return None  # another change in place
        if not calls:
            return None
        calls.sort(key=lambda one: (one.lineno, one.col_offset))  # the alternatives in the order the code writes them
        loops = {id(one): one for one in (self.loop_of(self.view.statement_of(self.view._span(call))) for call in calls)}  # type: ignore[attr-defined]
        loop = next(iter(loops.values()), None) if len(loops) == 1 else None
        if loop is None:
            return None
        every = list(calls)  # what a pass may append, by the code's shape (may_append_nothing reads it)
        calls = [call for call in calls if not self.ruled_out_in_pass(call, params, loop)]
        if not calls:
            return T.SqlTemplate(())  # every append ruled out in this context (R2): the list stays empty
        joiner = separator.parts[0].text  # type: ignore[union-attr]
        loop_at = self.view._span(loop)  # type: ignore[attr-defined]
        items = self.known_items(loop)
        arguments = [self.view._span(call.args[0]) for call in calls]  # type: ignore[attr-defined]
        if items is not None:  # unrolled: each pass appends its own (the first append in order the pass reaches)
            out: list[T.SqlTemplate] = []
            for index, item in enumerate(items):
                found = _texts_of(self, arguments, depth, params, {id(loop): item})
                if not found:
                    continue
                if out:
                    out.append(T.SqlTemplate((replace(separator.parts[0]),)))
                out.append(found[0] if len(found) == 1 else self.choose(("item", id(loop), index, depth, id(params)), found))
            return T.joined(*out)
        if self.may_append_nothing(loop, every) and not self.choose(("appends", id(loop), depth, id(params)),
                                                                    (True, False)):  # fmt: skip
            return T.SqlTemplate(())  # passes that each appended nothing: the empty list joined (drawn)
        found = _texts_of(self, arguments, depth, params, {})
        kept = () if len(found) > MAX_TEMPLATES else tuple(one.parts for one in found)
        return T.SqlTemplate((T.Repeat(kept, listed=True, joiner=joiner, via=self.carriers(loop_at)),))

    def ruled_out_in_pass(self, call: ast.AST, params: dict, loop: ast.AST) -> bool:
        """Whether the guards of *call* (an append inside *loop*) cannot hold in this call context, a pass read as
        _pass_cut reads one (R2): the context's def and handed constants, defaults included; every name bound inside
        the loop unknown; three-valued per atom (3.2b)."""
        pruner: Optional[_Pruner] = self.shared.get(_PRUNER)
        if pruner is None or not PRUNE:
            return False
        stmt = self.view.statement_of(self.view._span(call))  # type: ignore[attr-defined]
        context = self.contexts.get(id(params))
        def_, handed = (context[0], context[1]) if context is not None else (self.hooks.run, {})
        in_pass: _Pruner = copy.copy(pruner)
        in_pass.unknown_in = loop
        return in_pass._context_infeasible(self, PRUNE, [(stmt, ())], [], None, handed, def_)

    def mutated(self, binding: Binding) -> bool:
        """Whether a read *binding* reaches is changed in place: the receiver of an append / extend / insert /
        remove / update / setdefault / pop call, or a subscript store's container."""
        for span in self.view.uses_of(binding):  # type: ignore[attr-defined]
            node = self.view._expr(span)  # type: ignore[attr-defined]
            parent = getattr(node, "parent", None)
            if isinstance(parent, ast.Attribute) and parent.attr in _MUTATORS and isinstance(
                    getattr(parent, "parent", None), ast.Call):  # fmt: skip
                return True
            if isinstance(parent, ast.Subscript) and isinstance(parent.ctx, (ast.Store, ast.Del)):
                return True
        return False

    def looked_up(self, node: E.Subscript, depth: int, params: dict) -> T.SqlTemplate:
        """A dict display -- written there, or the one binding of a name not changed in place -- read by a constant
        key it holds: that value's text; by a key not known: its values are Set members (b1b's).  Else a hole."""
        display = node.value
        if isinstance(display, E.Name) and len(display.bindings) == 1 and display.id not in params:
            if self.mutated(display.bindings[0]):
                return self.hole(node, "a subscript of a mapping built along paths")
            value = self.view.value_of(display.bindings[0])  # type: ignore[attr-defined]
            display = self.view.expr_of(value) if isinstance(value, Span) else display  # type: ignore[attr-defined]
        if not (isinstance(display, E.Container) and display.kind == "dict" and display.keys is not None):
            return self.hole(node, "a subscript")
        if isinstance(node.index, E.Constant):
            for key, value in zip(display.keys, display.elts, strict=True):
                if isinstance(key, E.Constant) and key.value == node.index.value and key.type == node.index.type:
                    return self.text(value, depth, params)
            return self.hole(node, "a subscript by a key the display does not hold")
        raise Several("a mapping read by a key not known", "a mapping by an unknown key")  # its values: Set members, b1b's

    def substituted(self, node: E.Call, depth: int, params: dict) -> T.SqlTemplate:
        """``re.sub(pattern, repl, text)`` with a constant pattern and replacement, as today's sqleval._resub: the
        pattern run over the whole text written with each hole as ``{}``; what it does not touch keeps where it was
        written, what it writes is the call's statement; a match cutting through a hole is not read (a hole)."""
        pattern, repl, value = node.args
        if not (isinstance(pattern, E.Constant) and isinstance(pattern.value, str)
                and isinstance(repl, E.Constant) and isinstance(repl.value, str)):  # fmt: skip
            return self.hole(node, "a re.sub not written with constants")
        got = _uncommented(self.text(value, depth, params))
        if any(isinstance(part, T.Repeat) for part in got.parts):
            return self.hole(node, "a re.sub over a repeat part")
        s = T.reading(got).text
        try:
            compiled = re.compile(pattern.value)
            matches = list(compiled.finditer(s))
            written = [match.expand(repl.value) for match in matches]
        except (re.error, IndexError):
            return self.hole(node, "a re.sub not read")
        call_at = self.statement(node.span)
        pieces: list[T.SqlTemplate] = []
        at = 0
        for match, one in zip(matches, written, strict=True):
            kept = _slice(got, at, match.start())
            if kept is None:
                return self.hole(node, "a re.sub cutting through a hole")
            pieces.append(kept)
            if one and call_at is not None:
                pieces.append(T.SqlTemplate((T.Literal(one, call_at, self.carriers(call_at)),)))
            at = match.end()
        rest = _slice(got, at, len(s))
        if rest is None:
            return self.hole(node, "a re.sub cutting through a hole")
        pieces.append(rest)
        return T.joined(*(one for one in pieces if one.parts and not _empty(one)))

    def percent(self, node: E.BinOp, depth: int, params: dict) -> T.SqlTemplate:
        """``"... %s ..." % args`` over a text written as one literal: each ``%s`` / ``%d`` / ``%i`` / ``%f`` / ``%r``
        replaced by its argument's text in place, ``%%`` read as ``%``; a mapping key (``%(name)s``) or a count that
        does not fit, a hole."""
        written = self.text(node.left, depth, params)
        if not written.parts:
            return self.hole(node, "a % format of no text")
        args = node.right.elts if isinstance(node.right, E.Container) and node.right.kind == "tuple" else (node.right,)
        pieces: list[T.SqlTemplate] = []
        used = 0
        for literal in written.parts:
            if not isinstance(literal, T.Literal):  # a hole or a repeat part holds no field this code wrote
                pieces.append(T.SqlTemplate((literal,)))
                continue
            text, at, chunk = literal.text, 0, ""
            while at < len(text):
                if text[at] != "%":
                    chunk += text[at]
                    at += 1
                    continue
                spec = text[at + 1 : at + 2]
                if spec == "%":
                    chunk += "%"
                    at += 2
                    continue
                if spec not in ("s", "d", "i", "f", "r") or used >= len(args):
                    return self.hole(node, "a % format not read")
                pieces.append(T.SqlTemplate((replace(literal, text=chunk),)))
                pieces.append(self.text(args[used], depth, params))
                used, chunk, at = used + 1, "", at + 2
            pieces.append(T.SqlTemplate((replace(literal, text=chunk),)))
        if used != len(args):
            return self.hole(node, "a % format whose arguments do not fit")
        return T.joined(*(one for one in pieces if one.parts and not _empty(one)))

    def returned(self, node: E.Call, depth: int, params: dict) -> T.SqlTemplate:
        """A callee's returned text, read in the callee with what the call hands its parameters."""
        site = node.site if node.site is not None else (SiteKey(node.span, "call") if node.span is not None else None)
        if site is None or depth >= self.hops:
            return self.hole(node, "a call")
        targets = list(self.hooks.callees(site))
        if len(targets) != 1:
            return self.hole(node, "a call with no single target")
        def_, via = targets[0]
        ways: list[Optional[Returned]] = list(self.view.returns_of(def_))  # type: ignore[attr-defined]
        if not any(one is not None and one.value is not None for one in ways):
            return self.hole(node, "a call whose callee returns no text")
        if any(one.exit.kind == "fall_off" for one in self.view.exits_of(def_)):  # type: ignore[attr-defined]
            ways.append(None)  # a way off the body's end
        # several returns: one per chain, Set members (design 3.2 / b1b plan 3), each read in its own call context; a
        # bare return, or the body's end, hands back None, read as the text "None" (today's)
        way = ways[0] if len(ways) == 1 else self.choose(("return", node.span, None, depth, id(params)), ways)
        if node.span is not None:
            back = None if way is None or way.value is None else self.view.constant_value(way.value)  # type: ignore[attr-defined]
            if back is not UNSET and _immutable(back) and not isinstance(back, (tuple, frozenset)):
                self.took[("return", node.span, id(params))] = (back, len(self.taken))
        handed = {}
        try:
            arguments = self.view.arguments_at(site, def_, via)  # type: ignore[attr-defined]
        except ViewError as error:  # a call the view cannot bind: the callee's parameters stay holes, counted
            self.noted.append(f"{VIEW_ERROR}arguments_at {type(error).__name__}")
            arguments = {}
        constants: dict[str, object] = {}
        for name, arg in arguments.items():
            if isinstance(arg.expr, Span):
                # a default is the callee's own expression, read where it is written; an argument, in the caller
                handed[name] = (self.view.expr_of(arg.expr), {} if arg.how == "default" else params)  # type: ignore[attr-defined]
                # R299 1: a parameter is valued only by an immutable builtin constant the call writes, or the
                # callee's own default where the call gives nothing; a spread, a call or a display is unknown
                if arg.how in ("filled", "default"):
                    value = self.view.constant_value(arg.expr)  # type: ignore[attr-defined]
                    if value is not UNSET and _immutable(value) and not isinstance(value, (tuple, frozenset)):
                        constants[name] = value
        self.paths[id(handed)] = (*self.paths.get(id(params), ()), node.span)
        # the return read holds, as the call does at the top (its guards: 3.2b per context); none off the body's end
        self.contexts[id(handed)] = (def_, constants, way.at if way is not None else None, handed,  # its id: the context
                                     len(self.taken))  # fmt: skip
        if way is None:
            got = self.literal("None", self.view._span(self.view.node_of(def_)))  # type: ignore[attr-defined]
        elif way.value is None:
            got = self.literal("None", way.at)
        else:
            got = self.text(self.view.expr_of(way.value), depth + 1, handed)  # type: ignore[attr-defined]
        return T.released(got)  # handed back held by no name: the caller's name carries it (today's RETURNED way)

    def sliced(self, node: E.Subscript, depth: int, params: dict) -> T.SqlTemplate:
        """``text[:-k]`` / ``text[k:]`` with constant ints: the text's end / start cut by k characters."""
        index = node.index
        assert isinstance(index, E.Slice)
        got = _uncommented(self.text(node.value, depth, params))
        if index.step is not None:
            return self.hole(node, "a slice with a step")
        lower = _int(index.lower)
        upper = _int(index.upper)
        if index.lower is None and upper is not None and upper < 0:
            return _cut_end(got, -upper) or self.hole(node, "a cut past what is known")
        if index.upper is None and lower is not None and lower >= 0:
            return _cut_start(got, lower) or self.hole(node, "a cut past what is known")
        return self.hole(node, "a slice not read")


def _int(node: Optional[E.Expr]) -> Optional[int]:
    if isinstance(node, E.Constant) and node.type == "int":
        return int(node.value)  # type: ignore[arg-type]
    if isinstance(node, E.UnaryOp) and node.op == "USub" and isinstance(node.operand, E.Constant):
        value = node.operand.value
        return -value if isinstance(value, int) and not isinstance(value, bool) else None
    return None


def _slice(template: T.SqlTemplate, start: int, stop: int) -> Optional[T.SqlTemplate]:
    """*template*'s characters ``[start, stop)``, a hole read as ``{}``: each literal part cut where the bounds fall,
    keeping its place (today's sqleval.str_slice); a hole taken whole or not at all, else None."""
    if stop <= start:
        return T.SqlTemplate(())
    parts: list[T.Part] = []
    position = 0
    for part in template.parts:
        size = len(part.text) if isinstance(part, T.Literal) else len(T.HOLE)
        end = position + size
        low, high = max(start, position), min(stop, end)
        if low < high:
            if isinstance(part, T.Literal):
                parts.append(replace(part, text=part.text[low - position : high - position]))
            elif low == position and high == end:
                parts.append(part)
            else:
                return None
        position = end
        if position >= stop:
            break
    return T.SqlTemplate(tuple(parts))


def _uncommented(template: T.SqlTemplate) -> T.SqlTemplate:
    """*template* for a reader that may cut or change its characters: a part known only to be a comment is a hole, as
    what is left of it need not be one."""

    def opened(part: T.Part) -> T.Part:
        if isinstance(part, T.Repeat):
            return replace(part, alternatives=tuple(tuple(map(opened, one)) for one in part.alternatives),
                           first=tuple(tuple(map(opened, one)) for one in part.first))  # fmt: skip
        if isinstance(part, T.Literal) and part.comment is not None:
            return T.Hole(None, "a comment cut or changed")
        return part

    return T.SqlTemplate(tuple(map(opened, template.parts)))


def _mapped(template: T.SqlTemplate, method: str) -> Optional[T.SqlTemplate]:
    """A case change part by part (today's sqleval.str_map); one that changes a literal's length is not read."""
    parts: list[T.Part] = []
    for part in template.parts:
        if isinstance(part, T.Literal):
            out = getattr(part.text, method)()
            if len(out) != len(part.text):
                return None
            parts.append(replace(part, text=out))
        else:
            parts.append(part)
    return T.SqlTemplate(tuple(parts))


#: The negative comparisons and the positive one each is the negation of (Python: `is not` and `not in` by
#: definition; `!=` for the values a test of a text's building compares -- numbers, strings, None).
_NEGATED = {"NotEq": "Eq", "IsNot": "Is", "NotIn": "In"}


def _positive(x: E.Expr, value: bool) -> tuple[E.Expr, bool]:
    """A literal (test *x* holding *value*) written over its positive form: `not t` as t with the other value, a
    single negative comparison as its positive one with the other value -- so one test written both ways is one atom
    with two values, which the chain's fixed atoms catch (a representation, not a derived value).  `is not` and `not
    in` by the language's definition; `!=` only against a constant of a builtin type (the corpus defines __ne__ in
    one class, pandajedi's StatusCode: R293 4), noted where it decides."""
    while isinstance(x, E.UnaryOp) and x.op == "Not":
        x, value = x.operand, not value
    if isinstance(x, E.Compare) and len(x.ops) == 1 and x.ops[0] in _NEGATED:
        if x.ops[0] == "NotEq" and not any(_builtin_constant(one) for one in (x.left, *x.comparators)):
            return x, value
        return E.Compare(x.left, (_NEGATED[x.ops[0]],), x.comparators, x.span), not value
    return x, value


def _constant_type(value: object) -> str:
    """The Constant type name of a premise's constant (expr.Constant's spelling)."""
    return {bool: "bool", int: "int", float: "float", str: "str"}.get(type(value), "none")


def _emptiness(x: E.Expr, premise: dict) -> Optional[bool]:
    """The truth of *x* where it is an emptiness test of a name *premise* holds the emptiness of (spec 7.4 v0.43.2):
    `x` read as a truth, `x == ""` / `x != ""` (either side) of a non-empty one, `len(x)` against an int; else
    None.  A non-empty value's length is only known to be one or more, so `len(x)` decides only where every such
    length agrees."""

    def empty_of(node: E.Expr) -> Optional[bool]:
        if isinstance(node, E.Name) and premise.get(node.id, ("",))[0] == "empty":
            return bool(premise[node.id][1])
        return None

    if isinstance(x, E.Name):
        empty = empty_of(x)
        return None if empty is None else not empty
    if not (isinstance(x, E.Compare) and len(x.ops) == 1):
        return None
    op, left, right = x.ops[0], x.left, x.comparators[0]
    for name, other in ((left, right), (right, left)):
        empty = empty_of(name)
        if empty is False and isinstance(other, E.Constant) and other.value == "" and op in ("Eq", "NotEq"):
            # a non-empty text or container is not "" either way; an empty one is a container's display (an empty
            # text's premise is the constant "", decided by _constants_in), and a container is never ""
            return op == "NotEq"
    if (isinstance(left, E.Call) and isinstance(left.func, E.Name) and left.func.id == "len" and len(left.args) == 1
            and not left.keywords and isinstance(right, E.Constant) and type(right.value) is int):  # fmt: skip
        empty = empty_of(left.args[0])
        if empty is None or op not in _ORDER:
            return None
        bound = right.value
        lengths = [0] if empty else [n for n in (1, 2, abs(bound), abs(bound) + 1, 10**9) if n >= 1]
        answers = {_ORDER[op](n, bound) for n in lengths}
        return answers.pop() if len(answers) == 1 else None
    return None


#: The comparisons `len(x)` is decided against an int by (_emptiness).
_ORDER: dict = {"Eq": lambda a, b: a == b, "NotEq": lambda a, b: a != b, "Lt": lambda a, b: a < b,
                "LtE": lambda a, b: a <= b, "Gt": lambda a, b: a > b, "GtE": lambda a, b: a >= b}  # fmt: skip


def _premised(x: E.Expr, premise: dict) -> E.Expr:
    """*x* with what a pass position's premise decides written in (spec 7.4 v0.43.2, R1 / R3): each emptiness test
    of a name the premise holds the emptiness of, its truth; each name it holds a constant for, that constant --
    the leaves of an `and` / `or` / `not` alike.  Every other leaf as written."""
    if not premise:
        return x
    if isinstance(x, E.BoolOp):
        return E.BoolOp(x.op, tuple(_premised(one, premise) for one in x.values), x.span)
    if isinstance(x, E.UnaryOp) and x.op == "Not":
        return E.UnaryOp("Not", _premised(x.operand, premise), x.span)
    empty = _emptiness(x, premise)
    if empty is not None:
        return E.Constant(empty, "bool", x.span)
    return _constants_in(x, premise)


def _constants_in(x: E.Expr, premise: dict) -> E.Expr:
    """*x* with each name *premise* holds a constant for written as that constant (a comparison's sides too)."""
    if isinstance(x, E.Name) and premise.get(x.id, ("",))[0] == "const":
        value = premise[x.id][1]
        return E.Constant(value, _constant_type(value), x.span)
    if isinstance(x, E.Compare):
        sides = tuple(_constants_in(one, premise) for one in x.comparators)
        return E.Compare(_constants_in(x.left, premise), x.ops, sides, x.span)
    return x


def _appends_text(node: ast.AST) -> bool:
    """Whether *node*, the value an augmented `+=` appends, is a text known non-empty: a non-empty str written, an
    f-string with a non-empty literal stretch, a str written with a non-empty literal stretch outside its fields
    formatted by `.format(...)` or `%`, or a `+` with such a side."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str) and node.value != ""
    if isinstance(node, ast.JoinedStr):
        return any(isinstance(one, ast.Constant) and one.value != "" for one in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _appends_text(node.left) or _appends_text(node.right)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format"
            and isinstance(node.func.value, ast.Constant) and isinstance(node.func.value.value, str)):  # fmt: skip
        try:
            return any(literal for literal, *_field in string.Formatter().parse(node.func.value.value))
        except ValueError:
            return False  # a malformed format: it raises, nothing appended
    if (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod) and isinstance(node.left, ast.Constant)
            and isinstance(node.left.value, str)):  # fmt: skip
        return _PERCENT_FIELD.sub("", node.left.value) != ""
    return False


def _written_value(node: ast.AST, name: str) -> Optional[tuple]:
    """The premise value *node*, a statement writing *name*, leaves it holding: non-empty where it appends a text
    known non-empty (_appends_text), the value an assignment writes (_display_value); else None."""
    if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
        return ("empty", False) if isinstance(node.op, ast.Add) and _appends_text(node.value) else None
    if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == name):  # fmt: skip
        return _display_value(node.value)
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
        return _display_value(node.value)
    return None


def _written_before(loop: ast.AST, name: str, at: ast.AST) -> bool:
    """Whether a pass of *loop* may change *name* before *at*, a statement of its body: a node of the body binding or
    changing it (a target, a walrus, an except name, a del, a method call on it) written above *at*, or in an inner
    loop holding *at* (its own back edge comes before *at* again)."""
    inner = [one for one in ast.walk(loop) if isinstance(one, (ast.For, ast.AsyncFor, ast.While)) and one is not loop
             and _within(at, one.body)]  # fmt: skip
    for node in ast.walk(loop):
        if node is loop or not _changes(node, name):
            continue
        if node.lineno < at.lineno or any(_within(node, one.body) for one in inner):  # type: ignore[attr-defined]
            return True
    return False


def _changes(node: ast.AST, name: str) -> bool:
    """Whether *node* binds or changes *name* in place (the forms _writes_of reads, and the ones it refuses)."""
    def named(target: Optional[ast.AST]) -> bool:
        return target is not None and any(isinstance(one, ast.Name) and one.id == name for one in ast.walk(target))

    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        return any(named(one) for one in targets)
    if isinstance(node, (ast.For, ast.AsyncFor)):
        return named(node.target)
    if isinstance(node, (ast.With, ast.AsyncWith)):
        return any(named(one.optional_vars) for one in node.items)
    if isinstance(node, ast.NamedExpr):
        return node.target.id == name
    if isinstance(node, ast.ExceptHandler):
        return node.name == name
    if isinstance(node, ast.Delete):
        return any(named(one) for one in node.targets)
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name) and node.func.value.id == name)  # fmt: skip


#: A `%` conversion of a str written (`%s`, `%(name)s`, `%-10.2f`; `%%` is a literal `%`, kept apart by _appends_text).
_PERCENT_FIELD = re.compile(r"%(?!%)(?:\([^)]*\))?[-#0 +]*(?:\*|\d+)?(?:\.(?:\*|\d+))?[hlL]?[diouxXeEfFgGcrsa]")


def _may_leave(stmt: ast.AST) -> bool:
    """Whether a way through *stmt* may end the pass before the statements after it: a continue / break (not an
    inner loop's), a return, a raise (nested defs left out)."""
    stack = [stmt]
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.Return, ast.Raise)):
            return True
        if isinstance(node, (ast.Continue, ast.Break)):
            return True
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                continue
            if isinstance(child, (ast.For, ast.AsyncFor, ast.While)):
                # an inner loop's continue / break stays in it; its return / raise does not
                stack.extend(one for one in ast.walk(child) if isinstance(one, (ast.Return, ast.Raise)))
                continue
            stack.append(child)
    return False


def _every_pass(block: list, ids: set) -> bool:
    """Whether every way through *block* to the loop's back edge -- the block's end, or a continue in it -- passes one
    of the statements *ids* first (R330 2).  An if counts where both arms do; a try where its body and every handler
    do (a handler falling through is a way); a with does not count by its body alone (its manager may swallow).  A
    statement a way may leave the pass in, met first, ends it: False."""
    for stmt in block:
        if id(stmt) in ids:
            return True
        if isinstance(stmt, ast.If) and _every_pass(stmt.body, ids) and _every_pass(stmt.orelse, ids):
            return True
        if isinstance(stmt, ast.Try) and _every_pass(stmt.body, ids) and stmt.handlers and all(
                _every_pass(one.body, ids) for one in stmt.handlers):  # fmt: skip
            return True
        if _may_leave(stmt):
            return False
    return False


def _may_change(node: ast.AST) -> bool:
    """Whether *node*, a read of a container's name, may change the container in place: a method but a reading one,
    a subscript store or del, an argument of a call but a reading builtin's, an alias (assigned, returned, stored,
    starred, any other use).  A test, a comparison, an operand, a subscript read, an iteration, a formatted value and
    a reading builtin's argument do not."""
    parent = getattr(node, "parent", None)
    if isinstance(parent, ast.Attribute):
        return parent.attr not in _READ_METHODS
    if isinstance(parent, ast.Subscript):
        return parent.value is node and not isinstance(parent.ctx, ast.Load)
    if isinstance(parent, ast.keyword):
        parent = getattr(parent, "parent", None)
    if isinstance(parent, ast.Call):
        return parent.func is node or not (isinstance(parent.func, ast.Name) and parent.func.id in _READING_CALLS)
    if isinstance(parent, (ast.For, ast.AsyncFor, ast.comprehension)):
        return parent.iter is not node
    return not isinstance(parent, (ast.Compare, ast.BoolOp, ast.UnaryOp, ast.BinOp, ast.If, ast.While, ast.IfExp,
                                   ast.Assert, ast.FormattedValue, ast.Expr))  # fmt: skip


def _grown_only(block: list, name: str) -> bool:
    """Whether *block* (nested defs left out) changes the container *name* only by the fills _writes_of reads (a
    subscript store, a filling method): every other read of it one that does not change it (_may_change)."""
    stack = list(block)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        stack.extend(ast.iter_child_nodes(node))
        if not (isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Load)):
            continue
        parent = getattr(node, "parent", None)
        if isinstance(parent, ast.Attribute) and parent.attr in _FILLERS:
            continue
        if isinstance(parent, ast.Subscript) and parent.value is node and isinstance(parent.ctx, ast.Store):
            continue
        if _may_change(node):
            return False
    return True


#: The methods that read a container and change nothing, and the builtins that read an argument and change nothing
#: (_may_change).
_READ_METHODS = frozenset({"get", "keys", "values", "items", "copy", "count", "index"})
_READING_CALLS = frozenset({"len", "bool", "str", "repr", "list", "tuple", "sorted", "set", "frozenset", "dict",
                            "any", "all", "sum", "min", "max", "enumerate", "reversed", "zip", "iter", "isinstance"})

#: The in-place calls that fill a container (a premise's "non-empty after"), and those that may empty it.
_FILLERS = frozenset({"append", "add", "insert", "setdefault"})
_EMPTIERS = frozenset({"pop", "popitem", "remove", "discard", "clear"})


def _tests_in(block: list) -> list:
    """The tests of the ifs, whiles and if-expressions in *block*, nested blocks included, nested defs left out."""
    out = []
    stack = list(block)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        if isinstance(node, (ast.If, ast.While, ast.IfExp)):
            out.append(node.test)
        stack.extend(ast.iter_child_nodes(node))
    return out


def _writes_of(block: list, name: str) -> Optional[dict]:
    """How *block* (a loop's body, nested blocks included, nested defs left out) writes *name*: "assign" (an
    assignment or an annotated one to the name), "append" (`name += ...`), "fill" (a subscript store into it or an
    append / add / insert / setdefault call on it) -- the statements; None where it binds or changes the name any
    other way (a for / with target, a walrus, another augmented operator, a del, an except name, a call that may
    empty it)."""
    out: dict = {"assign": [], "append": [], "fill": []}
    stack = list(block)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        stack.extend(ast.iter_child_nodes(node))
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id == name:
                    if not isinstance(node, ast.Assign) or len(node.targets) == 1:
                        out["assign"].append(node)
                    else:
                        return None
                elif (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                      and target.value.id == name):  # fmt: skip
                    out["fill"].append(node)
                elif any(isinstance(one, ast.Name) and one.id == name for one in ast.walk(target)):
                    return None  # unpacked into, or any other target spelling
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            if not isinstance(node.op, ast.Add):
                return None
            out["append"].append(node)
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.With, ast.AsyncWith)):
            targets = [node.target] if isinstance(node, (ast.For, ast.AsyncFor)) else [
                one.optional_vars for one in node.items if one.optional_vars is not None]  # fmt: skip
            if any(isinstance(one, ast.Name) and one.id == name for target in targets for one in ast.walk(target)):
                return None
        elif isinstance(node, ast.NamedExpr) and node.target.id == name:
            return None
        elif isinstance(node, ast.ExceptHandler) and node.name == name:
            return None
        elif isinstance(node, ast.Delete) and any(isinstance(one, ast.Name) and one.id == name
                                                  for target in node.targets for one in ast.walk(target)):  # fmt: skip
            return None
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and isinstance(node.func.value, ast.Name) and node.func.value.id == name):  # fmt: skip
            if node.func.attr in _EMPTIERS:
                return None
            if node.func.attr in _FILLERS:
                statement = getattr(node, "parent", None)
                out["fill"].append(statement if isinstance(statement, ast.Expr) else node)
    return out


def _block_of(node: ast.AST) -> list:
    """The statement list *node* sits in (its parent's body, else, finally or a handler's body)."""
    parent = getattr(node, "parent", None)
    for field_name in ("body", "orelse", "finalbody"):
        block = getattr(parent, field_name, None)
        if isinstance(block, list) and any(one is node for one in block):
            return block
    for handler in getattr(parent, "handlers", ()) or ():
        if any(one is node for one in handler.body):
            return handler.body  # type: ignore[no-any-return]
    return [node]


def _display_value(node: Optional[ast.AST]) -> Optional[tuple]:
    """A premise value read off an expression written: ("const", v) for a str / int / float / bool / None written,
    ("empty", bool) for a list / tuple / set / dict display (or an argument-less list() / dict() / set()); else
    None."""
    if isinstance(node, ast.Constant) and (node.value is None or isinstance(node.value, (str, int, float, bool))):
        return ("const", node.value)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return ("empty", not node.elts)
    if isinstance(node, ast.Dict):
        return ("empty", not node.keys)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("list", "dict", "set")
            and not node.args and not node.keywords):  # fmt: skip
        return ("empty", True)
    return None


def _first_of(firsts: tuple, later: tuple) -> tuple:
    """A repeat part's ``first`` (spec 7.4 v0.43.2): the first pass's alternatives where they differ from the later
    passes', else none (the same strings: v0.43's part).  Neither where either is past MAX_TEMPLATES (any text).
    The ones no later pass appends come first and the empty one last, so the text T.reading writes (first[0], then
    each later one) begins with a first pass's own form (`:{}` before `,:{}` where a pass before may come from an
    outer loop's pass)."""
    if not firsts or not later:
        return ()
    reading = lambda parts: T.reading(T.SqlTemplate(parts)).text  # noqa: E731
    seen = {reading(one) for one in later}
    if {reading(one) for one in firsts} - {""} == seen - {""}:
        return ()  # an empty first pass alone does not make a first: empty passes add nothing to the string
    return tuple(sorted(firsts, key=lambda one: (reading(one) == "", reading(one) in seen)))


def _bound_in(view: Any, binding: Binding, loop: ast.AST) -> bool:
    """Whether *binding* sits in *loop*: its target (the loop statement itself) or a binding in its body, nested
    blocks included (R329 1: an assignment, an augmented / annotated one, a for / with target, a walrus, an except
    name)."""
    node = view._binder(binding.stmt)
    return node is loop or _within(node, loop.body)  # type: ignore[attr-defined]


def _braced(part: T.Repeat) -> bool:
    """Whether a repeat part's own text holds a brace -- a literal of any alternative, its end or its joiner, nested
    parts included -- so a format over it would read a field there (F4's premise unmet: the whole a hole)."""
    if "{" in part.end + (part.joiner or "") or "}" in part.end + (part.joiner or ""):
        return True
    for alternative in (*part.first, *part.alternatives):
        for one in alternative:
            if isinstance(one, T.Literal) and ("{" in one.text or "}" in one.text):
                return True
            if isinstance(one, T.Repeat) and _braced(one):
                return True
    return False


def _compound(x: E.Expr) -> bool:
    """Whether *x*, under any number of `not`, is an `and` / `or`: a test judged over the chain's atoms (R4)."""
    while isinstance(x, E.UnaryOp) and x.op == "Not":
        x = x.operand
    return isinstance(x, E.BoolOp)


def _positive_leaves(x: E.Expr) -> tuple[E.Expr, bool]:
    """*x* with each leaf of its `and` / `or` / `not` written over its positive form (:func:`_positive`, a negative
    leaf as `not` of its positive one), so the leaves meet the chain's atoms keyed the same way (R4); and whether a
    `!=` was written into `==` (only against a builtin constant: R293 4, noted where it decides)."""
    if isinstance(x, E.BoolOp):
        parts = [_positive_leaves(one) for one in x.values]
        return E.BoolOp(x.op, tuple(one for one, _ne in parts), x.span), any(ne for _one, ne in parts)
    if isinstance(x, E.UnaryOp) and x.op == "Not":
        inner, ne = _positive_leaves(x.operand)
        return E.UnaryOp("Not", inner, x.span), ne
    expr, held = _positive(x, True)
    ne = isinstance(x, E.Compare) and x.ops == ("NotEq",) and expr is not x
    return (expr if held else E.UnaryOp("Not", expr, x.span)), ne


def _decided(test: E.Expr, env: Env) -> object:
    """truth's answer, and one more: `x in N` / `x not in N` where N is known empty (R299 4: a display only read),
    whatever x holds -- Point does not decide a membership with an unknown side."""
    if isinstance(test, E.Compare) and len(test.ops) == 1 and test.ops[0] in ("In", "NotIn") and isinstance(
            test.comparators[0], E.Name):  # fmt: skip
        name = test.comparators[0]
        bindings = env.reaching(name) or name.bindings
        if len(bindings) == 1:
            value = env.value(bindings[0])
            if isinstance(value, Known) and isinstance(value.value, (dict, list, set)) and not value.value:
                return test.ops[0] == "NotIn"
    return truth(test, None, env).value


@dataclass(frozen=True)
class _Values:
    """What a chain took in one call context (R300): its reads (name, statement, write, context, passes, made) and
    the values no write spells (a loop target's binding or a call's span -> the constant)."""

    reads: list
    took: dict


def _loop_holding(node: Optional[ast.AST]) -> Optional[ast.AST]:
    """The innermost for / while whose body (or else) holds *node*, within its function; else None."""
    current = getattr(node, "parent", None)
    while current is not None and not isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda,
                                                            ast.Module, ast.ClassDef)):  # fmt: skip
        if isinstance(current, (ast.For, ast.AsyncFor, ast.While)):
            return current
        current = getattr(current, "parent", None)
    return None


def _behind_no_test(node: ast.AST, read: ast.AST) -> bool:
    """Whether the statement *node* sits in a block that runs, or not, by what no ``if`` around it says, and *read*
    does not: an ``except``'s body, a ``try``'s ``else``, a ``match``'s case.  That *node* did not run then says nothing
    of the tests around it."""
    child, current = node, getattr(node, "parent", None)
    while current is not None and not isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda,
                                                            ast.Module, ast.ClassDef)):  # fmt: skip
        block: list = []
        if isinstance(current, (ast.ExceptHandler, ast.match_case)):
            block = current.body
        elif hasattr(current, "handlers"):  # a try, or one with except*
            block = current.orelse  # type: ignore[attr-defined]
        if any(child is one for one in block) and not _within(read, block):
            return True
        child, current = current, getattr(current, "parent", None)
    return False


def _held_in_pass(holder: ast.AST, node: ast.AST) -> bool:
    """Whether the statement *node* sits in the body or else of *holder* (an ``if``) with no loop between."""
    current = getattr(node, "parent", None)
    while current is not None:
        if current is holder:
            return True
        if isinstance(current, (ast.For, ast.AsyncFor, ast.While, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda,
                                ast.ClassDef, ast.Module)):  # fmt: skip
            return False
        current = getattr(current, "parent", None)
    return False


def _rebound_in(holder: ast.AST, name: str, read: ast.AST) -> bool:
    """Whether anything in *holder* (its test included) may rebind *name*, the simple statement *read* apart (its
    own store follows its read)."""
    own = {id(one) for one in ast.walk(read)} if not hasattr(read, "body") else set()
    for node in ast.walk(holder):
        if id(node) in own:
            continue
        if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, (ast.Store, ast.Del)):
            return True
        if isinstance(node, (ast.Global, ast.Nonlocal)) and name in node.names:
            return True
        if isinstance(node, ast.alias) and (node.asname or node.name.split(".")[0]) == name:
            return True
        if isinstance(node, ast.ExceptHandler) and node.name == name:
            return True
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
            return True
    return False


def _constant_display(x: E.Expr) -> bool:
    """A constant written, or a list / tuple display of such (an item of a known sequence)."""
    if isinstance(x, E.Container) and x.kind in ("list", "tuple"):
        return all(_constant_display(one) for one in x.elts)
    return isinstance(x, E.Constant)


def _immutable(value: object) -> bool:
    """Whether a constant value cannot change in place: a number, a str / bytes, bool, None, or a tuple / frozenset
    of such."""
    if value is None or isinstance(value, (bool, int, float, complex, str, bytes)):
        return True
    if isinstance(value, (tuple, frozenset)):
        return all(_immutable(one) for one in value)
    return False


def _builtin_constant(x: E.Expr) -> bool:
    """A constant of a builtin type written in the code (`-1` included: a sign on a number)."""
    if isinstance(x, E.UnaryOp) and x.op in ("USub", "UAdd"):
        return isinstance(x.operand, E.Constant) and x.operand.type in ("int", "float")
    return isinstance(x, E.Constant) and x.type in ("int", "float", "str", "none", "bool")


def _names(x: object) -> list:
    """Every Name read in the Expr *x*, walked through its fields."""
    found: list = []
    if isinstance(x, E.Name):
        found.append(x)
    if isinstance(x, (list, tuple)):
        for one in x:
            found.extend(_names(one))
    elif hasattr(x, "__dataclass_fields__"):
        for name in x.__dataclass_fields__:  # type: ignore[attr-defined]
            if name != "span":
                found.extend(_names(getattr(x, name)))
    return found


def _within(node: ast.AST, block: list) -> bool:
    """Whether *node* is one of *block*'s statements or inside one."""
    current: Optional[ast.AST] = node
    while current is not None:
        if any(current is one for one in block):
            return True
        current = getattr(current, "parent", None)
    return False


def _texts_of(outer: "_Reader", spans: list, depth: int, params: dict, targets: dict) -> list[T.SqlTemplate]:
    """Every text the expressions at *spans* may hold, each read by a reader of its own walked over its choices."""
    out: dict[str, T.SqlTemplate] = {}
    for span in spans:
        pending: list[list[int]] = [[]]
        while pending and len(out) <= MAX_TEMPLATES:
            plan = pending.pop()
            reader = _Reader(outer.view, outer.hooks, outer.hops, plan=plan, targets=dict(targets), shared=outer.shared,
                             paths=dict(outer.paths))  # fmt: skip
            try:
                got = reader.text(outer.view.expr_of(span), depth, params)  # type: ignore[attr-defined]
            except Several:
                break
            out.setdefault(T.reading(got).text, got)
            for at in range(len(reader.taken) - 1, len(plan) - 1, -1):
                for other in range(reader.options[at] - 1, 0, -1):
                    pending.append([*reader.taken[:at], other])
    return list(out.values())


def _passes(outer: "_Reader", ender: Binding, pass_of: tuple, depth: int, params: dict,
            targets: Optional[dict] = None, loop: Optional[ast.AST] = None,
            premise: Optional[dict] = None) -> list[T.SqlTemplate]:
    """Every text one pass appends ending at *ender*: a reader of its own, walked over its choices as renderings walks
    a call's, reading from the pass's empty start.  Read once per renderings call: the same in every run."""
    items = tuple(sorted((loop, getattr(item, "span", None) or id(item)) for loop, item in (targets or {}).items()))
    key = ("passes", ender, pass_of, depth, outer.paths.get(id(params), ()), items,
           tuple(sorted((premise or {}).items(), key=repr)))
    if key in outer.shared:
        return list(outer.shared[key])
    out: list[T.SqlTemplate] = []
    pending: list[list[int]] = [[]]
    while pending and len(out) <= MAX_TEMPLATES:
        plan = pending.pop()
        reader = _Reader(outer.view, outer.hooks, outer.hops, plan=plan, pass_of=pass_of, targets=dict(targets or {}),
                         shared=outer.shared, paths=dict(outer.paths))  # fmt: skip
        try:
            got = reader.bound(ender, depth, params)
        except Several:
            break
        cut = _pass_cut(outer, reader, plan, params, loop, premise)
        _push(pending, reader, plan, cut)
        if cut is None:
            out.append(got)
    outer.shared[key] = tuple(out)
    return out


def _pass_cut(outer: "_Reader", reader: "_Reader", plan: list, params: dict, loop: Optional[ast.AST],
              premise: Optional[dict] = None) -> Optional[int]:
    """3.2b on one pass way (R2; spec 7.6 v0.43.2): the pass reader's chain judged in the pass's call context -- its
    def and the constants the call hands it, defaults included (the outer reader's context, copied) -- with every
    name bound inside *loop* unknown (a pass's value differs from pass to pass).  The context's return is not one of
    the chain's places: the passes are read once for every chain of the context, whichever return it takes."""
    pruner: Optional[_Pruner] = outer.shared.get(_PRUNER)
    if pruner is None or loop is None:
        return None
    context = outer.contexts.get(id(params))
    if context is not None:
        def_, constants, _returned_at, handed, _at = context
        reader.contexts.setdefault(id(params), (def_, constants, None, handed, 0))
    in_pass = copy.copy(pruner)
    in_pass.unknown_in = loop
    in_pass.premise = premise or {}
    if not reader.picks:  # a pass way with no choice is judged whole (its guards, the premise)
        return 0 if PRUNE and in_pass.infeasible(reader, PRUNE, id(params)) else None
    return _cut(in_pass, reader, plan, id(params))


def _always(block: list, appends: set) -> bool:
    """Whether every way through the statements *block* runs one of *appends* (statement ids): one of them, an if
    whose body and else both do, a try whose body and every handler do, a with whose body does; a nested loop may
    run zero times."""
    for stmt in block:
        if id(stmt) in appends:
            return True
        if isinstance(stmt, ast.If) and _always(stmt.body, appends) and _always(stmt.orelse, appends):
            return True
        if isinstance(stmt, ast.Try) and _always(stmt.body, appends) and stmt.handlers and all(
                _always(one.body, appends) for one in stmt.handlers):  # fmt: skip
            return True
        if isinstance(stmt, (ast.With, ast.AsyncWith)) and _always(stmt.body, appends):
            return True
    return False


def _statement_node(node: ast.AST) -> Optional[ast.AST]:
    """The innermost statement holding *node* (itself where it is one)."""
    current: Optional[ast.AST] = node
    while current is not None and not isinstance(current, ast.stmt):
        current = getattr(current, "parent", None)
    return current


def _before(a: StmtKey, b: StmtKey) -> bool:
    """Whether the statement *a* starts before *b* in the source."""
    return (a.line, a.col) < (b.line, b.col)


def _numeric(node: E.Expr) -> bool:
    """A number written in the code (an int or float constant, not a bool)."""
    return isinstance(node, E.Constant) and node.type in ("int", "float")


def _bare_hole(template: T.SqlTemplate) -> bool:
    return len(template.parts) == 1 and isinstance(template.parts[0], T.Hole)


def _empty(template: T.SqlTemplate) -> bool:
    return all(isinstance(part, T.Literal) and not part.text for part in template.parts)


def _cut_end(template: T.SqlTemplate, k: int) -> Optional[T.SqlTemplate]:
    parts = list(template.parts)
    while k > 0 and parts:
        last = parts[-1]
        if isinstance(last, T.Repeat) and last.alternatives:
            # the passes less a final text every alternative ends with (today's REPEATED end, sql._passes); with
            # `first`, a run of one pass ends with a first pass's alternative, so `first`'s must end with it too
            texts = [T.reading(T.SqlTemplate(one)).text for one in (*last.first, *last.alternatives)]
            tail = texts[0][-k:] if len(texts[0]) >= k else None
            if tail is None or not all(one.endswith(tail) and len(one) > k for one in texts):
                return None
            parts[-1] = replace(last, end=tail + last.end)
            k = 0
            break
        if not isinstance(last, T.Literal):
            return None
        if len(last.text) > k:
            parts[-1] = replace(last, text=last.text[:-k])
            k = 0
        else:
            k -= len(last.text)
            parts.pop()
    return T.SqlTemplate(tuple(parts)) if k == 0 else None


def _cut_start(template: T.SqlTemplate, k: int) -> Optional[T.SqlTemplate]:
    parts = list(template.parts)
    while k > 0 and parts:
        first = parts[0]
        if not isinstance(first, T.Literal):
            return None
        if len(first.text) > k:
            parts[0] = replace(first, text=first.text[k:])
            k = 0
        else:
            k -= len(first.text)
            parts.pop(0)
    return T.SqlTemplate(tuple(parts)) if k == 0 else None


#: 3.2b's constraints the pruning reads: (a) the arms reaching each binding the chain reads and the call, (b) the
#: bindings a chain skips, (c) the call's own reach conditions (early exits above it).  A measure narrows it to see
#: each rule's effect; the reader's default is all three.
PRUNE: frozenset = frozenset({"a", "b", "c"})
#: The key under which renderings' shared store holds the loops being read whole (:meth:`_Reader.after_whole`).
_UNDER_WAY = "loops under way"
#: The key under which renderings' shared store holds the call's _Pruner (a pass's ways are cut with it, R2).
_PRUNER = "pruner"
#: Which Name atoms keep one key across two tests (R294 / R295): "full" -- an identity test against None / True /
#: False / Ellipsis, or names whose types are all immutable builtins; "mutable" -- the same but a name with no type
#: kept (a measure of the type coverage's own cost); "off" -- every name (a measure of the whole rule's cost).
NAME_RULE: str = "full"
#: The immutable builtins a Name atom may be of and keep its key: its value cannot change under it in place.
IMMUTABLE = frozenset({"builtins.bool", "builtins.int", "builtins.float", "builtins.complex", "builtins.str",
                       "builtins.bytes", "builtins.None"})  # fmt: skip


class _ChainEnv(Env):
    """What a chain knows at its tests: a binding's value where it binds a constant written, and the bindings that
    reach a read along the arms the chain has fixed (values_along, as Handed's rule reads them)."""

    def __init__(self, view: Any, arms: Sequence[ArmKey], handed: Optional[dict] = None,
                 def_: Optional[DefKey] = None, took: Optional[dict] = None,
                 unknown_in: Optional[ast.AST] = None) -> None:  # fmt: skip
        self.view = view
        #: A loop whose pass is judged (R2): every binding inside it is unknown, its value differing from pass to pass.
        self.unknown_in = unknown_in
        self.arms = list(arms)
        #: A callee context's parameters, by name: the constants the call hands them (R299 1), and its def.
        self.handed = handed or {}
        self.def_ = def_
        #: The values the chain took (R300 (i)): a loop target's binding -> its item's element; a call's span -> the
        #: callee's chosen return.
        self.took = took or {}
        #: Per name a test reads, the write the chain took for it in the test's pass (R300 (iii)).
        self.pins: dict = {}
        self._points: Any = None

    def pinned(self, pins: dict) -> "_ChainEnv":
        other = copy.copy(self)
        other.pins = pins
        return other

    def passing(self, loop: ast.AST) -> "_ChainEnv":
        """This env within one pass of *loop*: every binding inside it unknown (R2's rule)."""
        other = copy.copy(self)
        other.unknown_in = loop
        return other

    def value(self, key: EnvKey) -> object:
        if not isinstance(key, Binding):
            return NOT_KNOWN  # a chain knows bindings only (spec v0.43.3)
        if self.unknown_in is not None and _bound_in(self.view, key, self.unknown_in):
            return NOT_KNOWN
        if key in self.took and any(key == one for one in self.pins.values()):
            return Known(self.took[key], "an item the chain took")  # its own pass only: a test pinned to it
        try:
            value = self.view.value_of(key)
        except ViewError:
            return NOT_KNOWN
        if isinstance(value, Span) and value in self.took and _loop_holding(self.view._binder(key.stmt)) is None:
            return Known(self.took[value], "a return the chain took")  # a write run once: the call's one return
        if not isinstance(value, Span):
            if getattr(value, "kind", None) == "parameter" and key.name in self.handed:
                return Known(self.handed[key.name], "handed")
            return NOT_KNOWN
        got = self.view.constant_value(value)
        # a list or set display may be changed in place before the test reads it: only an immutable value is known,
        # or a display every use of which only reads it (R299 4)
        if got is not UNSET and _immutable(got):
            return Known(got, "written")
        display = self.view._expr(value)
        if isinstance(display, (ast.Dict, ast.List, ast.Set)) and self._only_read(key):
            empty: object = {ast.Dict: {}, ast.List: [], ast.Set: set()}[type(display)]
            if not getattr(display, "elts", getattr(display, "keys", None)):
                return Known(empty, "a display only read")
        return NOT_KNOWN

    def _handed_arms(self, read: StmtKey) -> list:
        if self._points is None:
            from bamboo.codemap.core.decisions import (
                PointStandIns,  # noqa: PLC0415 -- decisions imports evaluator
            )

            self._points = PointStandIns(self.view)
        return list(self._points.arms_taken(self.def_, read, _HandedOnly(self.view, self.handed)))

    def _only_read(self, binding: Binding) -> bool:
        """Whether every use of *binding* reads it without changing it or letting it go (R299 4): an `in` / `not
        in`'s right side, a subscript loaded, len(), a test's truth, a for's iterable."""
        try:
            uses = self.view.uses_of(binding)
        except ViewError:
            return False
        for span in uses:
            node = self.view._expr(span)
            parent = getattr(node, "parent", None)
            if isinstance(parent, ast.Compare) and any(node is one for one in parent.comparators) and all(
                    isinstance(op, (ast.In, ast.NotIn)) for op in parent.ops):  # fmt: skip
                continue
            if isinstance(parent, ast.Subscript) and parent.value is node and isinstance(parent.ctx, ast.Load):
                continue
            if isinstance(parent, ast.Call) and isinstance(parent.func, ast.Name) and parent.func.id == "len":
                continue
            top, above = node, parent
            while isinstance(above, ast.BoolOp) or isinstance(above, ast.UnaryOp) and isinstance(above.op, ast.Not):
                top, above = above, getattr(above, "parent", None)
            if isinstance(above, (ast.If, ast.While)) and above.test is top:
                continue  # its truth, in a test (through and / or / not only)
            if isinstance(parent, (ast.For, ast.AsyncFor)) and parent.iter is node:
                continue
            return False
        return True

    def reaching(self, name: E.Name) -> Optional[Sequence[Binding]]:
        if name.id in self.pins:
            return [self.pins[name.id]]
        if name.span is None or len(name.bindings) < 2 or not (self.arms or self.handed):
            return None
        try:
            read = self.view.statement_of(name.span)
            arms = [one for one in self.arms if one.stmt.line < read.line]
            if self.handed and self.def_ is not None:
                # the ifs above the read whose tests the handed constants decide (as Handed's arms_taken reads them)
                arms += [one for one in self._handed_arms(read) if one not in arms]
            if not arms:
                return None
        except ViewError:  # ArmsInconsistent among them: the views cannot say on these arms -- no narrowing (sound)
            return None
        # None where the views cannot say: a ViewError, or the scope stop (step 5a-3; R620's shared part)
        found: Optional[list[Binding]] = self.view.reaching_bindings(  # type: ignore[attr-defined]
            arms, read, name.id, name.bindings
        )
        return found


class _HandedOnly(Env):
    """A callee's parameters by the constants handed them, nothing else (what the arms a call decides read)."""

    def __init__(self, view: Any, handed: dict) -> None:
        self.view = view
        self.handed = handed

    def value(self, key: EnvKey) -> object:
        if not isinstance(key, Binding):
            return NOT_KNOWN  # parameters only (spec v0.43.3)
        try:
            value = self.view.value_of(key)
        except ViewError:
            return NOT_KNOWN
        if getattr(value, "kind", None) == "parameter" and key.name in self.handed:
            return Known(self.handed[key.name], "handed")
        return NOT_KNOWN


class _Pruner:
    """Whether a chain's constraints cannot all hold (3.2b), read by ``truth`` only (no solve).  Only the run's own
    function's statements are read; a test inside a loop body is not one atom across passes and is left out, as is
    an early exit that does not leave the function (break / continue, a raise a try or a with may stop)."""

    def __init__(self, view: Any, run: DefKey, call: Optional[StmtKey], name_types: Callable = lambda span: None) -> None:
        self.view = view
        self.run = run
        self.call = call
        self.name_types = name_types
        #: Why a literal was left keyless, counted over this call's chains (the measures read it).
        self.keyless: dict[str, int] = {}
        #: Set on a copy judging one pass of a loop (R2): the names bound inside it are unknown (_ChainEnv).
        self.unknown_in: Optional[ast.AST] = None
        #: Set with unknown_in: the pass position's premise (R1 / R3, spec 7.4 v0.43.2) -- name -> ("const", value)
        #: or ("empty", bool) -- written into the tests before they are judged (_premised).
        self.premise: dict = {}

    def keyed(self, x: E.Expr) -> Optional[str]:
        """None where the test *x* is made of keyed atoms only, else why not: "a state atom" (an Attribute, a
        Subscript or a call: no key, 3.2b (a)), "a mutable type", "no type" (R294 / R295)."""
        if isinstance(x, E.Compare) and len(x.ops) == 1 and x.ops[0] in ("Is", "IsNot"):
            sides = (x.left, *x.comparators)
            if any(isinstance(one, E.Constant) and one.type in ("none", "bool") for one in sides) and all(
                    isinstance(one, (E.Name, E.Constant)) for one in sides):  # fmt: skip
                return None  # identity: stable under a change in place
        if isinstance(x, E.Constant):
            return None
        if isinstance(x, E.Name):
            if NAME_RULE == "off":
                return None
            types = self.name_types(x.span) if x.span is not None else None
            if types is None:
                return None if NAME_RULE == "mutable" else "no type"
            return None if set(types) <= IMMUTABLE else "a mutable type"
        if isinstance(x, E.Compare):
            parts = [x.left, *x.comparators]
        elif isinstance(x, E.BoolOp):
            parts = list(x.values)
        elif isinstance(x, E.UnaryOp):
            parts = [x.operand]
        else:
            return "a state atom"
        for one in parts:
            why = self.keyed(one)
            if why is not None:
                return why
        return None

    # --- the literals ---

    def _in_loop_or_guarded_body(self, node: ast.AST, kinds: tuple) -> bool:
        current = getattr(node, "parent", None)
        while current is not None and not isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda,
                                                                ast.Module, ast.ClassDef)):  # fmt: skip
            if isinstance(current, kinds):
                return True
            current = getattr(current, "parent", None)
        return False

    def _bound_in_its_loop(self, node: ast.AST, test: Span) -> bool:
        """Whether *node* (an ``if``) sits in a loop body whose statements bind a name its *test* reads (3.2b: such a
        test is not one atom across passes); a test reading only names bound outside the loop is one atom."""
        loops = []
        current = getattr(node, "parent", None)
        while current is not None and not isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda,
                                                                ast.Module, ast.ClassDef)):  # fmt: skip
            if isinstance(current, (ast.For, ast.AsyncFor, ast.While)):
                loops.append(current)
            current = getattr(current, "parent", None)
        if not loops:
            return False
        for name in _names(self.view.expr_of(test)):
            if not name.bindings:
                return True  # a name the scope does not bind: say nothing of it across passes
            for binding in name.bindings:
                where = self.view._binder(binding.stmt)
                if any(_within(where, [*loop.body, *getattr(loop, "orelse", [])]) or where is loop for loop in loops):
                    return True
        return False

    def _cut_away_from(self, node: ast.AST, read: ast.AST) -> bool:
        """Whether *node* sits in a try body, or the body of a with whose manager may swallow (reaching's
        swallowing_item, the one predicate), that does not also hold *read*: there an exception (caught by a handler,
        or suppressed by the manager) may cut the way before *node* and the read still run after the statement.
        Where the same body holds the read, a cut leaves the body and the read with it (3.2b (b))."""
        child, current = node, getattr(node, "parent", None)
        while current is not None and not isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda,
                                                                ast.Module, ast.ClassDef)):  # fmt: skip
            if _catching(current) and child in current.body:  # type: ignore[attr-defined]
                if not _within(read, current.body):
                    return True
            child, current = current, getattr(current, "parent", None)
        return False

    def _leaves(self, guard: Any) -> bool:
        """Whether an early-exit guard's exiting arm leaves the function: a return, or a raise no try or with holds.

        Enough for the guards guards_of gives (pathcond's rule): an exit ``if`` is an earlier statement of a block
        that holds the call, so a try or with whose body holds the ``if`` holds the call too (a raise before the
        return, caught or suppressed, does not reach the call), and a break or continue in the arm targets a loop whose
        body holds the call (the call is skipped in that pass; the test, reading no name the loop binds -- else it is
        left out as in_pass --, takes the same arm in every pass).  R305 1; the shapes are locked by tests."""
        node = self.view._stmt(guard.at)
        if not isinstance(node, ast.If):
            return False
        arm = node.orelse if guard.runs_on else node.body
        if not arm:
            return False
        last = arm[-1]
        if isinstance(last, ast.Return):
            return True
        return isinstance(last, ast.Raise) and not self._in_catching(last)

    def _in_catching(self, node: ast.AST) -> bool:
        """Whether *node* sits in a try, or a with whose manager may swallow (reaching's swallowing_item): a raise
        there may not leave the function."""
        current = getattr(node, "parent", None)
        while current is not None and not isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda,
                                                                ast.Module, ast.ClassDef)):  # fmt: skip
            if _catching(current):
                return True
            current = getattr(current, "parent", None)
        return False

    def literals(self, stmt: StmtKey, rules: frozenset, exit_at: Optional[StmtKey] = None) -> list:
        """*stmt*'s guards as (test, value it runs on, the arm it fixes or None, keyed across tests), the usable ones
        only; an early exit only above *exit_at* (the call, or a callee's return: (c))."""
        out: list[tuple[Any, bool, Optional[ArmKey], bool]] = []
        try:
            guards = self.view.guards_of(stmt)
        except ViewError:
            return out
        for guard in guards:
            node = self.view._stmt(guard.at)
            in_pass = self._bound_in_its_loop(node, guard.test)  # read a name its loop binds: within its pass only
            if guard.exit:
                if "c" not in rules or stmt != exit_at or not self._leaves(guard) or in_pass:
                    continue
                out.append((guard.test, guard.runs_on, None, True))
                continue
            if "a" not in rules:
                continue
            arm = None if in_pass else ArmKey(guard.at, "body" if guard.runs_on else "orelse")
            out.append((guard.test, guard.runs_on, arm, not in_pass))
        return out

    # --- the rule ---

    def infeasible(self, reader: "_Reader", rules: frozenset, top: int, upto: Optional[int] = None) -> bool:
        """Whether the chain *reader* read cannot hold: in each call context apart (R299 2) -- the run's own function
        (*top*: its context's id) with the call, and each callee read with its return -- the literals of (a) / (c),
        (b)'s skipped writes, one test met both ways, a test truth decides against, a disjunction false.  With
        *upto*, the chain's first *upto* choices only, with what the run read before its next one: every chain
        sharing them holds their constraints, so where they cannot hold, none of those chains can."""
        made = len(reader.taken) if upto is None else upto
        chosen = reader.picks[:made]
        contexts = {context: one for context, one in reader.contexts.items() if one[4] <= made}
        by_context: dict[int, list] = {}  # per context, each place with its pass
        for binding, context, at, passes in reader.visited:
            if at <= made:
                by_context.setdefault(context, []).append((binding.stmt, passes))
        exits: dict[int, Optional[StmtKey]] = {top: self.call}
        for context, (_def, _constants, returned_at, _handed, _at) in contexts.items():
            exits[context] = returned_at
        for context, place in exits.items():
            if place is not None:
                by_context.setdefault(context, []).append((place, ()))
        reads = [one for one in reader.reads if one[5] <= made]
        took = {key: value for key, (value, at) in reader.took.items() if at <= made}
        picks: dict[int, list] = {}
        for pick in chosen:
            if len(pick[0]) > 4:
                picks.setdefault(pick[0][4], []).append(pick)
        taken = {key[1] for key, option, _options in chosen if key[0] == "default" and option is True}
        defaults = {name: one for name, one in reader.defaults.items() if name in taken}
        for context, places in by_context.items():
            def_, handed = (contexts[context][0], contexts[context][1]) if context in contexts else (
                reader.hooks.run, defaults)  # fmt: skip
            values = _Values([one for one in reads if one[3] == context],
                             {key[1]: value for key, value in took.items() if key[2] == context})
            if self._context_infeasible(reader, rules, places, picks.get(context, []), exits.get(context), handed,
                                        def_, values):  # fmt: skip
                return True
        return False

    def _context_infeasible(self, reader: "_Reader", rules: frozenset, places: list, picks: list,
                            exit_at: Optional[StmtKey], handed: dict, def_: Optional[DefKey],
                            values: Optional["_Values"] = None) -> bool:  # fmt: skip
        literals: list[tuple[Any, bool, Optional[ArmKey], bool]] = []  # (test, value, arm fixed, keyed across tests)
        origins: list[Optional[tuple]] = []  # per literal: (the place it guards, the place's pass), or None
        given: list[Optional[tuple]] = []  # per literal: what its pass position gives (_skipped_in_pass), or None
        disjunctions: list[E.Expr] = []
        for place, passes in dict.fromkeys(places):
            got = self.literals(place, rules, exit_at)
            literals.extend(got)
            origins.extend([(place, passes)] * len(got))
            given.extend([None] * len(got))
        if "b" in rules:
            for key, chosen, options in picks:
                if not (isinstance(chosen, Binding) or chosen is _COVER or chosen is None and key[-1] == "pass"):
                    continue  # None of a pass key: the pass's start (chosen_write); _COVER: the passes covered
                read = self.view.statement_of(key[2]) if key[0] == "read" else key[2]
                for skipped in options:
                    if skipped == chosen or not isinstance(skipped, Binding):
                        continue
                    within = self._skipped_in_pass(reader, chosen, skipped, read)
                    if within is not None and within[1] is not None:
                        # a pass the outer chain unrolled: its one guard judged with the pass's values, apart from
                        # the chain's arms and keys (another pass may take the other arm)
                        if len(within[0]) == 1:
                            literals.append((within[0][0][0], not within[0][0][1], None, False))
                            origins.append(None)
                            given.append(within[1])
                        continue
                    found = within[0] if within is not None else (
                        self._skipped(chosen, skipped, read) if isinstance(chosen, Binding) else None)  # fmt: skip
                    if found is None:
                        continue
                    if len(found) == 1:
                        test, runs_on, arm, keyed = found[0]
                        flipped = None if arm is None else ArmKey(arm.stmt, "orelse" if arm.part == "body" else "body")
                        literals.append((test, not runs_on, flipped, keyed))
                        origins.append(None)
                        given.append(None)
                    else:
                        disjunctions.append(E.UnaryOp("Not", E.BoolOp("And", tuple(self._literal(t, v) for t, v, _a, _k in found))))
        if "a" in rules:
            for key, chosen, options in picks:
                if key[0] == "if-expression" and key[2] is not None:
                    # the value an if-expression's choice took: its test, as the arm of an if would say (3.2b (a))
                    in_pass = self._bound_in_its_loop(self.view._stmt(self.view.statement_of(key[2])), key[2])
                    literals.append((key[2], chosen is options[0], None, not in_pass))
                    origins.append(None)
                    given.append(None)
        fixed: dict = {}  # each literal's test as written, for truth's atoms
        positive: dict = {}  # each literal over its positive form, for one test met both ways
        atoms: dict = {}  # each keyed literal that is no `and` / `or`, over its positive form: a compound's leaves (R4)
        flipped_ne: set = set()  # the keys a `!=` was written into (R293 4: noted where it decides)
        for (test, value, _arm, keyed), origin in zip(literals, origins, strict=True):
            if not keyed and origin is None:
                continue  # a test in a loop over a name the loop binds, met apart from a place: no pass to key it by
            written = self.view.expr_of(test)
            why = self.keyed(written)
            if why is not None:
                self.keyless[why] = self.keyless.get(why, 0) + 1
                continue  # no key: unknown (3.2b (a); R293 / R294 / R295)
            expr, held = _positive(written, value)
            # a test in a loop over a name the loop binds is one atom within one pass (R300 (ii)): its key holds the
            # pass (the context is this call's)
            key = E.atom_key(expr) if keyed else (E.atom_key(expr), "pass", origin[1] if origin else None)
            ne = isinstance(written, E.Compare) and written.ops == ("NotEq",) and expr is not written
            if key in positive and positive[key] is not held:
                if ne or key in flipped_ne:
                    reader.noted.append(ASSUMED + "!= against a builtin constant is not ==")
                return True  # one test, both ways, on one chain
            positive[key] = held
            if ne:
                flipped_ne.add(key)
            if keyed:
                fixed[E.atom_key(written)] = value
                if not _compound(written):
                    atoms[E.atom_key(expr)] = held
        env = _ChainEnv(self.view, [arm for _t, _v, arm, _k in literals if arm is not None], handed, def_,
                        values.took if values is not None else None, self.unknown_in)  # fmt: skip
        for (test, value, _arm, _keyed), origin, position in zip(literals, origins, given, strict=True):
            pins = self._pins(test, origin, values.reads) if values is not None and origin is not None else {}
            written = _premised(self.view.expr_of(test), self._premise_at(test, position, pins))
            if position is not None:
                answer = _decided(written, env.passing(position[0]))  # the loop's other names: unknown in a pass
                if answer is not UNKNOWN and answer is not value:
                    return True
                continue
            if _compound(written):
                # an `and` / `or` (an exit guard `if a is None and b is None: return`): judged three-valued over the
                # chain's other literals' atoms, its leaves over their positive form -- the chain's facts, not a
                # derived value (R4; spec 7.6 3.2b as written)
                leaves, ne = _positive_leaves(written)
                answer = truth(leaves, atoms, env.pinned(pins) if pins else env).value
                if answer is not UNKNOWN and answer is not value:
                    if ne:
                        reader.noted.append(ASSUMED + "!= against a builtin constant is not ==")
                    return True
                continue
            answer = _decided(written, env.pinned(pins) if pins else env)
            if answer is not UNKNOWN and answer is not value:
                return True
        for one in disjunctions:
            if truth(one, fixed, env).value is False:
                return True
        return False

    def _premise_at(self, test: Span, position: Optional[tuple], pins: dict) -> dict:
        """The values *test*'s pass position gives the names it reads (spec 7.4 v0.43.2's premise; R1 / R3): a pass
        reader's premise, or *position*'s (loop, premise, exact) -- a premise name the pass may write before the test
        left out (the pass start's value no longer holds there); *exact*: the value the chain took for the name it
        read after the test, no write between (spec 7.4: each pass's tests read with that pass's value) -- then the
        writes the chain took for a name in the test's pass (*pins*) over both."""
        loop = self.unknown_in if position is None else position[0]
        premise = {**self.premise, **(position[1] if position is not None else {})}
        if loop is not None and premise:
            at = self.view._stmt(self.view.statement_of(test))
            premise = {name: one for name, one in premise.items() if not _written_before(loop, name, at)}
        if position is not None:
            premise.update(position[2])
        return {**{name: one for name, one in premise.items() if name not in pins}, **self._appended(pins)}

    def _appended(self, pins: dict) -> dict:
        """The names a test reads through the write the chain took for them in its pass, where that write appends a
        text known non-empty (`sqlP += f"SELECT ..."`): non-empty there (R3; spec 7.4 v0.43.2, a pass's tests read
        with that pass's value)."""
        out: dict = {}
        for name, binding in pins.items():
            node = self.view._binder(binding.stmt) if isinstance(binding, Binding) else None
            if (isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Add) and isinstance(node.target, ast.Name)
                    and node.target.id == name and _appends_text(node.value)):  # fmt: skip
                out[name] = ("empty", False)
        return out

    def _pins(self, test: Span, origin: tuple, reads: Sequence) -> dict:
        """The write each name *test* reads holds there, where the chain read that name in the same pass at a
        statement the test's ``if`` holds -- no loop between, and nothing in that ``if`` rebinding the name but the
        read's own statement (R300 (iii)): name -> the write the chain took."""
        _place, passes = origin
        node = self.view._stmt(self.view.statement_of(test))
        if not isinstance(node, ast.If):
            return {}
        names = {one.id for one in _names(self.view.expr_of(test))}
        out: dict = {}
        clashed: set = set()
        for name, at, write, _context, at_passes, _made in reads:
            if name not in names or at_passes != passes:
                continue
            read = self.view._stmt(at)
            if not _held_in_pass(node, read) or _rebound_in(node, name, read):
                continue
            if name in out and out[name] != write:
                clashed.add(name)  # two writes read for one name in one pass: say nothing of it
            out[name] = write
        return {name: write for name, write in out.items() if name not in clashed}

    def _literal(self, test: Span, value: bool) -> E.Expr:
        expr = self.view.expr_of(test)
        return expr if value else E.UnaryOp("Not", expr)

    def _skipped(self, chosen: Binding, skipped: Binding, read: StmtKey) -> Optional[list]:
        """What reading *chosen* at *read* says about *skipped*, another write reaching the read (3.2b (b)): the way
        from *chosen* to the read avoided it, so not all of its own guards below the ones it shares with *chosen*
        held -- or None where nothing may be said (not between the two, in a loop / try / with body, no guard)."""
        node = self.view._binder(skipped.stmt)
        if not isinstance(node, ast.stmt):
            return None  # a `:=` or an except's name: what keeps it from running is not the guards of a statement alone
        if self._in_loop_or_guarded_body(node, (ast.For, ast.AsyncFor, ast.While)):
            return None  # a loop that may run zero times, or another pass
        if self._cut_away_from(node, self.view._stmt(read)) or _behind_no_test(node, self.view._stmt(read)):
            return None  # an exception may cut the way before it and still reach the read; or no `if` lets it run
        try:
            if self.view.cannot_pass([skipped.stmt], read, start=chosen.stmt):
                return None  # it runs before *chosen* or on no way from it to the read: overwritten, it says nothing
        except ViewError:  # the views cannot place it: say nothing (sound); any other error surfaces, counted
            return None
        own = [one for one in self.literals(skipped.stmt, frozenset({"a"})) if one[3]]  # keyed ones only
        shared = set(self.literals(chosen.stmt, frozenset({"a"})))
        below = [one for one in own if one not in shared]
        return below or None

    def _skipped_in_pass(self, reader: "_Reader", chosen: Any, skipped: Binding,
                         read: StmtKey) -> Optional[tuple[list, Optional[tuple]]]:
        """3.2b (b) within one pass of a loop (R1's later position; design_changes.md's row "(b) within a pass", built
        now a reader needs it): the chain read *read*, in the loop's body, from no write of the name in this pass --
        a pass reader's start (*chosen* None), or in a chain that unrolls the loop (UNKNOWN_PASSES) a write from before
        the loop, from the pass before (after the read in the body, by the back edge) or the covered passes
        (_COVER); so *skipped*, a write of this pass's body before the read (no inner loop between), had a guard not
        holding in this pass: (its guards not shared with the read, the pass position) -- the position None in a
        pass reader (its own premise), else (loop, the later-pass premise where a pass ran before, {name: the value
        *chosen* holds}).  None where any of that is not so."""
        skip_node, read_node = self.view._binder(skipped.stmt), self.view._stmt(read)
        if not isinstance(skip_node, ast.stmt):
            return None  # as in _skipped
        loop = self.unknown_in if self.unknown_in is not None else _loop_holding(read_node)
        body = getattr(loop, "body", None)
        if loop is None or body is None or not (_within(skip_node, body) and _within(read_node, body)):
            return None
        if _loop_holding(skip_node) is not loop or _loop_holding(read_node) is not loop:
            return None
        if not skipped.stmt.line < read.line or self._cut_away_from(skip_node, read_node) or _behind_no_test(
                skip_node, read_node):  # fmt: skip
            return None
        position: Optional[tuple] = None
        if self.unknown_in is not None:
            if chosen is not None and (not isinstance(chosen, Binding)
                                       or _within(self.view._binder(chosen.stmt), body) and _before(chosen.stmt, read)):
                return None  # a write of this pass: what it says is (b)'s own rule, not this one
        elif chosen is _COVER:
            position = (loop, reader.pass_premises(loop)[1], {})
        elif isinstance(chosen, Binding):
            node = self.view._binder(chosen.stmt)
            back = _within(node, body)
            if back and _before(chosen.stmt, read):
                return None  # a write of this pass: (b)'s own rule
            value = _written_value(node, skipped.name)
            position = (loop, reader.pass_premises(loop)[1] if back else {},
                        {skipped.name: value} if value is not None else {})  # fmt: skip
        else:
            return None
        own = self.literals(skipped.stmt, frozenset({"a"}))
        shared = set(self.literals(read, frozenset({"a"})))
        below = [one for one in own if one not in shared]
        return (below, position) if below else None


def _catching(node: ast.AST) -> bool:
    """A ``try``, or a ``with`` whose manager may swallow (core reaching's swallowing_item: the one predicate R313 4
    asks both to read) -- where a raise in the body may not leave the statement."""
    if isinstance(node, ast.Try):
        return True
    return isinstance(node, (ast.With, ast.AsyncWith)) and swallowing_item(node) is not None


def _cut(pruner: "_Pruner", reader: _Reader, plan: list, top: int) -> Optional[int]:
    """The first of the chain's prefixes whose constraints cannot all hold (3.2b): no execution realizes a chain
    sharing it, so the chain is dropped and no other option past it is walked.  The prefixes *plan* holds held on the
    run that pushed it."""
    if not (reader.picks and PRUNE):
        return None
    return next((made for made in range(len(plan), len(reader.taken) + 1)
                 if pruner.infeasible(reader, PRUNE, top, upto=made)), None)  # fmt: skip


def _passes_items(part: object) -> bool:
    """Whether a key's *part* is a passes tuple (chosen_write's: (loop id, passes back) pairs)."""
    return (isinstance(part, tuple) and bool(part)
            and all(isinstance(one, tuple) and len(one) == 2 and all(type(x) is int for x in one) for one in part))


def _push(pending: list, reader: _Reader, plan: list, cut: Optional[int]) -> None:
    """The run's choices past *plan*, up to *cut*: their other options, depth first."""
    walked = len(reader.taken) if cut is None else cut
    for at in range(walked - 1, len(plan) - 1, -1):
        for other in range(reader.options[at] - 1, 0, -1):
            pending.append([*reader.taken[:at], other])


def renderings(
    view: object, text: Span, hooks: Hooks, *, hops: int = RETURN_HOPS, bound: int = EVERY_CAP
) -> Rendered:
    """The texts the expression at *text* may hold, as style ``sql`` Templates: one per chain of bindings (b1b), each
    chain one run of the reader, every run walked depth first over the choices it meets.  Past *bound* texts,
    unknown with ``set-bound`` (spec 7.6).  A shape still read as several (b1b's later parts) answers no template,
    ``complete`` False and why ``several``.  A drawn answer's why holds its notes (:data:`VIEW_ERROR`,
    :data:`ASSUMED`), complete still true.  Two chains giving one text give it once, the first met kept."""
    expr = view.expr_of(text)  # type: ignore[attr-defined]
    try:
        call: Optional[StmtKey] = view.statement_of(text)  # type: ignore[attr-defined]
    except ViewError:
        call = None
    pruner = _Pruner(view, hooks.run, call, hooks.name_types)
    found: dict[str, T.SqlTemplate] = {}
    zero: dict[str, T.SqlTemplate] = {}
    notes: dict[str, None] = {}
    pending: list[list[int]] = [[]]
    runs = 0
    shared: dict = {_PRUNER: pruner}  # what every run reads alike (a pass's texts), read once; the call's pruner
    while pending:
        plan = pending.pop()
        reader = _Reader(view, hooks, hops, plan=plan, shared=shared)
        top: dict = {}
        try:
            template = reader.text(expr, 0, top)
        except Several as several:
            return Rendered((), False, (f"several: {several.args[0]}", f"several kind: {several.kind}"))
        runs += 1
        if runs > bound * 8:  # every chain walked counts, a dropped one too
            return Rendered((), False, (SET_BOUND, RUNS_BOUND))
        cut = _cut(pruner, reader, plan, id(top))
        _push(pending, reader, plan, cut)
        notes.update(dict.fromkeys(reader.noted))  # a dropped chain's notes too: an assumption that decided it
        if cut is not None:
            continue
        if reader.zero_pass:
            zero.setdefault(T.reading(template).text, template)
            continue
        found.setdefault(T.reading(template).text, template)
        if reader.used_repeat:  # the same chain with its repeat parts' loops at zero passes: the exemption's reading
            again = _Reader(view, hooks, hops, plan=list(reader.taken), zero_mode=True, shared=shared)
            try:
                zeroed = again.text(expr, 0, {})
                zero.setdefault(T.reading(zeroed).text, zeroed)
            except Several:
                pass
        if len(found) > bound:
            return Rendered((), False, (SET_BOUND,))
    return Rendered(tuple(found.values()), True, tuple(notes), tuple(one for text, one in zero.items() if text not in found))


@dataclass
class _CoverState:
    """What the cover's runs have found: the (choice, option) pairs a kept chain took, and those a greedy run took
    and lost (the run dropped) -- left for the targeted search."""

    covered: set = field(default_factory=set)
    lost: set = field(default_factory=set)

    def wants(self, pair: tuple) -> bool:
        return pair not in self.covered and pair not in self.lost


@dataclass(frozen=True)
class Covered:
    """What :func:`cover` answers past set-bound: some texts, never every one (``complete`` False), each (choice,
    option) pair a feasible chain was found taking drawn in at least one; and the pairs counted three ways (R309 1):
    covered, not found within COVER_SEARCH chains (which says nothing of their feasibility), cut by the cap.  The
    counts are the pairs of the choices met (R311 2): a choice reachable only behind an option never found is never
    met, so it is in none of the three."""

    templates: tuple[T.SqlTemplate, ...]
    why: tuple[str, ...]
    covered: int = 0
    not_found: int = 0
    cut: int = 0
    complete: bool = False


def cover(view: object, text: Span, hooks: Hooks, *, hops: int = RETURN_HOPS, cap: int = COVER_CAP,
          search: int = COVER_SEARCH, bound: int = EVERY_CAP) -> Covered:  # fmt: skip
    """The covering read past set-bound (design 3.3, b1c; today's sqleval.cover): texts in which each (choice,
    option) pair the bounded search finds a kept chain taking shows up at least once, the others counted (Covered;
    spec v0.43.1) -- not every combination, at most *cap*, drawn only from chains the same pruning keeps.  A greedy
    pass first: each choice takes its first option not yet covered nor lost, a kept chain covering what it took, a
    dropped one losing what it took new.  Then, for each pair still open, a targeted search: the pair forced
    wherever its choice is met, the other choices walked depth first with the same pruning, up to *search* chains --
    first from the choices a run made up to where it met that choice (a chain known to reach it), then from the
    start.  Pairs are known as the runs meet their choices, in the order met."""
    expr = view.expr_of(text)  # type: ignore[attr-defined]
    try:
        call: Optional[StmtKey] = view.statement_of(text)  # type: ignore[attr-defined]
    except ViewError:
        call = None
    pruner = _Pruner(view, hooks.run, call, hooks.name_types)
    state = _CoverState()
    met: dict[tuple, int] = {}  # each choice's key -> how many options, in the order met
    reach: dict[tuple, list] = {}  # each choice's key -> the choices a run made before it met it
    found: dict[str, T.SqlTemplate] = {}
    notes: dict[str, None] = {}
    shared: dict = {_PRUNER: pruner}  # the call's pruner, for a pass's ways (R2)
    runs = 0

    def run(plan: list, forced: Optional[tuple]) -> tuple[_Reader, T.SqlTemplate, dict]:
        top: dict = {}
        reader = _Reader(view, hooks, hops, plan=plan, shared=shared, cover_state=None if forced else state,
                         forced=forced, top_id=id(top))  # fmt: skip
        template = reader.text(expr, 0, top)
        for at, (key, _picked, n) in enumerate(reader.stable_picks):  # one per choice met: taken's own order
            met.setdefault(key, n)
            reach.setdefault(key, list(reader.taken[:at]))
        notes.update(dict.fromkeys(reader.noted))
        return reader, template, top

    def take(reader: _Reader, template: T.SqlTemplate) -> None:
        state.covered.update((key, picked) for key, picked, _n in reader.stable_picks)
        if len(found) < cap:
            found.setdefault(T.reading(template).text, template)

    try:
        while len(found) < cap and runs < bound * 8:  # the greedy pass, while a run finds or loses a pair
            before = (len(state.covered), len(state.lost))
            reader, template, top = run([], None)
            runs += 1
            new = [(key, picked) for key, picked, _n in reader.stable_picks if (key, picked) not in state.covered]
            if _cut(pruner, reader, [], id(top)) is None and not reader.zero_pass:
                take(reader, template)
            else:
                state.lost.update(new)
            if (len(state.covered), len(state.lost)) == before:
                break
        not_found = cut = 0
        done: set = set()
        while True:  # the targeted search, each pair still open, in the order its choice was met
            open_ = [(key, option) for key, n in met.items() for option in range(n)
                     if (key, option) not in state.covered and (key, option) not in done]
            if not open_:
                break
            for pair in open_:
                done.add(pair)
                if pair in state.covered:
                    continue
                if len(found) >= cap:
                    cut += 1
                    continue
                pending: list[list[int]] = [[], reach[pair[0]]] if reach.get(pair[0]) else [[]]
                tries = 0
                hit = False
                while pending and tries < search:
                    plan = pending.pop()
                    reader, template, top = run(plan, pair)
                    tries += 1
                    dropped = _cut(pruner, reader, plan, id(top))
                    _push(pending, reader, plan, dropped)
                    if dropped is None and not reader.zero_pass and any(
                            (key, picked) == pair for key, picked, _n in reader.stable_picks):  # fmt: skip
                        take(reader, template)
                        hit = True
                        break
                if not hit:
                    not_found += 1
    except Several as several:
        return Covered((), (f"several: {several.args[0]}", f"several kind: {several.kind}"))
    covered = sum(1 for key, n in met.items() for option in range(n) if (key, option) in state.covered)
    return Covered(tuple(found.values()), (COVER, *notes), covered, not_found, cut)


Result = Union[Rendered]
