"""The panda layer of 7.6b's texts (the map's design_76b.md 3.4; spec v0.43 7.6): what core's renderings are told
about PanDA's code, and the texts a runner call runs in the shape the statement records read.

- The text a runner call runs: its first argument (or a stored statement's, :class:`sqleval.DeferredCall`), less a
  tracing tag it ends in -- ``execute(sql + comment)`` runs ``sql`` where ``comment`` can be nothing but
  a comment (:meth:`TextsReader.tail_rests`), and the whole argument where it may be more.
- The IN-list helper's placeholders (today's ``sql.in_lists`` / ``all_in_lists``): a name the run's function holds
  the helper's placeholders in reads as the placeholder bind (``:stat__in``), and a list written out by hand reads
  its ``",".join(...)`` as its own; each a literal at the statement that builds it.
- A call's targets: the CallSite records' (``Sites.found``), with each target's ``via``.

The build reads it since 7.6b's switch (1): the statement records take :meth:`TextsReader.records_texts`.  Until
the trim (switch (3)) the differential check read :meth:`TextsReader.texts_at` against today's
``SqlStandIns.texts_at``, which the trim removed.
"""

from __future__ import annotations

import ast
import re
from dataclasses import replace
from typing import Any, NamedTuple, Optional

from bamboo.codemap.core import expr as E
from bamboo.codemap.core import texts as T
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.evaluator.renderings import (
    COVER,
    COVER_CAP,
    EVERY_CAP,
    SET_BOUND,
    Covered,
    Hooks,
    Rendered,
    cover,
    renderings,
)
from bamboo.codemap.core.keys import (
    Binding,
    DefKey,
    Module,
    OutsideType,
    SiteKey,
    Span,
    StmtKey,
)
from bamboo.codemap.panda import columnmethods, sql, sqleval
from bamboo.codemap.panda.movers import FILLED_STAYS
from bamboo.codemap.panda.tagvalues import Origins, TagValues, only_comment
from bamboo.codemap.sql.holes import begins_at


class Built(NamedTuple):
    """One text a call runs, in the shape of the texts stand-in's ``Build`` (gone at the trim) plus each stretch's
    kind, why each hole is one, and the premises that reading its comments stands on (panda.tagvalues)."""

    reading: str
    pieces: tuple[tuple[int, int, str, Optional[Span]], ...]
    via: tuple[StmtKey, ...]
    holes: tuple[str, ...] = ()
    rests: tuple[str, ...] = ()


class Added(NamedTuple):
    """What a def adds to the statement it is handed (:meth:`TextsReader.added`): comments, which stand on *rests*, and
    *more* where something else may stand behind it."""

    rests: tuple[str, ...]
    more: bool


#: How a part that can only be a comment is written, and what the code fills inside a comment: neither is a hole of the
#: statement's, so no reader of the text looks for one there.
COMMENT, INSIDE = "/*...*/", "..."
IN_QUOTES = "a comment's text where no comment stands"
#: A quoted text, a comment to the line's end, a closed comment, a quote left open.
_REGION = re.compile(r"'(?:[^']|'')*'|\"[^\"]*\"|--[^\n]*|/\*.*?\*/|['\"].*", re.S)


#: What may come before a statement's leading keyword: blanks and comments.
_LEADING = re.compile(r"(?:\s+|/\*.*?\*/|--[^\n]*(?:\n|$))*", re.S)


def says_text(built: Built) -> bool:
    """Whether *built*'s leading keyword is literal text: past blanks, comments and the repeat marks T.reading writes
    (in no stretch), its first character is in a literal stretch.  The reading holds literal stretches, holes
    (``{}``), and three marks (R714): REPEAT_OPEN and REPEAT_CLOSE around a repeated part, stepped over -- the pass is
    the text (``for tableName in tables: sqlP += f"SELECT ..."``, task_standalone_module 1493); a repeat with no
    alternatives (OPEN then CLOSE: any text), read as a hole; a listed repeat's joiner, between passes, at the start
    only after a pass that wrote nothing, and then in no stretch: not literal.  A hole there -- holes only, a hole
    and a comment (``{} /* DBProxy.... */``, job_complex_module 4607), a hole and its tail -- says nothing of which
    statement the call runs (:meth:`TextsReader.records_texts`; R703, R713, R714)."""
    text, at = built.reading, 0
    while True:
        leading = _LEADING.match(text, at)
        at = leading.end() if leading is not None else at
        if text.startswith(T.REPEAT_OPEN + T.REPEAT_CLOSE, at):
            return False
        if text[at : at + 1] in (T.REPEAT_OPEN, T.REPEAT_CLOSE) and at < len(text):
            at += 1
            continue
        return any(kind == "literal" and start <= at < end for start, end, kind, _span in built.pieces)


def classes_by_name(trees: dict) -> dict[str, DefKey]:
    """The corpus's module-level classes by name, one DefKey a name; a name two classes share is left out."""
    found: dict[str, list[DefKey]] = {}
    for module, tree in trees.items():
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                found.setdefault(node.name, []).append(DefKey(module, node.name))
    return {name: keys[0] for name, keys in found.items() if len(keys) == 1}


class TextsReader:
    """The texts each runner call of the corpus runs, read by core's renderings over one FlowView and the CallSite
    records."""

    def __init__(self, view: Any, sites: Any, types: Optional[Any] = None, order: Optional[Any] = None,
                 origins: Optional[Origins] = None) -> None:  # fmt: skip
        """*types*: the build's mypy answers (``Types.receiver_classes``: a Span to the classes of its value), which
        decide whether a Name atom keeps one key across two tests (R294 / R295); without them no Name atom does.
        *order*: the classes' orders as the build reads them (``core.bases.ClassBases.order``), for the column
        census.  *origins*: where a value handed into a def, or read off its module or object, was put; without it no such
        value is read as a comment."""
        self.view = view
        self._tags = TagValues(origins, self._callees) if origins is not None else None
        self._types = types
        #: The last texts_at's readings of a loop at zero passes, never drawn (3.3): the Python check's exemption.
        self.zero_passes: list[Built] = []
        #: The runner calls with a text in which a statement may begin at a hole, by place, and that text.
        self.beginning: dict[str, str] = {}
        self.templates: list[T.SqlTemplate] = []
        self.zero_templates: list[T.SqlTemplate] = []
        #: The last cover_at's answer (its texts and the pairs counted three ways, R309 1).
        self.covered: Optional[Covered] = None
        self._targets: dict[SiteKey, list[tuple[DefKey, str]]] = {}
        for site in sites.found:
            for outcome in site.outcomes:
                for target in outcome.targets:
                    held = self._targets.setdefault(site.site, [])
                    if (target.def_, target.via) not in held:  # one def placed for several classes: one target
                        held.append((target.def_, target.via))
        #: Each call site's targets with the classes each runs as (the CallSite records'), for the column methods.
        self._runs_as: dict[SiteKey, list[tuple[DefKey, tuple[DefKey, ...]]]] = {}
        for site in sites.found:
            for outcome in site.outcomes:
                for target in outcome.targets:
                    pairs = self._runs_as.setdefault(site.site, [])
                    if (target.def_, tuple(target.runs_as)) not in pairs:
                        pairs.append((target.def_, tuple(target.runs_as)))
        #: The spec classes' column methods, answered by the census (columnmethods; M2 step 1, spec v0.45).
        self.columns = columnmethods.ColumnMethods(
            view.node_of, view.index.trees.get, classes_by_name(view.index.trees), self._column_targets,
            trees=view.index.trees, types=types, order=order,
        )

    def texts_at(self, func: ast.AST, call: ast.Call, module: Module) -> tuple[list[Built], bool, tuple[str, ...]]:
        """The texts *call* (in *func*) runs, whether they are every one, and why not."""
        text = call.args[0] if call.args else None
        if text is None:
            return [], False, ("a runner call with no text argument",)
        at = span_of(module, call if not isinstance(call, sqleval.DeferredCall) else text)
        hooks = self._hooks(func, at)
        kept, rests = self._untagged(text, module, hooks)
        if isinstance(kept, list):  # an f-string's head, less its tag: each part read, then run together
            assert isinstance(text, ast.JoinedStr)  # _untagged gives a head only for an f-string
            found = self._head(kept, text, module, hooks)
        else:
            found = renderings(self.view, span_of(module, kept), hooks)
        built = [_built_of(one, rests) for one in found.templates]
        self.zero_passes = [_built_of(one) for one in found.zero_passes]
        #: The last texts_at's templates and zero-pass templates (a reader matching texts by structure: the checks).
        self.templates, self.zero_templates = list(found.templates), list(found.zero_passes)
        return built, found.complete, found.why

    def records_texts(self, func: ast.AST, call: ast.Call, module: Module) -> tuple[list[Built], bool, str]:
        """What sqlruns.statement_records reads at a runner call (switch (1), design_76b.md 4): the texts, whether they
        are every one, and the source written for them -- texts_at's, "rendered", where they are every one; where
        texts_at answers set-bound, cover_at's covering texts, never complete, "rendered covering" (the stand-in's
        "stand-in covering" past EVERY_CAP before the switch); any other answer short of every text (no text
        argument, several) as it is, "rendered incomplete": no cover (R314 3).

        A text whose leading keyword is a hole says nothing of the statement -- the call runs a value the renderings
        know nothing of: ``statement.sql``, a mapping's item, a loaded JSON's (:func:`says_text`; R703, R713): it is
        left out, and the answer is short of every text.  Kept, it was a statement of no table and nothing
        unresolved, in a run said complete (``_read_unprocessed_inputs``' three ``{}`` and
        ``get_job_statistics_per_site_label_resource``'s ``{} /* ... */`` on each pin; the calls R699 reads as
        runs).

        A text with a hole where a statement may begin (:func:`bamboo.codemap.sql.holes.begins_at`) may run one that is
        said nowhere: its place goes into :attr:`beginning`, at which the build stops."""
        built, complete, why = self.texts_at(func, call, module)
        self._begun(built, call, module)
        said = [one for one in built if says_text(one)]
        if complete and len(said) == len(built):
            return built, True, "rendered"
        if SET_BOUND in why:
            covering, _complete, _why = self.cover_at(func, call, module)
            self._begun(covering, call, module)
            return [one for one in covering if says_text(one)], False, "rendered covering"
        return said, False, "rendered incomplete"

    def _begun(self, built: list[Built], call: ast.Call, module: Module) -> None:
        for one in built:
            if begins_at(one.reading) is not None:
                self.beginning.setdefault(f"{module.path}:{call.lineno}", " ".join(one.reading.split())[:120])

    def cover_at(self, func: ast.AST, call: ast.Call, module: Module) -> tuple[list[Built], bool, tuple[str, ...]]:
        """The covering texts of *call* past set-bound (b1c; switch (1) asks for them after texts_at answers
        set-bound): each (choice, option) pair the bounded search finds a kept chain taking in at least one, the
        others counted (renderings.Covered), at most COVER_CAP, never complete.  An f-string's head reads each
        part's cover and runs them side by side, each part's every text in at least one (_head_cover: a joined text
        combines parts the pruning never checked together)."""
        text = call.args[0] if call.args else None
        if text is None:
            return [], False, ("a runner call with no text argument",)
        at = span_of(module, call if not isinstance(call, sqleval.DeferredCall) else text)
        hooks = self._hooks(func, at)
        kept, rests = self._untagged(text, module, hooks)
        if isinstance(kept, list):
            assert isinstance(text, ast.JoinedStr)  # _untagged gives a head only for an f-string
            found = self._head_cover(kept, text, module, hooks)
        else:
            found = cover(self.view, span_of(module, kept), hooks)
        self.covered = found
        self.templates, self.zero_templates, self.zero_passes = list(found.templates), [], []
        return [_built_of(one, rests) for one in found.templates], False, found.why

    def _head_cover(self, parts: list, fstring: ast.JoinedStr, module: Module, hooks: Hooks) -> Covered:
        """An f-string head's parts, each part's cover side by side: the k-th text takes each part's k-th text (its
        last past its end), so every part's every text is in one; at most COVER_CAP.  A joined text combines choices
        of different parts the pruning never checked together (R311 3): a cover's text is per pair, not per
        execution, so this one is not drawn only from chains the pruning keeps, as each part's own texts are."""
        stmt = self.view.statement_of(span_of(module, fstring))
        carriers = (stmt,) if self.view.function_of(stmt) == hooks.run else ()
        columns: list[tuple[T.SqlTemplate, ...]] = []
        notes: dict[str, None] = {}
        counts = [0, 0, 0]
        for part in parts:
            if isinstance(part, ast.Constant):
                columns.append((T.SqlTemplate((T.Literal(str(part.value), stmt, carriers),)),))
                continue
            got = cover(self.view, span_of(module, part.value), hooks)
            if not got.templates:
                return got
            columns.append(got.templates)
            notes.update(dict.fromkeys(got.why))
            counts = [counts[0] + got.covered, counts[1] + got.not_found, counts[2] + got.cut]
        found: dict[str, T.SqlTemplate] = {}
        for index in range(min(max(len(one) for one in columns), COVER_CAP)):
            template = T.joined(*(one[min(index, len(one) - 1)] for one in columns))
            found.setdefault(T.reading(template).text, template)
        return Covered(tuple(found.values()), (COVER, *(one for one in notes if one != COVER)), covered=counts[0],
                       not_found=counts[1], cut=counts[2])  # fmt: skip

    def _head(self, parts: list, fstring: ast.JoinedStr, module: Module, hooks: Hooks) -> Rendered:
        """The f-string's parts before its tag, as today reads ``f"{sql} {comment}"`` (``f"{sql} "``)."""
        stmt = self.view.statement_of(span_of(module, fstring))
        carriers = (stmt,) if self.view.function_of(stmt) == hooks.run else ()
        combined: list[list[T.SqlTemplate]] = [[]]
        notes: dict[str, None] = {}
        for part in parts:
            if isinstance(part, ast.Constant):
                options: tuple[T.SqlTemplate, ...] = (T.SqlTemplate((T.Literal(str(part.value), stmt, carriers),)),)
            else:
                got = renderings(self.view, span_of(module, part.value), hooks)
                if not got.templates:
                    return got
                options = got.templates  # each chain of the part (b1b): every combination across the parts
                notes.update(dict.fromkeys(got.why))  # a drawn part's notes (a view error, an assumption)
            combined = [[*one, option] for one in combined for option in options]
            if len(combined) > EVERY_CAP:
                return Rendered((), False, (SET_BOUND,))
        found: dict[str, T.SqlTemplate] = {}
        for one in combined:
            template = T.joined(*one)
            found.setdefault(T.reading(template).text, template)
        return Rendered(tuple(found.values()), True, tuple(notes))

    # --- the hooks ---

    def _hooks(self, func: ast.AST, at: Span) -> Hooks:
        """What the renderings ask of the build when they read a text of *func* run at *at*: the lists its IN-list helper
        makes, the column methods, and whether a value put in from outside can only be a comment."""
        lists = sql.in_lists(func)
        joins = {id(one.join): one for one in sql.all_in_lists(func) if one.join is not None}
        hooks = Hooks(self.view.function_of(self.view.statement_of(at)), self._callees, self._known_calls(joins),
                      self._known_name(lists), self._known_unpacked(lists), self._name_types)  # fmt: skip
        return hooks if self._tags is None else replace(hooks, only_comment=self._tags.only_comment)

    def _name_types(self, span: Span) -> Optional[tuple[str, ...]]:
        """The classes of the value at *span* by qualified name (a class outside the corpus by its name, a corpus class
        or a class object by its repr, never an immutable builtin), or None where mypy gives no class (Any, unchecked)."""
        if self._types is None:
            return None
        answer = self._types(span)
        if not isinstance(answer, tuple):
            return None
        return tuple(one.fqname if isinstance(one, OutsideType) else repr(one) for one in answer)

    def _callees(self, site: SiteKey) -> list[tuple[DefKey, str]]:
        return self._targets.get(site, [])

    def _column_targets(self, site: SiteKey) -> list[tuple[DefKey, tuple[DefKey, ...]]]:
        return self._runs_as.get(site, [])

    def _known_calls(self, joins: dict):
        """A call the panda layer reads itself: the IN-list helper's join, then a spec class's column method."""
        listed = self._known_call(joins)

        def known(node: E.Call) -> Optional[T.SqlTemplate]:
            return listed(node) or self.columns.known_call(node)

        return known

    def _at(self, node: ast.AST) -> StmtKey:
        """The statement holding *node*, in *node*'s own module (an imported list's site is another module's)."""
        found: StmtKey = self.view.statement_of(self.view._span(node))
        return found

    def _known_name(self, lists: dict):
        """A name the run's function does not bind that holds an IN list's placeholders (today's ``globals``)."""

        def known(node: E.Name) -> Optional[T.SqlTemplate]:
            held = lists.get(node.id)
            return T.SqlTemplate((T.Literal(held.bind, self._at(held.site)),)) if held is not None else None

        return known

    def _known_unpacked(self, lists: dict):
        """A name the IN-list helper's placeholders are unpacked into, at the helper's statement."""

        def known(binding: Binding) -> Optional[T.SqlTemplate]:
            held = lists.get(binding.name)
            if held is None or held.join is not None:
                return None
            if self._at(held.site) != binding.stmt and not self._helper_assign(binding.stmt):
                return None
            # the name's placeholder however many helper calls bind it (today's lists by name: the last call's)
            return T.SqlTemplate((T.Literal(held.bind, binding.stmt),))

        return known

    def _helper_assign(self, stmt: StmtKey) -> bool:
        """Whether *stmt* unpacks the IN-list helper's answer (``names, var_map = get_sql_IN_bind_variables(...)``)."""
        node = self.view._stmt(stmt)
        if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)):
            return False
        called = node.value.func
        return (called.attr if isinstance(called, ast.Attribute) else getattr(called, "id", "")) == sql.IN_LIST_HELPER

    def _known_call(self, joins: dict):
        """A list written out by hand: its ``",".join(...)`` reads as its placeholder, at the join's statement."""

        def known(node: E.Call) -> Optional[T.SqlTemplate]:
            if node.span is None:
                return None
            source = self.view._expr(node.span)  # the call's own node, to match today's join by identity
            held = joins.get(id(source))
            return T.SqlTemplate((T.Literal(held.bind, self._at(source)),)) if held is not None else None

        return known

    # --- the tracing tag ---

    def tail_rests(self, func: ast.AST, text: ast.expr, module: Module) -> Optional[tuple[str, ...]]:
        """The premises it rests on that the last part of *text*, a runner call's argument in *func*, is nothing but a
        comment; None where that is not shown, and the argument is run whole.  The one answer for every reader: the
        texts here, and sqleval's runs (sql.tails_kept)."""
        kept, rests = self._untagged(text, module, self._hooks(func, span_of(module, text)))
        return rests if kept is not text else None

    def added(self, func: ast.AST, text: ast.expr, module: Module) -> Optional[Added]:
        """What *func* adds to the statement it is handed, which *text*, the argument it runs, starts with past comments
        (handedruns.added_by_name): the premises it rests on that only comments stand around it, and whether something
        else may stand behind it.  None where something else may stand before it, or that is not shown."""
        got = renderings(self.view, span_of(module, text), self._hooks(func, span_of(module, text)))
        if not got.complete or not got.templates:
            return None
        rests: set[str] = set()
        more = False
        for one in got.templates:
            at = next((n for n, part in enumerate(one.parts) if isinstance(part, T.Hole)), None)
            if at is None or only_comment(T.SqlTemplate(one.parts[:at])) is None:  # a comment filled in is not told apart
                return None
            behind = only_comment(T.SqlTemplate(one.parts[at + 1 :]))
            more |= behind is None
            rests.update(behind or ())
        return Added(tuple(sorted(rests)), more)

    def _untagged(self, text: ast.expr, module: Module, hooks: Hooks) -> tuple[Any, tuple[str, ...]]:
        """``X + tag`` -> X, and what leaving the tag out rests on, where every value of the tag is known to be only a
        comment (tagvalues.only_comment); else *text* itself: what is not known may be a condition."""
        tag_node: Optional[ast.expr] = None
        kept: Any = None
        if isinstance(text, ast.BinOp) and isinstance(text.op, ast.Add):
            kept, tag_node = text.left, text.right
        elif isinstance(text, ast.JoinedStr) and not any(
                isinstance(one, ast.Constant) and isinstance(one.value, str) and one.value.strip()
                for one in text.values):  # fmt: skip
            # f"{sql} {comment}": an f-string whose literal parts are only blanks runs its interpolations but the last
            interpolated = [i for i, one in enumerate(text.values) if isinstance(one, ast.FormattedValue)]
            if len(interpolated) > 1:
                last = text.values[interpolated[-1]]
                assert isinstance(last, ast.FormattedValue)
                kept, tag_node = list(text.values[: interpolated[-1]]), last.value
        if tag_node is not None:
            tag = renderings(self.view, span_of(module, tag_node), hooks)
            told = [only_comment(one) for one in tag.templates]
            if tag.complete and told and None not in told:
                return kept, tuple(sorted({key for one in told for key in one or ()}))
        return text, ()


def _built_of(template: T.SqlTemplate, rests: tuple[str, ...] = ()) -> Built:
    """*template* in the shape the statement records read.  *rests*: what leaving out the tag after it stands on."""
    holes = tuple(part.why for part in template.parts if isinstance(part, T.Hole))
    built = _settled(T.reading(template), holes, _comment_rests(template.parts))
    return built._replace(rests=tuple(sorted({*built.rests, *rests}))) if rests else built


def _comment_rests(parts: tuple[T.Part, ...]) -> set[str]:
    """The premises that *parts*' comments not read rest on."""
    rests: set[str] = set()
    for part in parts:
        if isinstance(part, T.Repeat):
            for one in (*part.first, *part.alternatives):
                rests |= _comment_rests(one)
        elif isinstance(part, T.Literal):
            rests.update(part.comment or ())
    return rests


def _settled(read: T.Reading, holes: tuple[str, ...], comment_rests: set[str]) -> Built:
    """*read* as the records hold it.  A part that can only be a comment is :data:`COMMENT` where the statement takes one,
    and the hole it was in a quoted text, after a ``--`` or inside another comment, which its end would close.  A hole inside a
    closed comment of the text is :data:`INSIDE`: no part of the statement, while it does not end the comment."""
    regions = [one.span() for one in _REGION.finditer(read.text)]
    closed = [(start, end) for start, end in regions if read.text.startswith("/*", start)
              and T.COMMENT not in read.text[start:end]]  # fmt: skip

    def inside(piece: T.Piece, stretches: list[tuple[int, int]]) -> bool:
        return any(start < piece.end and piece.start < end for start, end in stretches)

    whys = iter(holes if len(holes) == sum(piece.kind == "hole" for piece in read.pieces) else ())
    text, at, moved = "", 0, 0
    pieces: list[tuple[int, int, str, Optional[Span]]] = []
    told: list[Optional[str]] = []
    rests: set[str] = set()
    for piece in read.pieces:
        written, kind, span = read.text[piece.start : piece.end], piece.kind, piece.span
        why = next(whys, None) if kind == "hole" else None
        if kind == "comment" and inside(piece, regions):
            written, kind, span, why = T.HOLE, "hole", None, IN_QUOTES if holes else None
        elif kind == "comment":
            written, kind = COMMENT, "literal"
            rests |= comment_rests
        elif kind == "hole" and inside(piece, closed):
            written, kind = INSIDE, "literal"
            rests.add(FILLED_STAYS)
        text += read.text[at : piece.start] + written
        start = piece.start + moved
        moved += len(written) - (piece.end - piece.start)
        pieces.append((start, piece.end + moved, kind, span))
        at = piece.end
        if kind == "hole":
            told.append(why)
    changed = text + read.text[at:]
    if changed == read.text:
        return Built(read.text, tuple((one.start, one.end, one.kind, one.span) for one in read.pieces), read.via, holes)
    return Built(changed, tuple(pieces), read.via, tuple(one for one in told if one) if all(told) else (),
                 tuple(sorted(rests)))  # fmt: skip
