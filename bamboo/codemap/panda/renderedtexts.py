"""The panda layer of 7.6b's texts (the map's design_76b.md 3.4; spec v0.43 7.6): what core's renderings are told
about PanDA's code, and the texts a runner call runs in the shape the statement records read.

- The text a runner call runs: its first argument (or a stored statement's, :class:`sqleval.DeferredCall`), less a
  tracing tag it ends in -- ``execute(sql + comment)`` runs ``sql`` (today's ``conventions["tracing_tag"]``, read
  where the tag carries no SQL: only holes, comments and blanks).
- The IN-list helper's placeholders (today's ``sql.in_lists`` / ``all_in_lists``): a name the run's function holds
  the helper's placeholders in reads as the placeholder bind (``:stat__in``), and a list written out by hand reads
  its ``",".join(...)`` as its own; each a literal at the statement that builds it.
- A call's targets: the CallSite records' (``Sites.found``), with each target's ``via``.

Nothing here is read by the build until 7.6b's switch (1); the differential check reads :meth:`TextsReader.texts_at`
against today's ``SqlStandIns.texts_at``.
"""

from __future__ import annotations

import ast
import re
from typing import Any, NamedTuple, Optional

from bamboo.codemap.core import expr as E
from bamboo.codemap.core import texts as T
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.evaluator.renderings import Hooks, Rendered, renderings
from bamboo.codemap.core.keys import Binding, DefKey, Module, SiteKey, Span, StmtKey
from bamboo.codemap.panda import sql, sqleval

#: What a tracing tag may hold besides holes: comments and blanks (today's sqleval._SQL_COMMENT).
_SQL_COMMENT = re.compile(r"/\*.*?\*/|--[^\n]*", re.S)


class Built(NamedTuple):
    """One text a call runs, in today's ``standin_sql.Build`` shape plus each stretch's kind, and why each hole is
    one."""

    reading: str
    pieces: tuple[tuple[int, int, str, Optional[Span]], ...]
    via: tuple[StmtKey, ...]
    holes: tuple[str, ...] = ()


class TextsReader:
    """The texts each runner call of the corpus runs, read by core's renderings over one FlowView and the CallSite
    records."""

    def __init__(self, view: Any, sites: Any) -> None:
        self.view = view
        self._targets: dict[SiteKey, list[tuple[DefKey, str]]] = {}
        for site in sites.found:
            for outcome in site.outcomes:
                for target in outcome.targets:
                    held = self._targets.setdefault(site.site, [])
                    if (target.def_, target.via) not in held:  # one def placed for several classes: one target
                        held.append((target.def_, target.via))

    def texts_at(self, func: ast.AST, call: ast.Call, module: Module) -> tuple[list[Built], bool, tuple[str, ...]]:
        """The texts *call* (in *func*) runs, whether they are every one, and why not."""
        text = call.args[0] if call.args else None
        if text is None:
            return [], False, ("a runner call with no text argument",)
        stmt = self.view.statement_of(span_of(module, call)) if not isinstance(call, sqleval.DeferredCall) else (
            self.view.statement_of(span_of(module, text)))  # fmt: skip
        run = self.view.function_of(stmt)
        lists = sql.in_lists(func)
        joins = {id(one.join): one for one in sql.all_in_lists(func) if one.join is not None}
        hooks = Hooks(run, self._callees, self._known_call(joins), self._known_name(lists), self._known_unpacked(lists))
        kept = self._untagged(text, module, hooks)
        if isinstance(kept, list):  # an f-string's head, less its tag: each part read, then run together
            assert isinstance(text, ast.JoinedStr)  # _untagged gives a head only for an f-string
            found = self._head(kept, text, module, hooks)
        else:
            found = renderings(self.view, span_of(module, kept), hooks)
        built = [self._built(one) for one in found.templates]
        return built, found.complete, found.why

    def _head(self, parts: list, fstring: ast.JoinedStr, module: Module, hooks: Hooks) -> Rendered:
        """The f-string's parts before its tag, as today reads ``f"{sql} {comment}"`` (``f"{sql} "``)."""
        stmt = self.view.statement_of(span_of(module, fstring))
        carriers = (stmt,) if self.view.function_of(stmt) == hooks.run else ()
        templates: list[T.SqlTemplate] = []
        notes: dict[str, None] = {}
        for part in parts:
            if isinstance(part, ast.Constant):
                templates.append(T.SqlTemplate((T.Literal(str(part.value), stmt, carriers),)))
                continue
            got = renderings(self.view, span_of(module, part.value), hooks)
            if not got.templates:
                return got
            templates.append(got.templates[0])
            notes.update(dict.fromkeys(got.why))  # a drawn part's notes (a view error, an assumption)
        return Rendered((T.joined(*templates),), True, tuple(notes))

    # --- the hooks ---

    def _callees(self, site: SiteKey) -> list[tuple[DefKey, str]]:
        return self._targets.get(site, [])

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
            if held is None or held.join is not None or self._at(held.site) != binding.stmt:
                return None
            return T.SqlTemplate((T.Literal(held.bind, binding.stmt),))

        return known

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

    def _untagged(self, text: ast.expr, module: Module, hooks: Hooks) -> Any:
        """``X + tag`` -> X where the tag carries no SQL (today's Ref.stated with the tracing_tag convention)."""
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
            if tag.templates and all(_no_sql(one) for one in tag.templates):
                return kept
        return text

    # --- today's Build shape ---

    @staticmethod
    def _built(template: T.SqlTemplate) -> Built:
        read = T.reading(template)
        holes = tuple(part.why for part in template.parts if isinstance(part, T.Hole))
        return Built(read.text, tuple((one.start, one.end, one.kind, one.span) for one in read.pieces), read.via, holes)


def _no_sql(template: T.SqlTemplate) -> bool:
    """Whether the text is only holes, comments and blanks: a tracing tag, not part of a statement."""
    text = "".join(part.text for part in template.parts if isinstance(part, T.Literal))
    return not _SQL_COMMENT.sub("", text).strip()
