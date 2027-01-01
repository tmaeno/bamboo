"""Every text a SELECT may be sent with, by caller, with the values the map knows for it: the :class:`~.fit.Form` of
a :class:`~.book.Book`."""

from __future__ import annotations

import ast
import itertools
import re
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Optional

from .fit import Form
from .statement import Clock
from .texts import Sent, Texts
from .values import LIST, Caller, Read, spelled

#: The caller's name where not every caller is known.
NOT_KNOWN = "(a caller not known)"
#: Texts made of one text by the values and names it may hold.
MOST_VALUES, MOST_NAMES = 48, 16

_TABLE_HOLE = re.compile(
    r"(?i)((?:\bFROM|\bJOIN|,)\s*)((?:\{\w*\}\.)?\{\w*\})(?=\s|$|\))"
)
_LIST_ENDS = re.compile(
    r"(?i)\b(?:WHERE|ON|GROUP|ORDER|HAVING|UNION|FOR|LEFT|INNER|JOIN|SET)\b|[()]"
)
_WORKED_OUT = (
    ast.Name,
    ast.Constant,
    ast.Compare,
    ast.BoolOp,
    ast.UnaryOp,
    ast.List,
    ast.Tuple,
    ast.Load,
    ast.cmpop,
    ast.boolop,
    ast.unaryop,
)


def forms_of(
    end: str, texts: Texts, read: Optional[Read], op: str = "select"
) -> list[Form]:
    read = read or Read({}, [])
    sent = texts.sent(end, op)
    by: dict[Optional[tuple[str, ...]], dict[str, list[Sent]]] = {}
    for one in sent:
        by.setdefault(one.caller, {}).setdefault(one.statement.text, []).append(one)
    parts = _Parts(texts, sent)
    out: list[Form] = []
    for chain, texts_of in by.items():
        name = spelled(chain) if chain else NOT_KNOWN
        caller = read.callers.get(spelled(chain) if chain else "", Caller())
        settled = [
            Form(name, text, texts.known(ways, text)) for text, ways in texts_of.items()
        ]
        made = [
            more
            for form in settled
            if not parts.shut(form.text, caller.parameters)
            for more in _with_values(form, caller)
        ]
        tables = caller.tables or read.tables
        # a caller whose every text fell away says nothing of itself: it must not vanish
        for form in made or settled:
            out += _with_tables(form, tables)
    return out


class _Parts:
    """The lines a SELECT's texts are put together at, and the ifs round them."""

    def __init__(self, texts: Texts, sent: Sequence[Sent]):
        self.lines: dict[str, set[int]] = {}
        function = None
        for one in sent:
            self.lines.setdefault(
                one.statement.text,
                {p.span.line for p in one.statement.text_spans if p.span is not None},
            )
            function = function or one.function
        self.every = set().union(*self.lines.values()) if self.lines else set()
        self.code = texts.flow.node_of(function) if function is not None else None
        if self.code is not None:
            self.up = {
                child: node
                for node in ast.walk(self.code)
                for child in ast.iter_child_nodes(node)
            }
            self.set_here = {
                n.id
                for n in ast.walk(self.code)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
            }

    def shut(self, text: str, parameters: Mapping[str, Any]) -> bool:
        """Whether the values handed over keep a call from making this text: a part of it stands under an if they
        make false, or it lacks a part whose ifs they all make true."""
        if not parameters or self.code is None:
            return False

        def runs(test: ast.expr) -> Optional[bool]:
            return self._truth(test, parameters)

        mine = self.lines[text]
        for line in mine:
            found = self._ifs(line)
            if found and any(runs(t) is (not body) for t, body in found[1]):
                return True
        for line in self.every - mine:
            found = self._ifs(line)
            if (
                found
                and found[1]
                and isinstance(found[0], ast.AugAssign)
                and all(runs(t) is body for t, body in found[1])
                and not self._in_loop(found[0])
            ):
                return True
        return False

    def _ifs(self, line: int) -> Optional[tuple[ast.stmt, list[tuple[ast.expr, bool]]]]:
        """The statement a line stands in, and the ifs round it with whether it stands in their body."""
        blocks = (ast.If, ast.For, ast.While, ast.With, ast.Try, ast.FunctionDef)
        found = [
            n
            for n in (ast.walk(self.code) if self.code else ())
            if isinstance(n, ast.stmt)
            and not isinstance(n, blocks)
            and n.lineno <= line <= (n.end_lineno or n.lineno)
        ]
        if not found:
            return None
        ifs = []
        node: ast.AST = found[-1]
        while node is not self.code:
            parent = self.up[node]
            if isinstance(parent, ast.If):
                ifs.append((parent.test, node in parent.body))
            node = parent
        return found[-1], ifs

    def _in_loop(self, node: ast.AST) -> bool:
        while node is not self.code:
            node = self.up[node]
            if isinstance(node, (ast.For, ast.While)):
                return True
        return False

    def _truth(self, test: ast.expr, parameters: Mapping[str, Any]) -> Optional[bool]:
        """A test made of parameters and constants alone, worked out; None for any other."""
        names = {n.id for n in ast.walk(test) if isinstance(n, ast.Name)}
        if not names or names & self.set_here or not names <= set(parameters):
            return None
        if any(not isinstance(n, _WORKED_OUT) for n in ast.walk(test)):
            return None
        held = {n: parameters[n] for n in names}
        if any(_open(v) for v in held.values()):
            return None
        try:
            code = compile(ast.Expression(test), "test", "eval")
            return bool(eval(code, {"__builtins__": {}}, held))
        except Exception:  # a comparison the values do not take
            return None


def _open(value: Any) -> bool:
    """Whether a constant holds a piece the map left out."""
    if value is Ellipsis:
        return True
    return isinstance(value, (list, tuple, set)) and any(_open(v) for v in value)


def _with_values(form: Form, caller: Caller) -> Iterator[Form]:
    """The text once for each choice of the values the caller may hold; none where it needs a list that is empty."""
    choices = []
    for bind in sorted({b.lower() for b in re.findall(r":(\w+)", form.text)}):
        values = list(caller.binds[bind].held) if bind in caller.binds else []
        if bind in form.known or not values:
            continue
        lists = [isinstance(v, list) for v in values]
        if any(v is None or isinstance(v, list) and None in v for v in values):
            continue
        if any(lists) != all(lists) or any(lists) != bind.endswith(LIST):
            continue
        values = [v for v in values if v != []]
        if not values:  # no database takes IN ()
            return
        choices.append((bind, values))
    many, kept = 1, []
    for bind, values in sorted(choices, key=lambda c: len(c[1])):
        if many * len(values) <= MOST_VALUES:
            many *= len(values)
            kept.append((bind, values))
    for chosen in itertools.product(*(values for _, values in kept)):
        known, text = dict(form.known), form.text
        for (bind, _), value in zip(kept, chosen, strict=True):
            if isinstance(value, list):
                names = [f"{bind}_{i}x" for i in range(len(value))]
                marks = ",".join(":" + n for n in names)
                text = re.sub(rf"(?i):{bind}\b", marks, text)
                known.update(zip(names, map(_plain, value), strict=True))
            else:
                known[bind] = _plain(value)
        yield Form(form.caller, text, known)


def _plain(value: Any) -> Any:
    return value.day if isinstance(value, Clock) else value


def _with_tables(form: Form, tables: Sequence[str]) -> list[Form]:
    """The text once for each table that may stand in a hole for one: any the map says this caller reads that the
    text does not name.  An answer is then said only where all of them agree."""
    text = form.text
    holes = []
    for hole in _TABLE_HOLE.finditer(text):
        if hole[1].lstrip().startswith(","):  # a comma of the FROM's own list
            before = text[: hole.start()]
            froms = list(re.finditer(r"(?i)\bFROM\b", before))
            if not froms or _LIST_ENDS.search(before[froms[-1].end() :]):
                continue
        holes.append(hole)
    left = [
        t
        for t in tables
        if not re.search(
            rf"(?i)\.{re.escape(t)}\b|\b(?:from|join)\s+{re.escape(t)}\b", text
        )
    ]
    if (
        not holes
        or not left
        or any("{" in t for t in left)
        or len(left) ** len(holes) > MOST_NAMES
    ):
        return [form]
    out = []
    for names in itertools.product(left, repeat=len(holes)):
        named = text
        for hole, name in reversed(list(zip(holes, names, strict=True))):
            named = named[: hole.start(2)] + "{}." + name + named[hole.end(2) :]
        out.append(form._replace(text=named))
    return out
