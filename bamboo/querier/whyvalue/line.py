"""What can be told of an expression as it stands at a line of a def, from the rows at hand alone.

A value is told where all it reads is a column of the written thing that nothing later may have put, a thing of today
(where that is asked for), or what the source fixes.  What cannot be told is :class:`~.panda.Told`, with why.
"""

from __future__ import annotations

import ast
import builtins
import itertools
from collections import defaultdict
from collections.abc import Callable
from typing import Any, Optional

from .keys import ParameterKeys
from .panda import JOB, PARAMETERS, SITE, TASK, Told, is_module_or_class
from .pin import SPECS, TELLS
from .rows import Rows
from .source import (
    FAR,
    READS,
    above_of,
    ancestors,
    block,
    called_name,
    def_of,
    last_set,
    nodes,
    parameters,
    parent,
    targets,
)

#: How many combinations of values one expression is worked out on.
MANY = 27
NO_THING = "~"

#: Statements that end the way through a block.
LEAVES = (
    ast.Assert,
    ast.Return,
    ast.Raise,
    ast.Continue,
    ast.Break,
    ast.Yield,
    ast.Await,
)
_LOOPS = (ast.For, ast.While)
_BY_NAME = ("setattr", "__setattr__", "vars")


def combined(f: Callable[..., Any], values: list[list[Any]]) -> list[Any]:
    every = list(itertools.product(*values))
    if len(every) > MANY:
        raise Told("many")
    return [f(*one) for one in every]


def may_change(d: ast.AST, name: str, first: int = 0, last: int = FAR) -> bool:
    """Whether the thing of this name may be changed in place on these lines, or be handed on to what may change it."""
    asks = ("get", "keys", "values", "items", "index", "count", "copy")
    hands = (
        *(
            ast.AugAssign,
            ast.Assign,
            ast.Return,
            ast.List,
            ast.Tuple,
            ast.Dict,
            ast.Set,
        ),
        *(ast.keyword, ast.Starred, ast.NamedExpr, ast.Yield),
    )
    tells = (
        "len",
        "str",
        "bool",
        "sum",
        "max",
        "min",
        "any",
        "all",
        "sorted",
        "isinstance",
        "set",
        "tuple",
        "list",
    )
    for n in nodes(d):
        if not (isinstance(n, ast.Name) and n.id == name and first <= n.lineno <= last):
            continue
        over = parent(n)
        if isinstance(over, ast.AugAssign):
            return True
        if not isinstance(n.ctx, ast.Load):
            continue
        if (
            isinstance(over, hands)
            or isinstance(over, ast.Attribute)
            and over.attr not in asks
        ):
            return True
        if isinstance(over, ast.Subscript) and not isinstance(over.ctx, ast.Load):
            return True
        if isinstance(over, ast.Call) and getattr(over.func, "id", None) not in tells:
            return True
    return False


class Line:
    """A line of a def, and the thing that it is about: ``job`` of ``job.currentPriority = ..``.

    between: the columns that may be put after the def has run and before the row is written; None where how the one comes
        to the other is not known
    writer: the def of the statement that wrote the row"""

    def __init__(
        self,
        rows: Rows,
        path: str,
        line: int,
        thing: str,
        between: Any = None,
        writer: Any = None,
    ) -> None:
        pin = rows.pin
        self.rows, self.pin, self.path, self.at, self.thing = (
            rows,
            pin,
            path,
            line,
            thing,
        )
        self.between, self.writer = between, writer
        self.k = pin.calls.at(path, line)
        self.d = pin.def_at(path, line)
        self.types = pin.types(self.d)
        self.module = pin.panda.module(path)
        self.entity = TASK.name if rows.spec.__name__ == TASK.spec else JOB.name
        self.root = thing.split(".")[0].split("[")[0]
        #: whether what was told rests on a value of today
        self.on_today = False
        #: why an arm was not taken
        self.why = ""
        self.keys: ParameterKeys = pin.once(
            ("keys", id(self.d)), lambda: ParameterKeys(pin, self.d, self.k)
        )
        self._busy: set[Any] = set()
        self._read_def()

    def _read_def(self) -> None:
        within = nodes(self.d)
        spec = self.rows.spec.__name__
        self.loops = [n for n in within if isinstance(n, _LOOPS)]
        #: where the name begins to hold another thing
        self.remade = [
            n
            for n in within
            if isinstance(n, ast.Name)
            and isinstance(n.ctx, ast.Store)
            and n.id == self.root
        ]
        also = self._other_names(within)
        #: the thing is kept under another name, or in a list or a dict
        self.kept = any(self._keeps(n) for n in within)
        #: the columns put into things of other names, which may be this one where it is kept
        self.put_elsewhere = {
            t.attr.lower()
            for n in within
            if isinstance(n, ast.Assign)
            for t in n.targets
            if isinstance(t, ast.Attribute) and ast.unparse(t.value) not in also
        }
        #: a column may be put under a name worked out at run time
        self.by_name = any(
            isinstance(n, ast.Call)
            and called_name(n) in _BY_NAME
            and n.args
            and (
                ast.unparse(n.args[0]) in also
                or isinstance(n.args[0], ast.Name)
                and self.types.get(n.args[0].id, spec) == spec
            )
            for n in within
        )
        #: the attributes put in this def, by the name of their thing
        self.put_here = {
            (n.value.id, n.attr)
            for n in within
            if isinstance(n, ast.Attribute)
            and isinstance(n.ctx, ast.Store)
            and isinstance(n.value, ast.Name)
        }
        #: the parameters are changed, or made anew, in this def
        self.parameters_put = any(
            isinstance(n, ast.Subscript)
            and not isinstance(n.ctx, ast.Load)
            and isinstance(n.value, ast.Name)
            and n.value.id == PARAMETERS
            or isinstance(n, ast.Name)
            and n.id == PARAMETERS
            and isinstance(n.ctx, ast.Store)
            for n in within
        )
        #: column -> the statements that put it into the thing
        self.puts: dict[str, list[Any]] = defaultdict(list)
        for n in within:
            for t in targets(n):
                if isinstance(t, ast.Attribute) and ast.unparse(t.value) in also:
                    self.puts[t.attr.lower()].append(n)
            if (
                isinstance(n, ast.Attribute)
                and isinstance(n.ctx, (ast.Store, ast.Del))
                and ast.unparse(n.value) in also
            ):
                had = self.puts[n.attr.lower()]
                if not any(p.lineno <= n.lineno <= p.end_lineno for p in had):
                    had.append(n)  # by a for, a with, a del

    def _other_names(self, within: list[ast.AST]) -> set[str]:
        also = {self.thing}
        for n in within:
            if isinstance(n, ast.Assign):
                if ast.unparse(n.value) == self.thing:
                    also |= {t.id for t in n.targets if isinstance(t, ast.Name)}
                if isinstance(n.value, ast.Name) and any(
                    ast.unparse(t) == self.thing for t in n.targets
                ):
                    also.add(n.value.id)
        return also

    def _keeps(self, n: ast.AST) -> bool:
        if isinstance(n, ast.Assign):
            return ast.unparse(n.value) == self.thing
        if not isinstance(n, (ast.List, ast.Tuple, ast.Dict, ast.Set)):
            return False
        return isinstance(getattr(n, "ctx", ast.Load()), ast.Load) and any(
            isinstance(z, ast.Name)
            and z.id == self.root
            and not isinstance(parent(z), ast.Attribute)
            for z in ast.walk(n)
        )

    # --- what the row still shows

    def still_shown(self, column: str, after: int) -> bool:
        """Whether the row shows what the column held just after this line: nothing later in this def, or between it and
        the statement, may put it."""
        column = column.lower()
        if self.between is None or column in self.between or self.by_name:
            return False
        if self.kept and column in self.put_elsewhere:
            return False
        if any(after < n.lineno <= self.at for n in self.remade):
            return False
        # from there the name holds another thing
        another = min((n.lineno for n in self.remade if n.lineno > after), default=FAR)
        # a turn of a loop that goes on with the same thing
        again = min(
            (
                loop.lineno
                for loop in self.loops
                if loop.lineno <= after <= (loop.end_lineno or 0)
                and not any(loop.lineno <= r.lineno <= after for r in self.remade)
            ),
            default=after + 1,
        )
        return not any(
            after < n.lineno < another or again <= n.lineno < after
            for n in self.puts[column]
        )

    def last_put(self, e: ast.Attribute, statement: Any) -> Optional[ast.Assign]:
        """The assignment that surely put this column of the thing last before the statement, where nothing between the two
        may put it again."""
        found = self._last_put(ast.unparse(e), statement)
        if found is None or found.lineno == statement.lineno:
            return found
        whole = isinstance(statement, (ast.If, *_LOOPS, ast.Try, ast.With))
        until = statement.lineno if whole else statement.end_lineno
        return (
            None
            if self.may_be_put(e.attr.lower(), (found.end_lineno or 0) + 1, until)
            else found
        )

    def _last_put(self, name: str, statement: Any) -> Optional[ast.Assign]:
        below = statement
        while below is not self.d and below is not None:
            over, held, _ = above_of(below)
            here = block(over, held or "")
            if here is not None and isinstance(below, ast.stmt):
                for one in reversed(here[: here.index(below)]):
                    if isinstance(one, ast.Assign) and [
                        ast.unparse(t) for t in one.targets
                    ] == [name]:
                        return one
                    if any(
                        isinstance(z, ast.Attribute)
                        and isinstance(z.ctx, ast.Store)
                        and ast.unparse(z) == name
                        for z in ast.walk(one)
                    ):
                        return None
            if isinstance(over, _LOOPS):
                return None
            below = over
        return None

    def may_be_put(self, column: str, first: int, last: int) -> bool:
        """Whether something on these lines may put the column into the thing: a line, a call that comes to one, a call that
        is not known and is handed the thing, another name of the thing, or the thing made anew.
        """
        if self.by_name or self.kept and column in self.put_elsewhere:
            return True
        if any(first <= n.lineno <= last for n in [*self.puts[column], *self.remade]):
            return True
        calls = self.pin.calls.calls.get(self.k, ()) if self.k else ()
        here = [(line, to) for line, to in calls if first <= line <= last]
        if any(self.pin.may_put(to, self.entity, column) for _, to in here):
            return True
        known = {(line, to.last) for line, to in here}
        for n in nodes(self.d):
            if not first <= getattr(n, "lineno", 0) <= last:
                continue
            if (
                isinstance(n, ast.Attribute)
                and n.attr == "__dict__"
                and ast.unparse(n.value) == self.thing
            ):
                return True
            if isinstance(n, ast.Call) and self._unknown_gets_it(n, known):
                return True
        return False

    def _unknown_gets_it(self, call: ast.Call, known: set[tuple[int, str]]) -> bool:
        name = called_name(call)
        root = self.thing.split(".")[0]
        handed = any(
            isinstance(z, ast.Name)
            and z.id == root
            and not isinstance(parent(z), ast.Attribute)
            or isinstance(z, ast.Attribute)
            and ast.unparse(z) == self.thing
            for x in [*call.args, *(k.value for k in call.keywords)]
            for z in ast.walk(x)
        )
        lines = range(call.lineno, (call.end_lineno or call.lineno) + 1)
        if (
            handed
            and name not in TELLS
            and not any(line in lines and one == name for line, one in known)
        ):
            return True
        # its own method, not known to the map
        return (
            isinstance(call.func, ast.Attribute)
            and ast.unparse(call.func.value) == self.thing
            and not self.pin.panda.calm(self.rows.spec, call.func.attr)
            and not any(one == name for _, one in known)
        )

    def as_it_came(self, column: str, line: int) -> bool:
        """Nothing in this def before the line (in a loop, nothing in the whole def), and nothing that may run before the def
        is called, puts the column."""
        statement = self.pin.statement(self.path, line)
        loops = any(isinstance(q, _LOOPS) for q, *_ in ancestors(statement, self.d))
        until = self.d.end_lineno if loops else line - 1
        if self.remade or self.kept or self.may_be_put(column, self.d.lineno, until):
            return False
        calls = self.pin.calls
        above = calls.above(self.k)
        if self.k is None or any(calls.unseen_start(u) for u in above):
            return False  # who calls it is not known
        return not any(
            to != self.k
            and any(
                p.entity == self.entity and p.column == column
                for p in calls.puts.get(to, ())
            )
            for u in above
            if u != self.k
            for to in calls.reach(u)
        )

    # --- values

    def values(self, e: Any, line: int) -> list[Any]:
        """All that the expression may have been at this line; Told where it cannot be told."""
        key = self.keys.read(e, self.rows.parameters)
        if key is not None:
            return [self._todays(key[1])]
        if isinstance(e, ast.Constant):
            return [e.value]
        if isinstance(e, ast.Name):
            return self._name(e, line)
        if isinstance(e, ast.Attribute):
            return self._attribute(e, line)
        if isinstance(e, ast.Call):
            return self._call(e, line)
        if (
            isinstance(e, ast.UnaryOp)
            and isinstance(e.op, ast.Not)
            or isinstance(e, ast.BoolOp)
        ):
            told = self.told(e, line)
            if told is None:
                raise Told("a test")
            return [told]
        if isinstance(e, (ast.List, ast.Tuple, ast.Set)):
            found = [self.values(x, line) for x in e.elts]
            if any(len(one) > 1 for one in found):
                raise Told("list")
            return [[one[0] for one in found]]
        if isinstance(e, ast.UnaryOp):
            return self._worked_out(lambda v: ast.UnaryOp(e.op, v), [e.operand], line)
        if isinstance(e, ast.BinOp):
            return self._worked_out(
                lambda a, b: ast.BinOp(a, e.op, b), [e.left, e.right], line
            )
        if isinstance(e, ast.Compare):
            return self._worked_out(
                lambda a, *b: ast.Compare(a, e.ops, list(b)),
                [e.left, *e.comparators],
                line,
            )
        if isinstance(e, ast.Subscript):
            return self._worked_out(
                lambda a, b: ast.Subscript(a, b, ast.Load()), [e.value, e.slice], line
            )
        raise Told(type(e).__name__)

    def _todays(self, value: Any) -> Any:
        self.rows.use_today()
        self.on_today = True
        return value

    def _worked_out(
        self, form: Callable[..., ast.expr], parts: list[Any], line: int
    ) -> list[Any]:
        values = [self.values(p, line) for p in parts]
        names = [f"v{i}" for i in range(len(parts))]
        whole = ast.Expression(form(*(ast.Name(n, ast.Load()) for n in names)))
        code = compile(ast.fix_missing_locations(whole), "worked out", "eval")
        return combined(
            lambda *given: eval(code, dict(zip(names, given, strict=False))), values
        )

    def _name(self, e: ast.Name, line: int) -> list[Any]:
        if self.types.get(e.id) in SPECS:
            raise Told("a whole thing")
        if e.id == PARAMETERS and self.rows.parameters is not None:
            if self.parameters_put:
                raise Told("changed in this def")
            return [self._todays(self.rows.parameters)]
        one = last_set(e.id, self.pin.statement(self.path, line), self.d)
        if one is not None:
            found = self.values(one.value, one.lineno)
            if any(
                isinstance(v, (list, dict, set)) for v in found
            ) and self._may_change(e.id):
                raise Told("may be changed in place")
            return found
        put = any(
            isinstance(n, ast.Name) and n.id == e.id and isinstance(n.ctx, ast.Store)
            for n in nodes(self.d)
        )
        if (
            put
            or e.id in self.types
            or e.id in parameters(self.d)
            or not hasattr(self.module, e.id)
        ):
            raise Told(e.id)
        return [self.pin.panda.fixed(self.module, e.id)]

    def _may_change(self, name: str) -> bool:
        return bool(
            self.pin.once(
                ("may change", id(self.d), name), lambda: may_change(self.d, name)
            )
        )

    def _attribute(self, e: ast.Attribute, line: int) -> list[Any]:
        if isinstance(e.value, ast.Name):
            name, kind = e.value.id, self.types.get(e.value.id)
            if name == self.thing:
                return self._column(e, line)
            thing = self.rows.of_today.get(kind or "")
            if thing is not None:
                if (name, e.attr) in self.put_here:
                    raise Told("put in this def")
                self.rows.use_today()
                self.on_today = True
                return [getattr(thing, e.attr)]
            if kind:
                raise Told(ast.unparse(e))
        found = [
            self.pin.panda.fixed(v, e.attr)
            for v in self.values(e.value, line)
            if is_module_or_class(v)
        ]
        if not found:
            raise Told(ast.unparse(e))
        return found

    def _column(self, e: ast.Attribute, line: int) -> list[Any]:
        if e.attr not in self.rows:
            raise Told(e.attr)
        if self.still_shown(e.attr, line - 1):
            return self.rows.held(e.attr)
        one = self.last_put(e, self.pin.statement(self.path, line))
        if one is not None and id(one) not in self._busy:
            return self.values(one.value, one.lineno)
        raise Told(ast.unparse(e))

    def _call(self, e: ast.Call, line: int) -> list[Any]:
        of = e.func
        given = [self._whole(a) or self.values(a, line) for a in e.args]
        if e.keywords or any(len(a) > 3 for a in given):
            raise Told("keywords")
        if isinstance(of, ast.Name) and of.id in TELLS:
            return combined(getattr(builtins, of.id), given)
        if isinstance(of, ast.Attribute):
            if isinstance(of.value, ast.Name):
                kind = self.types.get(of.value.id)
                thing = self.rows.of_today.get(kind or "")
                if thing is not None and self.pin.panda.calm(type(thing), of.attr):
                    self.rows.use_today()
                    self.on_today = True
                    return combined(getattr(thing, of.attr), given)
                if kind:
                    raise Told(ast.unparse(of))
            on = self.values(of.value, line)
            if of.attr in READS and all(
                isinstance(b, (str, dict, list, tuple)) for b in on
            ):
                return [v for b in on for v in combined(getattr(b, of.attr), given)]
            if all(type(b).__name__ == "module" for b in on):
                if self.pin.source.quiet(of.attr) or on[0].__name__ in ("re", "math"):
                    return combined(getattr(on[0], of.attr), given)
        raise Told(ast.unparse(of))

    def _whole(self, a: ast.expr) -> Optional[list[Any]]:
        """The task or the site of today, handed as a whole."""
        kind = self.types.get(a.id) if isinstance(a, ast.Name) else None
        thing = self.rows.of_today.get(kind or "")
        if thing is None or not self.rows.today:
            return None
        self.on_today = True
        # round a call nothing is known of the thing: a site may be none
        return [thing, None] if kind == SITE and self.thing == NO_THING else [thing]

    # --- tests

    def told(self, e: ast.expr, line: int) -> Optional[bool]:
        """What the test gave at this line, or None."""
        if isinstance(e, ast.BoolOp):
            found = [self.told(x, line) for x in e.values]
            settles = isinstance(e.op, ast.Or)
            if settles in found:
                return settles
            return None if None in found else not settles
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not):
            one = self.told(e.operand, line)
            return None if one is None else not one
        try:
            gave = {bool(v) for v in self.values(e, line)}
        except Exception:
            gave = set()
        return gave.pop() if len(gave) == 1 else self._by_arms(e, line)

    def _by_arms(self, e: ast.expr, line: int) -> Optional[bool]:
        """Where the same test heads an if of this def, and one of its arms puts what the row does not show, the other arm was
        taken."""
        text = ast.unparse(e)
        if text in self._busy:
            return None
        self._busy.add(text)
        try:
            for n in nodes(self.d):
                if not isinstance(n, ast.If) or not self._was_come_to(n):
                    continue
                test = n.test
                turned = isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
                same = ast.unparse(test.operand if turned else test) == text  # type: ignore[attr-defined]
                if same and self._same_answer(e, n, line):
                    if self.did_not_run(n.body):
                        return turned
                    if n.orelse and self.did_not_run(n.orelse):
                        return not turned
            return None
        finally:
            self._busy.discard(text)

    def _same_answer(self, e: ast.expr, other: ast.If, line: int) -> bool:
        """Nothing between this if and the asked test may change what the test reads, and the two stand in one turn of any
        loop round them for the same thing."""
        first, last = sorted((other.lineno, line))
        for q, *_ in ancestors(other, self.d):
            if isinstance(q, _LOOPS) and not any(
                q.lineno <= r.lineno <= first for r in self.remade
            ):
                return False
        between = self.pin.calls.calls_of(self.k, first, last)
        for z in ast.walk(e):
            if isinstance(z, ast.Call) and not self._asks_the_same(
                z, first, last, between
            ):
                return False
            if (
                isinstance(z, ast.Name)
                and isinstance(z.ctx, ast.Load)
                and not self._holds_the_same(z.id, first, last)
            ):
                return False
            if isinstance(z, ast.Attribute):
                if ast.unparse(z.value) == self.thing and z.attr in self.rows:
                    if self.may_be_put(z.attr.lower(), first, last):
                        return False
                elif any(
                    isinstance(n, ast.Attribute)
                    and n.attr == z.attr
                    and not isinstance(n.ctx, ast.Load)
                    and first <= n.lineno <= last
                    for n in nodes(self.d)
                ) or any(
                    z.attr in self.pin.stores(q)
                    for k in between
                    for q in self.pin.calls.reach(k)
                ):
                    return False
        return True

    def _asks_the_same(
        self, call: ast.Call, first: int, last: int, between: list[Any]
    ) -> bool:
        of, name = call.func, called_name(call) or ""
        kind = (
            self.types.get(of.value.id)
            if isinstance(of, ast.Attribute) and isinstance(of.value, ast.Name)
            else None
        )
        spec = self.pin.panda.specs.get(kind or "")
        only_tells = isinstance(of, ast.Name) and name in TELLS
        if isinstance(of, ast.Attribute):
            only_tells = name in READS or not spec and self.pin.source.quiet(name)
        if not (only_tells or spec and self.pin.panda.calm(spec, name)):
            return False
        root = self.thing.split(".")[0]
        about_a_thing = any(
            isinstance(x, ast.Name) and (x.id == root or x.id in self.types)
            for a in [*call.args, of]
            for x in ast.walk(a)
        )
        if about_a_thing and (spec or any(isinstance(a, ast.Name) for a in call.args)):
            # asks the thing as a whole: no column of it may be put between
            if any(
                first <= p.lineno <= last for puts in self.puts.values() for p in puts
            ):
                return False
            if any(
                self.pin.calls.puts.get(q)
                for k in between
                for q in self.pin.calls.reach(k)
            ):
                return False
        return True

    def _holds_the_same(self, name: str, first: int, last: int) -> bool:
        for n in nodes(self.d):
            if (
                isinstance(n, ast.Name)
                and n.id == name
                and not isinstance(n.ctx, ast.Load)
            ):
                if first <= n.lineno <= last or def_of(n) is not self.d:
                    return False
        known = (
            name in self.types
            or name in (self.thing.split(".")[0], "self", "cls")
            or hasattr(self.module, name)
        )
        return known or not may_change(self.d, name, first, last)

    def _was_come_to(self, n: ast.If) -> bool:
        """This if stands in a block that holds the asked line, so it was come to on the way: before the line, or after it
        with nothing between that may leave; not in a loop that goes round without the line.
        """
        over, held, _ = above_of(n)
        here = block(over, held or "")
        if here is None:
            return False
        below = self.pin.statement(self.path, self.at)
        while below is not None and below is not self.d:
            if below in here:
                i, j = here.index(below), here.index(n)
                return j <= i or not any(self.may_leave(y) for y in here[i + 1 : j])
            below = parent(below)
        return False

    def did_not_run(self, statements: list[Any], line: Any = None) -> bool:
        """Whether a line that surely runs in this block puts what the row does not show.

        line: the asked statement where it stands in the block: what stands before it did run
        """
        for one in statements:
            if one is line:
                line = None
            if isinstance(one, ast.Assign) and len(one.targets) == 1:
                if self._puts_another(one):
                    return True
            elif isinstance(one, ast.If) and one.orelse:
                if self.did_not_run(one.body) and self.did_not_run(one.orelse):
                    return True
            if line is None and self.may_leave(one):
                break
        return False

    def _puts_another(self, one: ast.Assign) -> bool:
        into = one.targets[0]
        if not isinstance(into, ast.Attribute) or ast.unparse(into.value) != self.thing:
            return False
        column = into.attr
        if (
            column not in self.rows
            or not self.still_shown(column, one.lineno)
            or id(one) in self._busy
        ):
            return False
        self._busy.add(id(one))
        try:
            found = self.values(one.value, one.lineno)
        except Exception:
            return False
        finally:
            self._busy.discard(id(one))
        if found and not any(self.rows.fits(column, v) for v in found):
            self.why = f"line {one.lineno} puts {column}={found[0]!r}"[:120]
            return True
        return False

    def may_leave(self, statement: Any) -> bool:
        """Whether the statement may end the way through, make the thing anew, or come to the statement that writes it."""
        for z in ast.walk(statement):
            if isinstance(z, (*LEAVES, ast.With)):
                return True
            if (
                isinstance(z, ast.Name)
                and isinstance(z.ctx, ast.Store)
                and z.id == self.root
            ):
                return True
        calls = self.pin.calls
        return any(
            self.writer is None or self.writer in calls.reach(to)
            for to in calls.calls_of(self.k, statement.lineno, statement.end_lineno)
        )
