"""The arguments of a call that runs a statement, put where every reader looks for them.

The map's readers take the statement of such a call at ``args[0]`` and its binds at ``args[1]`` -- more than ten files
of them.  ``execute(sql=sql, varDict=varMap)`` is the same call to Python, and all of them walked past it unsaid: the
write was in no record, and the querier named another statement for it.  So the call is laid out here, once, on the
trees themselves: a keyword that Python would bind to the first or the second parameter becomes that argument, its
node moved as it stands.  No reader changes, and a reader added later need not know.

Read by Python's rule for binding arguments and nothing else.  Which calls run a statement: :func:`sql.runners_over`,
read again once a call was laid out, as a def handing its parameter on by keyword is a runner only then.  Whose
parameters: every method of the corpus of the call's name that Python would let the call bind to; where two of them
put a keyword at different places, the place is not known.

What cannot be laid out stops the build with its place (:class:`UnreadRunnerCalls`), never falls away: a spread where
the statement or the binds may stand, a keyword no method takes, a def called through its class (its first argument is
the object), an order of evaluation the laid out call would turn round, a runner by another name -- taken as a value,
in its class's body, by ``getattr``, ``methodcaller``, ``attrgetter`` or ``__getattribute__`` with its name written --
a method that runs a statement handed to it past its first argument, as every reader takes its calls' first, a
plain function that runs a statement it is handed, whose calls no reader looks for, and a call in no function's own
body -- a lambda's, a class's, a module's -- as a statement is read where a function runs it.

A def that adds to the statement it is handed (:func:`handedruns.added_by_name`) runs more than its callers write.  Told
of its name, the build reads the corpus again with a part of no known value behind the statement of every call by that
name (:func:`_open_ended`): ``self.go(sql)`` is read as ``self.go(sql + " " + <not known>)``, as such a part written there
is.  No reader changes for this either.

Let by, and counted (:class:`Laid`): a runner handed to a call as an argument, which :mod:`panda.handedruns` follows
once the calls are placed; ``return object.__getattribute__(self, "my_execute")`` in a ``__getattribute__``, the
answer to a caller's own ``cur.execute`` that is read at the caller; and a lookup whose name is not written, which may
be any: a limit of the map, said in its spec.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Collection, Iterator, Mapping, NamedTuple, Optional, Union

from bamboo.codemap.core import astwalk
from bamboo.codemap.core.calls import bound_defs, forget_own_nodes, own_nodes
from bamboo.codemap.panda import sql

_Def = Union[ast.FunctionDef, ast.AsyncFunctionDef]
_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef)
#: The callables giving an attribute by its name, and the place of the name among their arguments.
_LOOKUPS = {"getattr": 1, "methodcaller": 0, "attrgetter": 0, "__getattribute__": -1, "__getattr__": -1}
#: What an expression may do besides giving its value and binding a name: turned round with another, or with one that
#: reads what it may change, it is another program.
_EFFECTS = {ast.Call, ast.Await, ast.Yield, ast.YieldFrom}


class UnreadRunnerCalls(RuntimeError):
    """Calls that run a statement, or may, in a form whose statement and binds are not read."""

    def __init__(self, places: list[str]) -> None:
        self.places = places
        super().__init__(f"{len(places)} place(s) where a statement may run unread (panda.runnerargs): " + "; ".join(places))


class Handed(NamedTuple):
    """A runner handed to a call as one of its arguments: the file, the call, and the argument."""

    path: str
    call: ast.Call
    runner: ast.Attribute


@dataclass
class Laid:
    """What :func:`lay` read: the names that run a statement, the calls it changed, and what it let by."""

    runners: dict[str, "sql.Runner"]
    changed: list[str] = field(default_factory=list)
    handed: list[Handed] = field(default_factory=list)
    answered: list[str] = field(default_factory=list)
    unnamed: list[str] = field(default_factory=list)


class _Method(NamedTuple):
    """A method's parameters past the object, whether it takes any keyword, and whether it is a static method."""

    names: tuple[str, ...]
    any_keyword: bool
    static: bool

    @classmethod
    def of(cls, func: _Def) -> "_Method":
        static = any(isinstance(mark, ast.Name) and mark.id == "staticmethod" for mark in func.decorator_list)
        names = tuple(arg.arg for arg in (*func.args.posonlyargs, *func.args.args))
        return cls(names if static else names[1:], func.args.kwarg is not None, static)


def lay(trees: Mapping[str, ast.Module], adding: Collection[str] = ()) -> Laid:
    """Lay out every call of *trees*, one corpus's by their files, that runs a statement; raise
    :class:`UnreadRunnerCalls` for what cannot be.  *adding*: the names of the defs that add to the statement they are
    handed, whose calls' statements get an open end.  Laying out trees laid out before changes nothing."""
    methods, unbound = _methods(trees)
    changed: list[str] = []
    while True:
        runners = sql.runners_over(trees.values())
        before = len(changed)
        for path, tree in trees.items():
            moved = [node for node in astwalk.of_kinds(tree, (ast.Call,)) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Attribute) and node.func.attr in runners
                     and _lay_out(node, methods[node.func.attr]) is _MOVED]  # fmt: skip
            if moved:
                changed += [f"{path}:{node.lineno}" for node in moved]
                astwalk.forget(tree)
                forget_own_nodes(tree)
        if len(changed) == before:
            break
    found = Laid(runners, changed)
    refused: list[str] = []
    classes = {node.name for tree in trees.values() for node in astwalk.of_kinds(tree, (ast.ClassDef,))
               if isinstance(node, ast.ClassDef)}  # fmt: skip
    for path, tree in trees.items():
        refused += [f"{path}:{line} ({why})" for line, why in _Module(path, tree, found, methods, unbound, classes).refused()]
    if refused:
        raise UnreadRunnerCalls(refused)
    for tree in trees.values() if adding else ():
        ended = [_open_ended(node) for node in astwalk.of_kinds(tree, (ast.Call,)) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr in adding]  # fmt: skip
        if any(ended):
            astwalk.forget(tree)
            forget_own_nodes(tree)
    return found


#: The name of what a def adds to the statement it is handed: none that Python code can bind.
ADDED = "<added to the statement>"


def _open_ended(call: ast.Call) -> bool:
    """Put a part of no known value behind the statement of *call*, past a blank; False where it stands there, or no
    statement does.  The new nodes stand behind the statement's end, each at a place of its own."""
    if not call.args:
        return False
    text = call.args[0]
    if isinstance(text, ast.BinOp) and isinstance(text.right, ast.Name) and text.right.id == ADDED:
        return False
    line, end = text.end_lineno or text.lineno, text.end_col_offset or text.col_offset

    def placed(node: ast.expr, start: Optional[int], stop: int) -> ast.expr:
        node.lineno, node.col_offset = (text.lineno, text.col_offset) if start is None else (line, end + start)
        node.end_lineno, node.end_col_offset = line, end + stop
        return node

    blank = placed(ast.Constant(" "), 0, 1)
    inner = placed(ast.BinOp(text, ast.Add(), blank), None, 1)
    more = placed(ast.Name(ADDED, ast.Load()), 1, 2)
    call.args[0] = outer = placed(ast.BinOp(inner, ast.Add(), more), None, 2)
    if hasattr(text, "parent"):
        for child, parent in ((text, inner), (blank, inner), (inner, outer), (more, outer), (outer, call)):
            child.parent = parent  # type: ignore[attr-defined]
    return True


def _is_run(node: ast.AST, runners: Mapping[str, object]) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in runners


def _methods(trees: Mapping[str, ast.Module]) -> tuple[dict[str, list[_Method]], set[str]]:
    """Each name's methods in the corpus; and the names with a method that wants its object, as the first argument of a
    call through the class."""
    found: dict[str, list[_Method]] = defaultdict(list)
    unbound: set[str] = set()
    for tree in trees.values():
        for cls in astwalk.of_kinds(tree, (ast.ClassDef,)):
            assert isinstance(cls, ast.ClassDef)
            for one in cls.body:
                if isinstance(one, _DEFS):
                    marks = {mark.id for mark in one.decorator_list if isinstance(mark, ast.Name)}
                    found[one.name].append(_Method.of(one))
                    if not marks & {"staticmethod", "classmethod"}:
                        unbound.add(one.name)
    return found, unbound


_MOVED = "moved"


def _lay_out(call: ast.Call, methods: list[_Method]) -> Optional[str]:
    """Put the first two arguments of *call* in their places.  None: they stood there; :data:`_MOVED`; else why they
    cannot be, and the call is as it was."""
    if any(isinstance(one, ast.Starred) for one in call.args[:2]):
        return "a spread where the statement or the binds may stand"
    if len(call.args) >= 2:
        return None
    if any(one.arg is None for one in call.keywords):
        return "a spread of keywords where the statement or the binds may stand"
    if not call.keywords:
        return None  # one argument, the statement, or none: it is handed no statement
    given = len(call.args)
    fits = [one for one in methods if given <= len(one.names)
            and all(key.arg in one.names[given:] or one.any_keyword and key.arg not in one.names for key in call.keywords)]  # fmt: skip
    if not fits:
        return "no method of the name takes the call"
    if any(one.static for one in fits):
        return "keywords to a static method, which may be handed the cursor first"
    places: dict[int, ast.keyword] = {}
    for key in call.keywords:
        at = {one.names.index(key.arg) if key.arg in one.names else None for one in fits}  # type: ignore[arg-type]
        where = at.pop()
        if at or where is None:
            return f"the place of the keyword {key.arg} is not one"
        places[where] = key
    if 0 not in places and not given:
        return "no statement among the arguments"
    taken: list[ast.keyword] = []
    while given + len(taken) < 2 and given + len(taken) in places:
        taken.append(places[given + len(taken)])
    if not taken:
        return None
    left = [key for key in call.keywords if key not in taken]
    if _turned(call.keywords, taken + left):
        return "arguments that may bear on each other, in another order than the parameters"
    for key in taken:
        call.args.append(key.value)
        if hasattr(key.value, "parent"):
            key.value.parent = call
    call.keywords = left
    return _MOVED


def _turned(before: list[ast.keyword], after: list[ast.keyword]) -> bool:
    """Whether two keywords stand in another order *after* than *before*, and one of them may bear on the other."""
    return any(after.index(late) < after.index(early) and _bears(early.value, late.value)
               for at, early in enumerate(before) for late in before[at + 1:])  # fmt: skip


def _bears(one: ast.expr, other: ast.expr) -> bool:
    """Whether evaluating one of two expressions may change the other's value: one binds a name, or one does something
    and the other reads more than names (:func:`_settled`)."""
    kinds = [{type(node) for node in ast.walk(each)} for each in (one, other)]
    if any(ast.NamedExpr in each for each in kinds):
        return True
    acts = [bool(each & _EFFECTS) for each in kinds]
    return acts[0] and not _settled(other) or acts[1] and not _settled(one)


def _settled(value: ast.expr) -> bool:
    """A name, a constant, and names and constants joined by ``+``: no call in another argument changes what it gives."""
    if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add):
        return _settled(value.left) and _settled(value.right)
    return isinstance(value, (ast.Name, ast.Constant))


class _Module:
    """What of one module's tree is not read, and what is let by into *found*."""

    def __init__(self, path: str, tree: ast.Module, found: Laid, methods: Mapping[str, list[_Method]],
                 unbound: set[str], classes: set[str]) -> None:  # fmt: skip
        self.path, self.tree, self.found, self.methods, self.unbound = path, tree, found, methods, unbound
        self.classes = classes | {
            one.asname for node in astwalk.of_kinds(tree, (ast.ImportFrom,)) if isinstance(node, ast.ImportFrom)
            for one in node.names if one.asname and one.name in classes}  # fmt: skip

    def refused(self) -> Iterator[tuple[int, str]]:
        called: set[int] = set()
        handed: dict[int, ast.Call] = {}
        for node in astwalk.of_kinds(self.tree, (ast.Call,)):
            assert isinstance(node, ast.Call)
            called.add(id(node.func))
            handed.update((id(one), node) for one in (*node.args, *(key.value for key in node.keywords)))
        answers = set(self._answers())
        yield from self._in_no_def()
        for node in astwalk.walk(self.tree):
            if isinstance(node, ast.Attribute) and node.attr in self.found.runners and id(node) not in called:
                if id(node) in handed:
                    self.found.handed.append(Handed(self.path, handed[id(node)], node))
                else:
                    yield node.lineno, f"{node.attr} taken as a value"
            elif isinstance(node, ast.Call):
                why = self._call(node, answers)
                if why is not None:
                    yield node.lineno, why
            elif isinstance(node, ast.ClassDef):
                yield from self._names_in_body(node)
        yield from self._defs()

    def _in_no_def(self) -> Iterator[tuple[int, str]]:
        """The calls that run a statement in no function's own body: every reader goes by the functions' bodies, and a
        def's header (its defaults, decorators and annotations) runs where the def stands."""
        owned = {id(one) for func in astwalk.of_kinds(self.tree, _DEFS) for part in func.body
                 if not isinstance(part, (*_DEFS, ast.ClassDef)) for one in sql.read_in(part)}  # fmt: skip
        for node in astwalk.of_kinds(self.tree, (ast.Call,)):
            if _is_run(node, self.found.runners) and id(node) not in owned:
                assert isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                yield node.lineno, f"{node.func.attr} called in the body of no function: a lambda's, a class's, a def's header or the module's"

    def _call(self, call: ast.Call, answers: set[int]) -> Optional[str]:
        if _is_run(call, self.found.runners):
            assert isinstance(call.func, ast.Attribute)
            name = call.func.attr
            if name in self.unbound and self._is_class(call.func.value):
                return f"{name} called through its class"
            return _lay_out(call, self.methods[name])
        called = call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", None)
        if called not in _LOOKUPS:
            return None
        at = _LOOKUPS[called]
        if len(call.args) <= max(at, 0) or any(isinstance(one, ast.Starred) for one in call.args):
            self.found.unnamed.append(f"{self.path}:{call.lineno}")
            return None
        name_node = call.args[at]
        if not isinstance(name_node, ast.Constant):
            self.found.unnamed.append(f"{self.path}:{call.lineno}")
        elif name_node.value in self.found.runners:
            if id(call) not in answers:
                return f"{name_node.value} by {called}"
            self.found.answered.append(f"{self.path}:{call.lineno}")
        return None

    def _is_class(self, node: ast.expr) -> bool:
        if isinstance(node, ast.Call):
            return isinstance(node.func, ast.Name) and node.func.id == "type"
        return (node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", None)) in self.classes

    def _answers(self) -> Iterator[int]:
        """The ``object.__getattribute__(self, <name>)`` a ``__getattribute__`` returns as they stand."""
        for func in astwalk.of_kinds(self.tree, (ast.FunctionDef,)):
            if isinstance(func, ast.FunctionDef) and func.name == "__getattribute__":
                for one in own_nodes(func):
                    if (isinstance(one, ast.Return) and isinstance(one.value, ast.Call)
                            and ast.unparse(one.value.func) == "object.__getattribute__"
                            and len(one.value.args) == 2 and isinstance(one.value.args[0], ast.Name)
                            and one.value.args[0].id == func.args.args[0].arg):  # fmt: skip
                        yield id(one.value)

    def _names_in_body(self, cls: ast.ClassDef) -> Iterator[tuple[int, str]]:
        """A runner of the class read by its bare name in the class's body: another name for it, or a wrapper."""
        own = {one.name for one in cls.body if isinstance(one, _DEFS)} & self.found.runners.keys()
        for node in own_nodes(cls) if own else ():
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in own:
                yield node.lineno, f"{node.id} taken as a value in its class's body"

    def _defs(self) -> Iterator[tuple[int, str]]:
        """The defs that run a statement they are handed where no reader takes it from: a function of no class, and a
        method handed it past its first argument."""
        methods = {id(one) for cls in astwalk.of_kinds(self.tree, (ast.ClassDef,)) if isinstance(cls, ast.ClassDef)
                   for one in bound_defs(cls)}  # fmt: skip
        for func in astwalk.of_kinds(self.tree, _DEFS):
            assert isinstance(func, _DEFS)
            ran = {sql.parameter_run(func, one) for one in own_nodes(func)
                   if isinstance(one, ast.Call) and _is_run(one, self.found.runners)} - {None}  # fmt: skip
            if ran and id(func) not in methods:
                yield func.lineno, f"{func.name}, a plain function, runs a statement it is handed"
            elif ran - set(_Method.of(func).names[:1]):
                yield func.lineno, f"{func.name} runs a statement that is not its first argument"
