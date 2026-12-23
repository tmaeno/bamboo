"""Where the object an expression gives can go (the forward reading; design_forward d2, the auditor's R1770 / R1772).

A walk backward from a value ends where a caller may be unseen (a constructor's always may).  Read forward the question
is another: a caller nobody sees can hand on only an object it got from somewhere.  So the object is followed from the
expression that gives it, over a **closed list of uses**; any other use **loses** it, and a lost object may be anywhere.

What keeps it followed (:class:`Follower`):

- a name bound to it: every read of the name in the scopes that see it (:class:`Files`: Python's scopes, no order of the
  statements read), a module's global through imports too, and through a read of the module's namespace by a name not
  constant;
- an attribute it is stored in: every read of that attribute, however spelled -- ``o.a``, getattr with that name or one
  not constant, ``vars(o)``, ``o.__dict__`` -- on an object that may be of the class or its family (mypy's classes; no
  class known: any), and every read on it where the attribute's name is not constant;
- a container it is put in: the container is followed as the object, and what is taken out of it; of a tuple, the place;
- a call every outcome of which is placed on corpus definitions: the parameter it binds (FlowView.arguments_at);
- a return or a yield: every caller, where callers_of is whole or its one stop is ``no-caller`` (nobody in the files);
- what the *rules* of the object say of a method or an attribute of its own: a use to report, an end, the object again.

It says too much, never too little, but for the boundary: code outside the files, test modules, exec / eval, a name
computed at run time on a receiver whose class is known not to hold it.
"""

from __future__ import annotations

import ast
import builtins
import copy
import itertools
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional, Union

from bamboo.codemap.core.bases import ClassBases
from bamboo.codemap.core.calls import imports_of
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.flowview import FlowView, ViewError
from bamboo.codemap.core.keys import DefKey, Module, OutsideType, SiteKey, Span
from bamboo.codemap.core.types_mypy import ClassObject
from bamboo.codemap.core.view import INIT_DYNAMIC, INIT_VALUE, Sites

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_SCOPES = (*_FUNCTIONS, ast.Lambda, ast.ClassDef, *_COMPREHENSIONS, ast.Module)
#: The builtins that only look at what they are handed; exec and eval among them: what they run is the boundary's.
LOOKS = frozenset({"exec", "eval", "str", "repr", "print", "bool", "isinstance", "issubclass", "hasattr", "type", "id",
                   "len", "callable", "format", "hash", "int", "float", "json.dumps", "inspect.getfile",
                   "inspect.signature", "inspect.getsource", "inspect.getdoc", "inspect.getmodule",
                   "inspect.getmembers", "inspect.getattr_static", "inspect.isclass", "inspect.isfunction",
                   "inspect.ismethod", "inspect.ismodule", "inspect.iscoroutinefunction",
                   "inspect.isgeneratorfunction"})  # fmt: skip
#: Of these, the builtins whose result is a number, a text or a truth, which holds nothing.
_PLAIN_RESULTS = frozenset({"str", "repr", "print", "bool", "isinstance", "issubclass", "hasattr", "id", "len",
                            "callable", "format", "hash", "int", "float"})  # fmt: skip
#: The builtins and library calls that give back what they are handed, or a container of it.
GIVES_BACK = frozenset({"list", "tuple", "dict", "set", "frozenset", "iter", "next", "sorted", "reversed", "enumerate",
                        "zip", "vars", "copy.copy", "copy.deepcopy", "typing.cast"})  # fmt: skip
#: A container's own methods: those giving what it holds, those putting an argument in it, those doing neither.
TAKES = frozenset({"get", "pop", "popitem", "items", "values", "copy", "setdefault", "__getitem__"})
PUTS = frozenset({"append", "add", "insert", "extend", "update", "setdefault", "appendleft", "__setitem__", "put"})
QUIET = frozenset({"keys", "clear", "remove", "discard", "index", "count", "sort", "reverse", "__len__",
                   "__contains__"})  # fmt: skip
#: The decorators under which a def's result is its own, or a context manager's / an iterator's target.
_PLAIN_DECORATORS = frozenset({"staticmethod", "classmethod", "contextmanager", "contextlib.contextmanager",
                               "abstractmethod", "abc.abstractmethod", "overload", "typing.overload"})  # fmt: skip
_PROPERTIES = frozenset({"property", "cached_property", "functools.cached_property"})
#: What gives a module of the files by a name computed at run time: any of them.
_LOADERS = frozenset({"importlib.import_module", "sys.modules", "inspect.getmodule", "importlib.reload",
                      "runpy.run_module", "pkgutil.resolve_name"})  # fmt: skip
#: What gives, by a name computed at run time, whatever a module or an object holds under it.
_NAMESPACES = frozenset({"globals", "locals", "vars", "eval", "exec"})
#: The bases every class may have, which say nothing of what else an object of it is.
_ANY_BASE = frozenset({"builtins.object", "object", "typing.Generic", "typing.Protocol", "abc.ABC"})
#: The one stop of a list of callers that leaves nobody in the files (R1772).
NO_CALLER = ("no-caller",)

#: The places of an object held by something outside the files that was handed it: what is read off that may be it.
HELD: tuple[Union[int, str], ...] = (-1,)
#: Where a value comes from that no class of the files makes.
OUTSIDE, UNKNOWN, MODULE_OBJECT, ITSELF = "outside", "unknown", "a module", "the object itself"
#: What a caller nobody sees hands a parameter.
UNSEEN = "a caller not seen"
#: What a module outside the files binds itself, read by its name: a library's own.
LIBRARY = "a library's own"
#: The ends that leave open what a value is: a call of one may run code outside the files.
_OPEN_ENDS = frozenset({OUTSIDE, UNKNOWN, UNSEEN, LIBRARY})
_PART, _METHOD = "an attribute of it", "what a method of it gives"
#: Called through functools.partial: with other arguments before the call's own.
_LOOSE = "with more arguments"


class WhereWidened(AssertionError):
    """A round of :meth:`Follower.where_is` says a class's objects are in more places than the round before did."""


@dataclass(frozen=True)
class FunctionValue:
    """A def or lambda of the files, read as a value; *method*: read off a class or an object."""

    node: Node
    method: bool = False


@dataclass(frozen=True)
class ClassValue:
    """A class of the files, read as a value."""

    cls: DefKey


@dataclass(frozen=True)
class _Called:
    """What the value a call calls is (:meth:`Follower._may_make`): the classes mypy names for it, none where it is an
    object, None where it does not tell; else, along its way back, the classes of the files, the names it is read by,
    whether a name computed at run time gives it, and whether the way ends open."""

    typed: Optional[tuple[Any, ...]] = None
    classes: frozenset[DefKey] = frozenset()
    names: frozenset[str] = frozenset()
    by_name: bool = False
    opened: bool = False


#: What a value comes from (:meth:`Follower.origins`): an object of a class of the files, a def or a class of them, or
#: one of the kinds above.
End = Union[DefKey, FunctionValue, ClassValue, str]
#: Where the object stands in what is at an expression: the place in a tuple, the constant key in a dict, each deeper.
Places = tuple[Union[int, str], ...]
#: An expression a value comes from, and whether it is what stands in it, however deep.
Back = tuple[ast.expr, bool]
#: The places of a method of the object, to be called.
BOUND: tuple[Union[int, str], ...] = (-2,)
#: The classes whose values hold nothing.
LEAVES = frozenset({"builtins.str", "builtins.int", "builtins.float", "builtins.bool", "builtins.bytes",
                     "builtins.complex", "types.NoneType", "datetime.datetime", "datetime.date", "datetime.timedelta",
                     "re.Match", "re.Pattern"})  # fmt: skip
#: The classes that hold what is put in them, and give it back by the methods above.
_CONTAINERS = frozenset({"builtins.dict", "builtins.list", "builtins.set", "collections.OrderedDict",
                         "collections.defaultdict", "collections.deque", "queue.Queue", "queue.SimpleQueue",
                         "multiprocessing.queues.Queue"})  # fmt: skip
#: The classes of a value that is called.
_CALLABLES = frozenset({"builtins.function", "builtins.type", "types.FunctionType", "types.MethodType",
                        "functools.partial"})  # fmt: skip
#: The closing rules under which the object goes no further: what runs is the database's.
_DATABASE = frozenset({"runner_runs_only_sql", "runner_runs_callers_sql", "runner_runs_callees_sql",
                       "driver_talks_only_to_db", "select_reads_only", "object_init_runs_nothing"})  # fmt: skip

Node = ast.AST
#: What a rule says of a use: report it, end there, follow the result as the object, follow it into its own method where
#: the call is placed on a corpus one and end otherwise; None: no rule of the object's.
#: Follow the attribute as the object's method, which a call of it reports.
REPORT, END, SAME, BODY, METHOD = "report", "end", "same", "body", "method"


class Files:
    """The files' trees, each name placed in the scope that binds it as Python places it, no order of the statements
    read."""

    def __init__(self, corpus: Iterable[tuple[Module, ast.AST]], past: Iterable[tuple[Module, ast.AST]] = ()) -> None:
        self.trees: dict[Module, ast.AST] = {}
        self.past: set[Module] = set()
        self.parents: dict[int, Node] = {}
        self.module_of_scope: dict[int, Module] = {}
        self.outer: dict[int, Optional[Node]] = {}
        #: the reads of each name, by the scope that binds it (None: no scope of the file does)
        self.loads: dict[tuple[Optional[int], str], list[ast.Name]] = defaultdict(list)
        self.attributes: dict[str, list[ast.Attribute]] = defaultdict(list)
        #: where each name is stored, by the scope that binds it, and each attribute, by its name
        self.stores: dict[tuple[int, str], list[ast.Name]] = defaultdict(list)
        self.attribute_stores: dict[str, list[ast.Attribute]] = defaultdict(list)
        #: what each import binds: (the scope, the local name) by (the module's dotted name, the name in it or "")
        self.imported: dict[tuple[str, str], list[tuple[Node, str]]] = defaultdict(list)
        self.stars: dict[str, list[Module]] = defaultdict(list)
        self._names: dict[tuple[int, str], set[tuple[str, str]]] = defaultdict(set)
        self._bound: dict[int, set[str]] = defaultdict(set)
        self._elsewhere: dict[int, dict[str, str]] = defaultdict(dict)
        self._scope: dict[int, Node] = {}
        self.calls: list[ast.Call] = []
        #: the names the handlers bind what is raised to
        self.namespaces: list[ast.expr] = []
        #: the methods Python calls by syntax: the expression each is called on, and what it binds or gives
        self.by_syntax: dict[str, list[tuple[ast.expr, ast.expr]]] = defaultdict(list)
        #: the ``locals()`` and bare ``vars()`` of a function, by its scope; the names the files' defs have
        self.locals: dict[int, list[ast.Call]] = defaultdict(list)
        self.def_names: set[str] = set()
        #: the def and class statements by the scope that binds their name; the reads of a name in any scope
        self.defs: dict[tuple[int, str], list[Union[ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef]]] = (
            defaultdict(list))  # fmt: skip
        self.named: dict[str, list[ast.Name]] = defaultdict(list)
        self.by_dotted: dict[str, Module] = {}
        for trees, past_too in ((corpus, False), (past, True)):
            for module, tree in trees:
                self.trees[module] = tree
                self.by_dotted[module.path.removesuffix(".py").removesuffix("/__init__").replace("/", ".")] = module
                if past_too:
                    self.past.add(module)
        for module, tree in self.trees.items():
            self._read(module, tree)

    def module_of(self, node: Node) -> Module:
        scope: Optional[Node] = node
        while scope is not None and id(scope) not in self.module_of_scope:
            scope = self.parents.get(id(scope))
        assert scope is not None
        return self.module_of_scope[id(scope)]

    def _read(self, module: Module, tree: ast.AST) -> None:
        names: list[tuple[ast.Name, Node]] = []
        stack: list[tuple[Node, Node]] = []
        self.module_of_scope[id(tree)], self.outer[id(tree)] = module, None

        def enter(scope: Node, outer: Node) -> None:
            self.module_of_scope[id(scope)], self.outer[id(scope)] = module, outer

        def push(nodes: Iterable[Optional[Node]], scope: Node, up: Node) -> None:
            for one in nodes:
                if one is not None:
                    self.parents[id(one)] = up
                    stack.append((one, scope))

        push(ast.iter_child_nodes(tree), tree, tree)
        while stack:
            node, scope = stack.pop()
            if isinstance(node, (*_FUNCTIONS, ast.Lambda)):
                enter(node, scope)
                args = node.args
                self.parents[id(args)] = node
                every = [*args.posonlyargs, *args.args, *args.kwonlyargs]
                every += [one for one in (args.vararg, args.kwarg) if one is not None]
                self._bound[id(node)].update(one.arg for one in every)
                push([one.annotation for one in every], scope, args)
                push([*args.defaults, *args.kw_defaults], scope, args)
                if isinstance(node, ast.Lambda):
                    push([node.body], node, node)
                else:
                    self._bound[id(scope)].add(node.name)
                    self.def_names.add(node.name)
                    self.defs[id(scope), node.name].append(node)
                    push([*node.decorator_list, node.returns], scope, node)
                    push(node.body, node, node)
            elif isinstance(node, ast.ClassDef):
                enter(node, scope)
                self.defs[id(scope), node.name].append(node)
                self._bound[id(scope)].add(node.name)
                push([*node.decorator_list, *node.bases, *node.keywords], scope, node)
                push(node.body, node, node)
            elif isinstance(node, _COMPREHENSIONS):
                enter(node, scope)
                for i, one in enumerate(node.generators):
                    self.parents[id(one)] = node
                    push([one.iter], node if i else scope, one)
                    push([one.target, *one.ifs], node, one)
                push([node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt], node, node)
            else:
                self._one(module, node, scope, names)
                push(ast.iter_child_nodes(node), scope, node)
        for name, scope in names:
            held = self.binder(name.id, self._scope[id(name)])
            if not isinstance(name.ctx, ast.Load):
                self.stores[(id(held or scope), name.id)].append(name)
                continue
            self.loads[(id(held) if held is not None else None, name.id)].append(name)
            self.named[name.id].append(name)

    def _one(self, module: Module, node: Node, scope: Node, names: list[tuple[ast.Name, Node]]) -> None:
        if isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            self.by_syntax["__iter__"].append((node.iter, node.target))
            self.by_syntax["__next__"].append((node.iter, node.target))
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            self.by_syntax["__enter__"].append((node.context_expr, node.optional_vars))
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            self.by_syntax["__getitem__"].append((node.value, node))
        if isinstance(node, ast.Name):
            self._scope[id(node)] = scope
            names.append((node, scope))
            if not isinstance(node.ctx, ast.Load):
                holder = scope
                if isinstance(self.parents.get(id(node)), ast.NamedExpr):
                    while isinstance(holder, _COMPREHENSIONS):
                        holder = self.outer[id(holder)] or holder
                    self._scope[id(node)] = holder
                self._bound[id(holder)].add(node.id)
        elif isinstance(node, ast.Attribute):
            (self.attributes if isinstance(node.ctx, ast.Load) else self.attribute_stores)[node.attr].append(node)
            if node.attr in ("__dict__", "__globals__", "f_globals"):
                self.namespaces.append(node)
        elif isinstance(node, ast.Call):
            self.calls.append(node)
            self.by_syntax["__call__"].append((node.func, node))
            if isinstance(node.func, ast.Name) and node.func.id in ("locals", "vars") and not node.args:
                self.locals[id(scope)].append(node)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for local, (dotted, name) in imports_of(module.path, node).items():
                if local == "*":
                    self.stars[dotted].append(module)
                    continue
                self._bound[id(scope)].add(local)
                self._names[id(scope), local].add((dotted, name))
                self.imported[dotted, name].append((scope, local))
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            how = "global" if isinstance(node, ast.Global) else "nonlocal"
            self._elsewhere[id(scope)].update(dict.fromkeys(node.names, how))
            if how == "global":
                self._bound[id(self.trees[module])].update(node.names)
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name is not None:
            self._bound[id(scope)].add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest is not None:
            self._bound[id(scope)].add(node.rest)

    def binder(self, name: str, scope: Node) -> Optional[Node]:
        """The scope that binds *name* read (or stored) in *scope*; None where none of the file does."""
        at: Optional[Node] = scope
        while at is not None:
            how = self._elsewhere[id(at)].get(name) if id(at) in self._elsewhere else None
            if how == "global":
                return self.trees[self.module_of_scope[id(at)]]
            if how is None and name in self._bound.get(id(at), ()) and (
                    at is scope or not isinstance(at, ast.ClassDef)):  # fmt: skip
                return at
            at = self.outer[id(at)]
        return None

    def bound_names(self, scope: Node) -> set[str]:
        return self._bound.get(id(scope), set())

    def classes_named(self, scope: Node, name: str) -> list[ast.ClassDef]:
        return [one for one in getattr(scope, "body", ()) if isinstance(one, ast.ClassDef) and one.name == name]

    def reads(self, scope: Node, name: str) -> list[ast.Name]:
        return self.loads.get((id(scope), name), [])

    def scope_of(self, node: ast.Name) -> Node:
        return self._scope[id(node)]

    def whole_names(self, node: Node) -> set[str]:
        """The dotted names a name or a chain of attributes may spell through the imports."""
        rest: list[str] = []
        while isinstance(node, ast.Attribute):
            rest.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name) or id(node) not in self._scope:
            return set()
        held = self.binder(node.id, self._scope[id(node)])
        found = self._names.get((id(held), node.id), set()) if held is not None else set()
        return {".".join(one for one in (dotted, name, *reversed(rest)) if one) for dotted, name in found}

    def bound_by_import(self, scope: Node, name: str) -> set[tuple[str, str]]:
        return self._names.get((id(scope), name), set())

    def builtin(self, node: Node) -> Optional[str]:
        """The builtin's name where *node* is a name nothing in its file binds."""
        scope = self._scope.get(id(node))
        return node.id if isinstance(node, ast.Name) and scope is not None and (
            self.binder(node.id, scope) is None) else None  # fmt: skip

    def around(self, node: Node, kinds: tuple[type, ...]) -> Optional[Node]:
        up = self.parents.get(id(node))
        while up is not None and not isinstance(up, kinds):
            up = self.parents.get(id(up))
        return up


@dataclass(frozen=True)
class Lost:
    """A use that loses the object: where it is, and what it is."""

    module: Module
    line: int
    use: str


@dataclass
class Followed:
    """What :meth:`Follower.follow` gives: the uses the rules report, the steps that lose the object, and every node
    it was at."""

    uses: list[Node] = field(default_factory=list)
    lost: dict[Lost, None] = field(default_factory=dict)
    seen: dict[int, Node] = field(default_factory=dict)


Holders = Optional[frozenset[DefKey]]
#: What the object's own rules say of an attribute of it (called: with the call), and of a call it is handed to.
OwnRule = Callable[[ast.Attribute, Optional[ast.Call]], Optional[str]]
WrapRule = Callable[[ast.Call, Node], bool]


class Follower:
    """The walk over one build's views.  *own*: what an attribute of the object is (:data:`REPORT`, :data:`END`,
    :data:`SAME`), None where it is no matter of the object's; *wraps*: whether a call gives back the object it is
    handed in another dress; *skip*: files whose code is another reading's (table facts)."""

    def __init__(self, files: Files, flow: FlowView, sites: Sites, typed: Any, bases: ClassBases, own: OwnRule,
                 wraps: WrapRule, skip: Iterable[str] = (),
                 kin: Callable[[Any], bool] = lambda _one: True) -> None:  # fmt: skip
        self.files, self.flow, self.sites, self.typed, self.bases = files, flow, sites, typed, bases
        self.own, self.wraps, self.skip, self.kin = own, wraps, frozenset(skip), kin
        #: the rules the way back reads by, whichever object a walk follows: what it finds is kept for all
        self._back = (kin, wraps)
        self._calls = {(one.site.span, one.site.kind): one for scope in sites.scopes()
                       for one in sites.calls_from(scope)}  # fmt: skip
        self._node_at: dict[Span, Node] = {}
        self._classes: dict[int, Any] = {}
        self._families: dict[DefKey, frozenset[DefKey]] = {}
        self._expressions: dict[Module, dict[Span, ast.expr]] = {}
        for node in files.calls:
            module = files.module_of(node)
            if module not in files.past:
                self._node_at[span_of(module, node)] = node
        self._values: Optional[list[tuple[_Def, bool]]] = None
        self._open: Optional[list[ast.Call]] = None
        #: the calls of a value that may make an object of some class of the files, by what is called
        self._called_as: dict[int, _Called] = {}
        self._class_at: dict[DefKey, Optional[frozenset[int]]] = {}
        #: the copy that reads what is called (:meth:`_teller`), and whether this is it, or a copy of it
        self._told_by: Optional[Follower] = None
        self._telling = False
        self._own_names: dict[DefKey, frozenset[str]] = {}
        self._objects_of: Optional[list[tuple[ast.expr, ast.expr]]] = None
        #: the calls that spread what they hand to a def a way back came to: what they hand is not read
        self.spreading: set[int] = set()
        self.todo: deque[tuple[_Walk, Node, Places, int]] = deque()
        self._origins: dict[int, frozenset[End]] = {}
        self._puts: dict[tuple[int, str], list[Back]] = {}
        self._libraries: Optional[set[str]] = None
        self._raw: dict[tuple[int, bool], frozenset[End]] = {}
        self._made: dict[tuple[int, bool], tuple[set[End], list[Back]]] = {}
        self._unseen: dict[int, tuple[dict[str, list[ast.expr]], set[str], bool]] = {}
        self._callers: dict[DefKey, Any] = {}
        self._where: dict[DefKey, Optional[frozenset[int]]] = {}
        #: the classes a round of :meth:`where_is` was asked for, None where none is under way
        self._asked: Optional[set[DefKey]] = None
        #: how many rounds each settling took, with how many classes it settled
        self.rounds: list[tuple[int, int]] = []
        self._handed: dict[tuple[int, str], list[ast.expr]] = {}
        self._own_roots = {one.split(".", 1)[0] for one in files.by_dotted}
        #: the expressions the object comes from (:meth:`walks`'), by their ids
        self.starts: set[int] = set()
        #: the classes of the files walked past, which the index holds not, each with a key of its own
        self._past: dict[DefKey, ast.ClassDef] = {}
        self._key_of: dict[int, DefKey] = {}
        for module in files.past:
            for made in ast.walk(files.trees[module]):
                if isinstance(made, ast.ClassDef):
                    key = DefKey(module, made.name, len(self._past))
                    self._past[key], self._key_of[id(made)] = made, key
        self._under_name: dict[str, list[DefKey]] = defaultdict(list)
        for module, tree in files.trees.items():
            for made in ast.walk(tree) if module not in files.past else ():
                held = self.class_key(made) if isinstance(made, ast.ClassDef) else None
                for base in made.bases if isinstance(made, ast.ClassDef) and held is not None else ():
                    if held is not None:
                        self._under_name[ast.unparse(base).rsplit(".", 1)[-1]].append(held)
        self._methods: Optional[dict[str, list[tuple[Union[ast.FunctionDef, ast.AsyncFunctionDef], DefKey]]]] = None
        self._typed_as: dict[tuple[int, frozenset[DefKey]], Optional[bool]] = {}
        self._module_at: dict[int, Optional[Module]] = {}
        self._computed: list[tuple[ast.expr, Optional[ast.expr], Optional[str]]] = []
        #: the reads by which a class of the files hands on, under the name it is asked for, an attribute of another
        #: object: (that object, the class)
        self._handing: list[tuple[ast.expr, DefKey]] = []
        for give, given, read in self._computed_reads():
            cls = self._hands_on(give) if given is not None and read is None else None
            if cls is not None and given is not None:
                self._handing.append((given, cls))
            else:
                self._computed.append((give, given, read))

    # --- the walk ---

    def walks(self, starts: Sequence[ast.expr]) -> list[Followed]:
        """Where the object each of *starts* gives goes.  They are told to the way back first, which may have been asked
        before they were known: what it kept is dropped."""
        self.starts |= {id(one) for one in starts}
        for kept in (self._made, self._raw, self._origins, self._where, self._unseen, self._puts, self._called_as,
                     self._class_at):  # fmt: skip
            kept.clear()  # type: ignore[attr-defined]
        self._told_by = None
        found = [_Walk(self) for _one in starts]
        for start, walk in zip(starts, found, strict=True):
            walk.give(start, ())
        self.run()
        return [walk.out for walk in found]

    def run(self) -> None:
        """Step every walk to its end.  One that loses the object ends there, as it may be anywhere from then on: with
        the steps as far from its start as that one, so what is told of it hangs on no order."""
        while self.todo:
            walk, node, places, far = self.todo.popleft()
            if not walk.out.lost or far == walk.far:
                walk.far = far
                walk.step(node, places)

    # --- what is asked of the views ---

    def node_of(self, key: DefKey) -> Node:
        return self._past[key] if key in self._past else self.flow.node_of(key)

    def class_key(self, node: Optional[Node]) -> Optional[DefKey]:
        """The key of the class *node*, of the corpus or of a file walked past."""
        if not isinstance(node, ast.ClassDef):
            return None
        if id(node) in self._key_of:
            return self._key_of[id(node)]
        record = self.flow.index.record_of(node)
        return record.key if record is not None else None

    def order(self, cls: DefKey) -> list[DefKey]:
        """*cls* and the classes above it, in Python's order; of a file walked past, by the names of the bases."""
        if cls not in self._past:
            return self.bases.order(cls) or [cls]
        found = [cls]
        for base in self._past[cls].bases:
            name = base.attr if isinstance(base, ast.Attribute) else base.id if isinstance(base, ast.Name) else ""
            found += [one for one, node in self._past.items() if node.name == name and one not in found]
        return found

    def classes(self, node: Node) -> Any:
        """mypy's classes of the value at *node* (a tuple), or None where none is known."""
        if id(node) not in self._classes:
            module = self.files.module_of(node)
            found = self._itself(node) if module in self.files.past else self.typed.receiver_classes(
                span_of(module, node))  # fmt: skip
            self._classes[id(node)] = found if isinstance(found, tuple) and found else None
        return self._classes[id(node)]

    def _itself(self, node: Node) -> Optional[tuple[DefKey, ...]]:
        """The class of ``self`` in a method of a class walked past, which mypy does not type here."""
        scope = self.files.binder(node.id, self.files.scope_of(node)) if isinstance(node, ast.Name) else None
        cls = self.files.parents.get(id(scope)) if isinstance(scope, _FUNCTIONS) else None
        if not isinstance(cls, ast.ClassDef) or not isinstance(scope, _FUNCTIONS) or not isinstance(node, ast.Name):
            return None
        first = [one.arg for one in (*scope.args.posonlyargs, *scope.args.args)][:1]
        if first != [node.id] or scope.decorator_list or (id(scope), node.id) in self.files.stores:
            return None
        return (self._key_of[id(cls)],)

    def family(self, cls: DefKey) -> frozenset[DefKey]:
        if cls not in self._families:
            if cls in self._past:
                name = self._past[cls].name
                below = {cls} | {one for one in self._past if cls in self.order(one)}
                for key in self._under_name.get(name, ()):  # a class of the corpus under it, by the name of its base
                    below |= self.family(key)
                self._families[cls] = frozenset(below)
            else:
                self._families[cls] = frozenset(one for some in self.bases.below(cls) for one in some)
        return self._families[cls]

    def every(self, cls: DefKey) -> frozenset[DefKey]:
        """Every class an object of *cls* may be, with the classes above each."""
        return frozenset(two for one in self.family(cls) for two in self.order(one))

    def may_stand(self, node: Node, kin: Callable[[Any], bool]) -> bool:
        """Whether mypy's classes let the object, or what holds it, be the value at *node*; *kin*: whether an object of
        a class may be the object itself.  A value of a class of the files holds it by its attributes alone."""
        got = self.classes(node)
        if got is None:
            return True
        for one in got:
            if isinstance(one, ClassObject):
                if kin(one):
                    return True
            elif self.typed.any_class(one) or kin(one):
                return True
            elif isinstance(one, OutsideType):
                if one.fqname not in LEAVES and one.fqname not in ("types.ModuleType", "builtins.function"):
                    return True
            elif isinstance(one, DefKey) and (one in self._past or self._protocol(one) or (
                    self.bases.outside_above(one)[0] - _ANY_BASE)):  # fmt: skip
                return True  # what any object of its form may be, or a container of the files' own by its outside base
        return False

    def open_calls(self) -> list[ast.Call]:
        """The calls that may land in a definition of the files no record names; and those of a value mypy types as a
        class, by no name of one, which may be any class below it."""
        if self._open is None:
            self._open = []
            for call in self.files.calls:
                site = self.called(call)
                if site is None or not site.outcomes or any(one.open for one in site.outcomes) or self._a_class_held(
                        call.func):  # fmt: skip
                    if self.files.builtin(call.func) is None and not self.outside_class(call.func):
                        self._open.append(call)
        return self._open

    def _a_class_held(self, func: ast.expr) -> bool:
        got = self.classes(func)
        if not got or not all(isinstance(one, ClassObject) for one in got):
            return False
        named = self._value_named(func) if isinstance(func, (ast.Name, ast.Attribute)) else set()
        return not any(isinstance(one, ClassValue) for one in named)

    def typed_as(self, node: Node, holders: frozenset[DefKey]) -> Optional[bool]:
        """Whether mypy's classes let the value at *node* be an object of one of *holders* or below; None where mypy
        gives it no class."""
        key = (id(node), holders)
        if key not in self._typed_as:
            self._typed_as[key] = self._by_types(node, holders)
        return self._typed_as[key]

    def _by_types(self, node: Node, holders: frozenset[DefKey]) -> Optional[bool]:
        got = self.classes(node)
        below = frozenset().union(*(self.family(one) for one in holders)) if holders else frozenset()
        for one in got or ():
            held = one.cls if isinstance(one, ClassObject) else one
            if isinstance(held, DefKey):
                if self.family(held) & below or self._protocol(held):
                    return True
            elif not self.typed.any_class(one) and isinstance(held, OutsideType) and any(
                    self._under(two, held.fqname) for two in below):  # fmt: skip
                return True
        return False if got is not None and not any(self.typed.any_class(one) for one in got) else None

    def may_be(self, node: Node, holders: Holders) -> bool:
        """Whether the value at *node* may be an object of one of *holders* or below (None: of any class): by mypy's
        classes, else by where it comes from.  One that comes from outside, or from nowhere the files say, may."""
        said = True if holders is None else self.typed_as(node, holders)
        if said is not None or holders is None:
            return bool(said)
        below = frozenset().union(*(self.family(one) for one in holders))
        for one in self.origins(node):
            cls = one.cls if isinstance(one, ClassValue) else one  # the class itself, for what is read off it
            if one in (UNKNOWN, UNSEEN, OUTSIDE) or (isinstance(cls, DefKey) and self.family(cls) & below):
                return True
        return False

    def origins(self, node: Node) -> frozenset[End]:
        """What the value at *node* comes from, followed back over the bindings the files spell, to every end: the
        classes of the files it is an object of, their defs and classes read as values, :data:`MODULE_OBJECT`,
        :data:`OUTSIDE` for what a call outside the files gives, :data:`LIBRARY`, :data:`UNSEEN` for what a caller
        nobody sees hands in, :data:`UNKNOWN` where the way back is not read."""
        if id(node) not in self._origins:
            found = set(self._ends(node))
            if _PART in found:  # an attribute by a computed name: a library's own where all it is read off is
                found = found - {_PART} | (set() if found <= {_PART, LIBRARY} else {UNKNOWN})
            if _METHOD in found:  # what a method no record places gives: from outside where the object is
                found = found - {_METHOD} | ({OUTSIDE} if found <= {_METHOD, OUTSIDE, LIBRARY} else {UNKNOWN})
            self._origins[id(node)] = frozenset(found)
        return self._origins[id(node)]

    def _ends(self, node: Node) -> frozenset[End]:
        """Every end of the way back from *node*.  Each expression is read once: those that come from one another share
        their ends (the strongly connected components, Tarjan's, with no recursion)."""
        root = (id(node), False)
        if root in self._raw:
            return self._raw[root]
        number: dict[tuple[int, bool], int] = {}
        low: dict[tuple[int, bool], int] = {}
        found: dict[tuple[int, bool], set[End]] = {}
        stack: list[tuple[int, bool]] = []

        def enter(at: Node, inside: bool) -> tuple[tuple[int, bool], Iterator[Back]]:
            key = (id(at), inside)
            ends, back = self._made_of(at, inside)
            number[key] = low[key] = len(number)
            found[key] = set(ends)
            stack.append(key)
            return key, iter(back)

        work = [enter(node, False)]
        while work:
            key, back = work[-1]
            for at, inside in back:
                other = (id(at), inside)
                if other in self._raw:
                    found[key] |= self._raw[other]
                elif other in number:
                    low[key] = min(low[key], number[other])
                else:
                    work.append(enter(at, inside))
                    break
            else:
                work.pop()
                if low[key] == number[key]:
                    group = stack[stack.index(key) :]
                    del stack[-len(group) :]
                    whole = frozenset(one for two in group for one in found[two])
                    self._raw.update(dict.fromkeys(group, whole))
                if work:
                    above = work[-1][0]
                    found[above] |= self._raw.get(key, found[key])
                    if key not in self._raw:
                        low[above] = min(low[above], low[key])
        return self._raw[root]

    def _walk_back(self, node: Node) -> Iterator[tuple[set[End], Node, bool]]:
        """Each expression the value at *node* comes from, with the ends it is itself."""
        seen, todo = {(id(node), False)}, [(node, False)]
        while todo:
            at, inside = todo.pop()
            ends, back = self._made_of(at, inside)
            yield ends, at, inside
            for one in back:
                if (id(one[0]), one[1]) not in seen:
                    seen.add((id(one[0]), one[1]))
                    todo.append(one)

    def end_of(self, node: Node, kinds: frozenset[str]) -> Optional[Node]:
        """An expression the value at *node* comes from that is one of *kinds* (:meth:`origins`); None where none is."""
        if not self.origins(node) & kinds:
            return None
        return next((at for ends, at, _inside in self._walk_back(node) if ends & (kinds | {_PART, _METHOD})), node)

    def partials_of(self, node: Node) -> list[ast.Call]:
        """The ``functools.partial`` calls the value at *node* comes from."""
        return [at for ends, at, _inside in self._walk_back(node) if _LOOSE in ends and isinstance(at, ast.Call)]

    def _made_of(self, node: Node, inside: bool) -> tuple[set[End], list[Back]]:
        if (id(node), inside) not in self._made:
            self._made[id(node), inside] = self._made_first(node, inside)
        return self._made[id(node), inside]

    def _made_first(self, node: Node, inside: bool) -> tuple[set[End], list[Back]]:
        """What the value at *node* is by itself -- with *inside*, what stands in it --, and what it comes from
        otherwise."""
        if isinstance(node, (ast.List, ast.Set, ast.Tuple, ast.Dict, *_COMPREHENSIONS)):
            return set(), _both(_items_of(node)) if inside else []
        if isinstance(node, (ast.Constant, ast.JoinedStr, ast.Compare)):
            return set(), []
        if isinstance(node, ast.Lambda):
            return {FunctionValue(node)}, []
        got = self.classes(node)
        settles = got is not None and not any(self.typed.any_class(one) or self._back[0](one) or isinstance(
            one, ClassObject) or getattr(one, "fqname", "") in {*_CALLABLES, "types.ModuleType"}
            for one in got)  # fmt: skip
        if settles and not inside:
            return {one if isinstance(one, DefKey) else OUTSIDE for one in got if not isinstance(one, ClassObject)
                    and getattr(one, "fqname", "") not in LEAVES | _CONTAINERS}, []  # fmt: skip
        if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)) and self.module_at(node) is not None:
            return {MODULE_OBJECT}, []
        if isinstance(node, (ast.Name, ast.Attribute)):
            value = self._value_named(node)
            if value:
                return set(value), []
            if self.outside_class(node):
                return {LIBRARY if not self._stored_into(node) else UNKNOWN}, []
        if isinstance(node, ast.Name):
            return self._name_back(node, inside)
        if isinstance(node, ast.Call):
            return self._call_back(node, inside)
        if isinstance(node, ast.Subscript):
            if "sys.modules" in self.files.whole_names(node.value):
                return {MODULE_OBJECT}, []
            return set(), _both([node.value]) if isinstance(node.slice, ast.Slice) else [(node.value, True)]
        if isinstance(node, ast.IfExp):
            return set(), [(node.body, inside), (node.orelse, inside)]
        if isinstance(node, ast.BoolOp):
            return set(), [(one, inside) for one in node.values]
        if isinstance(node, (ast.NamedExpr, ast.Starred, ast.Await)):
            return set(), [(node.value, inside)]
        if isinstance(node, ast.BinOp):
            return set(), [(node.left, inside), (node.right, inside)] if inside else []
        if isinstance(node, ast.Attribute) and (module := self.module_at(node.value)) is not None:
            tree = self.files.trees[module]
            stores = self.files.stores.get((id(tree), node.attr), ())
            back = [(value, within or inside) for one in stores for value, within in self._gets(one)]
            back += self._puts_of(tree, node.attr) if inside else []
            return set() if back else {UNKNOWN}, back
        if isinstance(node, ast.Attribute):
            back = [(value, within or inside) for one in self._stores_of(node) for value, within in self._gets(one)]
            back += self._puts_in(node) if inside else []
            return set() if back else {UNKNOWN}, back
        return {UNKNOWN}, []

    def _name_back(self, node: ast.Name, inside: bool) -> tuple[set[End], list[Back]]:
        scope = self.files.binder(node.id, self.files.scope_of(node))
        if scope is None:
            return {UNKNOWN}, []
        ends: set[End] = set()
        back = [(value, within or inside) for one in self.files.stores.get((id(scope), node.id), ())
                for value, within in self._gets(one)]  # fmt: skip
        bound = bool(self.files.stores.get((id(scope), node.id)))
        if isinstance(scope, (*_FUNCTIONS, ast.Lambda)) and node.id in _parameters(scope):
            bound = True
            rest = node.id in _rests(scope)
            if inside or not rest:  # a rest is a tuple or a dict of its own: what stands in it is handed
                more, unseen = self._handed_by_unseen(scope, node.id)
                ends |= {UNSEEN} if unseen else set()
                seen = self._rest_handed(scope, node.id) if rest else [
                    *self._handed_in(scope, node.id), *self._default_of(scope, node.id)]  # fmt: skip
                back += _both([*seen, *more]) if rest else [(one, inside) for one in (*seen, *more)]
        for dotted, name in self.files.bound_by_import(scope, node.id):
            module = self.files.by_dotted.get(dotted)
            tree = self.files.trees.get(module) if module is not None else None
            stores = self.files.stores.get((id(tree), name), ()) if tree is not None and name else ()
            bound = bound or bool(stores)
            back += [(value, within or inside) for one in stores for value, within in self._gets(one)]
        back += self._puts_in(node) if inside else []
        return ends if bound else ends | {UNKNOWN}, back

    def _call_back(self, node: ast.Call, inside: bool) -> tuple[set[End], list[Back]]:
        if id(node) in self.starts:
            return {ITSELF}, []
        handed = [one for one in (*node.args, *(two.value for two in node.keywords)) if self._back[1](node, one)]
        if handed:
            return set(), [(one, inside) for one in handed]
        said, whole = self.files.builtin(node.func), self.files.whole_names(node.func)
        if said == "__import__" or whole & _LOADERS:
            return {MODULE_OBJECT}, []
        if said == "getattr" and node.args:
            return {_PART}, [(node.args[0], False)]
        if said in _PLAIN_RESULTS:
            return set(), []
        if ({said} | whole) & GIVES_BACK:
            return set(), _both(node.args) if inside else [(one, False) for one in node.args]
        if "functools.partial" in whole and node.args:
            return {_LOOSE}, [(node.args[0], False)]
        if isinstance(node.func, ast.Attribute) and node.func.attr in TAKES and self._takes(node.func.value):
            more = [(one, True) for one in node.args[1:]] + [(one, False) for one in node.args[1:]]
            return set(), [(node.func.value, True), *more]
        made = self._made_by(node)
        if made:
            return set(made), []
        given = self._gives(node)
        if given:  # a generator's yields stand in what it gives
            return set(), _both(given) if inside else [(one, False) for one in given]
        if said is not None or self.outside_class(node.func):
            return {OUTSIDE}, []
        return ({_METHOD}, [(node.func.value, False)]) if isinstance(node.func, ast.Attribute) else ({UNKNOWN}, [])

    def _stored_into(self, node: Node) -> bool:
        """Whether a file stores into the library *node* is read off, in any form: what is there is not all its own."""
        if self._libraries is None:
            into = [one.value for some in self.files.attribute_stores.values() for one in some]
            into += [one.args[0] for one in self.files.calls
                     if one.args and self.files.builtin(one.func) in ("setattr", "delattr", "vars")]  # fmt: skip
            into += [one.func.value for one in self.files.calls if isinstance(one.func, ast.Attribute)
                     and one.func.attr in ("__setattr__", "__delattr__")]  # fmt: skip
            into += [one.value for one in self.files.namespaces if isinstance(one, ast.Attribute)]
            self._libraries = {whole.split(".", 1)[0] for one in into for whole in self.files.whole_names(one)
                               if self.outside_class(one)}  # fmt: skip
        return bool({whole.split(".", 1)[0] for whole in self.files.whole_names(node)} & self._libraries)

    def _takes(self, node: Node) -> bool:
        """Whether the value at *node* may be a container: no class of the files alone."""
        got = self.classes(node)
        return got is None or any(self.typed.any_class(one) or isinstance(one, OutsideType) for one in got)

    def _value_named(self, node: Union[ast.Name, ast.Attribute]) -> set[End]:
        """The def or class of the files *node* names: by its scope, by an import, off a class or an object."""
        found: set[End] = set()
        homes: list[tuple[Optional[Node], str]] = []
        if isinstance(node, ast.Name):
            scope = self.files.binder(node.id, self.files.scope_of(node))
            homes = [(scope, node.id)]
            for dotted, name in self.files.bound_by_import(scope, node.id) if scope is not None else ():
                module = self.files.by_dotted.get(dotted)
                homes.append((self.files.trees.get(module) if module is not None else None, name))
        elif (module := self.module_at(node.value)) is not None:
            homes = [(self.files.trees[module], node.attr)]
        else:
            got = self.classes(node.value)
            for one in got or ():
                held = one.cls if isinstance(one, ClassObject) else one
                for cls in self.family(held) if isinstance(held, DefKey) else ():
                    found |= {FunctionValue(two, True) for key in self.order(cls)
                              for two in getattr(self.node_of(key), "body", ())
                              if isinstance(two, _FUNCTIONS) and two.name == node.attr and not {
                                  ast.unparse(three) for three in two.decorator_list} & _PROPERTIES}  # fmt: skip
            return found
        for home, name in homes:
            if home is None or (id(home), name) in self.files.stores:
                continue
            for one in self.files.defs.get((id(home), name), ()):
                key = self.class_key(one)
                found |= {ClassValue(key)} if key is not None else (
                    {FunctionValue(one)} if isinstance(one, _FUNCTIONS) else set())
        return found

    def _stores_of(self, node: ast.Attribute) -> list[ast.Attribute]:
        """The stores of the attribute *node* reads that may be on its object, as mypy tells them apart."""
        holders = self.holders_at(node.value)
        return [one for one in self.files.attribute_stores.get(node.attr, ())
                if holders is None or self.typed_as(one.value, holders) is not False]  # fmt: skip

    def _gets(self, target: ast.expr) -> list[Back]:
        """What a store gives its *target*: the value, or what stands in the one looped over or taken apart."""
        at: Node = target
        up = self.files.parents.get(id(at))
        while isinstance(up, (ast.Tuple, ast.List, ast.Starred)):
            at, up = up, self.files.parents.get(id(up))
        values = self._value_at(target)
        if isinstance(up, (ast.For, ast.AsyncFor, ast.comprehension)):
            return _both(values, inside=True)
        if isinstance(up, ast.withitem):
            return _both(values)
        apart = at is not target and values != [target]
        same = isinstance(up, (ast.Assign, ast.AnnAssign)) and values == [up.value]
        return _both(values, inside=True) if apart and same else [(one, False) for one in values]

    def _puts_in(self, node: Union[ast.Name, ast.Attribute]) -> list[Back]:
        """What is put in the container *node* names, by an item's store or a method that puts, at every read of the
        name."""
        if isinstance(node, ast.Name):
            return self._puts_of(self.files.binder(node.id, self.files.scope_of(node)), node.id)
        return self._puts_at((0, node.attr), self.files.attributes.get(node.attr, ()))

    def _puts_of(self, scope: Optional[Node], name: str) -> list[Back]:
        key = (id(scope), name)
        if key in self._puts:
            return self._puts[key]
        reads: list[ast.expr] = [*self.files.loads.get(key, ())]
        for other, local in self._names_of_global(scope, name):
            reads += self.files.reads(other, local)
        if isinstance(scope, ast.Module):
            module = self.files.module_of_scope[id(scope)]
            reads += [one for one in self.files.attributes.get(name, ()) if self.module_at(one.value) is module]
        return self._puts_at(key, reads)

    def _puts_at(self, key: tuple[int, str], reads: Iterable[ast.expr]) -> list[Back]:
        if key not in self._puts:
            found: list[Back] = []
            self._puts[key] = found
            for read in reads:
                up = self.files.parents.get(id(read))
                while isinstance(up, ast.Subscript) and up.value is read and isinstance(
                        self.files.parents.get(id(up)), (ast.Subscript, ast.Attribute)):  # fmt: skip
                    read, up = up, self.files.parents.get(id(up))
                if isinstance(up, ast.Subscript) and up.value is read and not isinstance(up.ctx, ast.Load):
                    found += _both([value for value, _within in self._gets(up)])
                call = self.files.parents.get(id(up)) if isinstance(up, ast.Attribute) and up.attr in PUTS else None
                if isinstance(call, ast.Call) and call.func is up:
                    found += _both([*call.args, *(one.value for one in call.keywords)])
        return self._puts[key]

    def _names_of_global(self, scope: Optional[Node], name: str) -> list[tuple[Node, str]]:
        """Where other files bind the global *name* of the module *scope* by an import."""
        module = self.files.module_of_scope.get(id(scope)) if isinstance(scope, ast.Module) else None
        dotted = next((one for one, held in self.files.by_dotted.items() if held is module), None)
        return self.files.imported.get((dotted, name), []) if dotted is not None and module is not None else []

    def _default_of(self, def_: Node, name: str) -> list[ast.expr]:
        args = getattr(def_, "args", None)
        if args is None:
            return []
        plain = [*args.posonlyargs, *args.args]
        pairs = [*zip(plain[len(plain) - len(args.defaults) :], args.defaults, strict=True),
                 *zip(args.kwonlyargs, args.kw_defaults, strict=True)]  # fmt: skip
        return [given for one, given in pairs if one.arg == name and given is not None]

    def _rest_handed(self, def_: Node, name: str) -> list[ast.expr]:
        """What the callers the records give *def_* hand its ``*args`` or ``**kwargs`` *name*."""
        module = self.files.module_of(def_)
        record = self.flow.index.record_of(def_) if module not in self.files.past else None
        if record is None or not isinstance(def_, _FUNCTIONS):
            return []
        method = isinstance(self.files.parents.get(id(def_)), ast.ClassDef)
        calls = [self.call_at(one.site.site.span) for one in self.callers_of(record.key).calls]
        return [given for call in calls if isinstance(call, ast.Call)
                for given in (*call.args, *(one.value for one in call.keywords))
                if name in _taking(def_, call, given, method)]  # fmt: skip

    def _made_by(self, call: ast.Call) -> set[DefKey]:
        """The classes of the files whose object *call* makes: the one it names; else, by the call record, those whose
        ``__init__`` it runs, which a class below may have from above."""
        named = self._value_named(call.func) if isinstance(call.func, (ast.Name, ast.Attribute)) else set()
        found = {one.cls for one in named if isinstance(one, ClassValue)}
        for whole in self.files.whole_names(call.func):
            dotted, _dot, name = whole.rpartition(".")
            module = self.files.by_dotted.get(dotted)
            for node in self.files.classes_named(self.files.trees[module], name) if module is not None else ():
                key = self.class_key(node)
                found |= {key} if key is not None else set()
        site = self.called(call)
        if not found and site is not None and self._constructs(call):
            inits = [self.flow.node_of(target.def_) for outcome in site.outcomes for target in outcome.targets]
            return {key for one in inits if (key := self.class_key(self.files.parents.get(id(one)))) is not None}
        return found

    def _constructs(self, call: ast.Call) -> bool:
        site = self.called(call)
        return site is not None and bool(site.outcomes) and all(
            one.targets and not one.open and all(target.def_.qualname.endswith("__init__") for target in one.targets)
            for one in site.outcomes)  # fmt: skip

    def _handed_by_unseen(self, def_: Node, name: str) -> tuple[list[ast.expr], bool]:
        """What the calls no record gives *def_*, those spelled with its name and those of a value that may be its class
        (:meth:`_may_make`), may hand its parameter *name*; and whether a caller nobody sees may hand it more: one
        outside the files, or one that spreads what it hands.  The one takes nothing off the other: what is seen counts
        beside what is not."""
        if id(def_) not in self._unseen:
            self._unseen[id(def_)] = self._unseen_calls(def_) if isinstance(def_, _FUNCTIONS) else ({}, set(), True)
        given, spread, unseen = self._unseen[id(def_)]
        return given.get(name, []), unseen or name in spread

    def _unseen_calls(self, def_: Union[ast.FunctionDef, ast.AsyncFunctionDef]) -> tuple[
            dict[str, list[ast.expr]], set[str], bool]:  # fmt: skip
        """What the calls no record gives *def_* hand each parameter, the parameters a spread may bind, and whether a
        stop says more callers than those spelled with the name."""
        module = self.files.module_of(def_)
        record = self.flow.index.record_of(def_) if module not in self.files.past else None
        stops = self.callers_of(record.key).stops if record is not None else ("missed:",)
        cls = self.class_key(self.files.parents.get(id(def_)))
        calls: dict[int, ast.Call] = {}
        by_value: set[int] = set()
        unseen = False
        for stop in stops:
            if stop.startswith(("missed:", "reference:")):
                calls.update({id(one): one for one in self.spelled_calls(def_)
                              if not self._spread_elsewhere(def_, one)})  # fmt: skip
            elif stop.startswith((INIT_DYNAMIC, INIT_VALUE)) and cls is not None and not self._telling:
                made = {id(one): one for one in self.open_calls() if _can_take(def_, one, True)
                        and self._may_make(one, cls)}  # fmt: skip
                by_value |= set(made) - set(calls)
                calls.update(made)
            elif (stop,) != NO_CALLER:
                unseen = True
        method = isinstance(self.files.parents.get(id(def_)), ast.ClassDef)
        found: dict[str, list[ast.expr]] = defaultdict(list)
        spread: set[str] = set()
        for call in calls.values():
            stars = {id(one.value) for one in call.keywords if one.arg is None}
            for given in (*call.args, *(one.value for one in call.keywords)):
                for name in _taking(def_, call, given, method):
                    if isinstance(given, ast.Starred) or id(given) in stars:
                        spread.add(name)
                        self.spreading.add(id(call))
                    elif id(call) not in by_value or not self._of_no_kin(given):
                        found[name].append(given)
        return found, spread, unseen

    # --- who may call a constructor by a value (design_v37 d2 section 4; R1854) ---

    def _may_make(self, call: ast.Call, cls: DefKey) -> bool:
        """Whether the call of a value *call* may make an object of *cls*, or of a class below it.  What is called is
        told first:

        - by mypy, where it names classes for it; not where it names objects alone, which are no class;
        - by a name of the class it is read by, or by a name computed at run time, off what may be a module;
        - else by where the class itself goes as a value, handed on from each place that names it, or takes it of an
          object (:meth:`where_named`): it is called there and nowhere else; where that walk loses it, wherever the way
          back of what is called comes to it or ends open.

        What is raised makes no object of a class that is no exception's."""
        teller = self._teller()
        said = teller._told_of(call)
        family = self.family(cls)
        if said.typed is not None:
            return any((one in family or cls in self.family(one)) if isinstance(one, DefKey) else self._under(
                cls, one.fqname) for one in said.typed)  # fmt: skip
        if isinstance(self.files.parents.get(id(call)), ast.Raise) and not self._may_be_raised(cls):
            return False
        if said.by_name or any(said.names & self._names_of(one) for one in family):
            return True
        where = teller.where_named(cls)
        return bool(said.opened or said.classes & family) if where is None else id(call.func) in where

    def _may_be_raised(self, cls: DefKey) -> bool:
        """Whether *cls* may be an exception's class: by a builtin exception above it, or a base that is not told."""
        if cls in self._past:
            return True
        above, unread = self.bases.outside_above(cls)
        known = [getattr(builtins, one.removeprefix("builtins."), None) for one in above - _ANY_BASE]
        return unread or any(not isinstance(one, type) or issubclass(one, BaseException) for one in known)

    def _teller(self) -> Follower:
        """The copy that reads what is called: a constructor's callers by a value count as unseen there, so that what is
        called hangs on no answer of :meth:`_may_make`.  It tells less than this one, never more."""
        if self._telling:
            return self
        if self._told_by is None:
            by = copy.copy(self)
            by._made, by._raw, by._origins, by._unseen, by._puts = {}, {}, {}, {}, {}
            by._where, by._asked, by._called_as, by._class_at, by._typed_as = {}, None, {}, {}, dict(self._typed_as)
            by.spreading, by._telling = set(), True
            self._told_by = by
        return self._told_by

    def _told_of(self, call: ast.Call) -> _Called:
        if id(call) not in self._called_as:
            self._called_as[id(call)] = self._read_called(call.func)
        return self._called_as[id(call)]

    def _read_called(self, func: ast.expr) -> _Called:
        got = self.classes(func)
        if got and not any(self.typed.any_class(one) for one in got):
            if all(isinstance(one, ClassObject) for one in got):
                return _Called(typed=tuple(one.cls for one in got))
            if not any(isinstance(one, ClassObject) or getattr(one, "fqname", "") in _CALLABLES for one in got):
                return _Called(typed=())  # an object: its __call__ runs
        names: set[str] = set()
        by_name = False
        for _ends, at, _inside in self._walk_back(func):
            if isinstance(at, ast.Name):
                names.add(at.id)
            elif isinstance(at, ast.Attribute):
                names.add(at.attr)
                by_name |= at.attr in ("__dict__", "__globals__", "f_globals", "f_locals")
            elif isinstance(at, ast.Call):
                said, whole = self.files.builtin(at.func), self.files.whole_names(at.func)
                by_name |= said in _NAMESPACES or bool(whole & {"inspect.getmembers", "inspect.getattr_static"})
                if said == "getattr" and len(at.args) >= 2:
                    text = _text(at.args[1])
                    names |= {text} if text is not None else set()
                    by_name |= text is None and (
                        self.module_at(at.args[0]) is not None or self._may_be_module(at.args[0]))  # fmt: skip
        ends = self.origins(func)
        return _Called(None, frozenset(one.cls for one in ends if isinstance(one, ClassValue)), frozenset(names),
                       by_name, bool(ends & _OPEN_ENDS))  # fmt: skip

    def _names_of(self, cls: DefKey) -> frozenset[str]:
        """The names a module's attribute gives the class *cls* by: its own, and those the files import it under."""
        if cls not in self._own_names:
            node = self.node_of(cls)
            named = getattr(node, "name", "")
            self._own_names[cls] = frozenset({named, *(local for _scope, local in self._names_of_global(
                self.files.outer.get(id(node)), named))})  # fmt: skip
        return self._own_names[cls]

    def where_named(self, cls: DefKey) -> Optional[frozenset[int]]:
        """The expressions *cls* itself, or a class below it, may be at as a value, by a walk from each read of its name
        and from each ``type(v)`` that may be it, but a print's argument (:meth:`_made_a_text`); None where the walk
        loses it, or the class goes further than its name (:meth:`_goes_further`)."""
        nodes = [node for one in self.family(cls) if isinstance(node := self.node_of(one), ast.ClassDef)]
        if cls not in self._class_at and any(self._goes_further(node) for node in nodes):
            self._class_at[cls] = None
        if cls not in self._class_at:
            def own(node: ast.Attribute, call: Optional[ast.Call]) -> Optional[str]:
                if node.attr not in TAKES:
                    return END  # an attribute of the class, or a method of what holds it that gives nothing of it
                return SAME if call is not None else f"read by .{node.attr}"

            other = copy.copy(self)
            other.todo, other.own, other.wraps, other.kin = deque(), own, lambda _call, _node: False, lambda _one: True
            walk = _Walk(other)
            for read in [one for node in nodes for one in self._class_reads(node)]:
                if not self._made_a_text(read):
                    walk.give(read, ())
            for given, value in self._classes_handed():
                if self.may_be(value, frozenset({cls})):
                    walk.give(given, ())
            other.run()
            self._class_at[cls] = frozenset(walk.out.seen) if not walk.out.lost else None
        return self._class_at[cls]

    def _goes_further(self, node: ast.ClassDef) -> bool:
        """Whether the class *node* is handed on where no read of its name does it: to a decorator that is no
        ``dataclass``, to a metaclass, by an import of every name of its module, by ``__subclasses__`` of a class above
        it."""
        module = self.files.module_of(node)
        dotted = [one for one, held in self.files.by_dotted.items() if held is module]
        if self.files.attributes.get("__subclasses__") or any(self.files.stars.get(one) for one in dotted):
            return True
        return any(one.arg == "metaclass" for one in node.keywords) or any(
            ast.unparse(one.func if isinstance(one, ast.Call) else one).rsplit(".", 1)[-1] != "dataclass"
            for one in node.decorator_list)  # fmt: skip

    def _made_a_text(self, given: ast.expr) -> bool:
        """Whether *given* is handed to a use to report, a print's argument: it makes a text of it and keeps nothing."""
        up = self.files.parents.get(id(given))
        return isinstance(up, ast.Call) and isinstance(up.func, ast.Attribute) and up.func is not given and (
            self.own(up.func, up) == REPORT)  # fmt: skip

    def _classes_handed(self) -> list[tuple[ast.expr, ast.expr]]:
        """The ``type(v)`` and ``v.__class__`` of the files but a print's argument, each with its ``v``."""
        if self._objects_of is None:
            takes: list[tuple[ast.expr, ast.expr]] = [
                (one, one.args[0]) for one in self.files.calls
                if len(one.args) == 1 and self.files.builtin(one.func) == "type"]  # fmt: skip
            takes += [(one, one.value) for one in self.files.attributes.get("__class__", ())]
            self._objects_of = [one for one in takes if not self._made_a_text(one[0])]
        return self._objects_of

    def _of_no_kin(self, given: ast.expr) -> bool:
        """Whether mypy names classes for *given*, none of which the object followed may be of."""
        got = self.classes(given)
        return bool(got) and all(isinstance(one, ClassObject) or not (
            self.typed.any_class(one) or self.kin(one) or getattr(one, "fqname", "") == "types.ModuleType")
            for one in got)  # fmt: skip

    def _spread_elsewhere(self, def_: Node, call: ast.Call) -> bool:
        """Whether *call*, which spreads its arguments and so may bind any parameter of the method *def_*, is on an
        object that is surely not of its class (:meth:`where_is`)."""
        key = self.class_key(self.files.parents.get(id(def_)))
        if key is None or not isinstance(call.func, ast.Attribute) or not (any(
                isinstance(one, ast.Starred) for one in call.args) or any(one.arg is None for one in call.keywords)):
            return False
        said = self.typed_as(call.func.value, frozenset({key}))
        where = self.where_is(key) if said is None else None
        return said is False or (where is not None and id(call.func.value) not in where)

    def callers_of(self, key: DefKey) -> Any:
        if key not in self._callers:
            self._callers[key] = self.sites.callers_of(key)
        return self._callers[key]

    def spelled_calls(self, def_: Union[ast.FunctionDef, ast.AsyncFunctionDef]) -> list[ast.Call]:
        """The calls spelled with the name of *def_* it can take, on whatever object."""
        reads: list[ast.expr] = [*self.files.attributes.get(def_.name, ()), *self.files.named.get(def_.name, ())]
        method = isinstance(self.files.parents.get(id(def_)), ast.ClassDef)
        ups = [self.files.parents.get(id(one)) for one in reads]
        return [up for one, up in zip(reads, ups, strict=True) if isinstance(up, ast.Call) and up.func is one
                and _can_take(def_, up, method)]  # fmt: skip

    def _protocol(self, cls: DefKey) -> bool:
        return cls not in self._past and "typing.Protocol" in self.bases.outside_above(cls)[0]

    def _under(self, cls: DefKey, fqname: str) -> bool:
        if cls in self._past:
            own = {f"{one.module.path[:-3].replace('/', '.')}.{one.qualname}" for one in self.order(cls)}
            return fqname in own or fqname == "builtins.object"
        above, unread = self.bases.outside_above(cls)
        return unread or fqname in above or fqname == "builtins.object" or (
            bool(above - _ANY_BASE) and not fqname.startswith("builtins."))  # fmt: skip

    def holders_at(self, node: Node) -> Holders:
        """The corpus classes an object at *node* may be of, for a store into it; None where it may be any."""
        got = self.classes(node)
        if got is None or any(self.typed.any_class(one) for one in got):
            return None
        held = [one.cls if isinstance(one, ClassObject) else one for one in got]
        return frozenset(one for one in held if isinstance(one, DefKey))

    def outside_class(self, node: Node) -> bool:
        """Whether *node* names something outside the files, a builtin or by an import."""
        if self.files.builtin(node) is not None:
            return True
        whole = self.files.whole_names(node)
        return bool(whole) and not any(one.split(".", 1)[0] in self._own_roots for one in whole)

    def fields_of(self, func: Node) -> Optional[DefKey]:
        """The class *func* names where Python makes its ``__init__`` of its fields: a dataclass, a NamedTuple."""
        if not isinstance(func, (ast.Name, ast.Attribute)):
            return None
        found: list[ast.ClassDef] = []
        if isinstance(func, ast.Name):
            scope = self.files.binder(func.id, self.files.scope_of(func))
            for dotted, name in self.files.bound_by_import(scope, func.id) if scope is not None else ():
                module = self.files.by_dotted.get(dotted)
                found += self.files.classes_named(self.files.trees[module], name) if module is not None else []
            found += self.files.classes_named(scope, func.id) if scope is not None else []
        elif (module := self.module_at(func.value)) is not None:
            found = self.files.classes_named(self.files.trees[module], func.attr)
        if len(found) != 1 or self.files.module_of(found[0]) in self.files.past:
            return None
        generated = any("dataclass" in ast.unparse(one) for one in found[0].decorator_list) or any(
            ast.unparse(one).rsplit(".", 1)[-1] == "NamedTuple" for one in found[0].bases)  # fmt: skip
        own = any(isinstance(one, _FUNCTIONS) and one.name in ("__init__", "__new__") for one in found[0].body)
        record = self.flow.index.record_of(found[0]) if generated and not own else None
        return record.key if record is not None else None

    def function_called(self, call: ast.Call) -> list[Union[ast.FunctionDef, ast.AsyncFunctionDef]]:
        """The function at the top of a file *call* names, by an import or in the file itself, where every binding of
        the name is that def: a file walked past has no call records."""
        func = call.func
        found: list[Union[ast.FunctionDef, ast.AsyncFunctionDef]] = []
        homes = [(self.files.by_dotted.get(whole.rpartition(".")[0]), whole.rpartition(".")[2])
                 for whole in self.files.whole_names(func)]  # fmt: skip
        if not homes and isinstance(func, ast.Name) and isinstance(
                self.files.binder(func.id, self.files.scope_of(func)), ast.Module):  # fmt: skip
            homes = [(self.files.module_of(call), func.id)]
        for module, name in homes:
            tree = self.files.trees.get(module) if module is not None else None
            defs = [one for one in getattr(tree, "body", ()) if isinstance(one, _FUNCTIONS) and one.name == name]
            if len(defs) != 1 or (id(tree), name) in self.files.stores:
                return []
            found += defs
        return found

    def functions_named(self, name: str) -> list[Union[ast.FunctionDef, ast.AsyncFunctionDef]]:
        """The functions at the top of the files named *name*: what a module no import names gives by it."""
        return [one for tree in self.files.trees.values() for one in getattr(tree, "body", ())
                if isinstance(one, _FUNCTIONS) and one.name == name]  # fmt: skip

    def methods_named(self, name: str) -> list[tuple[Union[ast.FunctionDef, ast.AsyncFunctionDef], DefKey]]:
        """The methods of the files' classes named *name*, each with its class."""
        if self._methods is None:
            self._methods = defaultdict(list)
            for tree in self.files.trees.values():
                for node in ast.walk(tree):
                    key = self.class_key(node)
                    for one in node.body if isinstance(node, ast.ClassDef) and key is not None else ():
                        if isinstance(one, _FUNCTIONS) and key is not None:
                            self._methods[one.name].append((one, key))
        return self._methods.get(name, [])

    def constructors(self, func: Node) -> Optional[list[Union[ast.FunctionDef, ast.AsyncFunctionDef]]]:
        """The ``__init__`` defs a call of *func* may run, where mypy types it as classes of the files; else None."""
        got = self.classes(func)
        if got is None or not all(isinstance(one, ClassObject) and isinstance(one.cls, DefKey) for one in got):
            return None
        found: dict[int, Union[ast.FunctionDef, ast.AsyncFunctionDef]] = {}
        for cls in {two for one in got for two in self.family(one.cls)}:
            order = self.bases.order(cls)
            inits = [statement for one in order or () for statement in getattr(self.node_of(one), "body", ())
                     if isinstance(statement, _FUNCTIONS) and statement.name == "__init__"]  # fmt: skip
            if order is None or not inits:
                return None  # another base's, or the fields' own
            found[id(inits[0])] = inits[0]
        return list(found.values())

    def a_leaf(self, node: Node) -> bool:
        got = self.classes(node)
        return isinstance(node, (ast.Constant, ast.JoinedStr)) or (got is not None and all(
            getattr(one, "fqname", "") in LEAVES for one in got))  # fmt: skip

    def a_container(self, node: Node) -> bool:
        """Whether the value at *node* is a container and nothing else: by mypy's class, else by what it comes from: a
        display, or a call that makes one."""
        got = self.classes(node)
        if got is None or any(self.typed.any_class(one) for one in got):
            return not self.origins(node)
        return all(getattr(one, "fqname", "") in _CONTAINERS for one in got if getattr(one, "fqname", "") not in LEAVES)

    def module_at(self, node: Node) -> Optional[Module]:
        """The files' module *node* is by an import, ``sys.modules["a.b"]`` or ``sys.modules[__name__]``, itself or by
        the one value of its name; None for any other object."""
        if id(node) not in self._module_at:
            self._module_at[id(node)] = self._module_named(node)
        return self._module_at[id(node)]

    def _module_named(self, node: Node) -> Optional[Module]:
        spelled = self._by_sys_modules(node)
        if spelled is None and isinstance(node, ast.Name):
            scope = self.files.binder(node.id, self.files.scope_of(node))
            stores = self.files.stores.get((id(scope), node.id), ()) if scope is not None else ()
            values = [value for one in stores for value in self._value_at(one)]
            spelled = self._by_sys_modules(values[0]) if len(values) == 1 == len(stores) else None
        if spelled is not None:
            return spelled
        found = {self.files.by_dotted.get(one) for one in self.files.whole_names(node)} - {None}
        return next(iter(found), None)

    def call_at(self, span: Span) -> Optional[Node]:
        return self._node_at.get(span)

    def _by_sys_modules(self, node: Node) -> Optional[Module]:
        if not (isinstance(node, ast.Subscript) and "sys.modules" in self.files.whole_names(node.value)):
            return None
        if isinstance(node.slice, ast.Name) and node.slice.id == "__name__":
            return self.files.module_of(node)
        return self.files.by_dotted.get(_text(node.slice) or "")

    def called(self, call: ast.Call) -> Optional[Any]:
        """The CallSite of *call*, None where there is none (a file walked past)."""
        module = self.files.module_of(call)
        return self._calls.get((span_of(module, call), "call")) if module not in self.files.past else None

    def _hands_on(self, read: ast.expr) -> Optional[DefKey]:
        """The class whose ``__getattr__`` or ``__getattribute__`` gives back *read* as it is, a read under the name it
        was asked for."""
        def_ = self.files.around(read, (*_FUNCTIONS, ast.Lambda))
        if not isinstance(def_, _FUNCTIONS) or def_.name not in ("__getattr__", "__getattribute__") or not isinstance(
                self.files.parents.get(id(read)), ast.Return) or not isinstance(read, ast.Call):  # fmt: skip
            return None
        asked = [one.arg for one in (*def_.args.posonlyargs, *def_.args.args)][1:2]
        name = read.args[-1] if read.args else None
        if not isinstance(name, ast.Name) or [name.id] != asked or (id(def_), name.id) in self.files.stores:
            return None
        return self.class_key(self.files.parents.get(id(def_)))

    def _computed_reads(self) -> Iterator[tuple[ast.expr, Optional[ast.expr], Optional[str]]]:
        """:meth:`_computed_ones`, a namespace asked for one constant key by that key alone."""
        for give, given, name in self._computed_ones():
            up = self.files.parents.get(id(give)) if name is None else None
            if isinstance(up, ast.Subscript) and up.value is give and isinstance(up.ctx, ast.Load) and _text(up.slice):
                yield up, given, _text(up.slice)
                continue
            call = self.files.parents.get(id(up)) if isinstance(up, ast.Attribute) and up.attr == "get" else None
            if isinstance(call, ast.Call) and call.func is up and call.args and _text(call.args[0]):
                yield call, given, _text(call.args[0])
                continue
            yield give, given, name

    def _computed_ones(self) -> Iterator[tuple[ast.expr, Optional[ast.expr], Optional[str]]]:
        """Every read of an attribute otherwise than by ``o.a``: (the expression that gives it, the object, the name,
        None where not constant or where it gives them all); the object None for a file's own ``globals()``."""
        for call in self.files.calls:
            name = self.files.builtin(call.func)
            if name == "globals" or (name in ("locals", "vars") and not call.args and self.files.around(
                    call, (*_FUNCTIONS, ast.Lambda, ast.ClassDef)) is None):  # fmt: skip
                yield call, None, None
            elif name == "vars" and call.args:
                yield call, call.args[0], None
            elif name == "getattr" and len(call.args) >= 2:
                yield call, call.args[0], _text(call.args[1])
            elif isinstance(call.func, ast.Attribute) and call.func.attr == "__getattribute__" and call.args:
                plain = len(call.args) == 1
                yield call, call.func.value if plain else call.args[0], _text(call.args[-1])
            elif self.files.whole_names(call.func) & {"inspect.getmembers", "inspect.getattr_static"} and call.args:
                yield call, call.args[0], None
        for node in self.files.namespaces:
            if isinstance(node, ast.Attribute):
                yield node, node.value, None

    def readers(self, name: Optional[str], holders: Holders, module: Optional[Module]) -> Iterator[ast.expr]:
        """The reads that may give attribute *name* (None: any) of an object of *holders*, or global *name* of
        *module*."""
        if holders is not None and module is None:
            more = {cls for given, cls in self._handing if self.may_be(given, holders)} - holders
            while more:  # read off an object that hands it on
                holders |= more
                more = {cls for given, cls in self._handing if self.may_be(given, frozenset(more))} - holders
        some = self.files.attributes.get(name, []) if name is not None else [
            one for held in self.files.attributes.values() for one in held]  # fmt: skip
        pairs: list[tuple[ast.expr, ast.expr]] = [(one, one.value) for one in some]
        pairs += [(give, given) for give, given, read in self._computed
                  if given is not None and (read is None or name is None or read == name)]  # fmt: skip
        for one, given in pairs:
            at = self.module_at(given)
            if at is not None:
                if at is module:
                    yield one
            elif self.may_be(given, holders) if module is None else self._may_be_module(given):
                yield one
        for give, holder, read in self._computed:
            if holder is None and module is not None and self.files.module_of(give) is module and (
                    read is None or name is None or read == name):  # fmt: skip
                yield give

    def _may_be_module(self, node: Node) -> bool:
        """Whether the value at *node*, no module an import names, may be a module's object."""
        got = self.classes(node)
        if got is not None and not any(self.typed.any_class(one) for one in got):
            return any(getattr(one, "fqname", "") == "types.ModuleType" for one in got)
        return bool(self.origins(node) & {MODULE_OBJECT, UNKNOWN, UNSEEN})

    # --- one step back (R1774): what may be the value at a read, by the bindings the files spell ---

    def before(self, node: ast.expr, every: bool = False) -> list[ast.expr]:
        """The expressions whose value the one at *node* may be: a name's bindings, what each known caller hands its
        parameter, the stores of an attribute, what a wrapper's call is handed and what a call placed on corpus
        functions gives back; the arms of a choice; itself for any other expression.  With *every*, the stores into an
        attribute on any object mypy does not tell apart too, no walk asked."""
        if isinstance(node, ast.Call):
            handed = [one for one in (*node.args, *(two.value for two in node.keywords)) if self.wraps(node, one)]
            return handed or self._gives(node) or [node]
        if isinstance(node, ast.IfExp):
            return [node.body, node.orelse]
        if isinstance(node, ast.BoolOp):
            return list(node.values)
        if isinstance(node, ast.Name):
            scope = self.files.binder(node.id, self.files.scope_of(node))
            if scope is None:
                return [node]
            found = [value for one in self.files.stores.get((id(scope), node.id), ())
                     for value in self._value_at(one)]  # fmt: skip
            if isinstance(scope, (*_FUNCTIONS, ast.Lambda)):
                found.extend(self._handed_in(scope, node.id))
            for dotted, name in self.files.bound_by_import(scope, node.id):
                module = self.files.by_dotted.get(dotted)
                if module is not None and name:
                    found.extend(value for one in self.files.stores.get((id(self.files.trees[module]), name), ())
                                 for value in self._value_at(one))  # fmt: skip
            return found
        if isinstance(node, ast.Attribute):
            holders = self.holders_at(node.value)
            into = self.files.attribute_stores.get(node.attr, ())
            if every:
                into = [one for one in into if holders is None or self.typed_as(one.value, holders) is not False]
            else:
                into = [one for one in into if self.may_be(one.value, holders)]
            return [value for one in into for value in self._value_at(one)]
        return [node]

    def _gives(self, call: ast.Call) -> list[ast.expr]:
        """What the corpus functions *call* is placed on give back, [] where it is not placed on such alone."""
        site = self.called(call)
        nodes: list[Node] = []
        if site is not None and site.outcomes and all(one.targets and not one.open for one in site.outcomes):
            nodes = [self.flow.node_of(def_) for def_ in {
                target.def_ for outcome in site.outcomes for target in outcome.targets}]  # fmt: skip
        else:
            nodes += self.function_called(call)
        found: list[ast.expr] = []
        for node in nodes:
            if not isinstance(node, _FUNCTIONS) or node.name == "__init__":
                return []
            for one in ast.walk(node):
                if isinstance(one, (ast.Return, ast.Yield, ast.YieldFrom)) and one.value is not None and (
                        self.files.around(one, (*_FUNCTIONS, ast.Lambda)) is node):  # fmt: skip
                    found.append(one.value)
        return found

    def _value_at(self, target: ast.expr) -> list[ast.expr]:
        """What a store gives its *target*: the value assigned, the expression looped over, entered or taken apart."""
        at: Node = target
        up = self.files.parents.get(id(at))
        while isinstance(up, (ast.Tuple, ast.List, ast.Starred)):
            at, up = up, self.files.parents.get(id(up))
        if isinstance(up, (ast.Assign, ast.AnnAssign, ast.NamedExpr, ast.AugAssign)):
            value = up.value
            if value is None:
                return []
            if at is not target and isinstance(at, ast.Tuple) and isinstance(value, ast.Tuple) and len(at.elts) == len(
                    value.elts) and target in at.elts:  # fmt: skip
                return [value.elts[at.elts.index(target)]]
            return [value]
        if isinstance(up, (ast.For, ast.AsyncFor, ast.comprehension)):
            return [up.iter]
        if isinstance(up, ast.withitem):
            return [up.context_expr]
        return []

    def _handed_in(self, def_: Node, name: str) -> list[ast.expr]:
        if (id(def_), name) not in self._handed:
            self._handed[id(def_), name] = self._handed_seen(def_, name)
        return self._handed[id(def_), name]

    def _handed_seen(self, def_: Node, name: str) -> list[ast.expr]:
        module = self.files.module_of(def_)
        record = self.flow.index.record_of(def_) if module not in self.files.past else None
        args = getattr(def_, "args", None)
        if record is None or args is None or name not in {one.arg for one in (
                *args.posonlyargs, *args.args, *args.kwonlyargs)}:  # fmt: skip
            return []
        found = []
        for caller in self.callers_of(record.key).calls:
            try:
                given = self.flow.arguments_at(caller.site.site, record.key, caller.via, launched=caller.launched)
            except (ViewError, ValueError):
                continue
            arg = given.get(name)
            if arg is not None and arg.expr is not None:
                found.append(self._expression(arg.expr))
        return found

    def _expression(self, span: Span) -> ast.expr:
        """The outermost expression at *span*."""
        if span.module not in self._expressions:
            held: dict[Span, ast.expr] = {}
            for node in ast.walk(self.files.trees[span.module]):
                if isinstance(node, ast.expr):
                    held.setdefault(span_of(span.module, node), node)
            self._expressions[span.module] = held
        return self._expressions[span.module][span]

    def where_is(self, cls: DefKey) -> Optional[frozenset[int]]:
        """The expressions an object of *cls* or below may be at, by a walk of its own from the calls that make one and
        from ``self`` in its methods; None where that walk loses it, or the class is handed on as a value.  Asked where
        a method's name alone says who may call it.

        None is **not known**, and open wherever it is read: the read or the call that may be on such an object counts.
        One class's walk asks where another's are, and those may ask back.  So the classes are settled by rounds
        (:meth:`_settle`), from not known: each round answers every class asked for on the round before's answers, and
        no walk stands inside another.  A round only narrows, so its every answer covers all the places there are, as
        the first one's did; and the end is one, whichever class is asked first."""
        if self._asked is not None:
            self._asked.add(cls)
        elif cls not in self._where:
            self._settle(cls)
        return self._where.get(cls)

    def _settle(self, cls: DefKey) -> None:
        """Answer *cls*, and every class its answer rests on, by rounds until one moves nothing (:meth:`where_is`).
        What a round keeps rests on that round's answers, and goes with it."""
        settled = dict(self._where)
        self._teller()  # one for every round
        asked, found = {cls}, dict[DefKey, Optional[frozenset[int]]]()
        for turn in itertools.count(1):
            by = copy.copy(self)
            by._made, by._raw, by._origins, by._unseen, by._puts = {}, {}, {}, {}, {}
            by._called_as, by._class_at = {}, {}
            by._where, by._asked = {**settled, **found}, set()
            now = {one: by._followed_class(one) for one in asked}
            for one, was in found.items():
                here = now[one]
                if was is not None and (here is None or not here <= was):
                    raise WhereWidened(f"round {turn} says more places than the one before for {one}")
            more = by._asked - asked - set(settled)
            if now == found and not more:
                break
            asked, found = asked | more, now
        self._where.update(found)
        self.rounds.append((turn, len(found)))

    def _followed_class(self, cls: DefKey) -> Optional[frozenset[int]]:
        family = self.family(cls)
        nodes = [node for one in family if isinstance(node := self.node_of(one), ast.ClassDef)]
        methods = {one.name for node in nodes for one in node.body if isinstance(one, _FUNCTIONS)}
        for node in nodes:
            for read in self._class_reads(node):
                up = self.files.parents.get(id(read))
                if not (isinstance(up, (ast.Call, ast.Attribute)) and read in (getattr(up, "func", None), getattr(
                        up, "value", None))) and not self._no_value(read, up):  # fmt: skip
                    return None

        def own(node: ast.Attribute, call: Optional[ast.Call]) -> Optional[str]:
            if call is None:
                return END if node.attr not in ("__class__", "__dict__") else f"read by .{node.attr}"
            return BODY if node.attr in methods or node.attr not in TAKES else SAME

        other = copy.copy(self)
        other.todo, other.own, other.wraps = deque(), own, lambda _call, _node: False
        other.kin = lambda one: isinstance(one, DefKey) and bool(self.family(one) & family)
        walk = _Walk(other)
        for call in self.files.calls:
            if self._made_by(call) & family:
                walk.give(call, ())
        for node in nodes:
            for made in [one for base in self._metaclass_of(node) for one in ast.walk(base)]:
                if isinstance(made, ast.Call) and isinstance(made.func, ast.Attribute) and (
                        made.func.attr == "__call__"):  # what makes the object is the class's type's __call__ too
                    walk.give(made, ())
            for method in [one for one in node.body if isinstance(one, _FUNCTIONS)]:
                first = [*method.args.posonlyargs, *method.args.args][:1]
                if first and not {ast.unparse(one) for one in method.decorator_list} & {"staticmethod", "classmethod"}:
                    walk._name(method, first[0].arg, ())
        other.run()
        return frozenset(walk.out.seen) if not walk.out.lost else None

    def _class_reads(self, node: ast.ClassDef) -> list[ast.expr]:
        scope = self.files.outer.get(id(node))
        reads: list[ast.expr] = [*self.files.loads.get((id(scope), node.name), ())]
        for other, local in self._names_of_global(scope, node.name):
            reads += self.files.reads(other, local)
        if isinstance(scope, ast.Module):
            module = self.files.module_of_scope[id(scope)]
            reads += [one for one in self.files.attributes.get(node.name, ()) if self.module_at(one.value) is module]
        elif isinstance(scope, ast.ClassDef):  # a class inside a class, read off it or off an object of it
            reads += self.files.attributes.get(node.name, ())
        return reads

    def _no_value(self, read: Node, up: Optional[Node]) -> bool:
        """Whether *read*, a class's name, hands the class on to nobody: an annotation, a base, a type asked for."""
        if isinstance(up, ast.arguments):  # a parameter's annotation, or a default, which is a value
            return all(read is not one for one in (*up.defaults, *up.kw_defaults))
        if self._in_annotation(read):
            return True
        if isinstance(up, (ast.ClassDef, ast.arg, ast.AnnAssign, ast.ExceptHandler, *_FUNCTIONS)):
            return not (isinstance(up, ast.AnnAssign) and up.value is read)
        call = up if isinstance(up, ast.Call) else self.files.parents.get(id(up)) if isinstance(up, ast.Tuple) else None
        return isinstance(call, ast.Call) and self.files.builtin(call.func) in ("isinstance", "issubclass", "super")

    def _in_annotation(self, read: Node) -> bool:
        """Whether *read* stands in an annotation's type: ``dict[str, Cls]``, ``Cls | None``."""
        at, up = read, self.files.parents.get(id(read))
        while isinstance(up, (ast.Subscript, ast.BinOp, ast.Tuple, ast.List)):
            at, up = up, self.files.parents.get(id(up))
        return at is not read and (
            (isinstance(up, ast.arguments) and all(at is not one for one in (*up.defaults, *up.kw_defaults)))
            or (isinstance(up, (ast.arg, ast.AnnAssign)) and up.annotation is at)
            or (isinstance(up, _FUNCTIONS) and up.returns is at))  # fmt: skip

    def _metaclass_of(self, node: Node) -> list[Node]:
        named = [one.value for one in getattr(node, "keywords", ()) if one.arg == "metaclass"]
        found = [self.node_of(one.cls) for value in named if isinstance(value, (ast.Name, ast.Attribute))
                 for one in self._value_named(value) if isinstance(one, ClassValue)]  # fmt: skip
        return found

    def spelled(self, def_: Union[ast.FunctionDef, ast.AsyncFunctionDef]) -> Iterator[ast.expr]:
        """Every call spelled with the name of *def_*, with arguments it can take, and every other read of the name: a
        method's on an object that may be of its class, by mypy, by where it comes from (:meth:`may_be`), and where
        neither says, by where the objects of the class go (:meth:`where_is`)."""
        key = self.class_key(self.files.around(def_, (ast.ClassDef, *_FUNCTIONS)))
        reads: list[ast.expr] = list(self.files.attributes.get(def_.name, ()))
        if key is None:
            reads += self.files.named.get(def_.name, ())
        for read in reads:
            up = self.files.parents.get(id(read))
            if isinstance(up, ast.Call) and up.func is read and not _can_take(def_, up, key is not None):
                continue
            if key is not None and isinstance(read, ast.Attribute):
                if not self.may_be(read.value, frozenset({key})):
                    continue
                if self.typed_as(read.value, frozenset({key})) is None:
                    where = self.where_is(key)
                    if where is not None and id(read.value) not in where and not any(
                            isinstance(one, ClassValue) for one in self.origins(read.value)):  # fmt: skip
                        continue
            if not (isinstance(up, ast.Call) and up.func is read):
                yield read
            elif _can_take(def_, up, key is not None):
                yield up


class _Walk:
    def __init__(self, follower: Follower) -> None:
        self.by, self.files, self.out = follower, follower.files, Followed()
        self._at: set[tuple[int, Places]] = set()
        self._names: set[tuple[int, str, Places]] = set()
        self._attributes: set[tuple[Optional[str], Holders]] = set()
        self._globals: set[tuple[Module, str]] = set()
        self._into: set[int] = set()
        #: how many steps from the start the one under way is
        self.far = 0

    def give(self, node: Node, places: Places) -> None:
        """The object is the value at *node*, or stands at *places* of the tuple there; not where mypy's classes say
        another thing stands there."""
        if (id(node), places) not in self._at and self.by.may_stand(node, self.by.kin):
            self._at.add((id(node), places))
            self.by.todo.append((self, node, places, self.far + 1))
            self.out.seen[id(node)] = node

    def lose(self, node: Node, use: str) -> None:
        self.out.lost[Lost(self.files.module_of(node), getattr(node, "lineno", 0), use)] = None

    # --- one use ---

    def step(self, node: Node, places: Places) -> None:
        up = self.files.parents.get(id(node))
        if self.files.module_of(node).path in self.by.skip:
            return
        if isinstance(up, ast.Attribute):
            self._attribute_of(up, places)
        elif isinstance(up, ast.Call):
            if up.func is node and places == BOUND:
                self.out.uses.append(up)
            elif up.func is not node:
                self._handed(up, node, places)  # the object called itself: no object of the rules' is a callable
        elif isinstance(up, ast.keyword):
            call = self.files.parents[id(up)]
            if isinstance(call, ast.Call):
                self._handed(call, node, places)  # else a class statement's: its objects are classes
        elif isinstance(up, ast.AnnAssign) and up.value is not node:
            return  # an annotation
        elif isinstance(up, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
            for target in up.targets if isinstance(up, ast.Assign) else [up.target]:
                self._bind(target, places)
            if isinstance(up, ast.NamedExpr):
                self.give(up, places)
        elif isinstance(up, ast.AugAssign):
            self._bind(up.target, ())
        elif isinstance(up, ast.Tuple) and not any(isinstance(one, ast.Starred) for one in up.elts):
            self.give(up, (next(i for i, one in enumerate(up.elts) if one is node), *places))
        elif isinstance(up, ast.Dict) and node not in up.keys and _text(_key_of(up, node)) is not None:
            self.give(up, (str(_text(_key_of(up, node))), *places))
        elif isinstance(up, (ast.Tuple, ast.List, ast.Set, ast.Dict, ast.Starred)):
            self._container(up, places)
        elif isinstance(up, (ast.IfExp, ast.BoolOp, ast.Await)):
            if not (isinstance(up, ast.IfExp) and up.test is node):
                self.give(up, places)
        elif isinstance(up, _COMPREHENSIONS):
            self.give(up, ())
        elif isinstance(up, (ast.For, ast.AsyncFor, ast.comprehension)):
            if up.iter is node:
                self._bind(up.target, places)
        elif isinstance(up, ast.withitem):
            if up.optional_vars is not None:
                self._bind(up.optional_vars, places)
        elif isinstance(up, ast.Subscript):
            if up.value is node and isinstance(up.ctx, ast.Load):
                place = up.slice.value if isinstance(up.slice, ast.Constant) else None
                if not places or not isinstance(place, (int, str)) or places in (HELD, BOUND):
                    self.give(up, ())
                elif place == places[0]:
                    self.give(up, places[1:])
        elif isinstance(up, (ast.Return, ast.Yield, ast.YieldFrom)):
            self._returned(up, places)
        elif isinstance(up, ast.arguments):
            self._default(up, node, places)
        elif isinstance(up, ast.Lambda):
            self._comes_back(up, up)
        elif isinstance(up, (ast.ExceptHandler, ast.ClassDef)) or (
                isinstance(up, _FUNCTIONS) and (up.returns is node or node in up.decorator_list)):  # fmt: skip
            return  # an annotation, a handler's class, a class below: the family's own; a decorator: called, no more
        elif isinstance(up, ast.Match):
            for case in up.cases:
                for one in ast.walk(case.pattern):
                    held = getattr(one, "name", None) or getattr(one, "rest", None)
                    if isinstance(held, str):
                        around = self.files.around(up, (*_FUNCTIONS, ast.ClassDef, ast.Module))
                        assert around is not None
                        self._name(self.files.binder(held, around) or around, held, ())
        elif not isinstance(up, (ast.Expr, ast.Compare, ast.UnaryOp, ast.FormattedValue, ast.If, ast.While, ast.BinOp,
                                 ast.Slice, ast.Assert, ast.Delete)):  # fmt: skip
            self.lose(node, f"in a {type(up).__name__}")

    def _container(self, up: Node, places: Places) -> None:
        if isinstance(up, ast.Starred):
            above = self.files.parents.get(id(up))
            if isinstance(above, ast.Call):
                self._handed(above, up, places)
                return
        self.give(up, ())

    def _attribute_of(self, node: ast.Attribute, places: Places) -> None:
        if not isinstance(node.ctx, ast.Load):
            return  # a store into the object
        up = self.files.parents.get(id(node))
        call = up if isinstance(up, ast.Call) and up.func is node else None
        if places == HELD:
            self.give(call if call is not None else node, ())
            self.give(call if call is not None else node, HELD)
            return
        said = self.by.own(node, call) if not places else None
        if said == REPORT:
            self.out.uses.append(call if call is not None else node)
        elif said == SAME:
            self.give(call if call is not None else node, ())
        elif said == BODY and call is not None:
            self._into_self(call)
        elif said == METHOD:
            self.give(node, BOUND)
        elif said is not None:
            if said != END:
                self.lose(node, said)
        elif call is None:
            if node.attr in PUTS | TAKES:
                self.give(node, HELD)  # a method of its container handed on
        elif node.attr in TAKES:
            self._taken(call, node.attr, places)
        elif node.attr in PUTS | QUIET:
            return
        elif not self._into_self(call):
            self.give(call, ())  # of a container, or of what holds it

    def _taken(self, call: ast.Call, method: str, places: Places) -> None:
        """A container's method that gives what it holds; of a dict where the object stands under a constant key, by the
        key: ``get`` of another gives nothing of it, ``for k, v in d.items(): setattr(o, k, v)`` stores that name."""
        key = places[0] if places and isinstance(places[0], str) else None
        if key is None:
            self.give(call, ())
        elif method in ("get", "pop", "setdefault", "__getitem__") and call.args and _text(call.args[0]) is not None:
            if _text(call.args[0]) == key:
                self.give(call, places[1:])
        elif method == "copy":
            self.give(call, places)
        else:
            loop = self.files.parents.get(id(call))
            pair = loop.target if isinstance(loop, (ast.For, ast.AsyncFor)) and method == "items" else None
            names = [one for one in pair.elts if isinstance(one, ast.Name)] if isinstance(pair, ast.Tuple) else []
            if isinstance(pair, ast.Tuple) and len(names) == len(pair.elts) == 2:
                self._each_item(key, names[0], names[1], places[1:])
            else:
                self.give(call, ())

    def _each_item(self, key: str, name: ast.Name, value: ast.Name, places: Places) -> None:
        scope = self.files.binder(value.id, self.files.scope_of(value)) or self.files.scope_of(value)
        alone = self.files.stores.get((id(scope), name.id)) == [name]
        for read in self.files.reads(scope, value.id):
            call = self.files.parents.get(id(read))
            if alone and isinstance(call, ast.Call) and self.files.builtin(call.func) == "setattr" and (
                    len(call.args) == 3 and call.args[2] is read and isinstance(call.args[1], ast.Name)
                    and call.args[1].id == name.id):  # fmt: skip
                self._stored(call.args[0], key)
            else:
                self.give(read, places)

    def _into_self(self, call: ast.Call) -> bool:
        """Whether the call of a method on the object is placed on corpus methods whole; the object goes on as their
        first parameter."""
        site = self.by.called(call)
        if site is None or not site.outcomes or any(one.open or not one.targets for one in site.outcomes):
            return False
        for one in {target.def_ for outcome in site.outcomes for target in outcome.targets}:
            node = self.by.node_of(one)
            first = [*node.args.posonlyargs, *node.args.args][:1] if isinstance(node, _FUNCTIONS) else []
            if not first:
                return False
            self._name(node, first[0].arg, ())
        return True

    # --- bound ---

    def _bind(self, target: ast.expr, places: Places) -> None:
        if isinstance(target, ast.Name):
            scope = self.files.binder(target.id, self.files.scope_of(target))
            self._name(scope if scope is not None else self.files.scope_of(target), target.id, places)
        elif isinstance(target, ast.Attribute):
            self._stored(target.value, target.attr)
        elif isinstance(target, (ast.Tuple, ast.List)):
            whole = any(isinstance(one, ast.Starred) for one in target.elts)
            first = places[0] if places else None
            if isinstance(first, int) and not whole and 0 <= first < len(target.elts):
                self._bind(target.elts[first], places[1:])
            else:
                for one in target.elts:
                    self._bind(one, ())
        elif isinstance(target, ast.Starred):
            self._bind(target.value, ())
        elif isinstance(target, ast.Subscript):
            self._put(target.value, _text(target.slice))
        else:
            self.lose(target, f"bound by a {type(target).__name__}")

    def _put(self, container: ast.expr, key: Optional[str] = None) -> None:
        """The object is an item of *container* now, under *key* where constant: whatever holds it holds the object;
        an item of an object's namespace is an attribute, one of the file's a global."""
        called = self.files.builtin(container.func) if isinstance(container, ast.Call) else None
        if isinstance(container, ast.Attribute) and container.attr == "__dict__":
            self._stored(container.value, key)
        elif called == "vars" and isinstance(container, ast.Call) and container.args:
            self._stored(container.args[0], key)
        elif called == "globals":
            if key is None:
                self.lose(container, "stored in a module by a name not constant")
            else:
                self._name(self.files.trees[self.files.module_of(container)], key, ())
        elif isinstance(container, (ast.Name, ast.Attribute, ast.Tuple, ast.List)):
            self._bind(container, ())
        elif isinstance(container, ast.Subscript):
            self._put(container.value)
        elif isinstance(container, ast.Call) and isinstance(container.func, ast.Attribute) and (
                container.func.attr in TAKES):  # fmt: skip
            self._put(container.func.value)  # d.setdefault(k, []).append(x)
        elif isinstance(container, ast.Call):  # what a def of the files gives; a new object from outside holds it alone
            for one in self.by.before(container, every=True):
                if one is not container and id(one) not in self._into:
                    self._into.add(id(one))
                    self._put(one)
        else:
            self.lose(container, f"put in a {type(container).__name__}")

    def _name(self, scope: Node, name: str, places: Places) -> None:
        if (id(scope), name, places) in self._names:
            return
        self._names.add((id(scope), name, places))
        if isinstance(scope, ast.Module):
            self._global(self.files.module_of(scope), name)
        elif isinstance(scope, ast.ClassDef):
            key = self.by.class_key(scope)
            self._stored_in(name, frozenset({key}) if key is not None else None)
        for one in self.files.reads(scope, name):
            self.give(one, places)
        if not isinstance(scope, ast.Module):
            for held in self.files.locals.get(id(scope), ()):
                self.give(held, ())

    def _global(self, module: Module, name: str) -> None:
        if (module, name) in self._globals:
            return
        self._globals.add((module, name))
        dotted = next(one for one, held in self.files.by_dotted.items() if held is module)
        for scope, local in self.files.imported.get((dotted, name), ()):
            self._name(scope, local, ())
        for one in self.files.stars.get(dotted, ()):
            self.lose(self.files.trees[one], f"import * of {dotted}")
        for read in self.by.readers(name, None, module):
            self.give(read, ())

    def _stored(self, given: ast.expr, name: Optional[str]) -> None:
        """Stored in attribute *name* (None: a name not constant) of the object at *given*."""
        module = self.by.module_at(given)
        if module is None and self.files.whole_names(given) and self.by.outside_class(given):
            self.lose(given, "stored in a library's module")
            return
        if module is not None:
            if name is None:
                self.lose(given, "stored in a module by a name not constant")
            else:
                self._name(self.files.trees[module], name, ())
            return
        holders = self.by.holders_at(given)
        if holders is not None and not holders:
            self.lose(given, "stored in an object from outside")
        self._stored_in(name, holders)

    def _stored_in(self, name: Optional[str], holders: Holders) -> None:
        if (name, holders) in self._attributes:
            return
        self._attributes.add((name, holders))
        for one in holders or ():
            self._store_otherwise(one, name)
        for read in self.by.readers(name, holders, None):
            self.give(read, ())

    def _store_otherwise(self, cls: DefKey, name: Optional[str]) -> None:
        """A store of attribute *name* on an object of *cls* runs what its family says a store is: ``__setattr__``, the
        setter of a property.  The object goes on as the value handed there; what a getter or ``__getattribute__``
        gives, their own returns say."""
        for one in sorted(self.by.every(cls), key=lambda key: (key.module.path, key.qualname)):
            held = self.by.node_of(one)
            for statement in held.body if isinstance(held, ast.ClassDef) else ():
                if isinstance(statement, _FUNCTIONS) and (statement.name == "__setattr__" or (
                        statement.name == name and any(ast.unparse(two).endswith(".setter")
                                                       for two in statement.decorator_list))):  # fmt: skip
                    plain = [*statement.args.posonlyargs, *statement.args.args]
                    if len(plain) > 1:
                        self._name(statement, plain[-1].arg, ())

    # --- handed on ---

    def _handed(self, call: ast.Call, node: Node, places: Places) -> None:
        wrapped = self.by.wraps(call, node)
        if wrapped:
            self.give(call, ())
        said = self.files.builtin(call.func)
        whole = {said} if said is not None else self.files.whole_names(call.func)
        if whole & LOOKS:
            return
        if said == "getattr" and call.args and call.args[0] is node:
            self._read_by_name(call, places)
            return
        if whole & GIVES_BACK:
            self.give(call, ())
            return
        if said == "setattr" and len(call.args) == 3:
            self._stored(call.args[0], _text(call.args[1])) if call.args[2] is node else None
            return
        func = call.func
        if isinstance(func, ast.Attribute) and func.attr == "__setattr__" and node is call.args[-1]:
            plain = len(call.args) == 2
            self._stored(func.value if plain else call.args[0], _text(call.args[0 if plain else 1]))
            return
        made = self.by.fields_of(func)
        if made is not None:
            self._stored_in(None, frozenset({made}))  # one of the fields of a class whose __init__ is generated
            return
        site = self.by.called(call)
        outcomes = site.outcomes if site is not None else ()
        for target in [one for outcome in outcomes for one in outcome.targets]:
            self._parameter(call, SiteKey(span_of(self.files.module_of(call), call), "call"), target, node, places)
        closed = {one.closed.name for one in outcomes if one.closed is not None}
        outside = not outcomes and (said is not None or self.by.outside_class(func))
        if wrapped:
            return
        if closed - _DATABASE or outside:
            self._outside(call, node)
        elif not outcomes and (defs := self.by.function_called(call)):
            for def_ in defs:
                for name, at in _bound_to(def_, call, node, False, places):
                    self._name(def_, name, at)
        elif not outcomes or any(one.open for one in outcomes):
            self._anywhere(call, node, places)

    def _outside(self, call: ast.Call, node: Node) -> None:
        """Handed to code outside the files, which may keep it and give it back anywhere: lost, but for a text's method,
        which keeps nothing, and a container's that puts it in."""
        func = call.func
        if isinstance(func, ast.Attribute) and self.by.a_leaf(func.value):
            return
        if isinstance(func, ast.Attribute) and func.attr in PUTS and self.by.a_container(func.value):
            self._put(func.value)
            if func.attr == "setdefault":
                self.give(call, ())
            return
        self.lose(call, f"handed to code outside: {ast.unparse(func)[:60]}")

    def _anywhere(self, call: ast.Call, node: Node, places: Places) -> None:
        """Handed to a call no record places whole: to every definition of the files it may be, where the way back from
        what is called ends at those alone (:meth:`Follower.origins`): the methods of that name on what the object may
        be, a def, a class.  Lost otherwise: a callee of a computed name, one handed in by nobody seen, one from
        outside."""
        func = call.func
        inits = self.by.constructors(func)
        found: list[tuple[Any, bool]] = [(one, True) for one in inits or ()]
        if inits is None:
            if isinstance(func, ast.Attribute) and self.by.module_at(func.value) is None:
                if func.attr in PUTS and self.by._takes(func.value):
                    self._put(func.value)
                found += [(one, True) for one, cls in self.by.methods_named(func.attr)
                          if self.by.may_be(func.value, frozenset({cls}))]  # fmt: skip
                if self.by._may_be_module(func.value):
                    found += [(one, False) for one in self.by.functions_named(func.attr)]
                whence = self.by.origins(func.value)
                closed = not whence & _OPEN_ENDS and (bool(found) or func.attr in PUTS | QUIET | TAKES)
            else:
                whence, closed = frozenset(), False
            ends = self.by.origins(func)
            named = [one for one in ends if isinstance(one, (FunctionValue, ClassValue))]
            partly = self.by.partials_of(func) if _LOOSE in ends else []
            later = {one for made in partly for one in self.by.origins(made.args[0])}
            for one in named:
                found += self._runs(one) if one not in later else []
            for made in partly:
                self._through_partial(made, call, node, places)
            if not closed and not (named and not ends & _OPEN_ENDS):
                self._outside(call, node)
        for def_, method in found:
            if _can_take(def_, call, method):
                for name, at in _bound_to(def_, call, node, method, places):
                    self._name(def_, name, at)

    def _through_partial(self, made: ast.Call, call: ast.Call, node: Node, places: Places) -> None:
        """Handed to a call of what ``functools.partial`` *made*: after the arguments given there."""
        before = made.args[1:]
        spread = any(isinstance(one, ast.Starred) for one in (*before, *call.args)) or any(
            one.arg is None for one in (*made.keywords, *call.keywords))  # fmt: skip
        whole = ast.Call(made.args[0], [*before, *call.args], [*made.keywords, *call.keywords])
        for one in self.by.origins(made.args[0]):
            for def_, method in self._runs(one) if isinstance(one, (FunctionValue, ClassValue)) else ():
                bound = _bound_to(def_, whole, node, method, places) if not spread else [
                    (name, ()) for name in _parameters(def_)]  # fmt: skip
                for name, at in bound:
                    self._name(def_, name, at)

    def _runs(self, one: Union[FunctionValue, ClassValue]) -> list[tuple[Any, bool]]:
        if isinstance(one, FunctionValue):
            return [(one.node, one.method)]
        inits = [two for key in self.by.order(one.cls) for two in getattr(self.by.node_of(key), "body", ())
                 if isinstance(two, _FUNCTIONS) and two.name == "__init__"]  # fmt: skip
        return [(two, True) for two in inits[:1]]

    def _by_name(self, def_: Union[ast.FunctionDef, ast.AsyncFunctionDef], places: Places) -> None:
        """Given back to every call spelled with the def's name; where the name is handed on, to what may call it."""
        for one in self.by.spelled(def_):
            if isinstance(one, ast.Call):
                self.give(one, places)
            else:
                self._comes_back(def_, one)

    def _comes_back(self, def_: Node, value: Node) -> None:
        """Given back by the def or lambda *def_*, whose *value* stands somewhere otherwise than called: to what called
        it with the value handed, and to every call no record places that may be one of it."""
        up = self.files.parents.get(id(value))
        call = self.files.parents.get(id(up)) if isinstance(up, ast.keyword) else up
        if isinstance(call, ast.Call) and call.func is not value:
            self.give(call, ())
            self.give(call, HELD)
        method = isinstance(self.files.parents.get(id(def_)), ast.ClassDef)
        for one in self.by.open_calls():
            if isinstance(def_, (*_FUNCTIONS, ast.Lambda)) and _can_take(def_, one, method):
                self.give(one, ())

    @staticmethod
    def _placed(site: Optional[Any]) -> bool:
        return site is not None and any(one.targets for one in site.outcomes)

    def _read_by_name(self, call: ast.Call, places: Places) -> None:
        """getattr on the object: of a constant name, that attribute; else any of its own."""
        name = _text(call.args[1]) if len(call.args) > 1 else None
        up = self.files.parents.get(id(call))
        if name is None:
            if isinstance(up, ast.Call) and up.func is call:
                self.out.uses.append(up)  # one of its methods, called: a print, as far as is known
            else:
                self.give(call, ())  # what it holds, or a method of it; and whatever the rules' object may give besides
            return
        read = ast.copy_location(ast.Attribute(call.args[0], name, ast.Load()), call)
        said = self.by.own(read, up if isinstance(up, ast.Call) and up.func is call else None)
        if said == REPORT:
            self.out.uses.append(up if isinstance(up, ast.Call) else call)
        elif said == SAME:
            self.give(call, ())
        elif said not in (END, None):
            self.lose(call, str(said))

    def _parameter(self, call: ast.Call, site: SiteKey, target: Any, node: Node, places: Places) -> None:
        def_ = self.by.flow.node_of(target.def_)
        if not isinstance(def_, _FUNCTIONS):
            self.lose(call, f"handed to {target.def_.qualname}, no function")
            return
        at = span_of(self.files.module_of(node), node)
        try:
            bound = self.by.flow.arguments_at(site, target.def_, target.via)
        except (ViewError, ValueError):
            bound = {}
        names = [(name, places) for name, arg in bound.items() if arg.expr == at and name not in _rests(def_)]
        if not names:  # spread, or among the arguments no named parameter takes
            method = isinstance(self.files.parents.get(id(def_)), ast.ClassDef)
            first = {*_bound_to(def_, call, node, True, places)} if method else set()
            names = sorted({*_bound_to(def_, call, node, False, places), *first}, key=str) if not (
                method and self._on_an_object(call)) else sorted(first, key=str)  # fmt: skip
        for name, where in names:
            self._name(def_, name, where)

    def _on_an_object(self, call: ast.Call) -> bool:
        """Whether *call* is of a method on an object, which is its first parameter; not one read off a class."""
        got = self.by.classes(call.func.value) if isinstance(call.func, ast.Attribute) else ()
        return got is not None and not any(isinstance(one, ClassObject) for one in got) and (
            not isinstance(call.func, ast.Attribute) or self.by.module_at(call.func.value) is None)

    def _default(self, args: ast.arguments, node: Node, places: Places) -> None:
        owner = self.files.parents[id(args)]
        plain = [*args.posonlyargs, *args.args]
        pairs = [*zip(plain[len(plain) - len(args.defaults) :], args.defaults, strict=True),
                 *zip(args.kwonlyargs, args.kw_defaults, strict=True)]  # fmt: skip
        for one, given in pairs:
            if given is node:
                self._name(owner, one.arg, places)

    # --- given back ---

    def _by_syntax(self, def_: Node, places: Places) -> bool:
        """Given back by a method Python calls for a ``with``, a loop or an item: what those bind or give."""
        name, cls = getattr(def_, "name", ""), self.by.class_key(self.files.parents.get(id(def_)))
        if cls is None or name not in ("__enter__", "__iter__", "__next__", "__getitem__", "__call__"):
            return False
        if name == "__call__" and "builtins.type" in self.by.bases.outside_above(cls)[0]:
            for call in self.files.calls:  # its objects are the classes made with it, called by their names
                if any(cls in {self.by.class_key(two) for two in self.by._metaclass_of(self.by.node_of(one))}
                       for one in self.by._made_by(call)):  # fmt: skip
                    self.give(call, places)
            return True
        for held, then in self.files.by_syntax[name]:
            if self.by.may_be(held, frozenset({cls})):
                if name == "__getitem__" or isinstance(then, ast.Call):
                    self.give(then, places)
                else:
                    self._bind(then, places)
        return True

    def _returned(self, up: Node, places: Places) -> None:
        def_ = self.files.around(up, (*_FUNCTIONS, ast.Lambda))
        module = self.files.module_of(up)
        record = self.by.flow.index.record_of(def_) if isinstance(def_, _FUNCTIONS) and module not in self.files.past \
            else None  # fmt: skip
        if not isinstance(def_, _FUNCTIONS) or (record is None and module not in self.files.past):
            self.lose(up, "given back by a def with no record")
            return
        how = {ast.unparse(one.func if isinstance(one, ast.Call) else one) for one in def_.decorator_list}
        if how & _PROPERTIES:
            cls = self.files.around(def_, (ast.ClassDef,))
            held = self.by.flow.index.record_of(cls) if cls is not None else None
            for read in self.by.readers(def_.name, frozenset({held.key}) if held is not None else None, None):
                self.give(read, places)
            return
        if self._by_syntax(def_, places):
            return
        if how - _PLAIN_DECORATORS:
            self._comes_back(def_, def_)  # what the decorator was handed is called there
        if def_.name in ("__getattr__", "__getattribute__"):  # Python calls it for any read on an object of the class
            cls = self.files.around(def_, (ast.ClassDef,))
            held = self.by.flow.index.record_of(cls) if cls is not None else None
            if held is None:
                self.lose(up, f"given back by {def_.name}")
            else:
                for read in self.by.readers(None, frozenset({held.key}), None):
                    self.give(read, places)
            return
        if record is None:  # a file walked past: every call and read of its name, on any object
            self._by_name(def_, places)
            return
        callers = self.by.callers_of(record.key)
        if any(one.startswith(("missed:", "reference:", "site:handed")) for one in callers.stops):
            # a call or a read by its name that no site places: each that may be it
            self._by_name(def_, places)
        for one in callers.calls:
            at = self.by.call_at(one.site.site.span)
            if at is not None:
                self.give(at, places)  # one with no call of its own is the start of a thread or a process


_Def = Union[ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda]


def _both(values: Iterable[ast.expr], inside: bool = False) -> list[Back]:
    """*values* and what stands in them; with *inside* alike, for one more step in: how deep is not told."""
    return [(one, within) for one in values for within in ((True,) if inside else (False, True))]


def _items_of(node: Node) -> list[ast.expr]:
    """What stands in a display or a comprehension; of a ``**`` or a ``*``, the container spread there."""
    if isinstance(node, ast.Dict):
        return list(node.values)
    if isinstance(node, ast.DictComp):
        return [node.value]
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
        return [node.elt]
    return list(node.elts) if isinstance(node, (ast.List, ast.Set, ast.Tuple)) else []


def _rests(def_: _Def) -> set[str]:
    return {one.arg for one in (def_.args.vararg, def_.args.kwarg) if one is not None}


def _taking(def_: _Def, call: ast.Call, node: Node, method: bool) -> list[str]:
    """The parameters of *def_* the argument *node* of *call* may bind; of a *method*, the first one the object's."""
    plain = [one.arg for one in (*def_.args.posonlyargs, *def_.args.args)][1 if method else 0 :]
    only = [one.arg for one in def_.args.kwonlyargs]
    for i, one in enumerate(call.args):
        if one is node:
            if any(isinstance(two, ast.Starred) for two in call.args[: i + 1]):
                return [*plain[next(j for j, two in enumerate(call.args) if isinstance(two, ast.Starred)) :],
                        *_rests(def_)]  # fmt: skip
            return [plain[i]] if i < len(plain) else sorted(_rests(def_))
    given = next((one for one in call.keywords if one.value is node), None)
    if given is not None and given.arg is None:
        return [*plain, *only, *_rests(def_)]
    return [given.arg] if given is not None and given.arg in {*plain, *only} else sorted(_rests(def_))


def _bound_to(def_: _Def, call: ast.Call, node: Node, method: bool, places: Places) -> list[tuple[str, Places]]:
    """The parameters of *def_* the argument *node* of *call* may bind (:func:`_taking`), each with where the object
    stands in it: in ``*args`` by its number, in ``**kwargs`` by its name; spread, by the place it had."""
    plain = [one.arg for one in (*def_.args.posonlyargs, *def_.args.args)][1 if method else 0 :]
    named = {*plain, *(one.arg for one in def_.args.kwonlyargs)}
    rest, more = def_.args.vararg.arg if def_.args.vararg else None, def_.args.kwarg.arg if def_.args.kwarg else None

    def at_place(i: int, deeper: Places) -> list[tuple[str, Places]]:
        return [(plain[i], deeper)] if i < len(plain) else [(rest, (i - len(plain), *deeper))] if rest else []

    for i, one in enumerate(call.args):
        if one is node:
            starred = any(isinstance(two, ast.Starred) for two in call.args[:i])
            first = places[0] if places and isinstance(one, ast.Starred) else None
            if not starred and isinstance(first, int) and first >= 0:
                return at_place(i + first, places[1:])
            if not starred and not isinstance(one, ast.Starred):
                return at_place(i, places)
    for two in call.keywords:
        if two.value is node and two.arg is not None:
            return [(two.arg, places)] if two.arg in named else [(more, (two.arg, *places))] if more else []
        if two.value is node and places and isinstance(places[0], str):
            return [(places[0], places[1:])] if places[0] in named else [(more, places)] if more else []
    return [(name, ()) for name in _taking(def_, call, node, method)]


def _parameters(def_: Node) -> set[str]:
    args = def_.args if isinstance(def_, (*_FUNCTIONS, ast.Lambda)) else None
    if args is None:
        return set()
    every = [*args.posonlyargs, *args.args, *args.kwonlyargs, *(one for one in (args.vararg, args.kwarg) if one)]
    return {one.arg for one in every}


def _can_take(def_: _Def, call: ast.Call, method: bool) -> bool:
    """Whether Python can bind *call*'s arguments to *def_*'s parameters, by their number and their names."""
    args = def_.args
    if any(isinstance(one, ast.Starred) for one in call.args) or any(one.arg is None for one in call.keywords):
        return True
    plain = [one.arg for one in (*args.posonlyargs, *args.args)]
    static = any(isinstance(one, ast.Name) and one.id == "staticmethod" for one in getattr(def_, "decorator_list", ()))
    most = len(plain)  # a method read off its class is handed its first parameter too
    given = len(call.args)
    if given > most and args.vararg is None:
        return False
    names = {*plain, *(one.arg for one in args.kwonlyargs)}
    if args.kwarg is None and any(one.arg not in names for one in call.keywords):
        return False
    needed = most - len(args.defaults) - (1 if method and not static else 0)
    return given + len(call.keywords) >= needed or args.vararg is not None


def _key_of(up: ast.Dict, node: Node) -> Optional[ast.expr]:
    return next((key for key, value in zip(up.keys, up.values, strict=True) if value is node), None)


def _text(node: Union[ast.expr, None]) -> Optional[str]:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None
