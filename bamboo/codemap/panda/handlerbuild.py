"""The logger-handlers census (M1b; x13_cx/p228/M1b/design_m1b.d2.md, from M1 step 5b-2's design; the auditor's R637 -
R651, R1728): every setting of a logging object's handlers, level, filters or propagation in the corpus and the files
it walks past, each hit by its receiver and whether the build reads its effect -- applied to the base makers' Logger
records, so no reader re-applies it.

- **A positive list.**  Every use of a name of the ``logging`` package, however imported (core.bases), and of a logging
  object's settings (:data:`_METHODS`, :data:`_FIELDS`), called or not, by a constant name in getattr / setattr too, is
  either one of the known harmless uses or a hit.  A use of no known form is the form ``other``, unread.
- The files the table facts describe (panda.censusbuild.FACT_SOURCES, each held to its blob) are not scanned: what
  they set is the facts' to say -- PandaLogger's own handler at DEBUG, propagate False, and the level of ``panda`` the
  deployment's log_level gives.
- A receiver (:data:`RECEIVERS`) is a logging object by its registry name, not by the call that made it
  (``logging.getLogger`` is a registry; R637 1): ``loggers`` -- the base makers the 2c walk reaches (a wrapper's,
  through its wraps); ``root``; ``handler`` -- an element of other loggers' ``.handlers`` a loop reads (*makers*: those
  loggers, by their names in a walked-past file), or a handler made in place (none); ``names`` -- loggers named by
  constants (a literal dictConfig's, a walked-past file's); ``unknown``.  A receiver mypy gives only classes that are
  none of logging's, and below none, is no hit.
- A dictConfig's form is a configuration's written out, whoever takes it: one handed to a library (uvicorn's
  ``log_config``) sets what a dictConfig here would.
- Read (:attr:`Hit.read`): an added handler whose file (a path's last component), stream and level are known -- made in
  place, or taken from read loggers' ``.handlers`` with the level the same loop sets --; a level a constant gives; a
  constant propagate; a literal dictConfig, a basicConfig of constant keywords.  Everything else is unread.
- Applied (:func:`apply`): a hit reaches every base maker whose registry names may be its receiver's -- a shared name
  reaches each maker of it; names from a module's ``__main__`` / ``__mp_main__`` reading only makers in that module
  (R640 Q1) --, a level every maker below that name in the registry too; a receiver whose names are not read, an
  unknown one, and logging.disable reach every base maker; root reaches no PandaLogger chain (its getLogger sets
  propagate False, and ``panda`` has a level of its own). A read add gives the maker a handler entry -- one laid on a
  PandaLogger logger by another way to its registry name (``logging.getLogger("panda.log.x")``) is unread: it may come
  before the first getLogger, which from panda-common 0.1.13 on opens no file for a logger that has a handler --; a
  read level joins the levels the code *may* set (:attr:`~bamboo.codemap.panda.loggers.Logger.levels`: no order of the
  statements is read, so each counts), one set on a logger's own handler too; an unread hit gives the reason
  ``handlers changed``.
- How a line comes into its file (the form ``file-mode``; V71/design_append.d1.md, R2211 3, R2212): a handler that
  opens its file for append, as logging's own classes do where no mode is given, and writes by their own code has put
  its line there, after every line written before, when the log call returns.  What may be otherwise is a hit, and any
  such breaks log-handlers-append for the whole dump: a reader that orders two lines of one file by their places asks
  that premise.  So is a handler laid on a logger that is not shown to be one of logging's own, made there, or taken
  from another logger's; a StreamHandler on any stream but the process's own stdout and stderr; and a store of one of
  :data:`_WRITING` on an object of no known class.  A handler that opens for ``w`` is no read add either: it cuts the
  file at each start.
"""

from __future__ import annotations

import ast
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from bamboo.codemap.core import census as C
from bamboo.codemap.core import types_mypy as TM
from bamboo.codemap.core.bases import ClassBases
from bamboo.codemap.core.calls import imports_of
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import DefKey, Module, OutsideType, SiteKey
from bamboo.codemap.core.view import Sites
from bamboo.codemap.panda import loggers as L
from bamboo.codemap.panda.loggerbuild import WrapsWalk

FORMS = ("add-handler", "remove-handler", "handlers-store", "propagate-store", "set-level", "add-filter",
         "remove-filter", "formatter", "disable", "disabled-store", "basic-config", "dict-config", "file-config",
         "logger-class", "other", "file-mode")  # fmt: skip
RECEIVERS = ("loggers", "root", "handler", "names", "unknown")
#: A logging object's settings by method and by field, each with its form.
_METHODS = {"addHandler": "add-handler", "removeHandler": "remove-handler", "setLevel": "set-level",
            "addFilter": "add-filter", "removeFilter": "remove-filter", "setFormatter": "formatter",
            "setStream": "other", "setTarget": "other"}  # fmt: skip
_FIELDS = {"propagate": "propagate-store", "handlers": "handlers-store", "level": "set-level",
           "disabled": "disabled-store", "filters": "add-filter", "formatter": "formatter", "parent": "other",
           "manager": "other", "stream": "other", "baseFilename": "other"}  # fmt: skip
#: The fields whose name alone says logging: a store on an object mypy gives no class counts for these only -- a parent
#: or a level is anybody's.
_TELLING = frozenset({*_METHODS, "propagate", "handlers", "disabled"})
#: logging's module functions that set something, each with its form.
_MODULE_CALLS = {"logging.basicConfig": "basic-config", "logging.config.dictConfig": "dict-config",
                 "logging.config.fileConfig": "file-config", "logging.disable": "disable",
                 "logging.setLoggerClass": "logger-class"}  # fmt: skip
#: logging's names that set nothing: its levels, its print functions, its classes.
_HARMLESS = frozenset(f"logging.{one}" for one in (
    "CRITICAL", "DEBUG", "ERROR", "FATAL", "INFO", "NOTSET", "WARN", "WARNING", "critical", "debug", "error",
    "exception", "fatal", "info", "log", "warn", "warning", "getLevelName", "Formatter", "Handler", "LogRecord",
    "Logger", "LoggerAdapter", "NullHandler", "FileHandler", "StreamHandler", "Handler.__init__",
    "handlers.RotatingFileHandler", "handlers.TimedRotatingFileHandler", "handlers.WatchedFileHandler"))  # fmt: skip
_HANDLERS_MUTATORS = ("append", "extend", "insert", "remove", "clear", "pop")
_FILE_HANDLERS = ("logging.FileHandler", "logging.handlers.RotatingFileHandler",
                  "logging.handlers.TimedRotatingFileHandler", "logging.handlers.WatchedFileHandler")  # fmt: skip
#: The argument that is a file handler's mode, by place; TimedRotatingFileHandler takes none, and opens for append.
_MODE_AT = {"logging.FileHandler": 1, "logging.handlers.RotatingFileHandler": 1,
            "logging.handlers.WatchedFileHandler": 1}  # fmt: skip
#: logging's own handlers that are asked where they are made: a file one its mode, a StreamHandler its stream; and all.
_ASKED = (*_FILE_HANDLERS, "logging.StreamHandler")
_OWN = (*_ASKED, "logging.NullHandler")
#: How a configuration names one of logging's handler classes.
_SPELLED = re.compile(r"logging\.(handlers\.)?\w*Handler")
#: What keeps a display it is handed in another container, or gives back one that holds what it holds.
_KEEPS = ("append", "extend", "insert", "setdefault", "update", "__setitem__", "copy", "deepcopy", "dict", "list",
          "tuple", "OrderedDict", "ChainMap")  # fmt: skip
#: The streams that no code here opens: a StreamHandler on any other may write a file opened in any way.
_STANDARD = ("sys.stdout", "sys.stderr")
#: What decides when and where a handler's line is written: a class's own, or one laid on a handler or a logger, is not
#: logging's.
_WRITING = frozenset({"emit", "handle", "callHandlers", "_open", "_builtin_open", "flush", "acquire", "release",
                      "createLock", "mode"})  # fmt: skip
#: The forms whose every hit leaves open how some line comes into its file; a configuration's does where it is unread.
_MODE_OPEN = ("file-mode", "other", "logger-class", "file-config", "handlers-store")
_LEVEL_NUMBERS = {0: "NOTSET", 10: "DEBUG", 20: "INFO", 30: "WARNING", 40: "ERROR", 50: "CRITICAL"}
_LEVEL_ALIASES = {"WARN": "WARNING", "FATAL": "CRITICAL"}
_PANDA_MAKERS = ("getLogger", "setup_logger")
#: The makers called as functions, by their whole names, and a PandaLogger object's, by method: each with what it puts
#: before the name it is given.
_PANDALOGGER = "pandacommon.pandalogger.PandaLogger.PandaLogger"
_MAKERS = {"logging.getLogger": "", "pandacommon.pandalogger.PandaLogger.getLoggerWrapper": "",
           "pandacommon.pandalogger.logger_utils.setup_logger": "panda.log."}  # fmt: skip
_METHOD_MAKERS = {"getLogger": "panda.log.", "getHttpLogger": "panda.mon."}
_NAME_ARGUMENTS = ("name", "log_name", "logger_name")
#: What only looks at a namespace (``globals()``, ``M.__dict__``): by a method of its own, by a call it is handed to --
#: exec and eval among them: what they run is the boundary's (exec-eval).
_NAMESPACE_READS = ("get", "keys", "values", "items", "copy", "__contains__", "__getitem__", "__len__")
_NAMESPACE_READERS = ("len", "bool", "list", "tuple", "set", "sorted", "dict", "str", "repr", "print", "exec", "eval")
_ANY_CLASS = "builtins.object"
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
#: What binds a name by its own ``name``.
_NAMED = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.ExceptHandler, ast.MatchAs, ast.MatchStar)


#: A handler an add gives: its file or its stream, and every level the code may leave it at.
Entry = tuple[Optional[str], Optional[str], tuple[str, ...]]


@dataclass(frozen=True)
class Hit:
    """One census hit: where (*module*, *line*), its *form*, its *receiver* kind, whether its effect is *read*, and
    what the effect is where read -- the base *makers* a ``loggers`` receiver reaches, or whose handler a ``handler``
    receiver is, the registry *names* a ``names`` receiver, or a walked-past file's ``handler``, gives, the *entries* an
    add gives, the *level* a set-level gives."""

    module: Module
    line: int
    form: str
    receiver: str
    read: bool
    makers: tuple[SiteKey, ...] = ()
    names: tuple[str, ...] = ()
    entries: tuple[Entry, ...] = ()
    level: Optional[str] = None
    #: The makers whose handlers an add takes: what those loggers hold besides their own is not among *entries*.
    sources: tuple[SiteKey, ...] = ()
    #: What the walk to the receiver's makers rests on (core.census.record_premises)
    premises: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.form not in FORMS or self.receiver not in RECEIVERS:
            raise ValueError(f"not a logger-handlers hit: {self.form!r} on {self.receiver!r}")


def _dotted(node: ast.AST) -> Optional[str]:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _level(module: _Module, node: Optional[ast.AST]) -> Optional[str]:
    """A level a constant gives: logging.X, "X", or a level's number."""
    if node is None:
        return None
    if isinstance(node, (ast.Attribute, ast.Name)):
        parts = (module.imported(node) or "").split(".")
        name = _LEVEL_ALIASES.get(parts[-1], parts[-1])
        return name if len(parts) == 2 and parts[0] == "logging" and name in L.LEVEL_NAMES else None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        name = _LEVEL_ALIASES.get(node.value, node.value)
        return name if name in L.LEVEL_NAMES else None
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return _LEVEL_NUMBERS.get(node.value)
    return None


def _maker_prefix(module: _Module, func: ast.AST) -> Optional[str]:
    """What a maker puts before the name it is given: "" for logging.getLogger and pandacommon's getLoggerWrapper,
    ``panda.log.`` for setup_logger and a PandaLogger object's getLogger, ``panda.mon.`` for its getHttpLogger.  None
    for anything else, a getLogger of an object not known among them: told by what the names are bound to, never by
    their spelling (R1765 2)."""
    said = module.imported(func)
    if said is not None:
        return _MAKERS.get(said)
    if not isinstance(func, ast.Attribute) or func.attr not in _METHOD_MAKERS:
        return None
    held = module.bound_to(func.value) if isinstance(func.value, ast.Name) else (module.tree, [func.value])
    objects = held[1] if held is not None else []
    made = [isinstance(one, ast.Call) and module.imported(one.func) == _PANDALOGGER for one in objects]
    return _METHOD_MAKERS[func.attr] if made and all(made) else None


def _maker_name(module: _Module, call: ast.Call) -> Optional[str]:
    """The registry name a call makes its logger under, where a constant gives it (:func:`_maker_prefix`): ``""`` for
    root (logging.getLogger with no name or "")."""
    prefix = _maker_prefix(module, call.func)
    if prefix is None or any(isinstance(one, ast.Starred) for one in call.args) or any(
            one.arg is None for one in call.keywords):  # fmt: skip
        return None
    arg = call.args[0] if call.args else next((one.value for one in call.keywords if one.arg in _NAME_ARGUMENTS), None)
    if arg is None:
        return None if prefix or call.keywords else ""
    if not isinstance(arg, ast.Constant) or not isinstance(arg.value, str):
        return None
    return prefix + arg.value


def _handler_made(module: _Module, call: ast.Call) -> Optional[tuple[Optional[str], Optional[str]]]:
    """A handler made in place by one of logging's own classes: (file, None) for a file handler on a path whose last
    component is a constant's, (None, stream) for a StreamHandler of sys.stdout / sys.stderr (none: stderr); None for
    any other call, and ("", None) for a handler whose file is not read."""
    said = module.imported(call.func)
    if said == "logging.StreamHandler":
        arg = call.args[0] if call.args else next((one.value for one in call.keywords if one.arg == "stream"), None)
        spelled = None if arg is None else module.imported(arg)
        if arg is None and not call.keywords or spelled == "sys.stderr":
            return None, "stderr"
        return (None, "stdout") if spelled == "sys.stdout" else ("", None)
    if said in _FILE_HANDLERS:
        if not _appends(module, said, call):
            return "", None
        arg = call.args[0] if call.args else next((one.value for one in call.keywords if one.arg == "filename"), None)
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.rsplit("/", 1)[-1]:
            return arg.value.rsplit("/", 1)[-1], None
        return "", None
    return None


def _appends(module: _Module, said: str, call: ast.Call) -> bool:
    """Whether the handler that *call* makes, of logging's class *said*, opens its file for append: no mode is given, or
    a constant one that says so; or, a StreamHandler, writes to the process's own stdout or stderr.  False where an
    argument is not written out."""
    if any(isinstance(one, ast.Starred) for one in call.args) or any(one.arg is None for one in call.keywords):
        return False
    if said == "logging.StreamHandler":
        return all(_standard(module, one) for one in (*call.args, *(one.value for one in call.keywords)))
    at = _MODE_AT.get(said)
    given = [one.value for one in call.keywords if one.arg == "mode"]
    if at is not None and len(call.args) > at:
        given.append(call.args[at])
    return all(_append_mode(one) for one in given)


def _standard(module: _Module, stream: ast.expr) -> bool:
    """Whether *stream*, handed to a StreamHandler, is sys.stdout or sys.stderr, or None, which is stderr."""
    return isinstance(stream, ast.Constant) and stream.value is None or module.imported(stream) in _STANDARD


def _append_mode(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("a")


def _last(func: ast.AST) -> Optional[str]:
    return func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else None


def _argument(call: ast.Call, keyword: str) -> Optional[ast.expr]:
    """A setter's one argument, None where it is not written so."""
    given = [*call.args, *(one.value for one in call.keywords if one.arg == keyword)]
    return given[0] if len(given) == 1 and len(call.args) + len(call.keywords) == 1 and not isinstance(
        given[0], ast.Starred) else None  # fmt: skip


def _settled(name: str) -> Optional[str]:
    """The setting a chain of logging's own names ends in (``logging.root.setLevel``), which is a hit by itself."""
    parts = name.split(".")
    return parts[-1] if len(parts) > 2 and parts[1] == "root" and parts[2] in (*_METHODS, *_FIELDS) else None


def _only_read(module: _Module, node: ast.Attribute) -> bool:
    """Whether ``x.handlers`` or ``x.filters`` is only looked at: looped over (itself or a copy), counted, tested, one
    of it taken."""
    up = module.parents.get(id(node))
    if isinstance(up, (ast.For, ast.comprehension)):
        return up.iter is node
    if isinstance(up, ast.Call):
        return node in up.args and _dotted(up.func) in ("len", "list", "tuple", "bool", "sorted", "iter", "any", "all")
    if isinstance(up, ast.Attribute):
        return up.attr == "copy" and isinstance(module.parents.get(id(up)), ast.Call)
    if isinstance(up, ast.Subscript):
        return isinstance(up.ctx, ast.Load)
    return isinstance(up, (ast.If, ast.While, ast.Compare, ast.UnaryOp))


def _namespace(module: _Module, node: ast.AST) -> tuple[bool, Optional[ast.expr]]:
    """(whether *node* is the file's own namespace: ``globals()``, or ``vars()`` / ``locals()`` at its top; the object
    whose namespace it is: ``x.__dict__``, ``vars(x)``, ``f.__globals__``, ``frame.f_globals``)."""
    if isinstance(node, ast.Attribute) and node.attr in ("__dict__", "__globals__", "f_globals"):
        return False, node.value
    called = _last(node.func) if isinstance(node, ast.Call) else None
    if called == "vars" and isinstance(node, ast.Call) and node.args:
        return False, node.args[0]
    return called == "globals" or (called in ("vars", "locals") and module.scope_of(node) is module.tree), None


class _Module:
    """One module's tree, its parents, and what its names are bound to."""

    def __init__(self, module: Module, tree: ast.AST) -> None:
        self.module, self.tree = module, tree
        self.parents: dict[int, ast.AST] = {}
        #: the names of the module some other statement binds too, from any file (:meth:`_Census.note_names`); *open*:
        #: any of its names may be one
        self.elsewhere: Callable[[str], bool] = lambda _name: False
        self._bound: dict[tuple[int, str], list[ast.AST]] = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                self.parents[id(child)] = node

    def scope_of(self, node: ast.AST) -> ast.AST:
        held = self.parents.get(id(node))
        while held is not None and not isinstance(held, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
            held = self.parents.get(id(held))
        return held if held is not None else self.tree

    def holder_of(self, node: ast.AST) -> Optional[ast.AST]:
        """The function, class or lambda whose own scope *node* stands in; None at the module's top."""
        held = self.parents.get(id(node))
        while held is not None and not isinstance(held, _SCOPES):
            held = self.parents.get(id(held))
        return held

    def outermost(self, display: Optional[ast.AST]) -> Optional[ast.AST]:
        """The outermost dict, list or tuple written out that holds *display*, itself where none does."""
        up = self.parents.get(id(display))
        while isinstance(up, (ast.Dict, ast.List, ast.Tuple)):
            display, up = up, self.parents.get(id(up))
        return display

    def loop_of(self, name: ast.Name) -> Optional[tuple[ast.For, ast.expr]]:
        """The loop over ``X.handlers`` (``.copy()``, ``list(...)``) that alone binds *name* where it stands, and X."""
        held = self.parents.get(id(name))
        if self.scope_of(name) is self.tree and self.elsewhere(name.id):
            return None
        while held is not None and not isinstance(held, _SCOPES):
            if isinstance(held, ast.For) and isinstance(held.target, ast.Name) and held.target.id == name.id:
                it: ast.AST = held.iter
                if isinstance(it, ast.Call) and isinstance(it.func, ast.Attribute) and it.func.attr == "copy":
                    it = it.func.value
                elif isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "list" and it.args:
                    it = it.args[0]
                inside = any(name is one for two in held.body for one in ast.walk(two))
                alone = len(self._binders(name.id, held)) == 1
                return (held, it.value) if inside and alone and isinstance(it, ast.Attribute) and (
                    it.attr == "handlers") else None  # fmt: skip
            held = self.parents.get(id(held))
        return None

    def _binders(self, name: str, region: ast.AST) -> list[ast.AST]:
        """Everything in *region* that binds or unbinds *name*, by any form that spells it."""
        if (id(region), name) not in self._bound:
            self._bound[id(region), name] = self._binding(name, region)
        return self._bound[id(region), name]

    @staticmethod
    def _binding(name: str, region: ast.AST) -> list[ast.AST]:
        return [one for one in ast.walk(region)
                if (isinstance(one, ast.Name) and one.id == name and not isinstance(one.ctx, ast.Load))
                or (isinstance(one, ast.arg) and one.arg == name)
                or (isinstance(one, _NAMED) and one.name == name)
                or (isinstance(one, ast.alias) and (one.asname or one.name.split(".", 1)[0]) in (name, "*"))
                or (isinstance(one, (ast.Global, ast.Nonlocal)) and name in one.names)
                or (isinstance(one, ast.MatchMapping) and one.rest == name)]  # fmt: skip

    def bound_to(self, node: ast.Name) -> Optional[tuple[ast.AST, list[ast.expr]]]:
        """The scope *node*'s name is bound in and the values bound to it, where every binding of it is a plain
        assignment of that scope; None otherwise, and for a name of the module's something else may bind too."""
        scope, binders = self._scope_binding(node)
        if scope is self.tree and self.elsewhere(node.id):
            return None
        values = []
        for one in binders:
            up = self.parents.get(id(one))
            if not (isinstance(up, ast.Assign) and len(up.targets) == 1 and up.targets[0] is one
                    and self.scope_of(up) is scope):  # fmt: skip
                return None
            values.append(up.value)
        return (scope, values) if values else None

    def values_of(self, node: ast.Name) -> list[ast.expr]:
        """Every value a plain assignment binds *node*'s name to, whatever else binds it."""
        _scope, binders = self._scope_binding(node)
        ups = [(self.parents.get(id(one)), one) for one in binders]
        return [up.value for up, one in ups if isinstance(up, ast.Assign) and one in up.targets]

    def _scope_binding(self, node: ast.Name) -> tuple[ast.AST, list[ast.AST]]:
        """The scope that binds *node*'s name, the function it stands in or else the module, and what binds it there:
        for a name of the module's, everything in the file that binds it, another function's binding too."""
        scope = self.scope_of(node)
        binders = self._binders(node.id, scope)
        if not binders or (not isinstance(scope, ast.Module) and all(
                isinstance(one, (ast.Global, ast.Nonlocal)) for one in binders)):  # fmt: skip
            return self.tree, self._binders(node.id, self.tree)
        return scope, binders

    def imported(self, node: ast.AST) -> Optional[str]:
        """The whole name a name or a chain of attributes spells (``logging.handlers.RotatingFileHandler``), where
        imports alone bind its first name, each to the same thing; None otherwise."""
        rest: list[str] = []
        while isinstance(node, ast.Attribute):
            rest.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name):
            return None
        scope, binders = self._scope_binding(node)
        said: set[tuple[str, str]] = set()
        for one in binders:
            up = self.parents.get(id(one))
            if not isinstance(one, ast.alias) or one.name == "*" or not isinstance(up, (ast.Import, ast.ImportFrom)):
                return None
            said.add(imports_of(self.module.path, up)[node.id])
        if len(said) != 1 or (scope is self.tree and self.elsewhere(node.id)):
            return None
        return ".".join(one for one in (*said.pop(), *reversed(rest)) if one)

    def handler_levels(self, name: str, region: ast.AST, add: ast.Call, default: str) -> Optional[tuple[str, ...]]:
        """Every level the handler held by *name* may be left at in *region*, where the call *add* adds it: *default*,
        what it is made with, unless a level is surely set before the add -- a statement of the same block above it --;
        None where *region* does anything else with it than set its level or its form, add it or take it off."""
        found: list[tuple[ast.stmt, str]] = []
        for node in ast.walk(region):
            if not (isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Load)):
                continue
            up = self.parents.get(id(node))
            above = self.parents.get(id(up)) if up is not None else None
            if isinstance(up, ast.Call) and node in up.args and _last(up.func) in ("addHandler", "removeHandler"):
                continue
            if not isinstance(up, ast.Attribute):
                return None
            called = isinstance(above, ast.Call) and above.func is up
            if up.attr in ("setFormatter", "close", "flush") and called or up.attr == "formatter":
                continue
            level: Optional[str] = None
            if up.attr == "setLevel" and isinstance(above, ast.Call) and called:
                level = _level(self, _argument(above, "level"))
            elif up.attr == "level" and isinstance(above, ast.Assign) and up in above.targets:
                level = _level(self, above.value)
            statement = self.statement_of(node)
            if level is None or statement is None:
                return None
            found.append((statement, level))
        block, at = self.block_of(self.statement_of(add))
        before = [level for one in block[:at] for statement, level in found if statement is one]
        last = [before[-1]] if before else [default]
        rest = [level for statement, level in found if not any(statement is one for one in block[:at])]
        return tuple(one for one in L.LEVEL_NAMES if one in (*last, *rest))

    def statement_of(self, node: Optional[ast.AST]) -> Optional[ast.stmt]:
        while node is not None and not isinstance(node, ast.stmt):
            node = self.parents.get(id(node))
        return node if isinstance(node, ast.stmt) else None

    def block_of(self, statement: Optional[ast.stmt]) -> tuple[list[ast.stmt], int]:
        """The list of statements *statement* stands in, and its place; ([], 0) for none."""
        up = self.parents.get(id(statement)) if statement is not None else None
        for name in ("body", "orelse", "finalbody"):
            block = getattr(up, name, None)
            block = block if isinstance(block, list) else []
            for at, one in enumerate(block):
                if one is statement:
                    return block, at
        return [], 0

    def just_bound(self, node: ast.expr) -> Optional[ast.expr]:
        """The value the statement run right before *node*'s own binds the very expression *node* to (``self._logger =
        X`` then ``self._logger.setLevel(..)``).  Going back as the run does: past the start of a block to the ``if``
        that holds it -- so an ``elif`` or an ``else`` goes to what stands before the whole ``if``, never into another
        arm --, and only over a test that runs no code (:func:`_inert`).  None where anything else runs first."""
        spelled = ast.unparse(node)
        one = self.statement_of(node)
        while one is not None:
            block, at = self.block_of(one)
            if not block:
                return None
            if at:
                before = block[at - 1]
                bound = isinstance(before, ast.Assign) and [ast.unparse(two) for two in before.targets] == [spelled]
                return before.value if bound and isinstance(before, ast.Assign) else None
            up = self.parents.get(id(one))
            if not isinstance(up, ast.If) or not _inert(up.test):
                return None
            one = up
        return None


def _inert(test: ast.expr) -> bool:
    """Whether *test* is a bare name or a constant, ``not`` of one, ``is`` / ``is not`` between them, or these joined by
    ``and`` / ``or``: nothing the corpus writes runs for it, but a ``__bool__`` or ``__len__`` of the object a bare name
    holds (not seen: one that stores on the receiver)."""
    if isinstance(test, ast.UnaryOp):
        return isinstance(test.op, ast.Not) and _inert(test.operand)
    if isinstance(test, ast.BoolOp):
        return all(_inert(one) for one in test.values)
    if isinstance(test, ast.Compare):
        return all(isinstance(one, (ast.Is, ast.IsNot)) for one in test.ops) and all(
            isinstance(one, (ast.Name, ast.Constant)) for one in (test.left, *test.comparators))  # fmt: skip
    return isinstance(test, (ast.Name, ast.Constant))


class _Census:
    def __init__(self, walk: Optional[WrapsWalk], loggers: Mapping[SiteKey, L.Logger], typed: Optional[TM.Types],
                 bases: ClassBases) -> None:  # fmt: skip
        self.walk, self.loggers, self.typed, self.bases = walk, loggers, typed, bases
        self.found: list[Hit] = []
        #: what the walks for the node at hand rested on (:meth:`_add` takes it)
        self._rests: set[str] = set()
        self._outside: dict[tuple[Module, str, tuple[int, ...]], frozenset[str]] = {}
        #: the names some file stores as an attribute of anything or as an item of any namespace: a module's global of
        #: one of them may be stored so; and the files any of whose globals may be
        self._stored_names: set[str] = set()
        self._open_files: set[str] = set()
        #: every file's path by its dotted name
        self._paths: dict[str, str] = {}
        #: how often each name stands in the files, in any form (:func:`_named`)
        self._uses: Counter[str] = Counter()
        #: the configurations written out that a dictConfig here takes, by id
        self._taken: set[int] = set()

    # --- the walk to base makers ---

    def _base(self, keys: Iterable[SiteKey], depth: int = 0) -> Optional[list[SiteKey]]:
        found: list[SiteKey] = []
        for key in keys:
            logger = self.loggers.get(key)
            if logger is None or depth > L.NAMES_DEPTH:
                return None
            if logger.kind in L.REGISTRY_PREFIX:
                found.append(key)
                continue
            if logger.why("wraps") is not None:
                return None
            below = self._base(logger.wraps, depth + 1)
            if below is None:
                return None
            found.extend(below)
        return found

    def _makers(self, module: _Module, node: ast.AST) -> Optional[list[SiteKey]]:
        """The base makers a corpus receiver may be; None where the walk does not reach them all.  One bound by the
        statement run right before is what that statement binds it to."""
        if self.walk is None:
            return None
        node = self._bound_right_before(module, node) or node
        reached = self.walk.of(span_of(module.module, node))
        if reached.reasons or reached.handed or not reached.makers:
            return None
        self._rests.update(C.record_premises(reached.through_global, reached.through_callers,
                                             reached.through_attribute))  # fmt: skip
        return self._base(reached.makers)

    def _bound_right_before(self, module: _Module, node: ast.AST) -> Optional[ast.expr]:
        """What :meth:`_Module.just_bound` gives, for a name; for an attribute only where it is one of the method's own
        object and every class that object may be of gives back what was stored: none in the family defines
        ``__setattr__``, ``__getattribute__`` or anything of the attribute's name in a class body (a property, another
        descriptor; a slot does no harm).  Not seen: another thread storing on the object in between."""
        if isinstance(node, ast.Name):
            return module.just_bound(node)
        if not (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)):
            return None
        method = module.scope_of(node)
        owner = module.parents.get(id(method))
        if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)) or not isinstance(owner, ast.ClassDef):
            return None
        given = [*method.args.posonlyargs, *method.args.args]
        if method.decorator_list or not given or given[0].arg != node.value.id or len(
                module._binders(node.value.id, method)) != 1:  # fmt: skip
            return None
        if self.bases.binds_below(owner, ("__setattr__", "__getattribute__", node.attr)) is not False:
            return None
        return module.just_bound(node)

    def _logging(self, module: _Module, node: ast.AST, attr: str, past: bool) -> bool:
        """Whether *node*, whose setting *attr* is used, may be a logging object: not where mypy gives only classes that
        are none of logging's, and below none.  Where no class is known, by :data:`_TELLING`, or where the walk finds
        its makers."""
        known = self._classes_logging(module, node, past)
        if known is not None:
            return known
        if past and isinstance(node, ast.Name) and node.id == "self":
            return False  # a walked-past file's own object
        return attr in _TELLING or (not past and self._makers(module, node) is not None)

    def _classes_logging(self, module: _Module, node: ast.AST, past: bool) -> Optional[bool]:
        """Whether a class mypy gives *node* is one of logging's or below one; None where it gives none."""
        read = self.typed is not None and not past
        classes = self.typed.receiver_classes(span_of(module.module, node)) if read and self.typed is not None else ()
        if not isinstance(classes, tuple) or not classes:
            return None
        for one in classes:
            held = one.cls if isinstance(one, TM.ClassObject) else one
            if isinstance(held, OutsideType) and (held.fqname.startswith("logging.") or held.fqname == _ANY_CLASS):
                return True
            if isinstance(held, DefKey) and self._below_logging(held):
                return True
        return False

    def _below_logging(self, cls: DefKey) -> bool:
        above, unread = self.bases.outside_above(cls)
        return unread or any(one.startswith("logging.") for one in above)

    def _outside_names(self, module: _Module, node: ast.expr) -> frozenset[str]:
        """The names outside the pin *node*, a name or a chain of attributes, may be; each root once per scope."""
        root: ast.expr = node
        while isinstance(root, ast.Attribute):
            root = root.value
        if not isinstance(root, ast.Name):
            return frozenset()
        key = (module.module, ast.unparse(node), tuple(id(one) for one in self.bases.scopes_of(module.module, node)))
        if key not in self._outside:
            self._outside[key] = self.bases.outside(module.module, node)
        return self._outside[key]

    # --- one receiver ---

    def _receiver(self, module: _Module, node: ast.AST, past: bool) -> tuple[str, tuple[SiteKey, ...],
                                                                         tuple[str, ...]]:  # fmt: skip
        """(receiver kind, base makers, registry names)."""
        if module.imported(node) == "logging.root":
            return "root", (), ()
        if isinstance(node, ast.Call):
            name = _maker_name(module, node)
            if name == "":
                return "root", (), ()
        if isinstance(node, ast.Name) and (loop := module.loop_of(node)) is not None:
            source = loop[1]
            if past:
                named = self._constant_names(module, source)
                return ("handler", (), named) if named is not None else ("unknown", (), ())
            makers = self._makers(module, source)
            return ("handler", tuple(makers), ()) if makers is not None else ("unknown", (), ())
        if isinstance(node, ast.Name):
            values = self._values(module, node)
            if values and all(isinstance(one, ast.Call) and _handler_made(module, one) is not None for one in values):
                return "handler", (), ()
        if past:
            names = self._constant_names(module, node)
            return ("names", (), names) if names is not None else ("unknown", (), ())
        makers = self._makers(module, node)
        if makers is None:
            return "unknown", (), ()
        return "loggers", tuple(makers), ()

    @staticmethod
    def _values(module: _Module, node: ast.Name) -> list[ast.expr]:
        """Every value *node*'s name is bound to, [] where they are not all known."""
        held = module.bound_to(node)
        return held[1] if held is not None else []

    def _constant_names(self, module: _Module, node: ast.AST) -> Optional[tuple[str, ...]]:
        """A walked-past receiver's registry names, where its every binding is a maker call of a constant name."""
        if isinstance(node, ast.Call):
            name = _maker_name(module, node)
            return None if name is None else (name,)
        if not isinstance(node, ast.Name):
            return None
        names = [_maker_name(module, one) if isinstance(one, ast.Call) else None for one in self._values(module, node)]
        if not names or any(one is None for one in names):
            return None
        return tuple(sorted({one for one in names if one is not None}))

    def _added(self, module: _Module, call: ast.Call,
               past: bool) -> Optional[tuple[tuple[Entry, ...], tuple[SiteKey, ...]]]:  # fmt: skip
        """The handlers *call* adds, and the makers they are taken from; None where not read."""
        arg = _argument(call, "hdlr")
        if isinstance(arg, ast.Call):
            made = _handler_made(module, arg)
            return (((made[0], made[1], ("NOTSET",)),), ()) if made is not None and made != ("", None) else None
        if not isinstance(arg, ast.Name):
            return None
        loop = module.loop_of(arg)
        if loop is None:
            values = self._values(module, arg)
            if len(values) != 1 or not isinstance(values[0], ast.Call):
                return None
            made = _handler_made(module, values[0])
            levels = module.handler_levels(arg.id, module.scope_of(values[0]), call, "NOTSET")
            if made is None or made == ("", None) or levels is None:
                return None
            return ((made[0], made[1], levels),), ()
        makers = self._makers(module, loop[1]) if not past else None
        levels = module.handler_levels(arg.id, loop[0], call, "DEBUG")  # the table maker's own handler is at DEBUG
        if makers is None or levels is None:
            return None
        entries: list[Entry] = []
        for key in makers:
            names = L.logger_names(key, self.loggers)
            if self.loggers[key].kind not in _PANDA_MAKERS or names is None:
                return None
            entries.extend((f"panda-{name}.log", None, levels) for name in sorted(names.names))
        return tuple(entries), tuple(makers)

    # --- the scan ---

    def elsewhere_of(self, module: _Module) -> Callable[[str], bool]:
        return lambda name: name in self._stored_names or module.module.path in self._open_files

    def note_names(self, module: _Module) -> None:
        """Every name the file holds, and those it stores otherwise than by a statement that spells them: as an
        attribute of anything, by a constant name in setattr too, and as an item of a namespace (``globals()``,
        ``vars(x)``, ``x.__dict__``).  A name not constant opens every global of the module the store is into, where
        that module is known; into an object not known to be a module it is the boundary's (computed-names)."""
        self._uses.update(_named(module.tree))
        for node in ast.walk(module.tree):
            if isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Load):
                self._stored_names.add(node.attr)
            elif isinstance(node, ast.Call) and _last(node.func) in ("setattr", "delattr", "__setattr__"):
                self._stored_names.update(str(one.value) for one in node.args if isinstance(one, ast.Constant))
                bound = _last(node.func) == "__setattr__" and len(node.args) == 2  # x.__setattr__(name, v)
                given = [node.func.value, *node.args] if bound and isinstance(node.func, ast.Attribute) else node.args
                if len(given) < 2 or not isinstance(given[1], ast.Constant):
                    self._open(self._module_paths(module, given[0] if given else None))
            if isinstance(node, (ast.Call, ast.Attribute)):
                own, holder = _namespace(module, node)
                if own or holder is not None:
                    paths = {module.module.path} if own else self._module_paths(module, holder)
                    self._namespace_use(module, node, paths)

    def _namespace_use(self, module: _Module, node: ast.expr, paths: set[str]) -> None:
        """What a use of the namespace *node*, of the files *paths* or of an object (none), may store."""
        up = module.parents.get(id(node))
        if isinstance(up, ast.Subscript) and up.value is node:
            if isinstance(up.ctx, ast.Load):
                return
            if isinstance(up.slice, ast.Constant):
                self._stored_names.add(str(up.slice.value))
                return
        elif isinstance(up, ast.Attribute) and up.attr in _NAMESPACE_READS:
            return
        elif isinstance(up, ast.Call) and node in up.args and _last(up.func) in _NAMESPACE_READERS:
            return
        elif isinstance(up, (ast.Compare, ast.For, ast.comprehension, ast.FormattedValue)):
            return
        elif isinstance(up, ast.Attribute):  # update(..), setdefault(..), pop(..): the names it is given
            call = module.parents.get(id(up))
            for one in ast.walk(call) if isinstance(call, ast.Call) else ():
                if isinstance(one, ast.Constant) and isinstance(one.value, str):
                    self._stored_names.add(one.value)
                elif isinstance(one, ast.keyword) and one.arg is not None:
                    self._stored_names.add(one.arg)
        self._open(paths)

    def _open(self, paths: set[str]) -> None:
        self._open_files |= paths

    def _module_paths(self, module: _Module, node: Optional[ast.AST], depth: int = 0) -> set[str]:
        """The files whose module *node* may be: by its import, ``sys.modules["a.b"]``, ``sys.modules[__name__]``, a
        name bound to these, each of its bindings (R1774 2), or either arm of a choice; none for any other object."""
        if isinstance(node, ast.IfExp):
            return self._module_paths(module, node.body, depth) | self._module_paths(module, node.orelse, depth)
        if isinstance(node, ast.Subscript) and module.imported(node.value) == "sys.modules":
            if isinstance(node.slice, ast.Name) and node.slice.id == "__name__":
                return {module.module.path}
            said = str(node.slice.value) if isinstance(node.slice, ast.Constant) else ""
            return {self._paths[said]} if said in self._paths else set()
        if node is None:
            return set()
        said = module.imported(node) or ""
        if said in self._paths:
            return {self._paths[said]}
        if isinstance(node, ast.Name) and depth < 3:
            return {path for one in module.values_of(node) for path in self._module_paths(module, one, depth + 1)}
        return set()

    def scan(self, held: _Module, past: bool) -> None:
        configs: list[ast.Dict] = []
        for node in ast.walk(held.tree):
            self._rests = set()
            up = held.parents.get(id(node))
            if isinstance(node, (ast.Name, ast.Attribute)) and not isinstance(up, ast.Attribute) and (
                    isinstance(node.ctx, ast.Load) or isinstance(node, ast.Attribute)):  # fmt: skip
                self._name(held, node, up)
            if isinstance(node, ast.Attribute) and node.attr in (*_METHODS, *_FIELDS):
                self._setting(held, node, up, past)
            if isinstance(node, ast.Attribute) and node.attr in _WRITING and not isinstance(node.ctx, ast.Load) and (
                    self._classes_logging(held, node.value, past) is not False):  # fmt: skip
                self._mode_hit(held, node)
            if isinstance(node, ast.ClassDef):
                self._handler_class(held, node)
            if isinstance(node, ast.Constant) and _spells(node):
                self._spelled(held, node, up)
            if isinstance(node, ast.Dict) and _another_s(node):
                self._mode_hit(held, node)
            if isinstance(node, ast.Dict) and _is_config(node):
                configs.append(node)
            if isinstance(node, ast.Call):
                if _last(node.func) in _PANDA_MAKERS or _maker_prefix(held, node.func) is not None:
                    self._maker_level(held, node, past)
                self._by_name(held, node, past)
        for one in configs:  # handed to a library, which configures logging by it (uvicorn's ``log_config``)
            bound = self._bound_as(held, one)
            if id(one) not in self._taken and (bound is None or bound[1] > 1):  # a name nothing else names hands none
                self._config(held, one, one, self._handed_as_written(held, one))

    def _add(self, module: _Module, node: ast.AST, form: str, receiver: tuple[str, tuple[SiteKey, ...],
             tuple[str, ...]], read: bool, entries: Sequence[Entry] = (), level: Optional[str] = None,
             sources: Sequence[SiteKey] = ()) -> None:  # fmt: skip
        kind, makers, names = receiver
        self.found.append(Hit(module.module, getattr(node, "lineno", 0), form, kind, read and kind != "unknown", makers,
                              names, tuple(entries), level, tuple(sources),
                              tuple(one for one in C.PREMISE_KEYS if one in self._rests)))  # fmt: skip

    def _name(self, module: _Module, node: ast.expr, up: Optional[ast.AST]) -> None:
        """A use of a name of the logging package (the whole chain: ``logging.config.dictConfig``)."""
        names = [one for one in self._outside_names(module, node) if one == "logging" or one.startswith("logging.")]
        called = up if isinstance(up, ast.Call) and up.func is node else None
        for name in sorted(names):
            if name == "logging.getLogger" and called is not None:
                continue
            if name in _HARMLESS and isinstance(node.ctx, ast.Load):  # type: ignore[attr-defined]
                shown = _only_tells(module, node) if called is None else _appends(module, name, called)
                if name in _ASKED and not shown:
                    self._mode_hit(module, node)
                continue
            if _settled(name) is not None:  # logging.root.setLevel(..), logging.root.handlers: the setting's own hit
                continue
            form = _MODULE_CALLS.get(name, "other")
            if form == "basic-config" and called is not None:
                self._add(module, node, form, ("root", (), ()), self._basic_read(module, called))
                if not all(self._basic_appends(module, one) for one in called.keywords):
                    self._mode_hit(module, node)
            elif form == "dict-config" and called is not None:
                self._dict_config(module, called)
            else:
                self._add(module, node, form, ("unknown", (), ()), False)

    def _mode_hit(self, module: _Module, node: ast.AST) -> None:
        self._add(module, node, "file-mode", ("handler", (), ()), False)

    def _logging_s(self, module: _Module, handler: Optional[ast.expr]) -> bool:
        """Whether *handler*, laid on a logger, is surely one that a class of logging's own makes here, its mode or its
        stream asked where it is made, or one that a loop takes from another logger's: any other may write anyhow."""
        made: list[ast.expr] = [handler] if handler is not None else []
        if isinstance(handler, ast.Name):
            if module.loop_of(handler) is not None:
                return True
            made = self._values(module, handler)
        return bool(made) and all(isinstance(one, ast.Call) and module.imported(one.func) in _OWN for one in made)

    def _basic_appends(self, module: _Module, given: ast.keyword) -> bool:
        """Whether a keyword handed to basicConfig leaves its handlers logging's own, their files opened for append."""
        if given.arg == "stream":
            return _standard(module, given.value)
        if given.arg == "handlers":
            return isinstance(given.value, (ast.List, ast.Tuple)) and all(
                self._logging_s(module, one) for one in given.value.elts)  # fmt: skip
        return given.arg is not None and (given.arg != "filemode" or _append_mode(given.value))

    def _handler_class(self, module: _Module, node: ast.ClassDef) -> None:
        """A class below one of logging's handlers that writes in a way of its own.  One below a class of :data:`_ASKED`
        is a hit by its base's name (:func:`_only_tells`): its own ``__init__`` may hand any mode or stream on."""
        own = _WRITING & {name for name in _WRITING if any(module.holder_of(one) is node
                                                           for one in module._binders(name, node))}  # fmt: skip
        if own and any(one.startswith("logging.") and one.endswith("Handler")
                       for one in self.bases.outside_of(module.module, node)):  # fmt: skip
            self._mode_hit(module, node)

    def _setting(self, module: _Module, node: ast.Attribute, up: Optional[ast.AST], past: bool) -> None:
        """A use of a logging object's setting: a call of a method, a store into a field, or anything else."""
        value = node.value
        if "logging.handlers" in self._outside_names(module, node) or not self._logging(module, value, node.attr, past):
            return  # logging.handlers is a module: no logger's list
        receiver = self._receiver(module, value, past)
        call = up if isinstance(up, ast.Call) and up.func is node else None
        if node.attr in _METHODS:
            form = _METHODS[node.attr]
            if call is None:
                self._add(module, node, form, receiver, False)  # the bound method handed on: called with what?
                if form == "add-handler":
                    self._mode_hit(module, node)
            elif form == "set-level":
                level = _level(module, _argument(call, "level"))
                self._add(module, node, form, receiver, level is not None, level=level)
            elif form == "add-handler":
                added = self._added(module, call, past)
                entries, sources = added if added is not None else ((), ())
                self._add(module, node, form, receiver, added is not None, entries, None, sources)
                if not self._logging_s(module, _argument(call, "hdlr")):
                    self._mode_hit(module, node)
            else:
                # a formatter set on a handler made here is that handler's own form: read
                self._add(module, node, form, receiver, form == "formatter" and receiver[0] == "handler" and not
                          receiver[1])  # fmt: skip
            return
        if isinstance(node.ctx, ast.Load):
            if node.attr in ("handlers", "filters") and not _only_read(module, node):  # a list handed on, or changed
                self._add(module, node, _FIELDS[node.attr], receiver, False)
            return
        statement: Optional[ast.AST] = up
        stored = statement.value if isinstance(statement, (ast.Assign, ast.AnnAssign)) else None
        form = _FIELDS[node.attr]
        if form == "set-level":
            level = _level(module, stored)
            self._add(module, node, form, receiver, level is not None, level=level)
        elif form == "propagate-store":
            self._add(module, node, form, receiver, isinstance(stored, ast.Constant) and stored.value is False)
        else:
            own = receiver[0] == "handler" and not receiver[1]  # a handler made here
            self._add(module, node, form, receiver, form == "formatter" and own)

    def _by_name(self, module: _Module, node: ast.Call, past: bool) -> None:
        """A setting reached by a constant name: getattr / setattr / delattr, object.__setattr__."""
        called = _last(node.func)
        if called not in ("getattr", "setattr", "delattr", "__setattr__", "__getattribute__"):
            return
        if called in ("setattr", "delattr", "__setattr__") and node.args:
            method = called == "__setattr__" and isinstance(node.func, ast.Attribute) and len(node.args) == 2
            on = node.func.value if method and isinstance(node.func, ast.Attribute) else node.args[0]
            for one in node.args:
                if isinstance(one, ast.Constant) and one.value in _WRITING and one is not on and (
                        self._classes_logging(module, on, past) is not False):  # fmt: skip
                    self._mode_hit(module, node)
        names = [one for one in node.args if isinstance(one, ast.Constant) and one.value in (*_METHODS, *_FIELDS)]
        for one in names[:1]:
            attr = str(one.value)
            given = node.args[0] if node.args[0] is not one else (
                node.func.value if isinstance(node.func, ast.Attribute) else None)  # fmt: skip
            if given is None or (called in ("getattr", "__getattribute__") and attr not in (*_METHODS, "handlers")):
                continue  # a field read by its name sets nothing
            if self._logging(module, given, attr, past):
                self._add(module, node, {**_FIELDS, **_METHODS}[attr], self._receiver(module, given, past), False)
                if attr == "addHandler":
                    self._mode_hit(module, node)

    def _maker_level(self, module: _Module, node: ast.Call, past: bool) -> None:
        """A PandaLogger maker handed log_level, or arguments not written out: a set-level on the logger it makes."""
        if _maker_prefix(module, node.func) == "":
            return  # the standard library's, and getLoggerWrapper: they take no level
        spread = next((one for one in node.args if isinstance(one, ast.Starred)), None) or next(
            (one.value for one in node.keywords if one.arg is None), None)  # fmt: skip
        handed = spread or (node.args[1] if len(node.args) > 1 else next(
            (one.value for one in node.keywords if one.arg == "log_level"), None))  # fmt: skip
        if handed is None or (isinstance(handed, ast.Constant) and handed.value is None):
            return
        level = None if spread is not None else _level(module, handed)
        receiver: tuple[str, tuple[SiteKey, ...], tuple[str, ...]] = ("unknown", (), ())
        if past:
            name = _maker_name(module, node) if spread is None else None
            receiver = ("names", (), (name,)) if name is not None else receiver
        elif (makers := self._makers(module, node)) is not None:
            receiver = ("loggers", tuple(makers), ())
        self._add(module, node, "set-level", receiver, level is not None, level=level)

    @staticmethod
    def _basic_read(module: _Module, node: ast.Call) -> bool:
        if node.args:
            return False
        for one in node.keywords:
            if one.arg == "stream" and module.imported(one.value) in ("sys.stdout", "sys.stderr"):
                continue
            if one.arg == "level" and _level(module, one.value) is not None:
                continue
            if one.arg in ("format", "datefmt", "style") and isinstance(one.value, ast.Constant):
                continue
            if one.arg == "filename" and isinstance(one.value, ast.Constant):
                continue
            return False
        return True

    def _dict_config(self, module: _Module, node: ast.Call) -> None:
        literal = self._literal_dict(module, node.args[0] if node.args else None)
        if literal is None:
            self._add(module, node, "dict-config", ("unknown", (), ()), False)
            return
        self._taken.add(id(literal))
        self._config(module, node, literal, True)

    def _config(self, module: _Module, node: ast.expr, literal: ast.Dict, handed: bool) -> None:
        """What a configuration written out sets: read where it is *handed* to its caller as it is written, says that
        the loggers made before stay on, and holds nothing but what is read here."""
        try:
            config = ast.literal_eval(literal)
        except (ValueError, SyntaxError):
            self._add(module, node, "dict-config", ("unknown", (), ()), False)
            return
        known = {"version", "disable_existing_loggers", "formatters", "handlers", "loggers", "root"}
        read = isinstance(config, dict) and set(config) <= known and config.get("disable_existing_loggers") is False \
            and not config.get("incremental", False) and handed  # fmt: skip
        loggers = config.get("loggers", {}) if isinstance(config, dict) else {}
        names = tuple(sorted({*loggers, *([""] if isinstance(config, dict) and "root" in config else [])}))
        self._add(module, node, "dict-config", ("names", (), names) if read else ("unknown", (), ()), read)

    def _spelled(self, module: _Module, node: ast.Constant, up: Optional[ast.AST]) -> None:
        """A string that spells one of logging's handler classes: the ``class`` of a handler in a configuration, of a
        dictConfig here or of one that a library is handed (uvicorn's ``log_config``), whose mode and stream say how it
        opens its file, where nothing may change the configuration after (:meth:`_handed_as_written`).  Spelled anywhere
        else, something may make one of it, unseen."""
        fields = _fields(up) if isinstance(up, ast.Dict) and None not in up.keys else {}
        said = [fields[one] for one in ("mode", "stream") if one in fields]
        if fields.get("class") is not node or not all(isinstance(one, ast.Constant) for one in said) or not _configured(
                {one: held.value for one, held in fields.items() if isinstance(held, ast.Constant)}
                ) or not self._handed_as_written(module, up):  # fmt: skip
            self._mode_hit(module, node)

    def _handed_as_written(self, module: _Module, display: Optional[ast.AST]) -> bool:
        """Whether the outermost display that holds *display* is handed to a call as it is written: in place, or by the
        one name it is bound to, which nothing but the binding and that call ever names (:meth:`_literal_dict`'s rule):
        a second use may change what the display says.  A call that keeps it in another container hands it to nobody."""

        def handed(one: Optional[ast.AST]) -> bool:
            above = module.parents.get(id(one))
            call = module.parents.get(id(above)) if isinstance(above, ast.keyword) else above
            return isinstance(call, ast.Call) and call.func is not one and _last(call.func) not in _KEEPS

        outer = module.outermost(display)
        if isinstance(module.parents.get(id(outer)), (ast.keyword, ast.Call)):
            return handed(outer)
        bound = self._bound_as(module, display)
        if bound is None or bound[1] != 2:
            return False
        name, _count, scope = bound
        used = [one for one in ast.walk(module.tree) if isinstance(one, (ast.Name, ast.Attribute))
                and isinstance(one.ctx, ast.Load) and name in (getattr(one, "id", ""), getattr(one, "attr", ""))
                and (scope is None or module.holder_of(one) is scope)]  # fmt: skip
        return any(map(handed, used))

    def _bound_as(self, module: _Module, display: Optional[ast.AST]) -> Optional[tuple[str, int, Optional[ast.AST]]]:
        """The one name that the outermost display holding *display* is bound to, how often it stands, in any form, in
        the function that binds it or else in every file, and that function; None where it is bound to no one name."""
        up = module.parents.get(id(module.outermost(display)))
        target = up.targets[0] if isinstance(up, ast.Assign) and len(up.targets) == 1 else (
            up.target if isinstance(up, ast.AnnAssign) else None)  # fmt: skip
        if not isinstance(target, ast.Name):
            return None
        scope = module.holder_of(target)
        within = scope if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)) else None
        return target.id, (_named(within) if within is not None else self._uses)[target.id], within

    def _literal_dict(self, module: _Module, arg: Optional[ast.AST]) -> Optional[ast.Dict]:
        """A dictConfig's literal: a display, or what a name or ``self.name`` holds where nothing but the binding and
        this use ever names it: a second use may change what the display says.  A function's own name is counted in the
        function, any other over every file scanned."""
        if isinstance(arg, ast.Dict):
            return arg
        bound: list[ast.expr] = []
        uses = 0
        if isinstance(arg, ast.Name) and (held := module.bound_to(arg)) is not None:
            scope, bound = held
            uses = self._uses[arg.id] if scope is module.tree else _named(scope)[arg.id]
        elif isinstance(arg, ast.Attribute) and isinstance(arg.value, ast.Name) and arg.value.id in ("self", "cls"):
            owner = module.parents.get(id(module.scope_of(arg)))
            if isinstance(owner, ast.ClassDef) and self.bases.binds_below(owner, ("__getattribute__",)) is False:
                bound = [one.value for one in owner.body if isinstance(one, ast.Assign) and len(one.targets) == 1
                         and isinstance(one.targets[0], ast.Name) and one.targets[0].id == arg.attr]  # fmt: skip
            uses = self._uses[arg.attr]
        return bound[0] if len(bound) == 1 and uses == 2 and isinstance(bound[0], ast.Dict) else None


def _fields(display: ast.Dict) -> dict[object, ast.expr]:
    """What *display* holds under each constant key."""
    keyed = zip(display.keys, display.values, strict=True)
    return {one.value: held for one, held in keyed if isinstance(one, ast.Constant)}


def _another_s(display: ast.Dict) -> bool:
    """Whether *display*, a dict written out, configures what is not shown to be one of logging's own: an object by a
    factory (``()``); a handler under ``handlers`` that is not written out, or whose class is another's or not written;
    a ``class`` of such a kind beside a file's name, a stream or a mode, wherever it stands.  A handler of a class that
    is logging's by its name is asked where that is spelled (:meth:`_Census._spelled`)."""
    fields = _fields(display)
    handlers = fields.get("handlers")
    if isinstance(handlers, ast.Dict):
        told = [_fields(one) if isinstance(one, ast.Dict) else {} for one in handlers.values]
        if any("()" not in one and not _spells(one.get("class")) for one in told):
            return True
    elif handlers is not None and "version" in fields:
        return True
    beside = "class" in fields and bool(fields.keys() & {"filename", "stream", "mode"})
    return "()" in fields or beside and not _spells(fields["class"])


def _is_config(display: ast.Dict) -> bool:
    """Whether *display* is a configuration as logging.config.dictConfig takes one: its ``version``, beside any other of
    its keys."""
    keys = _fields(display).keys()
    return "version" in keys and bool(keys & {"handlers", "loggers", "root", "formatters", "filters", "incremental",
                                              "disable_existing_loggers"})  # fmt: skip


def _spells(node: Optional[ast.expr]) -> bool:
    """Whether *node* is a string that spells one of logging's handler classes."""
    return isinstance(node, ast.Constant) and isinstance(node.value, str) and (
        _SPELLED.fullmatch(node.value) is not None)  # fmt: skip


def _configured(handler: Mapping[object, object]) -> bool:
    """Whether a configured *handler* is one of logging's own that opens its file for append, or writes to the process's
    own stdout or stderr."""
    made = handler.get("class")
    if made == "logging.StreamHandler":
        return handler.get("stream") in (None, *(f"ext://{one}" for one in _STANDARD))
    return made in _OWN and str(handler.get("mode", "a")).startswith("a")


def _only_tells(module: _Module, node: ast.AST) -> bool:
    """Whether a class's name at *node* only says what an object is: in an annotation, or as what isinstance or
    issubclass asks.  Anywhere else -- handed on, bound, a class's base -- something may make one of it, unseen."""
    up = module.parents.get(id(node))
    while isinstance(up, (ast.Tuple, ast.List, ast.Subscript, ast.BinOp)):
        node, up = up, module.parents.get(id(up))
    if isinstance(up, ast.Call):
        return _last(up.func) in ("isinstance", "issubclass") and node in up.args[1:]
    return isinstance(up, (ast.arg, ast.AnnAssign)) and up.annotation is node or (
        isinstance(up, (ast.FunctionDef, ast.AsyncFunctionDef)) and up.returns is node)  # fmt: skip


def _named(tree: ast.AST) -> Counter[str]:
    """How often each name stands in *tree*, in any form: read, bound, an attribute's, an import's, a parameter's, a
    string that spells it."""
    found: Counter[str] = Counter()
    for one in ast.walk(tree):
        if isinstance(one, ast.Name):
            found[one.id] += 1
        elif isinstance(one, ast.Attribute):
            found[one.attr] += 1
        elif isinstance(one, ast.arg):
            found[one.arg] += 1
        elif isinstance(one, ast.keyword) and one.arg is not None:
            found[one.arg] += 1
        elif isinstance(one, _NAMED) and one.name is not None:
            found[one.name] += 1
        elif isinstance(one, ast.alias):
            found.update({one.name, one.asname or one.name})
        elif isinstance(one, (ast.Global, ast.Nonlocal)):
            found.update(one.names)
        elif isinstance(one, ast.MatchMapping) and one.rest is not None:
            found[one.rest] += 1
        elif isinstance(one, ast.Constant) and isinstance(one.value, str) and one.value.isidentifier():
            found[one.value] += 1
    return found


def hits(flow: FlowView, sites: Sites, walk: WrapsWalk, loggers: Sequence[L.Logger], typed: Optional[TM.Types],
         bases: ClassBases, past: Iterable[tuple[Module, ast.AST]] = (),
         described: Iterable[str] = ()) -> list[Hit]:  # fmt: skip
    """The census over the corpus (receivers by the 2c walk) and the files it walks past (receivers by constant names),
    sorted by (module, line, form).  *described*: the paths of the files the table facts speak for."""
    census = _Census(walk, L.by_key(loggers), typed, bases)
    skipped = set(described)
    files = [(_Module(module, tree), over) for held, over in ((flow.index.trees.items(), False), (list(past), True))
             for module, tree in held]  # fmt: skip
    for one, _over in files:
        path = one.module.path
        census._paths[path.removesuffix(".py").removesuffix("/__init__").replace("/", ".")] = path
    for one, _over in files:
        census.note_names(one)
    for one, _over in files:  # asked only once every file's stores are known
        one.elsewhere = census.elsewhere_of(one)
    for one, over in files:
        if one.module.path not in skipped:
            census.scan(one, over)
    reach = _Reach(loggers)
    return [replace(one, read=one.read and not _may_come_first(one, reach))
            for one in sorted(census.found, key=lambda one: (one.module.path, one.line, one.form, one.receiver))]


def _matches(wanted: Optional[frozenset[tuple[str, Optional[str]]]],
             held: Optional[frozenset[tuple[str, Optional[str]]]]) -> bool:  # fmt: skip
    if wanted is None or held is None:
        return True
    return any(name == other and (scope is None or where is None or scope == where)
               for name, scope in wanted for other, where in held)  # fmt: skip


def _below(wanted: Optional[frozenset[tuple[str, Optional[str]]]],
           held: Optional[frozenset[tuple[str, Optional[str]]]]) -> bool:  # fmt: skip
    """Whether a logger of the names *held* may be one of *wanted* or below it in the registry: its level comes from
    there where it has none.  Root's reaches none that has a named level above it."""
    if _matches(wanted, held) or wanted is None or held is None:
        return True
    return any(other.startswith(f"{name}.") for name, _scope in wanted if name for other, _where in held)


class _Reach:
    """The base makers of *loggers* by the registry names of their loggers, and those that a hit reaches."""

    def __init__(self, loggers: Sequence[L.Logger]) -> None:
        self.by_key = L.by_key(loggers)
        self.base = {key: L.registry_names(key, self.by_key) for key, one in self.by_key.items()
                     if one.kind in L.REGISTRY_PREFIX}  # fmt: skip

    def of(self, hit: Hit, below: bool = False) -> list[SiteKey]:
        """The base makers whose names may be the receiver's; *below*: or of one below it in the registry."""
        wanted: Optional[frozenset[tuple[str, Optional[str]]]]
        if hit.receiver == "unknown":
            wanted = None
        elif hit.names:
            wanted = frozenset((one, None) for one in hit.names)
        else:
            held = [self.base.get(key) for key in hit.makers]
            wanted = None if any(one is None for one in held) else frozenset().union(
                *(one for one in held if one is not None))  # fmt: skip
        return [key for key, names in self.base.items() if (_below if below else _matches)(wanted, names)]


def _may_come_first(hit: Hit, reach: _Reach) -> bool:
    """Whether *hit* lays a handler that a PandaLogger logger may have before its first getLogger: one on what a
    getLogger or a setup_logger gave comes after it; by another way to the name, nothing says which is first."""
    if hit.form not in ("add-handler", "handlers-store", "dict-config") or hit.receiver in ("root", "handler"):
        return False
    given = [reach.by_key[one].kind if one in reach.by_key else "" for one in hit.makers]
    if given and all(kind in _PANDA_MAKERS for kind in given):
        return False
    return any(reach.by_key[key].kind in _PANDA_MAKERS for key in reach.of(hit))


def apply(found: Sequence[Hit], loggers: Sequence[L.Logger]) -> list[L.Logger]:
    """The Loggers with each hit applied to the base makers it reaches: handler entries, the levels the code may set on
    the logger or above it, those it may set on its own handler, and ``handlers changed`` where an unread hit reaches
    one.  A handler is told by the file it writes: a level set on a logger's handlers is on every logger's that writes
    one of those files, and where that logger may hold a handler the census does not know, on any."""
    reach = _Reach(loggers)
    by_key, base, reached = reach.by_key, reach.base, reach.of
    own = {key: _own_files(by_key[key], by_key) for key in base}
    entries: dict[SiteKey, list[tuple[Entry, Hit]]] = defaultdict(list)
    levels: dict[SiteKey, set[str]] = defaultdict(set)
    changed: set[SiteKey] = set()
    unknown_handler: set[SiteKey] = set()

    adds = [one for one in found
            if one.form in ("add-handler", "handlers-store") and one.receiver not in ("root", "handler")]  # fmt: skip
    for hit in adds:
        for key in reached(hit):
            if hit.read and base[key] is not None:
                entries[key].extend((one, hit) for one in hit.entries)
            else:
                changed.add(key)
                unknown_handler.add(key)
    for hit in adds:  # a handler taken from a logger that was itself given one: which it is is not read
        if any(entries.get(key) or key in unknown_handler for key in hit.sources):
            changed.update(reached(hit))
            unknown_handler.update(reached(hit))

    def files(keys: Iterable[SiteKey]) -> Optional[set[str]]:
        """The files the handlers of the loggers of *keys* write; None where one may hold a handler not known."""
        found_files: set[str] = set()
        for key in keys:
            if key in unknown_handler or own[key] is None:
                return None
            found_files |= {*(own[key] or ()), *(one[0] or f"<{one[1]}>" for one, _hit in entries.get(key, ()))}
        return found_files

    may: dict[str, set[str]] = defaultdict(set)
    for hit in found:
        if hit in adds or hit.receiver == "root":  # root: no PandaLogger chain comes to it
            continue
        if hit.receiver == "handler" or (hit.receiver == "unknown" and hit.form == "formatter"):
            if hit.receiver == "handler" and not hit.makers and not hit.names:
                continue  # a handler made here: its level goes with its add
            on = files(reached(hit))
            if on is not None and hit.read and hit.form == "set-level" and hit.level is not None:
                for file in on:
                    may[file].add(hit.level)
                continue
            changed.update(key for key in base if on is None or own[key] is None
                           or on & (files([key]) or on))  # fmt: skip
            continue
        for key in reached(hit, below=hit.form in ("set-level", "dict-config")):
            if hit.read and hit.form == "set-level" and hit.level is not None:
                levels[key].add(hit.level)
            elif not (hit.read and hit.form == "propagate-store"):  # propagate False: what a PandaLogger chain has
                changed.add(key)
    order = L.LEVEL_NAMES.index
    made: list[L.Logger] = []
    for one in loggers:
        if one.kind not in L.REGISTRY_PREFIX:
            made.append(one)
            continue
        unread = dict(one.unread)
        if one.key in changed:
            unread["handlers"] = "handlers changed"
        names = tuple(sorted({name for name, _scope in base[one.key] or ()}))
        given = tuple(L.HandlerEntry(file, stream, tuple(sorted({*at, *may.get(file or f"<{stream}>", ())}, key=order)),
                                     hit.module.path, hit.line, names)
                      for (file, stream, at), hit in entries.get(one.key, ()))  # fmt: skip
        kept = {level for file in own[one.key] or () for level in may.get(file, ())}
        made.append(replace(one, handlers=given, unread=tuple(unread.items()),
                            levels=tuple(sorted(levels.get(one.key, ()), key=order)),
                            own_levels=tuple(sorted(kept, key=order))))  # fmt: skip
    return made


def _own_files(logger: L.Logger, loggers: Mapping[SiteKey, L.Logger]) -> Optional[set[str]]:
    """The files the maker's own handlers write: a PandaLogger maker's (its names'), none for the standard library's."""
    if logger.kind not in _PANDA_MAKERS:
        return set()
    names = L.logger_names(logger.key, loggers)
    return {f"panda-{name}.log" for name in names.names} if names is not None else None


def hits_json(found: Sequence[Hit]) -> tuple[dict[str, Any], ...]:
    """The stamp's hits: {module, line, form, receiver, read, premises}, in :func:`hits`' order; the premises, what the
    walk to the receiver rests on, only where some."""
    return tuple({"module": one.module.path, "line": one.line, "form": one.form, "receiver": one.receiver,
                  "read": one.read, **({"premises": list(one.premises)} if one.premises else {})}
                 for one in found)  # fmt: skip


def stamp(found: Sequence[Hit]) -> C.CensusStamp:
    """The census as the stamp records it; handler-settings-read holds: every hit is read, or leaves the loggers it may
    reach answering partly.  log-handlers-append is broken by any hit that leaves open how a line comes into its file,
    for every file alike."""
    opened = any(one.form in _MODE_OPEN or one.form == "dict-config" and not one.read for one in found)
    return C.CensusStamp(C.LOGGER_HANDLERS, C.OVER[C.LOGGER_HANDLERS], FORMS, C.BOUNDARIES[C.LOGGER_HANDLERS],
                         len(found), hits_json(found),
                         premises=(C.Verdict(C.HANDLER_SETTINGS_READ, C.HOLDS),
                                   C.Verdict(C.LOG_HANDLERS_APPEND, C.BROKEN if opened else C.HOLDS)))  # fmt: skip


def counts(found: Sequence[Hit]) -> dict[str, int]:
    return dict(sorted(Counter(f"{one.form} {one.receiver} {'read' if one.read else 'unread'}"
                               for one in found).items()))  # fmt: skip
