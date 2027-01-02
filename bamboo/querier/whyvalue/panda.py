"""PanDA's own classes, loaded from the pin into this process.

What a row may have held for the value it shows (cut lengths, NULL, types) is said by PanDA's Spec classes alone, so they
are loaded and asked.  A package the pin imports that is not installed here is stood in for by things that are not
known.  Once loaded, this process opens no connection and starts no program.
"""

from __future__ import annotations

import ast
import atexit
import ctypes  # noqa: F401 -- to import it later would be refused
import functools
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import inspect
import logging
import os
import re
import shutil
import signal
import sys
import tempfile
import textwrap
import threading
import types
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple, Optional

from .source import ACTS, READS, WORKS_OUT, Source, called_name, last_set

PACKAGES = ("pandaserver", "pandajedi")
#: PanDA's own package that both import: it has to be here, what it imports need not.
COMMON = "pandacommon"


class Entity(NamedTuple):
    """The names of PanDA's that this package holds: nothing else in it names a class or a table."""

    name: str
    spec: str
    tables: tuple[str, ...]
    status: str


TASK = Entity("task", "JediTaskSpec", ("jedi_tasks",), "status")
JOB = Entity(
    "job",
    "JobSpec",
    ("jobsactive4", "jobsdefined4", "jobsarchived4", "jobsarchived"),
    "jobstatus",
)
ENTITIES = {e.name: e for e in (TASK, JOB)}
SITE = "SiteSpec"
#: The name PanDA's code gives to the task's parameters.
PARAMETERS = "taskParamMap"
#: Other Specs: a thing known to be of one of them is called by its class in a formula.
OTHER_SPECS = ("InputChunk", "JobFileSpec", "JediFileSpec", "JediDatasetSpec")
#: The columns that hold items joined by ",", each put by a line of its own.
OF_ITEMS = (("task", "splitrule"), ("job", "specialhandling"))
#: The files whose constants are PanDA's fixed codes.
CODE_FILES = ("ErrorCode.py", "EventServiceUtils.py")


class WrongPin(ValueError):
    """PanDA's modules in this process are not the pin's."""


class Told(Exception):
    """What was asked for cannot be told, and why."""


class _TooLong(BaseException):
    """Not an Exception: PanDA's code catches those."""


class Unknown:
    """A thing of a package that is not installed here."""

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return Unknown()

    def __call__(self, *given: Any, **named: Any) -> Any:
        # a decorator gives the def back
        if len(given) == 1 and not named and callable(given[0]):
            return given[0]
        return Unknown()

    def _again(self, *_: Any) -> Any:
        return Unknown()

    __getitem__ = __or__ = __ror__ = __add__ = __radd__ = __and__ = __sub__ = _again
    __enter__ = __exit__ = _again


class _UnknownClass(type):
    def __call__(cls, *given: Any, **named: Any) -> Any:
        return (
            Unknown()
            if "stands_in" in cls.__dict__
            else super().__call__(*given, **named)
        )

    def __getattr__(cls, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return Unknown()


class _Module(types.ModuleType):
    __path__: list[str] = []

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        made: Any = Unknown()
        if name[:1].isupper():
            error = "Error" in name or "Exception" in name
            made = (
                type(name, (Exception,), {})
                if error
                else _UnknownClass(name, (), {"stands_in": True})
            )
        setattr(self, name, made)
        return made


class _StandIns(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Comes last: takes only what is not installed, and only the packages the pin's source imports."""

    def __init__(self, packages: frozenset[str]) -> None:
        self.packages = packages

    def find_spec(
        self, name: str, path: Optional[Sequence[str]], target: Any = None
    ) -> Optional[importlib.machinery.ModuleSpec]:
        if name.partition(".")[0] not in self.packages:
            return None
        return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType:
        return _Module(spec.name)

    def exec_module(self, module: types.ModuleType) -> None:
        pass


def _imported(source: Source) -> frozenset[str]:
    """The packages from outside that PanDA's source imports and that are not installed here."""
    common = importlib.util.find_spec(COMMON)
    if common is None:
        raise WrongPin(f"{COMMON} is not installed here")
    trees = [source.tree(path) for path in source.paths]
    for at in common.submodule_search_locations or ():
        trees += [ast.parse(path.read_text()) for path in Path(at).rglob("*.py")]
    found = set()
    for tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found |= {a.name.partition(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                found.add(node.module.partition(".")[0])
    found -= {*PACKAGES, COMMON, *sys.stdlib_module_names}
    return frozenset(n for n in found if importlib.util.find_spec(n) is None)


#: What reaches out of the process, by the head of python's audit events: refused from the moment PanDA is loaded.  A
#: driver written in C that connects by itself raises none of them, and is not stopped.
_REFUSED = (
    "ctypes.",
    "os.exec",
    "os.fork",
    "os.kill",
    "os.posix_spawn",
    "os.spawn",
    "os.startfile",
    "os.system",
    "pty.",
    "signal.pthread_kill",
    "socket.",
    "sqlite3.",
    "subprocess.",
)
_ONLY_ASKS = ("socket.__new__", "socket.gethostname")
#: Refused besides while a def of PanDA's runs: every change of files, and a thread, which would outlive the run.
_REFUSED_IN_A_RUN = ("_thread.start", "os.", "shutil.")
_ONLY_READS = (
    "os.fwalk",
    "os.getxattr",
    "os.listdir",
    "os.listxattr",
    "os.scandir",
    "os.walk",
)
_runs = False


def _refuse(event: str, given: Any) -> None:
    if event.startswith(_REFUSED) and event not in _ONLY_ASKS:
        raise PermissionError(
            f"{event}: nothing of PanDA's reaches out of this process"
        )
    if not _runs:
        return
    acts = event.startswith(_REFUSED_IN_A_RUN) and event not in _ONLY_READS
    if acts or event == "open" and _writes(*given):
        raise PermissionError(
            f"{event}: a def of PanDA's that is tried changes nothing"
        )


def _no_thread(_: threading.Thread) -> None:
    """Before python 3.12 the start of a thread is no audit event."""
    raise PermissionError("a def of PanDA's that is tried starts no thread")


def _writes(_: Any, mode: Any, flags: Any) -> bool:
    if isinstance(mode, str):
        return any(c in mode for c in "wax+")
    return bool(
        isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)
    )


@contextmanager
def running(seconds: int = 4) -> Iterator[None]:
    """A def of PanDA's is tried: for so long, and changing no file.  One that takes in every exception and goes on for
    ever is not stopped."""
    global _runs

    def stop(*_: Any) -> None:
        raise _TooLong

    before = signal.signal(signal.SIGALRM, stop)
    signal.setitimer(
        signal.ITIMER_REAL, seconds, 1
    )  # again and again, where a bare except catches it
    starts = threading.Thread.start
    threading.Thread.start = _no_thread  # type: ignore[assignment, method-assign]
    _runs = True
    try:
        yield
    except (SystemExit, _TooLong) as e:
        raise Told("it ends the process, or does not end") from e
    finally:
        _runs = False
        threading.Thread.start = starts  # type: ignore[method-assign]
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)


def _home(root: Path) -> str:
    """A directory with the settings of the pin's own templates: its modules do not load without any.  What they say is
    never told as a value (:meth:`Panda.fixed`)."""
    home = Path(tempfile.mkdtemp(prefix="whyvalue-"))
    atexit.register(shutil.rmtree, home, ignore_errors=True)
    settings = home / "etc" / "panda"
    settings.mkdir(parents=True)
    for template in (root / "templates").glob("*.cfg*.template"):
        name = template.name.partition(".cfg")[0]
        text = re.sub(r"@@\w+@@", "x", template.read_text())
        (settings / f"{name}.cfg").write_text(text)
    (settings / "panda_common.cfg").write_text(f"[logger]\nlogdir={home}\n")
    return str(home)


class Panda:
    """The classes of one pin, and what its modules and classes call by a name."""

    _loaded: Optional[Path] = None

    def __init__(self, source: Source) -> None:
        self.source = source
        root = source.root.resolve()
        if Panda._loaded not in (None, root):
            raise WrongPin(f"this process has loaded {Panda._loaded}")
        if Panda._loaded is None:
            self._open(root)
        self.specs: dict[str, type] = {
            name: self._class(name) for name in (TASK.spec, JOB.spec, SITE)
        }
        self._calm: dict[tuple[type, str, tuple[str, ...]], bool] = {}

    @staticmethod
    def _open(root: Path) -> None:
        if any(name in sys.modules for name in PACKAGES):
            raise WrongPin("PanDA was loaded before, from elsewhere")
        Panda._loaded = root
        os.environ["PANDA_HOME"] = os.environ["HOME"] = _home(root)
        sys.path.insert(0, str(root))
        sys.meta_path.append(_StandIns(_imported(Source(root))))
        logging.disable(logging.CRITICAL)
        sys.addaudithook(_refuse)

    def module(self, path: str) -> types.ModuleType:
        """The pin's module of this file."""
        found = importlib.import_module(path.removesuffix(".py").replace("/", "."))
        at = Path(found.__file__ or "").resolve()
        if not at.is_relative_to(self.source.root.resolve()):
            raise WrongPin(f"{path} was loaded from {at}")
        return found

    def _class(self, name: str) -> type:
        path = f"pandaserver/taskbuffer/{name}.py"
        found: type = getattr(self.module(path), name)
        return found

    def columns(self, spec: type) -> tuple[str, ...]:
        named: Any = getattr(spec, "_attributes", None)
        return tuple(named or getattr(spec, "attributes", ()))

    def fixed(self, holder: Any, name: str) -> Any:
        """What a module or a class calls by this name, where its source writes it there as a plain constant, or where
        it is a module, a class or a def.  A setting, or a thing that can be changed, is not told.
        """
        if name not in vars(holder) and name in getattr(holder, "__annotations__", {}):
            raise Told("a setting")  # declared, and given by a file of settings
        held = getattr(holder, name)
        if is_module_or_class(held) or callable(held):
            return held
        if type(held) not in (int, str, float, bool, type(None), tuple, frozenset):
            raise Told("kept in a module")
        for one in holder.__mro__ if isinstance(holder, type) else [holder]:
            tree = _source_of(one)
            if tree is None:
                continue
            puts: list[Any] = [n for n in ast.walk(tree) if _puts_name(n, name)]
            if puts:
                if len(puts) == 1 and _is_plain(puts[0].value):
                    return held
                break
        raise Told("a setting")

    def calm(self, spec: type, name: str, busy: tuple[str, ...] = ()) -> bool:
        """Whether this method of a class of PanDA's only works something out from the thing: it puts nothing and asks
        nothing outside."""
        key = (spec, name, busy)
        if key not in self._calm:
            self._calm[key] = self._is_calm(spec, name, busy)
        return self._calm[key]

    def _is_calm(self, spec: type, name: str, busy: tuple[str, ...]) -> bool:
        found = next(
            (c.__dict__[name] for c in spec.__mro__ if name in c.__dict__), None
        )
        if found is None or name in busy or not hasattr(found, "__code__"):
            return False
        d = ast.parse(textwrap.dedent(inspect.getsource(found))).body[0]
        own = {
            n.id
            for n in ast.walk(d)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
        for n in ast.walk(d):
            if isinstance(n, ACTS):
                return False
            if isinstance(n, (ast.Attribute, ast.Subscript)) and not isinstance(
                n.ctx, ast.Load
            ):
                return False
            if isinstance(n, ast.Call) and not self._calm_call(
                spec, n, own, (*busy, name)
            ):
                return False
        return True

    def _calm_call(
        self, spec: type, call: ast.Call, own: set[str], busy: tuple[str, ...]
    ) -> bool:
        of, name = call.func, called_name(call) or ""
        if isinstance(of, ast.Name) and name in WORKS_OUT and name not in own:
            return True
        if isinstance(of, ast.Attribute):
            on = of.value.id if isinstance(of.value, ast.Name) else None
            if on in ("self", "cls") and self.calm(spec, name, busy):
                return True
            if on in ("re", "math", "json") and on not in own:
                return True
            if name == "append" and on in own:
                return True
            if name in READS and on != "self":
                return True
        return bool(name) and self.source.quiet(name)

    @functools.cached_property
    def codes(self) -> dict[str, set[Any]]:
        """The constants of PanDA's files of codes, by name."""
        found: dict[str, set[Any]] = {}
        for path in self.source.root.glob("**/*.py"):
            if not path.name.endswith(CODE_FILES):
                continue
            for n in ast.parse(path.read_text()).body:
                if (
                    isinstance(n, ast.Assign)
                    and isinstance(n.value, ast.Constant)
                    and isinstance(n.targets[0], ast.Name)
                ):
                    found.setdefault(n.targets[0].id, set()).add(n.value.value)
        return found

    def constant(
        self, value: ast.AST, d: Any, at: Any = None, deep: int = 0
    ) -> Optional[list[Any]]:
        """``["=", v]`` where the expression is always v, ``["^", head]`` where it is a text with this head, or None."""
        if isinstance(value, ast.Constant):
            return ["=", value.value]
        if (
            isinstance(value, ast.UnaryOp)
            and isinstance(value.op, ast.USub)
            and isinstance(value.operand, ast.Constant)
        ):
            return ["=", -value.operand.value]  # type: ignore[operator]
        if (
            isinstance(value, ast.Attribute)
            and len(self.codes.get(value.attr, ())) == 1
        ):
            return ["=", next(iter(self.codes[value.attr]))]
        if (
            isinstance(value, ast.JoinedStr)
            and value.values
            and isinstance(value.values[0], ast.Constant)
        ):
            return ["^", value.values[0].value]
        if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add):
            left = self.constant(value.left, d, at, deep)
            return ["^", left[1]] if left and isinstance(left[1], str) else None
        if (
            isinstance(value, ast.Name)
            and d is not None
            and at is not None
            and deep < 4
        ):
            one = last_set(value.id, at, d)
            return (
                self.constant(one.value, d, one, deep + 1) if one is not None else None
            )
        return None


def is_module_or_class(held: Any) -> bool:
    return isinstance(held, (types.ModuleType, type))


@functools.lru_cache(maxsize=None)
def _source_of(holder: Any) -> Optional[ast.Module]:
    try:
        return ast.parse(textwrap.dedent(inspect.getsource(holder)))
    except (OSError, TypeError):
        return None


def _puts_name(n: ast.AST, name: str) -> bool:
    if not isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        return False
    into = n.targets if isinstance(n, ast.Assign) else [n.target]
    return any(
        isinstance(z, ast.Name)
        and z.id == name
        or isinstance(z, ast.Attribute)
        and z.attr == name
        for t in into
        for z in ast.walk(t)
    )


def _is_plain(value: Optional[ast.AST]) -> bool:
    plain = (ast.Constant, ast.Tuple, ast.Load, ast.UnaryOp, ast.USub)
    return value is not None and all(isinstance(z, plain) for z in ast.walk(value))
