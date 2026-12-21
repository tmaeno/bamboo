"""The corpus writers no PrintSite reads (M1 step 3 part 3; spec 11.1 v0.44.7 UnreadWriter; the auditor's R503, R505,
R506 and R511), found through the build's views -- callees by their CallSite outcomes, receivers and arguments by the
2c walk, targets by expr_of:

- method-outside-list: a call of a name that writes unread on an outside maker's class (loggers.WRITER_NAMES), or
  of a name the class's table does not hold on a receiver mypy names a logger class -- a library may add a writing
  method to the class at run time (logging.Logger gains warning_once in this test suite's own process) -- on a
  receiver the walk ties to such a Logger (by its class's table, loggers.METHODS_OF_KIND: a name the table holds as
  read or as writing nothing is not counted), to the function's own parameter, or to none (logger unknown, R511 2).
  MsgWrapper is corpus code: its methods are read where they are.
- message-by-keyword: a level call handing no positional message (R506 4).
- traceback-appended: exception(), exc_info= or stack_info= -- its line gains a traceback no template reads; the
  PrintSite stands beside it.
- level-reference: a level method of a Logger the walk ties, read and not called -- an attribute, or getattr naming
  a level or a name not constant (R512 1).
- stream-write: sys.stdout / sys.stderr (and __stdout__ / __stderr__) .write / .writelines, os.write to fd 1 or 2,
  traceback's print_*, pprint's pprint / pp and faulthandler's -- to stderr or stdout; a file= or stream= other than
  those makes it a file-write into what it names (R511 1).
- file-write: open and its kin (os.fdopen, zipfile.ZipFile among them, R512 2) with a write mode or one not
  constant, os.open, os.write to another fd, Path's write_text / write_bytes / touch / open with a write mode,
  shutil's copy / copy2 / copyfile / move, os's rename / replace / link / symlink.  The target is the path's (or the
  file object's) Expr; step 5 decides the files.
- handed-out: a Logger given to a callee that is no corpus def -- as an argument, by keyword or inside a container
  display -- unless the callee is a builtin that writes nothing through it or a maker (what a wrapper wraps is read
  through its wraps); or stored as an attribute of an object mypy gives no corpus class, unless the store is one the
  2c walk reads as a binding of a corpus module's global (core.rebound.module_stores; R512).  A value counts where
  mypy's classes allow a logger: one it names a logger class counts as each maker or own parameter the walk reaches,
  or unknown where none; one it gives object or no class counts as each maker the walk reaches through the callers.

A call is counted in one form.  A callee with a corpus target is read where it is: not counted.
"""

from __future__ import annotations

import ast
from collections import Counter
from typing import Iterable, Mapping, NamedTuple, Optional, Sequence, Union

from bamboo.codemap.core import census
from bamboo.codemap.core import expr as E
from bamboo.codemap.core import prints as P
from bamboo.codemap.core import types_mypy as TM
from bamboo.codemap.core.callerswatch import watch_of
from bamboo.codemap.core.callsites import CallSite
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.flowview import FlowView, ViewError
from bamboo.codemap.core.keys import DefKey, Module, OutsideType, SiteKey, Span
from bamboo.codemap.core.rebound import ModuleStore
from bamboo.codemap.core.view import Sites
from bamboo.codemap.panda import loggers as L
from bamboo.codemap.panda.loggerbuild import Reached, WrapsWalk, maker_kind
from bamboo.codemap.panda.printbuild import LEVEL_OF

Logger = Union[SiteKey, int, None]
_LEVELS = frozenset({*LEVEL_OF, "log"})
#: The streams a write names, by spelling: what they are on a service process.
_STREAMS = ("sys.stdout", "sys.stderr", "sys.__stdout__", "sys.__stderr__")
#: Writers to a stream by default, by their last name: the keyword that names another target, the default stream.
_STREAM_WRITERS = {
    **dict.fromkeys(("print_exc", "print_exception", "print_last", "print_list", "print_stack", "print_tb"),
                    ("file", "sys.stderr")),
    "pprint": ("stream", "sys.stdout"),
    "pp": ("stream", "sys.stdout"),
    **dict.fromkeys(("enable", "dump_traceback", "dump_traceback_later", "register"), ("file", "sys.stderr")),
}  # fmt: skip
#: The module each of those belongs to, where spelled with it.
_STREAM_MODULES = {"print_exc": "traceback", "print_exception": "traceback", "print_last": "traceback",
                   "print_list": "traceback", "print_stack": "traceback", "print_tb": "traceback",
                   "pprint": "pprint", "pp": "pprint",
                   "enable": "faulthandler", "dump_traceback": "faulthandler", "dump_traceback_later": "faulthandler",
                   "register": "faulthandler"}  # fmt: skip
#: The calls that open a file, by spelling, and the place of their mode (1: the second positional).
_OPENS = {"open": 1, "builtins.open": 1, "io.open": 1, "gzip.open": 1, "bz2.open": 1, "lzma.open": 1, "codecs.open": 1,
          "tarfile.open": 1, "os.fdopen": 1, "zipfile.ZipFile": 1, "gzip.GzipFile": 1, "bz2.BZ2File": 1,
          "lzma.LZMAFile": 1, "io.FileIO": 1}  # fmt: skip
#: The calls that create or replace a file -- or fill a directory -- named by an argument, by spelling, and that
#: argument's place and keyword (R554 closes the list against the standard library's path writers; a directory
#: counts at step 5 for every file it may hold, an argument absent for every file).
_PATH_WRITES = {
    "os.open": (0, "path"), "shutil.copy": (1, "dst"), "shutil.copy2": (1, "dst"), "shutil.copyfile": (1, "dst"),
    "shutil.move": (1, "dst"), "os.rename": (1, "dst"), "os.replace": (1, "dst"), "os.link": (1, "dst"),
    "os.symlink": (1, "dst"), "os.renames": (1, "new"), "os.truncate": (0, "path"), "os.mkfifo": (0, "path"),
    "os.mknod": (0, "path"), "shutil.copytree": (1, "dst"), "shutil.make_archive": (0, "base_name"),
    "shutil.unpack_archive": (1, "extract_dir"), "sqlite3.connect": (0, "database"),
}  # fmt: skip
#: The calls that write a file only where an argument says so: (the path's place and keyword, the flag's place and
#: keyword, the flag's default, the flag values that do not write).  shelve / dbm write unless opened read-only;
#: urlretrieve writes where it is handed a filename (else a temporary file, no table's); fileinput rewrites in place.
_FLAGGED_WRITES: dict[str, tuple[tuple[int, str], tuple[int, str], object, tuple[object, ...]]] = {
    "shelve.open": ((0, "filename"), (1, "flag"), "c", ("r",)),
    "dbm.open": ((0, "file"), (1, "flag"), "r", ("r",)),
    "urllib.request.urlretrieve": ((1, "filename"), (1, "filename"), None, (None,)),
    "fileinput.input": ((0, "files"), (1, "inplace"), False, (False, None)),
    "fileinput.FileInput": ((0, "files"), (1, "inplace"), False, (False, None)),
}
#: Path's methods that write the file they hold.
_PATH_METHODS = ("write_text", "write_bytes", "touch")
#: The path writers that write exactly the file their path argument names (a closed list, R633 3: a file-write is
#: `other` unless its writer is here).  Not here: a destination that may be a directory (shutil.copy / copy2 / move,
#: copytree, unpack_archive, make_archive's base name plus a suffix; R631 1), a link's new name (os.link / os.symlink:
#: a write through it lands in the old file; R633 1), writers of suffixed or backup names (sqlite3's journal / WAL
#: files, shelve / dbm's .db / .dat / .dir, fileinput's backup; R633 2), and a descriptor (os.fdopen, os.write).
_FILE_PATH_WRITES = frozenset({"os.open", "os.truncate", "os.mkfifo", "os.mknod", "os.rename", "os.replace",
                               "os.renames", "shutil.copyfile", "urllib.request.urlretrieve"})  # fmt: skip
#: Methods that create a file, by spelling, where the name is the stdlib's alone, and where the written path is:
#: "receiver" (Path.symlink_to / hardlink_to make the path they hold) or an argument's (place, keyword) --
#: Path.link_to makes its argument; TarFile / ZipFile.extractall fill a directory (absent: the working one).
_SPELLED_METHODS: dict[str, Union[str, tuple[int, str]]] = {
    "symlink_to": "receiver", "hardlink_to": "receiver", "link_to": (0, "target"), "extractall": (0, "path")}
#: Methods whose names other classes share (str.replace, a corpus's extract): counted only on a receiver mypy names one
#: of the classes, by their qualified names, with the written path's (place, keyword).
_PATH_CLASSES = ("pathlib.Path", "pathlib.PosixPath", "pathlib.WindowsPath", "pathlib.PurePath")
_TYPED_METHODS: dict[str, tuple[tuple[str, ...], tuple[int, str]]] = {
    "rename": (_PATH_CLASSES, (0, "target")),
    "replace": (_PATH_CLASSES, (0, "target")),
    "extract": (("tarfile.TarFile", "zipfile.ZipFile"), (1, "path")),
}
#: Builtins that write nothing through an argument handed them (a closed table: the rest count).
_NO_WRITE_CALLEES = frozenset({"isinstance", "issubclass", "id", "str", "repr", "type", "getattr", "hasattr", "len",
                               "hash", "vars", "dir", "callable", "print", "format", "bool"})  # fmt: skip
#: The outside classes whose objects write through a logger's handlers when handed on (mypy's names, by their last
#: part), and object: a value mypy gives one of these, or no class, may be a logger.
_LOGGER_CLASSES = ("Logger", "LoggerAdapter", "RootLogger", "LogWrapper")
_ANY_CLASS = "builtins.object"


def _dotted(x: E.Expr) -> Optional[str]:
    """A callee's spelling as a dotted name, where it is names and attributes only -- a constant-name getattr read as
    the attribute it names (``getattr(sys, "stderr")`` is ``sys.stderr``; R549)."""
    if isinstance(x, E.Name):
        return x.id
    if isinstance(x, E.Attribute):
        head = _dotted(x.value)
        return None if head is None else f"{head}.{x.attr}"
    named = _getattr_constant(x)
    if named is not None:
        assert isinstance(x, E.Call)
        head = _dotted(x.args[0])
        return None if head is None else f"{head}.{named}"
    return None


def _getattr_constant(x: E.Expr) -> Optional[str]:
    """The name of ``getattr(X, "c")`` -- a getattr by a str constant --, else None."""
    if not (isinstance(x, E.Call) and isinstance(x.func, E.Name) and x.func.id == "getattr" and len(x.args) >= 2):
        return None
    named = x.args[1]
    return named.value if isinstance(named, E.Constant) and isinstance(named.value, str) else None


def _as_spelled(x: E.Call) -> E.Call:
    """``getattr(X, "c")(...)`` read as ``X.c(...)``: a constant-name getattr is the spelled attribute wherever a census
    matches spellings (the auditor's R549) -- a stream's write, a file-write's callee, a Path method, a bound Logger's
    method by its kind's table."""
    named = _getattr_constant(x.func)
    if named is None:
        return x
    assert isinstance(x.func, E.Call)
    return E.Call(E.Attribute(x.func.args[0], named, span=x.func.span), x.args, x.keywords, x.site, x.span)


def _keyword(call: E.Call, name: str) -> Optional[E.Expr]:
    return next((one.value for one in call.keywords if one.arg == name), None)


def _argument(call: E.Call, place: int, keyword: str) -> Optional[E.Expr]:
    """The argument at positional *place*, else by *keyword*; None where absent."""
    return call.args[place] if len(call.args) > place else _keyword(call, keyword)


def _writes(mode: Optional[E.Expr]) -> bool:
    """Whether an open mode may write: not a constant str, or one holding w, a, x or +."""
    if mode is None:
        return False
    if isinstance(mode, E.Constant) and isinstance(mode.value, str):
        return any(one in mode.value for one in "wax+")
    return True


def _stream(name: str) -> E.Expr:
    """A reader-built Expr of a stream by its dotted name (span null)."""
    head, _, attr = name.rpartition(".")
    return E.Attribute(E.Name(head), attr)


class _Tie(NamedTuple):
    """One writer's tie (M1 step 5b-1): the Logger (a maker's key, the function's own parameter's place, or None:
    ``unknown``), the reason its walk stopped on where it did, and the record premises the walk rests on."""

    logger: Logger
    reason: Optional[str] = None
    premises: tuple[str, ...] = ()


class UnreadBuilder:
    """Every UnreadWriter of one build, on its views, the 2c walk and the build's Loggers by key."""

    def __init__(self, flow: FlowView, sites: Sites, walk: WrapsWalk, loggers: Mapping[SiteKey, L.Logger],
                 typed: Optional[TM.Types] = None, stores: Sequence[ModuleStore] = ()) -> None:  # fmt: skip
        """*typed*: mypy's reading of the corpus (classes of a value at a span); None reads every value as one mypy
        gives no class.  *stores*: the module-global stores the walk reads (their values are bindings, not handed
        out)."""
        self.flow, self.sites, self.walk, self.loggers, self.typed = flow, sites, walk, loggers, typed
        self._read_stores = {(one.module.path, one.line) for one in stores
                             if one.name is not None and one.value is not None}  # fmt: skip
        self.found: list[P.UnreadWriter] = []
        #: How the walks that tied a writer to a Logger read (M1 step 5a-2's count, for 5b's tie rule; R583): ties,
        #: and those whose walk had a reason, read a module global, or read a definition's callers.  Logged only.
        self.ties: Counter[str] = Counter()

    def _ties(self, reached: Reached, *, untied: bool) -> list[_Tie]:
        """The ties a walk gives (M1 step 5b-1; the spec's v0.44.10 5b bullet): each maker or own parameter reached,
        with the record premises the walk rests on; a walk that reached one and stopped on a reason is ``unknown``
        with that reason (never the stand-in's makers); none reached: ``unknown`` where *untied* asks for it."""
        premises = census.record_premises(reached.through_global, reached.through_callers, reached.through_attribute)
        found: list[Logger] = [*reached.makers, *reached.handed]
        if found and reached.reasons:
            return [_Tie(None, reached.reasons[0], premises)]
        if found:
            return [_Tie(one, None, premises) for one in found]
        return [_Tie(None, reached.reasons[0] if reached.reasons else None, premises)] if untied else []

    def _walked(self, span: Span, stop: Optional[DefKey] = None) -> Reached:
        reached = self.walk.of(span, stop=stop)
        if reached.makers or reached.handed:
            self.ties["tied"] += 1
            for name, held in (("with a reason", bool(reached.reasons)), ("through a global", reached.through_global),
                               ("through callers", reached.through_callers),
                               ("through an attribute", reached.through_attribute)):  # fmt: skip
                if held:
                    self.ties[name] += 1
        return reached

    def build(self) -> list[P.UnreadWriter]:
        called: set[Span] = set()
        for scope in self.sites.scopes():
            for site in self.sites.calls_from(scope):
                if site.site.kind != "call":
                    continue
                try:
                    x = self.flow.expr_of(site.site.span)
                except ViewError:
                    continue
                if isinstance(x, E.Call):
                    if x.func.span is not None:  # type: ignore[union-attr]
                        called.add(x.func.span)  # type: ignore[union-attr]
                    self._call(site, x, scope)
        for module, tree in self.flow.index.trees.items():
            self._read_on(module, tree, called)
        return self.found

    def _add(self, site: Union[SiteKey, Span], form: str, tie: Optional[_Tie] = None,
             target: Optional[E.Expr] = None, target_kind: Optional[str] = None) -> None:  # fmt: skip
        if form == "file-write" and target_kind is None:
            target_kind = "other"  # a writer not shown to write exactly its path's name (R633 3)
        logger, reason, premises = tie if tie is not None else (None, None, ())
        self.found.append(P.UnreadWriter(site, form, logger, target, premises, reason, target_kind))

    # --- one call ---

    def _call(self, site: CallSite, x: E.Call, scope: object) -> None:
        x = _as_spelled(x)
        func = x.func
        own = scope if isinstance(scope, DefKey) else None
        if isinstance(func, E.Attribute) and func.attr in _LEVELS:
            positional = x.args[1:] if func.attr == "log" else x.args
            keywords = {one.arg for one in x.keywords}
            if not positional:
                for tie in self._receiver(func.value, own):
                    self._add(site.site, "message-by-keyword", tie)
            elif func.attr == "exception" or keywords & {"exc_info", "stack_info"}:
                for tie in self._receiver(func.value, own):
                    self._add(site.site, "traceback-appended", tie)
            return
        if isinstance(func, E.Attribute) and (func.attr in L.WRITER_NAMES or self._unlisted(func)):
            self._method(site, func, own)
            return
        if any(one.targets for one in site.outcomes):
            return  # a corpus callee: read where it is
        if self._target(site, x):
            return
        if isinstance(func, E.Name) and func.id == "getattr" and len(x.args) >= 2:
            named = x.args[1]
            if not isinstance(named, E.Constant) and _dotted(x.args[0]) in _STREAMS:
                # a stream's method by a name not constant: any may write (the auditor's R550)
                self._add(site.site, "stream-write", target=x.args[0])
                return
            if not isinstance(named, E.Constant) or named.value in _LEVELS:
                for tie in self._tied_value(getattr(x.args[0], "span", None)):
                    self._add(site.site, "level-reference", tie)
        if isinstance(func, E.Name) and func.id in _NO_WRITE_CALLEES or maker_kind(x) is not None:
            return
        for one in (*x.args, *(keyword.value for keyword in x.keywords)):
            for held in (one.elts if isinstance(one, E.Container) else (one,)):
                for tie in self._handed(held, own):
                    self._add(site.site, "handed-out", tie)

    def _method(self, site: CallSite, func: E.Attribute, own: Optional[DefKey]) -> None:
        """A name that may write unread: per Logger the receiver may be, unless its class's table holds the name as
        read or as writing nothing (a name it does not hold may be added at run time: counted); for the function's
        own parameter or a receiver the walk does not tie, counted."""
        for tie in self._receiver(func.value, own):
            if isinstance(tie.logger, SiteKey):
                made = self.loggers.get(tie.logger)
                table = L.METHODS_OF_KIND.get(made.kind) if made is not None else None
                if made is not None and (table is None or table.get(func.attr) in (L.READ, L.NO_WRITE)):
                    continue  # corpus code read where it is, or a method the class holds that writes nothing unread
            self._add(site.site, "method-outside-list", tie)

    def _unlisted(self, func: E.Attribute) -> bool:
        """Whether mypy names the receiver a logger class whose table does not hold the method's name."""
        if func.attr in _LEVELS:
            return False
        classes = self._classes(getattr(func.value, "span", None))
        if not isinstance(classes, tuple):
            return False
        for one in classes:
            if self._logger_class(one):
                assert isinstance(one, OutsideType)
                table = L.LOGWRAPPER_METHODS if one.fqname.endswith(".LogWrapper") else L.STDLIB_METHODS
                if func.attr not in table:
                    return True
        return False

    def _target(self, site: CallSite, x: E.Call) -> bool:
        """A stream-write or a file-write at an outside call, by its callee's spelling (a method of any receiver by
        its name); whether it was one."""
        dotted = _dotted(x.func) or ""
        head, _, last = dotted.rpartition(".")
        if isinstance(x.func, E.Attribute):
            last = x.func.attr
        if dotted in {f"{stream}.{name}" for stream in _STREAMS for name in ("write", "writelines")}:
            assert isinstance(x.func, E.Attribute)
            self._add(site.site, "stream-write", target=x.func.value)
            return True
        if dotted == "os.write":
            fd = x.args[0] if x.args else None
            constant = isinstance(fd, E.Constant) and fd.value in (1, 2)
            self._add(site.site, "stream-write" if constant else "file-write", target=fd,
                      target_kind=None if constant else "other")  # a descriptor: no path
            return True
        if last in _STREAM_WRITERS and head in ("", _STREAM_MODULES[last]):
            keyword, default = _STREAM_WRITERS[last]
            given = _keyword(x, keyword)
            if given is None:
                self._add(site.site, "stream-write", target=_stream(default))
            else:
                named = _dotted(given)
                self._add(site.site, "stream-write" if named in _STREAMS else "file-write", target=given,
                          target_kind=None if named in _STREAMS else "other")  # a file object
            return True
        if dotted in _OPENS:
            place = _OPENS[dotted]
            mode = x.args[place] if len(x.args) > place else _keyword(x, "mode")
            if _writes(mode if mode is not None else None):
                self._add(site.site, "file-write", target=x.args[0] if x.args else _keyword(x, "file"),
                          target_kind="other" if dotted == "os.fdopen" else "file-path")  # fdopen: a descriptor
            return True
        if dotted in _PATH_WRITES:
            self._add(site.site, "file-write", target=_argument(x, *_PATH_WRITES[dotted]),
                      target_kind="file-path" if dotted in _FILE_PATH_WRITES else "other")
            return True
        if dotted in _FLAGGED_WRITES:
            where, flag_at, flag_default, quiet = _FLAGGED_WRITES[dotted]
            flag = _argument(x, *flag_at)
            value = flag_default if flag is None else flag.value if isinstance(flag, E.Constant) else ...
            if value not in quiet:  # a flag not constant may write
                self._add(site.site, "file-write", target=_argument(x, *where),
                          target_kind="file-path" if dotted in _FILE_PATH_WRITES else "other")
            return True
        if isinstance(x.func, E.Attribute) and dotted not in _OPENS:
            # Path.open's first argument is its mode: read so only on a receiver mypy names a Path (a module's open
            # not in _OPENS -- shelve's, dbm's, webbrowser's -- took its path for the mode before)
            opened = last == "open" and self._typed_as(x.func.value, _PATH_CLASSES)
            if last in _PATH_METHODS or (opened and _writes(x.args[0] if x.args else _keyword(x, "mode"))):
                self._add(site.site, "file-write", target=x.func.value, target_kind="other")  # a Path object
                return True
            written = _SPELLED_METHODS.get(last)
            if written is None and last in _TYPED_METHODS and self._typed_as(x.func.value, _TYPED_METHODS[last][0]):
                written = _TYPED_METHODS[last][1]
            if written is not None:
                target = _argument(x, *written) if isinstance(written, tuple) else x.func.value  # "receiver"
                # only a typed Path's rename / replace writes exactly its argument's name; extractall / extract
                # fill a directory, link_to's argument is a link's new name (R633 1), a receiver is a Path object
                kind = "file-path" if last in ("rename", "replace") else "other"
                self._add(site.site, "file-write", target=target, target_kind=kind)
                return True
        return False

    def _typed_as(self, x: E.Expr, names: tuple[str, ...]) -> bool:
        """Whether mypy names *x*'s class one of *names* (qualified)."""
        classes = self._classes(getattr(x, "span", None))
        return isinstance(classes, tuple) and any(
            isinstance(one, OutsideType) and one.fqname in names for one in classes)  # fmt: skip

    # --- reads that are no call: a level method referenced, a Logger stored on an outside object ---

    def _read_on(self, module: Module, tree: ast.AST, called: set[Span]) -> None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in _LEVELS and isinstance(node.ctx, ast.Load):
                span = span_of(module, node)
                if span in called:
                    continue
                for tie in self._tied_value(span_of(module, node.value)):
                    self._add(span, "level-reference", tie)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                if (module.path, node.lineno) in self._read_stores:
                    continue  # a corpus module's global the walk reads this store into
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if not isinstance(target, ast.Attribute) or self._corpus_holder(module, target.value):
                        continue
                    value = span_of(module, node.value)
                    for tie in self._handed(self._expr(value), self.walk._def_around(value)):
                        self._add(span_of(module, target), "handed-out", tie)

    def _corpus_holder(self, module: Module, holder: ast.expr) -> bool:
        """Whether an attribute's object is the method's own (self / cls) or one mypy gives a corpus class (an
        instance or the class itself)."""
        if isinstance(holder, ast.Name) and holder.id in ("self", "cls"):
            return True
        classes = self._classes(span_of(module, holder))
        return isinstance(classes, tuple) and bool(classes) and all(
            isinstance(one.cls if isinstance(one, TM.ClassObject) else one, DefKey) for one in classes)  # fmt: skip

    def _expr(self, span: Span) -> Optional[E.Expr]:
        try:
            return self.flow.expr_of(span)
        except ViewError:
            return None

    # --- the loggers a value may be ---

    def _classes(self, span: Optional[Span]) -> TM.Receivers:
        if span is None or self.typed is None:
            return TM.NOT_CHECKED
        return self.typed.receiver_classes(span)

    def _receiver(self, x: Optional[E.Expr], own: Optional[DefKey]) -> list[_Tie]:
        """The Loggers a receiver may be: none where mypy gives it classes none of which is a logger class or object
        (a corpus class's methods are read where they are); else each maker or own parameter the walk reaches, or
        unknown where none is reached (R511 2)."""
        classes = self._classes(getattr(x, "span", None))
        if isinstance(classes, tuple) and not any(
                self._logger_class(one) or isinstance(one, OutsideType) and one.fqname == _ANY_CLASS
                for one in classes):  # fmt: skip
            return []
        return self._tied(x, own, untied=True)

    def _handed(self, x: Optional[E.Expr], own: Optional[DefKey]) -> list[_Tie]:
        """The Loggers a value handed out may be: none where mypy gives it classes none of which is a logger class or
        object; where it names a logger class, each maker or own parameter the walk reaches, or unknown where none;
        where it gives object or no class, each maker the walk reaches, through the callers."""
        span = getattr(x, "span", None)
        classes = self._classes(span)
        named = isinstance(classes, tuple) and any(self._logger_class(one) for one in classes)
        anything = not isinstance(classes, tuple) or any(
            isinstance(one, OutsideType) and one.fqname == _ANY_CLASS for one in classes)  # fmt: skip
        if named:
            return self._tied(x, own, untied=True)
        if anything and span is not None:
            return self._tied_value(span)
        return []

    @staticmethod
    def _logger_class(one: TM.Receiver) -> bool:
        """Whether mypy names a logger class: an outside class whose last name is one of :data:`_LOGGER_CLASSES`."""
        return isinstance(one, OutsideType) and one.fqname.rpartition(".")[2] in _LOGGER_CLASSES

    def _tied(self, x: Optional[E.Expr], own: Optional[DefKey], *, untied: bool) -> list[_Tie]:
        """The ties *x* may be, by the walk stopping at *own*'s parameters: each maker reached, each parameter
        reached; ``unknown`` where none is reached and *untied* asks for it, or where the walk stopped on a reason."""
        span = getattr(x, "span", None)
        if span is None:
            return [_Tie(None)] if untied else []
        with watch_of(self.sites).record() as read:
            reached = self._walked(span, stop=own)
        return self._checked(self._ties(reached, untied=untied), read, span)

    def _checked(self, ties: list[_Tie], read: list[int], span: Span) -> list[_Tie]:
        """*ties*, each checked against the callers reads its walk made (*read*; design d5's guard)."""
        watch = watch_of(self.sites)
        for tie in ties:
            watch.check_record(read, tie.premises, f"an unread writer's tie at {span.module.path}:{span.line}")
        return ties

    def _tied_value(self, span: Optional[Span]) -> list[_Tie]:
        """The makers a receiver's value may come from, the walk followed through the callers (no stop): a
        reference counts only where a Logger is reached (``unknown`` where that walk also stopped on a reason)."""
        if span is None:
            return []
        with watch_of(self.sites).record() as read:
            reached = self._walked(span)
        ties = self._ties(Reached(makers=reached.makers, reasons=reached.reasons, through_global=reached.through_global,
                                  through_callers=reached.through_callers,
                                  through_attribute=reached.through_attribute), untied=False)  # fmt: skip
        return self._checked(ties, read, span)


def build(flow: FlowView, sites: Sites, walk: WrapsWalk, loggers: Sequence[L.Logger],
          typed: Optional[TM.Types] = None, stores: Sequence[ModuleStore] = (),
          ties: Optional[Counter[str]] = None) -> list[P.UnreadWriter]:  # fmt: skip
    """Every UnreadWriter of one build (M1 step 3 part 3); *typed*: mypy's reading; *stores*: the module-global
    stores the walk reads; *ties*: where given, takes the tie walks' figures (:attr:`UnreadBuilder.ties`)."""
    builder = UnreadBuilder(flow, sites, walk, L.by_key(loggers), typed, stores)
    found = builder.build()
    if ties is not None:
        ties.update(builder.ties)
    return found


def counts(found: Iterable[P.UnreadWriter]) -> dict[str, int]:
    """What the build log says of the UnreadWriters: by form, by the logger's kind, and a target constant or not."""
    said: dict[str, int] = {}
    for one in found:
        keys = [f"form {one.form}"]
        if one.form in P.LOGGER_FORMS:
            kind = ("Logger" if isinstance(one.logger, SiteKey) else
                    "parameter" if isinstance(one.logger, int) else "unknown")  # fmt: skip
            keys.append(f"{one.form} logger {kind}")
        if one.form in P.TARGET_FORMS:
            keys.append(f"{one.form} target {'constant' if isinstance(one.target, E.Constant) else 'not constant'}")
        for key in keys:
            said[key] = said.get(key, 0) + 1
    return dict(sorted(said.items()))
