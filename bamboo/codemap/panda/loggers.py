"""The logger makers' facts (M1 step 2; design x13_cx/p228/M1/design_m1.md 2.11, section 1.2 and D4; spec 11.1 v0.44
``Logger``): per maker, by the name a call of it spells (today's rule), where it is defined, the arguments it takes
the wrapped logger and its mark from, how the mark sits before a line, what a None or absent mark writes, and whether
it opens a PandaLogger file.

- **In the corpus** (create_tagged_logger, MsgWrapper): the prefix form and the time stamp are read from the maker's
  body by the Logger builder; the row here gives only the arguments and the mark's kinds, which the builder needs to
  find them.
- **Outside the corpus** (pandacommon/pandalogger, which the corpus walks past -- callfacts.PACKAGE_FILES): the
  prefix form, the time stamp of a None mark, and that a wrapper's lines carry the name of the logger it wraps are
  library facts the map does not read.  Each is a premise of panda-common at the stamp's content-matched commit range
  (spec 1.5 v0.44: d02ea2d..41295a0 on the pins), named by :data:`TABLE_PREMISE`.
- **Two copies until M9** (D4): core/callfacts.LOGGER_MAKERS stays for today's readers (trace, rundef, runs,
  runnable, recognizers/logfile, sqlwrite); a test asserts the two agree on what both say.  M9 removes trace's readers
  with today's records, then moves the panda readers here and drops callfacts' copy.

Read on pin s (walk notes x13_cx/p228/M1/step2/walk.md): LogWrapper writes ``prefix + " " + msg`` when the prefix is
not "", the time (``datetime.datetime.now(...).isoformat("/")``) for a None prefix; MsgWrapper ``token + " " + msg``,
``f"<{naive_utcnow().isoformat('/')}>"`` for a None or absent token; make_logger a LogWrapper of ``(method_name or the
calling function's name) + (" <token>" or " :")``; create_tagged_logger a LogWrapper of ``comment``'s method name plus
``f" < {tag} >"``, the time for a None tag; PandaLogger().getLogger(name) and setup_logger(name) open
``<logdir>/panda-<name>.log`` and mark nothing.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, replace
from typing import Any, Iterable, Mapping, NamedTuple, Optional, Union

from bamboo.codemap.core import census, instancestores
from bamboo.codemap.core import expr as E
from bamboo.codemap.core import keys as K
from bamboo.codemap.core import prints as core_prints
from bamboo.codemap.core import texts as core_texts
from bamboo.codemap.core.evaluator import Env, evaluate
from bamboo.codemap.core.keys import Module, SiteKey

#: A mark's kinds when a maker is handed none, or None: the time the logger is made, or no mark (callfacts' spelling).
STAMP, NO_MARK = "stamp", ""

#: Where a maker's facts come from.
CORPUS, TABLE = "corpus", "table"

#: How a maker writes its mark before a line.
FORM_PREFIX = "mark + ' ' + message, nothing when the mark is ''"  # LogWrapper
FORM_TOKEN = "mark + ' ' + message"  # MsgWrapper
FORM_METHOD_TOKEN = "(method or the calling function's name) + (' <token>' or ' :') + ' ' + message"  # make_logger
FORM_BODY = "read from the maker's body"  # create_tagged_logger
FORM_NONE = "no mark"  # getLogger, setup_logger

#: The premise a table maker's facts rest on (spec 1.5 v0.44): the library at the stamp's panda-common range.
TABLE_PREMISE = "panda-common's {name} at the stamp's content-matched commit range: {fact}"


@dataclass(frozen=True)
class MarkArgument:
    """Where a maker takes one mark argument: by *position* or by *keyword*."""

    position: int
    keyword: str


@dataclass(frozen=True)
class MakerFacts:
    """One logger maker's facts (see the module): *where* it is defined (:data:`CORPUS` with its *path*, or
    :data:`TABLE`), the position of the logger it wraps (None where its body names it, or it opens a file), its
    *marks* in order, how its mark sits before a line (*form*), what an *absent* or a *none* mark writes
    (:data:`STAMP` / :data:`NO_MARK`), whether it *opens* a PandaLogger file of the name it is handed first, and
    for a table maker the *clock* its stamp calls (a dotted name: the reader builds that Call, spec 7.2 v0.44).
    *falls_back*: whether a maker handed None as its logger prints through a default one -- False where it prints
    nothing (it calls the handed logger, which raises on None): a table fact for a table maker, a premise of
    panda-common's range; None for an in-corpus maker, whose body the builder reads (the shape it reads has no default:
    a body not read is unknown); what :func:`logger_names` rests a wrapper's names on (the auditor's R487)."""

    where: str
    path: str
    logger: Optional[int]
    marks: tuple[MarkArgument, ...]
    form: str
    absent: str
    none: str
    opens: bool = False
    clock: Optional[str] = None
    falls_back: Optional[bool] = False


#: The makers, by the name a call of them spells.
MAKERS: dict[str, MakerFacts] = {
    "LogWrapper": MakerFacts(
        TABLE, "pandacommon/pandalogger/LogWrapper.py", 0, (MarkArgument(1, "prefix"),), FORM_PREFIX, NO_MARK, STAMP,
        clock="datetime.datetime.now",
    ),
    "MsgWrapper": MakerFacts(
        CORPUS, "pandajedi/jedicore/MsgWrapper.py", 0, (MarkArgument(1, "token"),), FORM_TOKEN, STAMP, STAMP,
        falls_back=None,
    ),
    "make_logger": MakerFacts(
        TABLE, "pandacommon/pandalogger/logger_utils.py", 0,
        (MarkArgument(1, "token"), MarkArgument(2, "method_name")), FORM_METHOD_TOKEN, NO_MARK, NO_MARK,
    ),
    "create_tagged_logger": MakerFacts(
        CORPUS, "pandaserver/taskbuffer/db_proxy_mods/base_module.py", None, (MarkArgument(1, "tag"),), FORM_BODY,
        STAMP, STAMP, falls_back=None,
    ),
    "getLogger": MakerFacts(
        TABLE, "pandacommon/pandalogger/PandaLogger.py", None, (), FORM_NONE, NO_MARK, NO_MARK, True,
    ),
    "setup_logger": MakerFacts(
        TABLE, "pandacommon/pandalogger/logger_utils.py", None, (), FORM_NONE, NO_MARK, NO_MARK, True,
    ),
}  # fmt: skip


def premises(name: str) -> list[str]:
    """The premises a table maker's Logger rests on, named (an in-corpus maker's facts are read, so none)."""
    facts = MAKERS[name]
    if facts.where != TABLE:
        return []
    said = [TABLE_PREMISE.format(name=name, fact=f"its prefix is written as {facts.form}")]
    if facts.none == STAMP or facts.absent == STAMP:
        said.append(TABLE_PREMISE.format(name=name, fact=f"a None mark writes the time ({facts.clock}(...))"))
    if facts.logger is not None:
        said.append(TABLE_PREMISE.format(name=name, fact="its lines carry the name of the logger it wraps"))
        if facts.falls_back is False:
            said.append(TABLE_PREMISE.format(name=name, fact="handed None as its logger, it prints nothing"))
    return said


# --- the Logger record (spec 11.1 v0.44.4; M1 step 2b, the auditor's R482) ----------------------------------------

#: A Logger's kind: the standard library's getLogger, or a maker of the table by its name.
KIND_STDLIB = "stdlib"
KINDS = (KIND_STDLIB, *MAKERS)


# --- what each method of an outside maker's class does (M1 step 3 part 3; the auditor's R511) ---------------------

#: "read": a PrintSite reads the call; "writes": it writes a line no PrintSite reads (an UnreadWriter of form
#: method-outside-list); "none": it writes nothing.  A name the class lacks raises AttributeError: it writes nothing.
READ, WRITES, NO_WRITE = "read", "writes", "none"
#: panda-common 41295a0's LogWrapper (make_logger's and create_tagged_logger's Loggers are LogWrappers).  sendMsg
#: writes to the panda.mon child getHttpLogger names, through panda.mon's handlers -- it propagates (R505 5, R511 3)
#: -- not to the receiver's files: step 5 counts it for panda.mon's chain.
LOGWRAPPER_METHODS: dict[str, str] = {
    **dict.fromkeys(("debug", "info", "error", "warning", "critical"), READ),
    "sendMsg": WRITES,
    **dict.fromkeys(("keepMsg", "dumpToString", "getMemoryUsage"), NO_WRITE),
}
#: Python 3.11's logging.Logger, its 24 methods: the level methods and log read; _log, callHandlers and handle write a
#: record unread; makeRecord makes one and writes nothing (the handle that writes it is counted); the rest configure.
#: addHandler and removeHandler stay step 5's followed premise.
STDLIB_METHODS: dict[str, str] = {
    **dict.fromkeys(("critical", "debug", "error", "exception", "fatal", "info", "log", "warn", "warning"), READ),
    **dict.fromkeys(("_log", "callHandlers", "handle"), WRITES),
    **dict.fromkeys(("addFilter", "addHandler", "filter", "findCaller", "getChild", "getEffectiveLevel",
                     "hasHandlers", "isEnabledFor", "makeRecord", "removeFilter", "removeHandler", "setLevel"),
                    NO_WRITE),
}  # fmt: skip
#: Each kind's table; MsgWrapper is corpus code, its methods read where they are (no table).
METHODS_OF_KIND: dict[str, dict[str, str]] = {
    "LogWrapper": LOGWRAPPER_METHODS, "make_logger": LOGWRAPPER_METHODS, "create_tagged_logger": LOGWRAPPER_METHODS,
    KIND_STDLIB: STDLIB_METHODS, "getLogger": STDLIB_METHODS, "setup_logger": STDLIB_METHODS,
}  # fmt: skip
#: The names that write unread on some outside class: a call of one on a receiver the walk does not tie is an
#: UnreadWriter with logger unknown (R511 2).
WRITER_NAMES = frozenset(name for table in (LOGWRAPPER_METHODS, STDLIB_METHODS)
                         for name, what in table.items() if what == WRITES)  # fmt: skip

#: Why a Logger's field is null or, for wraps, why its list is a stand-in -- per field, a closed list of record keys
#: (the reader renders them; R482 2b).  name: a wrapper's lines carry the names of the loggers it wraps (read through
#: wraps), or a maker handed no name.  prefix: an in-corpus maker's body has not the shape the builder reads (it fails
#: closed), or the mark comes by keyword or by a spread the builder does not place.  wraps: not every path from the
#: wrapped logger's value was followed -- the walk's depth, a call whose callees are not resolved, a value from a file
#: the corpus walks past or from outside it, a parameter no call hands, a module global a store rebinds in a way the
#: walk cannot read ("rebound elsewhere": a name not constant, or a value not read -- in a file walked past, an
#: augmented store's, a tuple target's not against a display of as many items; R512 / R522), a read the flow view's
#: binders leave out ("scope not read": a lambda's or a comprehension's, a variable a nested scope rebinds by
#: nonlocal; step 5a-3) -- so the list
#: may lack a maker (a stand-in, as log_files_of's ``partly``: no reader filters on it or rests an absence on it).
UNREAD: dict[str, tuple[str, ...]] = {
    "name": ("through wraps", "no name argument", "loaded under another name", "scope not read"),
    "prefix": ("maker body not read", "keyword mark", "spread arguments"),
    "wraps": ("depth", "caller unresolved", "walked past", "outside", "no caller", "rebound elsewhere",
              "scope not read", *instancestores.REASONS),
    "suffix": ("seeMem not constant", "memory profiling may be on", "wraps a stand-in", "not one form"),
    # step 5b-2: a logger-handlers hit that reaches the logger is not read (a removal, a level from a parameter, a
    # filter, an unknown receiver's hit): its handlers are a stand-in (log_files_of's partly)
    "handlers": ("handlers changed",),
}
if (*UNREAD["wraps"], "no argument") != core_prints.HANDED_REASONS:
    raise RuntimeError("a caller entry's reasons (core.prints.HANDED_REASONS) are not the walk's plus no argument")
#: The suffix's reasons where it is written on some runs only: the field holds what is written when it is, and a
#: print gets a record without it and one with it (D1; the auditor's R505 / R506 (b)).  "not one form": the field is
#: null, and a print's suffix is one valueless hole (R506 (a)).
SUFFIX_MAYBE = ("seeMem not constant", "memory profiling may be on", "wraps a stand-in")
SUFFIX_NOT_ONE = "not one form"
_FIELDS = {"key", "kind", "name", "prefix", "wraps", "unread"}
_OPTIONAL = {"suffix", "premises", "handlers", "levels", "own_levels"}

#: The levels a handler entry or a Logger may hold, lowest first: the standard library's names.
LEVEL_NAMES = ("NOTSET", "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
#: The base makers (a logging.Logger by its registry name) and the prefix their name takes in the registry
#: (PandaLogger.getLogger(n) is ``panda.log.<n>``; setup_logger is PandaLogger's getLogger).
REGISTRY_PREFIX = {"getLogger": "panda.log.", "setup_logger": "panda.log.", KIND_STDLIB: ""}


@dataclass(frozen=True)
class HandlerEntry:
    """A handler the logger-handlers census adds to a base maker's logger (M1b): the *file* it writes (a path's last
    component) or the *stream* (stdout / stderr), the *levels* the code may leave it at (:data:`LEVEL_NAMES`), the
    hit's *module* and *line*, and the registry *names* whose chains write it -- the receiving logger's (R641)."""

    file: Optional[str]
    stream: Optional[str]
    levels: tuple[str, ...]
    module: str
    line: int
    names: tuple[str, ...]

    def __post_init__(self) -> None:
        if (self.file is None) == (self.stream is None) or self.stream not in (None, "stdout", "stderr"):
            raise ValueError("a handler entry writes a file or a stream (stdout / stderr), exactly one")
        if not self.levels or list(self.levels) != [one for one in LEVEL_NAMES if one in self.levels]:
            raise ValueError(f"a handler's levels are of {LEVEL_NAMES}, one at least, each once: {self.levels!r}")
        if list(self.names) != sorted(set(self.names)):
            raise ValueError("a handler entry's names are sorted, each once")


def handler_entry_json(entry: HandlerEntry) -> dict[str, Any]:
    return {"file": entry.file, "stream": entry.stream, "levels": list(entry.levels), "module": entry.module,
            "line": entry.line, "names": list(entry.names)}  # fmt: skip


def handler_entry_from_json(value: Any) -> HandlerEntry:
    if not isinstance(value, dict) or set(value) != {"file", "stream", "levels", "module", "line", "names"}:
        raise ValueError(f"not a handler entry: {value!r}")
    return HandlerEntry(value["file"], value["stream"], tuple(value["levels"]), value["module"], value["line"],
                        tuple(value["names"]))  # fmt: skip

#: LogWrapper's memory figure, written after the message where its seeMem is true (panda-common 41295a0 and
#: d02ea2d: ``msg += self.getMemoryUsage()``, ``" (mem usage {0} MB)".format(ru_maxrss // 1024)``) -- a table fact,
#: its hole any text as 7.4's integer rule reads ``{0}`` (the spec, not the value's type).
MEMORY_SUFFIX: tuple[Union[E.Literal, E.Hole], ...] = (
    E.Literal(" (mem usage "), E.Hole(None, written="{0}"), E.Literal(" MB)"))
NO_SUFFIX = E.Template("concat", ())


@dataclass(frozen=True)
class Logger:
    """One logger the corpus makes, by the call that makes it (spec 11.1 v0.44.4):

    - *key*: that call's SiteKey (a LoggerKey); *kind*: :data:`KIND_STDLIB` or the maker's name;
    - *name*: the name a maker that names a logger itself is handed (``getLogger("X")``), as an Expr; None for a
      wrapper (``unread["name"]`` "through wraps": its lines carry the names of the loggers it wraps);
    - *prefix*: what the logger writes before a message -- a Template, style ``concat``, its parts only: a wrapper's
      mark after the prefix of the logger it wraps, no parts for a maker that marks nothing -- or None, why in
      ``unread["prefix"]``;
    - *wraps*: the Loggers the maker may wrap, by key, in order (empty for a maker that wraps none); where not every
      path was followed, ``unread["wraps"]`` says why and the list is a stand-in;
    - *suffix* (v0.44.7): what the logger writes after a message -- a Template, style ``concat``, its parts only (none
      for most); its own, then what it wraps appends (the outer appends before it hands the message on, the wrapped
      one last; the auditor's R510).  ``unread["suffix"]``, where set, says it is written on some runs only
      (:data:`SUFFIX_MAYBE`) or, the field null, that no one form is known (:data:`SUFFIX_NOT_ONE`);
    - *unread*: per field, why it is null or (wraps) a stand-in, from :data:`UNREAD` -- one field's reason never
      explains another's null.  One reason a field: for wraps, of the walk's several, the first met other than
      ``caller unresolved``, which only stands alone (loggerbuild.kept_reason, R855)."""

    key: SiteKey
    kind: str
    name: Optional[E.Expr]
    prefix: Optional[E.Template]
    wraps: tuple[SiteKey, ...] = ()
    unread: tuple[tuple[str, str], ...] = ()
    suffix: Optional[E.Template] = NO_SUFFIX
    #: The record premises its reading rests on (core.census keys; M1 step 5a): module-stores-seen where its wraps were
    #: read through a module global.  Written only where some.
    premises: tuple[str, ...] = ()
    #: M1b, on a base maker's record of a build that ran the logger-handlers census: the *handlers* its hits add, the
    #: *levels* the code may set on the logger or on one above it in the registry, and those it may set on its own
    #: handler (*own_levels*), each written where some.  The deployment's level is no record's: every PandaLogger chain
    #: has it (the table facts).
    handlers: tuple[HandlerEntry, ...] = ()
    levels: tuple[str, ...] = ()
    own_levels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"not a logger kind: {self.kind!r}")
        said = dict(self.unread)
        if len(said) != len(self.unread) or any(reason not in UNREAD.get(field, ()) for field, reason in said.items()):
            raise ValueError(f"unread is one reason per field, each of UNREAD: {self.unread!r}")
        if (self.name is None) != ("name" in said) or (self.prefix is None) != ("prefix" in said):
            raise ValueError("a null name or prefix has its reason, a known one none")
        if self.prefix is not None and (self.prefix.style != "concat" or self.prefix.prefix):
            raise ValueError("a Logger's prefix is a concat Template of parts only")
        if self.suffix is not None and (self.suffix.style != "concat" or self.suffix.prefix or self.suffix.suffix):
            raise ValueError("a Logger's suffix is a concat Template of parts only")
        if (self.suffix is None) != (said.get("suffix") == SUFFIX_NOT_ONE):
            raise ValueError("a null suffix is 'not one form', and only it")
        if said.get("suffix") in SUFFIX_MAYBE and (self.suffix is None or not self.suffix.parts):
            raise ValueError("a suffix written on some runs only holds what is written")
        if len(set(self.wraps)) != len(self.wraps):
            raise ValueError("a Logger wraps each logger once")
        if not all(isinstance(one, str) for one in self.premises) or not set(self.premises) <= set(
                census.PREMISE_KEYS) or len(set(self.premises)) != len(self.premises):  # fmt: skip
            raise ValueError(f"a Logger's premises are census premise keys, each once: {self.premises!r}")
        for held in (self.levels, self.own_levels):
            if list(held) != [one for one in LEVEL_NAMES if one in held]:
                raise ValueError(f"a Logger's levels are {LEVEL_NAMES}, each once, in order: {held!r}")
        if (self.handlers or self.levels or self.own_levels) and self.kind not in REGISTRY_PREFIX:
            raise ValueError("handlers and levels are a base maker's")
        object.__setattr__(self, "unread", tuple(sorted(said.items())))  # one order, so equal records compare equal

    def why(self, field: str) -> Optional[str]:
        """The reason *field* is null (or wraps a stand-in), None where it is not."""
        return dict(self.unread).get(field)

    def suffixes(self) -> Optional[tuple[tuple[Union[E.Literal, E.Hole], ...], ...]]:
        """The suffixes a print through this logger may end with (core.prints.filled reads it): one, or none and the
        one written on some runs, or None where no one form is known."""
        if self.suffix is None:
            return None
        if self.why("suffix") in SUFFIX_MAYBE:
            return ((), self.suffix.parts)
        return (self.suffix.parts,)


def logger_json(logger: Logger) -> dict[str, Any]:
    """*logger* as the dump's ``loggers`` holds it: keys and Exprs in their JSON forms (spec 2.2, 7.2.1), ``unread`` an
    object from field to reason."""
    return {
        "key": K.to_json(logger.key),
        "kind": logger.kind,
        "name": None if logger.name is None else E.to_json(logger.name),
        "prefix": None if logger.prefix is None else E.to_json(logger.prefix),
        "wraps": [K.to_json(one) for one in logger.wraps],
        "unread": dict(logger.unread),
        **({} if logger.suffix is not None and not logger.suffix.parts else
           {"suffix": None if logger.suffix is None else E.to_json(logger.suffix)}),
        **({"premises": list(logger.premises)} if logger.premises else {}),
        **({"handlers": [handler_entry_json(one) for one in logger.handlers]} if logger.handlers else {}),
        **({"levels": list(logger.levels)} if logger.levels else {}),
        **({"own_levels": list(logger.own_levels)} if logger.own_levels else {}),
    }


def logger_from_json(value: Any) -> Logger:
    """The Logger *value* writes (the inverse of :func:`logger_json`).  Raises ValueError (KeyFormError,
    ExprFormError) on a form it does not write: a dump the reader refuses is not read on."""
    if not isinstance(value, dict) or not _FIELDS <= set(value) <= _FIELDS | _OPTIONAL:
        raise ValueError(f"not a Logger's fields: {sorted(value) if isinstance(value, dict) else type(value).__name__}")
    if not isinstance(value["kind"], str) or not isinstance(value["wraps"], list):
        raise ValueError("a Logger's kind is a string and its wraps a list")
    unread = value["unread"]
    if not isinstance(unread, dict) or not all(isinstance(one, str) for one in [*unread, *unread.values()]):
        raise ValueError("a Logger's unread is an object of strings")
    key = K.from_json(value["key"], "SiteKey")
    wraps: list[SiteKey] = []
    for one in value["wraps"]:
        wrapped = K.from_json(one, "SiteKey")
        assert isinstance(wrapped, SiteKey)  # from_json reads the kind it is asked for, or raises
        wraps.append(wrapped)
    prefix = None if value["prefix"] is None else E.from_json(value["prefix"])
    if prefix is not None and not isinstance(prefix, E.Template):
        raise ValueError("a Logger's prefix is a Template")
    assert isinstance(key, SiteKey)
    name = None if value["name"] is None else E.from_json(value["name"])
    suffix: Optional[E.Template] = NO_SUFFIX
    if "suffix" in value:
        read = None if value["suffix"] is None else E.from_json(value["suffix"])
        if read is not None and (not isinstance(read, E.Template) or not read.parts):
            raise ValueError("a Logger's suffix is a Template with parts, written only where it has them, or null")
        suffix = read
    premises = value.get("premises", [])
    if not isinstance(premises, list) or not premises and "premises" in value:
        raise ValueError("a Logger's premises are a list, written only where some")
    handlers = value.get("handlers", [])
    if not isinstance(handlers, list) or not handlers and "handlers" in value:
        raise ValueError("a Logger's handlers are a list, written only where some")
    return Logger(key, value["kind"], name, prefix, tuple(wraps), tuple(unread.items()), suffix, tuple(premises),
                  tuple(handler_entry_from_json(one) for one in handlers), tuple(value.get("levels", ())),
                  tuple(value.get("own_levels", ())))


#: How many wrappers deep :func:`logger_names` reads a chain (today's ``_WRAP_DEPTH``); past it, unknown.
NAMES_DEPTH = 3

#: The premises a name set may rest on, as closed record keys (the reader renders them; :data:`PREMISE_TEXTS`):
#: a ``__name__`` maker's (R496 / R497), and each table wrapper's two facts the union uses.
PREMISE_MODULE_NAME = census.MODULE_NAME
_TABLE_WRAPPERS = census.TABLE_WRAPPERS
PREMISE_TEXTS: dict[str, str] = {
    PREMISE_MODULE_NAME: census.PREMISE_TEXTS[census.MODULE_NAME],  # one text per key: the stamp's (R543)
    **{key: census.PREMISE_TEXTS[key] for kind in _TABLE_WRAPPERS
       for key in (f"{kind}:wrapped-name", f"{kind}:none-prints-nothing")},  # one text per key: the stamp's
    census.PANDALOGGER_LOGGER_NAMES: census.PREMISE_TEXTS[census.PANDALOGGER_LOGGER_NAMES],  # line_names' (v0.45.15)
}  # fmt: skip
PREMISE_KEYS = tuple(PREMISE_TEXTS)
#: The name a line carries for each naming maker kind's logger (v0.45.15, R1164 - R1166): PandaLogger.getLogger(name)
#: makes panda.log.<name> (PandaLogger.py:274, :61 in 0.1.13), setup_logger is getLogger (logger_utils.py:21-31); the
#: standard library's logger carries its name as given.  Another naming kind: unknown.
LINE_PREFIXES = {"getLogger": "panda.log.", "setup_logger": "panda.log.", KIND_STDLIB: ""}
#: The standard library's names its loggers' lines carry otherwise (R1188 1): getLogger("") and getLogger("root") are
#: the root logger, whose lines carry "root" (logging.getLogger("").name, CPython 3.11).  getLogger() with no argument
#: is recorded with no name ("no name argument"): None.
STDLIB_LINE_NAMES = {"": "root"}
_MODULE_NAMES = ("__main__", "__mp_main__")


class Names(NamedTuple):
    """What :func:`logger_names` answers: the names, and the premises (:data:`PREMISE_KEYS`) the set rests on -- a
    reader that drops a line by the names names them on the drop (R496)."""

    names: frozenset[str]
    premises: tuple[str, ...]


def logger_names(key: SiteKey, loggers: Mapping[SiteKey, Logger], depth: int = NAMES_DEPTH) -> Optional[Names]:
    """The names the lines of the Logger at *key* may carry, with the premises the set rests on (the auditor's R485,
    R496 / R497; spec 11.3), the one view of them -- no reader derives a wrapper's names itself.

    - A maker that names its logger with a constant gives that name.  One that reads ``__name__`` gives the name
      Point reads with ``__name__`` its import name, ``__main__`` and ``__mp_main__`` (R464's split and subscript),
      on :data:`PREMISE_MODULE_NAME`; a maker in a file loaded under another name (a WSGI script) has no name.
    - A wrapper gives the union over its whole ``wraps``, through wrappers of wrappers (a wrapper's lines carry the
      names of the loggers it wraps), on its table maker's facts (an in-corpus maker's body is read: none; an inner
      LogWrapper's are LogWrapper's).
    - None -- unknown, which filters nothing -- where anywhere in the chain a name is null (any reason) or not read to
      strs, a ``wraps`` is a stand-in, a wrapper's maker may print through a default logger when handed None
      (:attr:`MakerFacts.falls_back`: not False, or an in-corpus maker whose body was not read: a path of the walk
      that ended at None would then print, R487), a key has no Logger, the chain comes back to a Logger it is reading
      (a cycle), or it is deeper than *depth* wrappers.  A wrapper whose complete ``wraps`` is empty gives the empty
      set: every path ended at None, and its maker prints nothing then."""
    premises: set[str] = set()
    names = _names(key, loggers, depth, frozenset(), premises)
    return None if names is None else Names(names, tuple(sorted(premises)))


def line_names_of_logger(key: SiteKey, loggers: Mapping[SiteKey, Logger],
                         depth: int = NAMES_DEPTH) -> Optional[Names]:  # fmt: skip
    """The names the lines of the Logger at *key* carry in a log file -- what a line's cut name holds (v0.45.15,
    R1164 - R1166): :func:`logger_names`' walk, each naming maker's names as its lines carry them
    (:data:`LINE_PREFIXES`: getLogger / setup_logger "panda.log." + the name, a standard-library logger the name as
    given, "" as "root"), on the premise pandalogger-logger-names where a PandaLogger maker is read.  None where
    logger_names is None (setup_logger with no name among them) or a naming maker's kind has no line form here."""
    premises: set[str] = set()
    names = _names(key, loggers, depth, frozenset(), premises, lines=True)
    return None if names is None else Names(names, tuple(sorted(premises)))


def line_names(print_key: core_prints.PrintKey, loggers: Mapping[SiteKey, Logger],
               depth: int = NAMES_DEPTH) -> Optional[Names]:  # fmt: skip
    """The names a print's lines carry (v0.45.15, the querier's per-print ask, R1166 1): its Logger's
    :func:`line_names_of_logger` where the print's logger is a Logger key; None for a parameter's logger (the reader
    fills it per caller, then asks line_names_of_logger of that caller's Logger) and for an unknown one.  No print
    sits at a LogWrapper.sendMsg call today (its PrintSite is a later item, R1179)."""
    logger = print_key.logger
    return line_names_of_logger(logger, loggers, depth) if isinstance(logger, SiteKey) else None


def logger_premises(key: SiteKey, loggers: Mapping[SiteKey, Logger],
                    depth: int = NAMES_DEPTH) -> Optional[tuple[str, ...]]:  # fmt: skip
    """The record premises (core.census keys) of every Logger record the chain from *key* reads, from the dump's
    records alone (spec 11.3 v0.45.20; the querier's 3.15.87, the auditor's R1377 / R1379) -- what a print's binding
    rests on beside its PrintSite's own, a parameter print's per caller: the record at *key*; where its lines carry
    the names of what it wraps (``unread["name"]`` "through wraps") and its ``wraps`` is complete (no reason for it),
    each Logger it wraps, through wrappers of wrappers, each record once, to *depth* wrappers -- the chain
    logfiles' log_files_of reads, and :func:`logger_names` where its names are complete (it also stops at a wrapper
    whose maker may fall back to a default logger, R1394).  Breadth first, so a record two paths reach is read by the
    shorter, with the most depth left.  A stand-in ``wraps``, a record naming its logger itself or null for another
    reason, a key with no record past the first, a record read already (a cycle) or the depth ends its branch with
    what was read.  None where *key* has no record; else each key once: those census.PREMISE_KEYS lists, in its
    order, then any other a record holds, in the order read -- none today, a Logger record refuses one, but the order
    never drops a key (R1385 2: a silent drop is fail-open on the binding); ``()`` where no record names one."""
    if key not in loggers:
        return None
    found: dict[str, None] = {}  # every key, in the order read
    read: set[SiteKey] = set()
    pending = deque([(key, depth)])
    while pending:
        one, left = pending.popleft()
        logger = loggers.get(one)
        if logger is None or one in read:
            continue
        read.add(one)
        found.update(dict.fromkeys(logger.premises))
        if logger.why("name") == "through wraps" and logger.why("wraps") is None and left > 0:
            pending.extend((wrapped, left - 1) for wrapped in logger.wraps)
    listed = tuple(one for one in census.PREMISE_KEYS if one in found)
    return (*listed, *(one for one in found if one not in listed))


def _names(key: SiteKey, loggers: Mapping[SiteKey, Logger], depth: int, reading: frozenset,
           premises: set[str], lines: bool = False) -> Optional[frozenset[str]]:  # fmt: skip
    logger = loggers.get(key)
    if logger is None or key in reading:
        return None
    if logger.name is not None:
        named = _named(logger, premises)
        if named is None or not lines:
            return named
        prefix = LINE_PREFIXES.get(logger.kind)
        if prefix is None:
            return None  # a naming kind whose lines' names are not read here: unknown
        if prefix:
            premises.add(census.PANDALOGGER_LOGGER_NAMES)
            return frozenset(prefix + one for one in named)
        return frozenset(STDLIB_LINE_NAMES.get(one, one) for one in named)
    if logger.why("name") != "through wraps" or logger.why("wraps") is not None or depth <= 0:
        return None
    if not _prints_nothing_on_none(logger):
        return None
    table = logger.kind if logger.kind in _TABLE_WRAPPERS else ("LogWrapper" if logger.kind == "create_tagged_logger"
                                                               else None)  # fmt: skip
    if table is not None:
        premises.update((f"{table}:wrapped-name", f"{table}:none-prints-nothing"))
    found: set[str] = set()
    for wrapped in logger.wraps:
        names = _names(wrapped, loggers, depth - 1, reading | {key}, premises, lines)
        if names is None:
            return None
        found |= names
    return frozenset(found)


def registry_names(key: SiteKey, loggers: Mapping[SiteKey, Logger]) -> Optional[frozenset[tuple[str, Optional[str]]]]:
    """A base maker's names in the logging registry (step 5b-2; R637 1): each of its :func:`logger_names` with its
    kind's prefix (:data:`REGISTRY_PREFIX`), paired with the module whose ``__name__`` gave it where it came from the
    ``__main__`` / ``__mp_main__`` reading -- one module per process runs as each, so such a name is another maker's
    only in the same module (the same-module rule, R640 Q1) -- else None.  None where the names are not read or the
    Logger is no base maker."""
    logger = loggers.get(key)
    if logger is None or logger.kind not in REGISTRY_PREFIX:
        return None
    names = logger_names(key, loggers)
    if names is None:
        return None
    prefix = REGISTRY_PREFIX[logger.kind]
    alternatives: set[str] = set()
    named = logger.name
    if named is not None and _reads_module_name(named):
        for candidate in _MODULE_NAMES:
            value = evaluate(_with_module_name(named, candidate), Env()).value
            if isinstance(value, str):
                alternatives.add(value)
    module = key.span.module.path
    return frozenset((prefix + one, module if one in alternatives else None) for one in names.names)


def _named(logger: Logger, premises: set[str]) -> Optional[frozenset[str]]:
    """A naming maker's names: its constant, or its ``__name__`` expression read per module name."""
    named = logger.name
    assert named is not None
    if isinstance(named, E.Constant) and isinstance(named.value, str):
        return frozenset((named.value,))
    if not _reads_module_name(named):
        return None
    found: set[str] = set()
    for candidate in (import_name(logger.key.span.module), *_MODULE_NAMES):
        value = evaluate(_with_module_name(named, candidate), Env()).value
        if not isinstance(value, str):
            return None  # read to no str (a form Point declines, another name): unknown
        found.add(value)
    premises.add(PREMISE_MODULE_NAME)
    return frozenset(found)


def import_name(module: Module) -> str:
    """The name a corpus file is imported by: ``pandajedi/jediorder/JobGenerator.py`` is
    ``pandajedi.jediorder.JobGenerator``, a package's ``__init__.py`` the package."""
    path = module.path[: -len(".py")] if module.path.endswith(".py") else module.path
    return path[: -len("/__init__")].replace("/", ".") if path.endswith("/__init__") else path.replace("/", ".")


def _reads_module_name(x: object) -> bool:
    if isinstance(x, E.Name):
        return x.id == "__name__" and not x.bindings
    return any(_reads_module_name(one) for one in _children(x))


def _with_module_name(x: E.Expr, name: str) -> E.Expr:
    """*x* with every unbound ``__name__`` read as the constant *name* (a reader-built Expr, for Point)."""
    if isinstance(x, E.Name):
        return E.Constant(name, "str", x.span) if x.id == "__name__" and not x.bindings else x
    changes: dict[str, Any] = {}
    for field_name in getattr(x, "__slots__", ()):
        value = getattr(x, field_name)
        if isinstance(value, tuple):
            changes[field_name] = tuple(_swap(one, name) for one in value)
        elif isinstance(value, (*E.NODES, E.Keyword)):
            changes[field_name] = _swap(value, name)
    held: Any = x
    return replace(held, **changes) if changes else x


def _swap(value: object, name: str) -> object:
    if isinstance(value, E.Keyword):
        return E.Keyword(value.arg, _with_module_name(value.value, name))
    return _with_module_name(value, name) if isinstance(value, E.NODES) else value  # type: ignore[arg-type]


def _children(x: object) -> list[object]:
    found: list[object] = []
    for field_name in getattr(x, "__slots__", ()):
        value = getattr(x, field_name)
        for one in value if isinstance(value, tuple) else (value,):
            if isinstance(one, E.Keyword):
                found.append(one.value)
            elif isinstance(one, E.NODES):
                found.append(one)
    return found


def by_key(loggers: Iterable[Logger]) -> dict[SiteKey, Logger]:
    """The Loggers by their keys, as :func:`logger_names` reads them (a dump's ``loggers`` read back)."""
    return {one.key: one for one in loggers}


def _prints_nothing_on_none(logger: Logger) -> bool:
    """Whether the wrapper *logger*'s maker prints nothing when handed None as its logger: a table maker's fact; for an
    in-corpus maker, its body read (a body not read, its prefix null for it, is unknown: fails closed)."""
    facts = MAKERS.get(logger.kind)
    if facts is None:
        return False
    if facts.falls_back is None:
        return logger.why("prefix") != "maker body not read"
    return facts.falls_back is False


# --- the line form of PandaLogger's files (spec v0.44 N6, built at v0.45.13; design_lineform d3, R1117 / R1118) ---

#: PandaLogger.py's one Formatter, on its two file handlers: panda.log's, on "panda.mon", and getLogger's
#: panda-<x>.log, on ``panda.log.<x>`` (lines 211, 241, 327; 30, 39, 121 in 0.1.13, whose HTTP handlers are gone).  No
#: datefmt: the time is logging's default form.
#: A table fact read from PandaLogger.py, pinned with the file rule's blob (censusbuild.FACT_SOURCES): premise
#: pandalogger-line-form.
PANDALOGGER_FORMAT = "%(asctime)s %(name)-12s: %(levelname)-8s %(message)s"
PANDALOGGER_TIME_FORM = "%Y-%m-%d %H:%M:%S,%03d"
#: The file names PandaLogger writes: getLogger's panda-<x>.log and panda.mon's panda.log.  The name does not fix the
#: writing logger: OraDBProxy moves panda-DBProxyFiltered.log's handler onto ``panda.log.DBProxy`` (R1117 1).
PANDALOGGER_FILE = re.compile(r"panda-.+\.log|panda\.log")


def pandalogger_form(standard_levels: bool) -> core_texts.LineForm:
    """The line form of PandaLogger's files; its level hole closed on logging's names where *standard_levels*
    (premise standard-level-names holds), else open."""
    template = core_prints.formatter_template(PANDALOGGER_FORMAT)
    assert template is not None  # a constant Python's parser takes
    return core_texts.LineForm(template, PANDALOGGER_TIME_FORM, core_texts.LOG_LEVELS if standard_levels else None)


def opened_sites(loggers: Iterable["Logger"]) -> tuple[dict[str, list[str]], int]:
    """The sites of the makers that open a PandaLogger file, by the file a constant name opens (``panda-<name>.log``),
    and how many name it by no constant (R1117 3): getLogger adds a FileHandler on every call, so a name made at two
    sites in one process writes each record twice.  Counted for the build log, never applied."""
    by_file: dict[str, list[str]] = {}
    unnamed = 0
    for one in loggers:
        facts = MAKERS.get(one.kind)
        if facts is None or not facts.opens:
            continue
        if isinstance(one.name, E.Constant) and isinstance(one.name.value, str):
            span = one.key.span
            by_file.setdefault(f"panda-{one.name.value}.log", []).append(f"{span.module.path}:{span.line}")
        else:
            unnamed += 1
    return {file: sorted(sites) for file, sites in sorted(by_file.items())}, unnamed
