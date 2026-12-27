"""Which loggers a print may write through, read forward from where each logger comes (M1c; design_forward d2, the
auditor's R1770 - R1772, the querier's gap 1).

The walk backward from a print (panda.loggerbuild) ends where a caller may be unseen, and a constructor's always may
(R844), so it knows no logger for the database layer's prints.  Here every logger is followed from its **source**
(core.forward), and a print's names are those of the sources that reach it and of every source that is **lost**: a lost
logger may be at any print.

- **The sources are a closed list** (:func:`sources`): the registry's makers, told by what their names are bound to --
  logging.getLogger, pandacommon's getLoggerWrapper and setup_logger, a PandaLogger object's getLogger and
  getHttpLogger --, in the corpus and in the files it walks past.  A wrapper (LogWrapper, MsgWrapper, make_logger, an
  adapter) is the logger it is handed.  Any other expression that gives a logger is **unlisted**: one the list of forms
  names (getChild, logging.Logger(..), ...), and one mypy types as a logger or a wrapper that no source reaches.  One
  unlisted source leaves every list open.
- The files the table facts describe are not read here: what they do is the facts' to say.
"""

from __future__ import annotations

import ast
import collections
import concurrent.futures
import logging
import queue
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Optional

from bamboo.codemap.core import census as C
from bamboo.codemap.core import forward as F
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.keys import (
    Corpus,
    DefKey,
    KeyFormError,
    Module,
    OutsideType,
    SiteKey,
    Span,
    from_json,
    to_json,
)
from bamboo.codemap.panda import loggers as L
from bamboo.codemap.panda.loggerheld import Held

_PANDALOGGER = "pandacommon.pandalogger.PandaLogger.PandaLogger"
#: The registry's makers called as functions, by their whole names, each with what it puts before the name.
_FUNCTIONS = {"logging.getLogger": "", "pandacommon.pandalogger.PandaLogger.getLoggerWrapper": "",
              "pandacommon.pandalogger.logger_utils.setup_logger": "panda.log."}  # fmt: skip
_METHODS = {"getLogger": "panda.log.", "getHttpLogger": "panda.mon."}
_NAME_ARGUMENTS = ("name", "log_name", "logger_name")
#: What gives a logger otherwise: no source of the list.
_UNLISTED = frozenset({"logging.Logger", "logging.RootLogger", "logging.getLoggerClass", "logging.Manager"})
#: The wrappers, by the last part of their name, and the keywords the logger is handed by.
_WRAPPERS = frozenset({"LogWrapper", "MsgWrapper", "make_logger", "LoggerAdapter"})
_LOGGER_ARGUMENTS = ("log", "tmp_log", "logger")
PRINTS = frozenset({"debug", "info", "warning", "warn", "error", "critical", "exception", "log", "fatal"})
#: The attributes and methods of a Logger and of LogWrapper that hand nothing on (the wrapper's by its body, a table
#: fact: LogWrapper.py): what they set is panda.handlerbuild's.
_QUIET = frozenset({"name", "level", "handlers", "filters", "propagate", "disabled", "setLevel", "addHandler",
                    "removeHandler", "addFilter", "removeFilter", "isEnabledFor", "getEffectiveLevel", "hasHandlers",
                    "prefix", "msg_buffer", "line_limit", "mon_token", "see_mem", "hook",
                    "getMemoryUsage"})  # fmt: skip
#: The wrappers' own methods beside the prints: MsgWrapper's are read in the corpus, LogWrapper's hand nothing on.
_METHODS_OF_ITS_OWN = frozenset({"keepMsg", "dumpToString", "sendMsg", "uploadLog"})
_GIVES_ANOTHER = frozenset({"parent", "root", "manager", "getChild"})
#: Every attribute a Logger, an adapter or a wrapper has: another one read off it raises, and gives nothing on.
_HELD = frozenset({*dir(logging.Logger), *dir(logging.LoggerAdapter), *_QUIET, *_METHODS_OF_ITS_OWN, *_GIVES_ANOTHER,
                   *PRINTS, "logger", "extra"})  # fmt: skip
#: Every attribute of what may hold one: read off the value that stands for both, it is the holder's.
_CONTAINERS = frozenset(name for one in (dict, list, set, frozenset, tuple, collections.deque, collections.Counter,
                                         collections.OrderedDict, queue.Queue, concurrent.futures.Future)
                        for name in dir(one)) | F.TAKES | F.PUTS | F.QUIET  # fmt: skip
_LOGGER_CLASSES = frozenset({"logging.Logger", "logging.RootLogger", "logging.LoggerAdapter"})


@dataclass(frozen=True)
class Source:
    """An expression a logger comes from: where, and the registry names it may have; *names* None where they are not
    read, *prefix* what every one begins with then."""

    site: SiteKey
    names: Optional[tuple[str, ...]]
    prefix: str = ""


@dataclass(frozen=True)
class Reach:
    """Where the logger of *source* goes: the *prints* it reaches, and the steps that lose it."""

    source: Source
    prints: tuple[SiteKey, ...]
    lost: tuple[F.Lost, ...]


@dataclass(frozen=True)
class Reading:
    """The reading over one build: every source's reach; the prints a value from outside the files, or one whose way
    back is not read, may come to (*opened*), each with where that way ends; and the calls that spread what they hand to
    a def such a way comes to (*spreading*), which is not read: None where the record does not name them (0.45.36)."""

    reaches: tuple[Reach, ...]
    opened: tuple[tuple[SiteKey, F.Lost], ...] = ()
    spreading: Optional[tuple[SiteKey, ...]] = ()


@dataclass(frozen=True)
class LoggerNames:
    """The registry names a print's logger may have (:class:`LoggerReach`): *names*, every one, None where the list is
    not whole -- never an empty list for not known -- and the *premises* that rests on, as (key, verdict) pairs."""

    names: Optional[tuple[str, ...]]
    may: tuple[Source, ...]
    whole: bool
    premises: tuple[tuple[str, str], ...] = ()

    @classmethod
    def of_names(cls, names: tuple[str, ...], premises: tuple[tuple[str, str], ...]) -> LoggerNames:
        """The answer of a reading that gives the names themselves, whole."""
        nowhere = SiteKey(Span(Module(Corpus("", ""), ""), 1, 0, 1, 0), "call")
        return cls(names, (Source(nowhere, names),), True, premises)

    def surely_not(self, name: str) -> bool:
        """Whether no logger of the registry name *name* comes to the print: no source that may have it reaches the
        print or is lost.  It can hold while *names* is None."""
        return self.whole and not any(name in one.names if one.names is not None else name.startswith(one.prefix)
                                      for one in self.may)  # fmt: skip


class LoggerReach:
    """The reading, asked by print site."""

    def __init__(self, reading: Reading, held: Iterable[Held] = ()) -> None:
        self.reading = reading
        #: the store a print's logger is kept by on its method's own object, by the print
        self.held = {site: one for one in held for site in one.prints}
        self._lost = tuple(one.source for one in reading.reaches if one.lost)
        self._opened = frozenset(site for site, _end in reading.opened)
        self._at: dict[SiteKey, list[Source]] = {}
        for one in reading.reaches:
            for site in one.prints:
                self._at.setdefault(site, []).append(one.source)

    def of(self, site: SiteKey) -> LoggerNames:
        may = tuple(dict.fromkeys((*self._at.get(site, ()), *self._lost)))
        whole = site not in self._opened
        read = whole and bool(may) and all(one.names is not None for one in may)
        names = tuple(sorted({name for one in may for name in one.names or ()})) if read else None
        return LoggerNames(names, may, whole)


def own_rule(files: F.Files) -> F.OwnRule:
    def rule(node: ast.Attribute, call: Optional[ast.Call]) -> Optional[str]:
        if node.attr in PRINTS:
            return F.REPORT if call is not None else F.METHOD
        if node.attr == "logger" and call is None:
            return F.SAME
        if node.attr in _METHODS_OF_ITS_OWN and call is not None:
            return F.BODY
        if node.attr in _GIVES_ANOTHER:
            return f"gives another logger: .{node.attr}"
        if node.attr in _QUIET or (node.attr not in _HELD and node.attr not in _CONTAINERS) or call is None:
            return F.END  # an attribute of the wrapper's own: one the logger is stored in is followed as an attribute
        return None

    return rule


def wrap_rule(files: F.Files) -> F.WrapRule:
    def rule(call: ast.Call, node: ast.AST) -> bool:
        whole = {one.rsplit(".", 1)[-1] for one in files.whole_names(call.func)}
        if isinstance(call.func, ast.Name):
            whole.add(call.func.id)  # the wrapper's own module
        first = bool(call.args) and call.args[0] is node
        return bool(whole & _WRAPPERS) and (first or any(
            one.arg in _LOGGER_ARGUMENTS and one.value is node for one in call.keywords))  # fmt: skip

    return rule


def sources(files: F.Files, follower: F.Follower, loggers: Mapping[SiteKey, L.Logger],
            skip: Iterable[str]) -> list[tuple[ast.expr, Source]]:  # fmt: skip
    """The expressions a logger comes from, each a :class:`Source`: the makers of the list, by their names; and what
    gives one otherwise, a form that does (getChild, logging.Logger(..)) or a value from outside the files that mypy
    types as a logger, whose names may be any."""
    found: list[tuple[ast.expr, Source]] = []
    skipped = set(skip)
    for call in files.calls:
        module = files.module_of(call)
        if module.path in skipped:
            continue
        whole = files.whole_names(call.func)
        prefix = next((_FUNCTIONS[one] for one in sorted(whole) if one in _FUNCTIONS), None)
        method = call.func.attr if isinstance(call.func, ast.Attribute) else ""
        if prefix is None and method in _METHODS and isinstance(call.func, ast.Attribute):
            prefix = _METHODS[method] if _pandalogger(files, follower, call.func.value) else None
        site = SiteKey(span_of(module, call), "call")
        if prefix is not None:
            found.append((call, Source(site, *_names(call, prefix, site, module, loggers))))
        elif method in (*_METHODS, "getChild") or whole & _UNLISTED or any(
                one.rsplit(".", 1)[-1] in ("setup_logger", "getLoggerWrapper") for one in whole):  # fmt: skip
            found.append((call, Source(site, None)))
        elif follower.outside_class(call.func) and _typed(follower, call) and not _wraps(follower, call):
            found.append((call, Source(site, None)))
    for name in files.attributes.values():
        for read in name:
            module = files.module_of(read)
            if module.path in skipped or module in files.past or not _typed(follower, read):
                continue
            on = follower.classes(read.value)
            if follower.outside_class(read) or (on is not None and all(isinstance(one, OutsideType) and not (
                    follower.typed.any_class(one) or logs(one)) for one in on)):  # fmt: skip
                found.append((read, Source(SiteKey(span_of(module, read), "attribute"), None)))
    return found


def _typed(follower: F.Follower, node: ast.expr) -> bool:
    """Whether mypy types the value at *node* as a logger or a wrapper of one, and as nothing else."""
    got = [one for one in follower.classes(node) or () if getattr(one, "fqname", "") not in F.LEAVES]
    return bool(got) and all(logs(one) for one in got)


def _wraps(follower: F.Follower, call: ast.Call) -> bool:
    return any(follower.wraps(call, one) for one in (*call.args, *(two.value for two in call.keywords)))


def _pandalogger(files: F.Files, follower: F.Follower, node: ast.expr) -> bool:
    """Whether the value at *node* is a PandaLogger object: by its call, by mypy's class, or by where it comes from."""
    if isinstance(node, ast.Call) and _PANDALOGGER in files.whole_names(node.func):
        return True
    if [getattr(one, "fqname", "") for one in follower.classes(node) or ()] == [_PANDALOGGER]:
        return True
    ends = {f"{one.module.path[:-3].replace('/', '.')}.{one.qualname}" if isinstance(one, DefKey) else ""
            for one in follower.origins(node)}  # fmt: skip
    return ends == {_PANDALOGGER}


def _names(call: ast.Call, prefix: str, site: SiteKey, module: Module,
           loggers: Mapping[SiteKey, L.Logger]) -> tuple[Optional[tuple[str, ...]], str]:  # fmt: skip
    if site in loggers:
        held = L.registry_names(site, loggers)
        return (tuple(sorted({name for name, _scope in held})), prefix) if held is not None else (None, prefix)
    given = call.args[0] if call.args else next(
        (one.value for one in call.keywords if one.arg in _NAME_ARGUMENTS), None)  # fmt: skip
    if given is None and not call.keywords:
        own = module.path.removesuffix(".py").rsplit("/", 1)[-1]  # setup_logger's: the calling module's name
        return ((prefix + own,) if prefix else ("",)), prefix
    if isinstance(given, ast.Constant) and isinstance(given.value, str):
        return (prefix + given.value,), prefix
    return None, prefix


def read(files: F.Files, follower: F.Follower, loggers: Mapping[SiteKey, L.Logger],
         skip: Iterable[str]) -> Reading:  # fmt: skip
    """Each source with where its logger goes; and the prints whose logger's way back comes to a value from outside the
    files, or to one not read.  What a caller nobody sees hands in opens no print: it is a followed logger, and that one
    was followed into the call or is on every list, or the boundary's."""
    found = sources(files, follower, loggers, skip)
    walked = follower.walks([start for start, _source in found])
    reaches = tuple(Reach(source, _sites(files, one), tuple(sorted(one.lost, key=_where)))
                    for (_start, source), one in zip(found, walked, strict=True))  # fmt: skip
    opened: list[tuple[SiteKey, F.Lost]] = []
    skipped = set(skip)
    for call in files.calls:
        module = files.module_of(call)
        if isinstance(call.func, ast.Attribute) and call.func.attr in PRINTS and module not in files.past and (
                module.path not in skipped):  # fmt: skip
            end = follower.end_of(call.func.value, _OPENS)
            if end is not None:
                said = F.Lost(files.module_of(end), getattr(end, "lineno", 0), ast.unparse(end)[:80])
                opened.append((SiteKey(span_of(module, call), "call"), said))
    spreading = [one for one in files.calls if id(one) in follower.spreading]
    return Reading(reaches, tuple(opened), _in_order(files, spreading))


#: The ends of a value's way back that leave a print's list open.
_OPENS = frozenset({F.OUTSIDE, F.LIBRARY, F.UNKNOWN})


def _where(step: F.Lost) -> tuple[str, int, str]:
    return step.module.path, step.line, step.use


def _sites(files: F.Files, followed: F.Followed) -> tuple[SiteKey, ...]:
    return _in_order(files, followed.uses)


def _in_order(files: F.Files, calls: Iterable[ast.AST]) -> tuple[SiteKey, ...]:
    sites = {SiteKey(span_of(files.module_of(one), one), "call") for one in calls}
    return tuple(sorted(sites, key=lambda one: (one.span.module.path, one.span.line, one.span.col, one.span.end_line,
                                                one.span.end_col)))  # fmt: skip


def logs(one: Any) -> bool:
    """Whether an object of the class *one*, as mypy names it, may be a logger or a wrapper of one."""
    if isinstance(one, OutsideType):
        return one.fqname in _LOGGER_CLASSES or one.fqname.rsplit(".", 1)[-1] in _WRAPPERS
    return isinstance(one, DefKey) and one.qualname in _WRAPPERS


def _said(one: Any) -> str:
    return one.fqname if isinstance(one, OutsideType) else str(one.qualname)


# --- the record ---

#: The keys-schema versions whose fragments carry the reading.
LOGGER_REACH_KEYS = ("0.45.36", "0.45.37", "0.45.38", "0.45.39", "0.45.41", "0.45.42", "0.45.43", "0.45.45",
                     "0.45.46", "0.45.47", "0.45.48", "0.45.49", "0.45.50", "0.45.51", "0.45.52", "0.45.53", "0.45.54", "0.45.55", "0.45.56", "0.45.57")  # fmt: skip
#: What the census counts: a source whose logger is followed whole, one that is lost; of both, those that are of no
#: listed form, whose names may be any (unlisted).
FORMS = ("followed", "lost", "unlisted")


class LoggerReachMissing(LookupError):
    """The fragment's keys schema carries no forward reading of the loggers (an older or unstamped dump)."""


class ReadingsDisagree(ValueError):
    """The two readings give one print's logger different names."""


def names_read(backward: Any, site: SiteKey) -> Optional[frozenset[str]]:
    """The names the walk *backward* (a panda.logfiles.LogFilesReader) reads whole at *site*; None where it does not."""
    found = backward.of(site)
    if found is None or found.how != "followed" or not all(one.names for one in found.files):
        return None
    return frozenset(name for one in found.files for name in one.names)


def asked_here(backward: Any) -> Callable[[SiteKey], bool]:
    """Whether a call is a PrintSite's that the walk *backward* does not read whole: of one it does, its own answer
    stands; of a call that is no print's record (``parser.error(..)``), nobody asks."""
    prints = frozenset(backward.sites())
    return lambda site: site in prints and names_read(backward, site) is None


def refuse_disagreement(reading: Reading, backward: Any) -> None:
    """Refuse the build where a name the walk backward reads at a print it reads whole is not among those that may come
    there by this one (design_forward d2 7): one of the two is wrong, and nothing says which."""
    reach = LoggerReach(reading)
    wrong = []
    for site in backward.sites():
        names = names_read(backward, site)
        if names is not None and any(reach.of(site).surely_not(one) for one in names):
            wrong.append((site.span.module.path, site.span.line, sorted(names)))
    if wrong:
        raise ReadingsDisagree(f"{len(wrong)} print(s) whose logger's names the readings do not share: {wrong[:20]}")


def _step_json(one: F.Lost) -> dict[str, Any]:
    return {"module": one.module.path, "line": one.line, "use": one.use}


def reading_json(reading: Reading, asked: Callable[[SiteKey], bool], held: Iterable[Held] = ()) -> dict[str, Any]:
    """The reading as MapFragment.logger_reach holds it: {sources: [{site, names, prefix, lost, prints}],
    opened: [{site, end}], held: [{attribute, store, prints}], spreading: [site]}; the *prints* and the *opened* ones,
    those a reader asks of here (*asked*, :func:`asked_here`), and every print *held* (panda.loggerheld)."""
    return {
        "sources": [{"site": to_json(one.source.site), "names": list(one.source.names) if one.source.names is not None
                     else None, "prefix": one.source.prefix, "lost": [_step_json(step) for step in one.lost],
                     "prints": [to_json(site) for site in one.prints if asked(site)]} for one in reading.reaches],
        "opened": [{"site": to_json(site), "end": _step_json(end)} for site, end in reading.opened if asked(site)],
        "held": [{"attribute": one.attribute, "store": to_json(one.store),
                  "prints": [to_json(two) for two in one.prints]} for one in held],
        "spreading": [to_json(site) for site in reading.spreading or ()],
    }  # fmt: skip


def of_fragment(fragment: Any) -> LoggerReach:
    """The reading *fragment* carries, a build's or a dump's; raises :class:`LoggerReachMissing` on another keys
    schema's, never an empty one."""
    version = getattr(fragment, "keys_schema", None)
    if version not in LOGGER_REACH_KEYS:
        raise LoggerReachMissing(f"keys schema {version!r} carries no reading of the loggers ({LOGGER_REACH_KEYS})")
    held = fragment.logger_reach
    if set(held) != {"sources", "opened", "held"} | (set() if version == "0.45.36" else {"spreading"}):
        raise KeyFormError(f"logger_reach's parts: {sorted(held)}")
    made = []
    for one in held["sources"]:
        site = _site(one["site"])
        names = tuple(one["names"]) if one["names"] is not None else None
        made.append(Reach(Source(site, names, one["prefix"]), tuple(_site(two) for two in one["prints"]),
                          tuple(_step(two, site) for two in one["lost"])))  # fmt: skip
    through = [Held(one["attribute"], _span(one["store"]), tuple(_site(two) for two in one["prints"]))
               for one in held["held"]]  # fmt: skip
    opened = tuple((_site(one["site"]), _step(one["end"], _site(one["site"]))) for one in held["opened"])
    spreading = tuple(_site(one) for one in held["spreading"]) if "spreading" in held else None
    return LoggerReach(Reading(tuple(made), opened, spreading), through)


def _site(value: Any) -> SiteKey:
    found = from_json(value, "SiteKey")
    assert isinstance(found, SiteKey)
    return found


def _span(value: Any) -> Span:
    found = from_json(value, "Span")
    assert isinstance(found, Span)
    return found


def _step(value: Any, near: SiteKey) -> F.Lost:
    """A step read back: its module by its path, of the corpus the reading is of."""
    return F.Lost(Module(near.span.module.corpus, value["module"]), value["line"], value["use"])


def stamp(reading: Reading) -> C.CensusStamp:
    """The census as the stamp records it; loggers-followed holds: what is lost is on every list it may be on."""
    lost = sum(bool(one.lost) for one in reading.reaches)
    by_form = {"followed": len(reading.reaches) - lost, "lost": lost,
               "unlisted": sum(one.source.names is None and not one.source.prefix
                               for one in reading.reaches)}  # fmt: skip
    return C.CensusStamp(C.LOGGER_SOURCES, C.OVER[C.LOGGER_SOURCES], FORMS, C.BOUNDARIES[C.LOGGER_SOURCES],
                         sum(by_form.values()), by_form=by_form,
                         premises=(C.Verdict(C.LOGGERS_FOLLOWED, C.HOLDS),))  # fmt: skip
