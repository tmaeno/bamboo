"""log_files_of: the files a print site's lines may land in (spec 11.3; M1 step 5a-2-2; design
x13_cx/p228/M1/step5/design_5a.md sections 1-4 and design_5a2.md section 3, as the auditor's R570 / R574 / R589 agreed
them), read on the rebuilt records: PrintSite, Logger, handed_loggers, the stamp's censuses and the templates' stream
redirects.

An answer (:class:`LogFiles`) names each file with how it was found:

- ``followed``: a PandaLogger file a maker names -- ``panda-<name>.log`` for each name the Logger's set holds
  (:func:`~bamboo.codemap.panda.loggers.logger_names`) -- or the file of a handler the code adds to that maker's logger,
  where its level lets the print through; on pandalogger-file-rule, on the census of the handler settings in the code
  (handler-settings-read) and on two facts of the deployment: nothing outside the code sets the logging, and no link in
  the log directory lays one file over another (M1b; before it, all three were the one assumed handlers-read, which a
  dump without that census still names);
- ``stream``: a file a service template sends a process's stdout / stderr to (a ``print`` to a stream), on the
  assumed stream-process -- every template's, until step 5b ties a print to its process;
- ``partly``: a parameter's files from the callers that resolve, where another may not (a null entry, an incomplete
  list: R575 (d));
- ``module``: the file the print's module declares (its first PandaLogger file), for a logger not known -- an
  unknown record, or a Logger whose chain is a stand-in (R589 (2)), with the reason carried;
- an answer with no file is ``unknown``: a stdlib logger's files are its handlers', which 5a does not read.

``partly`` and ``module`` are stand-ins (11.3): no reader narrows an absence on them (R570 4).  A site with several
records takes their union (D1), each file with the weakest how among the records naming it; where some record names
no file, the site is ``partly`` -- the other records' files, with the fileless records' reasons -- and ``unknown``
only where no record names one (the auditor's R595).

**Whether a line lands** (:attr:`LogFile.landing`, M1b) is another question than which files it may: *files* and
*premises* narrow -- a line in no other file --; *landing* is what "the call ran, and through a logger of one of
:attr:`LogFile.names`, so its line is in this file" rests on besides.  None: not known, so no absence stands on the
file.  A print's logger may have one of several names -- a module's own or ``__main__``, a caller's or another's --, and
its line is then in the files of ONE of them: :attr:`LogFiles.surely_in` gives the files by name, for every name or not
at all, and an absence is read from it alone.  What landing never covers, the reader's to show: that every way up to the
print starts in a service log-level-debug speaks for, the window's end, a rotation, what was fetched, two processes
writing one file, a disk that was full.

The premises an answer rests on come with their verdicts (R574): a census key's by :func:`core.census.premise_of`,
an assumed key's ``assumed``.  A census key that does not hold, or has no census recorded, makes the reading resting on
it unknown -- applied here, by the view.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any, Iterable, Optional

from bamboo.codemap.core import census, store
from bamboo.codemap.core import prints as P
from bamboo.codemap.core import texts as core_texts
from bamboo.codemap.core.keys import DefKey, Module, SiteKey, Span
from bamboo.codemap.panda import loggerreach
from bamboo.codemap.panda import loggers as L

FOLLOWED, STREAM, PARTLY, MODULE, UNKNOWN = "followed", "stream", "partly", "module", "unknown"
#: The hows, strongest first: a site's file takes the weakest among the records naming it.
HOWS = (FOLLOWED, STREAM, PARTLY, MODULE, UNKNOWN)
#: The assumed premises (no census decides them in 5a), each with its one text.
HANDLERS_READ = "handlers-read"
STREAM_PROCESS = "stream-process"
#: The deployment's facts on its logging (the output contract's v0.10.10 lists them, each a word of the owner's; M1b):
#: assumed here, as the archive's keys are, and decided where the premise facts hold them.
LOGGING_SET_BY_CODE_ONLY = "logging-set-by-code-only"
LOG_DIR_NO_LINKS = "log-dir-no-links"
LOG_LEVEL_DEBUG = "log-level-debug"
#: The lines' times are UTC: a reader's of the lines, which no answer of the map rests on.
LOG_TIMES_UTC = "log-times-utc"
#: The facts whose status the build takes from the premise-facts input (panda.dispatch.pinned_status).
FACT_KEYS = (LOG_TIMES_UTC, LOG_LEVEL_DEBUG, LOGGING_SET_BY_CODE_ONLY, LOG_DIR_NO_LINKS)
ASSUMED_TEXTS = {
    HANDLERS_READ: "the handlers the map reads are the logger's handlers (step 5b makes it a census)",
    LOGGING_SET_BY_CODE_ONLY: "nothing but the code of PanDA and pandacommon adds a handler or a filter to the logging "
                              "of the processes of panda_httpd.service, panda_daemon.service and panda_jedi.service, "
                              "or changes a level there",
    LOG_DIR_NO_LINKS: "no file or directory under /var/log/panda is a symbolic link, the directory itself included",
    LOG_LEVEL_DEBUG: "log_level in [logger] of panda_common.cfg is absent or DEBUG in every process of "
                     "panda_httpd.service, panda_daemon.service and panda_jedi.service",
    STREAM_PROCESS: "every process that writes to a stream file is one a template or the deployment starts (its "
                    "stdout / stderr are that template's stream files)",
}  # fmt: skip
ASSUMED = "assumed"
#: What the forward reading of the loggers rests on: its own census, and the two its steps read by.
_FORWARD_RESTS = frozenset({census.LOGGERS_FOLLOWED, census.CALLERS_SEEN, census.MODULE_STORES_SEEN})
#: Every premise key an answer may name: the census keys, then the assumed ones.
PREMISE_KEYS = (*census.PREMISE_KEYS, *ASSUMED_TEXTS)
#: Why an answer is module, partly or unknown (closed; the auditor's R590): the walk's reasons a Logger's wraps carry,
#: the reasons its name is not read, a caller's ``no argument``, and the view's own -- a print whose logger is not
#: known (D1's unknown record), a standard-library logger (its handlers, step 5b), a logger opening no PandaLogger
#: file, names not read, a Logger the records do not hold, a parameter with no handed record, callers not every one or
#: every caller handing no logger (R593 1), a print with no stream file, a census premise that does not hold.
REASONS = (*L.UNREAD["wraps"], *(one for one in L.UNREAD["name"] if one != "through wraps"), "no argument",
           "unknown record", "standard-library logger", "no PandaLogger file", "names not read", "logger not held",
           "no handed record", "callers incomplete", "no logger handed", "no stream file",
           "premise not holding", *L.UNREAD["handlers"])  # fmt: skip


@dataclass(frozen=True)
class LogFile:
    """One file an answer names, and how it was found (:data:`HOWS`, never ``unknown``)."""

    file: str
    how: str
    #: The registry names of the loggers whose lines the print writes there, as the lines show them; () where not read,
    #: or not of every record naming the file.
    names: tuple[str, ...] = ()
    #: What the line's being there rests on, once the call ran through a logger of one of *names*, besides the answer's
    #: premises: (key, verdict) pairs.  None: not known -- a dump without the handler settings' census, a print() or a
    #: stream file (a killed process loses a buffered line), a file not followed, the file of a handler the code adds
    #: (whether the add ran before the call is not read), a level that may stand above the print's.  Never () by not
    #: knowing.
    landing: Optional[tuple[tuple[str, str], ...]] = None


@dataclass(frozen=True)
class LogFiles:
    """log_files_of's answer: *files* (none: unknown), the *premises* it rests on as (key, verdict) -- holds for a
    census key, assumed for an assumed one --, and the *reasons* a record's answer is partly, module or unknown.
    *unfiled*: the names of loggers the print may write through that have no file read here (a standard-library
    logger), as their lines show them: a line through one is in none of *files*."""

    files: tuple[LogFile, ...]
    premises: tuple[tuple[str, str], ...]
    reasons: tuple[str, ...] = ()
    unfiled: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if list(self.reasons) != [one for one in REASONS if one in self.reasons]:
            raise ValueError(f"an answer's reasons are {REASONS} keys, each once, in order: {self.reasons}")
        if bool(self.reasons) != (self.how in (PARTLY, MODULE, UNKNOWN)):
            raise ValueError("an answer's reasons are written only and always where its how is partly, module or "
                             "unknown")

    @property
    def how(self) -> str:
        """The answer's weakest how: unknown where it names no file."""
        return max((one.how for one in self.files), key=HOWS.index) if self.files else UNKNOWN

    @property
    def surely_in(self) -> Optional[dict[str, tuple[str, ...]]]:
        """The files the print's line is surely in once the call ran, by the registry name of the logger it went
        through: every name it may have, each with one file at least; None where one name has none (*unfiled*), or not
        every name is read.  Which name it was is the run's: a line not seen is no line only over the files of every
        name, or of the one the run's process gives."""
        names = {two for one in self.files for two in one.names}
        found = {name: tuple(one.file for one in self.files if name in one.names and one.landing is not None)
                 for name in sorted(names)}  # fmt: skip
        whole = not self.unfiled and all(found.values()) and all(one.names for one in self.files)
        return found if found and whole else None


@dataclass(frozen=True)
class LoggerHeld:
    """What logger_held says of a print: the *attribute* of its method's own object its logger is, and the value the
    attribute's one store gives it (*store*).  Two prints with one *store*, in methods run on one object, write through
    one logger."""

    attribute: str
    store: Span
    premises: tuple[tuple[str, str], ...]


@dataclass
class _Answer:
    how: str
    files: frozenset[str] = frozenset()
    premises: set[str] = field(default_factory=set)
    reasons: list[str] = field(default_factory=list)
    names: dict[str, set[str]] = field(default_factory=dict)
    #: the files a line through a logger of their names surely reaches where the deployment's level lets it through
    lands: set[str] = field(default_factory=set)
    #: the names of the loggers with no file
    unfiled: set[str] = field(default_factory=set)


def _without(fragment: Any, part: str) -> Any:
    """*fragment* with *part* empty, its other parts the same objects."""
    held = {name: getattr(fragment, name, None) for name in ("loggers", "print_sites", "handed_loggers", "censuses",
                                                             "stream_redirects", "keys_schema")}  # fmt: skip
    return SimpleNamespace(**held, **{part: None})


def log_files_of(fragment: Any, site: SiteKey) -> Optional[LogFiles]:
    """The files the print at *site* may land in; None where the site holds no PrintSite record."""
    return LogFilesReader(fragment).of(site)


def logger_names_of(fragment: Any, site: SiteKey) -> Optional[loggerreach.LoggerNames]:
    """:meth:`LogFilesReader.logger_names_of` over *fragment*, for one print."""
    return LogFilesReader(fragment).logger_names_of(site)


def logger_held(fragment: Any, site: SiteKey) -> Optional[LoggerHeld]:
    """:meth:`LogFilesReader.logger_held` over *fragment*, for one print."""
    return LogFilesReader(fragment).logger_held(site)


class LogFilesReader:
    """log_files_of over one fragment, its records read once."""

    def __init__(self, fragment: Any) -> None:
        store.require_fragment(fragment, "LogFilesReader")  # R608
        self.fragment = fragment
        self.loggers = L.by_key(L.logger_from_json(one) for one in getattr(fragment, "loggers", None) or [])
        self.records: dict[SiteKey, list[P.PrintSite]] = {}
        for row in getattr(fragment, "print_sites", None) or []:
            one = P.print_site_from_json(row)
            self.records.setdefault(one.key.site, []).append(one)
        self.streams = frozenset(_field(one, "file") for one in getattr(fragment, "stream_redirects", None) or [])
        settings = census.census_of(fragment, census.LOGGER_HANDLERS)
        #: whether the build read the handler settings in the code, and what that census's walks rest on
        self.settled = settings is not None
        self._settings_rest = {str(key) for one in (settings.hits or () if settings is not None else ())
                               for key in one.get("premises", ())}  # fmt: skip
        #: the forward reading of the loggers, None on a dump from before it; and this reader without it
        carried = getattr(fragment, "logger_reach", None)
        self.reach = loggerreach.of_fragment(fragment) if carried else None
        self.backward = self if self.reach is None else LogFilesReader(_without(fragment, "logger_reach"))
        self._verdicts: dict[str, Optional[str]] = {}
        self._declared: dict[str, Optional[_Answer]] = {}
        self._openers: dict[str, list[L.Logger]] = {}
        for logger in sorted(self.loggers.values(), key=lambda one: (one.key.span.module.path, one.key.span.line,
                                                                        one.key.span.col)):  # fmt: skip
            facts = L.MAKERS.get(logger.kind) if logger.kind != L.KIND_STDLIB else None
            if facts is not None and facts.opens:
                self._openers.setdefault(logger.key.span.module.path, []).append(logger)

    def sites(self) -> list[SiteKey]:
        return list(self.records)

    def of(self, site: SiteKey) -> Optional[LogFiles]:
        records = self.records.get(site)
        if not records:
            return None
        found = self._joined([self._checked(self._record(one)) for one in records])
        if found.how in (FOLLOWED, STREAM) or self.reach is None:
            return found
        return self._forward(site, records) or found

    def logger_held(self, site: SiteKey) -> Optional[LoggerHeld]:
        """The attribute of its method's own object the print at *site* writes through, and its one store
        (panda.loggerheld); None where that is not shown, or the dump carries no such reading."""
        held = self.reach.held.get(site) if self.reach is not None else None
        if held is None or self._verdict(census.INSTANCE_STORES_SEEN) != census.HOLDS:
            return None
        return LoggerHeld(held.attribute, held.store, ((census.INSTANCE_STORES_SEEN, census.HOLDS),))

    def logger_names_of(self, site: SiteKey) -> Optional[loggerreach.LoggerNames]:
        """The names the logger of the print at *site* may have: the walk backward's where it reads them whole, else the
        forward reading's; None where the site holds no record, or the dump no such reading and that walk is not
        whole."""
        records = self.records.get(site)
        whole = loggerreach.names_read(self.backward, site) if records else None
        if whole is not None:
            found = self.backward.of(site)
            return loggerreach.LoggerNames.of_names(tuple(sorted(whole)), found.premises if found is not None else ())
        if not records or self.reach is None:
            return None
        said = self.reach.of(site)
        keys = [key for key in census.PREMISE_KEYS if key in _FORWARD_RESTS]
        if any(self._verdict(key) != census.HOLDS for key in keys):
            return replace(said, names=None, whole=False)
        return replace(said, premises=tuple((key, census.HOLDS) for key in keys))

    def _forward(self, site: SiteKey, records: list[P.PrintSite]) -> Optional[LogFiles]:
        """The answer by the forward reading (panda.loggerreach): the files of every logger that may come to the print,
        each as that logger's own print would have them; None where its list is not whole, or a record goes through no
        logger."""
        assert self.reach is not None
        said = self.reach.of(site)
        levels = {one.level for one in records}
        if said.names is None or "print" in levels:
            return None
        answers = []
        for source in said.may:
            for level in sorted(levels):
                answers.append(self._logger(source.site, source.site.span.module, level))
                if source.site not in self.loggers:  # made in a file walked past: named, and no file of it is read
                    answers[-1].unfiled |= set(source.names or ())
        for one in answers:
            one.premises |= {*_FORWARD_RESTS, *(key for record in records for key in record.premises)}
        found = self._joined([self._checked(one) for one in answers])
        return found if found.files else None

    def _joined(self, answers: list[_Answer]) -> LogFiles:
        held = {reason for one in answers for reason in one.reasons}
        reasons = tuple(one for one in REASONS if one in held)
        with_files = [one for one in answers if one.files]
        unfiled = tuple(sorted({name for one in answers for name in one.unfiled}))
        if not with_files:
            return LogFiles((), (), reasons, unfiled)
        floor = PARTLY if len(with_files) != len(answers) else FOLLOWED  # D1: a fileless record makes the rest partly
        hows: dict[str, str] = {}
        for answer in with_files:
            for name in answer.files:
                hows[name] = max(hows.get(name, FOLLOWED), answer.how, floor, key=HOWS.index)
        keys = {key for one in with_files if one.how != MODULE for key in one.premises}
        premises = tuple((key, ASSUMED if key in ASSUMED_TEXTS else census.HOLDS)
                         for key in PREMISE_KEYS if key in keys)  # fmt: skip
        files = tuple(LogFile(name, hows[name], *self._written(name, hows[name], with_files)) for name in sorted(hows))
        weakest = max((one.how for one in files), key=HOWS.index)
        return LogFiles(files, premises, reasons if weakest in (PARTLY, MODULE, UNKNOWN) else (), unfiled)

    @staticmethod
    def _written(name: str, how: str, answers: list[_Answer]) -> tuple[tuple[str, ...], Any]:
        """The logger names writing *name*, and what a line's being there rests on."""
        naming = [one for one in answers if name in one.files]
        read = all(one.names.get(name) for one in naming)
        names = tuple(sorted({two for one in naming for two in one.names.get(name, ())})) if read else ()
        lands = how == FOLLOWED and all(name in one.lands for one in naming)
        return names, ((LOG_LEVEL_DEBUG, ASSUMED),) if lands else None

    # --- one record ---

    def _record(self, record: P.PrintSite) -> _Answer:
        held = record.key.logger
        module = record.key.site.span.module
        if record.level == "print":
            answer = _Answer(STREAM, self.streams, {STREAM_PROCESS}) if self.streams else _Answer(
                UNKNOWN, reasons=["no stream file"])  # fmt: skip
        elif isinstance(held, SiteKey):
            answer = self._logger(held, module, record.level)
        elif isinstance(held, int):
            answer = self._parameter(record, held, module)
        else:
            answer = self._module(module, "unknown record")
        answer.premises |= set(record.premises)
        return answer

    def _logger(self, key: SiteKey, module: Module, level: Optional[str] = None) -> _Answer:
        """The files of the logger of *key*, for a line of *level* (None: any)."""
        chain, why = self._chain(key)
        if chain is None:
            return self._module(module, why)
        for one in chain:
            if one.name is None:
                continue
            if one.kind == L.KIND_STDLIB:
                said = L.line_names_of_logger(key, self.loggers)
                return _Answer(UNKNOWN, reasons=["standard-library logger"],
                               unfiled=set(said.names) if said is not None else set())  # fmt: skip
            facts = L.MAKERS.get(one.kind)
            if facts is None or not facts.opens:
                return self._module(module, "no PandaLogger file")
        names = L.logger_names(key, self.loggers)
        if names is None:
            return self._module(module, "names not read")
        premises = {*names.premises, census.PANDALOGGER_FILE_RULE}
        premises |= {premise for one in chain for premise in one.premises}
        if not self.settled:  # a dump from before the handler settings' census: the one assumed key, and nothing lands
            return _Answer(FOLLOWED, frozenset(f"panda-{name}.log" for name in names.names),
                           {*premises, HANDLERS_READ})  # fmt: skip
        premises |= {census.HANDLER_SETTINGS_READ, LOGGING_SET_BY_CODE_ONLY, LOG_DIR_NO_LINKS, *self._settings_rest}
        written: dict[str, set[str]] = {}
        missed: set[str] = set()
        changed = False
        for one in chain:
            if one.name is None:
                continue
            own = L.logger_names(one.key, self.loggers)
            changed = changed or one.why("handlers") is not None or own is None
            #: (the file, the names writing it, the levels the code may set on the way; None: it may not be written --
            #: a stream's, or a handler's the code adds: no order of the add and the call is read)
            reached: list[tuple[str, tuple[str, ...], Optional[tuple[str, ...]]]] = [
                (f"panda-{name}.log", (f"{L.LINE_PREFIXES[one.kind]}{name}",), (*one.levels, *one.own_levels))
                for name in (own.names if own is not None else ())
            ]
            for entry in one.handlers:
                if entry.stream is not None:
                    reached.extend((name, entry.names, None) for name in self.streams)
                    premises.add(STREAM_PROCESS)
                elif entry.file is not None and not all(_above(two, level) for two in entry.levels):
                    reached.append((entry.file, entry.names, None))
            for file, by, levels in reached:
                written.setdefault(file, set()).update(by)
                if levels is None or level not in L.LEVEL_NAMES or any(_above(two, level) for two in levels):
                    missed.add(file)
        return _Answer(PARTLY if changed else FOLLOWED, frozenset(written), premises,
                       list(L.UNREAD["handlers"]) if changed else [], written, set(written) - missed)  # fmt: skip

    def _chain(self, key: SiteKey, depth: int = 0) -> tuple[Optional[list[L.Logger]], str]:
        """The Loggers a print's Logger reaches through its wraps, itself first; None with the reason where a link
        is a stand-in or missing."""
        logger = self.loggers.get(key)
        if logger is None:
            return None, "logger not held"
        if depth > L.NAMES_DEPTH:
            return None, "depth"
        if logger.name is not None:
            return [logger], ""
        if logger.why("wraps") is not None:
            return None, str(logger.why("wraps"))
        if logger.why("name") != "through wraps":
            return None, str(logger.why("name"))
        found = [logger]
        for one in logger.wraps:
            got, why = self._chain(one, depth + 1)
            if got is None:
                return None, why
            found.extend(got)
        return found, ""

    def _parameter(self, record: P.PrintSite, place: int, module: Module) -> _Answer:
        """A print through its function's parameter: the union over what each caller hands (R575 (d)) -- one fill of
        its own where the list is not complete, one per null entry."""
        scope = record.scope
        handed: Optional[P.HandedLoggers] = None
        if isinstance(scope, DefKey):
            try:
                handed = P.handed_loggers_of(self.fragment, scope, place)
            except ValueError:
                handed = None
        if handed is None:
            return self._module(module, "no handed record")
        answers: list[_Answer] = []
        fills: list[str] = []
        for entry in handed.callers:
            if entry.loggers is None:
                fills.extend(entry.reasons)
                continue
            for key in entry.loggers:
                answer = self._checked(self._logger(key, key.span.module, record.level))
                answer.premises |= set(entry.premises)
                answers.append(answer)
        if not handed.complete:
            fills.append("callers incomplete")
        # a caller whose logger's settings are not all read hands the files it names all the same
        followed = [one for one in answers if one.how == FOLLOWED or (one.how == PARTLY and one.files)]
        reasons = [*fills, *(reason for one in answers if one.how != FOLLOWED for reason in one.reasons)]
        unfiled = {name for one in answers for name in one.unfiled}
        if not followed:
            # every caller listed hands no logger (None) where nothing else says why (R593 1)
            answer = self._module(module, reasons[0] if reasons else "no logger handed")
            answer.reasons = list(dict.fromkeys([*reasons, *answer.reasons]))
            answer.unfiled = unfiled
            return answer
        premises = {census.CALLERS_SEEN, *(key for one in followed for key in one.premises)}
        whole = not fills and all(one.how == FOLLOWED for one in answers)
        how = FOLLOWED if whole else PARTLY
        files = frozenset().union(*(one.files for one in followed))
        by = {name: {two for one in followed for two in one.names.get(name, ())}
              if all(one.names.get(name) for one in followed if name in one.files) else set() for name in files}
        lands = {name for name in files if all(name in one.lands for one in followed if name in one.files)}
        return _Answer(how, files, premises, reasons, by, lands, unfiled)

    def _module(self, module: Module, reason: str) -> _Answer:
        """A logger not known: the module's declared file (its first PandaLogger file, a stand-in), else unknown."""
        declared = self._declared_of(module)
        if declared is None:
            return _Answer(UNKNOWN, reasons=[reason])
        return _Answer(MODULE, declared.files, set(), [reason])

    def _declared_of(self, module: Module) -> Optional[_Answer]:
        if module.path not in self._declared:
            found: Optional[_Answer] = None
            for logger in self._openers.get(module.path, ()):
                names = L.logger_names(logger.key, self.loggers)
                if names is not None and names.names:
                    found = _Answer(MODULE, frozenset(f"panda-{name}.log" for name in names.names))
                    break
            self._declared[module.path] = found
        return self._declared[module.path]

    def _checked(self, answer: _Answer) -> _Answer:
        """A reading resting on a census key that does not hold, or has no census recorded, is unknown."""
        if answer.how == MODULE or not answer.files:
            return answer
        for key in sorted(answer.premises):
            if key in ASSUMED_TEXTS:
                continue
            verdict = self._verdict(key)
            if verdict != census.HOLDS:
                return _Answer(UNKNOWN, reasons=[*answer.reasons, "premise not holding"], unfiled=answer.unfiled)
        return answer

    def _verdict(self, key: str) -> Optional[str]:
        if key not in self._verdicts:
            self._verdicts[key] = census.premise_of(self.fragment, key) if key in census.PREMISE_KEYS else None
        return self._verdicts[key]


def _above(one: str, level: Optional[str]) -> bool:
    """Whether the level *one* surely hides a line of *level*; of a line of no known level it is not known: False."""
    known = L.LEVEL_NAMES
    return level in known and known.index(one) > known.index(str(level))


def _field(value: Any, name: str) -> str:
    held = value.get(name) if isinstance(value, dict) else getattr(value, name)
    return str(held)


def counts(reader: LogFilesReader, sites: Optional[Iterable[SiteKey]] = None) -> dict[str, object]:
    """What a measure logs: sites by their answer's weakest how, the answers naming an assumed key, and the reasons."""
    from collections import Counter

    hows: Counter[str] = Counter()
    assumed: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    for site in sites if sites is not None else reader.sites():
        answer = reader.of(site)
        if answer is None:
            continue
        hows[answer.how] += 1
        for key, verdict in answer.premises:
            if verdict == ASSUMED:
                assumed[key] += 1
        reasons.update(answer.reasons)
    return {"sites by how": dict(hows.most_common()), "answers naming an assumed key": dict(assumed.most_common()),
            "reasons": dict(reasons.most_common())}  # fmt: skip


# --- unread_writers_of (spec 11.3; M1 step 5b-1, design_5b.md and R631) ---------------------------------------------

#: Why an unread writer counts for every file (R603 / R604): a closed list, in this order, each class once -- a file
#: write to a path whose last component is not known; a writer whose files are not known (log_files_of unknown, partly
#: or module; no tie, a parameter's tie); one resting on an assumed premise.
PATH_UNKNOWN, FILES_NOT_KNOWN = "path-unknown", "files-not-known"
WHY = (PATH_UNKNOWN, FILES_NOT_KNOWN, f"assumed:{HANDLERS_READ}", f"assumed:{STREAM_PROCESS}")
#: The censuses the answer's `[]` rests on (the harness's C1: any absent, the answer is None).
_RESTS_ON = (census.UNREAD_WRITERS, census.MEMORY_PROFILE_TURNS, census.SUFFIX_MAKERS, census.CHOSEN_NAME_LOADS,
             census.MODULE_STORES)  # fmt: skip
#: The census premises every answer names (its `[]` rests on them), beside the counted writers' own.
_BASE_PREMISES = (census.MEMORY_PROFILING_OFF, census.SUFFIX_MAKERS_READ, census.MODULE_NAME, census.MODULE_STORES_SEEN)
_STREAMS = ("sys.stdout", "sys.stderr", "sys.__stdout__", "sys.__stderr__")


@dataclass(frozen=True)
class UnreadEntry:
    """The unread writers of one *form* counted for a file for one reason (*why*, :data:`WHY`'s order; empty: the
    writer names this file itself): their *sites* and *count*, and *files*, the files a followed or stream writer's own
    reading names: on a dump with the handler settings' census a followed writer counts for these alone."""

    form: str
    why: tuple[str, ...]
    sites: tuple[Any, ...]
    count: int
    files: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if list(self.why) != [one for one in WHY if one in self.why]:
            raise ValueError(f"a writer's why is {WHY} keys, each once, in order: {self.why}")
        if self.count != len(self.sites):
            raise ValueError("an entry's count is its sites'")


@dataclass(frozen=True)
class UnreadWriters:
    """unread_writers_of's answer for one table *file*: the *writers* that may write it and no PrintSite reads, and the
    *premises* the answer rests on as (key, verdict) -- a census key's verdict, ``assumed`` for an assumed key."""

    file: str
    writers: tuple[UnreadEntry, ...]
    premises: tuple[tuple[str, str], ...]


def unread_writers_of(fragment: Any, file: str) -> Optional[UnreadWriters]:
    """The corpus writers no PrintSite reads that may write *file*, a deployment table's file (spec 11.3); None where
    the map cannot answer (the harness's C1): a census the answer rests on is absent, the stamp holds no deployment
    table, or *file* is none of its rows.  A Mapping raises (R608)."""
    return UnreadWritersReader(fragment).of(file)


class UnreadWritersReader:
    """unread_writers_of over one fragment, each writer read once."""

    def __init__(self, fragment: Any) -> None:
        from bamboo.codemap.core import deployment

        store.require_fragment(fragment, "UnreadWritersReader")  # R608
        self.fragment = fragment
        self.logs = LogFilesReader(fragment)
        stamp = deployment.deployment_of(fragment)
        self.table = frozenset(row.file for row in stamp.rows) if stamp is not None else None
        self.ready = self.table is not None and all(census.census_of(fragment, one) is not None for one in _RESTS_ON)
        self.read = [self._read(P.unread_writer_from_json(one)) for one in getattr(fragment, "unread_writers", None)
                     or []] if self.ready else []  # fmt: skip

    def of(self, file: str) -> Optional[UnreadWriters]:
        if not self.ready or self.table is None or file not in self.table:
            return None
        grouped: dict[tuple[str, tuple[str, ...], tuple[str, ...]], list[Any]] = {}
        premises: set[str] = set(_BASE_PREMISES)
        for writer, names, why, own, rests in self.read:
            if self.logs.settled:
                premises |= rests  # that a writer is left out rests on what reads its files, as its being counted does
            if names is not None and file not in names:
                continue
            grouped.setdefault((writer.form, why, own), []).append(writer.site)
            premises |= rests
        writers = tuple(UnreadEntry(form, why, tuple(sites), len(sites), own)
                        for (form, why, own), sites in grouped.items())  # fmt: skip
        named: list[tuple[str, str]] = []
        for key in PREMISE_KEYS:
            if key not in premises:
                continue
            if key in ASSUMED_TEXTS:
                named.append((key, ASSUMED))
                continue
            verdict = self.logs._verdict(key)
            if verdict is None:
                return None  # a premise whose census is not recorded: no answer (C1; R633 4), never a "None" verdict
            named.append((key, verdict))
        return UnreadWriters(file, writers, tuple(named))

    def _read(self, writer: P.UnreadWriter) -> tuple[P.UnreadWriter, Optional[frozenset[str]], tuple[str, ...],
                                                     tuple[str, ...], set[str]]:  # fmt: skip
        """(*writer*, the table files it counts for -- None: every file --, why, its own reading's files, the premises
        it rests on)."""
        rests = set(writer.premises)
        if writer.form in P.LOGGER_FORMS:
            if not isinstance(writer.logger, SiteKey):
                return writer, None, (FILES_NOT_KNOWN,), (), rests  # no tie, a stopped tie, a parameter's tie
            module = writer.logger.span.module
            answer = self.logs._checked(self.logs._logger(writer.logger, module))
            if answer.how == FOLLOWED and self.logs.settled:
                own, rests = tuple(sorted(answer.files)), rests | answer.premises
                if STREAM_PROCESS in answer.premises:
                    return writer, None, (f"assumed:{STREAM_PROCESS}",), own, rests
                return writer, answer.files, (), own, rests
            if answer.how == FOLLOWED:
                rests |= {one for one in answer.premises if one not in ASSUMED_TEXTS}
                return writer, None, (f"assumed:{HANDLERS_READ}",), tuple(sorted(answer.files)), rests | {HANDLERS_READ}
            return writer, None, (FILES_NOT_KNOWN,), (), rests
        if writer.form == "stream-write":
            std = _stream_target(writer.target)
            if std and self.logs.streams:
                return (writer, None, (f"assumed:{STREAM_PROCESS}",), tuple(sorted(self.logs.streams)),
                        rests | {STREAM_PROCESS})  # fmt: skip
            why = (FILES_NOT_KNOWN, f"assumed:{STREAM_PROCESS}") if std else (FILES_NOT_KNOWN,)
            return writer, None, why, (), rests | ({STREAM_PROCESS} if std else set())
        device = _device(writer.target)
        if device == "null":
            return writer, frozenset(), (), (), rests  # /dev/null writes nothing
        if device is not None:
            # a device or a process's descriptor is a stream, not a file in the log directory (R632)
            if device == "std" and self.logs.streams:
                return (writer, None, (f"assumed:{STREAM_PROCESS}",), tuple(sorted(self.logs.streams)),
                        rests | {STREAM_PROCESS})  # fmt: skip
            return writer, None, (FILES_NOT_KNOWN, f"assumed:{STREAM_PROCESS}"), (), rests | {STREAM_PROCESS}
        name = _last_component(writer.target) if writer.target_kind == "file-path" else None
        if name is None:
            return writer, None, (PATH_UNKNOWN,), (), rests
        # a link in the log directory could lay the table's file over the one named
        return writer, frozenset({name}) & (self.table or frozenset()), (), (), rests | (
            {LOG_DIR_NO_LINKS} if self.logs.settled else set())  # fmt: skip


def _stream_target(target: Optional[Any]) -> bool:
    """Whether a stream-write's target is the process's own stdout or stderr: sys.stdout / sys.stderr (or their
    originals), or descriptor 1 / 2."""
    from bamboo.codemap.core import expr as E

    if isinstance(target, E.Constant):
        return target.value in (1, 2)
    parts: list[str] = []
    while isinstance(target, E.Attribute):
        parts.append(target.attr)
        target = target.value
    if isinstance(target, E.Name):
        parts.append(target.id)
    return ".".join(reversed(parts)) in _STREAMS


#: A process's own stdout / stderr by a device path (R632).
_STD_DEVICES = ("/dev/stdout", "/dev/stderr", "/dev/fd/1", "/dev/fd/2", "/proc/self/fd/1", "/proc/self/fd/2")


def _device(target: Optional[Any]) -> Optional[str]:
    """What a file-write's target is where its path's head is known to be a device or a process's descriptor (R632):
    ``null`` (/dev/null, os.devnull: nothing written), ``std`` (the process's stdout / stderr), ``other`` (any other
    path under /dev/ or /proc/); None for a path not known to be one."""
    from bamboo.codemap.core import expr as E

    if isinstance(target, E.Attribute) and target.attr == "devnull" and isinstance(target.value, E.Name) and (
            target.value.id == "os"):  # fmt: skip
        return "null"
    if isinstance(target, E.Constant) and isinstance(target.value, int) and not isinstance(target.value, bool):
        return "std" if target.value in (1, 2) else None  # open(1, "w"), os.fdopen(2, ...): the process's own streams
    if isinstance(target, E.Constant) and isinstance(target.value, str):
        text = target.value
        if text == "/dev/null":
            return "null"
        if text in _STD_DEVICES:
            return "std"
    elif isinstance(target, E.Template) and target.parts and isinstance(target.parts[0], E.Literal):
        text = target.parts[0].text
    else:
        return None
    return "other" if text.startswith(("/dev/", "/proc/")) else None


def _last_component(target: Optional[Any]) -> Optional[str]:
    """A written file's name where its path's last component is known (R631 3): a str constant's text after its last
    '/', or a Template whose text after its last '/' lies wholly in its trailing literal parts -- none where a hole
    may fall in the last component (``f"{d}/{name}.log"``)."""
    from bamboo.codemap.core import expr as E

    if isinstance(target, E.Constant):
        return target.value.rsplit("/", 1)[-1] or None if isinstance(target.value, str) else None
    if not isinstance(target, E.Template):
        return None
    tail = ""
    for part in reversed(target.parts):
        if not isinstance(part, E.Literal):
            break
        tail = part.text + tail
        if "/" in tail:
            return tail.rsplit("/", 1)[-1] or None
    return None


# --- line_form_of (spec 11.3 / v0.44 N6, built at v0.45.13; design_lineform d3, R1117 / R1118) ---------------------

#: Why line_form_of gives no form: the file's name is none PandaLogger writes, or a premise the form rests on does not
#: hold (or its census is not recorded).
NO_FORM_KNOWN = "no form known"
PREMISE_NOT_HOLDING = "premise not holding"
#: A name the build's stream redirects name (a service's stdout / stderr): no single form (M2 step 6, R1148).
STREAM_FILE = "stream file"


@dataclass(frozen=True)
class LineFormAnswer:
    """line_form_of's answer: the *form* (None: none to read), the *premises* it rests on as (key, verdict) -- a
    verdict None where the census it rests on is not recorded --, the *reason* there is no form (None where there
    is one), and for a stream file the *sources* that name it (each redirect's ``template:line``)."""

    form: Optional[core_texts.LineForm]
    premises: tuple[tuple[str, Optional[str]], ...] = ()
    reason: Optional[str] = None
    sources: tuple[str, ...] = ()


def line_form_of(fragment: Any, name: str) -> LineFormAnswer:
    """The line form of the log file *name*: the ask's base name (``panda-DBProxy.log``), never a rotated spelling.

    - A PandaLogger file (panda-<x>.log, panda.log): PandaLogger's form (loggers.pandalogger_form), resting on
      pandalogger-line-form and standard-level-names, their verdicts from the fragment's stamp.
      - pandalogger-line-form not holding, or its census not recorded: no form, reason "premise not holding", the
        premise named with its verdict -- never a bare no-form.
      - standard-level-names not holding, or its census not recorded: the form with its level hole open (any text
        that does not end in a blank), the premise named, no reason.
    - A name the build's stream redirects name (a service's stdout / stderr, `stream_redirects`' file): no form,
      reason "stream file", the redirects' sources, and the assumed premise stream-process under which log_files_of
      names that file (M2 step 6, the querier's ask, R1148).  A name both a stream file and a PandaLogger file's is
      no form, with both named.
    - Any other name: no form, reason "no form known".

    The file's name does not fix the logger name in its lines (OraDBProxy moves panda-DBProxyFiltered.log's handler
    onto ``panda.log.DBProxy``): core.texts.cuts leaves the name hole open, and a reader that knows which loggers write
    the file narrows the cuts by the name."""
    store.require_fragment(fragment, "line_form_of")
    redirects = [one for one in getattr(fragment, "stream_redirects", None) or [] if _field(one, "file") == name]
    pandalogger = L.PANDALOGGER_FILE.fullmatch(name) is not None
    if not pandalogger and not redirects:
        return LineFormAnswer(None, (), NO_FORM_KNOWN)
    form_verdict = census.premise_of(fragment, census.PANDALOGGER_LINE_FORM)
    levels_verdict = census.premise_of(fragment, census.STANDARD_LEVEL_NAMES)
    premises = ((census.PANDALOGGER_LINE_FORM, form_verdict), (census.STANDARD_LEVEL_NAMES, levels_verdict))
    if redirects:
        sources = tuple(sorted({f"{_field(one, 'template')}:{_field(one, 'line')}" for one in redirects}))
        stream = ((STREAM_PROCESS, ASSUMED),)
        return LineFormAnswer(None, (*stream, *(premises if pandalogger else ())), STREAM_FILE, sources)
    if form_verdict != census.HOLDS:
        return LineFormAnswer(None, premises, PREMISE_NOT_HOLDING)
    return LineFormAnswer(L.pandalogger_form(levels_verdict == census.HOLDS), premises, None)
