"""log_files_of: the files a print site's lines may land in (spec 11.3; M1 step 5a-2-2; design
x13_cx/p228/M1/step5/design_5a.md sections 1-4 and design_5a2.md section 3, as the auditor's R570 / R574 / R589 agreed
them), read on the rebuilt records: PrintSite, Logger, handed_loggers, the stamp's censuses and the templates' stream
redirects.

An answer (:class:`LogFiles`) names each file with how it was found:

- ``followed``: a PandaLogger file a maker names -- ``panda-<name>.log`` for each name the Logger's set holds
  (:func:`~bamboo.codemap.panda.loggers.logger_names`), on pandalogger-file-rule and the assumed handlers-read;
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

The premises an answer rests on come with their verdicts (R574): a census key's by :func:`core.census.premise_of`,
an assumed key's ``assumed``.  A census key that does not hold, or has no census recorded, makes the reading resting on
it unknown -- applied here, by the view.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from bamboo.codemap.core import census, store
from bamboo.codemap.core import prints as P
from bamboo.codemap.core.keys import DefKey, Module, SiteKey
from bamboo.codemap.panda import loggers as L

FOLLOWED, STREAM, PARTLY, MODULE, UNKNOWN = "followed", "stream", "partly", "module", "unknown"
#: The hows, strongest first: a site's file takes the weakest among the records naming it.
HOWS = (FOLLOWED, STREAM, PARTLY, MODULE, UNKNOWN)
#: The assumed premises (no census decides them in 5a), each with its one text.
HANDLERS_READ = "handlers-read"
STREAM_PROCESS = "stream-process"
ASSUMED_TEXTS = {
    HANDLERS_READ: "the handlers the map reads are the logger's handlers (step 5b makes it a census)",
    STREAM_PROCESS: "every process that writes to a stream file is one a template or the deployment starts (its "
                    "stdout / stderr are that template's stream files)",
}  # fmt: skip
ASSUMED = "assumed"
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
           "premise not holding")  # fmt: skip


@dataclass(frozen=True)
class LogFile:
    """One file an answer names, and how it was found (:data:`HOWS`, never ``unknown``)."""

    file: str
    how: str


@dataclass(frozen=True)
class LogFiles:
    """log_files_of's answer: *files* (none: unknown), the *premises* it rests on as (key, verdict) -- holds for a
    census key, assumed for an assumed one --, and the *reasons* a record's answer is partly, module or unknown."""

    files: tuple[LogFile, ...]
    premises: tuple[tuple[str, str], ...]
    reasons: tuple[str, ...] = ()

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


@dataclass
class _Answer:
    how: str
    files: frozenset[str] = frozenset()
    premises: set[str] = field(default_factory=set)
    reasons: list[str] = field(default_factory=list)


def log_files_of(fragment: Any, site: SiteKey) -> Optional[LogFiles]:
    """The files the print at *site* may land in; None where the site holds no PrintSite record."""
    return LogFilesReader(fragment).of(site)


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
        answers = [self._checked(self._record(one)) for one in records]
        held = {reason for one in answers for reason in one.reasons}
        reasons = tuple(one for one in REASONS if one in held)
        with_files = [one for one in answers if one.files]
        if not with_files:
            return LogFiles((), (), reasons)
        floor = PARTLY if len(with_files) != len(answers) else FOLLOWED  # D1: a fileless record makes the rest partly
        hows: dict[str, str] = {}
        for answer in with_files:
            for name in answer.files:
                hows[name] = max(hows.get(name, FOLLOWED), answer.how, floor, key=HOWS.index)
        keys = {key for one in with_files if one.how != MODULE for key in one.premises}
        premises = tuple((key, ASSUMED if key in ASSUMED_TEXTS else census.HOLDS)
                         for key in PREMISE_KEYS if key in keys)  # fmt: skip
        files = tuple(LogFile(name, hows[name]) for name in sorted(hows))
        weakest = max((one.how for one in files), key=HOWS.index)
        return LogFiles(files, premises, reasons if weakest in (PARTLY, MODULE, UNKNOWN) else ())

    # --- one record ---

    def _record(self, record: P.PrintSite) -> _Answer:
        held = record.key.logger
        module = record.key.site.span.module
        if record.level == "print":
            answer = _Answer(STREAM, self.streams, {STREAM_PROCESS}) if self.streams else _Answer(
                UNKNOWN, reasons=["no stream file"])  # fmt: skip
        elif isinstance(held, SiteKey):
            answer = self._logger(held, module)
        elif isinstance(held, int):
            answer = self._parameter(record, held, module)
        else:
            answer = self._module(module, "unknown record")
        answer.premises |= set(record.premises)
        return answer

    def _logger(self, key: SiteKey, module: Module) -> _Answer:
        chain, why = self._chain(key)
        if chain is None:
            return self._module(module, why)
        for one in chain:
            if one.name is None:
                continue
            if one.kind == L.KIND_STDLIB:
                return _Answer(UNKNOWN, reasons=["standard-library logger"])
            facts = L.MAKERS.get(one.kind)
            if facts is None or not facts.opens:
                return self._module(module, "no PandaLogger file")
        names = L.logger_names(key, self.loggers)
        if names is None:
            return self._module(module, "names not read")
        premises = {*names.premises, census.PANDALOGGER_FILE_RULE, HANDLERS_READ}
        premises |= {premise for one in chain for premise in one.premises}
        return _Answer(FOLLOWED, frozenset(f"panda-{name}.log" for name in names.names), premises)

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
                answer = self._checked(self._logger(key, key.span.module))
                answer.premises |= set(entry.premises)
                answers.append(answer)
        if not handed.complete:
            fills.append("callers incomplete")
        followed = [one for one in answers if one.how == FOLLOWED]
        reasons = [*fills, *(reason for one in answers if one.how != FOLLOWED for reason in one.reasons)]
        if not followed:
            # every caller listed hands no logger (None) where nothing else says why (R593 1)
            answer = self._module(module, reasons[0] if reasons else "no logger handed")
            answer.reasons = list(dict.fromkeys([*reasons, *answer.reasons]))
            return answer
        premises = {census.CALLERS_SEEN, *(key for one in followed for key in one.premises)}
        how = PARTLY if fills or len(followed) != len(answers) else FOLLOWED
        return _Answer(how, frozenset().union(*(one.files for one in followed)), premises, reasons)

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
                return _Answer(UNKNOWN, reasons=[*answer.reasons, "premise not holding"])
        return answer

    def _verdict(self, key: str) -> Optional[str]:
        if key not in self._verdicts:
            self._verdicts[key] = census.premise_of(self.fragment, key) if key in census.PREMISE_KEYS else None
        return self._verdicts[key]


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
