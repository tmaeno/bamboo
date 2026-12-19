"""PLACE (design B.6), increment P-a: a record's candidate prints, by file, logger name and level (build note
place-build-note.d2.md, R1119, R1155, R1162).

A candidate is a print record (PrintSite) whose site's log files hold the record's log, whose Logger's names hold
one of the record's cuts' logger names, and whose level is that cut's level.  Each filter filters nothing where
either side is unknown, and the candidate names that widening (B.6 (i-a)):

- files: only where every file the map gives the site was found `followed`, or `stream` with files; any other
  how-found (`partly`, `module`, `unknown`), an empty list, or no answer keeps the print for any file.  A filter that
  applies names the answer's premises (handlers-read for followed, stream-process for stream); an answer's reasons
  are named too.
- names: a print whose logger is a parameter (an int) or not known keeps every cut; else the cuts are narrowed to the
  names a line of that Logger carries (`line_names_of`: what Cut.name holds, "panda.log.<name>" for a PandaLogger
  maker -- the map's line_names view, never logger_names, whose set is the maker's name and would drop every
  PandaLogger line, R1164), and a print none of whose names any cut holds is no candidate.  Names not known (None)
  keep every cut.  A record with no cut (a stream line, a no-cut head) is filtered by no name.
- level: the print's level is the stdlib level name its method writes at (the map's LEVELS); `unknown` filters
  nothing; otherwise only the cuts of that level are kept.

The map's views are handed in (files_of, names_of), typed by Protocols that mirror the map's definitions at
25bf4467 (listed with the blobs, R1162); DRIVER wires them through panda.view once step 6 publishes them.  Nothing
here imports a map module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

from bamboo.querier.logrecords import TRACEBACK, Record

#: how-found values whose file list a filter may rest on (panda.logfiles FOLLOWED, STREAM)
FILTERING = frozenset({"followed", "stream"})
#: the print level that filters nothing (core.prints LEVELS: ``log(level, ...)`` with no constant level)
UNKNOWN_LEVEL = "unknown"


class PrintKeyLike(Protocol):
    """core/prints.py:368 PrintKey(site: SiteKey, logger: SiteKey | int | None, template: int)."""

    @property
    def site(self) -> Any: ...
    @property
    def logger(self) -> Any: ...
    @property
    def template(self) -> int: ...


class PrintSiteLike(Protocol):
    """core/prints.py:381 PrintSite(key: PrintKey, scope, level: str, template: E.Template, premises)."""

    @property
    def key(self) -> PrintKeyLike: ...
    @property
    def scope(self) -> Any: ...
    @property
    def level(self) -> str: ...
    @property
    def template(self) -> Any: ...
    @property
    def premises(self) -> Sequence[str]: ...


class LogFileLike(Protocol):
    """panda/logfiles.py:65 LogFile(file: str, how: str)."""

    @property
    def file(self) -> str: ...
    @property
    def how(self) -> str: ...


class LogFilesLike(Protocol):
    """panda/logfiles.py:73 LogFiles(files, premises: tuple[tuple[str, str], ...], reasons: tuple[str, ...]);
    log_files_of(fragment, site) at panda/logfiles.py:102 answers one, or None."""

    @property
    def files(self) -> Sequence[LogFileLike]: ...
    @property
    def premises(self) -> Sequence[tuple[str, str]]: ...
    @property
    def reasons(self) -> Sequence[str]: ...


class NamesLike(Protocol):
    """panda/loggers.py:339 Names(names: frozenset[str], premises: tuple[str, ...]), as the map's line_names (R1164;
    the names a line carries) answers it, or None (names not known)."""

    @property
    def names(self) -> frozenset[str]: ...
    @property
    def premises(self) -> Sequence[str]: ...


@dataclass(frozen=True)
class Candidate:
    """A print the record may come from, the record's cuts it keeps, the widenings used and the premises named."""

    print: PrintSiteLike
    cuts: tuple[tuple[str, str | None, str], ...]
    widenings: tuple[str, ...]
    #: (key, verdict) pairs, the verdict None where the map names a key alone (a PrintSite's or a Names' premises)
    premises: tuple[tuple[str, str | None], ...]


def candidates(rec: Record, prints: Iterable[PrintSiteLike],
               files_of: Callable[[Any], LogFilesLike | None],
               line_names_of: Callable[[PrintKeyLike], NamesLike | None]) -> tuple[Candidate, ...]:
    """The record's candidate prints, each with the cuts it keeps (B.6 (i-a)).  ``line_names_of(key)`` gives the
    names a line of the print's Logger carries -- the same kind of name as a Cut's logger."""
    out: list[Candidate] = []
    for p in prints:
        widen: list[str] = []
        premises: list[tuple[str, str | None]] = [(k, None) for k in p.premises]
        answer = files_of(p.key.site)
        if answer is None:
            widen.append("files: not known")
        else:
            hows = {f.how for f in answer.files}
            if answer.files and hows <= FILTERING:
                if rec.log not in {f.file for f in answer.files}:
                    continue
                premises += [(k, v) for k, v in answer.premises]
            else:
                widen.append("files: " + (",".join(sorted(hows - FILTERING)) if answer.files else "empty"))
            widen += [f"files reason: {r}" for r in answer.reasons]
        cuts = rec.cuts
        logger = p.key.logger
        if isinstance(logger, int) or logger is None:
            widen.append("logger: " + ("parameter" if isinstance(logger, int) else "not known"))
        elif cuts:
            names = line_names_of(p.key)
            if names is None:
                widen.append("names: not known")
            else:
                cuts = tuple(c for c in cuts if c[0] in names.names)
                if not cuts:
                    continue
                premises += [(k, None) for k in names.premises]
        if p.level != UNKNOWN_LEVEL and cuts:
            cuts = tuple(c for c in cuts if c[1] == p.level)
            if not cuts:
                continue
        out.append(Candidate(p, cuts, tuple(widen), tuple(dict.fromkeys(premises))))
    return tuple(out)


# P-b1: each candidate matched against the record's text (B.6 (i-a): match on each candidate; the prefix and the
# suffix).  What each compared side holds (R1169): the print's side is PrintSite.template, the message's Template
# with its Logger's prefix (a LogWrapper mark) and suffix as built; the record's side is a kept cut's message, the
# text after the line form's level -- e.g. the line "2026-12-19 17:13:53,183 panda.log.DBProxy: INFO     <jediTaskID=1>
# done" cuts to the message "<jediTaskID=1> done", which a print whose prefix is the mark "<jediTaskID=" hole ">"
# matches with the hole "1".  A record with no cut (a stream line, a no-cut head) is matched whole by its head.
# The record's text is its whole message: the cut's message, "\n", then its continuation lines (a format_exc() hole
# spans lines); where that does not match and a traceback block begins (R-c's header rule), the text up to the block
# is tried too (logger.exception() and a Formatter append a traceback no Template holds) (R1171 2).  A print whose
# logger is not known is read as the dump holds it -- the dump's records are filled's answers, a twin per carried
# suffix -- and never filled again; only a print whose logger is a parameter is filled, with no logger and the
# chain's carried suffixes, until P-b2 fills it per caller (handed_loggers_of), and the placement names it (R1171 1).

#: core.prints UNKNOWN_LOGGER: a PrintKey's logger when no Logger is known
UNKNOWN_LOGGER = "unknown"


class MatchFn(Protocol):
    """core/texts.py:424 match(template: E.Template, line: str, owner: object) -> Optional[dict[HoleKey, str]]: the
    line's message region read by the template, each hole's text by its HoleKey (owner: the record's PrintKey), or
    None where it does not match whole."""

    def __call__(self, template: Any, line: str, owner: Any) -> Mapping[Any, str] | None: ...


class FillFn(Protocol):
    """core/prints.py:418 filled(template, logger: Optional[LoggerTexts], carried: Optional[Sequence[Sequence[Part]]])
    -> list[E.Template]: one Template per suffix the logger may write, the one without first; logger None = not
    known, whose suffix is none or any the chain carries (carried: the dump's carried_suffixes, None where no one set
    is known)."""

    def __call__(self, template: Any, logger: Any, carried: Sequence[Sequence[Any]] | None) -> Sequence[Any]: ...


class HandedCallerLike(Protocol):
    """core/prints.py:651 HandedCaller(caller_site: SiteKey, loggers: Optional[tuple[SiteKey, ...]], reasons, premises):
    one call into the print's function and the Logger keys it hands the parameter ("any of these"), or None with
    the reasons."""

    @property
    def caller_site(self) -> Any: ...
    @property
    def loggers(self) -> Sequence[Any] | None: ...
    @property
    def reasons(self) -> Sequence[str]: ...
    @property
    def premises(self) -> Sequence[str]: ...


class HandedLoggersLike(Protocol):
    """core/prints.py:676 HandedLoggers(def_, param, callers, complete, stops, premises), as core/view.py:377
    handed_loggers_of(fragment, def_, param) answers it (the dump's held premises applied to its stops), or None."""

    @property
    def callers(self) -> Sequence[HandedCallerLike]: ...
    @property
    def complete(self) -> bool: ...
    @property
    def stops(self) -> Sequence[str]: ...
    @property
    def premises(self) -> Sequence[str]: ...


@dataclass(frozen=True)
class Placed:
    """A record placed at a print: the cut it matched (None: the record's head, no cut), the captures by HoleKey,
    the Template index it matched (0 the print's own; >0 a filled suffix choice), and how the template was had.  A
    parameter print's fill from a caller's Logger carries that caller's site (``caller``) and the Logger key it
    hands (``handed``) as keys, for the reader to render: ``how`` holds no key's text."""

    print: PrintSiteLike
    cut: tuple[str, str | None, str] | None
    captures: Mapping[Any, str]
    template_index: int
    how: str
    caller: Any = None
    handed: Any = None


def placings(rec: Record, cands: Iterable[Candidate], match: MatchFn, fill: FillFn,
             carried: Sequence[Sequence[Any]] | None, *,
             handed_of: Callable[[PrintSiteLike, int], HandedLoggersLike | None] | None = None,
             logger_of: Callable[[Any], Any] | None = None) -> tuple[Placed, ...]:
    """Every print a record's text matches, every cut and every template choice kept (none preferred).  A print
    whose logger is the parameter i is filled per caller (P-b2): ``handed_of(print, i)`` is the map's
    handed_loggers_of for the print's def and i, ``logger_of(key)`` the dump's Logger record for a handed SiteKey
    (a LoggerTexts: prefix, suffixes()), which filled takes as it is."""
    out: list[Placed] = []
    for c in cands:
        logger = c.print.key.logger
        if isinstance(logger, int):
            fills = _per_caller(c.print, logger, fill, carried, handed_of, logger_of)
        else:
            how = "as built" if logger is not None and logger != UNKNOWN_LOGGER else "as built: logger not known"
            fills = [(c.print.template, how, None, None)]
        firsts: list[tuple[tuple[str, str | None, str] | None, str]] = (
            [(cut, cut[2]) for cut in c.cuts] if c.cuts else [(None, rec.head)])
        for cut, first in firsts:
            whole, before = _texts(first, rec.continuation)
            for i, (template, how, caller, handed) in enumerate(fills):
                captures = match(template, whole, c.print.key)
                if captures is None and before is not None:
                    captures = match(template, before, c.print.key)
                if captures is not None:
                    out.append(Placed(c.print, cut, captures, i, how, caller, handed))
    return tuple(out)


def _per_caller(p: PrintSiteLike, param: int, fill: FillFn, carried: Sequence[Sequence[Any]] | None,
                handed_of: Callable[[PrintSiteLike, int], HandedLoggersLike | None] | None,
                logger_of: Callable[[Any], Any] | None) -> list[tuple[Any, str, Any, Any]]:
    """The parameter print's templates, one fill per Logger each caller hands (B.6 (i-a), 3.15.33): a caller whose
    loggers are not known, a list not complete, or no record at all gives one fill with no logger, each named."""
    def none_fill(why: str) -> list[tuple[Any, str, Any, Any]]:
        return [(t, why, None, None) for t in fill(p.template, None, carried)]
    handed = handed_of(p, param) if handed_of is not None else None
    if handed is None:
        return none_fill("parameter: no handed record, one fill with no logger")
    # the keys the list rests on where a held premise's rule dropped its last stops (HandedLoggers.premises): every
    # per-caller placement rests on them too (R1174)
    listed = " (list complete through " + ", ".join(handed.premises) + ")" if handed.premises else ""
    out: list[tuple[Any, str, Any, Any]] = []
    for caller in handed.callers:
        if caller.loggers is None:
            out += none_fill("parameter: caller's loggers not known (" + ", ".join(caller.reasons) + ")" + listed)
            continue
        for key in caller.loggers:
            made = logger_of(key) if logger_of is not None else None
            why = "parameter: caller" + ("" if made is not None else ", its Logger not held")
            if caller.premises:
                why += " (premises " + ", ".join(caller.premises) + ")"
            out += [(t, why + listed, caller.caller_site, key) for t in fill(p.template, made, carried)]
    if not handed.complete:
        out += none_fill("parameter: callers not complete (" + ", ".join(handed.stops) + ")")
    return out


def _texts(first: str, continuation: Sequence[str]) -> tuple[str, str | None]:
    """The record's whole message, and the message up to its first traceback block (None where none begins): a
    block begins at a line that starts with the header or ends in it, the message included (R-c's rule)."""
    whole = "\n".join([first, *continuation])
    if first.rstrip().endswith(TRACEBACK):
        return whole, first[: first.rstrip().rfind(TRACEBACK)].rstrip()
    for i, line in enumerate(continuation):
        if line.startswith(TRACEBACK) or line.rstrip().endswith(TRACEBACK):
            head = line[: line.rstrip().rfind(TRACEBACK)].rstrip() if not line.startswith(TRACEBACK) else ""
            return whole, "\n".join([first, *continuation[:i], *([head] if head else [])])
    return whole, None
