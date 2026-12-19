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
25bf4467 (listed with the blobs, R1162); DRIVER wires them through panda.view once step 6 publishes them.  The
only map module imported is core.expr (public since spec v0.42), for a Template's parts (R1195).  Later
increments, each under its own comment: P-b (placings: the match, per caller for a parameter print) and P-d1 (runs).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

from bamboo.codemap.core import expr as core_expr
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


class SoleFn(Protocol):
    """core/texts.py:437 sole_holes(template: E.Template, line: str, owner: object) -> frozenset[HoleKey]: the holes
    whose capture in the line is the only one the template allows -- the only ones a reader may tie a line to a row
    or group lines on (spec 7.4 v0.44.5); empty where the line does not match."""

    def __call__(self, template: Any, line: str, owner: Any) -> frozenset[Any]: ...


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
    #: the Template the text matched (the print's own or a filled one) and the holes the map's sole_holes signs for
    #: that text (P-d: runs and ties read only these; empty where no sole function was handed in)
    template: Any = None
    sole: frozenset[Any] = frozenset()


def placings(rec: Record, cands: Iterable[Candidate], match: MatchFn, fill: FillFn,
             carried: Sequence[Sequence[Any]] | None, *,
             handed_of: Callable[[PrintSiteLike, int], HandedLoggersLike | None] | None = None,
             logger_of: Callable[[Any], Any] | None = None, sole: SoleFn | None = None) -> tuple[Placed, ...]:
    """Every print a record's text matches, every cut and every template choice kept (none preferred).  A print
    whose logger is the parameter i is filled per caller (P-b2): ``handed_of(print, i)`` is the map's
    handed_loggers_of for the print's def and i, ``logger_of(key)`` the dump's Logger record for a handed SiteKey
    (a LoggerTexts: prefix, suffixes()), which filled takes as it is.  ``sole`` is the map's sole_holes, read on the
    text that matched (P-d)."""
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
                text = whole
                captures = match(template, whole, c.print.key)
                if captures is None and before is not None:
                    text = before
                    captures = match(template, before, c.print.key)
                if captures is not None:
                    signed = sole(template, text, c.print.key) if sole is not None else frozenset()
                    out.append(Placed(c.print, cut, captures, i, how, caller, handed, template, frozenset(signed)))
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


# P-d1: runs (B.6 (ii), build note problem 3).  A run is the placed lines that share a Logger's mark captures, on one
# machine and in one file: a record carries no process (the line form has no pid, the records file none), so the
# grouping rests on F39 -- a mover's passes on one machine do not interleave -- named on every run it makes.  F39
# says "no interleaving", not "one pass": a run may hold sequential passes (a retry, a later cycle), so a run reads
# "one or more passes" until a step names a pass boundary; and lines may repeat (two handlers), so a count of lines
# is no count of passes.  The mark is the Logger's, never its spelling: the captures of the prefix holes that carry a
# value (a valueless prefix hole is a hole whose value is not read -- the map's D2 "prefix not known" is one case,
# a wrapped logger's unread part or create_tagged_logger's unread method name others -- and marks nothing, hole by
# hole), compared by the Logger's key and the hole's place among the prefix's holes, only where the map's sole_holes
# signs every one of them.  A mark with any capture empty or "None" (an f-string hole whose value is None) is no
# mark: entities that print the same placeholder would merge (R1194).  A line that matches more
# than one way groups only where every placement gives one and the same mark.  No grouping by nearness in time; one
# run across files is parked (no hand step needs it).  A line with no mark is a run of its own here; P-d2's key tie
# may join it to the row's run.

#: the rule a grouped run rests on (B.6 (iii)): a mover's passes on one machine run one at a time
F39 = "F39"
#: what a grouped run says of its passes until a step names a pass boundary
ONE_OR_MORE = "one or more passes"
#: why a line is a run of its own
NO_LOGGER = "no mark: the logger is not known"
NO_MARK = "no mark: the Logger's prefix marks nothing"
NOT_SOLE = "mark not the line's only split"
EMPTY_MARK = "a mark capture empty or None"
#: captures that say the mark's value was not there: grouping on them would merge entities (R1194)
PLACEHOLDERS = frozenset({"", "None"})
DISAGREE = "placements disagree on the mark"


class HoleKeyLike(Protocol):
    """core/texts.py:223 HoleKey(template, in_prefix: bool, index: int, in_suffix: bool)."""

    @property
    def in_prefix(self) -> bool: ...
    @property
    def index(self) -> int: ...


@dataclass(frozen=True)
class Run:
    """Placed lines grouped by one Logger's mark on one machine and file, or one line alone (``alone`` says why).
    ``lines`` hold each record with its placements, in time order (a record with no time last, by offset); ``span``
    is the first and last time among them (None where none has one)."""

    machine: str
    file: str
    logger: Any
    mark: tuple[tuple[int, str], ...]
    lines: tuple[tuple[Record, tuple[Placed, ...]], ...]
    span: tuple[Any, Any] | None
    alone: str | None
    rules: tuple[str, ...]
    passes: str | None


def _mark_holes(template: Any) -> list[int]:
    """The places, among the prefix's holes (every top-level hole, valued or not, from 0, as core/texts.py's
    hole_keys numbers HoleKey.index), of the holes that carry a value (core/expr.py:190 Hole.value): the Logger's
    mark."""
    out: list[int] = []
    index = 0
    for part in getattr(template, "prefix", ()) or ():
        if not isinstance(part, core_expr.Hole):
            continue  # a Literal
        if part.value is not None:
            out.append(index)
        index += 1
    return out


def _mark_of(pl: Placed) -> tuple[Any, tuple[tuple[int, str], ...]] | str:
    """The placement's (Logger key, mark captures), or why it has none to group by."""
    logger = pl.handed if isinstance(pl.print.key.logger, int) else pl.print.key.logger
    if logger is None or logger == UNKNOWN_LOGGER:
        return NO_LOGGER
    places = _mark_holes(pl.template)
    if not places:
        return NO_MARK
    prefix: dict[int, tuple[Any, str]] = {}
    for key, value in pl.captures.items():
        hole: HoleKeyLike = key
        if hole.in_prefix:
            prefix[hole.index] = (key, value)
    caps: list[tuple[int, str]] = []
    for i in places:
        if i not in prefix or prefix[i][0] not in pl.sole:
            return NOT_SOLE
        caps.append((i, prefix[i][1]))
    if any(value in PLACEHOLDERS for _, value in caps):
        return EMPTY_MARK
    return logger, tuple(caps)


def _order(item: tuple[Record, tuple[Placed, ...]]) -> tuple[bool, Any, int]:
    rec = item[0]
    return rec.time is None, rec.time if rec.time is not None else 0, rec.offset


def runs(placed: Iterable[tuple[Record, Sequence[Placed]]]) -> tuple[Run, ...]:
    """The runs of the placed records (each record with every placement placings gave it)."""
    groups: dict[tuple[str, str, Any, tuple[tuple[int, str], ...]], list[tuple[Record, tuple[Placed, ...]]]] = {}
    alone: list[tuple[str, Record, tuple[Placed, ...]]] = []
    for rec, pls in placed:
        kept = tuple(pls)
        got = [_mark_of(pl) for pl in kept]
        marks = {m for m in got if not isinstance(m, str)}
        whys = sorted({m for m in got if isinstance(m, str)})
        if len(marks) == 1 and not whys:
            ((logger, mark),) = marks
            groups.setdefault((rec.machine, rec.file, logger, mark), []).append((rec, kept))
        else:
            alone.append((DISAGREE if marks else "; ".join(whys) or NO_MARK, rec, kept))

    def span(lines: Sequence[tuple[Record, tuple[Placed, ...]]]) -> tuple[Any, Any] | None:
        times = [rec.time for rec, _ in lines if rec.time is not None]
        return (min(times), max(times)) if times else None

    out: list[Run] = []
    for (machine, file, logger, mark), lines in groups.items():
        ordered = tuple(sorted(lines, key=_order))
        out.append(Run(machine, file, logger, mark, ordered, span(ordered), None, (F39,), ONE_OR_MORE))
    for why, rec, kept in alone:
        line = ((rec, kept),)
        out.append(Run(rec.machine, rec.file, None, (), line, span(line), why, (), None))
    return tuple(sorted(out, key=lambda r: (r.machine, r.file, _order(r.lines[0]))))
