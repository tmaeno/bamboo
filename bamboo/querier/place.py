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
map modules imported are core.expr (public since spec v0.42), for a Template's parts (R1195), and core.view's frame
answer types and the frame reasons and census verdicts it publishes (spec v0.45.16, v0.45.17).  Later increments,
each under its own comment: P-b (placings: the match, per caller for a parameter print), P-d1 (runs), P-d2 (the key
tie), P-c (traceback frames) and P-e (the stops).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Optional, Protocol, Sequence

from bamboo.codemap.core import expr as core_expr
from bamboo.codemap.core.view import (
    CENSUS_ASSUMED,
    CENSUS_BROKEN,
    CENSUS_CALLERS_SEEN,
    CENSUS_HOLDS,
    CENSUS_PREMISE_KEYS,
    FRAME_OTHER_VERSION,
    FRAME_UNREAD_IN_PACKAGE,
    FrameNotPlaced,
    FramePlaced,
)
from bamboo.querier.logrecords import TRACEBACK, Chain, Frame, Record, chains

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
    """panda/loggers.py:348 Names(names: frozenset[str], premises: tuple[str, ...]), as the map's line_names (R1164;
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


#: the map's read-time view of what a Logger key's chain rests on (3.15.87): the premises of every Logger record the
#: chain from the key reads, the record itself first, then through wraps; None where the dump holds no record for it
LoggerPremisesFn = Callable[[Any], "Sequence[str] | None"]


def _binding(p: PrintSiteLike, logger_premises: LoggerPremisesFn | None) -> list[str]:
    """The keys a print's tie to its Logger rests on (3.15.87): the PrintSite's own premises (its receiver walk), then
    the premises of the Logger records its chain reads where its logger is a Logger key.  A parameter print's binding
    to a caller's Logger comes per fill (_per_caller); an unknown logger has none beyond the print's own."""
    keys = [str(k) for k in p.premises]
    logger = p.key.logger
    if logger_premises is not None and not isinstance(logger, int) and logger is not None and logger != UNKNOWN_LOGGER:
        keys += [str(k) for k in logger_premises(logger) or ()]
    return list(dict.fromkeys(keys))


def candidates(rec: Record, prints: Iterable[PrintSiteLike],
               files_of: Callable[[Any], LogFilesLike | None],
               line_names_of: Callable[[PrintKeyLike], NamesLike | None], *,
               removed: list[tuple[str, str | None]] | None = None,
               logger_premises: LoggerPremisesFn | None = None) -> tuple[Candidate, ...]:
    """The record's candidate prints, each with the cuts it keeps (B.6 (i-a)).  ``line_names_of(key)`` gives the
    names a line of the print's Logger carries -- the same kind of name as a Cut's logger.  Where a print or some of
    its cuts are dropped by the filtering files or by the names, the premises that drop rests on go into *removed*
    (R1266 1: a removal's premise must reach the answers resting on the placements left).  Both sides name the
    print's binding (3.15.87, :func:`_binding` with the map's ``logger_premises``): a candidate's premises start
    with it, and a names removal names it beside the names' keys; a files removal names the files answer's premises,
    which already hold it (log_files_of unions the PrintSite's and the chain's)."""
    out: list[Candidate] = []
    for p in prints:
        widen: list[str] = []
        bound = _binding(p, logger_premises)
        premises: list[tuple[str, str | None]] = [(k, None) for k in bound]
        answer = files_of(p.key.site)
        if answer is None:
            widen.append("files: not known")
        else:
            hows = {f.how for f in answer.files}
            if answer.files and hows <= FILTERING:
                if rec.log not in {f.file for f in answer.files}:
                    if removed is not None:
                        removed.extend(answer.premises)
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
                kept = tuple(c for c in cuts if c[0] in names.names)
                if len(kept) < len(cuts) and removed is not None:
                    removed.extend((k, None) for k in dict.fromkeys([*bound, *names.premises]))
                cuts = kept
                if not cuts:
                    continue
                premises += [(k, None) for k in names.premises]
        if p.level != UNKNOWN_LEVEL and cuts:
            cuts = tuple(c for c in cuts if c[1] == p.level)
            if not cuts:
                continue
        out.append(Candidate(p, cuts, tuple(widen), tuple(dict.fromkeys(premises))))
    return tuple(out)


class PrintIndex:
    """DRIVER's pre-filter for candidates() (R1272 1): the prints candidates() could keep for a record -- by its log
    file, its cuts' names and levels, each with "any" where the filter does not apply -- in the dump's order; and the
    premises of what the filter left out, as candidates() would have put into *removed* had it been handed every
    print.  Built once per fragment from the same files_of / line_names_of candidates() reads; each bucket's premises
    are read once.  A file bucket: the files answers' premises of the prints whose filtering files exclude the
    record's log.  A name bucket, per (log, cut name): the binding (3.15.87) and the names' premises of the prints
    that pass the file filter, have a Logger key and names, and whose names exclude that cut name (a whole drop or a
    partial narrowing alike)."""

    def __init__(self, prints: Sequence[PrintSiteLike], files_of: Callable[[Any], LogFilesLike | None],
                 line_names_of: Callable[[PrintKeyLike], NamesLike | None],
                 logger_premises: LoggerPremisesFn | None = None) -> None:
        self._order = {id(p): i for i, p in enumerate(prints)}
        self._index: dict[tuple[Any, Any, Any], list[PrintSiteLike]] = {}
        self._by_file: dict[str, list[PrintSiteLike]] = {}
        self._anywhere: list[PrintSiteLike] = []
        #: (files it keeps or None for any, the files answer's premises) per print with an answer that filters
        self._files: list[tuple[PrintSiteLike, frozenset[str] | None, tuple[tuple[str, str | None], ...]]] = []
        #: (names, the print's binding and the names' premises) per print with a Logger key and names known
        self._names: list[tuple[PrintSiteLike, frozenset[str], tuple[str, ...]]] = []
        self._file_bucket: dict[str, tuple[tuple[str, str | None], ...]] = {}
        self._name_bucket: dict[tuple[str, str], tuple[tuple[str, str | None], ...]] = {}
        self._passes: dict[str, set[int]] = {}  # per log: the prints its file filter keeps (by id)
        for p in prints:
            answer = files_of(p.key.site)
            filtering = answer is not None and bool(answer.files) and {f.how for f in answer.files} <= FILTERING
            kept = frozenset(f.file for f in answer.files) if answer is not None and filtering else None
            self._files.append((p, kept, tuple(answer.premises) if answer is not None and filtering else ()))
            logger = p.key.logger
            names = None if isinstance(logger, int) or logger is None else line_names_of(p.key)
            if names is not None:
                self._names.append((p, frozenset(names.names),
                                    tuple(dict.fromkeys([*_binding(p, logger_premises), *names.premises]))))
            level = None if p.level == UNKNOWN_LEVEL else p.level
            for file in (sorted(kept) if kept is not None else [None]):
                for name in (sorted(names.names) if names is not None and names.names else [None]):
                    self._index.setdefault((file, name, level), []).append(p)
            if kept is None:
                self._anywhere.append(p)
            else:
                for file in kept:
                    self._by_file.setdefault(file, []).append(p)

    def pool(self, rec: Record) -> list[PrintSiteLike]:
        """Every print candidates() could keep for *rec*, in the dump's order (candidates() keeps its input's)."""
        if not rec.cuts:  # no cut: no name or level filter applies
            got = self._by_file.get(rec.log, []) + self._anywhere
            return sorted(got, key=lambda p: self._order[id(p)])
        seen: set[int] = set()
        out: list[PrintSiteLike] = []
        for name, level, _ in rec.cuts:
            for file in (rec.log, None):
                for n in (name, None):
                    for lv in (level, None):
                        for p in self._index.get((file, n, lv), ()):
                            if id(p) not in seen:
                                seen.add(id(p))
                                out.append(p)
        return sorted(out, key=lambda p: self._order[id(p)])

    def removed(self, rec: Record) -> list[tuple[str, str | None]]:
        """The premises of what the filter left out for *rec*: its file bucket, then each cut name's bucket."""
        if rec.log not in self._file_bucket:
            self._file_bucket[rec.log] = tuple(dict.fromkeys(
                pair for _, kept, premises in self._files if kept is not None and rec.log not in kept
                for pair in premises))
        out = list(self._file_bucket[rec.log])
        if rec.log not in self._passes:
            self._passes[rec.log] = {id(p) for p, kept, _ in self._files if kept is None or rec.log in kept}
        passes = self._passes[rec.log]
        for name in dict.fromkeys(c[0] for c in rec.cuts or ()):
            key = (rec.log, name)
            if key not in self._name_bucket:
                self._name_bucket[key] = tuple(dict.fromkeys(
                    (k, None) for p, names, premises in self._names
                    if id(p) in passes and name not in names for k in premises))
            out += self._name_bucket[key]
        return list(dict.fromkeys(out))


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


#: A premise key with the verdict its producer gave: None where the source named the key bare (design 3.15.97).
PremisePair = tuple[str, Optional[str]]


class VerdictConflict(ValueError):
    """One non-census premise key given two different verdicts by the sources a claim rests on (R1536 2, 3.15.97):
    never a silent pick, since an "assumed" winning over None would let a claim stand that withholds."""


def union_verdicts(*groups: Iterable[PremisePair]) -> tuple[PremisePair, ...]:
    """The non-census keys of *groups* with their verdicts, each key once in order of first appearance (within a group
    too).  An equal pair again is skipped; another verdict for the same key raises :class:`VerdictConflict`, None
    included: a key a source names bare counts as None, never as no opinion (R1543 2).  A census key (core.view's
    CENSUS_PREMISE_KEYS, the imported set, never a literal list: R1523, R1544 1) is left out: DRIVER judges it by
    census_premise_of and never reads a producer's verdict for it (3.15.92), so two sources' copies of it are no
    conflict.  A premise_facts key stays under the rule: this cannot know the declared facts list, and a raise there
    fails closed (R1544 2)."""
    out: dict[str, Optional[str]] = {}
    for group in groups:
        for key, verdict in group:
            key = str(key)
            if key in CENSUS_PREMISE_KEYS:
                continue
            if key not in out:
                out[key] = verdict
            elif out[key] != verdict:
                raise VerdictConflict(f"premise {key!r} given as {out[key]!r} and as {verdict!r}")
    return tuple(out.items())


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
    #: the keys the placement rests on (R1268 2): its candidate's premises (the print's binding -- its own and its
    #: Logger chain's, 3.15.87 --, its followed files', a names narrowing's), a P-b2 fill's binding (the handed
    #: chain's, the caller's, the list's, callers-seen where complete) and, where P-b2 asked the handed Logger's line
    #: names, theirs; each once, in that order.
    #: Their verdicts stay with the Candidate (and *removed*), for the step's evidence.
    premises: tuple[str, ...] = ()
    #: the non-census keys of *premises* with the verdict their source gave (design 3.15.97): the candidate's pairs as
    #: given, a P-b2 binding's and a names narrowing's keys bare, at None; each once, in *premises*' order
    #: (union_verdicts).  A tie unions them into Tie.verdicts, so DRIVER reads a placement's "assumed" off the claim.
    verdicts: tuple[PremisePair, ...] = ()


def placings(rec: Record, cands: Iterable[Candidate], match: MatchFn, fill: FillFn,
             carried: Sequence[Sequence[Any]] | None, *,
             handed_of: Callable[[PrintSiteLike, int], HandedLoggersLike | None] | None = None,
             logger_of: Callable[[Any], Any] | None = None, sole: SoleFn | None = None,
             names_of_logger: Callable[[Any], NamesLike | None] | None = None,
             removed: list[tuple[str, str | None]] | None = None,
             logger_premises: LoggerPremisesFn | None = None) -> tuple[Placed, ...]:
    """Every print a record's text matches, every cut and every template choice kept (none preferred).  A print
    whose logger is the parameter i is filled per caller (P-b2): ``handed_of(print, i)`` is the map's
    handed_loggers_of for the print's def and i, ``logger_of(key)`` the dump's Logger record for a handed SiteKey
    (a LoggerTexts: prefix, suffixes()), which filled takes as it is.  ``sole`` is the map's sole_holes, read on the
    text that matched (P-d).  ``names_of_logger(key)`` is the map's line_names_of_logger: a per-caller fill whose
    handed Logger's line names are known is matched only on the cuts carrying one of them, the placement naming
    their premises; None, a record with no cut, or a fill with no Logger narrows nothing (B.6 (i-a), 3.15.74).  A
    fill not tried on a cut for its names puts their premises into *removed*, once per fill (R1266 1).  A fill
    drawn from the handed list names its binding (3.15.87): the handed Logger's chain (``logger_premises``), the
    caller's premises, the list's and callers-seen where the list is complete -- in the placement's premises after
    the candidate's, and, with the print's own premises, in *removed* where its names drop it.  And wherever a
    parameter print is a candidate, *removed* names what its fills' being every one rests on (the list's premises,
    callers-seen where complete; R1383 B): a fill never tried rests on it as much as one dropped."""
    out: list[Placed] = []
    for c in cands:
        logger = c.print.key.logger
        if isinstance(logger, int):
            fills, every = _per_caller(c.print, logger, fill, carried, handed_of, logger_of, logger_premises)
            if removed is not None:
                removed.extend((k, None) for k in every)
        else:
            how = "as built" if logger is not None and logger != UNKNOWN_LOGGER else "as built: logger not known"
            fills = [(c.print.template, how, None, None, ())]
        firsts: list[tuple[tuple[str, str | None, str] | None, str]] = (
            [(cut, cut[2]) for cut in c.cuts] if c.cuts else [(None, rec.head)])
        # P-b2: each handed Logger's line names, asked once per Logger key (None: not narrowed)
        named: dict[int, NamesLike | None] = {}
        if names_of_logger is not None and c.cuts:
            asked: dict[Any, NamesLike | None] = {}
            for i, (_, _, _, handed, _) in enumerate(fills):
                if handed is not None:
                    if handed not in asked:
                        asked[handed] = names_of_logger(handed)
                    named[i] = asked[handed]
        skipped: set[int] = set()
        for cut, first in firsts:
            whole, before = _texts(first, rec.continuation)
            for i, (template, how, caller, handed, bound) in enumerate(fills):
                names = named.get(i)
                if names is not None and cut is not None and cut[0] not in names.names:
                    if removed is not None and i not in skipped:
                        skipped.add(i)
                        removed.extend((k, None) for k in dict.fromkeys(
                            [*map(str, c.print.premises), *bound, *names.premises]))
                    continue
                text = whole
                captures = match(template, whole, c.print.key)
                if captures is None and before is not None:
                    text = before
                    captures = match(template, before, c.print.key)
                if captures is not None:
                    signed = sole(template, text, c.print.key) if sole is not None else frozenset()
                    own = [k for k, _ in c.premises] + list(bound) + (list(names.premises) if names is not None
                                                                      else [])
                    bare = [*bound, *(names.premises if names is not None else ())]
                    out.append(Placed(c.print, cut, captures, i, how, caller, handed, template, frozenset(signed),
                                      tuple(dict.fromkeys(own)),
                                      union_verdicts(c.premises, ((str(k), None) for k in bare))))
    return tuple(out)


def _per_caller(p: PrintSiteLike, param: int, fill: FillFn, carried: Sequence[Sequence[Any]] | None,
                handed_of: Callable[[PrintSiteLike, int], HandedLoggersLike | None] | None,
                logger_of: Callable[[Any], Any] | None,
                logger_premises: LoggerPremisesFn | None = None
                ) -> tuple[list[tuple[Any, str, Any, Any, tuple[str, ...]]], tuple[str, ...]]:
    """The parameter print's templates, one fill per Logger each caller hands (B.6 (i-a), 3.15.33): a caller whose
    loggers are not known, a list not complete, or no record at all gives one fill with no logger, each named.  Each
    fill carries its binding (3.15.87): a fill drawn from the list -- a caller's, with a Logger or the none fill of a
    caller whose loggers are not known -- the handed Logger's chain (``logger_premises``, where it has one), the
    caller's premises, the list's (HandedLoggers.premises) and callers-seen where the list is complete; the fills
    with no list behind them (no record; the none fill of a list not complete) none.  Also what the fills' being
    every one rests on (3.15.87, R1383 B): the list's premises and callers-seen where it is complete -- a fill never
    tried rests on it as much as one dropped; () where no list stands behind them."""
    def none_fill(why: str, bound: tuple[str, ...] = ()) -> list[tuple[Any, str, Any, Any, tuple[str, ...]]]:
        return [(t, why, None, None, bound) for t in fill(p.template, None, carried)]
    handed = handed_of(p, param) if handed_of is not None else None
    if handed is None:
        return none_fill("parameter: no handed record, one fill with no logger"), ()
    # the keys the list rests on where a held premise's rule dropped its last stops (HandedLoggers.premises): every
    # per-caller placement rests on them too (R1174)
    listed = " (list complete through " + ", ".join(handed.premises) + ")" if handed.premises else ""
    rests = [*map(str, handed.premises), *([CALLERS_SEEN] if handed.complete else [])]
    out: list[tuple[Any, str, Any, Any, tuple[str, ...]]] = []
    for caller in handed.callers:
        own = [str(k) for k in caller.premises]
        if caller.loggers is None:
            out += none_fill("parameter: caller's loggers not known (" + ", ".join(caller.reasons) + ")" + listed,
                             tuple(dict.fromkeys([*own, *rests])))
            continue
        for key in caller.loggers:
            made = logger_of(key) if logger_of is not None else None
            why = "parameter: caller" + ("" if made is not None else ", its Logger not held")
            if caller.premises:
                why += " (premises " + ", ".join(caller.premises) + ")"
            chain = [str(k) for k in (logger_premises(key) or ())] if logger_premises is not None else []
            bound = tuple(dict.fromkeys([*chain, *own, *rests]))
            out += [(t, why + listed, caller.caller_site, key, bound) for t in fill(p.template, made, carried)]
    if not handed.complete:
        out += none_fill("parameter: callers not complete (" + ", ".join(handed.stops) + ")")
    return out, tuple(dict.fromkeys(rests))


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
# signs every one of them.  A mark with any capture empty, "None" (an f-string hole whose value is None) or "NULL"
# (a JobSpec / FileSpec / DatasetSpec attribute holding None, which their __getattribute__ prints as "NULL") is no
# mark: entities that print the same placeholder would merge (R1194, R1217).  A line that matches more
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
EMPTY_MARK = "a mark capture empty, None or NULL"
#: captures that say the mark's value was not there: grouping on them would merge entities (R1194; "NULL", R1217:
#: JobSpec.py / FileSpec.py / DatasetSpec.py's __getattribute__ turns None into "NULL")
PLACEHOLDERS = frozenset({"", "None", "NULL"})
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
    #: the premises of the narrowings that removed a placement of any of its lines' records (R1266 1), each once
    premises: tuple[str, ...] = ()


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


def runs(placed: Iterable[tuple[Record, Sequence[Placed]]], *,
         narrowed: Mapping[Record, Sequence[str]] | None = None) -> tuple[Run, ...]:
    """The runs of the placed records (each record with every placement placings gave it).  *narrowed* gives per
    record the keys of the narrowings that removed a placement of it; a run carries, per line in order, its
    placements' own premises and those keys, each once (R1266 1, R1268 2)."""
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

    def rests(lines: Sequence[tuple[Record, tuple[Placed, ...]]]) -> tuple[str, ...]:
        # per line: its placements' own premises, then the keys of the narrowings that removed one (R1268 2)
        return tuple(dict.fromkeys(k for rec, pls in lines
                                   for k in [*(x for pl in pls for x in pl.premises), *(narrowed or {}).get(rec, ())]))

    def span(lines: Sequence[tuple[Record, tuple[Placed, ...]]]) -> tuple[Any, Any] | None:
        times = [rec.time for rec, _ in lines if rec.time is not None]
        return (min(times), max(times)) if times else None

    out: list[Run] = []
    for (machine, file, logger, mark), lines in groups.items():
        ordered = tuple(sorted(lines, key=_order))
        out.append(Run(machine, file, logger, mark, ordered, span(ordered), None, (F39,), ONE_OR_MORE,
                       rests(ordered)))
    for why, rec, kept in alone:
        line = ((rec, kept),)
        out.append(Run(rec.machine, rec.file, None, (), line, span(line), why, (), None, rests(line)))
    return tuple(sorted(out, key=lambda r: (r.machine, r.file, _order(r.lines[0]))))


# P-d2: the key tie (B.6 (ii); 3.15.1, R430 2; R1193 3).  A placed record ties to the asked row only where, in every
# placement it has, each identity column of the row's table (TableRecord.identity, as R0 reads it) is held by a sole
# hole of that placement meeting both conditions for that column: (1) every way of the hole's value ends at that
# column with no stop (ORIGIN's sources in B.18.1's static mode; handed in as `holds`, since the map's answer on the
# class of a way's end is pending, R1193 -- with none handed in, no capture ties); (2) the capture is the column's
# laid value (R0's key_values) as a print shows it -- an int's or a str's text; another type ties nothing.  A set of
# holes covering part of the identity ties to no row; a family of rows needs a rule that names it (none).  Never by
# the mark's spelling.  Within a placement each identity column takes its own hole.  A tied line with no mark joins
# the one run of its own Logger on its machine and file whose every line ties to the row -- only where every
# placement it has names that Logger (the print's, or the one handed to a parameter print), so a line of another
# component's Logger in the same file is never read as one of that Logger's passes (R1210 1); otherwise it stays a
# run of its own, still tied, saying why.

NO_IDENTITY = "the row's table names no identity column"
NOT_LAID = "an identity value is not laid"
NO_HOLDS = "condition (1) not answered: no sources rule handed in"
NOT_COVERED = "an identity column held by no sole hole of a placement"
UNPRINTABLE = "a laid identity value no print shows as one text"
NOT_PLACED = "not placed"
#: the rule a joined run rests on besides F39
KEY_TIE = "key-tie"
#: why a tied line with no mark stays a run of its own (added to its run's `alone`)
JOIN_LOGGERS = "tied, not joined: its placements name no one Logger"
JOIN_NO_HOME = "tied, not joined: no all-tied run of its Logger on its machine and file"
JOIN_SEVERAL = "tied, not joined: more than one all-tied run of its Logger on its machine and file"


class HoldsFn(Protocol):
    """Condition (1): where every way of *hole*'s value in *placed* ends at *column*, with no stop, the premises that
    rests on as (key, verdict) pairs (a tuple, possibly empty; design 3.15.96); None where it does not (R1233 1).
    DRIVER builds it from ORIGIN and the map's class answer (tieholds.TieHolds); positional only, so any function of
    three arguments serves."""

    def __call__(self, placed: Placed, hole: Any, column: Any, /) -> tuple[PremisePair, ...] | None: ...


@dataclass(frozen=True)
class Tie:
    """A placed record against the asked row: ``tied`` only where every placement holds every identity column;
    ``holes`` per placement the hole holding each column (empty where not tied); ``why`` where not tied;
    ``premises`` the keys the answer rests on, each once in order (R1233 1, R1268 2); ``verdicts`` the producers'
    verdicts for its non-census keys, the non-None ones in ``premises``' order (design 3.15.96 / 3.15.97).  DRIVER
    judges a census key by census_premise_of and a premise_facts key by the facts, and any other key by
    ``verdicts``, else None (3.15.92)."""

    record: Record
    tied: bool
    why: str | None
    holes: tuple[Mapping[Any, Any], ...]
    premises: tuple[str, ...] = ()
    verdicts: tuple[tuple[str, str], ...] = ()


def pairs_of(tied: Tie) -> list[PremisePair]:
    """A tie's keys with the verdicts it carries, None for a census key."""
    verdicts = dict(tied.verdicts)
    return [(key, verdicts.get(key)) for key in tied.premises]


def printed_text(value: Any) -> str | None:
    """The text a print shows for a laid identity value: an int's (not a bool's) or a str's; None for another type."""
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return None
    return str(value)


def tie(rec: Record, placements: Sequence[Placed], identity: Sequence[Any], laid: Any,
        holds: HoldsFn | None, *, narrowed: Sequence[PremisePair] = (),
        key_premises: Sequence[PremisePair]) -> Tie:
    """Whether *rec* ties to the row whose identity columns are *identity* (ColumnKeys) with values in *laid* (R0's
    KeyValues: ``value(column)`` a Laid or None).  *narrowed*: the (key, verdict) pairs of the narrowings that removed
    a placement of *rec* (R1266 1; PrintIndex.removed as it is).  *key_premises*: the (key, verdict) pairs the tie on
    the identity rests on, which DRIVER hands as the union of the map's identity_unique_answer over the row's family
    tables (design 3.15.91, 3.15.96); keyword-only with no default, so a DRIVER that forgets it fails with a TypeError
    instead of writing a tie without them.  The answer rests on every placement it reads and on every removal, so
    Tie.premises is the holds' premises, then each placement's own (Placed.premises), then *narrowed*, then
    *key_premises*, each once (R1268 2); a refused tie names the placements' and the narrowings' only, since no
    refusal rests on the identity being unique.  Tie.verdicts unions the same sources' pairs (union_verdicts: census
    keys out, a differing verdict raises) and keeps the non-None ones."""
    def no(why: str) -> Tie:
        pairs = union_verdicts(*(pl.verdicts for pl in placements), narrowed)
        return Tie(rec, False, why, (),
                   tuple(dict.fromkeys([*(k for pl in placements for k in pl.premises), *(k for k, _ in narrowed)])),
                   tuple((k, v) for k, v in pairs if v is not None))

    if not placements:
        return no(NOT_PLACED)
    if not identity:
        return no(NO_IDENTITY)
    texts: dict[Any, str] = {}
    for column in identity:
        got = laid.value(column)
        if got is None:
            return no(NOT_LAID)
        text = printed_text(got.value)
        if text is None:
            return no(UNPRINTABLE)
        texts[column] = text
    if holds is None:
        return no(NO_HOLDS)
    held_by: list[Mapping[Any, Any]] = []
    premises: list[str] = []
    held_pairs: list[PremisePair] = []
    for pl in placements:
        covered: dict[Any, Any] = {}
        for column, text in texts.items():
            for hole, capture in pl.captures.items():
                if hole not in pl.sole or capture != text or hole in covered.values():
                    continue
                held = holds(pl, hole, column)
                if held is not None:
                    covered[column] = hole
                    held_pairs += held
                    premises += [key for key in dict.fromkeys(k for k, _ in held) if key not in premises]
                    break
        if len(covered) != len(texts):
            return no(NOT_COVERED)
        held_by.append(covered)
    own = [key for pl in placements for key in pl.premises]
    rest = [*own, *(k for k, _ in narrowed), *(k for k, _ in key_premises)]
    premises += [key for key in dict.fromkeys(rest) if key not in premises]
    pairs = union_verdicts(held_pairs, *(pl.verdicts for pl in placements), narrowed, key_premises)
    return Tie(rec, True, None, tuple(held_by), tuple(premises), tuple((k, v) for k, v in pairs if v is not None))


def _logger_of(pl: Placed) -> Any:
    """The Logger key a placement's line was printed through: the print's, or the one handed to a parameter print."""
    return pl.handed if isinstance(pl.print.key.logger, int) else pl.print.key.logger


def join_tied(found: Sequence[Run], ties: Mapping[Record, Tie]) -> tuple[Run, ...]:
    """The runs with each tied line that has no mark joined to the one run of its own Logger on its machine and file
    whose every line ties (by *ties*, keyed by record); otherwise the line stays alone, its run saying why."""
    tied_runs = [r for r in found if r.alone is None and all(rec in ties and ties[rec].tied for rec, _ in r.lines)]
    joins: dict[int, list[tuple[Record, tuple[Placed, ...]]]] = {}
    joined_premises: dict[int, list[str]] = {}
    kept: list[Run] = []
    for r in found:
        if any(r is home for home in tied_runs):
            continue
        line = r.lines[0]
        tied = ties.get(line[0])
        if r.alone is None or tied is None or not tied.tied:
            kept.append(r)
            continue
        loggers = {_logger_of(pl) for pl in line[1]}
        (logger,) = loggers if len(loggers) == 1 else (None,)
        why = JOIN_LOGGERS
        if logger is not None and logger != UNKNOWN_LOGGER:
            homes = [i for i, home in enumerate(tied_runs)
                     if (home.machine, home.file, home.logger) == (r.machine, r.file, logger)]
            if len(homes) == 1:
                joins.setdefault(homes[0], []).append(line)
                joined_premises.setdefault(homes[0], []).extend(r.premises)  # the alone run's: its line's (R1268 1)
                continue
            why = JOIN_SEVERAL if homes else JOIN_NO_HOME
        kept.append(Run(r.machine, r.file, r.logger, r.mark, r.lines, r.span, f"{r.alone}; {why}", r.rules, r.passes,
                        r.premises))
    for i, home in enumerate(tied_runs):
        lines = tuple(sorted((*home.lines, *joins.get(i, [])), key=_order))
        times = [rec.time for rec, _ in lines if rec.time is not None]
        span = (min(times), max(times)) if times else None
        rules = home.rules + ((KEY_TIE,) if i in joins else ())
        premises = tuple(dict.fromkeys([*home.premises, *joined_premises.get(i, [])]))
        kept.append(Run(home.machine, home.file, home.logger, home.mark, lines, span, None, rules, home.passes,
                        premises))
    return tuple(sorted(kept, key=lambda r: (r.machine, r.file, _order(r.lines[0]))))


# P-c: traceback frames (B.6 P-c; 3.15.74 from R1190 / R1191; spec v0.45.16 11.3 FrameIndex.place).  RECORDS reads a
# record's CPython traceback blocks (chains); the map's frame view answers each frame as printed -- placed (the
# statement and scope of the code object whose printed name matched, with the two premises it rests on) or not placed
# with a closed reason.  P-c keeps each block's whole frame list in order, every frame placed or named, so a reader
# never reads two placed corpus frames as a direct call across a library frame between them.  One frame of another
# version (other-version) says the process ran other code than the pin: then no frame of the record places (every
# block of one record is one process at one print), each still named with its own answer.  P-c raises no STOP: the
# part that needs a frame stops (frame-outside-corpus, other-version) when the frame it needs does not place.  A
# record the search cut gives no blocks (RECORDS' rule).

#: the frame view's reason for a frame of other code than the pin (core.view's FRAME_OTHER_VERSION, spec v0.45.17)
OTHER_VERSION = FRAME_OTHER_VERSION


class FramesLike(Protocol):
    """core/frames.py FrameIndex.place(path, line, name, source) -> FramePlaced | FrameNotPlaced (spec v0.45.16)."""

    def place(self, path: str, line: int, name: str, source: str) -> FramePlaced | FrameNotPlaced: ...


@dataclass(frozen=True)
class FrameRead:
    """One printed frame and the map's answer; ``placed`` is False where the answer is not placed or the record is of
    another version."""

    frame: Frame
    answer: FramePlaced | FrameNotPlaced
    placed: bool


@dataclass(frozen=True)
class Block:
    """One traceback block (RECORDS' Chain) with its frames read, in the printed order."""

    chain: Chain
    frames: tuple[FrameRead, ...]


@dataclass(frozen=True)
class RecordFrames:
    """A record's blocks; ``other_version`` where some frame of it answered other-version (no frame places then);
    ``premises`` the keys the placed frames rest on, in the map's order, each once."""

    record: Record
    blocks: tuple[Block, ...]
    other_version: bool
    premises: tuple[str, ...]


def frames_of(rec: Record, index: FramesLike) -> RecordFrames:
    """Every traceback frame of *rec* read by the map's frame view (*index*: a FrameIndex on the case's pin)."""
    read: list[tuple[Chain, list[tuple[Frame, FramePlaced | FrameNotPlaced]]]] = []
    for chain in chains(rec.head, rec.continuation, rec.cut):
        read.append((chain, [(fr, index.place(fr.path, fr.line, fr.func, fr.source)) for fr in chain.frames]))
    other = any(isinstance(a, FrameNotPlaced) and a.reason == OTHER_VERSION for _, got in read for _, a in got)
    premises: list[str] = []
    blocks: list[Block] = []
    for chain, got in read:
        kept: list[FrameRead] = []
        for fr, answer in got:
            placed = isinstance(answer, FramePlaced) and not other
            if placed and isinstance(answer, FramePlaced):
                premises += [key for key in dict.fromkeys(answer.premises) if key not in premises]
            kept.append(FrameRead(fr, answer, placed))
        blocks.append(Block(chain, tuple(kept)))
    return RecordFrames(rec, tuple(blocks), other, tuple(premises))


# P-e: PLACE's stops (B.16; 3.15.75, R1219, R1221).  Each is the output contract's Code {part, form, reason}; the
# reason is a closed key and the evidence a step names beside it (writers, classes, premises) is data, for ANSWER to
# render.  line-unplaced: a record no candidate placed, its key from the map's unread_writers_of answer for the
# record's log and the record's removal premises (what PLACE's narrowings that ruled read prints out rest on;
# 3.15.84, R1353, R1354), in contract v0.10.5's order (draft 5, S14; 3.15.88, R1378): no answer -> no-map-answer;
# writers -> unread-writers; a broken premise -> broken-premise; a premise not holding, a missing verdict included
# -> assumed-premise (fail-closed); else census-boundary, naming every premise of the union with its census's
# boundary keys (S15).  None is the end of an explanation: outside-corpus, an absence claim over every corpus print's
# binding at once, is not written (every answer names module-stores-seen, whose boundary holds outside-the-pin).
# write-not-tied: a writer's placed print that P-d2 does not tie,
# reason the tie's why.  run-ambiguous: more than one run of one Logger with one mark.  A needed frame:
# unread-in-package -> PLACE/frame-outside-corpus, a record of another version -> RECORDS/other-version, each with
# the answer's detail;
# any other not-placed frame gives no Code here, and the part that needs it names its own stop (3.15.75's open item).

PLACE = "PLACE"
LINE_UNPLACED, RUN_AMBIGUOUS, WRITE_NOT_TIED, FRAME_OUTSIDE = (
    "line-unplaced", "run-ambiguous", "write-not-tied", "frame-outside-corpus")
UNREAD_WRITERS, NO_MAP_ANSWER, ASSUMED_PREMISE, BROKEN_PREMISE = (
    "unread-writers", "no-map-answer", "assumed-premise", "broken-premise")
#: no corpus writer and every premise holds: the union stands within its censuses' boundaries, which the stop names
#: (contract v0.10.5 draft 5 S14 / S15; 3.15.88).  It replaces outside-corpus and callers-boundary, never written.
CENSUS_BOUNDARY = "census-boundary"
#: spec 1.1's PremiseKey a walk that read a definition's callers stands on, as core.view publishes it (design d5)
CALLERS_SEEN = CENSUS_CALLERS_SEEN
#: core.census VERDICTS, as core.view publishes them (spec v0.45.17; R1224, R1225)
HOLDS, ASSUMED, BROKEN = CENSUS_HOLDS, CENSUS_ASSUMED, CENSUS_BROKEN
#: core.frames' reason a needed frame of a corpus package with no module answers (core.view, spec v0.45.17)
UNREAD_IN_PACKAGE = FRAME_UNREAD_IN_PACKAGE
SEVERAL_RUNS = "several runs of one Logger and mark"


class UnreadEntryLike(Protocol):
    """panda/logfiles.py:323 UnreadEntry(form, why, sites, count, files)."""

    @property
    def form(self) -> str: ...
    @property
    def why(self) -> Sequence[str]: ...
    @property
    def count(self) -> int: ...


class UnreadLike(Protocol):
    """panda/logfiles.py:342 UnreadWriters(file, writers, premises: (key, verdict)), unread_writers_of's answer."""

    @property
    def writers(self) -> Sequence[UnreadEntryLike]: ...
    @property
    def premises(self) -> Sequence[tuple[str, str]]: ...


@dataclass(frozen=True)
class Unplaced:
    """A line-unplaced stop and its evidence: the unread writers by form and count, the writers counted for every file
    by their why classes with counts (a writer counted under each class it names), the premises with verdicts, and
    for census-boundary each premise of the union with its census's boundary keys (*bounds*; None where no boundary
    was handed or the key has no census: unknown, never ()), their texts rendered at read time
    (CENSUS_BOUNDARY_TEXTS).  *premises* is the union of the answer's and the record's removal premises, each once
    in order; a removal key with no verdict (None) counts as not holds."""

    record: Record
    code: Mapping[str, str]
    writers: tuple[tuple[str, int], ...]
    classes: tuple[tuple[str, int], ...]
    premises: tuple[tuple[str, str | None], ...]
    bounds: tuple[tuple[str, tuple[str, ...] | None], ...] = ()


def _code(part: str, form: str, reason: str | None) -> dict[str, str]:
    return {"part": part, "form": form, **({"reason": reason} if reason else {})}


def line_unplaced(rec: Record, placed: Sequence[Placed], unread_of: Callable[[str], UnreadLike | None],
                  boundary_of: Callable[[str], Sequence[str] | None] | None = None,
                  removed: Sequence[tuple[str, str | None]] = ()) -> Unplaced | None:
    """The line-unplaced stop for *rec* where no placement placed it (None where one did); *unread_of(log)* is the
    map's unread_writers_of for the record's log name; *boundary_of(key)* the boundary keys of the census a premise
    rests on (core.view's census_boundary_of over the stamp through :func:`census_bounds`, as DRIVER reads it; None
    where the stamp lacks the census or the key has none), for census-boundary's evidence; *removed* the record's
    removal premises (PLACE's removed list for the record, PrintIndex.removed(rec), verdicts resolved by DRIVER where
    it can): the stop rests on both sides, the answer and the narrowings that ruled the read prints out (3.15.84)."""
    if placed:
        return None
    answer = unread_of(rec.log)
    if answer is None:
        return Unplaced(rec, _code(PLACE, LINE_UNPLACED, NO_MAP_ANSWER), (), (), ())
    answered: tuple[tuple[str, str | None], ...] = tuple((str(k), str(v)) for k, v in answer.premises)
    premises = tuple(dict.fromkeys(answered + tuple((str(k), None if v is None else str(v)) for k, v in removed)))
    writers: dict[str, int] = {}
    classes: dict[str, int] = {}
    for entry in answer.writers:
        writers[entry.form] = writers.get(entry.form, 0) + entry.count
        for why in entry.why:
            classes[why] = classes.get(why, 0) + entry.count
    verdicts = {v for _, v in premises}
    bounds: tuple[tuple[str, tuple[str, ...] | None], ...] = ()
    if writers:
        key = UNREAD_WRITERS
    elif BROKEN in verdicts:
        key = BROKEN_PREMISE
    elif verdicts - {HOLDS}:
        key = ASSUMED_PREMISE
    else:
        key = CENSUS_BOUNDARY
        bounds = tuple((k, _bound(boundary_of, k)) for k in dict.fromkeys(k for k, _ in premises))
    return Unplaced(rec, _code(PLACE, LINE_UNPLACED, key), tuple(writers.items()), tuple(classes.items()), premises,
                    bounds)


def _bound(boundary_of: Callable[[str], Sequence[str] | None] | None, key: str) -> tuple[str, ...] | None:
    """*key*'s census boundary keys, or None (not handed, no census, not recorded) -- never ()."""
    got = boundary_of(key) if boundary_of is not None else None
    return tuple(got) if got else None


def census_bounds(boundary_of: Callable[[str], Sequence[str] | None]) -> Callable[[str], tuple[str, ...] | None]:
    """DRIVER's boundary_of for line_unplaced (3.15.88, R1386 1): core.view's census_boundary_of (over the stamp)
    is asked only for a key core.view's CENSUS_PREMISE_KEYS lists; any other key has no census, so its boundary is
    None (unknown), never ().  A listed key is asked as it is, so a malformed stamp census raises rather than reading
    as unknown (the auditor's R1408 note, R1413 B)."""
    def of(key: str) -> tuple[str, ...] | None:
        if key not in CENSUS_PREMISE_KEYS:
            return None
        got = boundary_of(key)
        return tuple(got) if got else None
    return of


def write_not_tied(found: Tie) -> dict[str, str] | None:
    """The write-not-tied stop for a writer's placed print P-d2 does not tie to the row (None where it ties)."""
    return None if found.tied else _code(PLACE, WRITE_NOT_TIED, found.why)


def run_for(found: Sequence[Run], logger: Any, mark: tuple[tuple[int, str], ...]) -> Run | dict[str, str] | None:
    """The one grouped run of *logger* with *mark*; the run-ambiguous stop where more than one (another machine or
    file); None where none."""
    hits = [r for r in found if r.alone is None and r.logger == logger and r.mark == mark]
    if len(hits) > 1:
        return _code(PLACE, RUN_AMBIGUOUS, SEVERAL_RUNS)
    return hits[0] if hits else None


def frame_stop(read: FrameRead, record: RecordFrames) -> dict[str, str] | None:
    """The stop a part needing *read* (a frame of *record*) takes from P-e: PLACE/frame-outside-corpus for a frame of a
    corpus package with no module, RECORDS/other-version for a record of another version, with the answer's detail;
    None for a placed frame and for a not-placed reason no PLACE form names (the needing part names its own)."""
    if record.other_version:
        detail = next(fr.answer.detail for blk in record.blocks for fr in blk.frames
                      if isinstance(fr.answer, FrameNotPlaced) and fr.answer.reason == OTHER_VERSION)
        return _code("RECORDS", OTHER_VERSION, detail)
    if isinstance(read.answer, FrameNotPlaced) and read.answer.reason == UNREAD_IN_PACKAGE:
        return _code(PLACE, FRAME_OUTSIDE, read.answer.detail)
    return None
