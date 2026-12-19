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
from typing import Any, Callable, Iterable, Protocol, Sequence

from bamboo.querier.logrecords import Record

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
