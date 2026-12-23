"""ASK (design B.12), increment A1: the log asks for expected prints (designs 3.15.99, 3.15.14; the auditor's R1558).

For each expected print site that no record placed (DRIVER hands them: PATH's must_show ``before`` less PLACE's
placed sites), one log ask per file the map says the print may land in:

- the body is the harness's ask form (fieldtest record.py's ASK_KEYS, H1 part 2, unchanged by the contract's 4):
  ``{name, service, machine, strings, window, whole_records}``.  ``service`` is "unsettled" and ``machine`` null:
  record.py routes an ask by its file name alone, asking every machine whose list holds the file at ask time, and
  never reads ``service`` to route it.  So one ask per file asks every group that lists it (3.15.14's "every group
  is asked"), and the harness's log-file table neither orders nor drops an ask: its rows for the file (or "no row")
  ride with the ask as the step's context;
- the strings are or-ed (record.py returns a line holding any one of them), so each template of the site gives one
  string, its most specific literal (F26): every literal is split at its line breaks, since record.py greps line by
  line and a string holding a break never matches (R1558 1), and the segment with the most non-blank text is taken
  (its length stripped, R1560), sent as written: it stands verbatim in the printed line, and its whitespace keeps
  it no less specific than the stripped text.  The strings are the union over the site's templates, sorted and
  unique.  No minimum length: a short string costs the
  harness more, never an answer, since PLACE matches each line against the whole template; each ask carries its
  shortest string's length, so the harness prices the short ones before a production round sends them (R1558 2);
- the window is the asker's, to the second: its start floored, its end raised, so the ask covers it.

A site gives no ask where there is nothing to ask by -- no non-blank literal in any of its templates, no files
answer, or an answer with no files -- and is returned as not asked with why; the step resting on it stays unknown
with no ask (B.16: "none where no ask could settle it"), so A1 adds no Code.

The files answer's premises ride with the ask as given (handlers-read for followed, stream-process for stream), and
its reasons where the files were found partly, by module or not at all (3.15.35).  Not in A1: F28's machine
narrowing, F29's line form, a parameter print's per-caller fills (P-b2): a parameter print is asked by its own
templates' literals, without a handed Logger's prefix.

The map's views are handed in, typed by Protocols that mirror the map's definitions (listed with the blobs):
``templates_of`` (the site's PrintSite records' templates), ``files_of`` (panda.logfiles' LogFilesReader.of, one
reader per fragment, R1239), ``rows_of`` (core.deployment's rows_of on the fragment) and ``literals`` (core.texts'
literals).
"""

from __future__ import annotations

import datetime
import itertools
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional, Protocol, Sequence

from bamboo.codemap.core import expr as E

#: record.py's ASK_KEYS values A1 writes: no machine (every machine whose list holds the file), the service never
#: said, whole records
SERVICE, MACHINE, WHOLE_RECORDS = "unsettled", None, True
#: Why a site gives no ask (kept for the measure; not a Code)
NO_LITERAL, NO_FILES_ANSWER, NO_FILES = "no literal", "no files answer", "files unknown"
#: The file has no row in the harness's log-file table (unknown, never "not listed"); no table at all is None
NO_ROW: tuple[()] = ()


class LogFileLike(Protocol):
    """panda.logfiles.LogFile (logfiles.py:65): a file an answer names and how it was found."""

    @property
    def file(self) -> str: ...
    @property
    def how(self) -> str: ...


class LogFilesLike(Protocol):
    """panda.logfiles.LogFiles (logfiles.py:73): the files, the premises as (key, verdict), and the reasons."""

    @property
    def files(self) -> Sequence[LogFileLike]: ...
    @property
    def premises(self) -> Sequence[tuple[str, str]]: ...
    @property
    def reasons(self) -> Sequence[str]: ...


class DeployRowLike(Protocol):
    """core.deployment.DeployRow (deployment.py:33): one (file, group) of the harness's log-file table."""

    @property
    def file(self) -> str: ...
    @property
    def group(self) -> str: ...
    @property
    def state(self) -> str: ...
    @property
    def date_taken(self) -> str: ...


@dataclass(frozen=True)
class LogAsk:
    """One log ask for an expected print: the *site* and *file* it asks, its *body* (record.py's form), the files
    answer's *premises* and *reasons*, the file's table *rows* (``NO_ROW`` where the table has none, None where no
    table was recorded), and the length of its *shortest* string."""

    site: Any
    file: str
    body: dict[str, Any]
    premises: tuple[tuple[str, str], ...]
    reasons: tuple[str, ...]
    rows: Optional[tuple[DeployRowLike, ...]]
    shortest: int


@dataclass(frozen=True)
class NotAsked:
    """A site that gives no ask, with *why* (:data:`NO_LITERAL`, :data:`NO_FILES_ANSWER`, :data:`NO_FILES`) and the
    files answer's reasons where there was one."""

    site: Any
    why: str
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class Asks:
    asks: tuple[LogAsk, ...]
    not_asked: tuple[NotAsked, ...]


def one_line_string(literals: Iterable[str]) -> Optional[str]:
    """A template's string: of its literals split at their line breaks (R1558 1), the segment whose stripped text
    is longest (R1560), the first of equal length, returned as written; None where it has no non-blank text."""
    best: Optional[str] = None
    for literal in literals:
        for segment in literal.split("\n"):
            if segment.strip() and (best is None or len(segment.strip()) > len(best.strip())):
                best = segment
    return best


def row_string(template: E.Template, holes: Iterable[E.Hole], row: str) -> Optional[str]:
    """The text that every line of *template* holds which names the row *row*, an id's text (design 3.15.143): the constant
    text before the id, from the last hole or line break, and the id, by the one of *holes*, those that name it, that has
    the longest; None where none has any, or may show the id otherwise than it is.  Not what follows the id: a value that
    is spelled by the id's digits and more would then bring no line, where a line that is brought says whose it is."""
    parts = [*template.prefix, *template.parts, *template.suffix]
    found = []
    for hole in holes:
        if hole.conversion in (None, "s") and hole.spec is None and hole.written in (None, "%s", "%d", "{}") \
                and hole.after is None:  # fmt: skip
            at = next(number for number, part in enumerate(parts) if part is hole)
            texts = itertools.takewhile(lambda one: isinstance(one, E.Literal), reversed(parts[:at]))
            before = "".join(reversed([one.text for one in texts if isinstance(one, E.Literal)]))
            found.append(before.rsplit("\n", 1)[-1].lstrip())
    return max(found, key=len) + row if any(found) else None


def _second(at: datetime.datetime, up: bool) -> str:
    whole = at.replace(microsecond=0)
    if up and whole != at:
        whole += datetime.timedelta(seconds=1)
    return f"{whole:%Y-%m-%d %H:%M:%S}"


def window_of(start: datetime.datetime, end: datetime.datetime) -> list[str]:
    """The ask's window to the second, covering [*start*, *end*]: the start floored, the end raised."""
    if start > end:
        raise ValueError(f"a window ends before it starts: {start} > {end}")
    return [_second(start, False), _second(end, True)]


def log_asks(sites: Iterable[Any], start: datetime.datetime, end: datetime.datetime, *,
             templates_of: Callable[[Any], Sequence[Any]],
             literals: Callable[[Any], Sequence[str]],
             files_of: Callable[[Any], Optional[LogFilesLike]],
             rows_of: Callable[[str], Optional[Sequence[DeployRowLike]]]) -> Asks:
    """The log asks for the expected print *sites* not placed, over the window [*start*, *end*] (module docstring),
    each site once, in the order handed."""
    window = window_of(start, end)
    asks: list[LogAsk] = []
    not_asked: list[NotAsked] = []
    rows_held: dict[str, Optional[tuple[DeployRowLike, ...]]] = {}
    for site in dict.fromkeys(sites):
        strings = sorted({one for one in (one_line_string(literals(t)) for t in templates_of(site)) if one})
        answer = files_of(site)
        if answer is None:
            not_asked.append(NotAsked(site, NO_FILES_ANSWER))
            continue
        reasons = tuple(answer.reasons)
        if not answer.files:
            not_asked.append(NotAsked(site, NO_FILES, reasons))
            continue
        if not strings:
            not_asked.append(NotAsked(site, NO_LITERAL, reasons))
            continue
        premises = tuple((str(key), str(verdict)) for key, verdict in answer.premises)
        for file in dict.fromkeys(one.file for one in answer.files):
            if file not in rows_held:
                got = rows_of(file)
                rows_held[file] = None if got is None else tuple(got)
            body = {"name": file, "service": SERVICE, "machine": MACHINE, "strings": list(strings),
                    "window": list(window), "whole_records": WHOLE_RECORDS}
            asks.append(LogAsk(site, file, body, premises, reasons, rows_held[file], min(map(len, strings))))
    return Asks(tuple(asks), tuple(not_asked))
