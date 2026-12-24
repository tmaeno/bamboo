"""RECORDS (design B.3), increments R-a (the records files, one record per ask, with Tokens) and R-c (frames).

The recording step writes one file per round (``records-r<n>.jsonl``), one JSON line per ask: the ask as the asker
wrote it, the round, the machines searched and their files, and the requests made (format: stage2-record-format.md,
with the fields the recording step added since).  This module reads those lines and nothing else: it reads no log
and asks no API (the querier never calls the API, tmaeno 2026-10-14).

A record is keyed by its ask, compared as JSON with sorted keys (:func:`key_of`).  A later round may write an ask's
record again with ``replaces: n``: that record is read instead of the ask's one record of round n, in any order; a
chain (r2 replaces 1, r3 replaces 2) reads its last.  Any other second record of an ask stops the read
(:class:`RecordsError`): which to read is not RECORDS' choice.  So does a replacement that does not replace exactly
one record (none of round n, or two), two records replacing one round, a record whose ``round`` is not its file's
number, a file not named ``records-r<n>.jsonl``, a line that is not JSON, and a record without ``ask`` or ``round``
-- each an input error, named by file and line (R1122).

Lines are the file's UTF-8 text split at "\\n" only: a record's text may hold U+2028, U+0085 and the other characters
``str.splitlines`` also splits at, raw inside a JSON string (R1122 1).

Each record line has a Token, the output contract's ``Token`` for ``source: "records"``: the question it was read
for (``q0`` or a hop's Question hash), the round, the file relative to the records directory, and ``at``, the line
number.  The value itself is never copied into a Token.

R-c (below :func:`chains`): a record's tracebacks, read as CPython prints them; PLACE places the frames.  Later
increments (the build note, records-build-note.d3.md): R-b the head cut by the map's line form, R-d what was searched
with each bound's clock.
"""

from __future__ import annotations

import datetime
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

#: a records file's name: its round is the number
RECORDS_FILE = re.compile(r"records-r(\d+)\.jsonl")
#: the output contract's Token.question: q0, or a hop's Question hash
QUESTION = re.compile(r"q0|[0-9a-f]{32}")


class RecordsError(ValueError):
    """The records cannot be read as one record per ask: an input error, not an answer."""


def key_of(ask: Mapping[str, Any]) -> str:
    """The key a record is held by: its ask as JSON with sorted keys (the recording step copies the ask unchanged)."""
    return json.dumps(ask, sort_keys=True)


@dataclass(frozen=True)
class Token:
    """Where a record line was read (the output contract's Token, ``source: "records"``)."""

    question: str
    round: int
    file: str
    at: int

    def to_json(self) -> dict[str, Any]:
        return {"source": "records", "question": self.question, "round": self.round, "file": self.file,
                "at": str(self.at)}


@dataclass(frozen=True)
class RecordLine:
    """One ask's record as the recording step wrote it, with its Token."""

    token: Token
    record: Mapping[str, Any]

    @property
    def ask(self) -> Mapping[str, Any]:
        ask: Mapping[str, Any] = self.record["ask"]
        return ask


def _round_of(path: Path) -> int:
    named = RECORDS_FILE.fullmatch(path.name)
    return int(named.group(1)) if named else -1


def records_files(root: Path) -> list[Path]:
    """The records files of a directory, by round (r10 after r9); a file given itself is read alone, and must be
    named ``records-r<n>.jsonl`` (its round is checked against its records)."""
    if not root.is_dir():
        if not RECORDS_FILE.fullmatch(root.name):
            raise RecordsError(f"{root.name}: not a records file name (records-r<n>.jsonl)")
        return [root]
    return sorted((p for p in root.iterdir() if RECORDS_FILE.fullmatch(p.name)), key=_round_of)


def _where(token: Token) -> str:
    return f"{token.file}:{token.at}"


def _lines(path: Path, base: Path, question: str) -> Iterable[RecordLine]:
    rel = path.relative_to(base).as_posix()
    file_round = _round_of(path)
    for n, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as e:
            raise RecordsError(f"{rel}:{n}: not a JSON line ({e.msg})") from None
        if not isinstance(record, dict) or "ask" not in record or not isinstance(record.get("round"), int):
            raise RecordsError(f"{rel}:{n}: a record without its ask or its round")
        if record["round"] != file_round:
            raise RecordsError(f"{rel}:{n}: round {record['round']} in the file of round {file_round}")
        yield RecordLine(Token(question, record["round"], rel, n), record)


def _one_of(got: list[RecordLine]) -> RecordLine:
    """The one record of an ask to read: each replacement drops the one record of the round it names."""
    dropped: list[RecordLine] = []
    replaced_rounds: set[int] = set()
    for r in got:
        if "replaces" not in r.record:
            continue
        n = r.record["replaces"]
        if n in replaced_rounds:
            raise RecordsError(f"{_where(r.token)}: a second record replacing round {n} of one ask")
        replaced_rounds.add(n)
        targets = [o for o in got if o is not r and o.record["round"] == n]
        if len(targets) != 1:
            raise RecordsError(f"{_where(r.token)}: replaces round {n}, which holds {len(targets)} records of the "
                               "ask, not one")
        dropped.append(targets[0])
    left = [r for r in got if not any(r is d for d in dropped)]
    if len(left) != 1:
        raise RecordsError(f"{_where((left or got)[-1].token)}: a second record for one ask: which to read is not "
                           "RECORDS' choice")
    return left[0]


def read_records(root: Path, question: str = "q0") -> dict[str, RecordLine]:
    """Every ask's one record in the records directory (or file) *root*, keyed by :func:`key_of`, read for
    *question*.  A record another record of the same ask replaces is not read; every input error (the module's
    docstring) stops the read with its file and line."""
    if not QUESTION.fullmatch(question):
        raise RecordsError(f"{question!r} is not q0 or a Question hash")
    base = root if root.is_dir() else root.parent
    by_ask: dict[str, list[RecordLine]] = {}
    for path in records_files(root):
        for line in _lines(path, base, question):
            by_ask.setdefault(key_of(line.ask), []).append(line)
    return {key: _one_of(got) for key, got in by_ask.items()}


# R-c: tracebacks.  The block's form is CPython's (the interpreter's), not PanDA's: a header line, then for each frame
# a ``File "<path>", line <n>, in <function>`` line and its source line (3.11 adds caret lines under it), then the
# exception's type and message.  A chained exception ("During handling of the above exception ..." / "The above
# exception was the direct cause ...") starts a new block.  RECORDS only reads the frames; PLACE places them (B.6,
# P-c: stmt_at) and stops `other-version` where the printed source is not the pin's (B.3 (iii)), and nothing here
# reads the corpus.  Limits, named (R1130): an exception group (3.11's "+ Exception Group Traceback", frames behind
# "| ") is not read; a stamp-less traceback in a stream file reaches the records only as a fragments count (the
# server's grep keeps a matching line with no stamp outside a kept record as head false, which the recording step
# only counts), so its frames are not read either.

TRACEBACK = "Traceback (most recent call last):"
FRAME = re.compile(r'^\s*File "(?P<path>[^"]+)", line (?P<line>\d+), in (?P<func>\S+)')
#: CPython's line for a frame repeated in a recursion, among the frames
REPEATED = re.compile(r"^\s*\[Previous line repeated \d+ more times?\]\s*$")
EXCEPTION = re.compile(r"^(?P<type>[A-Za-z_][\w.]*)(?:: (?P<message>.*))?$")
CHAINED = ("During handling of the above exception", "The above exception was the direct cause")


@dataclass(frozen=True)
class Frame:
    """One frame as the traceback printed it: no placing, no corpus read."""

    path: str
    line: int
    func: str
    source: str


@dataclass(frozen=True)
class Chain:
    """One ``Traceback (most recent call last):`` block and the exception under it ("" where the block was cut)."""

    frames: tuple[Frame, ...]
    exc_type: str
    exc_message: str


def chains(message: str, continuation: Iterable[str], cut: bool = False) -> tuple[Chain, ...]:
    """The tracebacks a record holds, read from its message and continuation lines.  A block starts at a line that
    begins with the header or ends in it: ``f"... {e}" + traceback.format_exc()`` glues the header onto the message,
    and ``f"failed: {e}\\nTraceback: {traceback.format_exc()}"`` onto a continuation line (R1130 2).  A record the
    search cut (``cut``) gives none: its block is not whole (B.3 (iii))."""
    if cut:
        return ()
    lines = [message, *continuation]
    out: list[Chain] = []
    i = 0
    def opens(line: str) -> bool:
        return line.startswith(TRACEBACK) or line.rstrip().endswith(TRACEBACK)

    while i < len(lines):
        if not opens(lines[i]):
            i += 1
            continue
        i += 1
        if i < len(lines) and opens(lines[i]):
            continue  # the header glued on and printed again on its own line: one block, not an empty one
        frames: list[Frame] = []
        while i < len(lines):
            if REPEATED.match(lines[i]):  # a recursion's repeat line sits among the frames (R1130 1)
                i += 1
                continue
            m = FRAME.match(lines[i])
            if not m:
                break
            # CPython indents a frame's line by two blanks and its source line by four; a frame whose file it could
            # not read has no source line, and the next line is a frame or the exception, not indented by four
            has_source = i + 1 < len(lines) and lines[i + 1].startswith("    ") and not FRAME.match(lines[i + 1])
            source = lines[i + 1].strip() if has_source else ""
            i += 2 if has_source else 1
            while i < len(lines) and lines[i].strip() and set(lines[i].strip()) <= {"^", "~"}:
                i += 1
            frames.append(Frame(m["path"], int(m["line"]), m["func"], source))
        exc_type, message_lines = "", []
        if i < len(lines) and not opens(lines[i]):
            m = EXCEPTION.match(lines[i])
            if m:
                exc_type = m["type"]
                message_lines.append(m["message"] or "")
                i += 1
                while (i < len(lines) and lines[i].strip() and not opens(lines[i])
                       and not lines[i].startswith(CHAINED)):
                    message_lines.append(lines[i])
                    i += 1
        out.append(Chain(tuple(frames), exc_type, "\n".join(message_lines)))
    return tuple(out)


# R-d1: what each file entry says was searched, each bound with its clock (R1119 1, R1135; the build note's R-d).
# The recording step writes covers [start, end] and, for a truncated file, per string the stretches read.  Their ends
# come from four clocks: the log host's file-system time (mtime), the recording step's own now (recorder), a log
# stamp (log), and the ask's window (db).  An mtime or recorder bound is compared with DB time as it is, on the
# assumption that the hosts' clocks keep step with the DB's (HOST_CLOCKS, not measured); a log bound reaches DB time
# only through the clock key or a pair offset (R-d2).  Nothing here compares with the window: R-d2 does.

MTIME, RECORDER, LOG = "mtime", "recorder", "log"
#: an end the record does not say: a log stamp or the recorder's now.  R-d2 reads it as a log bound (it reaches DB
#: time only through the clock key or a pair), and it rests on the host clocks too.
LOG_OR_RECORDER = "log-or-recorder"
#: the assumed premise every mtime / recorder bound rests on (R1135; its words: the output contract v0.10.10, (4))
HOST_CLOCKS = "host-clocks-in-step"
TIME_FORM = "%Y-%m-%d %H:%M:%S"
#: covers_from -> the start bound's clock; "list" is a file not read, covers null covers nothing
START_CLOCK = {"mtime": MTIME, "rotation": MTIME, "first_stamp": LOG, "unstamped": MTIME}
#: covers_to -> the end bound's clock ("either": see END_BEFORE_COVERS_TO)
END_CLOCK = {"rotation": MTIME, "end_stamp": LOG, "asked": RECORDER, "either": LOG_OR_RECORDER}
#: a record written before covers_to existed (the recording step's 48db44a3, 2026-11-02): the end its covers_from
#: implies, as window_covers wrote it then -- a whole .gz ends at its mtime; an unstamped file at the read's asked
#: time; a rotation or first_stamp file at the stamp its read stopped before or at the asked time, which the record
#: does not tell apart ("either").  Any other covers_from without covers_to is covers-unknown.
END_BEFORE_COVERS_TO = {"mtime": "rotation", "unstamped": "asked", "rotation": "either", "first_stamp": "either"}


@dataclass(frozen=True)
class Bound:
    """One end of a stretch: a time on its clock, or None where that end is open."""

    at: datetime.datetime | None
    clock: str

    @property
    def premises(self) -> tuple[str, ...]:
        return (HOST_CLOCKS,) if self.at is not None and self.clock in (MTIME, RECORDER, LOG_OR_RECORDER) else ()


@dataclass(frozen=True)
class FileSearch:
    """What one file entry of a record says was searched on one machine.  ``unsearched`` names why none of it
    counts (a machine not listed, a listed machine with no file over the window, a file not answered or not read,
    covers unknown); else ``covers`` is the file's stretch, and ``read`` (a truncated file only) the stretches read
    per string of the ask.  ``no_such_log``: the machine holds no file of the name, so there is nothing on it to
    search -- not a hole (the old door's reading of `no such log`)."""

    machine: str
    file: str
    covers: tuple[Bound, Bound] | None
    unsearched: str | None
    truncated: bool
    read: Mapping[str, tuple[tuple[Bound, Bound], ...]] | None
    no_such_log: bool = False
    #: R-d2's inputs: a rotated file's margin (the recording step's margin_s, already inside its covers end; absence
    #: ends at the mtime, R1142), a truncated file's `searched` stretches, the last returned record's stamp (the record
    #: at the largest offset; log clock; the server's record-start rule, the first 19 characters), and the asked
    #: strings some returned record holds
    margin_s: int = 0
    cut_searched: tuple[tuple[Bound, Bound], ...] | None = None
    last_head: Bound | None = None
    holds: frozenset[str] = frozenset()


def _at(text: str | None) -> datetime.datetime | None:
    return None if text is None else datetime.datetime.strptime(text[:19], TIME_FORM)


#: the server's record-start rule (processor.py _RECORD_START): a record's head begins with its stamp
RECORD_START = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")


def _read_stretches(rows: Iterable[Sequence[str | None]], covers: tuple[Bound, Bound]
                    ) -> tuple[tuple[Bound, Bound], ...]:
    """A truncated file's stretches: an end equal to a covers bound keeps that bound's clock; any other end is where
    the API's read stopped, a log stamp."""
    def bound(text: str | None, side: Bound) -> Bound:
        at = _at(text)
        return side if at == side.at else Bound(at, LOG)
    return tuple((bound(lo, covers[0]), bound(hi, covers[1])) for lo, hi in rows)


def searched(line: RecordLine) -> tuple[FileSearch, ...]:
    """Each file entry of the record, its bounds with their clocks and why it is not searched where it is not.  A
    time of another shape stops the read with the record's place (R1136 2)."""
    try:
        return _searched(line)
    except ValueError as e:
        raise RecordsError(f"{_where(line.token)}: a time of another shape ({e})") from None


def _searched(line: RecordLine) -> tuple[FileSearch, ...]:
    strings = [str(s) for s in line.ask.get("strings") or []]
    out: list[FileSearch] = []
    for machine, m in sorted((line.record.get("machines") or {}).items()):
        status = m.get("status")
        files = m.get("files") or []
        if status == "no such log":
            out.append(FileSearch(machine, "", None, None, False, None, no_such_log=True))
            continue
        if status != "listed" or not files:
            # a listed machine with no file: the window is outside every file it keeps (stage2 2: files [])
            gone = f"machine-status {status}" if status != "listed" else "not-covered"
            out.append(FileSearch(machine, "", None, gone, False, None))
            continue
        for f in files:
            why: str | None = None
            covers: tuple[Bound, Bound] | None = None
            raw = f.get("covers")
            start_clock = START_CLOCK.get(f.get("covers_from", ""))
            end_clock = END_CLOCK.get(f.get("covers_to") or END_BEFORE_COVERS_TO.get(f.get("covers_from", ""), ""))
            if f.get("status") != "answered":
                why = f"file-status {f.get('status')}"
            elif f.get("covers_from") == "list":
                why = "not-read"
            elif raw is None or start_clock is None or end_clock is None:
                why = "covers-unknown"
            else:
                covers = (Bound(_at(raw[0]), start_clock), Bound(_at(raw[1]), end_clock))
                if covers[0].at is None:
                    why = "covers-start-unknown"
            truncated = bool(f.get("truncated"))
            read = None
            cut_searched = None
            if truncated and covers is not None and isinstance(f.get("read"), dict):
                read = {s: _read_stretches(rows, covers) for s, rows in f["read"].items()}
            if truncated and covers is not None and isinstance(f.get("searched"), list):
                cut_searched = _read_stretches(f["searched"], covers)
            records = f.get("records") or []
            # the last returned record is the one at the largest offset, where the read stopped -- not the largest
            # stamp: lines of several processes may sit slightly out of stamp order (R1142 3; that residual
            # interleaving is a named limit)
            heads = [r for r in records if r.get("lines") and RECORD_START.match(r["lines"][0])]
            last = _at(max(heads, key=lambda r: int(r.get("offset") or 0))["lines"][0]) if heads else None
            holds = frozenset(s for s in strings for r in records if any(s in x for x in r.get("lines") or []))
            out.append(FileSearch(machine, f.get("file", ""), covers, why, truncated, read,
                                  margin_s=int(f.get("margin_s") or 0), cut_searched=cut_searched,
                                  last_head=Bound(last, LOG) if last else None, holds=holds))
    return tuple(out)


# R-d2: what one ask's record says was searched, per machine and asked string, in DB time (the build note's R-d).
# A bound reaches DB time by its clock: mtime and recorder as they are, naming host-clocks-in-step; log and
# log-or-recorder only through the machine's log clock key (`log_clock`, machine -> the premise key under which its
# stamps read as DB time; R-e's pair offsets come later), else the stretch it bounds is unsearched, `clock-unknown`.
# Every bound is a whole second cut down.  "Absent" is read only inside a stretch up to a second before its right end:
# the end is the stamp of the first line not read, the time just before the read was asked, or the last write seen, and
# more may have come in that second.  A read that began at a line's stamp (`first_stamp`) may have passed over lines of
# that second, so there it begins a second after.  A file holding a record of the string
# whose time cannot be placed (no log clock) is unsearched for that string as a whole: a hit somewhere in it may be
# in the window (R1119 1).  No record is read here beyond its stamp; the hits themselves are R-b's.

SECOND = datetime.timedelta(seconds=1)
Stretch = tuple[datetime.datetime, datetime.datetime]


@dataclass(frozen=True)
class Coverage:
    """One machine and one asked string of an ask's record: the stretches searched, in DB time, where a missing
    record reads as absent; the parts of the window not searched, each with its reason; the premises it rests on.
    ``nothing_to_search``: the machine holds no file of the name (`no such log`)."""

    machine: str
    string: str
    searched: tuple[Stretch, ...]
    unsearched: tuple[tuple[datetime.datetime, datetime.datetime, str], ...]
    premises: tuple[str, ...]
    nothing_to_search: bool = False


def _in_db(bound: Bound, machine: str, log_clock: Mapping[str, str]
           ) -> tuple[datetime.datetime | None, tuple[str, ...]]:
    """A bound's time in DB time and the premises it takes there; None where its clock does not reach DB time."""
    if bound.at is None:
        return None, ()
    if bound.clock in (MTIME, RECORDER):
        return bound.at, (HOST_CLOCKS,)
    key = log_clock.get(machine)
    if key is None:
        return None, ()
    return bound.at, (key, *((HOST_CLOCKS,) if bound.clock == LOG_OR_RECORDER else ()))


def _minus(window: Stretch, parts: Iterable[Stretch]) -> list[Stretch]:
    """The window less the parts (closed stretches; a gap is what lies strictly between them)."""
    gaps = [window]
    for lo, hi in sorted(parts):
        nxt: list[Stretch] = []
        for a, b in gaps:
            if hi < a or lo > b:
                nxt.append((a, b))
                continue
            if a < lo:
                nxt.append((a, lo - SECOND))
            if hi < b:
                nxt.append((hi + SECOND, b))
        gaps = [(a, b) for a, b in nxt if a <= b]
    return gaps


def _file_stretches(fs: FileSearch, string: str, log_clock: Mapping[str, str]
                    ) -> tuple[list[Stretch], list[tuple[Stretch | None, str]], set[str]]:
    """One file's searched stretches for *string* in DB time, the stretches lost and why (None: the whole file),
    and the premises.  A truncated file is read by `read`, else `searched`, else up to its last returned record --
    never to its covers end (R1136 1)."""
    assert fs.covers is not None
    lo, hi = fs.covers
    if fs.margin_s and hi.at is not None:
        # the recording step wrote the margin into covers already (covers end = this file's mtime + margin_s, the
        # next file's start being that mtime); a record stamped inside the margin was written after the rotation, so
        # it is in the next file: absence here ends at the mtime, and the overlap is the next file's own (R1142 1/2)
        hi = Bound(hi.at - datetime.timedelta(seconds=fs.margin_s), hi.clock)
    # every row's right end, whichever source it came from (read, searched, the last head), stops at that mtime: a
    # row built from the raw covers would keep mtime + margin (R1144)
    cap = hi.at if fs.margin_s and hi.at is not None else None
    if not fs.truncated:
        rows: tuple[tuple[Bound, Bound], ...] = ((lo, hi),)
    elif fs.read is not None and string in fs.read:
        rows = fs.read[string]
    elif fs.cut_searched is not None:
        rows = fs.cut_searched
    elif fs.last_head is not None:
        rows = ((lo, fs.last_head),)
    else:
        return [], [(None, "cut-nothing-returned")], set()
    if string in fs.holds and fs.machine not in log_clock:
        return [], [(None, "clock-unknown")], set()  # a hit here cannot be placed in DB time
    out: list[Stretch] = []
    lost: list[tuple[Stretch | None, str]] = []
    premises: set[str] = set()
    for a, b in rows:
        da, pa = _in_db(a, fs.machine, log_clock)
        db, pb = _in_db(b, fs.machine, log_clock)
        if da is None or db is None:
            lost.append((None, "clock-unknown"))
            continue
        if a.clock == LOG and a == lo:
            da += SECOND
        premises.update(pa + pb)
        if cap is not None and db > cap:
            db = cap
            premises.add(HOST_CLOCKS)
        if da <= db - SECOND:
            out.append((da, db - SECOND))
    return out, lost, premises


def coverage(line: RecordLine, log_clock: Mapping[str, str] | None = None) -> tuple[Coverage, ...]:
    """Per machine and asked string, what the record says was searched over the ask's window (DB time)."""
    log_clock = log_clock or {}
    window = line.ask.get("window") or [None, None]
    try:
        w_lo, w_hi = _at(window[0]), _at(window[1])
    except ValueError as e:
        raise RecordsError(f"{_where(line.token)}: a window time of another shape ({e})") from None
    if w_lo is None or w_hi is None:
        raise RecordsError(f"{_where(line.token)}: an ask without a closed window")
    strings = [str(s) for s in line.ask.get("strings") or []]
    by_machine: dict[str, list[FileSearch]] = {}
    for fs in searched(line):
        by_machine.setdefault(fs.machine, []).append(fs)
    out: list[Coverage] = []
    for machine, files in sorted(by_machine.items()):
        for string in strings:
            if any(f.no_such_log for f in files):
                out.append(Coverage(machine, string, (), (), (), nothing_to_search=True))
                continue
            parts: list[Stretch] = []
            reasons: list[str] = []
            premises: set[str] = set()
            for fs in files:
                if fs.unsearched is not None or fs.covers is None:
                    reasons.append(fs.unsearched or "covers-unknown")
                    continue
                got, lost, used = _file_stretches(fs, string, log_clock)
                parts += got
                reasons += [why for _, why in lost]
                premises |= used
            gaps = _minus((w_lo, w_hi), parts)
            why = "; ".join(sorted(set(reasons))) or "not-covered"
            searched_in = tuple(sorted((max(a, w_lo), min(b, w_hi)) for a, b in parts if a <= w_hi and b >= w_lo))
            out.append(Coverage(machine, string, searched_in, tuple((a, b, why) for a, b in gaps),
                                tuple(sorted(premises))))
    return tuple(out)


# R-b: each returned record, its head cut by the map's line form (the build note's R-b; R1117, R1118, R1148).  The
# map answers per log name (`line_form_of(fragment, ask.name)`): a form, or form None with a reason -- "premise not
# holding", "stream file" (naming the stream-process premise), "no form known".  `cuts(form, line)` gives every
# split the form allows; RECORDS fixes no logger and keeps them all (PLACE narrows them by its candidates' names).
# The two map calls are handed in (`answer_of`, `cut`): DRIVER wires them to panda.view, so this module imports no
# map module.  A record's boundaries are the recording step's, as the server's grep made them: RECORDS never splits
# one again (a stamped line inside a message is a head of its own -- a phantom head the records cannot tell).

FORMED, NO_CUT, STREAM, NO_FORM = "formed", "no-cut", "stream", "no-form"
#: the line form's time text, logging's default (23 characters, milliseconds after a comma)
CUT_TIME_FORM = "%Y-%m-%d %H:%M:%S,%f"


class LineFormAnswerLike(Protocol):
    """What RECORDS reads of the map's LineFormAnswer (panda.view; checked by mypy here, wired by DRIVER)."""

    @property
    def form(self) -> Any: ...
    @property
    def premises(self) -> Sequence[tuple[str, str | None]]: ...
    @property
    def reason(self) -> str | None: ...
    @property
    def sources(self) -> Sequence[str]: ...


class CutLike(Protocol):
    """What RECORDS reads of the map's Cut (core.texts, re-exported by panda.view): every field a text."""

    @property
    def time(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def level(self) -> str: ...
    @property
    def message(self) -> str: ...


@dataclass(frozen=True)
class Record:
    """One returned record: where it was read, its head cut by the line form, its continuation."""

    token: Token
    machine: str
    file: str
    log: str
    offset: int
    head: str
    continuation: tuple[str, ...]
    cut: bool
    kind: str
    #: the head's stamp (log clock), parsed from the cut's time text; None where the head has no cut or the file has
    #: no form.  ``time_text`` keeps the text as the line form cut it.
    time: datetime.datetime | None
    #: every cut's (logger, level, message); empty where the head has no cut or the file has no form
    cuts: tuple[tuple[str, str | None, str], ...]
    #: the line form's premises as the map gives them, (key, verdict) pairs, and its sources (a stream redirect's
    #: template:line)
    premises: tuple[tuple[str, str | None], ...]
    reason: str | None
    sources: tuple[str, ...] = ()
    time_text: str | None = None


def records(line: RecordLine, answer_of: Callable[[str], LineFormAnswerLike],
            cut: Callable[[Any, str], Iterable[CutLike]]) -> tuple[Record, ...]:
    """Every returned record of the ask's line, read by its log name's line form.  ``answer_of(name)`` is the map's
    line_form_of answer (form, premises, reason); ``cut(form, head)`` its cuts (time, name, level, message)."""
    name = str(line.ask.get("name") or "")
    answer = answer_of(name)
    form = answer.form
    premises = tuple(_pair(p) for p in answer.premises or ())
    reason = answer.reason
    sources = tuple(str(s) for s in answer.sources or ())
    out: list[Record] = []
    for machine, m in sorted((line.record.get("machines") or {}).items()):
        for f in m.get("files") or []:
            for r in f.get("records") or []:
                lines = [str(x) for x in r.get("lines") or []]
                if not lines:
                    raise RecordsError(f"{_where(line.token)}: a record with no lines (offset {r.get('offset')})")
                head, rest = lines[0], tuple(lines[1:])
                time: datetime.datetime | None = None
                time_text: str | None = None
                split: tuple[tuple[str, str | None, str], ...] = ()
                if form is None:
                    kind = STREAM if reason == "stream file" else NO_FORM
                else:
                    got = list(cut(form, head))
                    if got:
                        kind = FORMED
                        time_text = got[0].time
                        try:
                            time = datetime.datetime.strptime(time_text, CUT_TIME_FORM)
                        except ValueError as e:
                            raise RecordsError(f"{_where(line.token)}: a cut time of another shape ({e})") from None
                        split = tuple((c.name, c.level, c.message) for c in got)
                    else:
                        kind = NO_CUT  # a message-only record; time, logger and level unknown, never guessed
                out.append(Record(line.token, machine, str(f.get("file", "")), name, int(r.get("offset") or 0),
                                  head, rest, bool(r.get("cut")), kind, time, split, premises, reason, sources,
                                  time_text))
    return tuple(out)


def _pair(premise: Any) -> tuple[str, str | None]:
    """A premise as (key, verdict): the map gives pairs, a verdict None where the census is not recorded -- kept
    None, never the text "None" (R1152 3); a bare key has no verdict."""
    if isinstance(premise, (tuple, list)) and len(premise) == 2:
        return str(premise[0]), None if premise[1] is None else str(premise[1])
    return str(premise), None


def no_cut_counts(recs: Iterable[Record]) -> dict[str, int]:
    """Heads with no cut, per file (R1119 3): a deployment format change or an open level shows here."""
    counts: dict[str, int] = {}
    for rec in recs:
        if rec.kind == NO_CUT:
            counts[rec.file] = counts.get(rec.file, 0) + 1
    return counts
