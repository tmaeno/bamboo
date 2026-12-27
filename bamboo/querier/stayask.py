"""The log asks of a stay (design 3.15.143), and what their answers say was searched.

What the reading of a stay wants is the lines of a few prints, over the row's whole life: the recorder's, those of the
defs by whose lines a pass can be shown to have made the row (stayed.Recorders.looked_for), and those that tell of the
writes excepted from the history's word (aside.Asides.looked_for).

- **By the row.**  Each print is asked for by a text that every line of it for the row holds: the constant text before the
  id's hole and the id (ask.row_string); and where it shows a statement's binds, the id under its bind as a dict is
  printed, as a number and as a text.  Both rest on assumed.ID_DIGITS.  A print with no such text is not asked for, and
  nothing is read from its missing line.
- **By its text alone** is a print asked for that names no row (Wanted.plain): the constant text it begins with; and by
  a text that the reading gives (Wanted.texts), whatever row it is of.
- **A text that many defs' lines hold** is not asked by: one that stands within another print's.  Where the reading goes
  on without the prints that have only such a one, they are left out; where it does not, the text is asked by.
- **One ask a text and file.**  A line goes through a logger of one of the names it may have, and stands in every file
  given for that name (LogFiles.surely_in).  Which name is the run's to say, so a print is asked for in the files of them
  all.  Each text has asks of its own: one that is printed often and is cut short then leaves the others' whole.
- **What was searched** (:meth:`StayAsks.covered`) is told by the print, of its own texts in each file.  An ask that no
  record answers is not asked; one in which no machine speaks covers nothing."""

from __future__ import annotations

import datetime
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from bamboo.codemap.core.keys import SiteKey
from bamboo.querier.aims import landing_of
from bamboo.querier.ask import MACHINE, SERVICE, WHOLE_RECORDS, row_string, window_of
from bamboo.querier.assumed import ID_DIGITS
from bamboo.querier.logrecords import Coverage, RecordLine, coverage, key_of, searched
from bamboo.querier.pinviews import PinViews
from bamboo.querier.targetholds import Wanted, value_holes

#: the stated fact under which a line's stamp is the database's time, whatever its machine
LOG_CLOCK = "log-times-utc"


@dataclass(frozen=True)
class StayAsks:
    """*asks*: the body of each ask by its text and file, in the harness's form; *texts*: per print, those it is asked for
    by, and *files* those it is asked for in; *not_asked*: the prints with no text, or no known files, or that are left
    out."""

    asks: Mapping[tuple[str, str], Mapping[str, Any]]
    texts: Mapping[SiteKey, tuple[str, ...]]
    files: Mapping[SiteKey, tuple[str, ...]]
    not_asked: tuple[SiteKey, ...]

    def answered(self, read: Mapping[str, RecordLine]) -> dict[str, RecordLine]:
        """The records of these asks among *read*, by their key."""
        keys = [key_of(body) for body in self.asks.values()]
        return {key: read[key] for key in keys if key in read}

    def covered(self, read: Mapping[str, RecordLine]) -> dict[SiteKey, dict[str, list[Coverage]]]:
        """Per print and file, what *read* says was searched for the texts of the print (ran.Covered)."""
        told = {}
        for at, body in self.asks.items():
            line = read.get(key_of(body))
            if line is not None:
                clocks = dict.fromkeys((one.machine for one in searched(line)), LOG_CLOCK)
                # what is read off these lines goes by their stamps, whatever bounds the file
                told[at] = [replace(one, premises=tuple(dict.fromkeys((*one.premises, LOG_CLOCK, ID_DIGITS))))
                            for one in coverage(line, clocks)]  # fmt: skip
        # one text of a print for which no machine speaks leaves the print's file with none
        return {site: {file: [one for text in texts for one in told[text, file]] if all(told[text, file] for text in texts)
                       else [] for file in self.files[site] if all((text, file) in told for text in texts)}
                for site, texts in self.texts.items()}  # fmt: skip


def stay_asks(pin: PinViews, wanted: Iterable[Wanted], row: str, start: datetime.datetime,
              end: datetime.datetime) -> StayAsks:  # fmt: skip
    """The asks for the lines of the prints *wanted* of the row whose id's text is *row*, over [*start*, *end*]."""
    files: dict[SiteKey, tuple[str, ...]] = {}
    groups = []
    for group in wanted:
        texts = {site: _texts(pin, site, group, row) for site in dict.fromkeys((*group.holds, *group.binds, *sorted(group.plain, key=str), *group.texts))}
        for site in texts:
            landing = landing_of(pin, site)
            files[site] = () if landing is None else tuple(dict.fromkeys(
                one.file for each in landing[0].values() for one in each))  # fmt: skip
        groups.append((group.needed, texts))
    held = {text for _needed, texts in groups for each in texts.values() for text in each}
    found: dict[SiteKey, list[str]] = {}
    left = []
    for needed, texts in groups:
        wide = not needed and any(text != other and text in other for each in texts.values() for text in each for other in held)
        for site, each in texts.items():
            if wide or not each or not files[site]:
                left.append(site)
            else:
                found.setdefault(site, []).extend(each)
    window = window_of(start, end)
    asked = {site: tuple(dict.fromkeys(texts)) for site, texts in found.items()}
    return StayAsks({(text, file): {"name": file, "service": SERVICE, "machine": MACHINE, "strings": [text], "window": window,
                                    "whole_records": WHOLE_RECORDS} for site, texts in asked.items() for text in texts
                     for file in files[site]}, asked, {site: files[site] for site in asked},
                    tuple(one for one in dict.fromkeys(left) if one not in asked))  # fmt: skip


def _texts(pin: PinViews, site: SiteKey, group: Wanted, row: str) -> list[str]:
    """The texts that every line of the print at *site* for the row *row* holds, by what *group* says of it."""
    records = pin.logs.records.get(site, ())
    found = [f"'{bind}': {quote}{row}" for bind in group.binds.get(site, ()) for quote in ("", "'")]
    for holds in group.holds.get(site, ()):
        said = [row_string(one.template, value_holes(one, holds, None), row) for one in records]
        found += [one for one in said if one is not None] if None not in said else []
    found += group.texts.get(site, ())
    if site in group.plain:
        begins = {str(getattr((*one.template.prefix, *one.template.parts, None)[0], "text", "")).strip() for one in records}
        found += begins if len(begins) == 1 and "" not in begins else []
    return list(dict.fromkeys(found))
