"""What the calls into a print's function hand the parameter a PrintSite holds (M1 step 5a-2; design
x13_cx/p228/M1/step5/design_5a2.md section 1 and amendments 1 / 2, as the auditor's R575 (d) / R580 / R583 agreed
them): the build's ``handed_loggers`` records, one walk read by two readers -- log_files_of and the querier's filled().

For each (def, i) a PrintSite holds as ``{parameter: i}``, each caller :meth:`Sites.callers_of` lists hands the
argument :meth:`FlowView.arguments_at` binds to the parameter, and the logger walk (:class:`WrapsWalk`, no stop)
reads it: a caller's own parameter handed on bare is followed to its callers, counted against FORWARDS.  The entry's
loggers are the Logger keys reached where every path was followed, else null with the walk's reasons -- or ``no
argument`` where a spread fills the parameter or nothing says what does.  The list is complete where callers_of's is
and the unheld-references census found no load of the definition's name the records hold as no site; each form it
found stops it as ``reference:<form>``."""

from __future__ import annotations

from typing import Mapping, Sequence

from bamboo.codemap.core import census
from bamboo.codemap.core import prints as P
from bamboo.codemap.core.callerswatch import watch_of
from bamboo.codemap.core.flowview import FlowView, ViewError
from bamboo.codemap.core.keys import DefKey
from bamboo.codemap.core.view import Sites
from bamboo.codemap.panda.loggerbuild import UNRESOLVED, WrapsWalk

NO_ARGUMENT = "no argument"


def build(flow: FlowView, sites: Sites, walk: WrapsWalk, prints: Sequence[P.PrintSite],
          unheld: Mapping[DefKey, Sequence[str]]) -> list[P.HandedLoggers]:  # fmt: skip
    """One record per (def, parameter) *prints* hold, in (def, parameter) order; *unheld*: each definition's hit forms
    (core.unheld.by_def)."""
    pairs = sorted({(one.scope, one.key.logger) for one in prints
                    if isinstance(one.key.logger, int) and isinstance(one.scope, DefKey)},
                   key=lambda pair: (pair[0].module.path, pair[0].qualname, pair[0].ordinal, pair[1]))  # fmt: skip
    return [_record(flow, sites, walk, def_, param, unheld) for def_, param in pairs]  # type: ignore[arg-type]


def _record(flow: FlowView, sites: Sites, walk: WrapsWalk, def_: DefKey, param: int,
            unheld: Mapping[DefKey, Sequence[str]]) -> P.HandedLoggers:  # fmt: skip
    name = flow.params_of(def_)[param].name
    watch = watch_of(sites)
    with watch.record() as own:
        said = sites.callers_of(def_)
    # the record is the definition's callers list: it reads no other's, and its reader names callers-seen (design d5)
    watch.check_own(own, def_, f"the handed record of {def_.module.path}::{def_.qualname}")
    walk.read_callers.add(def_)  # the record reads the definition's callers itself
    entries: list[P.HandedCaller] = []
    for caller in said.calls:
        site = caller.site.site
        try:
            handed = flow.arguments_at(site, def_, caller.via, launched=caller.launched)
        except ViewError:
            entries.append(P.HandedCaller(site, None, (UNRESOLVED,)))
            continue
        arg = handed.get(name)
        if arg is None or arg.expr is None:
            entries.append(P.HandedCaller(site, None, (NO_ARGUMENT,)))
            continue
        with watch.record() as read:
            reached = walk.of(arg.expr)
        premises = census.record_premises(reached.through_global, reached.through_callers, reached.through_attribute)
        watch.check_record(read, premises, f"a handed entry at {site.span.module.path}:{site.span.line}")
        if reached.reasons:
            reasons = tuple(one for one in P.HANDED_REASONS if one in reached.reasons)
            entries.append(P.HandedCaller(site, None, reasons, premises))
        else:
            entries.append(P.HandedCaller(site, tuple(dict.fromkeys(reached.makers)), (), premises))
    # callers_of stops on the census's forms where the view holds them (R586); a Sites built without them gets them here
    stops = list(said.stops)
    stops.extend(stop for stop in (f"reference:{form}" for form in unheld.get(def_, ())) if stop not in stops)
    return P.HandedLoggers(def_, param, tuple(entries), not stops, tuple(stops))


def counts(records: Sequence[P.HandedLoggers]) -> dict[str, object]:
    """What the build logs: records, callers, null entries by reason, incomplete lists, stops by kind, and the entries
    whose walk read callers (callers-seen) or a module global (module-stores-seen)."""
    from collections import Counter

    entries = [one for record in records for one in record.callers]
    return {"records": len(records), "callers": len(entries),
            "null": sum(one.loggers is None for one in entries),
            "null_reasons": dict(Counter(reason for one in entries for reason in one.reasons).most_common()),
            "incomplete": sum(not record.complete for record in records),
            "stops": dict(Counter(stop.split(":", 1)[0] if not stop.startswith(("site:", "reference:")) else stop
                                  for record in records for stop in record.stops).most_common()),
            "premises": dict(Counter(key for one in entries for key in one.premises).most_common())}  # fmt: skip
