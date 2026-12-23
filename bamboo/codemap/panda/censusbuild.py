"""The stamp's censuses for a PanDA build (core.census; spec 1.5 / 11.1, M1 step 4a; the auditor's R530 / R532 / R533):
the five censuses the logger stage already runs, each with its forms, boundary, hits and the verdicts of the premises
resting on it -- :func:`stamps` records what the build read --, and the table facts' (M1 step 5a), the one census run
here: :func:`table_fact_hits`, which the plugin's prepare runs, refusing a pin with a hit."""

from __future__ import annotations

import ast
import hashlib
from collections import Counter
from pathlib import Path
from typing import Collection, Iterable, Optional, Sequence

from bamboo.codemap.core import census as C
from bamboo.codemap.core import keys as K
from bamboo.codemap.core import prints as P
from bamboo.codemap.core import unheld as U
from bamboo.codemap.core.declared import NONLOCAL_STORE_FORMS
from bamboo.codemap.core.instancestores import FORMS as INSTANCE_STORE_FORMS
from bamboo.codemap.core.instancestores import InstanceStores
from bamboo.codemap.core.keys import Corpus, Module
from bamboo.codemap.core.rebound import MODULE_STORE_FORMS, ModuleStore
from bamboo.codemap.panda import loggers as L
from bamboo.codemap.panda import premises as premises_mod
from bamboo.codemap.panda.loggerbuild import (
    CHOSEN_NAME_ALL_FORMS,
    PROFILE_FORMS,
    SUFFIX_MAKER_FORMS,
)

Hit = tuple[Module, int, str]

#: The pandacommon files the table facts were read from, and the git blob of each version read -- every commit
#: d02ea2d..41295a0 of panda-common holds the first of each, so the stamp's range (4b) and these agree (R570 2); the
#: second are 0.1.13's (499ebda), where the logging over HTTP is gone, of which no table fact speaks, and getLogger
#: gives a logger that has a handler as it is, where it added one at every call: the file rule's condition.
FACT_SOURCES: dict[str, tuple[str, ...]] = {
    "pandacommon/pandalogger/PandaLogger.py": (
        "cceb261e0bbfac11aa651f004450689c15313074", "34143a23f6e97240821e833eb6a60cf222c2bf37"),
    "pandacommon/pandalogger/LogWrapper.py": (
        "cb2533663003b992efdb84110d27d94048bbcf7f", "28c22bc184c70b1a52575e89d8f6da7da0ecbe33"),
    "pandacommon/pandalogger/logger_utils.py": ("731e885b2b80795579c4172150de0d2afb9b2bcf",),
}  # fmt: skip
#: Each table fact's sources: the files whose code the fact describes (make_logger's wraps a LogWrapper).
FACT_FILES: dict[str, tuple[str, ...]] = {
    C.PANDALOGGER_FILE_RULE: ("pandacommon/pandalogger/PandaLogger.py",),
    C.PANDALOGGER_LINE_FORM: ("pandacommon/pandalogger/PandaLogger.py",),
    C.PANDALOGGER_LOGGER_NAMES: ("pandacommon/pandalogger/PandaLogger.py", "pandacommon/pandalogger/logger_utils.py"),
    **{f"LogWrapper:{fact}": ("pandacommon/pandalogger/LogWrapper.py",)
       for fact in ("wrapped-name", "none-prints-nothing")},
    **{f"make_logger:{fact}": ("pandacommon/pandalogger/logger_utils.py", "pandacommon/pandalogger/LogWrapper.py")
       for fact in ("wrapped-name", "none-prints-nothing")},
}  # fmt: skip
TABLE_FACT_FORMS = ("blob differs", "file missing")
#: The write-premises census's forms (panda.premises), one per premise.
WRITE_FORMS = premises_mod.FORMS
#: The level-names census's forms (v0.45.13, R1117 6): an addLevelName call; a ``.log(`` call whose level is not one of
#: logging's constants (``logging.INFO`` or a bare ``INFO``) -- math's, cmath's and numpy's log are not a logger's.
LEVEL_NAME_FORMS = ("addLevelName", "log at an unnamed level", "level table store")
#: logging's level tables (R1129): a store into one, by subscript or .update, renames or adds a level.
_LEVEL_TABLES = frozenset({"_levelToName", "_nameToLevel"})
_LOGGING_LEVELS = frozenset({"CRITICAL", "FATAL", "ERROR", "WARNING", "WARN", "INFO", "DEBUG"})
_NOT_LOGGERS = frozenset({"math", "cmath", "numpy", "np"})


def level_name_hits(trees: Iterable[tuple[Module, ast.AST]]) -> list[Hit]:
    """The level-names census over *trees* (the corpus and the walked-past files): each call that may make a line's
    level name one logging does not give -- addLevelName, ``.log(level, ...)`` with a level that is not one of
    logging's constants, a store into logging's level tables (``_levelToName`` / ``_nameToLevel``, by subscript or
    ``.update``; R1129).  A hit opens the line form's level hole (premise standard-level-names); what the census
    cannot see is its boundary (a library in the process, a computed name, exec, a log method called through another
    name)."""
    found: list[Hit] = []
    for module, tree in trees:
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else None
            if name == "addLevelName":
                found.append((module, node.lineno, LEVEL_NAME_FORMS[0]))
            elif name == "update" and isinstance(func, ast.Attribute) and _level_table(func.value):
                found.append((module, node.lineno, LEVEL_NAME_FORMS[2]))
            elif name == "log" and isinstance(func, ast.Attribute):
                if isinstance(func.value, ast.Name) and func.value.id in _NOT_LOGGERS:
                    continue
                level = node.args[0] if node.args else None
                named = (isinstance(level, ast.Attribute) and isinstance(level.value, ast.Name)
                         and level.value.id == "logging" and level.attr in _LOGGING_LEVELS) or \
                        (isinstance(level, ast.Name) and level.id in _LOGGING_LEVELS)  # fmt: skip
                if not named:
                    found.append((module, node.lineno, LEVEL_NAME_FORMS[1]))
        for node in ast.walk(tree):
            targets = node.targets if isinstance(node, ast.Assign) else \
                [node.target] if isinstance(node, (ast.AugAssign, ast.AnnAssign)) else \
                node.targets if isinstance(node, ast.Delete) else []  # fmt: skip
            for target in targets:
                if isinstance(target, ast.Subscript) and _level_table(target.value):
                    found.append((module, getattr(node, "lineno", 0), LEVEL_NAME_FORMS[2]))
    return sorted(found, key=lambda one: (one[0].path, one[1], one[2]))


def _level_table(node: ast.expr) -> bool:
    """Whether *node* names one of logging's level tables (``logging._levelToName``, a bare ``_nameToLevel``)."""
    return (isinstance(node, ast.Attribute) and node.attr in _LEVEL_TABLES) or \
        (isinstance(node, ast.Name) and node.id in _LEVEL_TABLES)  # fmt: skip


#: The Logger kinds whose readings rest on FACT_SOURCES' code (R578 (a)): a table maker whose MAKERS row is read from
#: one of those files (LogWrapper, make_logger, PandaLogger's getLogger, setup_logger), and a kind whose methods are
#: LogWrapper's table (create_tagged_logger's Loggers are LogWrappers).  Not the standard library's getLogger, nor
#: MsgWrapper, whose body the build reads.  A receiver mypy types as LogWrapper needs pandacommon among the sources (the
#: build's mypy reads no site-packages), so a build reading no pandacommon holds such a reading only through these.
FACT_KINDS = frozenset(kind for kind, facts in L.MAKERS.items()
                       if facts.where == L.TABLE and facts.path in FACT_SOURCES) \
    | frozenset(kind for kind, table in L.METHODS_OF_KIND.items() if table is L.LOGWRAPPER_METHODS)  # fmt: skip


def table_fact_hits(pandacommon: Optional[Path], corpus: Corpus) -> Optional[list[Hit]]:
    """The table facts' source files whose blob in the pin is none of those the facts were read from, or that the
    pin's pandacommon lacks: each breaks the facts read from it (R570 2).  *pandacommon*: the package's directory in
    the pin; None where the build reads no pandacommon -- the census did not run, and its name is left out of the
    stamp (a fixture's build)."""
    if pandacommon is None:
        return None
    found: list[Hit] = []
    for path, blobs in FACT_SOURCES.items():
        held = Path(pandacommon).parent / path
        if not held.is_file():
            found.append((Module(corpus, path), 0, "file missing"))
            continue
        data = held.read_bytes()
        if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() not in blobs:
            found.append((Module(corpus, path), 0, "blob differs"))
    return found


class TableFactsBroken(ValueError):
    """The pin's pandacommon is not the code the table facts were read from: the build refuses the pin (R575 (A)).
    Every fact read from those files would be broken -- the five premises the records name, and the table makers'
    other facts no premise names (loggers.MAKERS: the logger argument, the marks and their form, the clock; LogWrapper's
    seeMem) --, so no record built on them stands.  A file the pin's pandacommon lacks is refused alike: the code
    the facts describe moved."""

    def __init__(self, hits: Sequence[Hit]) -> None:
        self.hits = tuple(hits)
        super().__init__("the pin's pandacommon is not the code the table facts were read from (re-read the facts, "
                         "then FACT_SOURCES): " + "; ".join(f"{module.path}: {form}" for module, _, form in hits))


def refuse_broken_facts(hits: Optional[Sequence[Hit]]) -> None:
    """Raise :class:`TableFactsBroken` where :func:`table_fact_hits` found any; a census that did not run (None) or
    found none passes."""
    if hits:
        raise TableFactsBroken(hits)


class TableFactsUnchecked(ValueError):
    """A build that reads no pandacommon made a Logger of a :data:`FACT_KINDS` kind: its readings rest on table facts
    no census checked, some of them under no premise key (the logger argument, the marks, the clock, seeMem's place), so
    a reader's fail-closed rule cannot reach them -- the build refuses (R578 (a)).  A dump without table-facts holds no
    Logger of these kinds."""

    def __init__(self, kinds: dict[str, int]) -> None:
        self.kinds = dict(kinds)
        super().__init__("the build reads no pandacommon, yet makes Loggers whose readings rest on its code, unchecked "
                         "(build on a source root holding pandacommon): "
                         + ", ".join(f"{kind} {count}" for kind, count in sorted(kinds.items())))


def refuse_unchecked_kinds(hits: Optional[Sequence[Hit]], loggers: Iterable[L.Logger]) -> None:
    """Raise :class:`TableFactsUnchecked` where the table facts' census did not run (*hits* None: no pandacommon read)
    and some Logger is of a :data:`FACT_KINDS` kind; a census that ran passes (:func:`refuse_broken_facts` has refused
    any hit), and so does a build whose Loggers are all of other kinds."""
    if hits is not None:
        return
    kinds = Counter(one.kind for one in loggers if one.kind in FACT_KINDS)
    if kinds:
        raise TableFactsUnchecked(dict(kinds))


class NestedNonlocalStores(ValueError):
    """A function stores to a variable it declares ``nonlocal``: the build refuses (M1 step 5a-3; R622).  The readers
    of pathcond's bindings take a nested scope's store as that scope's own and place a binding by its site, while this
    one writes the enclosing function's variable at each call of the nested function -- so they would narrow.  The flow
    view stops such reads (scope-not-read); the AST readers rest on this census being empty."""

    def __init__(self, hits: Sequence[Hit]) -> None:
        self.hits = tuple(hits)
        super().__init__("a nested scope stores to a variable it declares nonlocal; the map's AST readers do not read "
                         "such a write (design it against this case): "
                         + "; ".join(f"{module.path}:{line}" for module, line, _form in hits))


def refuse_nested_nonlocal_stores(hits: Sequence[Hit]) -> None:
    """Raise :class:`NestedNonlocalStores` where the census nested-nonlocal-stores found any; none passes."""
    if hits:
        raise NestedNonlocalStores(hits)


def _hits(found: Sequence[Hit]) -> tuple[dict[str, object], ...]:
    return tuple({"module": module.path, "line": line, "form": form} for module, line, form in found)


def _verdict(key: str, broken: bool) -> C.Verdict:
    return C.Verdict(key, C.BROKEN if broken else C.HOLDS)


def stamps(profile_turns: Sequence[Hit], suffix_hits: Sequence[Hit], suffix_makers_read: bool,
           corpus_loads: Sequence[Hit], past_loads: Sequence[Hit], wsgi: Collection[str],
           module_stores: Sequence[ModuleStore], writers: Sequence[P.UnreadWriter],
           table_hits: Optional[Sequence[Hit]], unheld: Sequence[U.Unheld], *,
           nonlocal_stores: Sequence[Hit], level_names: Sequence[Hit],
           instances: InstanceStores,
           write_premises: Sequence[premises_mod.Premise],
           handlers: Optional[C.CensusStamp],
           sources: Optional[C.CensusStamp]) -> list[C.CensusStamp]:  # fmt: skip
    """The censuses of one build, in :data:`core.census.NAMES`' order.

    - memory-profile-turns (P: memory-profiling-off, broken by any hit);
    - suffix-makers ((b): suffix-makers-read, broken by a hit the build does not read as a maker call --
      LoggerBuilder.suffix_makers_read);
    - chosen-name-loads (module-name, broken by any hit in the corpus or a walked-past file; the WSGI scripts are its
      named exception, written as ``named``);
    - module-stores, each hit with its target, name and whether its value is read, and the record premise
      module-stores-seen: holds where the census ran -- an unread store is already a stand-in where read, and what the
      census cannot see is its boundary (R532 3, R545);
    - unread-writers (counted by form; the records are the dump's unread_writers), no premise: step 5 counts a file
      write to a path it does not know for every file (the harness's E1, R539);
    - table-facts (the pandacommon files the table facts describe, against the blobs they were read from): each fact
      broken where one of its files is a hit (R570 2) -- a build refuses a pin with any (:func:`refuse_broken_facts`),
      so a dump's are holds; left out where the census did not run (*table_hits* None: no pandacommon read);
    - unheld-references (core.unheld; M1 step 5a-2): the hits on every corpus definition, each with its definition --
      what Sites.callers_of stops a definition's list on, for every reader (R586) -- and the record premise
      callers-seen: holds where the census ran -- a hit already stops every list naming it, and what the census
      cannot see is its boundary (R580);
    - nested-nonlocal-stores (M1 step 5a-3; R622): a function storing to a variable it declares nonlocal; no premise --
      the build refuses any (:func:`refuse_nested_nonlocal_stores`), so a dump's count is 0.  *nonlocal_stores* is
      required: a caller that does not run the census says so by no default;
    - level-names (v0.45.13, :func:`level_name_hits`): standard-level-names, broken by any hit -- the line form's
      level hole is then open (logfiles.line_form_of); *level_names* is required alike;
    - instance-stores (design_iss d4, core.instancestores): every hit with its marks, and the record premise
      instance-stores-seen: holds where the census ran -- a hit already stops every attribute step it may reach (the
      attribute stop), and what the census cannot see is its boundary; *instances* is required alike;
    - write-premises (v0.45.32, :func:`write_premises_stamp`): the premises writers_of rests on, *write_premises*,
      required alike; left out where the build checked none (its premises then unknown);
    - logger-handlers (M1b, panda.handlerbuild.stamp): *handlers*, required alike, None where it did not run;
    - logger-sources (M1c, panda.loggerreach.stamp): *sources*, alike.

    The last of NAMES, uncalled-code (v0.45.43, panda.uncalledcode), is not made here: it is over the tables whose past
    the build's histories keep, and the plugin appends it once those are built."""
    loads = [*corpus_loads, *past_loads]
    stores = tuple({"module": one.module.path, "line": one.line, "form": one.form, "target": one.target,
                    "name": one.name, "value_read": one.value is not None} for one in module_stores)  # fmt: skip
    by_form = dict(sorted(Counter(one.form for one in writers).items()))
    made = [
        C.CensusStamp(C.MEMORY_PROFILE_TURNS, C.OVER[C.MEMORY_PROFILE_TURNS], PROFILE_FORMS,
                      C.BOUNDARIES[C.MEMORY_PROFILE_TURNS], len(profile_turns), _hits(profile_turns),
                      premises=(_verdict(C.MEMORY_PROFILING_OFF, bool(profile_turns)),)),
        C.CensusStamp(C.SUFFIX_MAKERS, C.OVER[C.SUFFIX_MAKERS], SUFFIX_MAKER_FORMS, C.BOUNDARIES[C.SUFFIX_MAKERS],
                      len(suffix_hits), _hits(suffix_hits),
                      premises=(_verdict(C.SUFFIX_MAKERS_READ, not suffix_makers_read),)),
        C.CensusStamp(C.CHOSEN_NAME_LOADS, C.OVER[C.CHOSEN_NAME_LOADS], CHOSEN_NAME_ALL_FORMS,
                      C.BOUNDARIES[C.CHOSEN_NAME_LOADS], len(loads), _hits(loads), named=tuple(sorted(wsgi)),
                      premises=(_verdict(C.MODULE_NAME, bool(loads)),)),
        C.CensusStamp(C.MODULE_STORES, C.OVER[C.MODULE_STORES], MODULE_STORE_FORMS, C.BOUNDARIES[C.MODULE_STORES],
                      len(stores), stores, premises=(C.Verdict(C.MODULE_STORES_SEEN, C.HOLDS),)),
        C.CensusStamp(C.UNREAD_WRITERS, C.OVER[C.UNREAD_WRITERS], P.UNREAD_FORMS, C.BOUNDARIES[C.UNREAD_WRITERS],
                      len(writers), by_form=by_form),
    ]  # fmt: skip
    if table_hits is not None:
        broken = {one[0].path for one in table_hits}
        made.append(C.CensusStamp(C.TABLE_FACTS, C.OVER[C.TABLE_FACTS], TABLE_FACT_FORMS, C.BOUNDARIES[C.TABLE_FACTS],
                                  len(table_hits), _hits(table_hits),
                                  premises=tuple(_verdict(key, bool(broken & set(files)))
                                                 for key, files in FACT_FILES.items())))  # fmt: skip
    made.append(C.CensusStamp(C.UNHELD_REFERENCES, C.OVER[C.UNHELD_REFERENCES], U.FORMS,
                              C.BOUNDARIES[C.UNHELD_REFERENCES], len(unheld), U.hits_json(unheld, K.to_json),
                              premises=(C.Verdict(C.CALLERS_SEEN, C.HOLDS),)))  # fmt: skip
    made.append(C.CensusStamp(C.NESTED_NONLOCAL_STORES, C.OVER[C.NESTED_NONLOCAL_STORES], NONLOCAL_STORE_FORMS,
                              C.BOUNDARIES[C.NESTED_NONLOCAL_STORES], len(nonlocal_stores),
                              _hits(nonlocal_stores)))  # fmt: skip
    made.append(C.CensusStamp(C.LEVEL_NAMES, C.OVER[C.LEVEL_NAMES], LEVEL_NAME_FORMS, C.BOUNDARIES[C.LEVEL_NAMES],
                              len(level_names), _hits(level_names),
                              premises=(_verdict(C.STANDARD_LEVEL_NAMES, bool(level_names)),)))  # fmt: skip
    made.append(instance_stores_stamp(instances))
    if write_premises:
        made.append(write_premises_stamp(write_premises))
    if handlers is not None:
        made.append(handlers)
    if sources is not None:
        made.append(sources)
    return made


def instance_stores_stamp(instances: InstanceStores) -> C.CensusStamp:
    """The instance-stores census as the stamp records it, with its premise's verdict (instance-stores-seen holds: the
    census reads every store by its form, its boundary named)."""
    return C.CensusStamp(C.INSTANCE_STORES, C.OVER[C.INSTANCE_STORES], INSTANCE_STORE_FORMS,
                         C.BOUNDARIES[C.INSTANCE_STORES], len(instances.hits), tuple(instances.hits),
                         premises=(C.Verdict(C.INSTANCE_STORES_SEEN, C.HOLDS),))  # fmt: skip


def write_premises_stamp(premises: Sequence[premises_mod.Premise]) -> C.CensusStamp:
    """The write-premises census as the stamp records it (v0.45.32; R1622, R1627 4), made from the same records as
    MapFragment.write_premises, which keep the hits: each premise's verdict, and its hits' count by the premise's form.
    The count is no count of breaches: plugin-interface holds with its one site.  A broken verdict widens no record:
    writers_of says of each attribute what the hits may write."""
    held = {one.premise: one for one in premises}
    by_form = {form: len(held[key].hits) for key, form in zip(C.WRITE_PREMISE_KEYS, WRITE_FORMS, strict=True)}
    return C.CensusStamp(C.WRITE_PREMISES, C.OVER[C.WRITE_PREMISES], WRITE_FORMS, C.BOUNDARIES[C.WRITE_PREMISES],
                         sum(by_form.values()), by_form={form: n for form, n in by_form.items() if n},
                         premises=tuple(_verdict(key, held[key].state != "holds")
                                        for key in C.WRITE_PREMISE_KEYS))  # fmt: skip
