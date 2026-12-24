"""The censuses a build runs and the premises resting on them, as the dump's stamp records them (spec 1.5 / 11.1 /
11.3, M1 step 4a; the auditor's R530 / R532 / R533 / R534, the querier's 779ee08b).

A census reads every file it covers (*over*) for a closed list of forms (*forms*) and cannot see what its *boundary*
names; each hit is a file, a line and a form.  A premise resting on a census has a verdict: ``holds`` (the census
found nothing against it), ``broken`` (a hit), or ``assumed`` (no census decides it; *count* says how many records
rest on it) -- none is assumed at step 4: step 5's own premises (log_files_of's followed one, the stream one) are its
producers.  A premise no reading rests on is not recorded: unread_writers_of counts a file write to a path it does
not know for every file (the harness's E1, the auditor's R539), so no premise covers unknown paths.  The build
already applies each verdict to the records -- a chosen-name hit makes every corpus file
loaded elsewhere, a memory-profiling hit widens the suffix choices, an unplaced suffix-maker hit leaves the carried
suffixes null -- so a reader never re-applies one: the stamp says why the records are as they are, for the reader to
name.  The pin a census ran on is the dump's own (derived_from, distributions, built_from's pin manifest).

"No census" apart from "census found none": a fragment with no ``censuses`` (a dump before step 4, or a build without
the logger stage) recorded none, and every premise resting on one is unknown (None); a census in the list with count
0 found none (its ``hits`` written as ``[]``, never left out); a census whose name is missing from a present list did
not run, and its premises are unknown too.  unread_writers_of (step 5) answers None where the unread-writers census is
missing, and also where any census its ``[]`` rests on is missing -- memory-profile-turns, suffix-makers and
chosen-name-loads (log_files_of follows a ``__name__`` Logger's file by a name that holds only under module-name; the
querier's 65c49e28, R544), module-stores joining at step 5 with module-stores-seen: it fails closed per census, not
only on a missing list.

Every census that matches spellings reads a constant-name getattr as the spelled attribute -- ``getattr(X, "c")`` as
``X.c``, ``getattr(X, "c")(...)`` as the call ``X.c(...)`` (the auditor's R549): what syntax shows is counted, and only
what it cannot show is named in the boundary.

A rule this names and step 5 carries (R532 3): the names and the callees read through a module global are complete
only for the stores the module-stores census sees; step 5 gives the PrintSite and wraps records the premise key
``module-stores-seen`` (an 11.1 field), and the tests hold a strict xfail for it.  Readers go through
:func:`census_of` and :func:`premise_of`, not the raw field; the texts of the keys are rendered at read time
(:data:`BOUNDARY_TEXTS`, :data:`PREMISE_TEXTS`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

#: The censuses, by name (closed).
MEMORY_PROFILE_TURNS = "memory-profile-turns"
SUFFIX_MAKERS = "suffix-makers"
CHOSEN_NAME_LOADS = "chosen-name-loads"
MODULE_STORES = "module-stores"
UNREAD_WRITERS = "unread-writers"
TABLE_FACTS = "table-facts"
UNHELD_REFERENCES = "unheld-references"
NESTED_NONLOCAL_STORES = "nested-nonlocal-stores"
#: v0.45.13 (the line form, R1117 6): a level name the standard library does not give -- an addLevelName call, a
#: ``.log(`` call whose level is not one of logging's constants.
LEVEL_NAMES = "level-names"
#: v0.45.21 (design_iss d4; R1418 - R1422): the stores into an instance a logger walk's attribute step does not read --
#: by a computed name, through the class's own attribute code, or where the walk does not read -- whose hits stop the
#: steps they may reach (core.instancestores, the attribute stop).
INSTANCE_STORES = "instance-stores"
#: v0.45.32 (R1622, R1627 4; output contract v0.10.9): the stores and table writes writers_of's records do not hold --
#: the walked-past files' and the plugin factory's (panda.premises, whose hits stay in MapFragment.write_premises).
WRITE_PREMISES = "write-premises"
#: M1b (design_m1b): every setting of a logging object -- its handlers, level, filters, propagation -- in the code
#: (panda.handlerbuild), whose unread hits leave the loggers they may reach answering partly.
LOGGER_HANDLERS = "logger-handlers"
LOGGER_SOURCES = "logger-sources"
#: v0.45.43 (R2070, R2071, R2075): the code that runs where no call is written -- a special method, a property, a
#: generator's body, a handler, an exception's ``__init__``, a module's body -- that reaches a statement writing a row,
#: and the open calls below such code by how each is closed (panda.uncalledcode).
UNCALLED_CODE = "uncalled-code"
NAMES = (MEMORY_PROFILE_TURNS, SUFFIX_MAKERS, CHOSEN_NAME_LOADS, MODULE_STORES, UNREAD_WRITERS, TABLE_FACTS,
         UNHELD_REFERENCES, NESTED_NONLOCAL_STORES, LEVEL_NAMES, INSTANCE_STORES, WRITE_PREMISES,
         LOGGER_HANDLERS, LOGGER_SOURCES, UNCALLED_CODE)  # fmt: skip

#: Which files a census reads.
OVER_CORPUS_AND_PAST = "corpus and walked past"
OVER_CORPUS = "corpus"
OVER_PAST = "walked past"
OVER = {MEMORY_PROFILE_TURNS: OVER_CORPUS_AND_PAST, SUFFIX_MAKERS: OVER_CORPUS_AND_PAST,
        CHOSEN_NAME_LOADS: OVER_CORPUS_AND_PAST, MODULE_STORES: OVER_CORPUS_AND_PAST,
        UNREAD_WRITERS: OVER_CORPUS, TABLE_FACTS: OVER_PAST, UNHELD_REFERENCES: OVER_CORPUS_AND_PAST,
        NESTED_NONLOCAL_STORES: OVER_CORPUS_AND_PAST, LEVEL_NAMES: OVER_CORPUS_AND_PAST,
        INSTANCE_STORES: OVER_CORPUS, WRITE_PREMISES: OVER_CORPUS_AND_PAST,
        LOGGER_HANDLERS: OVER_CORPUS_AND_PAST, LOGGER_SOURCES: OVER_CORPUS_AND_PAST,
        UNCALLED_CODE: OVER_CORPUS}  # fmt: skip

#: The premises, by key (closed), each with its one text: ``module-name`` is also Names' premise, and
#: panda.loggers takes its key and its text from here (core cannot import panda; R543).
MEMORY_PROFILING_OFF = "memory-profiling-off"
SUFFIX_MAKERS_READ = "suffix-makers-read"
MODULE_NAME = "module-name"
MODULE_STORES_SEEN = "module-stores-seen"
CALLERS_SEEN = "callers-seen"
INSTANCE_STORES_SEEN = "instance-stores-seen"
PANDALOGGER_FILE_RULE = "pandalogger-file-rule"
#: v0.45.13 (spec v0.44 N6 built; design_lineform d3, R1117 / R1118): the line form of PandaLogger's files, a table fact
#: read from PandaLogger.py; and the level names its level hole reads, resting on the level-names census.
PANDALOGGER_LINE_FORM = "pandalogger-line-form"
STANDARD_LEVEL_NAMES = "standard-level-names"
#: v0.45.15 (line_names, R1164 - R1166 / R1180): the names a PandaLogger logger's lines carry, a table fact.
PANDALOGGER_LOGGER_NAMES = "pandalogger-logger-names"
#: v0.45.32: the write premises (panda.premises).  Their verdicts here speak of every attribute at once, for a reader to
#: name; no record is widened by a broken one.  What a claim on one attribute rests on is writers_of's own answer: a
#: premise that holds here may still be named in its ``opened`` (plugin-interface: the classes the agent can run), and
#: one broken here may touch no attribute of it.
NO_WALKED_PAST_STORES = "no-walked-past-stores"
NO_WALKED_PAST_SQL = "no-walked-past-sql"
PLUGIN_INTERFACE = "plugin-interface"
#: M1b: the logger-handlers census's, in place of the first part of the assumed handlers-read (R1728).
HANDLER_SETTINGS_READ = "handler-settings-read"
#: v0.45.46 (R2211, R2212): the logger-handlers census's second, for a reader that orders two lines of one file.
LOG_HANDLERS_APPEND = "log-handlers-append"
LOGGERS_FOLLOWED = "loggers-followed"
#: v0.45.43: the uncalled-code census's.
UNCALLED_WRITES_NOT = "uncalled-code-writes-no-followed-row"
WRITE_PREMISE_KEYS = (NO_WALKED_PAST_STORES, NO_WALKED_PAST_SQL, PLUGIN_INTERFACE)
#: The table makers' facts a name set rests on (the wrapper's lines carry the wrapped logger's name; handed None it
#: prints nothing), by the maker: checked premises since step 5a (R570 2).
TABLE_WRAPPERS = ("LogWrapper", "make_logger")
PREMISE_TEXTS: dict[str, str] = {
    MEMORY_PROFILING_OFF: "no code the services run turns make_logger's memory profiling on (P)",
    SUFFIX_MAKERS_READ: "every LogWrapper writing the memory suffix is made in code the map reads ((b))",
    MODULE_NAME: (
        "a module's __name__ is its import name, __main__ (run as a script) or __mp_main__ (a spawn or forkserver "
        "child's entry): no code the census reads (the corpus and the files it walks past) loads a module under a "
        "chosen name (a path loader, runpy with a run name, exec with a given __name__, importlib's "
        "spec_from_file_location / module_from_spec, SourceFileLoader / SourcelessFileLoader / load_source); the "
        "WSGI scripts mod_wsgi loads under a name of its own are named apart"
    ),
    MODULE_STORES_SEEN: "every store rebinding a module global read here is one the module-stores census sees (a "
                        "record read through a module global; R532 3)",
    CALLERS_SEEN: "every call into a definition a walk read through its callers is one the CallSite records list, or "
                  "the list's stops name what may be missing: a definition whose name is loaded where no record holds "
                  "it is stopped (a record read through a definition's callers; R572 (d), R580)",
    INSTANCE_STORES_SEEN: "every store that may set an attribute a walk binds through is one the walk reads (a plain "
                          "<self>.<attr> = v of the step's family) or one the instance-stores census counts, whose "
                          "step then stops (a record read through an attribute step; design_iss d4)",
    PANDALOGGER_FILE_RULE: "pandacommon's PandaLogger.getLogger(name) writes <logdir>/panda-<name>.log -- from 0.1.13 "
                           "on only where the logger had no handler before the first call; one that may have been laid "
                           "before it is an unread hit of the logger-handlers census (read from PandaLogger.py; holds "
                           "while the pin's file is one of the versions read, censusbuild.FACT_SOURCES)",
    PANDALOGGER_LINE_FORM: (
        "pandacommon's PandaLogger writes each line of its files with PandaLogger.py's one Formatter: '%(asctime)s "
        "%(name)-12s: %(levelname)-8s %(message)s', the time in logging's default form from the process's localtime; "
        "the code sets TZ=UTC at import, whose effect depends on the C library and on later TZ re-reads in the "
        "process, so the zone is not fixed by code (read from PandaLogger.py; holds while the pin's file is one of the "
        "versions read, censusbuild.FACT_SOURCES)"
    ),
    PANDALOGGER_LOGGER_NAMES: "pandacommon's PandaLogger.getLogger(name) names its logger panda.log.<name>, and "
                              "setup_logger(name) is getLogger(name) (read from PandaLogger.py and logger_utils.py; "
                              "holds while the pin's files are of the versions read, censusbuild.FACT_SOURCES); "
                              "a store to a logger's name attribute, which would rename its later lines, is read "
                              "by no census (R1188 3)",
    STANDARD_LEVEL_NAMES: "every level a line's level name shows is one of logging's (DEBUG, INFO, WARNING, ERROR, "
                          "CRITICAL) or 'Level <n>': no code the census reads adds a level name or logs at a level "
                          "it does not name",
    NO_WALKED_PAST_STORES: "the walked-past files store no attribute on an object of a corpus class",
    NO_WALKED_PAST_SQL: "the walked-past files write no table",
    PLUGIN_INTERFACE: "PluginFactory.get_plugin sets attributes only on instances of classes the message-processor "
                      "agent can run (initialize, process and terminate by their MRO), not seeing a configured class "
                      "outside the corpus that subclasses a corpus class",
    HANDLER_SETTINGS_READ: "every setting of a logging object's handlers, level, filters and propagation in the corpus "
                           "and the files it walks past is one the logger-handlers census reads, or one it counts, "
                           "and then the loggers it may reach answer partly.  It does not say what a library does "
                           "with a configuration it is handed, before or instead of applying it",
    LOG_HANDLERS_APPEND: "every handler that the code the census reads makes on a file opens it for append and writes "
                         "each line by logging's own code: where one log call had returned before another began, its "
                         "line stands before the other's in the file.  It says nothing across a rotation, between two "
                         "files, of a file that a process's stdout or stderr goes to, or of what else writes the file; "
                         "and that a line is one write is read from Python 3.11's logging (PandaLogger.py's handlers "
                         "by the versions read, censusbuild.FACT_SOURCES)",
    LOGGERS_FOLLOWED: "every logger is followed from the expression it comes from, over uses of a closed list, and one "
                      "a use outside the list loses is among the loggers of every print not read otherwise",
    UNCALLED_WRITES_NOT: "no code that runs where no call is written -- a special method but __init__ and __call__, a "
                         "property's def, a generator's body or a generator expression, a handler (a function that a "
                         "library call keeps to run later: a signal's, an exit's), the __init__ of an exception "
                         "class, a module's body -- reaches, by the call records (under "
                         "outside-calls-back-only-handed), a statement that writes a row of a table whose past values "
                         "a HistoryOf record keeps, or a row of that record's table",
    **{f"{kind}:wrapped-name": f"panda-common's {kind}: its lines carry the name of the logger it wraps"
       for kind in TABLE_WRAPPERS},
    **{f"{kind}:none-prints-nothing": f"panda-common's {kind}: handed None as its logger, it prints nothing"
       for kind in TABLE_WRAPPERS},
}  # fmt: skip
PREMISE_KEYS = tuple(PREMISE_TEXTS)
#: The census each premise rests on.
RESTS_ON = {MEMORY_PROFILING_OFF: MEMORY_PROFILE_TURNS, SUFFIX_MAKERS_READ: SUFFIX_MAKERS,
            MODULE_NAME: CHOSEN_NAME_LOADS, MODULE_STORES_SEEN: MODULE_STORES, CALLERS_SEEN: UNHELD_REFERENCES,
            INSTANCE_STORES_SEEN: INSTANCE_STORES,
            STANDARD_LEVEL_NAMES: LEVEL_NAMES,
            **dict.fromkeys(WRITE_PREMISE_KEYS, WRITE_PREMISES),
            HANDLER_SETTINGS_READ: LOGGER_HANDLERS, LOG_HANDLERS_APPEND: LOGGER_HANDLERS,
            LOGGERS_FOLLOWED: LOGGER_SOURCES,
            UNCALLED_WRITES_NOT: UNCALLED_CODE,
            **{key: TABLE_FACTS for key in PREMISE_TEXTS
               if key in (PANDALOGGER_FILE_RULE, PANDALOGGER_LINE_FORM, PANDALOGGER_LOGGER_NAMES)
               or ":" in key}}  # fmt: skip

HOLDS, BROKEN, ASSUMED = "holds", "broken", "assumed"
VERDICTS = (HOLDS, BROKEN, ASSUMED)

#: What a census cannot see, by key (closed): rendered at read time, named with the census's forms and the stamp.
BOUNDARY_TEXTS: dict[str, str] = {
    "untyped-outside-loggers": "a logger a library outside the files gives with no type, which a caller nobody sees "
                               "hands in: one outside the files, or a call that spreads what it hands, each of which "
                               "the reading names (logger_reach.spreading)",
    "library-own-attributes": "what a module outside the files binds itself, read off it by a name not constant, taken "
                              "for no object of a class of the files: no file stores into that library, which the "
                              "build looks for",
    "unbound-module-objects": "a module object no import binds (importlib.import_module, a parameter, "
                              "sys.modules.get)",
    "computed-names": "a name computed at run time -- getattr / setattr with a name that is not constant -- on a "
                      "receiver the census does not already count (a tied Logger's and a stream's are counted); a "
                      "class made at run time (type(name, bases, namespace)); a call under another spelling the "
                      "resolver does not place (a classmethod's cls(...))",
    "exec-eval": "code run by exec or eval",
    "outside-the-pin": "code outside the pin's files, including its calls back into corpus objects it was handed, made "
                       "or found by name, and the methods a corpus class inherits from a class outside the pin",
    "walked-past-stores": "a store into an instance in a file the corpus walks past (pandacommon's plugin_factory.py "
                          "setattr per configured key on the message-processor plugins it builds; two modules' "
                          "__dict__ stores), and a store by a method a corpus class inherits from a class in such a "
                          "file: the instance-stores census reads the corpus only",
    "computed-store-functions": "a store function reached by a computed name -- getattr on builtins or on a module "
                                "with a name that is not constant -- which the census cannot tie to a store",
    "test-modules": "test modules, which the corpus leaves out",
    "untyped-receivers": "a receiver mypy does not name as a logger, a Path, a TarFile or a ZipFile class, read by "
                         "the unambiguous names alone (a Logger's writing names; a Path's rename / replace / open and "
                         "a TarFile's or ZipFile's extract only on a receiver typed so)",
    "stream-aliases": "a stream reached through another name: an alias, a parameter or an attribute holding it "
                      "(err = sys.stderr; out: TextIO)",
    "stream-rebinding": "a store to sys.stdout / sys.stderr or os.dup2 onto fd 1 / 2 (step 5's stream census)",
    "runtime-writes": "what the runtime writes for corpus code (handleError, warnings; step 5's runtime form)",
    "library-path-writes": "code outside the corpus writing to a path the corpus hands it (a library, a subprocess, "
                           "a shell)",
    "runtime-configuration": "behaviour set at run time by configuration the pin does not hold (a log directory, "
                             "handlers configured outside the code)",
    "library-dependencies": "code a compared library file calls in other library files, not compared",
    "bound-log-aliases": "a logger's log method called through another name (log = logger.log; log(n, ...)) -- the "
                         "form 'log at an unnamed level' by another spelling: the census reads `.log(` calls only "
                         "(R1129)",
    "module-bodies": "a module's body, run where a def imports the module if nothing imported it before: it is read "
                     "for what its calls land at, and a write found there breaks the premise; a call there that no "
                     "rule closes is counted and not followed",
    "unknown-bases": "the __init__ of a class some base of which the corpus does not hold and Python's builtins do "
                     "not define: were it an exception, pickle and copy would call it; counted, with the base, and "
                     "not followed",
    "assembled-sql-texts": "a table write's text put together from pieces, none of which holds the write or ends in "
                           "its keyword",
}  # fmt: skip
_EVERY = ("outside-the-pin", "test-modules")
BOUNDARIES: dict[str, tuple[str, ...]] = {
    MEMORY_PROFILE_TURNS: ("computed-names", "exec-eval", *_EVERY),
    SUFFIX_MAKERS: ("computed-names", "exec-eval", *_EVERY),
    CHOSEN_NAME_LOADS: ("computed-names", "exec-eval", *_EVERY),
    MODULE_STORES: ("unbound-module-objects", "computed-names", "exec-eval", *_EVERY),
    UNREAD_WRITERS: ("untyped-receivers", "stream-aliases", "stream-rebinding", "runtime-writes",
                     "library-path-writes", "computed-names", "exec-eval", *_EVERY),
    TABLE_FACTS: ("runtime-configuration", "library-dependencies"),
    UNHELD_REFERENCES: ("computed-names", "exec-eval", *_EVERY),
    NESTED_NONLOCAL_STORES: ("computed-names", "exec-eval", *_EVERY),
    LEVEL_NAMES: ("computed-names", "exec-eval", "bound-log-aliases", *_EVERY),
    INSTANCE_STORES: ("walked-past-stores", "computed-store-functions", "exec-eval", *_EVERY),
    WRITE_PREMISES: ("exec-eval", *_EVERY, "assembled-sql-texts"),
    LOGGER_HANDLERS: ("computed-names", "exec-eval", *_EVERY),
    LOGGER_SOURCES: ("untyped-outside-loggers", "library-own-attributes", "computed-names", "exec-eval", *_EVERY),
    UNCALLED_CODE: ("module-bodies", "unknown-bases", "computed-names", "exec-eval", *_EVERY),
}


def record_premises(through_global: bool, through_callers: bool, through_attribute: bool = False) -> tuple[str, ...]:
    """The premises a record's reading rests on by how its walk read (M1 step 5a): module-stores-seen where it read a
    module global, callers-seen where it read a definition's callers, instance-stores-seen where it bound an
    attribute step to its stores (design_iss d4) -- in that order, each where it did."""
    return (*((MODULE_STORES_SEEN,) if through_global else ()), *((CALLERS_SEEN,) if through_callers else ()),
            *((INSTANCE_STORES_SEEN,) if through_attribute else ()))


@dataclass(frozen=True)
class Verdict:
    """A premise's verdict on its census: *key* (:data:`PREMISE_KEYS`), *verdict* (:data:`VERDICTS`), and for an
    assumed premise the *count* of records resting on it."""

    key: str
    verdict: str
    count: Optional[int] = None


@dataclass(frozen=True)
class CensusStamp:
    """One census as the stamp records it: *name*, *over*, its closed *forms* and *boundary* keys, its *count* of
    hits, the *hits* (each {module, line, form}, a store's {target, name, value_read} besides) -- None for
    unread-writers and write-premises, whose hits are the dump's unread_writers and write_premises records, counted
    *by_form* instead --, *named* files (the module-name premise's WSGI scripts) and the *premises* resting on it."""

    name: str
    over: str
    forms: tuple[str, ...]
    boundary: tuple[str, ...]
    count: int
    hits: Optional[tuple[Mapping[str, Any], ...]] = None
    by_form: Optional[Mapping[str, int]] = None
    named: tuple[str, ...] = ()
    premises: tuple[Verdict, ...] = ()

    def __post_init__(self) -> None:
        if self.name not in NAMES:
            raise ValueError(f"census {self.name!r} is none of {NAMES}")
        if self.over != OVER[self.name] or self.boundary != BOUNDARIES[self.name]:
            raise ValueError(f"census {self.name}: over / boundary are not its own")
        if (self.hits is None) == (self.by_form is None):
            raise ValueError(f"census {self.name}: hits or by_form, exactly one")
        counted = len(self.hits) if self.hits is not None else sum((self.by_form or {}).values())
        if counted != self.count:
            raise ValueError(f"census {self.name}: count {self.count} is not its {counted} hits")
        held = [one["form"] for one in self.hits] if self.hits is not None else list(self.by_form or {})
        if not set(held) <= set(self.forms):
            raise ValueError(f"census {self.name}: forms {sorted(set(held) - set(self.forms))} are not its own")
        for one in self.premises:
            if one.key not in PREMISE_KEYS or RESTS_ON[one.key] != self.name or one.verdict not in VERDICTS:
                raise ValueError(f"census {self.name}: premise {one} is not one of its own")
            if (one.count is not None) != (one.verdict == ASSUMED):
                raise ValueError(f"census {self.name}: {one.key}'s count goes with assumed alone")


def census_json(census: CensusStamp) -> dict[str, Any]:
    """*census* as the dump's ``censuses`` holds it: ``hits`` always written where the census has hits (``[]`` for
    none), ``by_form`` instead for unread-writers and write-premises."""
    out: dict[str, Any] = {"name": census.name, "over": census.over, "forms": list(census.forms),
                           "boundary": list(census.boundary), "count": census.count}  # fmt: skip
    if census.hits is not None:
        out["hits"] = [dict(one) for one in census.hits]
    else:
        out["by_form"] = dict(census.by_form or {})
    if census.named:
        out["named"] = list(census.named)
    out["premises"] = [{"key": one.key, "verdict": one.verdict, **({"count": one.count} if one.count is not None
                                                                     else {})} for one in census.premises]  # fmt: skip
    return out


def census_from_json(value: Mapping[str, Any]) -> CensusStamp:
    """The :class:`CensusStamp` :func:`census_json` writes; raises ValueError on another form."""
    known = {"name", "over", "forms", "boundary", "count", "hits", "by_form", "named", "premises"}
    if not set(value) <= known or not {"name", "over", "forms", "boundary", "count", "premises"} <= set(value):
        raise ValueError(f"census: fields {sorted(set(value) ^ known)}")
    premises = tuple(Verdict(one["key"], one["verdict"], one.get("count")) for one in value["premises"])
    hits = tuple(dict(one) for one in value["hits"]) if "hits" in value else None
    return CensusStamp(value["name"], value["over"], tuple(value["forms"]), tuple(value["boundary"]), value["count"],
                       hits, dict(value["by_form"]) if "by_form" in value else None, tuple(value.get("named", ())),
                       premises)  # fmt: skip


def censuses_of(fragment: Any) -> Optional[dict[str, CensusStamp]]:
    """The fragment's censuses by name, or None where it recorded none (no ``censuses``).  census_of, premise_of and
    unheld.forms_of read through it, so they refuse a Mapping too (R608)."""
    from bamboo.codemap.core import store

    store.require_fragment(fragment, "censuses_of")
    held: Optional[Sequence[Mapping[str, Any]]] = getattr(fragment, "censuses", None)
    if held is None:
        return None
    return {one.name: one for one in map(census_from_json, held)}


def census_of(fragment: Any, name: str) -> Optional[CensusStamp]:
    """The census *name* as the fragment's stamp records it; None where no census was recorded or this one did not
    run (its name missing): its premises are then unknown."""
    if name not in NAMES:
        raise ValueError(f"census {name!r} is none of {NAMES}")
    held = censuses_of(fragment)
    return None if held is None else held.get(name)


def boundary_of(fragment: Any, key: str) -> Optional[tuple[str, ...]]:
    """The boundary keys of the census premise *key* rests on, as the fragment's stamp records them
    (:data:`BOUNDARY_TEXTS` renders each); None where that census is not recorded -- never ``()``, which would read as
    "no boundary" (R1352 1).  For the querier's DRIVER, beside :func:`premise_of`; callers-seen's holds
    ``outside-the-pin``, whose text names outside code's calls back into corpus objects (design d5, the harness's
    condition 3)."""
    if key not in PREMISE_KEYS:
        raise ValueError(f"premise {key!r} is none of {PREMISE_KEYS}")
    if key not in RESTS_ON:
        return None
    census = census_of(fragment, RESTS_ON[key])
    return None if census is None else census.boundary


def premise_of(fragment: Any, key: str) -> Optional[str]:
    """The verdict of premise *key* -- holds, broken or assumed -- or None where the census it rests on is not
    recorded (no census: unknown)."""
    if key not in PREMISE_KEYS:
        raise ValueError(f"premise {key!r} is none of {PREMISE_KEYS}")
    census = census_of(fragment, RESTS_ON[key])
    if census is None:
        return None
    found = [one.verdict for one in census.premises if one.key == key]
    return found[0] if found else None
