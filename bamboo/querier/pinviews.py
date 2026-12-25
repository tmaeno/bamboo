"""The views of one pin: the map's readers over one dump, and this querier's parts over them (design 3.15.131, (a)).

One object per dump and pin, and nothing else builds one.  It opens in two steps: the dump's records are enough for
INTAKE and the candidates, and a question that stops there never reads the pin's tree; the flow view and what rests on
it are made when they are first asked for.

``opened`` refuses before a question is read (B.14's five stops): no dump, a second one, one that names no pin, another
pin's, and one whose keys version is not the one these readers were written for.

The map answers some questions once per print or per file, and every record asks them again; an answer read anew each
time costs seconds a line.  So those answers are kept for the life of the object, each under the map's own key for it,
never under a text or an object's id: a site's files, a print's line names, a logger's line names and premises, the
loggers handed to a def's parameter, a file's line form, a function's transactions.

The prints go out in the dump's order (R1254 2): PLACE keeps the order it is handed.

It adds one reading of its own, the rule of the archive per class (:meth:`PinViews.rule_of`), which ROWS takes: a laid
value may be a copy's, from the archive.

- free: no table of the class is archived;
- the time rule: rows are archived, and no statement may update the column their partition goes by.  That needs the
  map's list of the statements that write it to be every one: a statement not read may be the one;
- withhold: any other class, and every class where the dump holds no archive facts, which means "not read" and never
  "nothing archived".

And whether an attribute's history can be taken at its word (:meth:`PinViews.record_holds`): the premise it is followed
on is not said of a write whose history row may be missing, or say what the row does not hold (design 3.15.136).  A
write is **excepted** where the map's record names it so (HistoryOf.recorded: between, unrecorded, not_read, and
row_not_shown, whose recorder may have been handed another row).  One whose only entries are ends that can only roll
back is not, where the history copies the row: after them too it records what the row holds.  Which excepted write
matters to which row is not told apart here, so one is enough to withhold them all; for one question some are set aside
by what shows that none of their runs wrote its value there (querier.aside)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Iterable, Sequence
from functools import cached_property, lru_cache
from pathlib import Path as FilePath
from typing import Any, Optional, TypeVar

from bamboo.codemap.core.dump import load_dump
from bamboo.codemap.core.keys import AttributeKey, DefKey, SiteKey
from bamboo.codemap.core.view import (
    CENSUS_ASSUMED,
    CENSUS_BROKEN,
    CENSUS_PREMISE_KEYS,
    ClassIndex,
    FlowView,
    Sites,
    sites_of_dump,
)
from bamboo.codemap.panda import view as PV
from bamboo.codemap.sql.keys import ColumnKey, TableKey
from bamboo.querier.entry import Entry
from bamboo.querier.laidrows import FREE, TIME_RULE, WITHHOLD
from bamboo.querier.origin import Origin
from bamboo.querier.ownline import OwnLines
from bamboo.querier.owntime import OwnTimes
from bamboo.querier.path import Path
from bamboo.querier.place import PremisePair, PrintIndex
from bamboo.querier.tieholds import TieHolds

#: The keys versions of a dump these parts read (B.14).  One: it moves with the map's builds, by a commit here.
KEYS = frozenset({"0.45.48"})
#: how a KeyFrom says that a sequence gives the key of the row put there (the map's NEW_ROW_SEQUENCE)
NEW_ROW_SEQUENCE = "sequence"
#: why a dump is refused
NO_DUMP, SECOND_DUMP, NO_PIN = "no dump", "a second dump", "the dump names no pin"
ANOTHER_PIN, ANOTHER_KEYS = "the dump was built on another pin", "the dump's keys version is not read here"

_BUILT_ON = "source-root:"
_Answer = TypeVar("_Answer")


class PinStop(RuntimeError):
    """The run stops before any question is read: *why*, one of the five above, and its *detail*."""

    def __init__(self, why: str, detail: str = "") -> None:
        super().__init__(f"{why}: {detail}" if detail else why)
        self.why = why
        self.detail = detail


def opened(dumps: Sequence[FilePath], root: FilePath, *, keys: frozenset[str] = KEYS) -> PinViews:
    """The views of the pin at *root* over the one dump in *dumps* (module docstring)."""
    if not dumps:
        raise PinStop(NO_DUMP)
    if len(dumps) > 1:
        raise PinStop(SECOND_DUMP, f"{len(dumps)} given")
    fragment = load_dump(dumps[0])
    built_on = str(getattr(fragment, "derived_from", "") or "")
    if not built_on.startswith(_BUILT_ON) or built_on == _BUILT_ON:
        raise PinStop(NO_PIN)
    if FilePath(built_on.removeprefix(_BUILT_ON)).resolve() != FilePath(root).resolve():
        raise PinStop(ANOTHER_PIN)
    version = str(getattr(fragment, "keys_schema", "") or "")
    if version not in keys:
        raise PinStop(ANOTHER_KEYS, version or "none")
    return PinViews(fragment, FilePath(root))


def _kept(answer: Callable[..., _Answer]) -> Callable[..., _Answer]:
    return lru_cache(maxsize=None)(answer)


class PinViews:
    """See the module docstring; :func:`opened` makes one."""

    def __init__(self, fragment: Any, root: FilePath) -> None:
        self.fragment = fragment
        self.root = root
        self.tables = list(fragment.tables)
        self.columns = PV.SpecColumns.of_fragment(fragment)
        self.writes = PV.WritesReader.of_fragment(fragment)
        self.histories = PV.Histories.of_fragment(fragment)
        self.life_of = _kept(lambda spec_class: PV.life_of(fragment, spec_class))
        self.line_form = _kept(lambda file: PV.line_form_of(fragment, file))
        self.transactions_of = _kept(lambda owner: PV.transactions_of(fragment, owner))

    # --- INTAKE's Views, and ROWS' archive rule ---------------------------------------------------------------------

    def attribute_named(self, text: str) -> Any:
        return PV.attribute_named(self.columns, text)

    def columns_of(self, attribute: AttributeKey) -> Sequence[ColumnKey]:
        return self.columns.columns_of(attribute)

    def whole_where(self, statement: Any) -> Optional[tuple[tuple[str, str], ...]]:
        """What it rests on that the WHERE tree of *statement* says all it asks of a row; None where it does not, and on
        a dump whose trees leave parts out unsaid.  A part the code fills may stand in the text all the same (a schema's
        name), and that none is filled with more than it looks like is a premise of its own."""
        try:
            whole = PV.whole_where(self.fragment, statement)
        except PV.WhereNotKept:
            return None
        if not whole:
            return None
        return ((PV.FILLED_STAYS, CENSUS_ASSUMED),) if PV.filled_at_all(statement) else ()

    def histories_of(self, spec_class: str) -> Sequence[Any]:
        return self.histories.of_class(spec_class)

    def judged(self, premises: Iterable[PremisePair]) -> tuple[PremisePair, ...]:
        """*premises* with the verdicts a claim stands by: a census key's is what the build recorded of its census, whatever
        the producer that named it handed on, which may be nothing (place.union_verdicts); but a "broken" it was handed
        with stays, since that may be said of the case at hand.  A write premise's is its producer's alone: the census
        speaks of every attribute at once, and a claim of one (the output contract v0.10.9, (4))."""
        def verdict_of(key: str, verdict: Optional[str]) -> Optional[str]:
            if key not in CENSUS_PREMISE_KEYS or key in PV.WRITE_PREMISES or verdict == CENSUS_BROKEN:
                return verdict
            said: Optional[str] = PV.census_premise_of(self.fragment, key)
            return said

        return tuple(dict.fromkeys((key, verdict_of(key, verdict)) for key, verdict in premises))

    def record_holds(self, history: Any, aside: Collection[SiteKey] = ()) -> str:
        """The verdict of the premise *history* is followed on, for a claim read off its rows (module docstring):
        assumed where every statement that writes its attribute was read and each excepted one is *aside*; else
        broken."""
        excepted = self.excepted(history)
        return CENSUS_BROKEN if excepted is None or not excepted <= set(aside) else CENSUS_ASSUMED

    def excepted(self, history: Any) -> Optional[frozenset[SiteKey]]:
        """The excepted writes of *history*; None where not every statement that writes its attribute was read."""
        said, writers = history.recorded, self.writes.writers_of(history.attribute)
        sites = {one.site for one in writers.writes if one.statement is not None}
        if said is None or not writers.statements_complete or not sites <= set(said.writes):
            return None
        copied = {one.kind for one in history.derivations} == {PV.COPIED}
        undone = [one for one in said.between if not (copied and set(one.kinds) == {PV.ROLLBACK})]
        return frozenset(one.write for one in (*undone, *said.unrecorded, *said.not_read, *said.row_not_shown))

    def family_of(self, spec_class: str) -> Sequence[str]:
        return [table.name for table in self.life_of(spec_class).tables]

    def rule_of(self, spec_class: str) -> str:
        """The archive's rule for a value laid of *spec_class* (module docstring)."""
        life = self.life_of(spec_class)
        if not life.archive_read:
            return WITHHOLD
        if not life.archive:
            return FREE
        return TIME_RULE if all(self._partition_stays(copy) for copy in life.archive) else WITHHOLD

    def _partition_stays(self, copy: Any) -> bool:
        """Whether no statement may update the column *copy*'s rows are partitioned by: none that is read does, and
        every one that writes it is read."""
        if copy.partition_key_updated or copy.updates_unread or not copy.partition_key:
            return False
        table = TableKey(copy.source.rsplit(".", 1)[-1].lower())
        attribute = self.columns.attribute_of(ColumnKey(table, copy.partition_key.lower()))
        if attribute is None:
            return False
        writers = self.writes.writers_of(attribute)
        return bool(writers.statements_complete) and not writers.open_writes

    @property
    def copy_days(self) -> int:
        """The least age in days at which any archived table's row is copied."""
        return min((copy.copy_age_days_at_least for copy in self._copies), default=0)

    @property
    def drop_days(self) -> int:
        """The least days after its copy at which any archived table's row is dropped."""
        return min((copy.drop_days_at_least for copy in self._copies), default=0)

    @cached_property
    def _copies(self) -> list[Any]:
        classes = dict.fromkeys(table.rows_of for table in self.tables if table.rows_of)
        return [copy for spec_class in classes for copy in self.life_of(spec_class).archive]

    # --- the prints ---------------------------------------------------------------------------------------------------

    @cached_property
    def logs(self) -> Any:
        return PV.LogFilesReader(self.fragment)

    @cached_property
    def prints(self) -> list[Any]:
        """Every print record, in the dump's order."""
        return [record for held in self.logs.records.values() for record in held]

    @cached_property
    def files_of(self) -> Callable[[Any], Any]:
        return _kept(self.logs.of)

    @cached_property
    def logger_names_of(self) -> Callable[[Any], Any]:
        """The names the logger of the print at a site may have, and which it surely has not; None where not read."""
        return _kept(self.logs.logger_names_of)

    @cached_property
    def line_names(self) -> Callable[[Any], Any]:
        return _kept(lambda key: PV.line_names(key, self.logs.loggers))

    @cached_property
    def line_names_of_logger(self) -> Callable[[Any], Any]:
        return _kept(lambda key: PV.line_names_of_logger(key, self.logs.loggers))

    @cached_property
    def logger_premises(self) -> Callable[[Any], Any]:
        return _kept(lambda key: PV.logger_premises(key, self.logs.loggers))

    @cached_property
    def _handed(self) -> Callable[[Any, int], Any]:
        return _kept(PV.HandedLoggersReader(self.fragment).of)

    def handed_of(self, record: Any, parameter: int) -> Any:
        """The loggers the callers hand to *parameter* of the def the print *record* stands in."""
        return self._handed(record.scope, parameter)

    @cached_property
    def pool(self) -> PrintIndex:
        return PrintIndex(self.prints, self.files_of, self.line_names, self.logger_premises)

    # --- the pin's tree -----------------------------------------------------------------------------------------------

    @cached_property
    def sites(self) -> Sites:
        return sites_of_dump(self.fragment, self.root)

    @cached_property
    def flow(self) -> FlowView:
        assert self.sites.index is not None  # sites_of_dump read it from the tree
        return FlowView(self.sites.index)

    @cached_property
    def path(self) -> Path:
        return Path(self.flow, PV.StandIn.of_fragment(self.flow, self.fragment), self.sites)

    @cached_property
    def fills_of(self) -> Callable[[Any, str], PV.Fills]:
        """What may stand under a bind of a statement when it runs."""
        return PV.BindFills.of_fragment(self.fragment, self.sites).of

    @cached_property
    def bind_prints(self) -> PV.BindPrints:
        """Which prints show the binds a statement's run is handed, and what a line of one says."""
        return PV.BindPrints.of_fragment(self.fragment, self.sites)

    @cached_property
    def own_lines(self) -> OwnLines:
        return OwnLines(self)

    @cached_property
    def own_times(self) -> OwnTimes:
        return OwnTimes(self)

    @cached_property
    def asked_rows(self) -> PV.AskedRows:
        """By which columns every text of a run asks for the rows it changes."""
        return PV.AskedRows.of_fragment(self.fragment, self.sites)

    @cached_property
    def origin(self) -> Origin:
        return Origin(Entry(self.flow, self.sites))

    @cached_property
    def tie_holds(self) -> TieHolds:
        index = self.flow.index
        names = Counter(record.name for record in index.records.values() if record.kind == "class")
        return TieHolds(ClassIndex(index, self.flow, self.root, self.sites.found), self.flow, self.sites, self.origin,
                        self.tables, names)  # fmt: skip

    @cached_property
    def _defs_named(self) -> Counter[tuple[Any, str]]:
        return Counter((key.module, key.qualname) for key in self.flow.index.records)

    def ends_of(self, def_: DefKey) -> tuple[Optional[list[Any]], list[Any]]:
        """The commits and the rollbacks of *def_*, as statements of the flow view, by the map's transactions record,
        which finds them by the called name.  The commits None where the build wrote no record for it, and for every
        def that shares its name with another of its module, since a record names its def by the two alone: none is
        known, and not that there is none.  A line that is no statement of the def raises: an end left out would join
        two transactions."""
        owner = self._owner_of(def_)
        record = self.transactions_of(owner) if owner is not None else None
        if record is None:
            return None, []
        return self._at_lines(def_, record.commits), self._at_lines(def_, record.rollbacks)

    def may_end_of(self, def_: DefKey) -> Optional[list[Any]]:
        """The statements of *def_* with a call that may end its transaction below it, by the map's record (through_of);
        beside :meth:`ends_of`, whose ends are sure.  None where it is not known which: the record is not read, the def
        shares its name with another of its module, or an end comes where a ``with`` is left or at no one statement
        (ThroughEnd.leaves)."""
        owner = self._owner_of(def_)
        found = PV.through_of(self.fragment, owner) if owner is not None else None
        if found is None or any(one.leaves for one in found):
            return None
        return self._at_lines(def_, dict.fromkeys(one.line for one in found))

    def ends_none(self, def_: DefKey) -> bool:
        """Whether no run of *def_* ends a transaction, by itself or below it: the map's records are read, and it has none
        (a def that begins, ends or locks nothing) or one that names no end."""
        owner = self._owner_of(def_)
        if owner is None or PV.through_of(self.fragment, owner) != ():
            return False
        record = self.transactions_of(owner)
        return record is None or not (record.commits or record.rollbacks)

    def new_ids(self, site: SiteKey) -> frozenset[TableKey]:
        """The tables into which every text of the run at *site* puts a row whose key a sequence gives there, by the map's
        KeyFrom records.  They name a statement by its line: none is said where two runs share one."""
        path, line = site.span.module.path, site.span.line
        here = {one.site for one in self.writes.statements if (one.site.span.module.path, one.site.span.line) == (path, line)}
        if here != {site} or any(text.op != "insert" for key, text in self.writes.statements.items() if key.site == site):
            return frozenset()
        said: dict[str, list[bool]] = {}
        for raw in self.fragment.key_froms:
            one = raw if isinstance(raw, dict) else raw.model_dump()
            if (one["file"], one["statement"]) == (path, line):
                said.setdefault(one["table"].lower(), []).append(
                    one["new_row"] is True and one["new_row_by"] == NEW_ROW_SEQUENCE and not one["routes_open"])
        # a table that is not read, "", may be any
        return frozenset() if "" in said else frozenset(TableKey(table) for table, each in said.items() if all(each))

    def _owner_of(self, def_: DefKey) -> Optional[str]:
        """The name a transactions record has for *def_*; None where another def of its module bears it too."""
        shared = self._defs_named[def_.module, def_.qualname] > 1
        return None if shared else f"{def_.module.path}::{def_.qualname}"

    def _at_lines(self, def_: DefKey, lines: Iterable[int]) -> list[Any]:
        """The statements of *def_* that begin on *lines*; a line that begins none raises (:meth:`ends_of`)."""
        by_line: dict[int, list[Any]] = {}
        for one in self.flow.stmts_of(def_):
            by_line.setdefault(one.key.line, []).append(one.key)
        return [key for line in lines for key in by_line[line]]
