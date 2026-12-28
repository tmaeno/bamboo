"""PanDA Code Map plugin.

One map covers ``pandaserver`` *and* ``pandajedi``: they are separate Python
packages but a single distribution (``panda-server-source``) that always
deploys at one version.  A JEDI knight decides and a server-side proxy writes,
so the two halves of a single junction routinely sit in different packages --
splitting the map by package would turn those handoffs into cross-system
boundaries and demand version bindings for something that is not another
system.

Extraction is stdlib ``ast`` only.  A census over both versions showed ~92% of
writes to promoted subjects resolve with no interprocedural dataflow at all,
so a heavier analysis framework would buy the remaining few percent at the
cost of a build-time dependency.
"""

from __future__ import annotations

import ast
import hashlib
import logging
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional, cast

from bamboo.codemap.core import bases as core_bases
from bamboo.codemap.core import bounds as core_bounds
from bamboo.codemap.core import (
    byname,
    callbacks,
    callerswatch,
    callfacts,
    callsites,
    instancestores,
    pathcond,
    reach,
    reading,
    rebound,
    trace,
    trees,
    types_mypy,
    unheld,
    view,
)
from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import census as core_census
from bamboo.codemap.core import declared as declared_mod
from bamboo.codemap.core import deployment as core_deployment
from bamboo.codemap.core import forward as core_forward
from bamboo.codemap.core import prints as core_prints
from bamboo.codemap.core.astwalk import walk
from bamboo.codemap.core.base import CodeMapPlugin
from bamboo.codemap.core.corpus import span_of as corpus_span_of
from bamboo.codemap.core.excluded import Excluder
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.gitsource import blob_sha
from bamboo.codemap.core.gitsource import describe as _git_describe
from bamboo.codemap.core.keys import DefKey, Module, SiteKey
from bamboo.codemap.core.models import (
    KEYS_SCHEMA,
    LOG_FILES_OF_MODULE,
    LOG_FILES_STREAM,
    MODULE_BODY,
    OLDER_PARTS,
    Anchor,
    AnnotationAudit,
    CoverageStat,
    FunctionPrintsNode,
    JunctionNode,
    MapFragment,
    PluginChoice,
    PluginFactory,
    ReachNode,
    SetFrom,
    SourceModule,
    SubjectNode,
    pooled_cuts,
    pooled_frames,
)
from bamboo.codemap.core.objects import across_records
from bamboo.codemap.core.pathcond import (
    attach_parents,
    functions_with_owner,
    qualified_name,
)
from bamboo.codemap.panda import (
    aftermade,
    archive,
    bindfills,
    bindvalues,
    bulktie,
    callreturns,
    censusbuild,
    changedsets,
    corpora,
    creation,
    ddl,
    ddlwriters,
    defends,
    deploy,
    deployfacts,
    dispatch,
    endpoints,
    entered,
    exitkeeps,
    fieldsgiven,
    fieldstate,
    filechannels,
    fillrecords,
    flow,
    handedbuild,
    handedguards,
    handedruns,
    handlerbuild,
    handlermarks,
    heldfrom,
    hiddenends,
    histories,
    jobfiles,
    keptrecorders,
    keptsorts,
    keyorigins,
    leads,
    lift,
    logfiles,
    loggerbuild,
    loggerheld,
    loggerreach,
    messages,
    moves,
    mustprints,
    newrows,
    objects,
    offrow,
    orderdraw,
    persisted,
    printbuild,
    processes,
    promotion,
    putprints,
    putwrites,
    readback,
    relay,
    renderedtexts,
    rowgates,
    rowids,
    runnable,
    runnerargs,
    runnerbodies,
    runs,
    settle,
    speccolumns,
    spreads,
    sql,
    sqleval,
    sqlqueue,
    sqlruns,
    sqlwrites,
    streamfiles,
    tagvalues,
    timing,
    transactions,
    turncarry,
    uncalledcode,
    unreadbuild,
    wakers,
    wholewrites,
    writesreader,
)
from bamboo.codemap.panda import closing as panda_closing
from bamboo.codemap.panda import loggers as panda_loggers
from bamboo.codemap.panda import premises as premises_mod
from bamboo.codemap.panda import writes as store_writes
from bamboo.codemap.panda.attribution import (
    SpecAttributor,
    annotation_readings,
    class_bases,
    spec_annotation_forms,
)
from bamboo.codemap.panda.recognizers import (
    alias,
    boundary,
    emit,
    errorcode,
    factories,
    flush,
    logfile,
    loopcut,
    outbound,
    progress,
    selection,
    sqlwrite,
    tables,
    trigger,
)
from bamboo.codemap.sql import text as sqltext
from bamboo.codemap.sql.statement import statement_json

logger = logging.getLogger(__name__)


def _print_calls(modules: list[SourceModule]) -> dict[str, list[int]]:
    """``owner -> the line of each logging call the function makes itself``, off the syntax tree.

    The other reading of ``FunctionPrintsNode.statements``: no skeleton, no
    message, only the calls -- each the value of a statement of its own, so
    the statement's line.  Spelled with the owner the node carries.  A built-in
    ``print()`` is one too (:func:`emit.print_calls`), and a module's body
    makes its own (``file::<module>``).
    """
    lines: dict[str, list[int]] = {}
    for module in modules:
        attach_parents(module.tree)
        for func, _cls in [*functions_with_owner(module.tree), (module.tree, None)]:
            made = [
                *(argument.parent.parent.lineno for argument in (  # type: ignore[attr-defined]
                    emit.own_logging_arguments(func) if not isinstance(func, ast.Module) else []
                )),
                *(call.parent.lineno for call in emit.print_calls(func)),  # type: ignore[attr-defined]
            ]
            if made:
                owner = MODULE_BODY if isinstance(func, ast.Module) else qualified_name(func)
                lines[f"{module.rel_path}::{owner}"] = sorted(made)
    return lines


def _print_landings(
    modules: list[SourceModule],
    reader: Optional[logfile.LoggerFiles],
) -> dict[tuple[str, int], logfile.Landing]:
    """``(owner, statement line) -> where that logging call's lines land``.

    Over the build's own trees, the same calls :func:`_print_calls` reads, so
    that the call graph finds a caller in a tree it has parsed.  Empty without
    a call graph: every statement then takes its module's files.
    """
    found: dict[tuple[str, int], logfile.Landing] = {}
    if reader is None:
        return found
    for module in modules:
        attach_parents(module.tree)
        for func, _cls in functions_with_owner(module.tree):
            owner = f"{module.rel_path}::{qualified_name(func)}"
            for argument in emit.own_logging_arguments(func):
                call = argument.parent  # type: ignore[attr-defined]
                key = (owner, call.parent.lineno)
                if key not in found:
                    found[key] = reader.of_call(module.rel_path, func, call)
    return found


def _merge_uplinks(*sources: dict) -> dict:
    """Pool the crossings, keeping every entry.

    Two readings of the same kind of edge -- a dispatched worker and a plain
    construction -- and a class can be both: ``ContentsFeederThread`` is a
    ``WorkerThread`` subclass that is also constructed with its rows.  Pooled
    rather than chosen between, since ``attach`` keys entries by door and will
    fold whatever genuinely coincides.
    """
    merged: dict = {}
    for source in sources:
        for key, entries in source.items():
            merged.setdefault(key, []).extend(entries)
    return merged


def _merge_junctions(junctions: list[JunctionNode]) -> list[JunctionNode]:
    """Combine junctions sharing a name, keeping every branch.

    Two recognizers can reach the same write site -- ``updateTaskStatus...``
    sets ``taskSpec.status`` *and* binds ``:status`` -- and both readings are
    real branches of the same junction rather than rival descriptions of it.
    """
    merged: dict[str, JunctionNode] = {}
    for junction in junctions:
        existing = merged.get(junction.name)
        if existing is None:
            merged[junction.name] = junction
            continue
        known = {(b.outcome, tuple(b.path_condition)): b for b in existing.branches}
        for branch in junction.branches:
            held = known.get((branch.outcome, tuple(branch.path_condition)))
            if held is not None:
                held.value_frames = pooled_frames(held.value_frames, branch.value_frames)
                held.value_cuts = pooled_cuts(held.value_cuts, branch.value_cuts)
                held.other_lines = sorted(
                    {*held.other_lines, *[line for line in (branch.line, *branch.other_lines) if line is not None]}
                    - {held.line}
                )
                continue
            branch.order = len(existing.branches)
            existing.branches.append(branch)
        if existing.structural_subject is None:
            existing.structural_subject = junction.structural_subject
    return list(merged.values())


def _unique_subjects(subjects: list[SubjectNode]) -> list[SubjectNode]:
    """Collapse subjects the slices found independently, pooling their evidence."""
    merged: dict[str, SubjectNode] = {}
    for subject in subjects:
        existing = merged.get(subject.name)
        if existing is None:
            merged[subject.name] = subject
            continue
        for criterion in subject.criteria:
            if criterion not in existing.criteria:
                existing.criteria.append(criterion)
        if subject.vocabulary and not existing.vocabulary:
            existing.vocabulary = subject.vocabulary
    return list(merged.values())

#: The packages of the corpus, each a directory of the source root.  ``pandacommon`` is the pin's copy of a
#: panda-common release, whole, so the code run from the pin imports it; the corpus reads of it ``pandautils``'
#: ``base``, ``PandaUtils``, ``thread_utils`` and ``net_utils``, the base the specs are built on (``SpecBase``) and the
#: helpers beside it (:data:`bamboo.codemap.core.callfacts.PACKAGE_FILES`), and the definitions the map has facts for are
#: read by them (:data:`bamboo.codemap.core.callfacts.READ_OUTSIDE`).  Its logger, broker and configuration modules stay
#: outside.
PACKAGES = ("pandaserver", "pandajedi", "pandacommon")
#: The coverage slice of the statement fragments a loop over a mapping's keys writes (:func:`sql.key_column_census`):
#: candidates are the fragments, explained the ones the map named a column or term by.
KEY_BUILT_SLICE_NAME = "sql-key-built"

# Test code is not the system's behaviour: :func:`calls.is_test_module`, the
# one rule the build and the call index share.
_is_test_module = calls_mod.is_test_module


def _schema_stamp(root: Path, schema: dict[str, frozenset[str]], keys: dict[str, frozenset[str]]) -> str:
    """``<root>: <n> table(s), <k> key(s), <digest>`` -- the digest over the definition files, as read."""
    digest = hashlib.sha256()
    for path in sorted(root.glob("*.sql")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return f"{root}: {len(schema)} table(s), {len(keys)} key(s), {digest.hexdigest()[:16]}"


class _MayHoldSql(Exception):
    """Runner calls read without the last part of their argument, where that part is not shown to be only a comment."""

    def __init__(self, places: dict[str, frozenset[sql.Place]]) -> None:
        self.places = places
        super().__init__(places)


class _Lap:
    """How long each stage of a build took, logged as it ends: what to make faster is chosen from where the time
    goes, and a profiler's shares are not a run's (tmaeno, 2026-10-27: the build's time is the bottleneck)."""

    def __init__(self) -> None:
        self._at = time.monotonic()

    def __call__(self, stage: str) -> None:
        now = time.monotonic()
        logger.info("PandaCodeMapPlugin: %s took %.1f s", stage, now - self._at)
        self._at = now


class PandaCodeMapPlugin(CodeMapPlugin):
    """Builds the ``panda`` Code Map from installed or checked-out source."""

    def __init__(self) -> None:
        self._emits = 0
        self._glossed = 0
        self._flush_guards = 0
        self._roots: dict[str, Path] = {}
        self._source_root: Optional[Path] = None
        self._version: str = ""
        self._modules: list[SourceModule] = []
        self._calls: Optional[calls_mod.Calls] = None
        #: The defs that add to the statement they are handed, which the trees were laid out told of (:meth:`run`).
        self._adding: frozenset[str] = frozenset()
        #: A scope's spelling for the interim view (step 5; deleted at step 9).
        self._spell: Optional[Any] = None
        self._stop_disagreements: list[str] = []
        self._schema: Optional[dict[str, frozenset[str]]] = None
        self._keys: Optional[dict[str, frozenset[str]]] = None
        self._dated: Optional[dict[str, frozenset[str]]] = None
        self._partitions: dict[str, tuple[str, tuple[str, ...]]] = {}
        self._declaring: dict[str, tuple[str, ...]] = {}
        self._types: dict[str, dict[str, str]] = {}
        self._not_null: dict[str, frozenset[str]] = {}
        self._references: dict[str, list[ddl.Reference]] = {}
        self._defaults: Optional[dict[str, dict[str, Optional[str]]]] = None
        self._archive: Optional[dict[str, Any]] = None
        #: The calls that may end their caller's transaction (panda.hiddenends), once the call record is made.
        self._hidden: Optional[hiddenends.HiddenEnds] = None
        self._ddl_writers: Optional[dict[str, Any]] = None
        self._schema_stamp = "none"
        self._older_records = False
        self._recorded: Optional[calls_mod.Recorded] = None
        self._record_stamp = "none"
        # the stamp's deployment inputs (M1 step 4b), set by prepare
        self._deploy_stamp: Optional[core_deployment.DeploymentStamp] = None
        self._database_stamp = deployfacts.database_stamp(None, None)
        self._common_clone: Optional[Path] = None
        self._deployment: Optional[deploy.Deployment] = None
        # the table-facts census (M1 step 5a), run by prepare: None where no pandacommon is read
        self._table_hits: Optional[list[censusbuild.Hit]] = None

    @property
    def map_id(self) -> str:
        return "panda"

    def prepare(
        self,
        source_root: Optional[Path] = None,
        schema_root: Optional[Path] = None,
        instance_record: Optional[Path] = None,
        *,
        deploy_facts: Optional[Path] = None,
        schema_commit: Optional[str] = None,
        common_clone: Optional[Path] = None,
        premise_facts: Optional[Path] = None,
        lift_premises: bool = False,
        older_records: bool = False,
    ) -> str:
        """Resolve the source snapshot, parse it, and return the version stamp.  The deployment inputs (M1 step 4b):
        the harness's log-file table (deployfacts.read_table), panda-database's commit as given (checked against the
        schema root's name), and a panda-common clone matched against the pin's files -- read here, refused here.
        Without *older_records* the build makes none of ``models.OLDER_PARTS``, and says so in the fragment."""
        self._older_records = older_records
        self._deploy_stamp = deployfacts.read_table(Path(deploy_facts)) if deploy_facts is not None else None
        # the premise work's switch (design d2 section 5): off, the dynamic-lookup stop stays today's (R985)
        self._premise_facts = Path(premise_facts) if premise_facts is not None else None
        # read here, so a premise-facts input of another form is refused before the build (core.bounds), and used
        # whatever the lift's switch: mcp-dated's status (its pins checked) goes into hand_ins, and a dump's reader
        # drops MCP's request stops where it is held (s7 ask 1; design hand-ins d2)
        self._premise_facts_read = core_bounds.read_premise_facts(self._premise_facts) \
            if self._premise_facts is not None else None  # fmt: skip
        self._lift_premises = lift_premises
        self._database_stamp = deployfacts.database_stamp(schema_commit, schema_root)
        self._common_clone = common_clone
        if schema_root is not None:
            self._schema = ddl.read_schema(schema_root)
            self._keys = ddl.read_keys(schema_root)
            self._dated = ddl.read_dated(schema_root)
            self._partitions = ddl.read_partitions(schema_root)
            self._declaring = ddl.read_declaring(schema_root)
            self._references = ddl.read_references(schema_root)
            self._functions = ddl.read_functions(schema_root)
            self._defaults = ddl.read_defaults(schema_root)
            self._types = ddl.read_types(schema_root)
            self._not_null = ddl.read_not_null(schema_root)
            self._schema_stamp = _schema_stamp(Path(schema_root), self._schema, self._keys)
            # the archive copy's stated facts, held to this DDL by the sha256 of the files they cite (panda.archive)
            self._archive = archive.check(Path(schema_root))
            # what the database itself does to rows besides: its windows and triggers (panda.ddlwriters)
            self._ddl_writers = ddlwriters.check(Path(schema_root))
        if instance_record is not None:
            self._recorded, self._record_stamp = calls_mod.read_recorded(Path(instance_record))
            self._deployment = deploy.read_deployment(Path(instance_record))
        self._roots = self._resolve_roots(source_root)
        self._source_root = source_root
        if not self._roots:
            raise FileNotFoundError(
                "Neither pandaserver nor pandajedi found. Install the 'panda' "
                "extra or pass an explicit source root."
            )
        # The table naming each package's distribution, checked against what the corpus says of itself: a pin's
        # pyproject.toml, or the installed distributions' metadata (corpora.PANDA_CORPORA).
        disagreements = (
            corpora.pin_disagreements(Path(source_root).expanduser().resolve())
            if source_root is not None
            else self._installed_disagreements(self._roots)
        )
        if disagreements:
            raise ValueError(f"the corpus's distribution table disagrees with the corpus: {'; '.join(disagreements)}")
        # The pandacommon files the table facts were read from, against the pin's (R570 2): a pin whose files differ
        # or lack one is refused here, before the build (R575 (A)).
        self._table_hits = censusbuild.table_fact_hits(self._roots.get("pandacommon"),
                                                       corpora.PANDA_CORPORA["pandacommon"])  # fmt: skip
        censusbuild.refuse_broken_facts(self._table_hits)
        self._version = self._resolve_version(source_root)
        self._parse()
        return self._version

    def _parse(self, adding: frozenset[str] = frozenset()) -> None:
        """The corpus's trees, each call that runs a statement laid out by its def's parameters, and told which defs run
        more than the statement they are handed (*adding*)."""
        self._modules, self._skipped_tests = self._parse_modules(self._roots)
        logger.info(
            "PandaCodeMapPlugin: parsed %d module(s) from %s",
            len(self._modules),
            self._version,
        )
        self._laid = runnerargs.lay({one.rel_path: one.tree for one in self._modules}, adding)
        self._adding = adding
        logger.info(
            "PandaCodeMapPlugin: calls running a statement: %d laid out by their def's parameters %s; runners handed to "
            "a call: %d; answered by a __getattribute__: %s; lookups by a name not written, which may be a runner's: %d",
            len(self._laid.changed), self._laid.changed[:20], len(self._laid.handed), self._laid.answered,
            len(self._laid.unnamed),
        )  # fmt: skip

    def run(self) -> MapFragment:
        """Extract the fragment.  Requires :meth:`prepare` to have run.

        Every slice reads statements through the corpus's calls (see
        :func:`sql.across_calls`), so that two slices reading one statement
        read the same text.

        What a last part of a statement may hold is known only once the calls are placed (:meth:`_run`), after the
        first statements are read: where one may hold SQL, the corpus is read again from its files, told which.  And so
        it is where a def adds to the statement it is handed (:class:`handedruns.AddsMore`).
        """
        if not self._modules:
            raise RuntimeError("prepare() must be called before run()")
        kept: dict[str, frozenset[sql.Place]] = {}
        while True:
            try:
                with sql.tails_kept(kept):
                    return self._read()
            except _MayHoldSql as more:
                logger.warning("PandaCodeMapPlugin: read again, statements run with a last part that may hold SQL: %s",
                               [f"{path}:{at[0]}" for path, places in sorted(more.places.items()) for at in sorted(places)])  # fmt: skip
                if all(places <= kept.get(path, frozenset()) for path, places in more.places.items()):
                    raise RuntimeError(f"a last part that may hold SQL is left out all the same: {more.places}") from more
                kept = {path: kept.get(path, frozenset()) | more.places.get(path, frozenset())
                        for path in {*kept, *more.places}}  # fmt: skip
            except handedruns.AddsMore as more:
                logger.warning("PandaCodeMapPlugin: read again, statements run with what the def they are handed to adds: %s",
                               sorted(more.names))  # fmt: skip
                if more.names <= self._adding:
                    raise RuntimeError(f"defs that add to a statement are read as adding nothing all the same: {more}") from more
                self._adding |= more.names
            self._calls = None
            self._parse(self._adding)

    def _read(self) -> MapFragment:
        """One reading of the corpus's trees."""
        lap = _Lap()
        self._calls = sqlwrite.corpus_calls(self._modules, self._roots, self._recorded)
        lap("the corpus's calls")
        if self._calls is not None:
            report = self._calls.typed.report  # mypy's run over the corpus (core.types_mypy), before any call is placed
            lap("mypy's types")
            said = " ".join(f"{key}={value}" for key, value in sorted(report.items()))
            logger.info("PandaCodeMapPlugin: mypy %s", said)
        # The objects' records, by owner, once :meth:`_run` makes them: what the values a write takes are read on.
        self._records: dict[str, ReachNode] = {}
        owner_of = reach._Names(self._calls.types).of if self._calls is not None else (lambda func: None)
        # the SQL queue's writers, by shape (M2b step 8, panda.sqlqueue): read before any statement is, so every
        # reading takes a call of one as a queued run
        self._queue_found = sqlqueue.find(self._modules)
        with (
            sqleval.queue_writers(sqlqueue.registry(self._queue_found[0])),
            sql.across_calls(self._calls),
            sqltext.with_schema(self._schema, self._keys, self._dated),
            across_records(self._records, owner_of),
        ):
            return self._run()

    @property
    def schema_stamp(self) -> str:
        """Which table definitions decided the unqualified columns, or ``none``."""
        return self._schema_stamp

    @property
    def record_stamp(self) -> str:
        """Which instance's record the calls read module names by (:func:`calls.read_recorded`), or ``none``."""
        return self._record_stamp

    def _run(self) -> MapFragment:

        lap = _Lap()
        old = self._older_records
        fragment = MapFragment(
            map_id=self.map_id,
            derived_from=self._version,
            instance_record="" if self._recorded is None else self._record_stamp,
            types_from=types_mypy.STAMP if self._calls is not None else "",
            keys_schema=lift.PROBE_KEYS_SCHEMA if getattr(self, "_lift_premises", False) else KEYS_SCHEMA,
            distributions=deployfacts.stamp_distributions(
                corpora.distribution_stamp(corpora.panda_roots(self._roots)), self._database_stamp,
                deployfacts.common_range(Path(self._common_clone), Path(self._source_root))
                if self._common_clone is not None and self._source_root is not None
                else None,
            )
            if self._calls is not None
            else None,
            premise_facts=(
                core_bounds.premise_facts_json(facts_read)
                if (facts_read := getattr(self, "_premise_facts_read", None)) is not None else None
            ),
            deployment=(
                core_deployment.deployment_json(self._deploy_stamp) if self._deploy_stamp is not None else None
            ),
            types_missed=self._calls.missed_corpus_modules()
            if self._calls is not None
            else [],
        )
        if not old:
            # Refused from here on, so that no maker of a newer record reads one of them; the reach rows, which the
            # newer records are made with, once the build is through.
            fragment.leave_out(one for one in OLDER_PARTS if one != "reach_graph")
        if old:
            enums, enum_coverage = errorcode.extract(self._modules, self.map_id, self._version)
            fragment.value_enums.extend(enums)
            fragment.coverage.extend(enum_coverage)

            boundaries, boundary_coverage = boundary.extract(
                self._modules, self.map_id, self._version
            )
            fragment.boundaries.extend(boundaries)
            fragment.coverage.extend(boundary_coverage)

            channels, channel_coverage = boundary.extract_shared_tables(
                self._modules, self.map_id, self._version
            )
            fragment.boundaries.extend(channels)
            fragment.coverage.extend(channel_coverage)

            # The same crossing found from the read side rather than the schema
            # qualifier: a table that bounds a query's reach and that nothing here
            # keeps current.  Kept out of the coverage matrix because there is no
            # denominator to be a fraction of -- every join either names such a
            # table or does not.
            self._never_written = boundary.tables_never_written(self._modules)
            gates = boundary.extract_read_only_tables(
                self._modules,
                self.map_id,
                self._version,
                self._never_written,
                {channel.interface.split(".")[-1] for channel in channels},
            )
            fragment.boundaries.extend(gates)
            # What PanDA sends out: the other direction, read from the interface
            # classes' methods and the calls placed at them.
            if self._calls is not None:
                fragment.boundaries.extend(
                    outbound.extract(self._modules, self._calls, self.map_id, self._version)
                )

            filter_stages, selection_coverage, self._unexplained_steps = selection.extract(
                self._modules, self.map_id, self._version
            )
            fragment.filter_stages.extend(filter_stages)
            fragment.coverage.extend(selection_coverage)

            # The same cut everywhere the code does not declare a chain: a guard in
            # a loop, a ``continue``, and a sentence.  Told which functions the
            # stage slice already reads so that a brokerage rejection is not given a
            # second identity keyed on its wording instead of its tag.
            cuts, self._silent_cuts = loopcut.extract(
                self._modules,
                self.map_id,
                self._version,
                {stage.owner for stage in filter_stages},
            )
            fragment.loop_cuts.extend(cuts)

            # Which enumeration a constant belongs to, by its bare name.  A name
            # two enumerations share cannot decode anything, so it is dropped
            # rather than guessed at -- the one such name in the corpus belongs to
            # neither of the modules that declare error codes.
            by_constant: dict[str, set[str]] = {}
            for enum in enums:
                by_constant.setdefault(enum.constant, set()).add(enum.namespace)
            enumerations = {
                constant: next(iter(spaces))
                for constant, spaces in by_constant.items()
                if len(spaces) == 1
            }

            lap("enumerations and boundaries")
            subjects, junctions, progress_coverage, written_text, bindings = progress.extract(
                self._modules, self.map_id, self._version, enumerations
            )
            fragment.subjects.extend(subjects)
            fragment.junctions.extend(junctions)
            fragment.coverage.extend(progress_coverage)
            fragment.diagnostics.extend(written_text)
            fragment.enumeration_writes.extend(bindings)
            self._tagged_branches = sum(1 for j in junctions for b in j.branches if b.tags)
            self._unclaimed_tags = progress.unclaimed_tags(self._modules, junctions)

        lap("the attribute slice")
        # The SQL slice needs an attributor that already knows the table map,
        # which is learned from the whole corpus rather than from one module.
        declarations = progress.spec_attributes(self._modules)
        self._declarations = declarations
        # Every declaring class and how many columns came back, so that a form
        # this reader does not understand fails a gate instead of vanishing into
        # `unresolved`.  Counted per class rather than per assignment: the four
        # classes using the typed form also assign the older name, deriving it,
        # and that derived line legitimately yields nothing on its own.
        yields: dict[str, set[str]] = {}
        for cls, rel_path, names in progress.spec_declarations(self._modules):
            yields.setdefault(f"{cls} ({rel_path})", set()).update(names)
        fragment.declaration_yields = {where: len(names) for where, names in yields.items()}
        attributor = SpecAttributor(declarations, class_bases(self._modules))
        attributor.learn_self_attributes(self._modules)
        attributor.learn_return_types(self._modules)
        attributor.learn_import_aliases(self._modules)
        self._table_conflicts = attributor.learn_table_classes(self._modules)

        if old:
            # Audit the classes the map takes on trust from an annotation.  Needs an
            # attributor equipped the same way the progress slice's was, since both
            # readings are the ordinary resolution -- one of the annotated container,
            # one of what the code stores in it.
            audited = progress.equipped_attributor(self._modules, declarations)

            # Writes the attribution drops for having a receiver whose class is a
            # run-time choice.  Collected here rather than counted inside the
            # progress slice so that the reading lives in one place: the slice asks
            # the attributor, and so does this.
            spec_attribute_names = (
                set().union(*declarations.values()) if declarations else set()
            )
            self._runtime_dispatch = [
                f"{module.rel_path}:{target.lineno} {ast.unparse(target)}"
                for module in self._modules
                for func, _owner in functions_with_owner(module.tree)
                for target in walk(func)
                if isinstance(target, ast.Attribute)
                and isinstance(target.ctx, ast.Store)
                and target.attr in spec_attribute_names
                and isinstance(target.value, ast.Name)
                and audited.built_at_runtime(target.value.id, func)
            ]
            fragment.annotation_readings = [
                AnnotationAudit(
                    where=row.where,
                    kind=row.kind,
                    container=row.container,
                    stated=row.stated,
                    put_in=sorted(row.put_in),
                    read=row.read,
                    audited=row.audited,
                    unsettled=sorted(row.unsettled),
                )
                for row in annotation_readings(
                    self._modules,
                    audited,
                    set().union(*declarations.values()) if declarations else set(),
                )
            ]
            # And whether every annotation that names a spec class was legible at
            # all.  The audit above can only report on annotations it managed to
            # read; a form the reader does not understand yields no row, which is
            # the same blindness ``spec-declarations-are-read`` was written for.
            fragment.spec_annotation_forms = spec_annotation_forms(self._modules, audited)

        lap("attributors and annotation audits")
        if old:
            alias_subjects, alias_junctions, alias_coverage = alias.extract(
                self._modules, self.map_id, self._version, declarations, attributor
            )
            fragment.subjects.extend(alias_subjects)
            fragment.junctions.extend(alias_junctions)
            fragment.coverage.extend(alias_coverage)

            # The same relationship read the other way -- a helper that returns the
            # value the caller writes.  Kept separate in the coverage matrix because
            # the two have different denominators.
            returned_subjects, returned_junctions, returned_coverage = alias.extract_producers(
                self._modules, self.map_id, self._version, declarations, attributor
            )
            fragment.subjects.extend(returned_subjects)
            fragment.junctions.extend(returned_junctions)
            fragment.coverage.extend(returned_coverage)

            lap("the alias slices")
            # The read side of the statements the SQL slice reads the writes of: which values something selects rows on,
            # and whose rows it selects at all.  The rows become their own nodes, because a pair of class and attribute
            # can only describe a column.  Before the SQL slice, which reads none of it: the objects' records below are
            # read on its tables, and the SQL slice reads them.
            # Which plugin each factory hands out for a vo and a label, as the instance's record configures them --
            # empty without one.  Read before the read side: a plugin's method binds the vo and label the factory
            # stamped on it (``self.prodSourceLabel``), and the read side reads them as the rows' values.
            plugin_factories: list[PluginFactory] = []
            plugin_choices: list[PluginChoice] = []
            stamped = None
            if self._calls is not None:
                plugin_factories, plugin_choices = factories.plugin_factories(self._calls)
                stamped = factories.stamped_reader(self._calls, plugin_choices)
            side = sqlwrite.read_side(self._modules, attributor, self._calls, stamped)
            # The read side's denominator.  Without it a query form the slice
            # does not recognise can go missing without a single number moving.
            read_cov, self._unexplained_reads = sqlwrite.read_coverage(self._modules)
            fragment.entities.extend(
                sqlwrite.entity_nodes(side.entities, self.map_id, self._version, attributor)
            )
            # One node per statement, beside the per-function answer the subject
            # already carries.  A function name says which log to read; the
            # statement says where in the code, which is what a row that is not
            # moving needs -- ``copyArchive.main`` asks for ``jobStatus='holding'``
            # from three statements with three different time limits.
            fragment.read_sites.extend(
                sqlwrite.read_site_nodes(side.statements, self.map_id, self._version)
            )
            self._unreadable_tables = side.unreadable
            self.read_watch = side.watch
        lap("the read side")
        if self._calls is not None:
            # Every site's CallSite record (core.callsites) and every definition: where each function can go on to.
            # A row (reach.graph) is a function's record of its objects and rows; its calls, holes and closes are
            # the CallSite records', read through the interim view (core.view; step 5, x13_cx/p219).
            builder, found, index = self._call_sites()
            logger.info(
                "PandaCodeMapPlugin: placed on mypy's types %s",
                " ".join(f"{key!r}={value}" for key, value in sorted(self._calls.typed_report.items())),
            )
            spelled = self._spelled_view(builder, found, index)
            fragment.reach_graph.extend(
                reach.graph(
                    self._calls,
                    self.map_id,
                    self._version,
                    spelled,
                    panda_closing.DATABASE,
                    {module.rel_path: module.blob_sha for module in self._modules},
                )
            )
            view.attach(fragment, spelled)
            # Where each function puts the objects it names and which of their
            # columns it assigns: what bamboo.codemap.core.objects.follow answers
            # from, and what a history pair's row below is read with.  On the
            # read side's tables, whose rows a write's object is of; before
            # the SQL slice, the flush pass and the key sources, which read
            # on them the values a write takes (objects.assigns_reaching).
            assigned, bound, handed, written = objects.attach(
                fragment, self._modules, self._calls
            )
            # objects.attach reads a runner running what its function's callees put as the database, once every
            # function's records are (runner_runs_callees_sql): those calls are built again under that rule.
            objects.close_deferred(fragment)
            found = view.of(fragment).sites.found
            fragment.call_sites.extend(callsites.site_json(one) for one in found)
            fragment.defs.extend(callsites.def_json(one) for one in callsites.defs_in_order(index))
            # the files the walk passes (declared.walked_past): read by the census below and the write premises
            past_trees = declared_mod.walked_past(self._calls.types)
            # the module-global stores the resolver read (_call_sites): one more binding each for the walk too
            module_stores = self._module_stores
            # the references no site holds (core.unheld; M1 step 5a-2, R580 / R583): a walk through the callers of a
            # definition with a hit is unresolved
            unheld_hits, unheld_figures = unheld.unheld_references(index.trees.items(), past_trees, index,
                                                                   self._calls.typed.mro, found,
                                                                   builder.handed_nothing, module_stores)  # fmt: skip
            unheld_forms = unheld.by_def(unheld_hits)
            # callers_of stops a definition's list on each form, for every reader of this build's view (R586): set
            # here, before the first reader (the SQL Writes' default-table read; a list read before it stopped on
            # reference:no-census)
            view.of(fragment).sites.unheld = unheld_forms
            # the definitions the server runs for a request by the method's name (R860): a request-kind stop each
            unnamed, dispatch_counts = dispatch.dispatched(index)
            logger.info("PandaCodeMapPlugin: definitions dispatched by name: %s",
                        ", ".join(f"{k} {v}" for k, v in dispatch_counts.items()))  # fmt: skip
            # the forwarders' writer census and relay marks (R868 - R875), then the methods a corpus call reaches by a
            # computed name (R864 2), their far ends exempt: a stop each, handed in with the dispatch's
            relays = relay.census(index, past_trees, found)
            for warning in relays.warnings:
                logger.warning("PandaCodeMapPlugin: a forwarder's command written elsewhere, not exempt: %s", warning)
            typed = self._calls.typed

            def receivers(module: Module, node: ast.expr) -> Optional[list[DefKey]]:
                read = typed.receiver_classes(corpus_span_of(module, node))
                if isinstance(read, types_mypy.Unknown):
                    return None
                held = (one.cls if isinstance(one, types_mypy.ClassObject) else one for one in read)
                return [one for one in held if isinstance(one, DefKey)]

            by_name = byname.called_by_name(index, receivers, relays.exempt | dispatch.dispatching(index))
            for site in by_name.unresolved:
                logger.warning("PandaCodeMapPlugin: a call by a computed name on a receiver of no type read, every "
                               "method of every class stopped: %s", site)  # fmt: skip
            merged = {key: list(stops) for key, stops in unnamed.items()}
            for key, stop in by_name.stops.items():
                merged.setdefault(key, []).append(stop)
            # the outside-call lock (design d5, R1353): what code outside the corpus may call with no call site held
            started = time.perf_counter()
            lock_stops, lock_counts = callbacks.stops(self._calls)
            for key, held in lock_stops.items():
                into = merged.setdefault(key, [])
                into.extend(one for one in held if one not in into)
            logger.info("PandaCodeMapPlugin: the outside-call lock's stops on %d definition(s) (%.1f s): %s",
                        len(lock_stops), time.perf_counter() - started, lock_counts)  # fmt: skip
            sites_view = view.of(fragment).sites
            # the dated MCP premise (s7 ask 1; design hand-ins d2): no stop drops at build time, so no record rests on
            # it -- the build records mcp-dated's status (its pins checked) and a dump's reader applies its rule where
            # the status is held
            pin_root = Path(self._source_root) if self._source_root else None
            mcp_status = dispatch.mcp_status(getattr(self, "_premise_facts_read", None), pin_root)
            logger.info("PandaCodeMapPlugin: mcp-dated %s: MCP's request stops a reader may drop on %d definition(s)",
                        mcp_status, dispatch.mcp_defs(merged) if mcp_status == dispatch.HELD else 0)  # fmt: skip
            sites_view.unnamed = merged
            sites_view.relays, sites_view.relayed_sites = relays.rules, relays.sites
            # what the build hands its view, for a dump's reader to read back (KEYS_SCHEMA 0.45.10; R1033)
            archive_status = {key: archive.premise_status(getattr(self, "_premise_facts_read", None), key,
                                                          getattr(self, "_archive", None))
                              for key in archive.PREMISE_TEXTS}  # fmt: skip
            logging_status = {key: dispatch.pinned_status(getattr(self, "_premise_facts_read", None), key, pin_root)
                              for key in logfiles.FACT_KEYS}  # fmt: skip
            logger.info("PandaCodeMapPlugin: archive premises %s; logging facts %s", archive_status, logging_status)
            fragment.hand_ins = view.hand_ins_json(sites_view, {dispatch.MCP_DATED: mcp_status, **archive_status,
                                                                **logging_status})  # fmt: skip
            if getattr(self, "_lift_premises", False):
                # the dynamic-lookup stop's lift, switched on (design d2 sections 5-7): set before any callers_of reader
                lifted, lift_report = lift.build_lift(index, past_trees, self._calls.typed, sites_view,
                                                      getattr(self, "_premise_facts", None))  # fmt: skip
                sites_view.lift = lifted
                lift.log_report(lift_report)
            logger.info("PandaCodeMapPlugin: relays %s; calls by name: %d site(s), %d unresolved, %d on a module, "
                        "%d on an outside object, %d exempt, %d forwarding, %d method(s) stopped",
                        ", ".join(f"{k} {v}" for k, v in relays.counts.items()), len(by_name.sites),
                        len(by_name.unresolved), len(by_name.modules), len(by_name.outside), len(by_name.exempt),
                        len(by_name.forwarding), len(by_name.stops))  # fmt: skip
            # Each runner call's statements (spec 11.1 Statement) and its run record, on the definitions' index: the
            # 7.5 increment.  A text that is one literal is read through the core views; an assembled one through
            # the rebuilt renderings (core.evaluator.renderings by panda.renderedtexts; past set-bound, their cover:
            # 7.6b's switch (1)), the attribute of a column through the SpecColumn records made below.
            # The classes' orders and what is below each, by the names Python binds when it runs the corpus (core.bases;
            # R1657): one reading for the Writes, the write premises, the class families, persisted_by, the arms
            # and the column-method census (R1711 3).
            self._bases = core_bases.ClassBases(index, past_trees, self._module_stores)
            not_sure = self._bases.not_sure()
            logger.log(logging.WARNING if not_sure else logging.INFO,
                       "PandaCodeMapPlugin: %d base clause(s) that are not surely one class: %s", len(not_sure),
                       not_sure)  # fmt: skip
            flow_view = FlowView(index)
            related = loggerbuild.related_of(self._calls.typed, index)
            # the stores a walk does not read (core.instancestores; design_attrstop d2, design_iss d4): an attribute
            # step whose object one may reach stops, in both walks below
            instances = instancestores.census(
                index.trees.items(), lambda node: (held.key if (held := index.record_of(node)) is not None else None),
                [key for key, one in index.records.items() if one.kind == "class"], self._calls.typed.mro,
                instancestores.receivers_of(self._calls.typed),
                instancestores.constant_of(settle.declared_of(self._calls)),
                self._calls.typed.metaclass_of,
            )
            logger.info("PandaCodeMapPlugin: the instance-stores census by form %s; classes marked %s; "
                        "names marked %s; classes whose order is not read %d", dict(sorted(instances.counts.items())),
                        sorted(f"{key.module.path}:{key.qualname}" for key in instances.classes),
                        sorted(instances.names), len(instances.unordered))  # fmt: skip
            if instances.every_name:
                logger.warning("PandaCodeMapPlugin: a store by a computed name on a receiver of no type read, its name "
                               "not a constant display's: every attribute step stops: %s", instances.every_name)
            # where a value handed into a def was put, for the texts' tracing comments (panda.tagvalues): a walk of its own
            origins = tagvalues.Origins(flow_view, view.of(fragment).sites, related, stores=module_stores,
                                        unheld=unheld_forms, instances=instances)  # fmt: skip
            rendered = renderedtexts.TextsReader(flow_view, view.of(fragment).sites, self._calls.typed.receiver_classes,
                                                 self._bases.order, origins)  # fmt: skip
            # the column-method census, for the value readers' get-time and flush transforms below (R851)
            self._columns = rendered.columns
            run_list = list(sqlruns.corpus_runs(self._modules, index, sql.executions))
            # every statement is read by now, some before the calls were placed: the last parts left out as tracing
            # comments are asked of here, once for all their readers
            may_hold: dict[str, set[sql.Place]] = {}
            for source in self._modules:
                module = index.module_at(source.rel_path)
                for func in walk(source.tree) if isinstance(module, Module) else ():
                    for place, text in sql.left_out(func).items():
                        if rendered.tail_rests(func, text, module) is None:
                            may_hold.setdefault(source.rel_path, set()).add(place)
            if may_hold:
                raise _MayHoldSql({path: frozenset(places) for path, places in may_hold.items()})
            comments_added = handedruns.added_by_name(self._modules, index, rendered.added, self._adding)
            # The columns each spec attribute lives in (spec 1.4 SpecColumn; M3 row 1, panda.speccolumns): by the DDL
            # and the classes, a side table's own columns told from the class's -- the statements' subjects,
            # writers_of's tables and the stores' flush tables read them, one rule for the three.
            class_defs: dict[str, list[DefKey]] = {}
            for key, record in index.records.items():
                if isinstance(key, DefKey) and record.kind == "class" and "." not in key.qualname:
                    class_defs.setdefault(key.qualname, []).append(key)

            def overridden(owner: DefKey) -> frozenset[str]:
                read = rendered.columns.values_map(owner)
                return read.overridden if read is not None else frozenset()

            self._spec_columns = speccolumns.SpecColumns(speccolumns.build(
                {cls: attributor.declared_attributes(cls) for cls in sorted(attributor.declared_classes())},
                class_defs, self._schema or {}, attributor.tables_of, sqltext.table_identity, overridden,
            ))  # fmt: skip
            hole_whys: dict[Any, Any] = {}
            statements, statement_runs, statement_counts = sqlruns.statement_records(
                flow_view, iter(run_list), rendered.records_texts, self._spec_columns.attribute_of,
                lambda column: self._spec_columns.attribute_of(column, written=True), hole_whys, comments_added,
            )  # fmt: skip
            if rendered.beginning:
                raise sqlqueue.UnreadRunRefused([f"{place} (a statement may begin at a hole of its text: {text})"
                                                 for place, text in sorted(rendered.beginning.items())])  # fmt: skip
            # the bulk tie (M2 step 5, panda.bulktie): each deferred put's run, the keys each run runs, and the puts
            # whose binds may differ at their run (the positive list: mypy's receivers for a fresh answer, a forward
            # and the spread, the column-method census for the def each runs) -- read once, here, for the statements,
            # the SQL Writes and the SetFroms below
            bulk_types = bulktie.Types(self._calls.typed.receiver_classes, rendered.columns,
                                       mro=self._calls.typed.mro)  # fmt: skip
            self._bulk = bulktie.census(index.trees.items(), run_list, corpus_span_of, bulk_types)
            statements = bulktie.with_deferred(statements, self._bulk)
            bulk_runs = bulktie.with_runs_deferred(statement_runs, self._bulk)
            logger.info("PandaCodeMapPlugin: bulk tie: %d put(s), %d tied to %d run(s), %d rewritten before the run, "
                        "%d opened; segments read: %d; listed uses by form: %s; uses off the list: %s; the pinned "
                        "list's lookups: %s; put calls by form: %s; stops: %s", len(self._bulk.puts),
                        len(self._bulk.runs_at), bulk_runs, len(self._bulk.rewritten), len(self._bulk.opened),
                        len(self._bulk.segments), dict(sorted(self._bulk.listed.items())), self._bulk.uses,
                        self._bulk.pins, self._bulk.handed,
                        self._bulk.stops)  # fmt: skip
            # the SQL queue tie (M2b step 8, panda.sqlqueue; design_c2 d1): each enqueue call's statements run at its
            # topic's runner (Statement.queued, runs_queued, and below Write.runs_at); then every run with no
            # statement, or read in part, is tied, only reads by its texts' first word, or the build stops (R1471 2,
            # R1474, R1827)
            self._queue = sqlqueue.census(getattr(self, "_queue_found", ([], [], {}, [])), run_list, index,
                                          view.of(fragment).sites.callers_of, corpus_span_of)  # fmt: skip
            statements = sqlqueue.with_queued(statements, self._queue)
            queue_runs = sqlqueue.with_runs_queued(statement_runs, self._queue)
            # a save of what a function queues names the runner's execute (RowSave.run_by; design_c2 d2)
            queue_rows = sqlqueue.with_stored_run_by(fragment.reach_graph, self._queue)
            # logged before the refusal, so a refused build says what the tie found
            logger.info("PandaCodeMapPlugin: SQL queue: %d writer(s), %d runner(s), topics %s; %d enqueue call(s) "
                        "tied to %d run(s), opened: %s; %d reach row(s) name the run: %s; other texts naming "
                        "SQL_QUEUE: %s", len(self._queue.writers), len(self._queue.runners), dict(self._queue.topics),
                        len(self._queue.queued), queue_runs, self._queue.opened, queue_rows,
                        {owner: sorted(held) for owner, held in sorted(self._queue.stored_by.items())},
                        self._queue_found[3] if hasattr(self, "_queue_found") else [])  # fmt: skip
            # a writer call the reading did not take would write unseen: the build stops (R1491 1)
            sqlqueue.refuse_unread_writer_calls(self._queue)
            leading = leads.LeadingWords(flow_view, view.of(fragment).sites)
            only_read = sqlqueue.refuse_unread_runs(statement_runs, run_list, index, corpus_span_of, leading.of)
            logger.info("PandaCodeMapPlugin: the statement runners of the corpus reach %d function(s), and none does "
                        "more than its rule says", runnerbodies.check(view.of(fragment).sites))  # fmt: skip
            paths = {module.path: module for module in index.trees}
            handed_over = handedruns.follow(self._laid.handed, flow_view, view.of(fragment).sites, leading.of,
                                            lambda path, node: corpus_span_of(paths[path], node))  # fmt: skip
            logger.info("PandaCodeMapPlugin: runners handed over at %s run statements at %s, every one a SELECT",
                        list(handed_over.handing), list(handed_over.running))
            held_to = leading.held_to(leads.verbs_of(statements, statement_runs))
            # a fetch in the region of a put or a queued call would be read as the stored statement's rows (R1488 1)
            later_functions = sqlqueue.refuse_fetch_in_later_regions(run_list)
            logger.info("PandaCodeMapPlugin: SQL queue: runs with no statement or read in part, by their texts' first "
                        "word: %s (held to the runs whose statements are read: %s); functions with a run stored to run "
                        "later read for a fetch in its region: %d", only_read, dict(held_to),
                        later_functions)  # fmt: skip
            # a table no statement names holds no rows of a class the corpus knows (R1718 2): no subject moves by it
            in_ddl = len(self._spec_columns.records)
            self._spec_columns = speccolumns.SpecColumns(speccolumns.held(
                self._spec_columns.records, (used.table.name for one in statements for used in one.tables),
                getattr(self, "_archive", None)))  # fmt: skip
            ddlwriters.refuse_triggered(getattr(self, "_ddl_writers", None), self._spec_columns)
            ddlwriters.refuse_writing_functions(getattr(self, "_functions", {}))
            fragment.spec_columns = [speccolumns.spec_column_json(one) for one in self._spec_columns.records]
            spec_roles = Counter(one.role for one in self._spec_columns.records)
            logger.info("PandaCodeMapPlugin: spec columns: %d record(s), %d by their names alone left out, by role "
                        "%s; not a row's: %s", len(self._spec_columns.records),
                        in_ddl - len(self._spec_columns.records), dict(sorted(spec_roles.items())),
                        sorted(f"{one.column.table.name}.{one.column.column} {one.role}"
                               for one in self._spec_columns.records if one.role != speccolumns.ROW))  # fmt: skip
            fragment.statements.extend(statement_json(one) for one in statements)
            fragment.statement_runs.extend(sqlruns.run_json(one) for one in statement_runs)
            logger.info("PandaCodeMapPlugin: %d statement(s) over %d runner call(s); %s", len(statements),
                        len(statement_runs), statement_counts)  # fmt: skip
            rows_made = newrows.new_rows(statements, hole_whys, sqltext.table_identity)
            fragment.new_rows = [newrows.new_row_json(one) for one in rows_made]
            logger.info("PandaCodeMapPlugin: new rows: %d INSERT(s); %s", len(rows_made),
                        newrows.counts_of(rows_made))  # fmt: skip
            # the runs a fill's row may come from and their rendered texts, as the statements leave them (the fills are
            # built after the stamp's censuses below)
            read_at = fillrecords.selects(statement_runs, statements)
            fill_texts: dict[tuple[str, int], list[str]] = {}
            for one in statements:
                fill_texts.setdefault((one.key.site.span.module.path, one.key.site.span.line), []).append(one.text)
            # Every attribute store's Write (spec 11.1 Write, v0.45; M2 step 2): the shared store reader
            # (panda.stores), one per class the stored-on object may be (the method's own, a class named, mypy's), a
            # computed name placed by where it sits (R737: setattr-impl / birth / pickle-load / fill; R740: listed; else
            # open).
            # A store of a form the reader does not read (R742 2) is an open Write, named in the log.
            # what a flush of an object's changed columns may write that no store on it gave (panda.changedsets)
            changed = changedsets.census(index, past_trees, self._bases, self._calls.typed.receiver_classes,
                                         self._calls.typed.any_class)  # fmt: skip
            fragment.changed_sets = [changedsets.changed_set_json(one) for one in changed.records]
            fragment.copies_unread = [changedsets.copied_json(one) for one in changed.unread]
            logger.info("PandaCodeMapPlugin: changed sets: %s; copies of an object of no known class: %d", [
                (one.cls.qualname, one.kept, len(one.copies), sorted({str(q.attribute) for q in one.forced}))
                for one in changed.records], len(changed.unread))  # fmt: skip
            store_builder = store_writes.WriteBuilder(
                flow_view, index.trees, renderedtexts.classes_by_name(index.trees),
                self._calls.typed.store_classes, self._bases, rendered.columns.constant, rendered.columns.read_only,
            )  # fmt: skip
            store_list = store_builder.writes()
            # The SQL Writes (M2 step 3): one per (run, write statement, set), the run's call its site; an open one
            # where a SET's column is a hole or a write is not read (panda.sqlwrites).
            sql_list = sqlwrites.SqlWriteBuilder(
                flow_view, {one.key: one for one in statements}, statement_runs,
                sqlwrites.many_sites(run_list, corpus_span_of), sqltext.table_columns, view.of(fragment).sites.calls_from,
                view.of(fragment).sites.callers_of, rendered.columns.changed_at,
            ).writes()  # fmt: skip
            # a deferred put's Writes run at the bulk run; a put the census opens gets a tableless open Write (R767)
            sql_list = bulktie.with_runs_at(sql_list, self._bulk)
            # a queued statement's Writes run at its topic's runner; an opened enqueue call gets a tableless open Write
            sql_list = sqlqueue.with_runs_at(sql_list, self._queue)
            logger.info("PandaCodeMapPlugin: %d SQL write(s); %s", len(sql_list), store_writes.counts(sql_list))
            # a Write whose table is not read opens every class's columns (writes.on_tables): fail-closed, and loud,
            # so a new hole no parameter's default fills is seen (R772 4)
            tableless = sqlwrites.tableless_sites(sql_list)
            if tableless:
                logger.warning("PandaCodeMapPlugin: %d SQL write site(s) whose table is not read, each opening every "
                               "class: %s", len(tableless), tableless)  # fmt: skip
            else:
                logger.info("PandaCodeMapPlugin: 0 SQL write sites whose table is not read")
            store_list = [*store_list, *sql_list]
            logger.info("PandaCodeMapPlugin: %d write(s); %s; stores of a form not read: %s", len(store_list),
                        store_writes.counts(store_list), store_builder.unread)  # fmt: skip
            # The premises writers_of rests on, each checked by its census over the corpus and the walked-past files
            # (spec v0.45.2; M2 step 2b, R745-R754): walked-past stores, walked-past SQL texts, the plugin interface.
            write_premises = premises_mod.Census(
                index.trees, past_trees, store_builder.mro, store_builder.runs_as
            ).premises()
            fragment.write_premises.extend(premises_mod.premise_json(one) for one in write_premises)
            logger.info("PandaCodeMapPlugin: write premises %s",
                        [(one.premise, one.state, len(one.hits)) for one in write_premises])  # fmt: skip
            # One Logger per call of a logger maker (spec 11.1 v0.44.4, M1 step 2c): what each wraps by the walk over
            # the CallSite records and the views (self's stores through the classes' orders, mypy's), its prefix by
            # the maker's form.
            # the loading premise of a `__name__` maker's names (R496 / R497 / R501): the census of chosen-name loads
            # over the corpus and the walked-past files (a hit in either makes every `__name__` maker unknown: the file
            # it loads is not read), and the WSGI scripts mod_wsgi loads under a name of its own (past_trees: read
            # above, for the write premises).
            # the pathcond readers' premise: no nested scope stores to a variable it declares nonlocal (R622) -- a
            # corpus with one is refused before any record rests on it
            nonlocal_stores = declared_mod.nested_nonlocal_stores([*index.trees.items(), *past_trees])
            censusbuild.refuse_nested_nonlocal_stores(nonlocal_stores)
            corpus_loads = loggerbuild.chosen_name_loads(index.trees.items())
            past_loads = loggerbuild.chosen_name_loads(past_trees)
            wsgi = {one.entry for one in deploy.service_processes(self._source_root, self._modules, self._deployment)
                    if one.name == "httpd"}  # fmt: skip
            elsewhere = loggerbuild.loaded_elsewhere(corpus_loads, past_loads, [m.path for m in index.trees], wsgi)
            logger.info("PandaCodeMapPlugin: chosen-name loads: corpus %s, walked past %s; WSGI scripts %s",
                        [(m.path, line, form) for m, line, form in corpus_loads],
                        [(m.path, line, form) for m, line, form in past_loads], sorted(wsgi))  # fmt: skip
            wraps_walk = loggerbuild.WrapsWalk(flow_view, view.of(fragment).sites, related, stores=module_stores,
                                               unheld=unheld_forms, instances=instances)  # fmt: skip
            # Where each attribute store reaches its row (spec 11.1 Write.persisted_by / persisted_open, v0.45.12; the
            # wiring, R1066 / R1088 / R1089): panda.persisted over the build's views -- the flushes its object reaches
            # after it, followed into callees and callers; a store's own hooks, a construction's __init__, the bulk
            # census's changed puts read -- written into the store Writes before the dump
            typed = self._calls.typed
            column_census = rendered.columns
            # a logger-named call consumes what it is handed only where the receiver is a standard library Logger,
            # by mypy or by the logger census reaching only logging.getLogger (R1093 1)
            # (a walk of its own: a walk notes the callers it reads, which M1's census stamps, R580)
            consumer_walk = loggerbuild.WrapsWalk(flow_view, view.of(fragment).sites, related, stores=module_stores,
                                                  unheld=unheld_forms, instances=instances)  # fmt: skip
            logger_consumers = loggerbuild.LoggerConsumers(consumer_walk, flow_view, typed.receiver_classes)
            measure = persisted.Persisted(
                flow_view, view.of(fragment).sites.calls_from, sql_list,
                tables_of=persisted.family_tables(store_builder.runs_as, store_builder.mro, self._spec_columns),
                statement_runs=statement_runs, values_map=column_census.values_map,
                callers_of=view.of(fragment).sites.callers_of,
                store_plain=lambda owner, attr: column_census.store_plain(owner, attr, typed.mro),
                construction=lambda cls: column_census.construction(cls, typed.mro),
                changed_puts={**self._bulk.rewritten, **self._bulk.opened}, consumer=logger_consumers,
            )  # fmt: skip
            store_list, persisted_counts = persisted.with_persisted(store_list, measure)
            logger.info("PandaCodeMapPlugin: persisted_by over the attribute stores: %s; logger-named consumers: %s",
                        persisted_counts, dict(sorted(logger_consumers.counts.items())))  # fmt: skip
            # the suffix (v0.44.7): the censuses its premises rest on, over the corpus and the walked-past files --
            # every maker that may write the memory figure (R506 (b)) and every form that may turn make_logger's
            # flag on (P)
            read_trees = [*index.trees.items(), *past_trees]
            suffix_hits = loggerbuild.suffix_makers(read_trees)
            profile_turns = loggerbuild.memory_profile_turns(read_trees)
            logger.info("PandaCodeMapPlugin: suffix makers %s; memory profiling turned on at %s",
                        [(m.path, line, form) for m, line, form in suffix_hits],
                        [(m.path, line, form) for m, line, form in profile_turns])  # fmt: skip
            logger_builder = loggerbuild.LoggerBuilder(flow_view, view.of(fragment).sites, wraps_walk, elsewhere,
                                                       suffix_hits, bool(profile_turns))  # fmt: skip
            # the outside-call lock's build guard (design d5, the harness's condition 1): every callers read in the
            # tie / print / handed / unread builds shows as callers-seen in the record built on it, else no build
            callers_watch = callerswatch.CallersWatch(view.of(fragment).sites).install()
            started = time.perf_counter()
            made_loggers = logger_builder.build()
            # a build that read no pandacommon holds no Logger resting on its code unchecked (R578 (a))
            censusbuild.refuse_unchecked_kinds(self._table_hits, made_loggers)
            fragment.carried_suffixes = core_prints.carried_json(logger_builder.carried)
            logger.info("PandaCodeMapPlugin: %d logger(s); %s; carried suffixes %s", len(made_loggers),
                        loggerbuild.counts(made_loggers), fragment.carried_suffixes)  # fmt: skip
            # A PandaLogger file made at more than one site (v0.45.13, R1117 3): getLogger adds a FileHandler on every
            # call, so one process making both writes each record twice -- a count of lines overcounts runs.
            opened, unnamed_makers = panda_loggers.opened_sites(made_loggers)
            logger.info("PandaCodeMapPlugin: PandaLogger files made at more than one site: %s; makers naming no "
                        "constant: %d", {file: sites for file, sites in opened.items() if len(sites) > 1},
                        unnamed_makers)  # fmt: skip
            # One PrintSite per (log call, logger, message template) (spec 11.1 v0.44, M1 step 3): the receiver by the
            # same walk, the print's own function stopping it at its parameters.
            print_notes: dict[str, int] = {}
            made_prints = printbuild.build(flow_view, view.of(fragment).sites, wraps_walk, made_loggers, print_notes,
                                           logger_builder.carried, self._calls.typed)  # fmt: skip
            fragment.print_sites.extend(core_prints.print_site_json(one) for one in made_prints)
            logger.info("PandaCodeMapPlugin: %d print site(s); %s", len(made_prints),
                        printbuild.counts(made_prints, print_notes))  # fmt: skip
            # The corpus writers no PrintSite reads (spec 11.1 v0.44.7, M1 step 3 part 3): step 5's unread_writers_of
            # counts them per log file.
            # What each caller hands the parameter a PrintSite holds (spec 11.1, M1 step 5a-2): one walk, read by
            # log_files_of and the querier's filled() (R575 (d)).
            made_handed = handedbuild.build(flow_view, view.of(fragment).sites, wraps_walk, made_prints, unheld_forms)
            fragment.handed_loggers = [core_prints.handed_json(one) for one in made_handed]
            logger.info("PandaCodeMapPlugin: %d handed_loggers record(s); %s", len(made_handed),
                        handedbuild.counts(made_handed))  # fmt: skip
            ties: Counter[str] = Counter()
            made_unread = unreadbuild.build(flow_view, view.of(fragment).sites, wraps_walk, made_loggers,
                                            self._calls.typed, module_stores, ties)  # fmt: skip
            fragment.unread_writers.extend(core_prints.unread_writer_json(one) for one in made_unread)
            logger.info("PandaCodeMapPlugin: %d unread writer(s); %s; tie walks %s", len(made_unread),
                        unreadbuild.counts(made_unread), dict(sorted(ties.items())))  # fmt: skip
            stopped = wraps_walk.instance_stops.items()
            logger.info("PandaCodeMapPlugin: attribute steps stopped by the instance-stores census: %s",
                        sorted((f"{cls.module.path}:{cls.qualname}.{attr}", count) for (cls, attr), count in stopped))
            walked = wraps_walk.read_callers
            callers_watch.check_attributed(range(len(callers_watch.reads)), "the tie / print / handed / unread builds")
            callers_watch.check_census(walked, "the tie / print / handed / unread builds")
            callers_watch.uninstall()
            # every setting of a logging object's handlers, level, filters and propagation (M1b, panda.handlerbuild),
            # applied to the base makers' records.  After the guard: what the walk of a hit's receiver rests on goes
            # into the census (Hit.premises), not into one record
            handler_hits = handlerbuild.hits(flow_view, view.of(fragment).sites, wraps_walk, made_loggers,
                                             self._calls.typed, self._bases, past_trees,
                                             censusbuild.FACT_SOURCES)  # fmt: skip
            made_loggers = handlerbuild.apply(handler_hits, made_loggers)
            logger.info("PandaCodeMapPlugin: logger settings %s; not read: %s", handlerbuild.counts(handler_hits),
                        [(one.module.path, one.line, one.form, one.receiver) for one in handler_hits
                         if not one.read])  # fmt: skip
            fragment.loggers.extend(panda_loggers.logger_json(one) for one in made_loggers)
            # where every logger goes, read forward from the expression it comes from (M1c, panda.loggerreach): the
            # names of a print's logger where the walk backward ends at a caller nobody sees
            began = time.perf_counter()
            reach_files = core_forward.Files(index.trees.items(), past_trees)
            follower = core_forward.Follower(reach_files, flow_view, view.of(fragment).sites, self._calls.typed,
                                             self._bases, loggerreach.own_rule(reach_files),
                                             loggerreach.wrap_rule(reach_files), censusbuild.FACT_SOURCES,
                                             loggerreach.logs)  # fmt: skip
            logger_reading = loggerreach.read(reach_files, follower, panda_loggers.by_key(made_loggers),
                                              censusbuild.FACT_SOURCES)  # fmt: skip
            logger.info("PandaCodeMapPlugin: loggers followed from %d source(s) (%.1f s); lost: %s; of no listed form: "
                        "%s; prints a value from outside may come to: %s", len(logger_reading.reaches),
                        time.perf_counter() - began,
                        [(one.source.site.span.module.path, one.source.site.span.line,
                          [(step.module.path, step.line, step.use) for step in one.lost][:5])
                         for one in logger_reading.reaches if one.lost],
                        [(one.source.site.span.module.path, one.source.site.span.line)
                         for one in logger_reading.reaches if one.source.names is None and not one.source.prefix],
                        [(site.span.module.path, site.span.line, end.module.path, end.line)
                         for site, end in logger_reading.opened])  # fmt: skip
            logger.info("PandaCodeMapPlugin: the callers guard over the tie / print / handed / unread builds (%.1f s): "
                        "%d callers read(s) of %d definition(s), every one named", time.perf_counter() - started,
                        len(callers_watch.reads), len(set(callers_watch.reads)))  # fmt: skip
            walked = walked | origins.read_callers  # the texts' tracing comments rest on callers-seen too
            logger.info("PandaCodeMapPlugin: unheld references (%s) over %d walked definition(s): %s", unheld_figures,
                        len(walked), unheld.counts(unheld_hits, walked))  # fmt: skip
            # The stamp's censuses (spec 1.5 / 11.1, M1 step 4a): the five this stage ran, with the verdicts of the
            # premises resting on them -- already applied to the records above, recorded for the reader to name; the
            # table facts' census ran at prepare, which refuses a pin that breaks one.
            fragment.censuses = [core_census.census_json(one) for one in censusbuild.stamps(
                profile_turns, suffix_hits, logger_builder.suffix_makers_read, corpus_loads, past_loads, wsgi,
                module_stores, made_unread, self._table_hits, unheld_hits, nonlocal_stores=nonlocal_stores,
                level_names=censusbuild.level_name_hits(read_trees), instances=instances,
                write_premises=write_premises, handlers=handlerbuild.stamp(handler_hits),
                sources=loggerreach.stamp(logger_reading))]  # fmt: skip
            # after the stamp, whose verdicts the walk backward's answers rest on: the reading is kept for the prints
            # that walk does not read whole, and has to hold what it says of the others
            backward = logfiles.LogFilesReader(fragment)
            loggerreach.refuse_disagreement(logger_reading, backward)
            kept_by = loggerheld.HeldReading(flow_view, view.of(fragment).sites, wraps_walk, follower.every).of(
                backward.sites())  # fmt: skip
            logger.info("PandaCodeMapPlugin: prints through an attribute of their own object, stored once: %s",
                        [(one.store.module.path, one.store.line, one.attribute, len(one.prints)) for one in kept_by])
            fragment.logger_reach = loggerreach.reading_json(logger_reading, loggerreach.asked_here(backward), kept_by)
            # the fills (E6, M2b step 9, design_e6 d4; R1500 / R1508 - R1513, R1518, R1524): each spec object filled
            # from a fetched row, with the read site it comes from, how the row is picked, whether its attributes pair
            # with the select's columns (no instance store shadowing the attribute list, by the instance-stores census)
            # and whether the value is stored unchanged, with the premises those rest on and their verdicts -- after
            # the stamp, whose censuses give them
            built_fills, fill_counts = fillrecords.build(self._modules, self._calls, index, corpus_span_of, read_at,
                                                         fill_texts, instances, fillrecords.verdict_in(fragment))
            fragment.fills.extend(fillrecords.fill_json(one) for one in built_fills)
            logger.info("PandaCodeMapPlugin: %d fill(s); picks %s, attributes %s, stores %s, classes by %s; read null "
                        "at %s", fill_counts.fills, dict(sorted(fill_counts.picks.items())),
                        dict(sorted(fill_counts.attributes.items())), dict(sorted(fill_counts.stores.items())),
                        dict(sorted(fill_counts.classes.items())), fill_counts.read_null)  # fmt: skip
            self._records.update((row.owner, row) for row in fragment.reach_graph)
            logger.info(
                "PandaCodeMapPlugin: %d call site(s), %d definition(s); %s",
                len(found),
                len(index.records),
                dict(sorted(builder.report.items())),
            )
            logger.info(
                "PandaCodeMapPlugin: %d assign(s), %d binding(s), %d call binding(s) of objects, %d write(s)",
                assigned,
                bound,
                handed,
                written,
            )
        lap("the records")
        if old:
            # What each write gives each column it writes; the ways of the ones a guard's way ends at are read with the
            # guards'.
            writes: list[SetFrom] = []
            (
                sql_subjects,
                sql_junctions,
                sql_coverage,
                self._uncovered_tables,
                bound_text,
                self._unexplained_writes,
                reading_stops,
            ) = sqlwrite.extract(
                self._modules,
                self.map_id,
                self._version,
                attributor,
                row_keys=fragment.row_key_sources,
                key_froms=fragment.key_froms,
                set_froms=writes,
                write_prints=fragment.write_prints,
            )
            # On the fragment rather than on the plugin, because a gate reads the
            # fragment: "which junctions guard on a value nothing selects on" is a
            # question whose answer is half in the nodes and half in what the
            # build could not read, and a gate that could only see the first half
            # would report every unreadable ``WHERE`` as a disagreement.
            fragment.reading_stops.extend(sqlwrite.distinct_stops(reading_stops))
            self._stop_disagreements = _stops_read_again(
                self._modules, self._roots, fragment.reading_stops
            )
            fragment.subjects.extend(sql_subjects)
            fragment.junctions.extend(sql_junctions)
            fragment.coverage.extend(sql_coverage)
            fragment.diagnostics.extend(bound_text)
            # The read side's denominator after the write side's, as the report lists them.
            fragment.coverage.extend(read_cov)

            lap("the SQL slice")
            # The values the read side selects rows on are attached to the subject
            # rather than kept apart, so the invariants can compare them with what
            # the junctions write.
            selected = side.values
            gated = sqlwrite.selection_gates(self._modules, attributor, self._never_written)
            for subject in fragment.subjects:
                readers = selected.get(subject.name, {})
                subject.selected_values = sorted(readers)
                subject.selected_by = {
                    value: sorted(use.selected_by)
                    for value, use in sorted(readers.items())
                    if use.selected_by
                }
                subject.updated_by = {
                    value: sorted(use.updated_by)
                    for value, use in sorted(readers.items())
                    if use.updated_by
                }
                subject.selection_gates = sorted(gated.get(subject.name, ()))

            # A function that writes a status both ways produces one junction from
            # each recognizer under the same name.  Storage merges on the name, so
            # without this the second silently replaces the first's branches.
            lap("the selected values")
            fragment.junctions = _merge_junctions(fragment.junctions)
            fragment.subjects = _unique_subjects(fragment.subjects)
            cut = progress.spec_length_limits(self._modules)
            for subject in fragment.subjects:
                if subject.qualifier_kind == "spec":
                    subject.truncated_to = cut.get((subject.spec_class, subject.attribute))

            # Which other kind of row one of the owner's queries asks for in the
            # same statement as the rows it decides about.  After the merge because
            # it reads the junction's subject, and restricted to the statement
            # because the owner-wide version is the join this corpus has twice
            # charged for: it would open 113 junctions where the statement opens 31.
            for junction in fragment.junctions:
                here = junction.subject.rpartition(".")[0]
                junction.joined_entities = sorted(
                    {
                        entity
                        for group in side.joins.get(junction.owner, ())
                        if here in group
                        for entity in group
                    }
                    - {here}
                )

            # After the merge, because it annotates branches rather than making
            # them: the decision a knight makes in memory is already a junction,
            # and what this adds is the row its flush needed to land.  Reads the
            # callers with ``audited`` rather than ``attributor`` -- it asks which
            # class an attribute write is on, which is the progress slice's own
            # question, and that slice learns element types before asking it.
            lap("merging")
            self._flush_guards = flush.attach(
                fragment.junctions,
                self._modules,
                audited,
                row_keys=fragment.row_key_sources,
                # Each flush call's records, read from the methods' own the SQL slice made.
                key_froms=fragment.key_froms,
            )
            if self._flush_guards:
                logger.info(
                    "PandaCodeMapPlugin: %d branch(es) told what the row had to say for "
                    "the flush that persists them",
                    self._flush_guards,
                )

            # Promotion last, because criterion 3 reads the extracted branches.
            # Everything the slices found is kept; the criteria say which subjects
            # the code treats as deciding something.
            lap("flush")
            criteria = promotion.criteria_for(
                fragment,
                promotion.gated_fields(self._modules),
                progress.declared_vocabularies(
                    self._modules, progress.spec_attributes(self._modules)
                ),
            )
            criteria = promotion.close_over_passthrough(fragment, criteria)
            self._unmarked = promotion.apply(fragment, criteria)

            # A column name the code builds from a mapping key.  Where the keys
            # cannot be read the statement names no column, which in the map looks
            # exactly like a statement that writes none -- so the count is carried
            # to the build report, file by file in the coverage matrix, rather than
            # left as that silence: a key the walk loses shows as one fewer named.
            census: dict[str, sql.KeyColumnCensus] = {}
            for module in self._modules:
                counts = [sql.key_column_census(func) for func, _owner in functions_with_owner(module.tree)]
                total = sql.KeyColumnCensus(*(sum(part) for part in zip(*counts, strict=True))) if counts else None
                if total is not None and total.loops:
                    census[module.rel_path] = total
                    fragment.coverage.append(
                        CoverageStat(
                            slice_name=KEY_BUILT_SLICE_NAME,
                            file=module.rel_path,
                            candidates=total.loops,
                            explained=total.resolved,
                        )
                    )
            self.key_columns = sql.KeyColumnCensus(
                *(sum(part) for part in zip(*census.values(), strict=True))
            ) if census else sql.KeyColumnCensus(0, 0, 0)

            # After promotion, which marks the subjects and drops none: the reach
            # figure is over every junction the slices produced.
            # Classified once and handed to both readers of it: the trigger slice
            # builds entry points from it, and the log sites need the same fact to
            # say whether a reader re-evaluates.
            lap("promotion")
            cadence = trigger.classify(
                self._modules, {b.interface.split(".")[-1] for b in channels}
            )
            self._uplinks = trigger.worker_uplinks(self._modules)
            # The second crossing, and it needs the junctions the first does not:
            # a dispatched worker is recognisable from the corpus alone, while a
            # plain construction is only worth indexing where the class it builds
            # decides something.
            self._built = trigger.construction_uplinks(
                self._modules, fragment.junctions, set(declarations)
            )
            self._reached = trigger.attach(
                fragment.junctions,
                self._modules,
                {b.interface.split(".")[-1] for b in channels},
                _merge_uplinks(self._uplinks, self._built),
            )
            # Why the rest have none.  A bare ratio is one number covering three
            # situations, only one of which is work this slice could do, and the
            # report cannot tell them apart from the ratio alone.
            self._unreached = trigger.unreached_reasons(
                fragment.junctions,
                self._modules,
                {b.interface.split(".")[-1] for b in channels},
            )
            # What each junction consults, as opposed to what starts it.  The one
            # edge out of a junction that a reader can follow without resolving a
            # name, and the only route from an arm to the aggregate it decided on.
            self._consults = trigger.attach_calls(fragment.junctions, self._modules)
            lap("the trigger slice")
            # Where the corpus's functions run: the processes and threads it starts, and the modules it runs by a name it
            # does not spell (records only; no edge moves).
            if self._calls is not None:
                fragment.process_starts = processes.process_starts(self._calls, self._modules)
                fragment.module_dispatches = processes.module_dispatches(self._calls, self._modules)
                # And the files one function writes and another lists by a pattern: a run's start the calls do not show.
                fragment.file_channels = filechannels.channels(self._calls.types, self._modules)
                logger.info("PandaCodeMapPlugin: %d file channel(s)", len(fragment.file_channels))
            lap("processes")
        # The flow's premise, over the corpus: no with goes on past a raise in its body.
        fragment.managers_read, fragment.swallowing_managers = flow.swallowing_managers(
            (module.rel_path, module.tree) for module in self._modules
        )
        if old:
            # Who calls each owner, by what the receiver is declared to be -- the
            # other direction from ``calls``, and the one a transition's movers
            # are answered from.
            if self._calls is not None:
                _attach_called_from(fragment.junctions, self._calls)
                # And which of those routes never run an arm, by the constants they hand: a read site's not_run, of a
                # junction's branches.
                _attach_not_run_on(fragment.junctions, self._calls)
            lap("callers")
        # Where a row a statement keeps is carried on to: after the reach
        # record, whose holes and database calls it reads, over every junction
        # the map keeps.
        # Read by the build's report rather than logged, so that the census
        # appears where the other read-side counts do and nothing changes for
        # the readers that only check the map.  The gap between the middle two
        # is the finding: an empty ``crosses_to`` on a statement that plainly
        # hands its rows on would otherwise read as "these rows go nowhere".
        record = reach.ReachGraph(fragment.reach_graph, view.of(fragment)) if self._calls is not None else None
        if old:
            # Where the walk reaches the database through calls with a statement's rows in its binds: the KeyFroms'
            # sources across calls, read in the next step.
            landings: dict[str, list] = {}
            # And what each endpoint's function returns of a statement's rows -- where they are in its answer -- read in
            # the same walks, for the endpoints below.
            returned: dict[str, sqlwrite.Returned] = {}
            self.crossings = sqlwrite.attach_crossings(
                fragment.read_sites,
                self._modules,
                fragment.junctions,
                self._calls,
                record,
                landings=landings,
                returned=returned,
                returning=frozenset(owner for _version, _route, owner in endpoints.routes(self._modules)),
            )
            lap("crossings")
            # Where each write's row keys were filled from, and who handed a guarded write its keys: read by the carry,
            # which reads a call where it lands, so after the reach record and with it.
            sqlwrite.attach_key_sources(
                fragment.row_key_sources,
                fragment.junctions,
                self._calls,
                record,
                key_froms=fragment.key_froms,
                read_sites=fragment.read_sites,
                # Whose rows a read site's tables hold, for an INSERT's mark: off the attributor that learned the tables.
                table_class=attributor.class_for_table,
                # The objects no write persists: their arms read as the attribute slice reads them.
                modules=self._modules,
                attributor=audited,
                landings=landings,
                # An object an API endpoint returns goes into the request's answer: its hop ends there.
                replying={owner: f"{version} {route}" for version, route, owner in endpoints.routes(self._modules)},
            )
            # The routes of calls on which each write never runs, its records all made (the objects' last).
            sqlwrite.attach_routes(fragment.key_froms, self._calls)
            # The parameters the key records' sources end at, each pointed at its ParameterFrom: read with the guards'.
            key_parameters = sqlwrite.parameter_ends(fragment.key_froms)
            # And each parameter a read site's or a junction's value waits for, or a kept bind of a branch is filled
            # with, each value saying whose it is: what the callers hand ``lockJobOutputReport``'s ``time_limit``.
            key_parameters += sqlwrite.needed_parameters(
                fragment.read_sites, fragment.junctions, {module.rel_path: module.tree for module in self._modules}
            )
            lap("key sources")
            # Where each function holding an arm is entered from, the tests each way in sits under, and why those may not
            # be every way: a reader rules an arm out by them, reading their names with the GuardFroms below.
            fragment.entered_froms = entered.entered_froms(
                fragment.junctions,
                {module.rel_path: module.tree for module in self._modules},
                self._calls,
                record,
                view.of(fragment).open_calls() if self._calls is not None else [],
                [(route, owner) for _version, route, owner in endpoints.routes(self._modules)],
                endpoints.handlers(self._modules),
            )
            lap("ways in")
            # Where a process is sent a signal, the process it reaches, and every way into the call with its tests (records
            # beside; the tests' names are read below, as an entered function's are).
            if self._calls is not None:
                fragment.process_kills = processes.process_kills(
                    self._calls, self._modules, record, fragment.process_starts
                )
                fragment.signal_handlers = processes.signal_handlers(
                    self._calls, self._modules, record, fragment.process_starts, fragment.module_dispatches
                )
                # And what the classes on those ways test of their own fields, and every change of those: what a kill
                # changes, and what reads it after.
                fragment.field_states = fieldstate.field_states(
                    self._modules, processes.kill_owners(fragment.process_kills)
                )
        lap("kills")
        # Where each function begins and ends its transactions, and the row locks each statement it runs takes: how
        # long a row a statement locks stays locked (reactivatePendingTasks_JEDI's UPDATE in a loop over its select's
        # rows, one transaction from 4694 to 4749).
        # And the calls that may end one below them (panda.hiddenends), marked on the trees for the runs' readings.
        if self._calls is not None:
            self._hidden = hiddenends.HiddenEnds(view.of(fragment).sites, lambda cls: [
                one for some in self._bases.below(cls) for one in some],
                hiddenends.texts_that_end(fragment.statements, fragment.statement_runs))  # fmt: skip
            self._hidden.mark()
        fragment.transactions = transactions.read(
            self._modules, reach._Names(self._calls.types).of if self._calls is not None else None,
            self._hidden.through if self._hidden is not None else None,
        )  # fmt: skip
        if self._hidden is not None:
            fragment.def_ends = [defends.def_ends_json(one) for one in defends.read(self._hidden.index, self._hidden.at)]
        through = [one for held in fragment.transactions for one in held.through or ()]
        logger.info("PandaCodeMapPlugin: calls that may end their caller's transaction: %d by a commit, %d by a "
                    "rollback alone, %d as a with is left, in %d function(s)",
                    sum(one.ends[0].kind == hiddenends.COMMIT for one in through),
                    sum(one.ends[0].kind == hiddenends.ROLLBACK for one in through), sum(one.leaves for one in through),
                    sum(bool(held.through) for held in fragment.transactions))  # fmt: skip
        lap("transactions")
        if old:
            # What each name an arm's tests read holds, way by way across calls: placed as the key sources' carry
            # places calls, ending at the read sites' rows as theirs do -- and the tests of the ways in too.
            # And what the object each arm writes, and the value each passthrough arm hands on, hold: a reader binds a
            # guard's name to the arm's row where the two ways end alike.  And what each field of self a definition the
            # conditions call reads holds: a reader runs it on the object (``self.add_result.is_succeeded()``).
            # The reader of those ways is kept: the runs' keys read a binding they read no further as it does.
            values = heldfrom.value_reader(
                fragment.junctions,
                fragment.read_sites,
                {module.rel_path: module.tree for module in self._modules},
                self._calls,
                record,
                columns=getattr(self, "_columns", None),
            )
            (
                fragment.guard_froms,
                fragment.parameter_froms,
                fragment.set_froms,
                fragment.write_froms,
                fragment.field_froms,
            ) = heldfrom.guard_froms(
                fragment.junctions,
                fragment.read_sites,
                {module.rel_path: module.tree for module in self._modules},
                self._calls,
                record,
                writes,
                reader=values,
                entered=[*fragment.entered_froms, *processes.kill_ways(fragment.process_kills)],
                parameters=key_parameters,
                key_froms=fragment.key_froms,
                fields=runnable.condition_fields(
                    fragment.junctions,
                    {module.rel_path: module.tree for module in self._modules},
                    self._calls,
                    record,
                    entered=fragment.entered_froms,
                ),
            )
            logger.info("PandaCodeMapPlugin: %d SetFrom(s) read of %d written", len(fragment.set_froms), len(writes))
            if getattr(self, "_columns", None) is not None:
                # what each object SetFrom's valuesMap does to the value on its way to the column (R851 (ii) / R879)
                set_counts = sqlwrites.with_set_transforms(fragment.set_froms, self._columns)
                logger.info("PandaCodeMapPlugin: object SetFroms by their flush's transforms: %s",
                            ", ".join(f"{k} {v}" for k, v in set_counts.items()))  # fmt: skip
        # The Writes (spec 11.1), written once the old map's SetFroms are read: a bind's values stand in from them,
        # closed only where every way ends at a constant and the run's dict is let out nowhere in its function (M2
        # step 3b, R773 / R775; sqlwrites.with_bind_values), which the stores' own values are logged against.  Nothing reads fragment.writes before the dump.
        if self._calls is not None:
            set_froms = fragment.set_froms if old else []
            # a put whose vars change before its run: the SetFroms at it stop, so its binds read open (R1067 2)
            rewritten = bulktie.with_rewrite_stops(set_froms, getattr(self, "_bulk", None))
            logger.info("PandaCodeMapPlugin: bulk tie: %d SetFrom(s) at a rewritten put stopped", rewritten)
            store_list, bind_counts, unheld_binds = sqlwrites.with_bind_values(store_list, set_froms,
                                                                              flow_view)  # fmt: skip
            # The record is what the stores into each run's dict say, off the new records (panda.bindvalues).  What the
            # SetFroms say beside it is logged alone.
            bind_fills = bindfills.BindFills.of_fragment(fragment, view.of(fragment).sites)
            store_list, said_counts, unsaid = bindvalues.with_fill_values(
                store_list, bindvalues.BindConstants(bind_fills))
            logger.info("PandaCodeMapPlugin: bind values (fills): %s", said_counts)
            for lacked in unsaid:
                logger.info("PandaCodeMapPlugin: values only the SetFroms say: %s:%d %s %s", lacked.path, lacked.line,
                            lacked.bind, [value.value for value in lacked.values])  # fmt: skip
            against = [(lacked.path, lacked.line, lacked.bind) for lacked in unsaid if lacked.closed]
            if against:
                logger.warning("PandaCodeMapPlugin: %d bind(s) whose stores are all read and lack a value the SetFroms "
                               "give, to be read by hand: %s", len(against), against)  # fmt: skip
            fragment.writes.extend(store_writes.write_json(one) for one in store_list)
            # The class families writers_of asks (M3 row 2, panda.writesreader): the orders and the classes below as
            # core.bases reads them, for every class that owns a Write's attribute, every spec class with a column, and
            # every class below one of those -- what a dump's reader cannot read again.
            asked = [one.attribute.owner for one in store_list if one.attribute is not None]
            asked += [one.attribute.owner for one in self._spec_columns.records]
            built_families = writesreader.families(asked, store_builder.mro, store_builder.runs_as)
            fragment.class_families = [writesreader.family_json(one) for one in built_families]
            logger.info("PandaCodeMapPlugin: class families: %d, %d with an order not read, %d with a class that may "
                        "be below", len(built_families), sum(one.mro is None for one in built_families),
                        sum(bool(one.unresolved) for one in built_families))  # fmt: skip
            logger.info("PandaCodeMapPlugin: bind values (stand-in, set_froms): %s; SetFrom keys no Write holds: %s",
                        bind_counts, unheld_binds[:20])  # fmt: skip
        if old:
            # What is set on the object a changed-attributes write writes, in its function and on each way in: which
            # columns a run of it can write.
            if self._calls is not None:
                wholes = wholewrites.attach(fragment, self._calls)
                logger.info("PandaCodeMapPlugin: %d changed-attribute write(s) read way by way", wholes)
            lap("guard sources")
            # An INSERT keyed by a field of an object of its class handed in is new where the field was given a value
            # before it on every way -- in the function, or in the callers the parameter's ways reach.
            sqlwrite.handed_births(
                fragment.key_froms, fragment.junctions, fragment.write_froms, fragment.parameter_froms, self._modules
            )
            # The fields an arm pair gives one object from one other object under the same tests, off the records alone.
            fragment.fields_given = fieldsgiven.given(fragment.junctions, fragment.write_froms)
            logger.info("PandaCodeMapPlugin: %d function(s) give an object fields from one other object", len(fragment.fields_given))
            # An arm whose write runs only where an earlier statement changed its object's row: the row held that
            # statement's terms (activateJob's INSERT after its DELETE of the 'assigned' or 'defined' row) -- read after the
            # write records, which say which statement's rows filled an object.
            gated_arms = rowgates.attach(fragment.junctions, self._modules, audited, fragment.write_froms)
            logger.info(
                "PandaCodeMapPlugin: %d branch(es) told the row an earlier statement's count gates them on", gated_arms
            )
            # And the guards a callee puts on the row of the object it is handed, carried through forwarders to the arms
            # whose assignment reaches the call (setupper's arms through TaskBuffer.updateJobs to archiveJob / updateJob).
            handed_arms = handedguards.attach(fragment.junctions, self._modules, audited)
            logger.info("PandaCodeMapPlugin: %d branch(es) told the row a callee of their object guards", handed_arms)
            # And at each INSERT making a row of an object written whole, the value its class's map gives a field no code
            # set: an arm a reader asking who wrote that value finds.
            sqlwrite.unset_births(
                fragment.junctions,
                fragment.key_froms,
                progress.spec_unset_values(self._modules),
                self._modules,
                fragment.map_id,
                fragment.derived_from,
            )
            # Each branch's comparisons of an object's attribute with constants, the object placed in its class, now that
            # every recognizer has made its branches: read by the progress slice's own attributor.
            atoms = progress.attach_condition_atoms(
                fragment.junctions, self._modules, audited, declarations, fragment.guard_froms
            )
            logger.info("PandaCodeMapPlugin: %d branch(es) compare an attribute with constants", atoms)
            # What the function prints under a test of the row count of a run each write lands at: whether it landed.
            sqlwrite.attach_count_prints(
                fragment.key_froms,
                fragment.junctions,
                progress.spec_setters(
                    self._modules,
                    {cls: attributor.declared_attributes(cls) for cls in attributor.declared_classes()},
                ),
            )
            # Where each write's values print, with the arms its KeyFroms say land there, now that those are all said.
            printed_writes = sqlwrite.attach_write_arms(fragment.write_prints, fragment.key_froms)
            logger.info("PandaCodeMapPlugin: %d write statement(s) print their text and bind map", printed_writes)
            # Each message a run sends and the function another run takes it with: beside reach, not in it.
            sent = messages.sends(self._modules, self._calls)
            fragment.message_edges = messages.edges(self._modules, self._calls, values, sent)
            # And which column each payload key names rows by in the receiver's run, read from the key and parameter
            # records.
            messages.attach_received_as(fragment.message_edges, fragment.key_froms, fragment.parameter_froms)
            # Every receiver and each type it takes, with the sends of it; a type nothing in PanDA sends came from
            # outside, through a boundary of its own.
            fragment.message_receivers, message_boundaries = messages.receivers(
                self._modules, self._calls, self.map_id, self._version, {messages.TYPE_KEY: sent}
            )
            fragment.boundaries.extend(message_boundaries)
            logger.info(
                "PandaCodeMapPlugin: %d send(s), %d message edge(s), %d receiver type(s), %d message boundary/boundaries",
                len(sent),
                len(fragment.message_edges),
                len(fragment.message_receivers),
                len(message_boundaries),
            )
            # Which definitions a reader may run with a run's values: the ones the arms' path conditions call, the hooks
            # and decoders the guards' ways go through, and those whose returns a write's value way goes through.
            fragment.runnables = runnable.runnables(
                fragment.junctions,
                {module.rel_path: module.tree for module in self._modules},
                self._calls,
                record,
                fragment.guard_froms,
                fragment.parameter_froms,
                entered=fragment.entered_froms,
                # The class each argument of a condition's call is placed in, as the arms' objects are.
                attributor=audited,
                # The definitions a write's value way goes through the value of, and the selects a run on laid rows asks.
                write_froms=fragment.write_froms,
                read_sites=fragment.read_sites,
            )
        lap("runnables")
        # What the schema and the corpus say of each table named, for a reader asking rows: the write records all
        # made, read inside the calls and the schema as the read sites were.
        row_classes = tables.row_classes(self._schema or {}, attributor)
        spec_classes = {cls: attributor.declared_attributes(cls) for cls in set(row_classes.values())}
        fragment.tables = tables.records(
            fragment.statements,
            creation.created(store_list, row_classes, spec_classes, bind_fills) if self._calls is not None else {},
            attributor,
            attributor.class_for_table,
            self._schema or {},
            self._keys or {},
            self._partitions,
            self._declaring,
            self._references,
        )
        if old:
            # And what each column of a table's rows is written with, by the writes read above: which statuses its rows
            # can be in, and which they never are (a write's value ruled out on its way, up through its callers).
            # no changed values (item 260 d2 (a), R1372): an only-changed route falls through to the general reading at
            # the call; heldfrom's changed_values, whose [] excluded every value for an object it read as untouched, is gone
            excluder = Excluder(self._calls) if self._calls is not None else None
            tables.attach_column_values(fragment.tables, fragment.set_froms, attributor, excluder)
            for site, outer in sorted((excluder.open_routes if excluder is not None else {}).items()):
                logger.info("PandaCodeMapPlugin: a table's own text at %s, routes left open: %s", site, ", ".join(sorted(outer)))
        else:
            for table in fragment.tables:
                table.column_values = None
        lap("tables")
        # The candidate moves of each class's table family (M2b step 10, design_life d2; panda.moves): read on fresh
        # parses of the modules, by the KeyFroms and TableRecords above and the calls into and out of a function this
        # build's view places (its hand-ins set above); and the archive facts prepare checked against the DDL.
        if self._calls is not None:
            built_moves, built_strays = moves.build(fragment.writes, fragment.tables, self._moves_context(fragment))
            fragment.moves = [moves.move_json(one) for one in built_moves]
            fragment.move_strays = [moves.stray_json(one) for one in built_strays]
            logger.info("PandaCodeMapPlugin: moves: %d candidate(s), %d closed; %d stray DELETE run(s)",
                        len(built_moves), sum(one.closed for one in built_moves), len(built_strays))  # fmt: skip
        fragment.archive = self._archive or {}
        fragment.ddl_writers = self._ddl_writers or {}
        lap("moves")
        # The tables keeping an attribute's past values (spec 1.4 HistoryOf; M3 row 1, panda.histories): found by the
        # SQL Writes, the SpecColumn records and the TableRecords above, each value traced to the attribute in its
        # recorder.
        if self._calls is not None:
            named_in = {str(one["key"]["text"]): frozenset(str(use["table"]["name"]).lower() for use in one["tables"])
                        for one in fragment.statements}  # fmt: skip
            built_histories = histories.build(fragment.writes, fragment.tables, self._spec_columns, named_in,
                                              self._histories_context(fragment))  # fmt: skip
            fragment.histories = [histories.history_json(one) for one in built_histories]
            logger.info("PandaCodeMapPlugin: histories: %s", [
                f"{one.table.name}.{one.value.column}: {'/'.join(way.kind for way in one.derivations)}"
                f"{', followed' if one.followed else ''}" for one in built_histories])  # fmt: skip
            logger.info("PandaCodeMapPlugin: followed statuses whose history row may be missing or wrong: %s", {
                f"{one.table.name}.{one.value.column}": (
                    len(one.recorded.between), len(one.recorded.unrecorded), len(one.recorded.not_read))
                for one in built_histories if one.recorded is not None})  # fmt: skip
            # what the code that runs where no call is written writes (v0.45.43, panda.uncalledcode): the last of the
            # stamp's censuses, over the tables whose past the histories above keep
            if fragment.censuses is not None:
                reached = uncalledcode.UncalledCode(view.of(fragment).sites, fragment.statements,
                                                    fragment.statement_runs)  # fmt: skip
                followed = uncalledcode.followed_tables(built_histories, fragment.tables)
                uncalled = uncalledcode.stamp(reached.hits(), followed)
                if uncalled is not None:
                    fragment.censuses.append(core_census.census_json(uncalled))
                    logger.info("PandaCodeMapPlugin: code that runs where no call is written: %s; %s",
                                dict(Counter(one["form"] for one in uncalled.hits or ())),
                                [(one.key, one.verdict) for one in uncalled.premises])  # fmt: skip
        lap("histories")
        if self._calls is not None:
            # The file a process's stream lands in, where a service template starts its script with a redirect: the
            # daemon master's stdout lines are in panda_daemon_stdout.log.
            fragment.stream_redirects = streamfiles.redirects(self._source_root, self._modules)
        if old:
            # Which classes a run-time dispatch could have picked.  A candidate
            # set, never an attribution: P1-11 refused to name the single class a
            # run-time receiver is, and this says "one of these", which is the
            # shape the map already trades in.
            self._dispatching = trigger.attach_dispatch(fragment.junctions, self._modules)

            # Which file each node's diagnostics land in, for every junction the
            # map keeps, as the trigger reach is.
            self._log_files = logfile.attach(fragment, self._modules, cadence)
            self._declared_files = logfile.declared_files(self._modules)
            # Which services' processes write each of those files: the proxy mixins' two by the import that binds
            # their logger again in JEDI's processes.
            if self._calls is not None:
                fragment.log_file_services = logfile.file_services(self._modules, self._calls.types, self._declared_files)
                # The factories' plugins (read before the read side), and which processes the master starts, as the
                # instance's record configures them -- empty without one.
                fragment.plugin_factories, fragment.plugin_choices = plugin_factories, plugin_choices
                fragment.process_items = factories.process_items(self._calls, self._modules)

            lap("dispatch and log files")
            # After the log files, because the file an emit lands in is resolved
            # from the module that writes the line.  Reads the callers with
            # ``audited`` for the reason the flush pass does: it asks which class
            # an attribute belongs to, which is the progress slice's question.
            self._emits = emit.attach(fragment, self._modules, audited)
            if self._emits:
                logger.info(
                    "PandaCodeMapPlugin: %d branch(es) carry the line the code writes",
                    self._emits,
                )

            lap("emits")
            # Last, because it keys on the anchor every other pass has finished
            # placing.  Chooses the text a reader would be given; reading it is
            # nobody's business at build time.
            self._glossed = reading.attach(fragment, self._modules)

            lap("glosses")
            # What every function prints, as the skeleton reads it with nothing
            # asked: the rows the querier walked each function for.  Counted a
            # second way off the syntax tree, so that a call the skeleton leaves
            # out fails ``prints-are-counted`` instead of reading as a line the
            # code cannot print.
            fragment.function_prints.extend(self._function_prints())
            fragment.print_calls = _print_calls(self._modules)
            # Where a method sets attributes of self by a computed name -- a spec's __init__, pack, __setstate__: the
            # writers of every column at once that the junctions' named assigns do not hold.
            fragment.spread_sets = spreads.spread_sets(self._modules)
            # Which of those prints every way through a row loop's hand-on passes: what a run's lines name each row
            # a statement handed on by.
            sqlwrite.attach_hand_on_prints(fragment.read_sites, fragment.function_prints, self._modules)
            # And which print, after a row loop, every element of a list the loop puts each row into.
            sqlwrite.attach_list_prints(fragment.read_sites, fragment.function_prints, self._modules)
            # And which print a reader takes each statement's run time from: before it on every way, nothing between
            # that can wait.
            timed = timing.attach(fragment.read_sites, self._modules)
            logger.info("PandaCodeMapPlugin: %d read site(s) have a print timing their run", timed)
            # Which of those prints every path to an arm passes, and which of their
            # holes hold a column of the row the arm writes: what tells the run that
            # wrote a value from the runs that only printed the same lines.
            # Where each function's runs start, read before the must prints: a print's mark is read where its run's logger
            # is made.
            run_reader = (
                runs.start(fragment, self._modules, self._calls, values.binding_rows if values is not None else None)
                if self._calls is not None
                else None
            )
            self._must_prints = mustprints.attach(
                fragment.junctions,
                fragment.function_prints,
                self._modules,
                self._declarations,
                fragment.key_froms,
                fragment.tables,
                self._calls,
                fragment.field_froms,
                fragment.write_froms,
            )
            logger.info("PandaCodeMapPlugin: %d branch(es) have a print every path to them passes", self._must_prints)
            # And for each place a guard's constant is set, the prints that tell whether it ran in a turn.
            placed = mustprints.attach_at_prints(fragment.guard_froms, fragment.function_prints, self._modules)
            logger.info("PandaCodeMapPlugin: %d guard place(s) have the prints of their turns", placed)
            # And for each loop holding prints, which a turn prints at most once, every turn, or unless it leaves early.
            looped = mustprints.attach_loop_prints(fragment.function_prints, self._modules)
            logger.info("PandaCodeMapPlugin: %d loop(s) hold prints a turn prints at most once", looped)
            # And for each print, the tests whose branches hold it: which way each went on a pass that printed it.
            tested = exitkeeps.attach_print_tests(fragment.function_prints, self._modules)
            logger.info("PandaCodeMapPlugin: %d print(s) under a test of their function", tested)
            lap("prints")
            # How a started process and a run its target dispatches end: each way out with its tests and the prints on it;
            # and the prints before each call on a kill's ways.
            if self._calls is not None:
                print_lines = processes.printed_lines(fragment.function_prints)
                fragment.process_ends, fragment.run_ends = processes.process_ends(
                    self._calls, self._modules, fragment.process_starts, fragment.module_dispatches, print_lines
                )
                processes.attach_kill_prints(fragment.process_kills, self._modules, print_lines)
                if record is not None:
                    placed_streams = streamfiles.attach(
                        fragment.function_prints, fragment.stream_redirects, self._calls, record, fragment.module_dispatches
                    )
                    # A started process's traceback, where its target raises past its handlers, is in its stderr's file.
                    placed_rows = streamfiles.attach_uncaught(
                        fragment.process_ends, fragment.stream_redirects, self._calls, record, fragment.module_dispatches
                    )
                    logger.info(
                        "PandaCodeMapPlugin: %d template redirect(s), %d stream print(s) and %d traceback(s) placed in "
                        "their files",
                        len(fragment.stream_redirects),
                        placed_streams,
                        placed_rows,
                    )
            lap("process ends")
            # The processes the systemd units start, and what the host's logrotate stanzas stop at a rotation: production's
            # ``systemctl stop panda.service`` stops panda_httpd.service, PartOf it, and so panda.py's WSGI daemons.
            fragment.service_processes = deploy.service_processes(self._source_root, self._modules, self._deployment)
            fragment.log_rotations = deploy.log_rotations(self._source_root, self._deployment, fragment.service_processes)
            logger.info(
                "PandaCodeMapPlugin: %d unit process(es), %d rotation(s)",
                len(fragment.service_processes),
                len(fragment.log_rotations),
            )
            # What each exit of a function holding arms or prints keeps a run from: why a pass that ran no arm ran none.
            kept = exitkeeps.attach(fragment, self._modules, record, calls=self._calls,
                                    bases=getattr(self, "_bases", None))  # fmt: skip
            # The random draws deciding the order of each container a function builds.
            drawn = orderdraw.attach(fragment, self._modules, values, self._calls)
            logger.info("PandaCodeMapPlugin: %d container(s) in an order drawn at random", drawn)
            # The names a loop's own turns carry that its cuts read: what the turns before a cut one left.
            carried = turncarry.attach(fragment, self._modules, values)
            logger.info("PandaCodeMapPlugin: %d name(s) a loop's turns carry to a cut", carried)
            # The values the call of each function a test reads hands back: which of its returns a run's test took.
            returned_to = callreturns.attach(fragment, self._modules, values)
            logger.info("PandaCodeMapPlugin: %d function(s) a test calls, with their returns", returned_to)
            # The files each function adds to a job it makes, and their types and names there: which maker a job is.
            added = jobfiles.attach(fragment, self._modules, values)
            logger.info("PandaCodeMapPlugin: %d file(s) added to a job its function makes", added)
            # How the containers a kept object is handed on in were filled from what their function was handed: the sorts.
            sorted_hops = keptsorts.attach(fragment, self._modules, values)
            logger.info("PandaCodeMapPlugin: %d kept hop(s) through a sort of what a function was handed", sorted_hops)
            logger.info(
                "PandaCodeMapPlugin: %d exit(s) read, %d keep a run from an arm, %d from a call into arms, %d with a turn "
                "of a loop around their own; %d print(s) in a loop; %d with a print on every way there; %d end(s) a run "
                "falls off, %d of a loop's turn; %d loop(s); %d change point(s)",
                len(fragment.exit_keeps),
                kept,
                sum(1 for one in fragment.exit_keeps if one.calls),
                sum(1 for one in fragment.exit_keeps if len(one.turns) > (one.exit.startswith(("continue", "break")))),
                len(fragment.print_loops),
                sum(1 for one in fragment.exit_keeps if one.before),
                len(fragment.fall_offs),
                sum(1 for one in fragment.fall_offs if one.loop),
                len(fragment.loop_targets),
                len(fragment.change_points),
            )
            logger.info("PandaCodeMapPlugin: %d function(s) with arms or calls into arms; %d stopped: %s (v0.45.18)",
                        len(fragment.function_arms), len(fragment.exit_keeps_stops),
                        sorted((one.reason, one.owner) for one in fragment.exit_keeps_stops))  # fmt: skip
            lap("exits")
            if self._calls is not None:
                # Where each function's runs start, what each call of a history writer
                # can record, and the calls that write a history row in the same pass
                # as an arm: what gives a value the map sees set a time, and the log
                # lines of the run it was set in.
                started, recorded, paired, columned, rewritten = runs.attach(
                    fragment,
                    self._modules,
                    self._calls,
                    values.binding_rows if values is not None else None,
                    reader=run_reader,
                )
                logger.info(
                    "PandaCodeMapPlugin: %d function(s) start a run, %d history call(s), %d branch(es) with a history pair, "
                    "%d message hole(s) naming a column, %d branch(es) with a later write",
                    started,
                    recorded,
                    paired,
                    columned,
                    rewritten,
                )
                # The puts of a turn's key into what a function hands back, and the calls handed it, after writes of the
                # key's rows on every way of the turn: what a caller handed the key reads of the row.
                if run_reader is not None:
                    put = putwrites.attach(fragment, run_reader)
                    logger.info("PandaCodeMapPlugin: %d put(s) and call(s) of a turn's key after a write of its rows", put)
                    # The history rows a kept object's flush records after it persists the object.
                    recorded_after = keptrecorders.attach(fragment, run_reader)
                    logger.info("PandaCodeMapPlugin: %d kept write(s) at a flush with a recorder after it", recorded_after)
                # Each run key's ways, read as the guards' names are: which rows or which callers' values a key is.
                keyed, parameters_added, fields_added = heldfrom.run_key_ways(
                    fragment, values, {module.rel_path: module.tree for module in self._modules}, self._calls
                )
                logger.info(
                    "PandaCodeMapPlugin: %d run key(s) read to their ways, %d ParameterFrom(s) and %d FieldFrom(s) added",
                    keyed,
                    parameters_added,
                    fields_added,
                )
                # Each print hole, read to its ways at the print, and whose row each is: the run's own or
                # another's (insertFilesForDataset_JEDI's masterStatus, the master's row).
                holed = heldfrom.hole_ways(fragment, values, {module.rel_path: module.tree for module in self._modules})
                logger.info(
                    "PandaCodeMapPlugin: holes read to their ways, their rows: %s",
                    ", ".join(f"{row} {count}" for row, count in holed.most_common()),
                )
                # The routes handing a parameter a print's holes read a literal or a constant: the value a line says.
                if run_reader is not None:
                    handed = runs.print_handed(run_reader)
                    logger.info("PandaCodeMapPlugin: %d print(s) with a route handing a literal or a constant", handed)
                # Each route key a run's mark key holds at the route's call, unchanged between: the run's lines are the
                # route's statement's.
                routed = heldfrom.route_runs(
                    fragment, {module.rel_path: module.tree for module in self._modules}, self._calls
                )
                logger.info(
                    "PandaCodeMapPlugin: route keys and run keys of the same expression: %s",
                    ", ".join(f"{why} {count}" for why, count in routed.most_common()),
                )
                # The calls in a loop's turn into functions whose run is keyed by the turn's target, read on the runs'
                # keys: a turn's lines in another log.
                turned = exitkeeps.attach_turn_runs(fragment, self._modules, self._calls, values)
                logger.info("PandaCodeMapPlugin: %d loop(s) call a run keyed by their turn", turned)
                if values is not None:
                    # What the reader made of the object ends a field was read on so far, each end once: a limit said.
                    logger.info(
                        "PandaCodeMapPlugin: object field ends read so far by the last change touching the field: %s",
                        ", ".join(f"{kind} {len(ends)}" for kind, ends in sorted(values.field_ends.items())),
                    )
                    logger.info(
                        "PandaCodeMapPlugin: a callee's self and a carried parameter read so far, by their changes from "
                        "the entry: %s",
                        ", ".join(f"{kind} {len(reads)}" for kind, reads in sorted(values.entry_changes.items())),
                    )
                    logger.info(
                        "PandaCodeMapPlugin: a call's returns by a constant status, at a read after the call, read so "
                        "far: %s",
                        ", ".join(f"{kind} {len(marks)}" for kind, marks in sorted(values.status_ruled.items())),
                    )
                    logger.info(
                        "PandaCodeMapPlugin: a name's constant ways its own tests rule out where it is read, read so far: %s",
                        ", ".join(f"{kind} {len(marks)}" for kind, marks in sorted(values.own_ruled.items())),
                    )
                # The arms whose object no row is written from, read on the same records: what a reader of a row's
                # value skips.
                off = offrow.attach(fragment, self._modules, self._calls)
                logger.info("PandaCodeMapPlugin: %d branch(es) write their object to no row", off)
        if self._calls is not None:
            # The writes writing back the column their row held when the pass read it, locked with nothing between: on
            # the older records' arms too, where there are any, another arm a reader of the row's value skips.
            backs = readback.attach(fragment, self._modules, self._calls, values if old else None, record)
            logger.info("PandaCodeMapPlugin: %d branch(es) write back what their row held", backs)
        if old:
            if self._calls is not None:
                # And whether each other arm can leave a value other than the row's on a row made before it: what a
                # reader comparing a row's value with an arm's counts.
                made = aftermade.attach(fragment, self._modules, self._calls, record)
                logger.info("PandaCodeMapPlugin: %d branch(es) read for a row made before them", made)
                # The statements each API endpoint's calls reach, on the reach record and the read terms.
                read = endpoints.attach(fragment, self._modules, self._calls, returned, attributor)
                logger.info(
                    "PandaCodeMapPlugin: %d endpoint(s), %d statement(s) they read", len(fragment.endpoints), read
                )
                # The services whose processes run each endpoint and each started target: which machines' logs hold a
                # way's lines.
                served = deploy.attach_services(fragment, self._calls, record, self._deployment)
                logger.info("PandaCodeMapPlugin: %d endpoint(s) and start(s) with a service", served)
                # What each except handler prints when it is entered: the marks a reader of a run knows the handlers it
                # entered by, to hand the flow and the walker.
                marked = handlermarks.attach(fragment, self._modules, self._calls)
                logger.info(
                    "PandaCodeMapPlugin: %d except handler(s), %d marked", len(fragment.handler_marks), marked
                )

            # What a row a statement selects waits on besides the mover: the writes its terms on other columns ask for,
            # joined from the junctions and the key sources once the arms off their row are marked.
            woken = wakers.attach(fragment, self._calls, self._defaults)
            logger.info("PandaCodeMapPlugin: %d read site(s) with a waker", woken)
            # The prints of each put's turn saying its key or its value, on every record holding the put.
            printed = putprints.attach(fragment, self._modules)
            logger.info("PandaCodeMapPlugin: %d put(s) with a print of their turn", printed)
            lap("objects and runs")
            logger.info(
                "PandaCodeMapPlugin: %d enumeration(s), %d boundary/boundaries, "
                "%d subject(s), %d junction(s)",
                len(enums),
                len(boundaries),
                len(fragment.subjects),
                len(fragment.junctions),
            )
        # The reach rows are read in the build alone; the calls themselves are the CallSite records.
        if not old:
            fragment.leave_out(["reach_graph"])
        return fragment

    def _function_prints(self) -> list[FunctionPrintsNode]:
        """One node per function that prints, read by :func:`trace.function_prints`.

        The walk reads each file again, from the same root, and a file whose
        text differs from the build's reading of it means the corpus moved
        under the build: the build is void, and saying so beats storing rows
        from one tree beside nodes from another.
        """
        shas = {module.rel_path: module.blob_sha for module in self._modules}
        declared = logfile.declared_files(self._modules)
        inherited = logfile.inherited_files(self._modules, declared)
        calls = getattr(self, "_calls", None)
        landings = _print_landings(
            self._modules, logfile.LoggerFiles(calls, declared, inherited) if calls is not None else None
        )
        nodes: list[FunctionPrintsNode] = []
        for found in trace.function_prints(corpora.panda_roots(self._roots), list(shas), calls):
            if found.blob_sha != shas[found.file]:
                raise RuntimeError(
                    f"{found.file} changed while the map was being built; "
                    "build again from a tree nothing writes to"
                )
            own = logfile.files_of(found.file, declared, inherited)
            for statement in found.statements:
                if statement.level == emit.PRINT_LEVEL:
                    # No logger: the stream's file is a template's, placed by streamfiles; its stream is trace's.
                    statement.log_files = []
                    statement.log_files_basis = LOG_FILES_STREAM
                    continue
                landing = landings.get((found.owner, statement.line))
                statement.log_files = landing.files if landing else list(own)
                statement.log_files_basis = landing.basis if landing else LOG_FILES_OF_MODULE
                statement.log_streams = list(landing.streams) if landing else []
            module = isinstance(found.func, ast.Module)
            nodes.append(
                FunctionPrintsNode(
                    name=FunctionPrintsNode.make_name(self.map_id, found.owner),
                    map_id=self.map_id,
                    derived_from=self._version,
                    owner=found.owner,
                    cls=found.cls,
                    function=MODULE_BODY if module else found.func.name,  # type: ignore[union-attr]
                    count=len(found.statements),
                    statements=found.statements,
                    log_files=sorted({file for statement in found.statements for file in statement.log_files}),
                    anchor=Anchor(
                        package=found.file.split("/", 1)[0],
                        file=found.file,
                        line_start=1 if module else found.func.lineno,  # type: ignore[union-attr]
                        line_end=(
                            max((getattr(one, "end_lineno", 0) or 0 for one in found.func.body), default=1)
                            if module
                            else found.func.end_lineno  # type: ignore[union-attr]
                        ),
                        blob_sha=found.blob_sha,
                    ),
                )
            )
        return nodes

    @property
    def emits(self) -> int:
        """Branches given the log line the code writes when they fire."""
        return self._emits

    @property
    def glossed(self) -> int:
        """Nodes whose enclosing function the map could locate and key."""
        return self._glossed

    @property
    def flush_guards(self) -> int:
        """Branches told what the row had to say for their flush to land."""
        return self._flush_guards

    @property
    def module_count(self) -> int:
        """How many modules were analysed."""
        return len(self._modules or [])

    @property
    def excluded_module_count(self) -> int:
        """How many test modules were left out of the analysis."""
        return getattr(self, "_skipped_tests", 0)

    @property
    def silent_cuts(self) -> int:
        """Guarded ``continue``s in a loop that drop a candidate without saying why."""
        return getattr(self, "_silent_cuts", 0)

    @property
    def stop_disagreements(self) -> list[str]:
        """Functions whose stops the answer would read differently from the build -- see ``_stops_read_again``."""
        return self._stop_disagreements

    @property
    def unexplained_steps(self) -> list[str]:
        """Funnel steps that count a cut the slice could not find a reason for."""
        return getattr(self, "_unexplained_steps", [])

    @property
    def unexplained_writes(self) -> list:
        """Written columns the sql-write slice counted and could not account for.

        Each carries the reason the branch that gave up recorded, and the name of
        the junction it would have joined -- unresolved here on purpose.  Whether
        that junction exists is a question about the whole fragment, so it is
        answered where the fragment is, rather than by this plugin holding a
        second copy of what it built.
        """
        return getattr(self, "_unexplained_writes", [])

    @property
    def unexplained_reads(self) -> list:
        """Statements the sql-read slice counted and did not see run.

        Its reasons name the call form the reader declined, not a value's
        origin: this slice's denominator exists so that a query form nobody
        taught it cannot go missing silently, and a count alone says a form is
        missing without saying which one.
        """
        return getattr(self, "_unexplained_reads", [])

    @property
    def trigger_reach(self) -> tuple[int, int]:
        """``(junctions with an entry point, total)``."""
        return getattr(self, "_reached", (0, 0))

    @property
    def unreached_junctions(self) -> dict[str, list]:
        """``{why it has no entry point: junctions}``."""
        return getattr(self, "_unreached", {})

    @property
    def consulting(self) -> int:
        """Junctions whose owner calls something on ``self``."""
        return getattr(self, "_consults", 0)

    @property
    def log_file_reach(self) -> tuple[int, int]:
        """``(nodes whose log file is known, total)``."""
        return getattr(self, "_log_files", (0, 0))

    @property
    def worker_uplinks(self) -> dict[tuple[str, str], list]:
        """Which ``(module, method)`` a dispatched worker's entry reaches.

        Kept from the build so the report does not walk the tree a second time
        for a figure the attachment already had in hand.
        """
        return getattr(self, "_uplinks", {})

    @property
    def worker_classes(self) -> int:
        """How many dispatched-worker classes the corpus declares.

        The denominator the uplink count is silent without: no uplinks and no
        worker classes is a corpus that dispatches nothing, and no uplinks with
        nine of them is the reader having lost the door.
        """
        return len(trigger.worker_classes(self._modules)) if self._modules else 0

    @property
    def declared_log_files(self) -> dict[str, str]:
        """``{module: log filename}`` for modules that declare their own logger.

        Exposed so a caller can work out which machine group writes a file --
        the module that declares the logger is the one that names it, and its
        package is what places it.
        """
        return getattr(self, "_declared_files", {})

    @property
    def unpromoted(self) -> tuple[int, int]:
        """``(subjects, junctions)`` no promotion criterion marks -- kept, with empty ``criteria``."""
        return getattr(self, "_unmarked", (0, 0))

    @property
    def uncovered_tables(self) -> set[str]:
        """Tables written by the code that hold no spec class."""
        return getattr(self, "_uncovered_tables", set())

    @property
    def unreadable_tables(self) -> dict[str, int]:
        """``{owner: statements whose table name the reading could not read}``.

        Apart from :attr:`uncovered_tables`, which is about tables that hold no
        spec: this is about statements whose table nobody could name at all.
        Pooled into that list they read as one finding, and only one of the two
        is a gap in the extraction.
        """
        return getattr(self, "_unreadable_tables", {})

    @property
    def table_conflicts(self) -> dict[str, set[str]]:
        """Tables whose column evidence named more than one spec class."""
        return getattr(self, "_table_conflicts", {})

    @property
    def tagged_branches(self) -> int:
        """Branches that name a machine-readable tag for their own decision."""
        return getattr(self, "_tagged_branches", 0)

    @property
    def unclaimed_tags(self) -> list[tuple[str, list[str]]]:
        """Tags named where subjects are settled that no branch claims.

        The second reading of the same fact: the code names an action, and the
        branch table says which branch takes it.  A tag with no claimant is
        either a decision this slice does not model or a message about
        something the code no longer does -- the corpus has one of the latter.
        """
        return getattr(self, "_unclaimed_tags", [])

    @property
    def runtime_dispatch_writes(self) -> list[str]:
        """Writes dropped because the receiver's class is chosen at run time.

        Reported rather than left silent.  These are not junctions -- nothing
        says the object is a spec -- but the reason is an inference of this
        reader's rather than something the code states, and a drop nobody can
        see is how ``unresolved`` came to absorb "not read" once before.
        """
        return getattr(self, "_runtime_dispatch", [])

    # -- source discovery ------------------------------------------------- #

    def _call_sites(self) -> tuple[Any, list[Any], Any]:
        """``(builder, CallSites, definitions' index)``: every site of the corpus built on the resolver, with PanDA's
        database reading and the sends of its client (:mod:`bamboo.codemap.core.callsites`)."""
        assert self._calls is not None
        trees = {module.rel_path: module.tree for module in self._modules}
        index = self._calls.index
        # a corpus module's global another file stores, or a function's `global` store (JEDI's OraDBProxy._logger,
        # DBProxyPool.DBProxy): read as one more binding of it by the resolver before any call is placed, and by the
        # logger walk after (the auditor's R512 / R521 / R522)
        self._module_stores = rebound.module_stores(
            [*index.trees.items(), *declared_mod.walked_past(self._calls.types)], [m.path for m in index.trees],
            list(index.trees))  # fmt: skip
        rebound.refuse_builtins(self._module_stores)
        self._calls.set_rebound(self._module_stores)
        logger.info("PandaCodeMapPlugin: module globals stored elsewhere: %s",
                    [(one.module.path, one.line, one.form, one.target, one.name, one.value is not None)
                     for one in self._module_stores])  # fmt: skip
        builder = callsites.Builder(
            self._calls,
            index,
            _DatabaseLeaves(self._calls),
            panda_closing.database_rule,
            [(site.file, site.call, node, route) for site, route, node in endpoints.sent_sites(self._calls, trees)],
        )
        return builder, builder.build(), index

    def _spelled_view(self, builder: Any, found: list[Any], index: Any) -> "view.Spelled":
        """The interim view of *found* with today's spellings (step 5; deleted at step 9)."""
        assert self._calls is not None
        if self._spell is None:
            self._spell = view.spell_for(self._calls.types)
        return view.built_view(builder, found, index, self._spell)

    def _moves_context(self, fragment: MapFragment) -> moves.Context:
        """What panda.moves reads beyond a function's text: how a run comes by a column's value (panda.keyorigins), the
        calls into a definition (callers_of; None
        where not every one is known), the definitions a call may run (None where an outcome is open or has no target),
        and a copy of each module's tree."""
        sites_view = view.of(fragment).sites
        placed = {(one.site.span.module.path, one.site.span.line, one.site.span.col): one for one in sites_view.found}
        held = {one.rel_path: one.tree for one in self._modules}

        def tree_of(path: str) -> Optional[ast.Module]:
            return trees.copied(held[path]) if path in held else None

        modules: dict[str, Module] = {}
        for one in sites_view.found:
            modules.setdefault(one.site.span.module.path, one.site.span.module)
            for outcome in one.outcomes:
                for target in outcome.targets:
                    modules.setdefault(target.def_.module.path, target.def_.module)

        def callers(path: str, qualname: str, ordinal: int) -> Optional[list[tuple[str, int, int]]]:
            module = modules.get(path)
            if module is None:
                return None
            found = sites_view.callers_of(DefKey(module, qualname, ordinal))
            if not found.complete:
                return None
            return sorted({(one.site.site.span.module.path, one.site.site.span.line, one.site.site.span.col)
                           for one in found.calls})  # fmt: skip

        def callees(path: str, line: int, col: int) -> Optional[list[tuple[str, str]]]:
            site = placed.get((path, line, col))
            if site is None or not site.outcomes:
                return None
            if any(one.open is not None or not one.targets for one in site.outcomes):
                return None
            return [(target.def_.module.path, target.def_.qualname) for one in site.outcomes for target in one.targets]

        hidden = self._hidden
        assert hidden is not None  # read with the calls, as the moves are

        def through(path: str) -> list[moves.Through]:
            return [moves.Through((call.lineno, call.col_offset, call.end_lineno or 0, call.end_col_offset or 0),
                                  end.kind == hiddenends.COMMIT, one.leaves)
                    for call, one in hidden.in_module(path) for end in one.ends]  # fmt: skip

        return moves.Context(self._key_origins(fragment), callers, callees, tree_of, through,
                             moves.wheres_of(fragment.statements, fragment.statement_runs))  # fmt: skip

    def _key_origins(self, fragment: MapFragment) -> Callable[[SiteKey, str], Optional[keyorigins.Chain]]:
        """How a run comes by a column's value, read over the fragment at the first question."""
        columns = self._columns
        made: list[keyorigins.KeyOrigins] = []

        def carried(method: DefKey) -> dict[str, str]:
            """The attributes that the valuesMap *method* gives of its object, none that it sets itself, by their
            lowered names."""
            read = columns.values_map(DefKey(method.module, method.qualname.rpartition(".")[0], 0))
            if read is None or not (read.stores_given and read.gets_given):
                return {}
            return {one.lower(): one for one in read.columns - read.overridden}

        def chain(run: SiteKey, column: str) -> Optional[keyorigins.Chain]:
            if not made:
                fills = bindfills.BindFills.of_fragment(fragment, view.of(fragment).sites)
                packed = [fillrecords.fill_from_json(one) for one in fragment.fills]
                made.append(keyorigins.KeyOrigins(fills, packed, moves.held_by, carried))
            return made[0].of(run, column)

        return chain

    def _histories_context(self, fragment: MapFragment) -> histories.Context:
        """What panda.histories reads beyond the records: a definition's node, the calls of it with the function each is
        in (None where not every one is known), whether it begins or ends a transaction itself, and the DDL's types."""
        sites_view = view.of(fragment).sites
        trees = {one.rel_path: one.tree for one in self._modules}
        calls: dict[str, dict[tuple[int, int, Optional[int], Optional[int]], ast.Call]] = {}

        def function(path: str, qualname: str, ordinal: int) -> Optional[ast.FunctionDef | ast.AsyncFunctionDef]:
            body: list[ast.stmt] = trees[path].body if path in trees else []
            parts, found = qualname.split("."), None
            for at, part in enumerate(parts):
                named = [one for one in body if isinstance(one, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                         and one.name == part]  # fmt: skip
                place = ordinal if at == len(parts) - 1 else 0
                if place >= len(named):
                    return None
                found = named[place]
                body = found.body
            return found if isinstance(found, (ast.FunctionDef, ast.AsyncFunctionDef)) else None

        def callers(path: str, qualname: str, ordinal: int) -> Optional[list[histories.Caller]]:
            module = next((one.site.span.module for one in sites_view.found if one.site.span.module.path == path), None)
            answer = sites_view.callers_of(DefKey(module, qualname, ordinal)) if module is not None else None
            if answer is None or not answer.complete:
                return None
            found = []
            for one in answer.calls:
                site, scope = one.site.site, one.site.scope
                span = site.span
                held = calls.setdefault(span.module.path, {})
                if not held and span.module.path in trees:
                    held.update({(node.lineno, node.col_offset, node.end_lineno, node.end_col_offset): node
                                 for node in ast.walk(trees[span.module.path])
                                 if isinstance(node, ast.Call)})  # fmt: skip
                node = held.get((span.line, span.col, span.end_line, span.end_col))
                if node is None or not isinstance(scope, DefKey):
                    return None
                found.append(histories.Caller(site, (scope.module.path, scope.qualname), node, scope))
            return found

        def own_ends(path: str, qualname: str, _ordinal: int) -> bool:
            return transactions.may_end(transactions.transactions_of(fragment, f"{path}::{qualname}"))

        return histories.Context(function, callers, self._types, self._not_null, self._partitions, own_ends,
                                 self._hidden.at if self._hidden is not None else None,
                                 moves.one_row_reader(fragment.tables, self._moves_context(fragment)),
                                 rowids.of_build(fragment, sites_view),
                                 histories.pieces_of(fragment.statements))  # fmt: skip

    @staticmethod
    def _resolve_roots(source_root: Optional[Path]) -> dict[str, Path]:
        """Return ``{package: root}``.

        With *source_root* the packages come from that directory, which is how
        a named release is mapped instead of whatever happens to sit next to
        bamboo.  Otherwise the installed distribution is used, resolved via
        ``importlib.metadata`` rather than ``sys.modules`` so that a
        monkey-patched import cannot redirect it.
        """
        roots: dict[str, Path] = {}
        if source_root is not None:
            base = Path(source_root).expanduser().resolve()
            for pkg in PACKAGES:
                if (base / pkg).is_dir():
                    roots[pkg] = base / pkg
            return roots

        from importlib.metadata import (
            Distribution,
            PackageNotFoundError,
            packages_distributions,
        )

        pkg_to_dist = packages_distributions()
        for pkg in PACKAGES:
            for dist_name in pkg_to_dist.get(pkg, []):
                try:
                    dist = Distribution.from_name(dist_name)
                except PackageNotFoundError:
                    continue
                pkg_dir = Path(cast(Path, dist.locate_file(""))).resolve() / pkg  # an installed distribution's files
                if pkg_dir.is_dir():
                    roots[pkg] = pkg_dir
                    break
        return roots

    @staticmethod
    def _installed_disagreements(roots: dict[str, Path]) -> list[str]:
        """Where :data:`corpora.PANDA_CORPORA` disagrees with the installed distributions' metadata: each package's
        distribution must be among those ``importlib.metadata`` says provide it."""
        from importlib.metadata import packages_distributions

        provided = packages_distributions()
        found = []
        for package in sorted(roots):
            names = sorted(name.lower().replace("_", "-") for name in provided.get(package, []))
            expected = corpora.PANDA_CORPORA[package].distribution
            if expected not in names:
                found.append(f"{package} is provided by {names}; the table gives {expected}")
        return found

    @staticmethod
    def _resolve_version(source_root: Optional[Path]) -> str:
        """Return the stamp recorded on every node of this build.

        The stamp has to identify the *contents* that were analysed.  A
        filesystem path does not: the same path holds different code tomorrow,
        so two builds would carry the same stamp while describing different
        systems -- which defeats the point of stamping at all, and silently
        breaks the version diffing that condition drift depends on.

        For a git checkout the description is used instead.  ``--dirty``
        matters: a map built from a modified working tree cannot be
        reproduced, and a stamp that hides that is worse than no stamp.
        """
        if source_root is not None:
            root = Path(source_root).expanduser().resolve()
            described = _git_describe(root)
            return f"git:{described}" if described else f"source-root:{root}"

        from importlib.metadata import (
            Distribution,
            PackageNotFoundError,
            packages_distributions,
        )

        for dist_name in packages_distributions().get(PACKAGES[0], []):
            try:
                return f"{dist_name} {Distribution.from_name(dist_name).version}"
            except PackageNotFoundError:
                continue
        return "unknown"

    @staticmethod
    def _parse_modules(roots: dict[str, Path]) -> tuple[list[SourceModule], int]:
        """Parse and hash every ``.py`` once; files that will not parse are skipped.

        Returns the modules and how many test modules were left out, because the
        exclusion is a decision the report should state rather than a detail in
        a log line.

        Recognizers are run over the whole tree rather than a file list, so a
        module added upstream is picked up on the next build with no
        configuration change.

        The content hash is of what was actually read, not of what git has
        committed -- in a modified working tree those differ, and an anchor
        that pointed at the committed bytes would describe code the build never
        saw.
        """
        modules: list[SourceModule] = []
        skipped_tests = 0
        for pkg, root in roots.items():
            for path in sorted(root.rglob("*.py")):
                rel_path = f"{pkg}/{path.relative_to(root)}"
                if _is_test_module(rel_path):
                    skipped_tests += 1
                    continue
                if calls_mod.left_out(rel_path):
                    continue
                # The process's one tree for the file, so the build and the
                # walks it makes hold the same nodes -- see ``calls.parsed``.
                held = calls_mod.parsed(path)
                if held is None:
                    logger.debug("skipping unparseable module: %s", path)
                    continue
                source, tree = held
                modules.append(
                    SourceModule(
                        package=pkg,
                        rel_path=rel_path,
                        tree=tree,
                        source=source,
                        blob_sha=blob_sha(source),
                    )
                )
        if skipped_tests:
            # Spelled out because the bare count read as a warning.  Test code
            # is not the system's behaviour: a status a test assigns is not a
            # transition PanDA makes, and including them put most of the
            # ambiguous write sites in the corpus.
            logger.info(
                "excluded %d test module(s) from analysis "
                "(test code is not the system's behaviour)",
                skipped_tests,
            )
        return modules, skipped_tests


#: The names a cursor or a connection is held under, a field or a local (:data:`callfacts.CURSOR_NAMES`,
#: :data:`callfacts.CONNECTION_NAMES`).
_DRIVER_NAMES = callfacts.CURSOR_NAMES | callfacts.CONNECTION_NAMES


class _DatabaseLeaves:
    """Which calls are PanDA's database, for :func:`reach.graph` (:data:`reach.Leaves`).

    A statement the map reads is read at the call that runs it
    (:func:`sql.executions`), and a write's arms are in the function making
    that call: the call is the database, and the closure goes no further --
    unless the runner runs statements of its own as well (:attr:`sql.Runner.own`:
    ``queryTasksToBePending_JEDI`` updates the tasks the ``SELECT`` it is handed
    picks), and is followed as any call.  A runner handing on the statement
    its function was handed is the database too: the statement is its
    callers', read where they run it (:data:`sql.SKIP_CALLERS`).
    A runner call it read nothing out of may be a write, and is a hole.  A
    call on the driver -- a cursor or a connection, ``fetchall``,
    ``commit`` -- goes only to the database; but a runner call on it whose
    statement nobody read is no leaf, because what it runs is read nowhere.
    """

    def __init__(self, calls: Optional[calls_mod.Calls] = None) -> None:
        self._read: dict[int, tuple[ast.AST, set[int], dict[int, str]]] = {}
        #: The corpus's calls, for the texts a statement not rendered can begin with (:meth:`_selects`); none, and a
        #: runner call whose statement does not render is a hole, as before.
        self.calls = calls
        self._built: dict[int, tuple[ast.ClassDef, list[tuple[str, ast.AST, ast.Call]]]] = {}

    def __call__(self, file: str, func: ast.AST, call: ast.Call, placed) -> Optional[tuple[str, str]]:
        called = call.func
        runners = sql.runners()
        if isinstance(called, ast.Attribute) and called.attr in runners:
            executed, skipped = self._of(func)
            if id(call) in executed:
                if runners[called.attr].own:
                    return None
                return "database", "runner_runs_only_sql"
            if call.lineno in skipped:
                if skipped[call.lineno] == sql.SKIP_CALLERS:
                    # ``JediTaskBuffer.queryTasksToPreassign_JEDI`` hands its caller's statement on to the proxy's,
                    # which updates the tasks it picks: followed, as a run of it is.
                    return None if runners[called.attr].own else ("database", "runner_runs_callers_sql")
                unrendered = skipped[call.lineno] == sql.SKIP_UNRENDERED and not runners[called.attr].own
                if unrendered and self._selects(file, func, call):
                    return "database", "select_reads_only"
                return "hole", f"{reach.HOLE_STATEMENT_NOT_READ}: {skipped[call.lineno]}"
            if _on_driver(call, placed):
                return "hole", "the statement this runs is read nowhere"
            return None
        if _on_driver(call, placed):
            return "database", "driver_talks_only_to_db"
        return None

    def _selects(self, file: str, func: ast.AST, call: ast.Call) -> bool:
        """Whether every text the statement *call* runs can be begins ``SELECT``, though the rest does not render.

        ``_Batch.answer`` runs ``statement.sql``, a field of compose's ``Statement``: every construction of it in
        the corpus hands it ``sql + STATEMENT_COMMENT``, ``sql`` an f-string ``"SELECT ..."`` that ``+=`` adds clauses
        to.  The text's beginning is read through a name's outright bindings (``+=`` keeps it), an ``+`` (its left),
        an f-string (its first piece, written out), and a field of an object declared as a dataclass of the corpus
        (each construction's value for it)."""
        if self.calls is None or not call.args:
            return False
        texts = self._leading(file, func, call.args[0], 0)
        return bool(texts) and all(text.lstrip().upper().startswith("SELECT ") for text in texts or ())

    def _leading(self, file: str, func: ast.AST, value: ast.expr, depth: int) -> Optional[set[str]]:
        """The texts *value* can begin with, each as far as it is written out; ``None`` where one is not read."""
        if depth > 6 or self.calls is None:
            return None
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            return {value.value}
        if isinstance(value, ast.JoinedStr):
            first = value.values[0] if value.values else None
            return {first.value} if isinstance(first, ast.Constant) and isinstance(first.value, str) else None
        if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add):
            return self._leading(file, func, value.left, depth + 1)
        if isinstance(value, ast.Name) and not isinstance(func, ast.Module):
            bound = [one for one in pathcond.bindings(func, value.id) if not one.nested]
            if not bound:
                return None
            found: set[str] = set()
            for one in bound:
                if one.kind == pathcond.BIND_AUGMENTED:
                    continue  # ``sql += " WHERE ..."`` keeps how it begins
                if one.kind not in (pathcond.BIND_ASSIGN, pathcond.BIND_ANNOTATED) or one.slot is not None:
                    return None
                held = self._leading(file, func, one.value, depth + 1) if one.value is not None else None
                if held is None:
                    return None
                found |= held
            return found or None
        if isinstance(value, ast.Attribute):
            return self._field_leading(file, func, value, depth)
        return None

    def _field_leading(self, file: str, func: ast.AST, value: ast.Attribute, depth: int) -> Optional[set[str]]:
        """The texts a field of an object declared as dataclasses of the corpus can begin with: every construction's
        value for it, positional by the fields' order or by its keyword."""
        assert self.calls is not None
        try:
            classes = self.calls.types.declared(file, func, value.value)
        except Exception:  # noqa: BLE001 -- a reading that fails says nothing
            return None
        if not classes:
            return None
        found: set[str] = set()
        for where, cls in classes:
            fields = _dataclass_fields(cls)
            if fields is None or value.attr not in fields:
                return None
            index = fields.index(value.attr)
            built = self._constructions(where, cls)
            if not built:
                return None
            for at, scope, made in built:
                keyword = next((one.value for one in made.keywords if one.arg == value.attr), None)
                handed = keyword if keyword is not None else made.args[index] if index < len(made.args) else None
                if handed is None or any(isinstance(one, ast.Starred) for one in made.args):
                    return None
                held = self._leading(at, scope, handed, depth + 1)
                if held is None:
                    return None
                found |= held
        return found or None

    def _constructions(self, where: str, cls: ast.ClassDef) -> list[tuple[str, ast.AST, ast.Call]]:
        """Every call in the corpus naming *cls*: ``(file, the function or module it is in, the call)``."""
        held = self._built.get(id(cls))
        if held is None or held[0] is not cls:
            assert self.calls is not None
            types = self.calls.types
            found: list[tuple[str, ast.AST, ast.Call]] = []
            for file in types.corpus_files():
                tree = types.tree(file)
                for node in walk(tree) if tree is not None else ():
                    if not isinstance(node, ast.Call) or not isinstance(node.func, (ast.Name, ast.Attribute)):
                        continue
                    if getattr(node.func, "id", getattr(node.func, "attr", "")) != cls.name:
                        continue
                    named = types.class_named(file, node.func)
                    if named is not None and named[1] is cls:
                        found.append((file, pathcond.enclosing_function(node) or tree, node))  # type: ignore[arg-type]
            held = self._built[id(cls)] = (cls, found)
        return held[1]

    def _of(self, func: ast.AST) -> tuple[set[int], dict[int, str]]:
        held = self._read.get(id(func))
        if held is None or held[0] is not func:
            skipped: list = []
            executed: set[int] = set()
            if isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
                try:
                    executed = {id(one.call) for one in sql.executions(func, skipped)}
                except Exception as error:  # noqa: BLE001 -- every runner call here is then a hole
                    logger.warning("reach: executions failed in %s: %s", getattr(func, "name", "?"), error)
            held = (func, executed, {skip.line: skip.reason for skip in skipped})
            self._read[id(func)] = held
        return held[1], held[2]


def _dataclass_fields(cls: ast.ClassDef) -> Optional[list[str]]:
    """The fields of a dataclass, in their order; ``None`` for a class not decorated ``@dataclass``."""
    named = [one.func if isinstance(one, ast.Call) else one for one in cls.decorator_list]
    decorated = any(getattr(one, "id", getattr(one, "attr", "")) == "dataclass" for one in named)
    if not decorated:
        return None
    return [
        node.target.id
        for node in cls.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and "ClassVar" not in ast.unparse(node.annotation)
    ]


def _on_driver(call: ast.Call, placed) -> bool:
    """Whether *call* is made on a cursor or a connection: held as ``cur`` / ``conn``, or placed at a driver class's method."""
    root = call.func.value if isinstance(call.func, ast.Attribute) else None
    while isinstance(root, (ast.Attribute, ast.Subscript, ast.Call)):
        if (
            isinstance(root, ast.Attribute)
            and root.attr in _DRIVER_NAMES
            and isinstance(root.value, ast.Name)
            and root.value.id in ("self", "cls")
        ):
            return True
        root = root.func if isinstance(root, ast.Call) else root.value
    if isinstance(root, ast.Name) and root.id in _DRIVER_NAMES:
        return True
    return any(target.cls is not None and target.cls.name in callfacts.DRIVER_CLASSES for target in placed.targets)




def _attach_called_from(junctions, calls) -> None:
    """Fill ``JunctionNode.called_from`` for every junction, one owner at a time."""
    from bamboo.codemap.core.calls import Target

    by_owner: dict[str, list[str]] = {}
    for junction in junctions:
        if junction.owner not in by_owner:
            file, _, name = junction.owner.partition("::")
            tree = calls.types.tree(file)
            found: list[str] = []
            for func in walk(tree) if tree is not None else ():
                if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)) or not calls_mod.spells(func, name):
                    continue
                if junction.anchor is not None and not (
                    func.lineno <= junction.anchor.line_start <= (func.end_lineno or func.lineno)
                ):
                    continue
                owned = calls.types.method_class(file, func)
                found = calls.called_from(Target(file, func, owned[1] if owned else None))
                break
            by_owner[junction.owner] = found
        junction.called_from = by_owner[junction.owner]


def _attach_not_run_on(junctions, calls) -> None:
    """Fill ``Branch.not_run_on`` for every junction's branches (:func:`sqlwrite.routes_ruling_out`), each function's
    routes read once for all its junctions -- the function holding the junction's anchor, of the owner's name."""
    named: dict[tuple[str, str], list] = {}
    held_by: dict[int, tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, list]] = {}
    for junction in junctions:
        file, _, name = junction.owner.partition("::")
        if (file, name) not in named:
            tree = calls.types.tree(file)
            named[(file, name)] = [
                one
                for one in (walk(tree) if tree is not None else ())
                if isinstance(one, (ast.FunctionDef, ast.AsyncFunctionDef)) and calls_mod.spells(one, name)
            ]
        candidates = named[(file, name)]
        anchor = junction.anchor
        func = next(
            (
                one
                for one in candidates
                if anchor is None or one.lineno <= anchor.line_start <= (one.end_lineno or one.lineno)
            ),
            None,
        )
        if func is None or (anchor is None and len(candidates) > 1):
            continue
        held_by.setdefault(id(func), (file, func, []))[2].append(junction)
    for file, func, held in held_by.values():
        branches = [branch for junction in held for branch in junction.branches if branch.line is not None]
        arms = [tuple(sorted({branch.line, *branch.other_lines})) for branch in branches]
        for branch, routes in zip(branches, sqlwrite.routes_ruling_out(calls, file, func, arms), strict=True):
            branch.not_run_on = sorted(routes)


def _stops_read_again(modules, roots, stops) -> list[str]:
    """``owner: build [...] / answer [...]`` for each function the two readings of its stops disagree on.

    The answer does not store the stops: ``derive-strategy`` reads a mover's
    statements again with :func:`sqlwrite.statement_stops`, over a reader of
    the one file it was asked about (``strategy._mover_gaps``).  Two readings
    of one thing are how two counts come to disagree, so the build reads
    every function that way as well and says where they part.  The row
    precondition stops are the write's, and ``statement_stops`` leaves them to
    ``extract`` -- they are not compared.
    """
    from bamboo.codemap.core.calls import Calls, Types

    built: dict[str, set[tuple]] = {}
    for stop in stops:
        if stop.reason == sqlwrite.PRECONDITION_BIND_UNSETTLED:
            continue
        built.setdefault(stop.owner, set()).add((stop.reason, stop.detail, stop.line))
    found: list[str] = []
    for module in modules:
        calls = Calls(Types(corpora.panda_roots(roots), {module.rel_path: (module.blob_sha, module.tree)}))
        with sql.across_calls(calls):
            for func, _cls in functions_with_owner(module.tree):
                owner = f"{module.rel_path}::{calls_mod.def_name(func)}"
                again = {
                    (stop.reason, stop.detail, stop.line)
                    for stop in sqlwrite.statement_stops(func, module.rel_path)
                }
                if again != built.get(owner, set()) and (again or owner in built):
                    found.append(
                        f"{owner}: build {sorted(built.get(owner, set()) - again)[:2]}"
                        f" / answer {sorted(again - built.get(owner, set()))[:2]}"
                    )
    return sorted(set(found))
