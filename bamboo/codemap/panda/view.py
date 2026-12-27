"""The panda layer's published views for readers (tests/test_codemap_layers.py's PUBLIC).

A reader of a PanDA dump imports this module: it registers PanDA's closing rules (:mod:`bamboo.codemap.panda.closing`),
which the dump's CallSite outcomes name, so :func:`bamboo.codemap.core.view.sites_from_dump` can read them back; and
PanDA's premise rules (today mcp-dated's, :func:`bamboo.codemap.panda.dispatch.is_mcp_stop`), which a view made from a
dump applies where the dump's hand_ins.premise_status holds (design hand-ins d2).  A reader that does not import it
registers no rule, and a held premise then drops nothing: closed.

Step 9, increment (i): the transitional stand-ins (:mod:`bamboo.codemap.panda.standin`), each replaced by its spec
record (PrintSite, Write) behind the same call.  Increment (ii): the value stand-ins, replaced by core's
PointStandIns over 7.2's Expr and 7.6's Point and gone at 7.6a2's commit 5, and the tuning constant
:func:`route_hops` (until Waker is replaced).  The 7.5 increment: the database's runner names
(:func:`runner_names`), the read-time half of what the panda layer hands the sql layer (the map's design, section 1b).
v0.45.13 / M2 step 6: a log file's line form (:func:`line_form_of`; core.view publishes ``cuts``) and moving_off with
the parts B.5 calls (:func:`values_of`, :func:`chain_truth`, :func:`columns_of`), published here for readers; and
PLACE's views (R1162): log_files_of, unread_writers_of, logger_names, Logger, PrintSite, filled, match, may_overlap,
may_fit (the pre-test, 3.15.79), CENSUS_CALLERS_SEEN / census_boundary_of / CENSUS_BOUNDARY_TEXTS (design d5),
logger_premises (v0.45.20, the querier's 3.15.87), DRIVER's positive list's census_premise_of /
CENSUS_PREMISE_KEYS / premise_facts_of / StatedFact (contract v0.10.6), and the classes whose methods it calls
(DefIndex.stmt_at / def_at, FlowView.returns_of).
"""

from bamboo.codemap.core import calls as _calls
from bamboo.codemap.core import trees as _trees
from bamboo.codemap.core import view as _view
from bamboo.codemap.core.corpus import (
    DefIndex as DefIndex,  # stmt_at / def_at are its methods
)
from bamboo.codemap.core.deployment import rows_of as rows_of
from bamboo.codemap.core.knownby import KnownByTest as KnownByTest
from bamboo.codemap.core.knownby import ValuesByTest as ValuesByTest
from bamboo.codemap.core.models import KEYS_SCHEMA as KEYS_SCHEMA
from bamboo.codemap.core.texts import literals as literals
from bamboo.codemap.core.view import CENSUS_ASSUMED as CENSUS_ASSUMED
from bamboo.codemap.core.view import CENSUS_BOUNDARY_TEXTS as CENSUS_BOUNDARY_TEXTS
from bamboo.codemap.core.view import CENSUS_BROKEN as CENSUS_BROKEN
from bamboo.codemap.core.view import CENSUS_CALLERS_SEEN as CENSUS_CALLERS_SEEN
from bamboo.codemap.core.view import CENSUS_HOLDS as CENSUS_HOLDS
from bamboo.codemap.core.view import CENSUS_PREMISE_KEYS as CENSUS_PREMISE_KEYS
from bamboo.codemap.core.view import CENSUS_VERDICTS as CENSUS_VERDICTS
from bamboo.codemap.core.view import (
    CLASS_AMBIGUOUS_CLASS as CLASS_AMBIGUOUS_CLASS,  # class_of's values (R1235 2)
)
from bamboo.codemap.core.view import CLASS_ANNOTATION_ANY as CLASS_ANNOTATION_ANY
from bamboo.codemap.core.view import CLASS_BINDS as CLASS_BINDS
from bamboo.codemap.core.view import CLASS_CUSTOM_NEW as CLASS_CUSTOM_NEW
from bamboo.codemap.core.view import CLASS_HOOK as CLASS_HOOK
from bamboo.codemap.core.view import CLASS_NO_CORPUS_CLASS as CLASS_NO_CORPUS_CLASS
from bamboo.codemap.core.view import CLASS_NONE_AS_NULL as CLASS_NONE_AS_NULL
from bamboo.codemap.core.view import CLASS_NOT_ON_LIST as CLASS_NOT_ON_LIST
from bamboo.codemap.core.view import CLASS_OPEN_CALL as CLASS_OPEN_CALL
from bamboo.codemap.core.view import CLASS_REASONS as CLASS_REASONS
from bamboo.codemap.core.view import CLASS_SEVERAL_FORMS as CLASS_SEVERAL_FORMS
from bamboo.codemap.core.view import CLASS_TYPE_IGNORE as CLASS_TYPE_IGNORE
from bamboo.codemap.core.view import CLASS_UNREAD as CLASS_UNREAD
from bamboo.codemap.core.view import (
    FRAME_AMBIGUOUS as FRAME_AMBIGUOUS,  # v0.45.17: frame reasons, census verdicts, class_of
)
from bamboo.codemap.core.view import FRAME_DETAILS as FRAME_DETAILS
from bamboo.codemap.core.view import FRAME_LIBRARY as FRAME_LIBRARY
from bamboo.codemap.core.view import FRAME_NO_SOURCE as FRAME_NO_SOURCE
from bamboo.codemap.core.view import FRAME_OTHER as FRAME_OTHER
from bamboo.codemap.core.view import FRAME_OTHER_VERSION as FRAME_OTHER_VERSION
from bamboo.codemap.core.view import FRAME_UNREAD_IN_PACKAGE as FRAME_UNREAD_IN_PACKAGE
from bamboo.codemap.core.view import ClassAnswer as ClassAnswer
from bamboo.codemap.core.view import ClassIndex as ClassIndex

# a log file's line form (v0.45.13) and moving_off with its shared parts (M2 step 6), for readers
from bamboo.codemap.core.view import Cut as Cut
from bamboo.codemap.core.view import FlowView as FlowView  # returns_of is its method
from bamboo.codemap.core.view import FrameIndex as FrameIndex  # v0.45.16
from bamboo.codemap.core.view import FrameNotPlaced as FrameNotPlaced
from bamboo.codemap.core.view import FramePlaced as FramePlaced
from bamboo.codemap.core.view import (
    HandedLoggersReader as HandedLoggersReader,  # handed_loggers_of with the records read once (R1242)
)
from bamboo.codemap.core.view import HoleKey as HoleKey
from bamboo.codemap.core.view import LineForm as LineForm
from bamboo.codemap.core.view import NotAClass as NotAClass
from bamboo.codemap.core.view import PrintSite as PrintSite
from bamboo.codemap.core.view import ReadChange as ReadChange
from bamboo.codemap.core.view import StatedFact as StatedFact
from bamboo.codemap.core.view import ViewError as ViewError
from bamboo.codemap.core.view import carried_from_json as carried_from_json
from bamboo.codemap.core.view import census_boundary_of as census_boundary_of
from bamboo.codemap.core.view import census_premise_of as census_premise_of
from bamboo.codemap.core.view import cuts as cuts
from bamboo.codemap.core.view import filled as filled
from bamboo.codemap.core.view import match as match
from bamboo.codemap.core.view import may_fit as may_fit
from bamboo.codemap.core.view import may_overlap as may_overlap
from bamboo.codemap.core.view import premise_facts_of as premise_facts_of
from bamboo.codemap.core.view import print_site_from_json as print_site_from_json
from bamboo.codemap.core.view import sole_holes as sole_holes
from bamboo.codemap.panda import (
    closing as closing,  # registers PanDA's closing rules, which a dump's sites name
)
from bamboo.codemap.panda import dispatch as _dispatch
from bamboo.codemap.panda import runnerargs as _runnerargs
from bamboo.codemap.panda import sql as _sql
from bamboo.codemap.panda import writes as _writes
from bamboo.codemap.panda.bindfills import BindFills as BindFills
from bamboo.codemap.panda.bindfills import Fill as Fill
from bamboo.codemap.panda.bindfills import Fills as Fills
from bamboo.codemap.panda.bindprints import BindPrint as BindPrint
from bamboo.codemap.panda.bindprints import BindPrints as BindPrints
from bamboo.codemap.panda.bindprints import PrintedText as PrintedText
from bamboo.codemap.panda.bindprints import Shown as Shown
from bamboo.codemap.panda.bindprints import printed_binds as printed_binds
from bamboo.codemap.panda.changedsets import ChangedSet as ChangedSet
from bamboo.codemap.panda.changedsets import ChangedSets as ChangedSets
from bamboo.codemap.panda.changedsets import ChangedSetsMissing as ChangedSetsMissing
from bamboo.codemap.panda.commitarms import arms_where_committed as arms_where_committed
from bamboo.codemap.panda.commitarms import prints_where_raised as prints_where_raised
from bamboo.codemap.panda.cursorprints import CursorEnd as CursorEnd
from bamboo.codemap.panda.cursorprints import CursorPrint as CursorPrint
from bamboo.codemap.panda.cursorprints import CursorPrints as CursorPrints
from bamboo.codemap.panda.cursorprints import named_binds as named_binds
from bamboo.codemap.panda.ddlwriters import (
    HISTORY_ROWS_WRITTEN_BY_CORPUS as HISTORY_ROWS_WRITTEN_BY_CORPUS,
)
from bamboo.codemap.panda.ddlwriters import Window as Window
from bamboo.codemap.panda.defends import DefEnds as DefEnds
from bamboo.codemap.panda.defends import DefEndsMissing as DefEndsMissing
from bamboo.codemap.panda.defends import EndBelow as EndBelow
from bamboo.codemap.panda.defends import def_ends_of as def_ends_of
from bamboo.codemap.panda.histories import COPIED as COPIED
from bamboo.codemap.panda.histories import Histories as Histories
from bamboo.codemap.panda.histories import HistoryOf as HistoryOf
from bamboo.codemap.panda.holders import Holders as Holders
from bamboo.codemap.panda.life import Life as Life
from bamboo.codemap.panda.life import LifeRecordsMissing as LifeRecordsMissing
from bamboo.codemap.panda.life import life_of as life_of
from bamboo.codemap.panda.logfiles import LineFormAnswer as LineFormAnswer
from bamboo.codemap.panda.logfiles import (
    LogFilesReader as LogFilesReader,  # log_files_of with the records read once (DRIVER's, the querier's ask)
)
from bamboo.codemap.panda.logfiles import line_form_of as line_form_of
from bamboo.codemap.panda.logfiles import log_files_of as log_files_of
from bamboo.codemap.panda.logfiles import logger_held as logger_held
from bamboo.codemap.panda.logfiles import logger_names_of as logger_names_of
from bamboo.codemap.panda.logfiles import unread_writers_of as unread_writers_of
from bamboo.codemap.panda.loggers import Logger as Logger
from bamboo.codemap.panda.loggers import line_names as line_names  # v0.45.15
from bamboo.codemap.panda.loggers import line_names_of_logger as line_names_of_logger
from bamboo.codemap.panda.loggers import logger_from_json as logger_from_json
from bamboo.codemap.panda.loggers import logger_names as logger_names
from bamboo.codemap.panda.loggers import logger_premises as logger_premises  # v0.45.20
from bamboo.codemap.panda.movers import FILLED_STAYS as FILLED_STAYS
from bamboo.codemap.panda.movers import Condition as Condition
from bamboo.codemap.panda.movers import Mover as Mover
from bamboo.codemap.panda.movers import Movers as Movers
from bamboo.codemap.panda.movers import Verdict as Verdict
from bamboo.codemap.panda.movers import WriteValues as WriteValues
from bamboo.codemap.panda.movers import chain_truth as chain_truth
from bamboo.codemap.panda.movers import columns_of as columns_of
from bamboo.codemap.panda.movers import identity_unique as identity_unique
from bamboo.codemap.panda.movers import identity_unique_answer as identity_unique_answer
from bamboo.codemap.panda.movers import moving_off as moving_off
from bamboo.codemap.panda.movers import text_rests as text_rests
from bamboo.codemap.panda.movers import values_of as values_of
from bamboo.codemap.panda.newrows import NewRow as NewRow
from bamboo.codemap.panda.newrows import NewRowsMissing as NewRowsMissing
from bamboo.codemap.panda.newrows import new_rows_of as new_rows_of
from bamboo.codemap.panda.readback import WriteBack as WriteBack
from bamboo.codemap.panda.readback import WriteBacksMissing as WriteBacksMissing
from bamboo.codemap.panda.readback import write_backs_of as write_backs_of
from bamboo.codemap.panda.recorded import COMMIT as COMMIT
from bamboo.codemap.panda.recorded import ROLLBACK as ROLLBACK
from bamboo.codemap.panda.recorded import Between as Between
from bamboo.codemap.panda.recorded import NotRead as NotRead
from bamboo.codemap.panda.recorded import Recorded as Recorded
from bamboo.codemap.panda.recorded import RowNotShown as RowNotShown
from bamboo.codemap.panda.recorded import Unrecorded as Unrecorded
from bamboo.codemap.panda.rowsasked import AskedRows as AskedRows
from bamboo.codemap.panda.rowsasked import RowsAsked as RowsAsked
from bamboo.codemap.panda.rowsshown import RowsShown as RowsShown
from bamboo.codemap.panda.rowsshown import arms_where_changed as arms_where_changed
from bamboo.codemap.panda.rowsshown import rows_shown as rows_shown
from bamboo.codemap.panda.rowsshown import shows_count as shows_count
from bamboo.codemap.panda.speccolumns import Named as Named
from bamboo.codemap.panda.speccolumns import SpecColumn as SpecColumn
from bamboo.codemap.panda.speccolumns import SpecColumns as SpecColumns
from bamboo.codemap.panda.speccolumns import attribute_named as attribute_named
from bamboo.codemap.panda.standin import StandIn as StandIn
from bamboo.codemap.panda.stores import store_sites as store_sites
from bamboo.codemap.panda.stores import unread_sites as unread_sites
from bamboo.codemap.panda.transactions import through_of as through_of
from bamboo.codemap.panda.transactions import transactions_of as transactions_of
from bamboo.codemap.panda.writes import Writers as Writers
from bamboo.codemap.panda.writes import on_tables as on_tables
from bamboo.codemap.panda.writes import writers_of as writers_of
from bamboo.codemap.panda.writesreader import WritesReader as WritesReader
from bamboo.codemap.sql.view import WhereNotKept as WhereNotKept
from bamboo.codemap.sql.view import filled_at_all as filled_at_all
from bamboo.codemap.sql.view import whole_where as whole_where

#: The write premises' keys, Writers.premises: which of an answer's premises are writers_of's own.
WRITE_PREMISES = _writes.PREMISES
#: Writers.statements_open's names, in their order.
STATEMENT_CAUSES = _writes.STATEMENT_CAUSES

# the calls that run a statement are laid out on a reader's trees as on the build's
_trees.register_corpus_rule(_runnerargs.lay)

# the dated MCP premise's rule: a dump's reader drops MCP's dispatch stops where the build's status for it is held
_view.register_premise_rule(_dispatch.MCP_DATED, _dispatch.is_mcp_stop)


def route_hops() -> int:
    """Today's cap on a route's calls outward (``Calls.ROUTE_HOPS``): a tuning constant kept to match
    ``Waker.routes``, which today's ``Calls.routes`` builds with the same cap, until Waker is replaced (step 10).
    Here since panda.standin_values went (7.6a2's commit 5); its readers import it from this module as before."""
    return _calls.Calls.ROUTE_HOPS


def runner_names(index: DefIndex) -> frozenset[str]:
    """The names a call runs a statement by in the corpus *index* holds -- the DB-API cursor's ``execute`` and
    ``executemany``, and every function that runs one of its own parameters as its statement, to a fixed point
    (``getClobObj``, ``querySQLS``) -- read over the reader's own trees as the build reads them
    (``sql.runners``).  What :func:`bamboo.codemap.sql.view.runs_fed_by` takes as its *runners*: a call it does not
    name is no run, and an arm feeding it would keep a print the way to it avoids."""
    return frozenset(_sql.runners_over(index.trees.values()))
