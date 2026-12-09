"""The panda layer's published views for readers (tests/test_codemap_layers.py's PUBLIC).

A reader of a PanDA dump imports this module: it registers PanDA's closing rules (:mod:`bamboo.codemap.panda.closing`),
which the dump's CallSite outcomes name, so :func:`bamboo.codemap.core.view.sites_from_dump` can read them back.

Step 9, increment (i): the transitional stand-ins (:mod:`bamboo.codemap.panda.standin`), each replaced by its spec
record (PrintSite, Write) behind the same call.  Increment (ii): the value stand-ins
(:mod:`bamboo.codemap.panda.standin_values`), each replaced by its spec element (7.6's evaluator, 7.2's Expr), and the
tuning constant ``route_hops`` (until Waker is replaced).  The 7.5 increment: the database's runner names
(:func:`runner_names`), the read-time half of what the panda layer hands the sql layer (the map's design, section 1b).
"""

from bamboo.codemap.core.corpus import DefIndex
from bamboo.codemap.panda import (
    closing as closing,  # registers PanDA's closing rules, which a dump's sites name
)
from bamboo.codemap.panda import sql as _sql
from bamboo.codemap.panda.standin import StandIn as StandIn
from bamboo.codemap.panda.standin_values import ExprFacts as ExprFacts
from bamboo.codemap.panda.standin_values import ValueStandIns as ValueStandIns
from bamboo.codemap.panda.standin_values import route_hops as route_hops


def runner_names(index: DefIndex) -> frozenset[str]:
    """The names a call runs a statement by in the corpus *index* holds -- the DB-API cursor's ``execute`` and
    ``executemany``, and every function that runs one of its own parameters as its statement, to a fixed point
    (``getClobObj``, ``querySQLS``) -- read over the reader's own trees as the build reads them
    (``sql.runners``).  What :func:`bamboo.codemap.sql.view.runs_fed_by` takes as its *runners*: a call it does not
    name is no run, and an arm feeding it would keep a print the way to it avoids."""
    return frozenset(_sql.runners_over(index.trees.values()))
