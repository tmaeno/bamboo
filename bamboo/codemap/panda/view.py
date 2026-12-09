"""The panda layer's published views for readers (tests/test_codemap_layers.py's PUBLIC).

A reader of a PanDA dump imports this module: it registers PanDA's closing rules (:mod:`bamboo.codemap.panda.closing`),
which the dump's CallSite outcomes name, so :func:`bamboo.codemap.core.view.sites_from_dump` can read them back.

Step 9, increment (i): the transitional stand-ins (:mod:`bamboo.codemap.panda.standin`), each replaced by its spec
record (PrintSite, Write) behind the same call.  Increment (ii): the value stand-ins
(:mod:`bamboo.codemap.panda.standin_values`), each replaced by its spec element (7.6's evaluator, 7.2's Expr), and the
tuning constant ``route_hops`` (until Waker is replaced).
"""

from bamboo.codemap.panda import (
    closing as closing,  # registers PanDA's closing rules, which a dump's sites name
)
from bamboo.codemap.panda.standin import StandIn as StandIn
from bamboo.codemap.panda.standin_values import ExprFacts as ExprFacts
from bamboo.codemap.panda.standin_values import ValueStandIns as ValueStandIns
from bamboo.codemap.panda.standin_values import route_hops as route_hops
