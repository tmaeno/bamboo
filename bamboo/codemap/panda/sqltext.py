"""The text reading's old place, kept for the readers not switched yet.

The SQL text reading moved to :mod:`bamboo.codemap.sql.text`, and PanDA's DDL readers to :mod:`bamboo.codemap.panda.ddl`
(the map rebuild's 7.5 increment, step 0).  The querier's which_ran, rerun and key_holes, and core.trace, read these
names here; each goes when its reader switches (``READERS_NOT_SWITCHED`` and ``BREACHES`` in
tests/test_codemap_layers.py).
"""

from bamboo.codemap.sql.text import (
    cut,
    filled,
    order_items,
    printed,
    tables_named,
    unfilled,
    where_clauses,
)

__all__ = ["cut", "filled", "order_items", "printed", "tables_named", "unfilled", "where_clauses"]
