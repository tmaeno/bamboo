"""PanDA Code Map plugin (``pandaserver`` + ``pandajedi``, one distribution)."""

from bamboo.codemap.sql import text as _text

# PanDA's database is Oracle: its statements are read and written in sqlglot's Oracle dialect.  The sql layer names
# no dialect; this layer sets it, once, before any statement is read.
_text.set_dialect("oracle")
