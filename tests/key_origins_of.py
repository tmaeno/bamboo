"""panda.keyorigins over a source written for a test: what a build would hand it, made from the source's own calls."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable
from typing import Any, Optional

from bamboo.codemap.core.callsites import CallSite, Closed, Outcome, Target
from bamboo.codemap.core.corpus import read_modules, span_of
from bamboo.codemap.core.keys import DefKey, Module, SiteKey
from bamboo.codemap.core.view import Sites
from bamboo.codemap.panda import moves
from bamboo.codemap.panda.bindfills import BindFills
from bamboo.codemap.panda.fillrecords import Fill
from bamboo.codemap.panda.keyorigins import Chain, KeyOrigins
from bamboo.codemap.sql import keys as K
from bamboo.codemap.sql.statement import read_statement
from tests.codemap_roots import FIXTURE

SELECT = "SELECT PandaID,jobStatus FROM jobsactive4 WHERE PandaID=:PandaID"
_OWN = Outcome(closed=Closed("premise", "builtin_runs_no_corpus_code", "python:no-corpus-dunder"))
_SPEC = Module(FIXTURE, "pkg/spec.py")
_SPEC_TEXT = b"class JobSpec:\n    def valuesMap(self):\n        ret = {}\n        for one in self._attributes:\n" \
             b"            ret[':%s' % one] = getattr(self, one)\n        return ret\n"
_VALUES_MAP = Target(DefKey(_SPEC, "JobSpec.valuesMap"))


def texts_of(line: str, said: str) -> list[str]:
    """The SQL of an ``execute`` whose text says *said*, by the mark on its *line*: ``# DELETE <tables>``, ``# INSERT
    <tables>``, one text a table, or ``# SELECT <text>``; :data:`SELECT` where it says SELECT without one."""
    if "# SELECT " in line:
        return line.split("# SELECT ", 1)[1].split(" | ")
    for kind, text in (("DELETE", "DELETE FROM {} WHERE PandaID=:PandaID"),
                       ("INSERT", "INSERT INTO {} (PandaID,jobStatus) VALUES (:PandaID,:jobStatus)")):  # fmt: skip
        if f"# {kind} " in line:
            return [text.format(one) for one in line.split(f"# {kind} ", 1)[1].strip().split(",")]
    return [SELECT] if said == "SELECT" else []


def chains_of(source: str, path: str = "pkg/m.py", fields: Iterable[str] = ("PandaID", "jobStatus"),
              incomplete: Iterable[int] = (), **fill: Any) -> Callable[[Any, str], Optional[Chain]]:  # fmt: skip
    """:meth:`KeyOrigins.of` over *source*, for a run at its line and column.  ``<object>.pack(..)`` fills the object
    from the last SELECT above it, as *fill* says; ``<object>.valuesMap()`` gives *fields*; the runs on the lines
    *incomplete* have a text not read."""
    module = Module(FIXTURE, path)
    index = read_modules([(module, source.encode()), (_SPEC, _SPEC_TEXT)])
    lines = source.splitlines()
    sites, statements, packed, places = [], {}, [], {}
    calls = [one for one in ast.walk(index.trees[module]) if isinstance(one, ast.Call)]
    for node in sorted(calls, key=lambda one: (one.lineno, one.col_offset)):
        key = SiteKey(span_of(module, node), "call")
        attr = node.func.attr if isinstance(node.func, ast.Attribute) else ""
        callee = {"node": "Attribute", "attr": attr} if attr else {"node": "Name", "id": ast.unparse(node.func)}
        def_ = DefKey(module, "Proxy.move")
        if attr == "execute":
            said = str(node.args[0].value) if isinstance(node.args[0], ast.Constant) else ""
            texts = texts_of(lines[node.lineno - 1], said)
            statements[key] = [read_statement(K.StatementKey(key, K.digest(one)), one, (), lambda column: None)
                               for one in texts]  # fmt: skip
            places[node.lineno, node.col_offset] = key
            if texts and texts[0].startswith("SELECT"):
                last = key
            sites.append(CallSite(key, def_, (_OWN,), callee))
        elif attr == "valuesMap":
            sites.append(CallSite(key, def_, (Outcome(targets=(_VALUES_MAP,)),), callee))
        elif attr == "pack" and isinstance(node.func.value, ast.Name):
            held = {"cls": "JobSpec", "pick": "one", "index": None, "read": last, "attributes": "all", "store": "raw"}
            packed.append(Fill(site=key, object=node.func.value.id, **{**held, **fill}))
    whole = frozenset(one for one in statements if one.span.line not in set(incomplete))
    origins = KeyOrigins(BindFills(Sites(sites, index, unheld={}), statements, whole), packed, moves.held_by,
                         lambda _cls: {one.lower(): one for one in fields})  # fmt: skip
    return lambda run, column: origins.of(places[run.span.line, run.span.col], column)
