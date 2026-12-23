"""The arm a run takes when its commit went well, and what is printed where it raised (panda.commitarms)."""

import ast
import textwrap
from typing import Optional

import pytest

from bamboo.codemap.core.callsites import CallSite, Closed, Outcome, Target
from bamboo.codemap.core.corpus import read_modules, span_of
from bamboo.codemap.core.flowview import FlowView, ViewError
from bamboo.codemap.core.keys import Module, SiteKey, Span
from bamboo.codemap.core.view import Sites
from bamboo.codemap.panda.view import arms_where_committed, prints_where_raised
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")
#: base_module's own ``_commit``.
COMMIT = """\
try:
    self.conn.commit()
    return True
except Exception:
    self.log.error("commit error")
    return False
"""
PLAIN = "if not self._commit():\n    raise RuntimeError('Commit error')\nself.log.debug('done')\n"


def _made(body: str, commit: str, other: str = "", outcome: Optional[str] = None) -> tuple[FlowView, Sites, Span, Span]:
    """``P.f`` with *body*, ``P._commit`` with *commit* and ``Q._commit`` with *other*; a call of ``self._commit`` may
    run P's, and Q's where there is one, or what *outcome* names.  The first statement of the body and the last."""
    source = "class P:\n    def _commit(self):\n" + textwrap.indent(commit, " " * 8)
    source += "\n    def f(self, dry):\n" + textwrap.indent(body, " " * 8)
    source += "\n\nclass Q(P):\n    def _commit(self):\n" + textwrap.indent(other or "pass\n", " " * 8)
    index = read_modules([(M, source.encode())])
    defs = {key.qualname: key for key in index.records}
    targets = tuple(Target(defs[name]) for name in (("P._commit", "Q._commit") if other else ("P._commit",)))
    ways = {None: (Outcome(targets=targets),), "open": (Outcome(targets=targets), Outcome(open="receiver-undeclared")),
            "part": (Outcome(targets=targets, open="receiver-undeclared"),),
            "closed": (Outcome(closed=Closed("assumption", "outside_returns_outside", "x")),), "none": ()}[outcome]
    flow = FlowView(index)
    sites = [CallSite(SiteKey(span_of(M, one), "call"), scope, ways) for scope, record in index.records.items()
             if record.kind == "function" for one in ast.walk(flow.node_of(scope))
             if isinstance(one, ast.Call) and ast.unparse(one.func) == "self._commit"]  # fmt: skip
    held = flow.node_of(defs["P.f"])
    assert isinstance(held, ast.FunctionDef)
    return flow, Sites(sites, index, unheld={}), span_of(M, held.body[0]), span_of(M, held.body[-1])


def _arm(body: str = PLAIN, commit: str = COMMIT, other: str = "", outcome: Optional[str] = None) -> Optional[str]:
    flow, sites, at, _last = _made(body, commit, other, outcome)
    found = arms_where_committed(flow, sites, at)
    if found is None:
        return None
    assert all((one.stmt, one.index) == (at, 0) for one in found) and len(found) < 2
    return found[0].part if found else ""


@pytest.mark.parametrize(("body", "arm"), [
    (PLAIN, "orelse"), ("if self._commit():\n    pass\n", "body"), ("if not not self._commit():\n    pass\n", "body"),
    ("if not dry and not self._commit():\n    pass\n", "orelse"), ("if dry or self._commit():\n    pass\n", "body"),
    # a statement that tests nothing of it: its ways start where it returned
    ("self._commit()\n", ""), ("self.conn.commit()\n", ""),
    # another term may go either way, the answer is kept in a name or in a return, or is tested elsewhere
    ("if dry or not self._commit():\n    pass\n", None), ("if dry and self._commit():\n    pass\n", None),
    ("ok = self._commit()\n", None), ("return self._commit()\n", None), ("while not self._commit():\n    pass\n", None),
    ("if self._commit() == dry:\n    pass\n", None), ("if self._commit() and self._commit():\n    pass\n", None),
    ("if self.conn.commit():\n    pass\n", None),
])  # fmt: skip
def test_the_arm_of_a_commit_that_went_well(body: str, arm: Optional[str]) -> None:
    assert _arm(body) == arm


@pytest.mark.parametrize(("commit", "arm"), [
    ("self.conn.commit()\nreturn 1\n", "orelse"), ("self.conn.commit()\nreturn None\n", "body"),
    ("if self.quiet:\n    return False\nself.conn.commit()\nreturn True\n", "orelse"),  # only what follows its commit
    ("self.conn.commit()\nif self.quiet:\n    return 1\nreturn True\n", "orelse"),
    # what follows may raise into the handler, or gives more than one truth, or no constant's
    (COMMIT.replace("    return True\n", "    self.log.debug('ok')\n    return True\n"), None),
    ("self.conn.commit()\nif self.quiet:\n    return 0\nreturn True\n", None),
    ("self.conn.commit()\n", None), ("self.conn.commit()\nreturn self.ok\n", None),
    ("self.conn.commit()\nreturn\n", None),
    ("self.conn.commit()\nif self.quiet:\n    return True\n", None),
    ("self.conn.commit()\nif self.quiet:\n    return self.ok\nreturn True\n", None),
    # two commits, one of another method, none
    ("self.conn.commit()\nself.conn.commit()\nreturn True\n", None), ("self._commit()\nreturn True\n", None),
    ("return True\n", None),
])  # fmt: skip
def test_the_arm_rests_on_what_the_def_returns_after_its_commit(commit: str, arm: Optional[str]) -> None:
    assert _arm(commit=commit) == arm


def test_every_def_the_call_may_run_is_asked() -> None:
    assert _arm(other=COMMIT) == "orelse"
    assert _arm(other="self.conn.commit()\nreturn False\n") is None
    assert _arm(other="return True\n") is None
    for outcome in ("open", "part", "closed", "none"):
        assert _arm(outcome=outcome) is None


def test_the_line_below_is_on_every_way_of_a_run_whose_commit_went_well() -> None:
    body = "if not self._commit():\n    self.log.error('no')\nelse:\n    self.log.debug('done')\nself.end()\n"
    flow, sites, at, last = _made(body, COMMIT)
    node = flow._stmt(at)
    assert isinstance(node, ast.If)
    done = span_of(M, node.orelse[0])
    arms = arms_where_committed(flow, sites, at)
    assert arms and not flow.must_pass([done], last) and flow.must_pass([done], last, taken=arms)


def test_a_statement_that_commits_nothing_is_no_question() -> None:
    for body in ("self.log.debug('x')\n", "self._rollback()\n", "if dry:\n    self._commit()\n"):
        flow, sites, at, _last = _made(body, COMMIT)
        for asked in (arms_where_committed, prints_where_raised):
            with pytest.raises(ViewError):
                asked(flow, sites, at)


def _prints(commit: str, other: str = "", outcome: Optional[str] = None, body: str = PLAIN) -> Optional[list[str]]:
    flow, sites, at, _last = _made(body, commit, other, outcome)
    found = prints_where_raised(flow, sites, at)
    if found is None:
        return None
    assert all(one.kind == "call" for one in found)
    return [ast.unparse(flow._expr(one.span)) for one in found]


SAID = "self.log.error('commit error')"


@pytest.mark.parametrize(("commit", "said"), [
    (COMMIT, [SAID]), (COMMIT.replace("except Exception:", "except:"), [SAID]),
    (COMMIT.replace("    return False", "    self.log.debug('x')\n    x = 1\n    self.log.debug('y')\n    return 0"),
     [SAID, "self.log.debug('x')"]),
    (COMMIT.replace('    self.log.error("commit error")\n', ""), []),
    (COMMIT.replace("    self.log", "    code = self.code()\n    self.log"), []),  # what stands behind may not run
    ("try:\n    if self.on:\n        self.conn.commit()\n    return True\nexcept Exception:\n"
     "    self.log.error('commit error')\n", [SAID]),
    # a handler that lets some through, one of another try, or none
    (COMMIT.replace("Exception", "ValueError"), None),
    (COMMIT.replace("except Exception:", "except ValueError:\n    return False\nexcept Exception:"), None),
    ("self.conn.commit()\nreturn True\n", None),
    ("try:\n    pass\nexcept Exception:\n    self.conn.commit()\n    self.log.error('commit error')\n", None),
    ("try:\n    self.conn.commit()\nfinally:\n    self.log.error('commit error')\n", None),
])  # fmt: skip
def test_what_is_printed_where_the_commit_raised(commit: str, said: Optional[list[str]]) -> None:
    assert _prints(commit) == said


def test_the_prints_are_of_every_def_the_call_may_run() -> None:
    assert _prints(COMMIT, COMMIT.replace("commit error", "lost")) == [SAID, "self.log.error('lost')"]
    assert _prints(COMMIT, "self.conn.commit()\n") is None
    assert _prints(COMMIT, outcome="open") is None
    assert _prints(COMMIT, body="self._commit()\n") == [SAID]
    assert _prints(COMMIT, body="self.conn.commit()\n") is None  # nothing catches it here
    assert _prints(COMMIT, body="if self._commit() and self._commit():\n    pass\n") is None
