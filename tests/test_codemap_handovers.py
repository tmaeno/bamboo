"""Caller lists across a hand-over (M3 row 3, plan_row3 d1's piece 3; the auditor's R1642 / R1643 and the querier's
points): a method built into the object that runs it, and a load handed on that its own site settles on another
definition of the name.  Each control must keep the list's stop."""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any

import pytest

from bamboo.codemap.core import calls as C
from bamboo.codemap.core import unheld as U
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import DefKey, Module
from tests.codemap_roots import FIXTURE, fixture_roots

_M = Module(FIXTURE, "hpkg/m.py")
_HOLDER = '''\
class Timed:
    def __init__(self, method, timeout):
        self.method = method
        self.timeout = timeout
        self.result = None

    def __call__(self, *var, **kwargs):
        self.result = self.method(*var, **kwargs)

    def run(self, *var, **kwargs):
        thr = threading.Thread(target=self, args=var, kwargs=kwargs)
        thr.start()
        thr.join()
'''
_SOURCE = '''\
import threading

import outside


{holder}

class Proxy:
    def update(self, job, param):
        return job


class Buffer:
    def __init__(self) -> None:
        self.proxy = Proxy()

    def update(self, job, param):
        return self.proxy.update(job, param)


{more}
class Api:
    def __init__(self) -> None:
        self.buffer = Buffer()

    def call(self, job, unknown):
        timed = Timed(self.buffer.update, 10)
        {line}
        return timed.result
'''
_RUN = "timed.run(job, {'a': 1})"


def _sites(tmp_path: Path, line: str = _RUN, holder: str = _HOLDER, more: str = "") -> tuple[Any, Any]:
    root = tmp_path / "hpkg"
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    text = _SOURCE.format(holder=holder, more=textwrap.dedent(more), line=line)
    (root / "m.py").write_text(text)
    calls = C.Calls(C.Types(fixture_roots({"hpkg": root}), {}))
    builder = Builder(calls, calls.index)
    found = builder.build()
    hits, _figures = U.unheld_references(calls.index.trees.items(), [], calls.index, calls.typed.mro, found,
                                         builder.handed_nothing)  # fmt: skip
    sites = view.Sites(found, calls.index, unheld=U.by_def(hits))
    assert len(sites.calls_from(DefKey(_M, "Api.call"))) >= 1
    return sites, FlowView(calls.index)


def _callers(sites: Any, name: str) -> Any:
    return sites.callers_of(DefKey(_M, name))


def test_a_method_built_into_what_runs_it_is_called_by_the_runs_alone(tmp_path: Path) -> None:
    """pilot_api's updateJobStatus: the .run(...) call is the caller, with its own arguments, and nothing hides one."""
    sites, flow = _sites(tmp_path)
    got = _callers(sites, "Buffer.update")
    assert got.complete and got.stops == () and len(got.calls) == 1
    (caller,) = got.calls
    bound = flow.arguments_at(caller.site.site, DefKey(_M, "Buffer.update"), caller.via)
    assert (bound["job"].how, bound["param"].how) == ("filled", "filled")
    # the hand-over is recorded, under its own rule: no launch, no call
    rules = {target.rule for site in sites.calls_from(DefKey(_M, "Api.call")) if site.site.kind == "handed"
             for one in site.outcomes for target in one.targets}  # fmt: skip
    assert rules == {C.RULE_BUILT_INTO} and C.RULE_BUILT_INTO != C.RULE_LAUNCHED
    # and the load names Buffer's method: it is no load of Proxy's of the same name
    other = _callers(sites, "Proxy.update")
    assert other.complete and len(other.calls) == 1


def test_a_run_whose_arguments_are_spread_stays_a_caller_with_its_arguments_unread(tmp_path: Path) -> None:
    """R1643 1: the list holds the call, so a reader of what callers hand stops on it, and does not take the others'."""
    sites, flow = _sites(tmp_path, "timed.run(*unknown)")
    got = _callers(sites, "Buffer.update")
    assert len(got.calls) == 1
    bound = flow.arguments_at(got.calls[0].site.site, DefKey(_M, "Buffer.update"), got.calls[0].via)
    assert bound["param"].expr is None and bound["param"].how in ("spread", "unknown")


@pytest.mark.parametrize("line", [
    "timed.run(job, 1); self.kept = timed",  # stored
    "timed.run(job, 1); outside.keep(timed)",  # handed on
    "timed.run(job, 1); kept = [timed]",
    "timed.run(job, 1); again = timed",
    "timed.run(job, 1); outside.keep(lambda: timed)",
    "timed.run(job, 1); timed.method(job, 2)",  # what it stored, read from outside
    "timed.run(job, 1); outside.keep(timed.method)",
    "timed.run(job, 1); outside.keep(timed.run)",
    "pass",  # nothing runs it: who does is not said
    "timed.run(job, 1)\n        if job:\n            return timed",  # returned
])  # fmt: skip
def test_an_object_that_escapes_keeps_the_stop(tmp_path: Path, line: str) -> None:
    got = _callers(_sites(tmp_path, line)[0], "Buffer.update")
    assert not got.complete and "site:handed" in got.stops


@pytest.mark.parametrize("holder", [
    _HOLDER.replace("self.method(*var, **kwargs)", "self.timeout(*var, **kwargs)"),  # its run calls something else
    _HOLDER.replace("self.method(*var, **kwargs)", "self.method(self.timeout, *var)"),  # not with its own arguments
    _HOLDER + "\n    def again(self):\n        return self.method(1, 2)\n",  # another method calls it too
    _HOLDER + "\n    def give(self):\n        return self.method\n",
    _HOLDER.replace("        self.method = method\n", "        self.method = method\n        outside.keep(method)\n"),
])  # fmt: skip
def test_a_class_that_does_more_with_what_it_stored_keeps_the_stop(tmp_path: Path, holder: str) -> None:
    got = _callers(_sites(tmp_path, holder=holder)[0], "Buffer.update")
    assert not got.complete and any(one.startswith(("site:handed", "missed:")) for one in got.stops)


def test_a_function_handed_to_another_function_keeps_the_stop(tmp_path: Path) -> None:
    """The querier's hand(seen): the function that takes it calls it, the hand-over site is no caller."""
    more = '''\
        def seen(job):
            return job


        def hand(given):
            return given(1)


        def use():
            hand(seen)
            seen(2)


        '''
    got = _callers(_sites(tmp_path, more=more)[0], "seen")
    assert not got.complete and "site:handed" in got.stops


def test_a_load_its_own_site_leaves_open_keeps_every_definition_of_the_name(tmp_path: Path) -> None:
    """R1642 1: the receiver's class is not read, so the load may be any definition's of the name."""
    got = _callers(_sites(tmp_path, f"{_RUN}; outside.keep(unknown.update)")[0], "Proxy.update")
    assert not got.complete and "reference:handed" in got.stops


def test_a_class_below_the_settled_one_is_called_too_or_keeps_the_stop(tmp_path: Path) -> None:
    """A Buffer may be a Loud: the run calls Loud's method as well.  Where Loud's order is not read, the site does not
    say so, and the load stays one that may be of it."""
    more = '''\
        class Loud({base}):
            def update(self, job, param):
                return param


        def loud(one: Loud):
            one.update(1, 2)


        '''
    known, _flow = _sites(tmp_path / "a", more=textwrap.dedent(more).format(base="Buffer"))
    got = _callers(known, "Loud.update")
    assert got.complete and len(got.calls) == 2
    unread, _flow = _sites(tmp_path / "b", more=textwrap.dedent(more).format(base="outside.Base, Buffer"))
    got = _callers(unread, "Loud.update")
    assert len(got.calls) == 2 or "reference:handed" in got.stops
    assert _callers(unread, "Proxy.update").complete
