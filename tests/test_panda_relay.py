"""panda.relay (R868 - R875): a forwarder's far end is exempt from core.byname only while its own near end is the one
writer of the names it dispatches; a call on a DBProxy the pool hands out carries the conditional ConBridge mark; a
caller entry of a relayed call names its relay, and an entry with none says "no relay known"."""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Optional

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.panda import relay
from tests.codemap_roots import fixture_roots

_POOL = '''\
from contextlib import contextmanager
from typing import Iterator


class DBProxy:
    def run(self, x):
        return x


class DBProxyPool:
    def getProxy(self) -> DBProxy:
        return DBProxy()

    @contextmanager
    def get(self) -> Iterator[DBProxy]:
        proxy = self.getProxy()
        yield proxy
'''

_TASKBUFFER = '''\
from pandaserver.taskbuffer.DBProxyPool import DBProxy, DBProxyPool


class TaskBuffer:
    def __init__(self) -> None:
        self.proxyPool: DBProxyPool = DBProxyPool()

    def pooled(self, x):
        with self.proxyPool.get() as proxy:
            return proxy.run(x)

    def direct(self, x):
        proxy = DBProxy()
        return proxy.run(x)
'''

_INTERACTION = '''\
class CommandObject:
    def __init__(self, name):
        self.methodName = name


class MethodClass:
    def __call__(self, *args):
        return CommandObject("m")


class CommandReceiveInterface:
    def start(self, command):
        return getattr(self, command.methodName)()
'''


def _build(tmp_path: Path, interaction: str = _INTERACTION, extra: Optional[dict[str, str]] = None):
    files = {"pandaserver/taskbuffer/DBProxyPool.py": _POOL, "pandaserver/taskbuffer/TaskBuffer.py": _TASKBUFFER,
             "pandajedi/jedicore/Interaction.py": interaction, **(extra or {})}  # fmt: skip
    roots = {}
    for path, text in files.items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        for parent in [target.parent, *target.parent.parents]:
            if parent == tmp_path:
                break
            (parent / "__init__.py").touch()
        target.write_text(textwrap.dedent(text))
        package = path.split("/", 1)[0]
        roots[package] = tmp_path / package
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots(roots), {}))
    found = Builder(calls, calls.index).build()
    return calls.index, found


def _line(text: str, needle: str) -> int:
    return next(i for i, one in enumerate(text.splitlines(), start=1) if needle in one)


def test_a_call_on_a_pool_proxy_is_marked_and_the_caller_entry_names_it(tmp_path):
    """The with-item bound from DBProxyPool.get (placed so, not read by name) marks ``proxy.run(x)``; a DBProxy made
    directly is not marked (no relay known)."""
    index, found = _build(tmp_path)
    relays = relay.census(index, (), found)
    assert relays.counts["calls on a pool proxy"] == 1
    sites = view.Sites(found, index, unheld={})
    sites.relays, sites.relayed_sites = relays.rules, relays.sites
    module = next(one for one in index.trees if one.path == "pandaserver/taskbuffer/DBProxyPool.py")
    run = next(key for key in index.records if key.module == module and key.qualname == "DBProxy.run")
    by_line = {one.site.site.span.line: one.relayed for one in sites.callers_of(run).calls
               if one.site.site.span.module.path.endswith("TaskBuffer.py")}  # fmt: skip
    pooled, direct = _line(_TASKBUFFER, "return proxy.run(x)"), _line(_TASKBUFFER, "proxy = DBProxy()") + 1
    assert by_line[pooled] is not None and by_line[pooled].startswith(relay.CONBRIDGE)
    assert by_line[direct] is None


def test_a_far_end_is_exempt_only_while_its_near_end_is_the_one_writer(tmp_path):
    """MethodClass.__call__ alone builds CommandObject: CommandReceiveInterface.start is exempt.  A second builder
    elsewhere is warned of, and the far end is not exempt."""
    index, found = _build(tmp_path / "one")
    exempt = {key.qualname for key in relay.census(index, (), found).exempt}
    assert "CommandReceiveInterface.start" in exempt
    second = _INTERACTION + "\n\ndef other():\n    return CommandObject('x')\n"
    index, found = _build(tmp_path / "two", second)
    census = relay.census(index, (), found)
    assert "CommandReceiveInterface.start" not in {key.qualname for key in census.exempt}
    assert any("CommandReceiveInterface.start" in one and "other" in one for one in census.warnings)


def test_a_call_placed_over_the_pipe_names_its_relay_by_the_rule(tmp_path):
    """A call the resolver places over JEDI's pipe (calls.RULE_PIPE) gets the rule's mark on its caller entry, the
    same name persisted's pickle hop uses; with no rule handed in, the entry says no relay known."""
    from tests.test_codemap_callsites import _PIPE, _built

    builder, found = _built(tmp_path, **_PIPE)
    sites = view.Sites(found, builder.index, unheld={})
    target = next(target for one in found for outcome in one.outcomes for target in outcome.targets
                  if target.rule == relay.PIPE)  # fmt: skip
    assert all(one.relayed is None for one in sites.callers_of(target.def_).calls)
    sites.relays = {relay.PIPE: f"{relay.PIPE} at pandajedi/jedicore/Interaction.py:414"}
    assert [one.relayed for one in sites.callers_of(target.def_).calls] == [
        f"{relay.PIPE} at pandajedi/jedicore/Interaction.py:414"]


_CONBRIDGE = '''\
class ConBridge(object):
    def bridge_send(self, val):
        pass

    def bridge_sendError(self, val):
        self.bridge_send("NG")
        self.bridge_send(val)

    def bridge_sendResponse(self, val):
        self.bridge_send("OK")
        self.bridge_send(val)

    def bridge_run(self, comStr, variables):
        method = getattr(self.proxy, comStr)
        return method(*variables[0])

    class bridge_masterMethod:
        def __call__(self, *args, **keywords):
            self.parent.bridge_send(self.name)
            self.parent.bridge_send((args, keywords))
'''


def test_conbridge_s_census_reads_every_send(tmp_path):
    """R884 3: every bridge_send(...) is read; the near end's sends and the child's answers (bridge_sendError /
    bridge_sendResponse) leave bridge_run exempt; one more sender elsewhere is warned of, and it is not exempt."""
    files_one = {"pandaserver/taskbuffer/ConBridge.py": _CONBRIDGE}
    index, found = _build(tmp_path / "one", extra=files_one)
    assert "ConBridge.bridge_run" in {key.qualname for key in relay.census(index, (), found).exempt}
    sender = "\n\ndef other(bridge):\n    bridge.bridge_send('x')\n"
    index, found = _build(tmp_path / "two", extra={"pandaserver/taskbuffer/ConBridge.py": _CONBRIDGE + sender})
    two = relay.census(index, (), found)
    assert "ConBridge.bridge_run" not in {key.qualname for key in two.exempt}
    assert any("ConBridge.bridge_run" in one and "other" in one for one in two.warnings)
