"""Every key of a table a reader of mypy's types looks up is a name mypy gives (step 6a; the auditor's A49).

mypy names a class or a function by the module that defines it (``multiprocessing.Process`` is
``multiprocessing.context.Process``) and a method by the class it is looked up on, so a key spelled as an import is
never met and its row silently decides nothing.  Each table's keys are checked against the names the map's readers
read off mypy for one use of each: :meth:`Builder._outside_callee` (``HANDED_MODES``, ``HANDED_BY_KEYWORD``),
:meth:`Builder._receiver_kind` (``QUEUE_TYPES``), :meth:`Calls.mro_types` (``STARTER_TYPES``), the callee of a pickling
or copying call (``PICKLES``), and the callee of a json maker (``JSON_TYPES``).  ``READ_OUTSIDE`` is keyed by corpus
definitions (a module of the corpus and a
qualname), not by mypy's names outside the corpus.
"""

from __future__ import annotations

import ast
import textwrap

from bamboo.codemap.core import callfacts, reach, stdlib_facts
from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.keys import OutsideType
from tests.codemap_roots import fixture_roots

_USES = """\
import asyncio
import atexit
import collections
import concurrent.futures
import copy
import functools
import json
import logging
import multiprocessing
import multiprocessing.pool
import pickle
import queue
import re
import signal
import threading
import weakref


def f(x=None, y=None):
    return x


class T(threading.Thread):
    pass


class P(multiprocessing.Process):
    pass


def go(
    xs: list,
    log: logging.Logger,
    pool: multiprocessing.pool.Pool,
    tpe: concurrent.futures.ThreadPoolExecutor,
    ppe: concurrent.futures.ProcessPoolExecutor,
):
    threading.Thread(target=f)
    threading.Timer(1, f)
    tpe.submit(f)
    tpe.map(f, xs)
    multiprocessing.Process(target=f)
    pool.apply(f)
    pool.apply_async(f)
    pool.map(f, xs)
    pool.map_async(f, xs)
    pool.imap(f, xs)
    pool.imap_unordered(f, xs)
    pool.starmap(f, xs)
    pool.starmap_async(f, xs)
    ppe.submit(f)
    ppe.map(f, xs)
    map(f, xs)
    filter(f, xs)
    functools.reduce(f, xs)
    re.sub("a", f, "b")
    signal.signal(1, f)
    atexit.register(f)
    collections.defaultdict(f)
    weakref.ref(xs, f)
    log.addHandler(f)
    sorted(xs, key=f)
    min(xs, key=f)
    max(xs, key=f)
    xs.sort(key=f)
    json.dumps(xs, cls=f)
    json.dump(xs, xs, cls=f)
    open("x", opener=f)
    json.loads("x")
    json.load(xs)
    pickle.dump(xs, xs)
    pickle.dumps(xs)
    copy.copy(xs)
    copy.deepcopy(xs)
    queues = [
        queue.Queue(), queue.LifoQueue(), queue.PriorityQueue(), queue.SimpleQueue(),
        multiprocessing.Queue(), multiprocessing.JoinableQueue(), multiprocessing.SimpleQueue(),
        asyncio.Queue(), asyncio.LifoQueue(), asyncio.PriorityQueue(),
    ]
    for one in queues:
        one.put_nowait(1)
    q1 = queue.Queue()
    q2 = queue.LifoQueue()
    q3 = queue.PriorityQueue()
    q4 = queue.SimpleQueue()
    q5 = multiprocessing.Queue()
    q6 = multiprocessing.JoinableQueue()
    q7 = multiprocessing.SimpleQueue()
    q8 = asyncio.Queue()
    q9 = asyncio.LifoQueue()
    q10 = asyncio.PriorityQueue()
    q1.put(1)
    q2.put(1)
    q3.put(1)
    q4.put(1)
    q5.put(1)
    q6.put(1)
    q7.put(1)
    q8.put_nowait(1)
    q9.put_nowait(1)
    q10.put_nowait(1)
"""


def _read(tmp_path):
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(textwrap.dedent(_USES))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": root}), {}))
    builder = Builder(calls, calls.index)
    tree = calls.types.tree("pkg/m.py")
    assert tree is not None
    return calls, builder, tree


def test_every_key_mypy_s_readers_look_up_is_a_name_mypy_gives(tmp_path):
    calls, builder, tree = _read(tmp_path)
    go = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "go")
    met = {
        name
        for call in ast.walk(go)
        if isinstance(call, ast.Call) and (name := builder._outside_callee("pkg/m.py", go, call)) is not None
    }
    queued = {
        builder._receiver_kind("pkg/m.py", go, call.func.value)
        for call in ast.walk(go)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr in ("put", "put_nowait")
    }
    starters = {
        one.fqname
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        for one in calls.mro_types(("pkg/m.py", node))
        if isinstance(one, OutsideType)
    }
    assert set(stdlib_facts.HANDED_MODES) - met == set()
    assert {callee for callee, _keyword in stdlib_facts.HANDED_BY_KEYWORD} - met == set()
    assert set(callfacts.PICKLES) - met == set()
    assert set(callfacts.JSON_TYPES) - met == set()
    assert set(callfacts.QUEUE_TYPES) - {detail for kind, detail in queued if kind == reach._QUEUE} == set()
    assert set(callfacts.STARTER_TYPES) - starters == set()
