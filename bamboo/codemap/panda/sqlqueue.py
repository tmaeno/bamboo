"""The SQL queue tie (spec 11.1, statements run later, (c2); M2b step 8, design_c2 d1; the auditor's R1469, R1471,
R1474).

A queue writer stores a statement and its binds as one row of ``SQL_QUEUE`` for a runner to run later: it runs
``INSERT INTO <schema>.SQL_QUEUE (...)`` with ``:data`` bound to ``json.dumps((T, B))`` of two of its own parameters
and ``:topic`` to a third.  The binds are serialized at the enqueue, so no later change of the map reaches the run
(unlike (c1)'s puts, panda.bulktie).  A runner selects ``data FROM <schema>.SQL_QUEUE WHERE topic=:topic``, unpacks
each row's ``json.loads`` into a text and its binds, and runs ``<cursor>.execute(text [+ comment], binds)``.  Both
are found by their shape, never by name; on the pins the writer is BaseModule.insert_to_query_pool and the runner
MiscStandaloneModule.async_update_datasets, topic ``async_dataset_update``.

- Each call of a writer is read as ``execute(<text argument>, <binds argument>)`` at the call
  (:func:`sqleval.queued_calls`, a :class:`sqleval.QueuedCall`).  Its Statements carry ``queued`` (the topic,
  :func:`with_queued`).  Its SQL Writes sit at the call and run at the topic's runner's execute (``Write.runs_at``,
  :func:`with_runs_at`).  That run names the topic (``runs_queued``, :func:`with_runs_queued`).  Which caller runs
  the runner -- updateJobs right after archiveJob, the add daemon for what that left -- is read from callers_of on
  the runner (R1471 3).
- Fail-closed, an open SQL Write with no table at the call, which opens every table (R767):
  - a call whose topic is not a module constant, by a positive list (R1490 2): only a bare name the enqueuing
    function does not bind (a parameter, a store, an import, a def, a global / nonlocal), every module-level binding
    of it the constant or its plain import, no ``global`` store of it in the corpus, one string value -- the same
    for the runner's ``:topic``; an attribute, a call or anything else opens;
  - a call whose CallSite targets more than the writer, holds an open outcome, or does not reach it;
  - every call where the writer's callers are not every one (callers_of not complete: R1471 1);
  - every call where a call site of the writer is not read as a queued run (R1490 1): spread arguments, an alias,
    getattr, a partial, a text or binds argument not given -- that call runs the writer unseen;
  - a topic with no runner, or with more than one;
  - every call where another SQL text names SQL_QUEUE off the writers and the runners (another writer or reader).

:func:`refuse_unread_runs` (R1471 2, R1474): a run with no statement, or one read in part, is either tied by a rule
(runs_deferred, runs_queued) or on :data:`REVIEWED` -- by module, function and the call as written, each with why it
writes nothing a reader misses.  Any other one stops the build (:class:`UnreadRunRefused`), as
refuse_nested_nonlocal_stores does: such a run was how the queue's writes went unseen.
"""

from __future__ import annotations

import ast
import dataclasses
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from bamboo.codemap.core.keys import DefKey, SiteKey

logger = logging.getLogger(__name__)

_INSERT = re.compile(r"insert\s+into\s+\S*\bsql_queue\b", re.I)
_SELECT_DATA = re.compile(r"select\s+data\s+from\s+\S*\bsql_queue\b", re.I)
_NAMED = re.compile(r"\bsql_queue\b", re.I)
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)

#: The runs with no statement, or read in part, read and found to write nothing a reader misses (R1471 2, R1474): by
#: module path, the function's qualified name and the call as written (``ast.unparse``) -- so a pin whose lines move
#: keeps them, and a changed call is read again -- with the reason.  The two runs the ties read (the bulk tie's
#: executemany, the queue runner) are not here: their rules say what they run.
REVIEWED: dict[tuple[str, str, str], str] = {
    ("pandaserver/asyncprocess/db_read_handlers.py", "_Batch.answer",
     "self.round_trip(statement.sql, statement.binds)"):
        "the read handler runs the SELECTs compose_statement makes from a query plan: a read, no write",
    ("pandaserver/taskbuffer/db_proxy_mods/job_complex_module.py",
     "JobComplexModule.get_job_statistics_per_site_label_resource", "self.cur.execute(sql_tmp, var_map)"):
        "a loop over four (text, map) pairs whose texts are statistics SELECTs (jobsDefined4, jobsActive4, "
        "JOBS_SHARE_STATS, jobsArchived4): reads, no write",
    ("pandaserver/taskbuffer/db_proxy_mods/task_complex_module.py", "TaskComplexModule._read_unprocessed_inputs",
     "self.cur.execute(sql_read_files_co_jumbo_ignore_ram.format(order_by_policy, num_files_to_read_for_the_chunk - "
     "tmp_num_already_read_files) + comment, var_map)"):
        "read in part: its four texts read are SELECTs of JEDI_Dataset_Contents; the format holes are an ORDER BY "
        "and a row count, not a verb",
    ("pandaserver/taskbuffer/db_proxy_mods/task_complex_module.py", "TaskComplexModule._read_unprocessed_inputs",
     "self.cur.execute(sql_read_files_co_jumbo.format(order_by_policy, num_files_to_read_for_the_chunk - "
     "tmp_num_already_read_files + safety_margin) + comment, var_map)"):
        "read in part, as the call above: SELECTs, the holes an ORDER BY and a row count",
    ("pandaserver/taskbuffer/db_proxy_mods/task_complex_module.py", "TaskComplexModule._read_unprocessed_inputs",
     "self.cur.execute(sql_read_files_co_jumbo_empty_ram.format(order_by_policy, num_files_to_read_for_the_chunk - "
     "tmp_num_already_read_files + safety_margin) + comment, var_map)"):
        "read in part, as the calls above: SELECTs, the holes an ORDER BY and a row count",
}


@dataclass(frozen=True)
class Writer:
    """A queue writer: where, its node, its parameters (``self`` first for a method) and which of them carry the text,
    the binds and the topic."""

    path: str
    node: ast.AST
    params: tuple[str, ...]
    text: str
    binds: str
    topic: str
    method: bool


@dataclass(frozen=True)
class Runner:
    """A queue runner: where, its node, the call that runs a row's text, and the name its topic bind reads."""

    path: str
    node: ast.AST
    call: ast.Call
    topic: str


@dataclass
class Census:
    """What :func:`census` read: the writers and runners, the topics' constant values, each enqueue call's topic and
    run (by site), the calls it opens with why, and each runner's run with its topics."""

    writers: list[Writer] = field(default_factory=list)
    runners: list[Runner] = field(default_factory=list)
    topics: dict[str, str] = field(default_factory=dict)
    queued: dict[SiteKey, str] = field(default_factory=dict)
    runs_at: dict[SiteKey, SiteKey] = field(default_factory=dict)
    opened: dict[SiteKey, str] = field(default_factory=dict)
    runs_queued: dict[SiteKey, tuple[str, ...]] = field(default_factory=dict)
    off_list: list[str] = field(default_factory=list)
    #: design_c2 d2: by the reach-row owner of each function with a tied enqueue call (``<path>::<qualname>``), the
    #: runner's execute it hands a statement to, as objects.close_deferred spells the bulk run's
    #: (``<path>::<qualname>:<line>``) -- what :func:`with_stored_run_by` adds to ``ReachNode.stored_run_by``.
    stored_by: dict[str, set[str]] = field(default_factory=dict)
    #: R1491 1: each call site of a writer the reading did not take as a queued run (``path:line``), whatever else
    #: the census read: :func:`refuse_unread_writer_calls` stops the build on one.
    unread_calls: list[str] = field(default_factory=list)
    #: R1492: each writer whose callers_of is not complete, with its stops: its unknown callers are unread calls.
    callers_incomplete: list[str] = field(default_factory=list)


def _texts(node: ast.AST) -> Iterable[tuple[int, str]]:
    """Every string constant in *node*, an f-string's literal parts included, with its line."""
    for one in ast.walk(node):
        if isinstance(one, ast.Constant) and isinstance(one.value, str):
            yield getattr(one, "lineno", 0), one.value


def _params(func: ast.AST) -> tuple[str, ...]:
    args = func.args  # type: ignore[attr-defined]
    return tuple(one.arg for one in (*args.posonlyargs, *args.args, *args.kwonlyargs))


def _keyed(func: ast.AST) -> dict[str, ast.expr]:
    """The values *func* binds to bind names: a dict display's ``":k": v`` items and ``m[":k"] = v`` stores."""
    found: dict[str, ast.expr] = {}
    for node in ast.walk(func):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=True):
                if isinstance(key, ast.Constant) and isinstance(key.value, str) and key.value.startswith(":"):
                    found.setdefault(key.value, value)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if (isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant)
                    and isinstance(target.slice.value, str) and target.slice.value.startswith(":")):  # fmt: skip
                found.setdefault(target.slice.value, node.value)
    return found


def _name(node: Optional[ast.expr]) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _bare(node: Optional[ast.expr]) -> Optional[str]:
    """A bare name's id; None for anything else -- an attribute (``self.X``, ``mod.X``) is no module constant read."""
    return node.id if isinstance(node, ast.Name) else None


def _bound_in(func: ast.AST, name: str) -> bool:
    """Whether *func* binds *name* anywhere in it, a nested scope's binding included (fail-closed): a parameter, a
    store or del target (for, with, a comprehension, a walrus), an except name, an import, a def or class, a
    ``global`` or ``nonlocal`` (R1490 2)."""
    for node in ast.walk(func):
        args = getattr(node, "args", None)
        if isinstance(node, (*_FUNCTIONS, ast.Lambda)) and isinstance(args, ast.arguments):
            extra = [one for one in (args.vararg, args.kwarg) if one is not None]
            params = [*args.posonlyargs, *args.args, *args.kwonlyargs, *extra]
            if any(one.arg == name for one in params):
                return True
        if node is not func and isinstance(node, (*_FUNCTIONS, ast.ClassDef)) and node.name == name:
            return True
        if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, (ast.Store, ast.Del)):
            return True
        if isinstance(node, ast.ExceptHandler) and node.name == name:
            return True
        if isinstance(node, (ast.Import, ast.ImportFrom)) and any(
            (one.asname or one.name.split(".")[0]) == name for one in node.names
        ):
            return True
        if isinstance(node, (ast.Global, ast.Nonlocal)) and name in node.names:
            return True
    return False


def _module_level(tree: ast.AST) -> Iterable[ast.AST]:
    """The nodes of *tree* outside its functions, classes and lambdas."""
    stack = list(ast.iter_child_nodes(tree))
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, (*_FUNCTIONS, ast.ClassDef, ast.Lambda)):
            stack.extend(ast.iter_child_nodes(node))


def _module_binding(tree: ast.AST, name: str) -> Optional[bool]:
    """How *tree* binds *name* outside its functions and classes: None where it does not; True where every binding is
    a top-level ``NAME = "<str>"`` (one in the module's own body, not under an ``if`` or a ``try``) or ``from <m>
    import NAME`` with no alias; False where any other -- an aliased or star import, a nested or another assignment, a
    loop or with target, a def or class -- may give it another value (R1490 2, R1491 2)."""
    nodes = list(_module_level(tree))
    constant_targets = {
        id(node.targets[0])
        for node in getattr(tree, "body", [])
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
    }  # fmt: skip
    bound = False
    for node in nodes:
        if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, (ast.Store, ast.Del)):
            if id(node) not in constant_targets:
                return False
            bound = True
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for one in node.names:
                if one.name == "*":
                    return False
                if (one.asname or one.name.split(".")[0]) == name:
                    if not (isinstance(node, ast.ImportFrom) and one.name == name and one.asname in (None, name)):
                        return False
                    bound = True
        elif isinstance(node, (*_FUNCTIONS, ast.ClassDef)) and node.name == name:
            return False
    return True if bound else None


def _topic_why(node: Optional[ast.expr], func: ast.AST, tree: Optional[ast.AST], trees: dict[Any, ast.AST],
               constants: dict[str, list[str]], global_names: set[str],
               corpus: dict[str, str]) -> tuple[Optional[str], Optional[str]]:  # fmt: skip
    """``(the topic's value, None)`` where *node*, read in *func* of the module *tree*, is a module constant, by a
    positive list (R1490 2, R1491 3): a bare name *func* does not bind; *tree* binds it, every binding the constant or
    its plain import; no module of the corpus (*trees*; the defining one too) binds it any other way; no ``global``
    store of it in the corpus; one string value over the corpus's top-level constants.  Else ``(None, why)``.
    *corpus* holds, by name, the first module binding it another way ("" for none), read once."""
    name = _bare(node)
    if name is None:
        return None, "the topic is not a bare name"
    if _bound_in(func, name):
        return None, f"the topic's name {name} is bound in the function"
    here = _module_binding(tree, name) if tree is not None else None
    if here is None:
        return None, f"the topic's name {name} is not bound in its module"
    if here is False:
        return None, f"the topic's name {name} has another module-level binding"
    if name not in corpus:
        corpus[name] = next((getattr(module, "path", "?") for module, one in trees.items()
                             if _module_binding(one, name) is False), "")  # fmt: skip
    if corpus[name]:
        return None, f"the topic's name {name} has another module-level binding in {corpus[name]}"
    if name in global_names:
        return None, f"the topic's name {name} has a global store in the corpus"
    values = set(constants.get(name, []))
    if len(values) != 1:
        return None, "the topic is not a module constant the census reads"
    return next(iter(values)), None


def _writer_shape(func: ast.AST) -> Optional[tuple[str, str, str]]:
    """(text, binds, topic) parameter names where *func*'s ``:data`` bind is ``json.dumps((T, B))`` of two of its
    parameters and its ``:topic`` bind a third."""
    params = set(_params(func))
    keyed = _keyed(func)
    data, topic = keyed.get(":data"), keyed.get(":topic")
    if not (isinstance(data, ast.Call) and _name(data.func) == "dumps" and len(data.args) == 1
            and isinstance(data.args[0], ast.Tuple) and len(data.args[0].elts) == 2):  # fmt: skip
        return None
    text, binds = (_name(one) if isinstance(one, ast.Name) else None for one in data.args[0].elts)
    topic_name = topic.id if isinstance(topic, ast.Name) else None
    if text in params and binds in params and topic_name in params:
        return text, binds, topic_name  # type: ignore[return-value]
    return None


def _runner_call(func: ast.AST) -> Optional[ast.Call]:
    """The call that runs a queued row in *func*: ``<cursor>.execute(T [+ ...], B)`` where ``T, B = json.loads(...)``
    binds both names in *func*."""
    unpacked: set[tuple[str, str]] = set()
    for node in ast.walk(func):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Tuple)
                and len(node.targets[0].elts) == 2 and isinstance(node.value, ast.Call)
                and _name(node.value.func) == "loads"):  # fmt: skip
            names = tuple(one.id for one in node.targets[0].elts if isinstance(one, ast.Name))
            if len(names) == 2:
                unpacked.add(names)  # type: ignore[arg-type]
    for node in ast.walk(func):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "execute"
                and len(node.args) >= 2 and isinstance(node.args[1], ast.Name)):  # fmt: skip
            continue
        text = node.args[0]
        while isinstance(text, ast.BinOp):
            text = text.left
        if isinstance(text, ast.Name) and (text.id, node.args[1].id) in unpacked:
            return node
    return None


def find(modules: Iterable[Any]) -> "Found":
    """The writers, the runners, every module-level string constant by name (its values), and each other place an SQL
    text names SQL_QUEUE (``path:line``), over *modules* (``rel_path`` and ``tree``)."""
    writers: list[Writer] = []
    runners: list[Runner] = []
    constants: dict[str, list[str]] = {}
    mentions: list[tuple[str, ast.AST, int]] = []
    for module in modules:
        tree = module.tree
        for node in tree.body:
            if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                    and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)):  # fmt: skip
                constants.setdefault(node.targets[0].id, []).append(node.value.value)
        classes = {id(item) for one in ast.walk(tree) if isinstance(one, ast.ClassDef) for item in one.body}
        for func in ast.walk(tree):
            if not isinstance(func, _FUNCTIONS):
                continue
            texts = list(_texts(func))
            if any(_INSERT.search(text) for _line, text in texts):
                shape = _writer_shape(func)
                if shape is not None:
                    writers.append(Writer(module.rel_path, func, _params(func), *shape, method=id(func) in classes))
                    continue
            if any(_SELECT_DATA.search(text) for _line, text in texts):
                call = _runner_call(func)
                topic = _bare(_keyed(func).get(":topic"))
                if call is not None and topic is not None:
                    runners.append(Runner(module.rel_path, func, call, topic))
                    continue
            for line, text in texts:
                if _NAMED.search(text):
                    mentions.append((module.rel_path, func, line))
    homes: list[ast.AST] = [*(one.node for one in writers), *(one.node for one in runners)]
    owned = {id(one) for one in homes}
    # a mention inside a writer's or a runner's nested function is theirs; any other one stops the queue
    others = sorted({f"{path}:{line}" for path, func, line in mentions if id(func) not in owned
                     and not any(func is not one and _inside(func, one) for one in homes)})  # fmt: skip
    return writers, runners, constants, others


def _inside(inner: ast.AST, outer: ast.AST) -> bool:
    return any(one is inner for one in ast.walk(outer))


def registry(writers: Iterable[Writer]) -> dict[str, tuple[tuple[str, ...], str, str, str, bool]]:
    """What :func:`sqleval.queue_writers` takes: each writer by the name its calls spell."""
    return {getattr(one.node, "name", ""): (one.params, one.text, one.binds, one.topic, one.method) for one in writers}


Found = tuple[list[Writer], list[Runner], dict[str, list[str]], list[str]]


def census(found: Found, runs: Iterable[tuple[Any, Any, Any]], index: Any, callers_of: Callable[[DefKey], Any],
           span_of: Callable[[Any, ast.AST], Any]) -> Census:  # fmt: skip
    """The tie: each enqueue call (a :class:`sqleval.QueuedCall` among *runs*, ``(function, call, module)``) to its
    topic and its topic's runner's run, or opened with why (the module docstring's stops)."""
    from bamboo.codemap.panda.sqleval import QueuedCall

    writers, runners, constants, others = found
    out = Census(writers=list(writers), runners=list(runners))
    modules = {getattr(module, "path", None): module for module in index.trees}
    global_names = {name for tree in index.trees.values() for node in ast.walk(tree) if isinstance(node, ast.Global)
                    for name in node.names}  # fmt: skip
    corpus: dict[str, str] = {}
    for runner in runners:
        value, _why = _topic_why(ast.Name(id=runner.topic, ctx=ast.Load()), runner.node,
                                 index.trees.get(modules.get(runner.path)), index.trees, constants, global_names,
                                 corpus)  # fmt: skip
        if value is not None:
            out.topics[runner.topic] = value
    by_topic: dict[str, list[Runner]] = {}
    for runner in runners:
        if runner.topic in out.topics:
            by_topic.setdefault(out.topics[runner.topic], []).append(runner)
    run_sites: dict[str, SiteKey] = {}
    run_owners: dict[str, str] = {}
    for topic, held in by_topic.items():
        if len(held) == 1:
            module = modules.get(held[0].path)
            if module is not None:
                run_sites[topic] = SiteKey(span_of(module, held[0].call), "call")
                record = index.record_of(held[0].node)
                if record is not None:
                    run_owners[topic] = f"{_owner(record.key)}:{held[0].call.lineno}"
    writer_keys: dict[str, DefKey] = {}
    callers: dict[str, Any] = {}
    for writer in writers:
        record = index.record_of(writer.node)
        if record is not None:
            writer_keys[writer.node.name] = record.key  # type: ignore[attr-defined]
            callers[writer.node.name] = callers_of(record.key)  # type: ignore[attr-defined]
    # every call site of a writer is read as a queued run, or every enqueue call of it opens (R1490 1): a call the
    # reading did not take (spread arguments, an alias, getattr, a partial, an argument missing) runs the writer too
    runs = list(runs)
    read_sites = {SiteKey(span_of(module, call), "call") for _func, call, module in runs
                  if isinstance(call, QueuedCall)}  # fmt: skip
    unread = {name: [f"{one.site.site.span.module.path}:{one.site.site.span.line}" for one in held.calls
                     if one.site.site not in read_sites]
              for name, held in callers.items()}  # fmt: skip
    out.unread_calls = sorted({one for sites in unread.values() for one in sites})
    out.callers_incomplete = sorted(f"{name}'s callers are not every one: {', '.join(list(held.stops)[:3]) or '?'}"
                                    for name, held in callers.items() if not held.complete)  # fmt: skip
    for func, call, module in runs:
        if not isinstance(call, QueuedCall):
            continue
        site = SiteKey(span_of(module, call), "call")
        name = _name(call.place.func) if call.place is not None else None
        value, topic_why = _topic_why(call.topic, func, index.trees.get(module), index.trees, constants, global_names,
                                      corpus)  # fmt: skip
        why = _why_open(call, name, value, topic_why, writer_keys, callers, unread, run_sites, others, site)
        if why is not None or value is None:
            out.opened[site] = why or "the topic is not read"
            continue
        topic = value
        out.queued[site] = topic
        out.runs_at[site] = run_sites[topic]
        out.runs_queued[run_sites[topic]] = tuple(sorted({*out.runs_queued.get(run_sites[topic], ()), topic}))
        record = index.record_of(func)
        if record is not None and topic in run_owners:
            out.stored_by.setdefault(_owner(record.key), set()).add(run_owners[topic])
    return out


def _owner(key: DefKey) -> str:
    """A function's reach-row owner, as objects spells it: ``<module path>::<qualified name>``."""
    return f"{key.module.path}::{key.qualname}"


def _why_open(call: Any, name: Optional[str], topic: Optional[str], topic_why: Optional[str],
              writer_keys: dict[str, DefKey], callers: dict[str, Any], unread: dict[str, list[str]],
              run_sites: dict[str, SiteKey], others: list[str], site: SiteKey) -> Optional[str]:  # fmt: skip
    """Why the enqueue *call* is opened (the module docstring's stops), or None where it is tied."""
    if others:
        return f"another SQL text names SQL_QUEUE: {', '.join(others[:5])}"
    if name is None or name not in writer_keys:
        return "the call's writer has no record"
    held = callers[name]
    if not held.complete:
        return f"the writer's callers are not every one: {', '.join(held.stops[:3])}"
    if unread.get(name):
        return f"a call of the writer is not read as a queued run: {', '.join(unread[name][:3])}"
    if topic is None:
        return topic_why or "the topic is not read"
    if topic not in run_sites:
        return f"topic {topic!r} has no runner, or more than one"
    caller = next((one for one in held.calls if one.site.site == site), None)
    if caller is None:
        return "the call's site does not reach the writer"
    key = writer_keys[name]
    outcomes = caller.site.outcomes
    if any(outcome.open for outcome in outcomes) or any(
        target.def_ != key for outcome in outcomes for target in outcome.targets
    ):
        return "the call may reach more than the writer"
    return None


def with_queued(statements: list[Any], found: Census) -> list[Any]:
    """*statements* with each one at an enqueue call marked ``queued`` (its topic), tied or opened (as (c1)'s
    ``deferred`` marks every put)."""
    out = []
    for one in statements:
        topic = found.queued.get(one.key.site)
        if topic is None and one.key.site in found.opened:
            topic = "?"
        out.append(dataclasses.replace(one, queued=topic) if topic is not None else one)
    return out


def with_runs_queued(runs: Iterable[Any], found: Census) -> int:
    """Each runner's run gets the topics it runs (``runs_queued``); the count."""
    count = 0
    for one in runs:
        topics = found.runs_queued.get(one.site)
        if topics:
            one.runs_queued = topics
            count += 1
    return count


def with_stored_run_by(rows: Iterable[Any], found: Census) -> int:
    """Each reach row of a function with a tied enqueue call gets the runner's execute in ``stored_run_by``, as
    objects.close_deferred gives a putter the bulk run's, so a save of what it queues names its run (RowSave.run_by,
    read by the querier's P87a / P37b; design_c2 d2); the count of rows."""
    count = 0
    for row in rows:
        held = found.stored_by.get(row.owner)
        if held:
            row.stored_run_by = sorted({*row.stored_run_by, *held})
            count += 1
    return count


def with_runs_at(writes: list[Any], found: Census) -> list[Any]:
    """*writes* with each SQL Write at a tied enqueue call given its run (``runs_at``), and, for each call the census
    opens, an open SQL Write with no table there (it opens every table: R767), one per statement its Writes name."""
    out = []
    opened: dict[tuple[SiteKey, Any], Any] = {}
    for one in writes:
        site = one.site if isinstance(one.site, SiteKey) else None
        if site is not None and one.statement is not None and site in found.runs_at:
            one = dataclasses.replace(one, runs_at=found.runs_at[site])
        out.append(one)
        if site is not None and one.statement is not None and site in found.opened:
            opened.setdefault((site, one.statement), one)
    from bamboo.codemap.panda.writes import WriteValue

    for (_site, _statement), one in opened.items():
        out.append(dataclasses.replace(one, columns=(), table=None, role="open", value=WriteValue("runtime"),
                                       co_writes=(), if_changed=False))  # fmt: skip
    return out


class UnreadRunRefused(RuntimeError):
    """A run with no statement, or one read in part, that no tie reads and :data:`REVIEWED` does not list."""

    def __init__(self, sites: list[str]) -> None:
        self.sites = sites
        super().__init__(
            "a run with no statement, or a partly read run, not on the reviewed list: read it, then list it or give "
            "it a rule (panda.sqlqueue.REVIEWED): " + "; ".join(sites)
        )


class LaterRegionFetchRefused(RuntimeError):
    """A fetch inside the region of a statement stored to run later (a put or a queued call)."""

    def __init__(self, sites: list[str]) -> None:
        self.sites = sites
        super().__init__(
            "a fetch inside the region of a statement stored to run later: the readers placing a fetch by its run's "
            "region (fills, objects) would give it the stored statement, and the run before it would lose it; read "
            "it, then give it a rule (panda.sqlqueue.refuse_fetch_in_later_regions): " + "; ".join(sites)
        )


def refuse_fetch_in_later_regions(run_list: Iterable[tuple[Any, Any, Any]]) -> int:
    """Raise :class:`LaterRegionFetchRefused` for each fetch call (callfacts.FETCHES) inside the region
    (:func:`sql.regions`) of a run stored to run later (:attr:`sql.Execution.later`), in each function of *run_list*
    holding one; else how many such functions were read, for the build's log (design_c2 d2, R1488 1).  A later run
    gets no tail (:func:`sql.tail_of` lays the runs that run here).

    sql.regions lays every run, a later one too, since a region also says whose binds a line is.  But a later run
    fetches nothing where it is stored: a fetch there reads the rows of the run before it.  fills and objects give a
    fetch to the run whose region holds it, so such a fetch would be read as the stored statement's rows -- a wrong
    closed answer.  None is on s / j; a pin that has one stops here, as refuse_unread_runs does, until a rule reads
    it."""
    from bamboo.codemap.core import callfacts
    from bamboo.codemap.core.calls import own_nodes
    from bamboo.codemap.panda import sql
    from bamboo.codemap.panda.sqleval import DeferredCall, QueuedCall

    holders: dict[int, tuple[Any, Any]] = {}
    for func, call, module in run_list:
        if isinstance(call, (DeferredCall, QueuedCall)):
            holders.setdefault(id(func), (func, module))
    refused: list[str] = []
    for func, module in holders.values():
        runs = sql.executions(func)
        laid = sql.regions(func, runs)
        fetches = sorted({
            node.lineno for node in own_nodes(func)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr in callfacts.FETCHES
        })  # fmt: skip
        for run in runs:
            if not run.later:
                continue
            span = laid.get(run.call.lineno)
            hits = [line for line in fetches if span is not None and span[0] <= line <= span[1]]
            if hits:
                refused.append(f"{getattr(module, 'path', '?')}:{run.call.lineno} {getattr(func, 'name', '?')} "
                               f"(fetch at {', '.join(map(str, hits))})")  # fmt: skip
    if refused:
        raise LaterRegionFetchRefused(refused)
    return len(holders)


class UnreadWriterCallRefused(RuntimeError):
    """A call of a queue writer the reading did not take as a queued run."""

    def __init__(self, sites: list[str]) -> None:
        self.sites = sites
        super().__init__(
            "a call of a queue writer not read as a queued run (spread arguments, an alias, getattr, a partial, a text "
            "or binds argument not given): its statement would be written unseen; read it, then give it a rule "
            "(panda.sqlqueue.refuse_unread_writer_calls): " + "; ".join(sites)
        )


def refuse_unread_writer_calls(found: Census) -> None:
    """Raise :class:`UnreadWriterCallRefused` where any call site of a writer (callers_of) was not read as a queued
    run (R1491 1).  The census opens the writer's other enqueue calls too, but a statement handed over by such a call
    is in no record at all: with no runner, or no other call to carry the opening, nothing would show it.  None on
    s / j.  Where a writer's callers_of is not complete, its unknown callers are such calls too (R1492): the build
    stops, naming the stops."""
    if found.unread_calls or found.callers_incomplete:
        raise UnreadWriterCallRefused([*found.unread_calls, *found.callers_incomplete])


def refuse_unread_runs(runs: Iterable[Any], run_list: Iterable[tuple[Any, Any, Any]], index: Any,
                       span_of: Callable[[Any, ast.AST], Any]) -> list[str]:  # fmt: skip
    """Raise :class:`UnreadRunRefused` for every run (statement_runs) with no statement, or ``rendered incomplete``,
    that neither tie reads (no ``runs_deferred``, no ``runs_queued``) and :data:`REVIEWED` does not list; else the
    reviewed ones seen (``path:line function``), for the build's log."""
    where: dict[SiteKey, tuple[str, str, str]] = {}
    for func, call, module in run_list:
        record = index.record_of(func)
        qualname = getattr(getattr(record, "key", None), "qualname", "") if record is not None else ""
        where[SiteKey(span_of(module, call), "call")] = (getattr(module, "path", ""), qualname, ast.unparse(call))
    refused: list[str] = []
    seen: list[str] = []
    for run in runs:
        if run.statements and run.source != "rendered incomplete":
            continue
        if getattr(run, "runs_deferred", ()) or getattr(run, "runs_queued", ()):
            continue
        path, qualname, text = where.get(run.site, ("", "", ""))
        label = f"{run.site.span.module.path}:{run.site.span.line} {qualname or '?'}"
        if (path, qualname, text) in REVIEWED:
            seen.append(label)
            continue
        refused.append(f"{label} ({'no statement' if not run.statements else 'read in part'}: {text[:120]})")
    if refused:
        raise UnreadRunRefused(refused)
    return seen
