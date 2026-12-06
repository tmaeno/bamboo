"""What Python's builtins run, for the call sites that name them (design p216 5.2.1; spec v0.10 2.1.1).

A call of a builtin name no scope binds runs no corpus code, runs a dunder of an argument's class, reads or writes an
attribute, runs a callable it is handed, or runs anything (``eval``).  Each builtin is in one row, and each row is one
named rule of :mod:`bamboo.codemap.core.closing`.
"""

from __future__ import annotations

import builtins

#: Builtins that run no corpus code (premise ``python:builtin-runs-no-corpus-code``).  Exception classes are found
#: by :func:`row` itself; ``type`` only with one argument (three build a class).  ``classmethod``, ``property`` and
#: ``staticmethod`` only wrap the function they are handed (tmaeno, 2026-12-06, as decorators).
RUNS_NO_CORPUS_CODE = frozenset(
    {"type", "open", "id", "super", "callable", "hex", "input", "globals", "locals", "classmethod", "property",
     "staticmethod"}
)  # fmt: skip

#: Builtins that may run a dunder of an argument's class (``len`` -> ``__len__``): checked per site with mypy's types
#: from step 6; until then closed by the provisional assumption ``builtin_dunder_unchecked`` (tmaeno, 2026-12-06).
RUNS_A_DUNDER = frozenset(
    {"len", "str", "print", "repr", "format", "bool", "hash", "iter", "next", "list", "tuple", "set", "dict",
     "enumerate", "zip", "any", "all", "sum", "min", "max", "sorted", "int", "float", "range", "round", "abs",
     "divmod", "vars", "isinstance"}
)  # fmt: skip

#: Builtins that read or write an attribute by a name: as attribute access (the ``getattr`` kind, step 6).
ATTRIBUTE_ACCESS = frozenset({"getattr", "hasattr", "setattr", "delattr"})

#: Builtins that run a callable they are handed: the value's ``handed`` site holds the callable; the call itself
#: iterates its argument, so it is read as :data:`RUNS_A_DUNDER`'s.
RUNS_WHAT_IT_IS_HANDED = frozenset({"map", "filter"})

#: Builtins that may run anything: open, ``dynamic``.
RUNS_ANYTHING = frozenset({"eval", "exec", "__import__"})

#: The property's own methods a decorator may name: ``@x.setter`` wraps the setter, as ``property`` does.
PROPERTY_ACCESSORS = frozenset({"setter", "getter", "deleter"})

NO_CORPUS_CODE, A_DUNDER, ANYTHING, UNLISTED = "no-corpus-code", "a-dunder", "anything", "unlisted"


def _is_exception(name: str) -> bool:
    found = getattr(builtins, name, None)
    return isinstance(found, type) and issubclass(found, BaseException)


def row(name: str, arguments: int) -> str:
    """Which row the builtin *name*, called with *arguments* positional arguments, is in: :data:`NO_CORPUS_CODE`,
    :data:`A_DUNDER`, :data:`ANYTHING` or :data:`UNLISTED`."""
    if name in RUNS_ANYTHING:
        return ANYTHING
    if _is_exception(name) or (name in RUNS_NO_CORPUS_CODE and (name != "type" or arguments == 1)):
        return NO_CORPUS_CODE
    if name in RUNS_A_DUNDER or name in ATTRIBUTE_ACCESS or name in RUNS_WHAT_IT_IS_HANDED:
        return A_DUNDER
    return UNLISTED


# --- how a callee outside the corpus runs a callable it is handed (design 5.5; PY-CONC) ----------------------------

THREAD, PROCESS, INLINE, CALLBACK = "thread", "process", "inline", "callback"

#: ``module.name`` or ``module.Class.method`` of a callee outside the corpus -> the mode it runs what it is handed in.
HANDED_MODES: dict[str, str] = {
    **dict.fromkeys(
        ("threading.Thread", "threading.Timer", "concurrent.futures.ThreadPoolExecutor.submit",
         "concurrent.futures.ThreadPoolExecutor.map"),
        THREAD,
    ),
    **dict.fromkeys(
        ("multiprocessing.Process", "multiprocessing.pool.Pool.apply", "multiprocessing.pool.Pool.apply_async",
         "multiprocessing.pool.Pool.map", "multiprocessing.pool.Pool.map_async", "multiprocessing.pool.Pool.imap",
         "multiprocessing.pool.Pool.imap_unordered", "multiprocessing.pool.Pool.starmap",
         "multiprocessing.pool.Pool.starmap_async", "concurrent.futures.ProcessPoolExecutor.submit",
         "concurrent.futures.ProcessPoolExecutor.map"),
        PROCESS,
    ),
    **dict.fromkeys(("builtins.map", "builtins.filter", "functools.reduce", "re.sub"), INLINE),
    **dict.fromkeys(
        ("signal.signal", "atexit.register", "collections.defaultdict", "weakref.ref", "logging.Logger.addHandler"),
        CALLBACK,
    ),
}  # fmt: skip

#: Callees that run what they are handed under one keyword only: ``sorted(xs, key=f)``, ``json.dumps(o, cls=E)``.
HANDED_BY_KEYWORD: dict[tuple[str, str], str] = {
    ("builtins.sorted", "key"): INLINE,
    ("builtins.min", "key"): INLINE,
    ("builtins.max", "key"): INLINE,
    ("builtins.list.sort", "key"): INLINE,
    ("json.dumps", "cls"): INLINE,
    ("json.dump", "cls"): INLINE,
}


def handed_mode(callee: str, keyword: str | None) -> str | None:
    """The mode the outside callee *callee* (``module.name``) runs a value handed to it under *keyword* (``None``
    positionally) in; ``None`` where the table does not say."""
    if keyword is not None and (callee, keyword) in HANDED_BY_KEYWORD:
        return HANDED_BY_KEYWORD[(callee, keyword)]
    return HANDED_MODES.get(callee)
