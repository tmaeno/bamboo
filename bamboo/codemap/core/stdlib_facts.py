"""What Python's builtins run, for the call sites that name them (design p216 5.2.1; spec v0.10 2.1.1).

A call of a builtin name no scope binds runs no corpus code, runs a dunder of an argument's class, reads or writes an
attribute, runs a callable it is handed, or runs anything (``eval``).  Each builtin is in one row, and each row is one
named rule of :mod:`bamboo.codemap.core.closing`.
"""

from __future__ import annotations

import builtins

#: Builtins that run no corpus code (premise ``python:builtin-runs-no-corpus-code``).  Exception classes are found
#: by :func:`row` itself; ``type`` only with one argument (three build a class).  ``classmethod``, ``property`` and
#: ``staticmethod`` only wrap the function they are handed (tmaeno, 2026-12-06, as decorators).  ``hex``, ``input``
#: and ``open`` run a dunder of their argument, so they are rows of :data:`DUNDERS_RUN` (R1336 B, probed on the build
#: venv by ``tests/test_codemap_stdlib_rows.py``).
RUNS_NO_CORPUS_CODE = frozenset(
    {"type", "id", "super", "callable", "globals", "locals", "classmethod", "property", "staticmethod"}
)  # fmt: skip

#: Builtins that may run a dunder of an argument's class (``len`` -> ``__len__``): checked per site with mypy's types
#: (step 6a; :data:`DUNDERS_RUN`).
RUNS_A_DUNDER = frozenset(
    {"len", "str", "print", "repr", "format", "bool", "hash", "iter", "next", "list", "tuple", "set", "dict",
     "enumerate", "zip", "any", "all", "sum", "min", "max", "sorted", "int", "float", "range", "round", "abs",
     "divmod", "vars", "isinstance", "hex", "input", "open"}
)  # fmt: skip

#: Builtins that read or write an attribute by a name: as attribute access (the ``getattr`` kind, step 6).
ATTRIBUTE_ACCESS = frozenset({"getattr", "hasattr", "setattr", "delattr"})

_ITERATED = ("__iter__", "__getitem__")
_STR = ("__str__", "__repr__")
#: What each builtin of :data:`RUNS_A_DUNDER`, :data:`ATTRIBUTE_ACCESS` and :data:`RUNS_WHAT_IT_IS_HANDED` runs: ``(the
#: dunders it looks up on an argument's class, the first its class binds running; those it runs on the elements it
#: iterates, the first an element's class binds running)``.  Elements: a set's or a dict's keys are hashed
#: (``__hash__``; a class defining ``__eq__`` and not ``__hash__`` is unhashable, and ``__eq__`` runs only between
#: hashed keys), ``any`` / ``all`` test each one's truth, ``sum`` adds them, ``sorted`` / ``min`` / ``max`` order them.
#: The element's class is not read at the call (mypy's type arguments: step 6b): where the corpus defines such a
#: dunder, the call is open (tmaeno 2026-12-07, the auditor's clause).
DUNDERS_RUN: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "len": (("__len__",), ()),
    "str": (_STR, ()),
    "print": (_STR, ()),
    "format": (("__format__", *_STR), ()),
    "repr": (("__repr__",), ()),
    "bool": (("__bool__", "__len__"), ()),
    "hash": (("__hash__",), ()),
    "iter": (_ITERATED, ()),
    "next": (("__next__",), ()),
    "list": (_ITERATED, ()),
    "tuple": (_ITERATED, ()),
    "set": (_ITERATED, ("__hash__",)),
    "dict": (("keys", *_ITERATED), ("__hash__",)),
    "enumerate": (_ITERATED, ()),
    "zip": (_ITERATED, ()),
    "any": (_ITERATED, ("__bool__", "__len__")),
    "all": (_ITERATED, ("__bool__", "__len__")),
    "sum": (_ITERATED, ("__add__", "__radd__")),
    "min": (_ITERATED, ("__lt__", "__gt__")),
    "max": (_ITERATED, ("__lt__", "__gt__")),
    "sorted": (_ITERATED, ("__lt__", "__gt__")),
    "int": (("__int__", "__index__", "__trunc__"), ()),
    "float": (("__float__", "__index__"), ()),
    "range": (("__index__",), ()),
    "round": (("__round__",), ()),
    "abs": (("__abs__",), ()),
    "divmod": (("__divmod__", "__rdivmod__"), ()),
    "vars": ((), ()),
    "isinstance": (("__instancecheck__",), ()),
    "getattr": (("__getattribute__", "__getattr__"), ()),
    "hasattr": (("__getattribute__", "__getattr__"), ()),
    "setattr": (("__setattr__",), ()),
    "delattr": (("__delattr__",), ()),
    "map": (_ITERATED, ()),
    "filter": (_ITERATED, ()),
    "hex": (("__index__",), ()),
    "input": (_STR, ()),
    "open": (("__index__", "__fspath__"), ()),
}
#: The further lookups a builtin of :data:`DUNDERS_RUN` makes on the same argument's class, each a chain of its own
#: (the first its class binds running) beside the row's own: ``list`` / ``tuple`` / ``sorted`` ask a length hint
#: (``__len__``, else ``__length_hint__``) as well as iterating; ``dict(m)`` reads ``m[k]`` for each key ``m.keys()``
#: gives (``__getitem__``; listed whether or not the class binds ``keys``, a may).  Probed on the build venv with one
#: planted class per name and with every name at once (``tests/test_codemap_stdlib_rows.py``).
ALSO_RUN: dict[str, tuple[tuple[str, ...], ...]] = {
    "list": (("__len__", "__length_hint__"),),
    "tuple": (("__len__", "__length_hint__"),),
    "sorted": (("__len__", "__length_hint__"),),
    "dict": (("__getitem__",),),
}
#: What a builtin runs on the value of one keyword argument, as chains on its class: ``print(..., file=w)`` writes
#: through ``w.write`` and flushes through ``w.flush`` (only under ``flush=True``; listed always, a may).  A ``**``
#: spread may hold the keyword, so it reads as an argument of no known class.
KEYWORD_RUNS: dict[tuple[str, str], tuple[tuple[str, ...], ...]] = {
    ("print", "file"): (("write",), ("flush",)),
}
#: Builtins that, given two or more positional arguments, compare them rather than iterate the one: the dunders run on
#: each argument's class (:data:`COMPARED`).
COMPARING_SEVERAL = frozenset({"max", "min"})
COMPARED: tuple[tuple[str, ...], tuple[str, ...]] = (("__lt__", "__gt__"), ())
#: How many of a builtin's positional arguments its dunders run on, where not all: an attribute builtin's object only
#: (``getattr(o, name, default)``), ``isinstance``'s class (its metaclass's ``__instancecheck__``).
DUNDER_ARGUMENTS: dict[str, int] = {"getattr": 1, "hasattr": 1, "setattr": 1, "delattr": 1}

#: Builtins that run a callable they are handed: the value's ``handed`` site holds the callable; the call itself
#: iterates its argument, so it is read as :data:`RUNS_A_DUNDER`'s.
RUNS_WHAT_IT_IS_HANDED = frozenset({"map", "filter"})

#: The calls of a library's wrapper that run the corpus function it wraps, by the callee mypy names: functools'
#: ``lru_cache`` and ``cache`` call the wrapped function on a miss (rule ``python:functools-cache-runs-the-wrapped``;
#: tmaeno 2026-12-07 Q3b, a library fact counted apart from ``python:runs-what-it-was-built-with``).
RUNS_THE_WRAPPED = frozenset({"functools._lru_cache_wrapper.__call__"})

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

#: ``module.name`` or ``module.Class.method`` of a callee outside the corpus, as mypy names it (the defining module:
#: ``multiprocessing.Process`` is ``multiprocessing.context.Process``; a method by the receiver's class) -> the mode it
#: runs what it is handed in (step 6a re-keyed them; ``tests/test_codemap_stdlib_keys.py`` checks each against mypy).
HANDED_MODES: dict[str, str] = {
    **dict.fromkeys(
        ("threading.Thread", "threading.Timer", "concurrent.futures.thread.ThreadPoolExecutor.submit",
         "concurrent.futures.thread.ThreadPoolExecutor.map"),
        THREAD,
    ),
    **dict.fromkeys(
        ("multiprocessing.context.Process", "multiprocessing.pool.Pool.apply", "multiprocessing.pool.Pool.apply_async",
         "multiprocessing.pool.Pool.map", "multiprocessing.pool.Pool.map_async", "multiprocessing.pool.Pool.imap",
         "multiprocessing.pool.Pool.imap_unordered", "multiprocessing.pool.Pool.starmap",
         "multiprocessing.pool.Pool.starmap_async", "concurrent.futures.process.ProcessPoolExecutor.submit",
         "concurrent.futures.process.ProcessPoolExecutor.map"),
        PROCESS,
    ),
    **dict.fromkeys(("builtins.map", "builtins.filter", "functools.reduce", "re.sub"), INLINE),
    **dict.fromkeys(
        ("signal.signal", "atexit.register", "collections.defaultdict", "weakref.ReferenceType",
         "logging.Logger.addHandler"),
        CALLBACK,
    ),
}  # fmt: skip

#: Callees that run what they are handed under one keyword only: ``sorted(xs, key=f)``, ``json.dumps(o, cls=E)``,
#: ``open(path, opener=f)`` (``f(path, flags)`` before the file opens).
HANDED_BY_KEYWORD: dict[tuple[str, str], str] = {
    ("builtins.sorted", "key"): INLINE,
    ("builtins.min", "key"): INLINE,
    ("builtins.max", "key"): INLINE,
    ("builtins.list.sort", "key"): INLINE,
    ("json.dumps", "cls"): INLINE,
    ("json.dump", "cls"): INLINE,
    ("builtins.open", "opener"): INLINE,
}

#: The library's calls that keep a function they are handed and run it where no call is written: a signal's handler and
#: a trace between any two statements, an exit's at the process's end, a weak reference's at a collection, a factory at
#: a subscript, a property's at a load, ``map``'s wherever its iterator is read -> the positions the functions stand
#: at, and the keywords.  Keyed as an import leads to it (``ClassBases.outside``), not by mypy's name; a name with no
#: dot is a method's, whatever its object.  ``iter`` keeps one only beside a sentinel.
#: Not here: what runs its function on a thread or in a process of its own, by a call that starts it.
KEPT_TO_RUN: dict[str, tuple[tuple[int, ...], tuple[str, ...]]] = {
    **dict.fromkeys(("atexit.register", "sys.settrace", "sys.setprofile", "gc.callbacks.append",
                     "collections.defaultdict", "builtins.map", "builtins.filter", "builtins.iter",
                     "itertools.takewhile", "itertools.dropwhile", "itertools.filterfalse", "itertools.starmap"),
                    ((0,), ())),
    **dict.fromkeys(("threading.settrace", "threading.setprofile", "functools.cached_property"), ((0,), ("func",))),
    **dict.fromkeys(("weakref.ref", "weakref.proxy", "weakref.finalize"), ((1,), ())),
    **dict.fromkeys(("weakref.WeakMethod", "add_signal_handler"), ((1,), ("callback",))),
    "signal.signal": ((1,), ("handler",)),
    "sys.addaudithook": ((0,), ("hook",)),
    "itertools.accumulate": ((1,), ("func",)),
    "itertools.groupby": ((1,), ("key",)),
    "os.register_at_fork": ((), ("before", "after_in_child", "after_in_parent")),
    "builtins.property": ((0, 1, 2), ("fget", "fset", "fdel")),
}  # fmt: skip
#: The names a function is stored to that Python then runs at an exception no code catches.
HOOKS = frozenset({"sys.excepthook", "sys.unraisablehook", "threading.excepthook"})


def handed_mode(callee: str, keyword: str | None) -> str | None:
    """The mode the outside callee *callee* (``module.name``) runs a value handed to it under *keyword* (``None``
    positionally) in; ``None`` where the table does not say."""
    if keyword is not None and (callee, keyword) in HANDED_BY_KEYWORD:
        return HANDED_BY_KEYWORD[(callee, keyword)]
    return HANDED_MODES.get(callee)
