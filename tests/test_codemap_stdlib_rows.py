"""What each builtin row of :mod:`bamboo.codemap.core.stdlib_facts` says it runs, against what the build venv's Python
runs (R1336 B): each builtin is called with a planted class and the methods it calls are recorded.

A row is a chain per lookup (the first name an argument's class binds runs): the row's own and each of ``ALSO_RUN``'s.
The model may say more than runs (``iter(x)`` with only ``__getitem__`` runs it later, as it iterates); it must never
say less, so each test asserts what runs is within the model, for one planted name at a time, for the row's names
together, for every probed name together and for every probed name but one.  A venv change re-runs these.
"""

from __future__ import annotations

import io
import os
import signal
from typing import Callable, Iterable

import pytest

from bamboo.codemap.core import stdlib_facts as S

#: The names the planted classes are built from: every name a row lists, and the lookups CPython makes besides.
_POOL = ("__iter__", "__getitem__", "__len__", "__length_hint__", "keys", "__index__", "__fspath__", "__str__",
         "__repr__", "__format__", "__bool__", "__hash__", "__int__", "__float__", "__trunc__", "__round__",
         "__abs__", "__divmod__", "__rdivmod__", "write", "flush")  # fmt: skip
_RETURNS = {"__index__": 0, "__fspath__": os.devnull, "__str__": "s", "__repr__": "r", "__format__": "f", "__len__": 1,
            "__length_hint__": 1, "__bool__": True, "__hash__": 1, "__int__": 1, "__float__": 1.0, "__trunc__": 1,
            "__round__": 1, "__abs__": 1, "__divmod__": (1, 0), "__rdivmod__": (1, 0), "keys": ["k"]}  # fmt: skip


def _timeout(*_args: object) -> None:
    raise TimeoutError


def _ran(use: Callable[[object], object], names: Iterable[str]) -> set[str]:
    """The planted methods *use* calls on an instance of a class defining *names*."""
    called: list[str] = []

    def make(name: str) -> Callable[..., object]:
        def method(self: object, *args: object, **kwargs: object) -> object:
            called.append(name)
            if name == "__iter__":
                return iter([1])
            if name == "__getitem__":
                if called.count("__getitem__") > 2:
                    raise IndexError
                return 1
            return _RETURNS.get(name)

        return method

    planted = type("Planted", (), {name: make(name) for name in names})
    previous = signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(2)
    try:
        use(planted())
    except Exception:  # noqa: BLE001 -- a planted method returns a stand-in; what matters is what was called
        pass
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    return set(called)


#: open's descriptor path is probed with closefd=False, so the descriptor 0 the planted __index__ gives stays open.
_USES: dict[str, Callable[..., object]] = {
    "hex": hex, "input": input, "open": lambda x: open(x, closefd=False).close(),
    "len": len, "str": str, "print": lambda x: print(x, file=io.StringIO()), "format": format, "repr": repr,
    "bool": bool, "hash": hash, "iter": iter, "list": list, "tuple": tuple, "set": set, "dict": dict,
    "enumerate": lambda x: list(enumerate(x)), "zip": lambda x: list(zip(x)), "any": any, "all": all, "sum": sum,
    "min": min, "max": max, "sorted": sorted, "int": int, "float": float, "range": range, "round": round, "abs": abs,
    "divmod": lambda x: divmod(x, 1), "map": lambda x: list(map(str, x)), "filter": lambda x: list(filter(None, x)),
}  # fmt: skip


def _chains(name: str) -> list[tuple[str, ...]]:
    own, _elements = S.DUNDERS_RUN[name]
    return [tuple(own), *S.ALSO_RUN.get(name, ())]


def _model(chains: list[tuple[str, ...]], defined: set[str]) -> set[str]:
    return {next(one for one in chain if one in defined) for chain in chains if any(one in defined for one in chain)}


@pytest.mark.parametrize("name", sorted(_USES))
def test_a_row_says_every_lookup_the_builtin_makes_on_its_argument(name, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO("x\n" * 200))
    chains = _chains(name)
    listed = {one for chain in chains for one in chain}
    trials = [{one} for one in _POOL] + [listed, set(_POOL)] + [set(_POOL) - {one} for one in _POOL]
    trials += [listed - {chain[0]} for chain in chains if len(chain) > 1]
    short = []
    for defined in trials:
        ran = _ran(_USES[name], defined)
        if ran - _model(chains, defined):
            short.append((sorted(defined), sorted(ran)))
    assert short == [], f"{name}: runs more than its row says"


def test_every_row_s_builtin_is_probed():
    """A row added to the tables gets a use here, or this fails."""
    probed = set(_USES) | {"getattr", "hasattr", "setattr", "delattr", "vars", "isinstance", "next"}
    assert set(S.DUNDERS_RUN) - probed == set()


def test_the_builtins_that_run_no_corpus_code_run_none_of_the_probed_names(monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    uses = {"type": type, "id": id, "callable": callable, "classmethod": classmethod, "property": property,
            "staticmethod": staticmethod, "super": lambda x: super(type(x), x)}  # fmt: skip
    assert set(uses) | {"globals", "locals"} == set(S.RUNS_NO_CORPUS_CODE)
    assert {name: _ran(use, _POOL) for name, use in uses.items() if _ran(use, _POOL)} == {}


def test_print_s_file_keyword_runs_its_write_and_flush():
    ran = _ran(lambda w: print("a", file=w, flush=True), _POOL)
    assert ran == {"write", "flush"}
    assert ran <= {one for chain in S.KEYWORD_RUNS[("print", "file")] for one in chain}
    assert _ran(lambda w: print("a", file=w), _POOL) == {"write"}  # flush only under flush=True: listed, a may


def test_open_s_opener_runs_what_it_is_handed():
    handed: list[object] = []

    def opener(path: str, flags: int) -> int:
        handed.append(path)
        return os.open(path, flags)

    open(os.devnull, opener=opener).close()
    assert handed == [os.devnull]
    assert S.handed_mode("builtins.open", "opener") == S.INLINE


#: Rows whose element names are short of what the venv runs, carried as a finding for the auditor (map -> auditor,
#: with the row fix's blobs): fixing them opens every such call with an argument under the 12-07 clause (the corpus
#: defines ``__eq__``, ``__iter__``, ``__getitem__``, ``__len__`` and ``__repr__``), so they move records and are an
#: item of their own.  Strict: a fix turns them into failures to remove.
_ELEMENTS_SHORT = {
    "set": lambda xs: set(xs),  # equal hashes compare: __eq__
    "dict": lambda xs: dict(xs),  # each element is read as a pair: __iter__ / __getitem__ / __len__
    "filter": lambda xs: list(filter(None, xs)),  # no function: each element's truth
    "str": lambda xs: str(xs),  # a list's str shows each element's __repr__
}


@pytest.mark.xfail(strict=True, reason="element rows short of what runs: a finding carried to the auditor")
@pytest.mark.parametrize("name", sorted(_ELEMENTS_SHORT))
def test_a_row_says_every_name_the_builtin_runs_on_the_elements_it_reads(name):
    _own, elements = S.DUNDERS_RUN[name]
    ran: set[str] = set()
    for names in [set(_POOL) | {"__eq__"}] + [{one} for one in (*_POOL, "__eq__")]:
        ran |= _ran(lambda x: _ELEMENTS_SHORT[name]([x, type(x)()]), names)  # two: equal ones compare
    assert ran <= set(elements)
