"""The closing rules: one registry, each rule named (design p216 5.2; spec v0.10 2.2 ``closed``).

A site's way on is closed by a rule: its *name* is the premise or the assumption, *by* says which -- ``premise`` only
where Python guarantees it -- and the record's ``closed.rule`` says how the site met it (``python:...``,
``class-declared:...``, ``name:...``, ``panda:...``).  Python's rules are registered here; a layer above registers its
own with :func:`register` (``bamboo.codemap.panda.closing``).

Each rule's text is here, one, or where the layer registers it.  An assumption some output names is a premise key there,
registered with the rule: :data:`PREMISE_KEYS` ties the one to the other, and one with no key gives None
(:func:`premise_key`): a reader whose answer rests on it withholds the answer.  A premise needs no key: None there says
nothing against the answer.

The reasons an outcome is left open are a fixed list too (:data:`OPEN_REASONS`): a record holding any other is refused.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

PREMISE, ASSUMPTION = "premise", "assumption"


@dataclass(frozen=True, slots=True)
class Rule:
    name: str
    by: str
    says: str
    #: The premise key an output names it by; None where it has none.
    key: Optional[str] = None


_RULES: dict[str, Rule] = {}
#: The premise key of a closing rule, by the rule's name, for those that have one: the keys spec's 1.1 lists each, with
#: the rule's text.  :func:`register` fills it, so a layer's keys are here once its rules are registered.
PREMISE_KEYS: dict[str, str] = {}


def register(name: str, by: str, says: str, key: Optional[str] = None) -> Rule:
    """Add a rule, with the premise *key* it is listed under, if any; the same rule again is a no-op, a different one
    under a name already held is refused.  So is a key for what Python guarantees, and one that another rule has."""
    if by not in (PREMISE, ASSUMPTION):
        raise ValueError(f"a rule is a premise or an assumption: {by!r}")
    if key is not None and by != ASSUMPTION:
        raise ValueError(f"a premise needs no key: {name!r}")
    if key is not None and any(held == key for one, held in PREMISE_KEYS.items() if one != name):
        raise ValueError(f"another rule has that key: {key!r}")
    rule = Rule(name, by, says, key)
    held = _RULES.setdefault(name, rule)
    if held != rule:
        raise ValueError(f"a rule of that name is held already: {name!r}")
    if key is not None:
        PREMISE_KEYS[name] = key
    return rule


def rule(name: str) -> Rule:
    return _RULES[name]


def is_assumption(name: str) -> bool:
    """Whether the closing rule *name* is an assumption, not one Python guarantees: an answer that rests on it rests on
    more than the code, and one whose :func:`premise_key` is None is withheld.  A name no rule has is refused."""
    return rule(name).by == ASSUMPTION


def rules() -> tuple[Rule, ...]:
    return tuple(_RULES[name] for name in sorted(_RULES))


OUTSIDE_CALLS_BACK_ONLY_HANDED = register(
    "outside_calls_back_only_handed",
    ASSUMPTION,
    "code outside the corpus calls back into it only through what it is handed (with the exceptions that have rules "
    "of their own: start() running run, the implicit kinds, the overrides of outside bases)",
    "outside-calls-back-only-handed",
).name


def premise_key(name: str) -> Optional[str]:
    """The premise key of the closing rule *name*; None where it has none, as one that Python guarantees needs none
    (*by*, :data:`PREMISE`).  A name no rule has is refused."""
    return rule(name).key


OBJECT_INIT_RUNS_NOTHING = register(
    "object_init_runs_nothing", PREMISE, "object.__init__ runs no corpus code"
).name
BUILTIN_RUNS_NO_CORPUS_CODE = register(
    "builtin_runs_no_corpus_code",
    PREMISE,
    "the builtin runs no corpus code: one of core.stdlib_facts.RUNS_NO_CORPUS_CODE, or one running a dunder of its "
    "arguments that no class mypy gives them binds in the corpus (python:no-corpus-dunder, checked per site)",
).name
OUTSIDE_RETURNS_OUTSIDE = register(
    "outside_returns_outside",
    ASSUMPTION,
    "A value that is of a class outside the corpus by its declared type, or by the source that makes it, or that "
    "comes from a library whose types are not known, is no object of a class of the corpus, even where the library "
    "was handed one.  So a call on it runs no code of the corpus.",
    "outside-returns-outside",
).name
NO_RUNTIME_METHODS = register(
    "no_runtime_methods",
    ASSUMPTION,
    "no corpus class defines a method of the name, and where nothing declares the object, the corpus puts no value "
    "under the name either -- at a module's top, in a class body, by an attribute's store --, so the call runs no "
    "corpus code",
).name
DATACLASS_INIT_RUNS_NO_CORPUS_CODE = register(
    "dataclass_init_runs_no_corpus_code",
    PREMISE,
    "a dataclass's generated __init__ runs no corpus code where the class and its corpus bases define no "
    "__post_init__, no field's default_factory names a corpus callable, no corpus __setattr__ is in its MRO (unless "
    "frozen) and no field's default is a corpus data descriptor (tmaeno, T11 item 3 / T12)",
).name
QUEUE_GIVEN_BACK = register(
    "queue_given_back", ASSUMPTION, "the value put into the queue is one taken from it, so it carries no work"
).name

#: Why an outcome is left open after the closing rules, each with its meaning.  A placing code (the resolver's
#: reason, :data:`PLACING_CODES`) is an open reason too where no rule closes the outcome -- but ``open``, whose
#: outcomes are open ``may-land-elsewhere``.
OPEN_OWN = (
    "local-called",  # a local name or a parameter is called: what it holds is not read
    "queue-may-carry-work",  # a value put into a queue another thread or process takes from, not one taken from it
    "outside-start",  # start() of an object whose class is built on an outside class: its run may be the corpus's
    "statement-not-read",  # the call runs a database statement the map does not read
    "may-land-elsewhere",  # the call may land somewhere this reading cannot name (the placing code ``open``)
    "handed-mode-unread",  # a callable handed to a corpus function that uses the parameter in no way the map reads
)
#: What an outcome raises where the resolver names no definition and gives no reason: not an open reason but a defect
#: (tmaeno, T11), counted in the build report with the targets dropped for want of a key.
PLACED_NOWHERE = "PlacedNowhere"
PLACING_CODES = (
    "outside",  # the callee is outside the corpus
    "receiver-undeclared",  # the receiver's class is not declared
    # an implicit dunder's receiver is declared object: any class's object, its dunder any corpus class's (v0.19)
    "receiver-object",
    "forwarded-getattr",  # the receiver forwards every call through __getattr__
    "no-method",  # the declared class has no such method
    "getattribute-may-supply",  # the declared class has no such method, and __getattribute__ may supply one
    # the callee is chosen at run time -- and only these forms (tmaeno, T11): a callee that is neither a name nor an
    # attribute (a call's value, a subscript, a lambda), eval / exec / __import__, a decorator that is itself a call
    "dynamic",
    "name-not-function",  # the name is bound to something that is not a function here, and is no listed builtin
    "no-init-in-corpus",  # the class built has no __init__ in the corpus
    "by-module",  # a module its function's parameter names: read at each call of the function
    "open",  # the call may also land somewhere this reading cannot name
)
OPEN_REASONS = OPEN_OWN + tuple(code for code in PLACING_CODES if code != "open")
