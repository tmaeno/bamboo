"""Point's mouths over Expr (spec 7.6, the mouths; the design's 3.1-3.5): :func:`evaluate` and :func:`truth`, with the
:class:`Env` a reader fills.

Today's evaluate.py read over Expr, with the design's corrections, each a named cause of the differential check:

- (i) ``is`` / ``is not`` decide only against None / True / False / Ellipsis (:mod:`.domains`);
- (ii) a Name's value is per binding: every binding reaching the read (``Name.bindings``, narrowed by
  :meth:`Env.reaching`) known and alike, else unknown -- never a bare name's;
- (vii) a display written in the test is its own kind (a tuple a tuple), not a list;
- (viii) an ``and`` / ``or`` read as a value (inside a comparison, an argument) is Python's operand where every
  operand before it is known, else unknown -- today's skipped an unknown operand, so its answer could be wrong
  (``(a and b) == 0`` with a None) and turn over once a was known; read as a test (:func:`truth`) it stays
  three-valued, as today;
- (ix) a regular expression's match is a Match (:data:`~.domains.MATCH`), not True: true, none of the singletons,
  equal to nothing Point reads (today's read it as True, so ``re.search(p, s) == True`` was decided True).

What today's evaluator leaves unknown stays unknown (the design's A3): an IfExp, a NamedExpr, a Template, a Slice, a
Subscript (but a Mapping's, by a decided key: spec v0.43.4), an Attribute (no key in 7.6a), a dict display.  An atom
holding Other is unknown (rule other-shape; 7.1 read at the atom).  Nothing raises: an inner error is unknown with
rule ``raised`` and its type (decision 9).

Decision 9 has two halves, and the readers keep the second: a raised Reason's *detail* names an Env's own error
by its source ("env.value: TypeError", "env.reaching: ...", "env.call: ...") -- the reader's bug -- apart from an
error of the expression read (its type alone); a reader counts both (PointStandIns.raised; the auditor's R191).

Monotone by construction: unknown propagates, a decided operand gives Python's answer, a short circuit decides only
on a decided operand, and a Name decides only when every binding left is known -- so a value added to the Env never
turns a decided answer over.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence, Union

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.evaluator import domains as D
from bamboo.codemap.core.evaluator.domains import UNKNOWN
from bamboo.codemap.core.evaluator.reasons import Reason, Used, Verdict
from bamboo.codemap.core.keys import AttributeKey, Binding

#: What :meth:`Env.value` is asked by (spec 7.6, Env): a binding, or an attribute by what declares it.
EnvKey = Union[Binding, AttributeKey]


class _EnvError(Exception):
    """An error the reader's Env raised: the reader's bug, not a fact of the code read (decision 9's count keeps
    the two apart: the auditor's R191, spec 7.6 v0.39)."""

    def __init__(self, source: str, cause: BaseException) -> None:
        super().__init__(f"{source}: {type(cause).__name__}")
        self.detail = f"{source}: {type(cause).__name__}"


def _raised(error: BaseException) -> str:
    """A raised Reason's detail: an Env's error by its source ("env.value: TypeError"), else the error's type."""
    return error.detail if isinstance(error, _EnvError) else type(error).__name__


class _NotKnown:
    def __repr__(self) -> str:
        return "NOT_KNOWN"


#: What :meth:`Env.value` gives for a key it holds no value for.
NOT_KNOWN: Any = _NotKnown()


@dataclass(frozen=True, slots=True)
class Known:
    """A value the reader knows for a key, with its token (where it came from), returned unread in Reason.used."""

    value: object
    token: object = None


class Env:
    """What a reader knows at one decision (spec 7.6, Env).  This one knows nothing; a reader extends it.

    - :meth:`value`: a :class:`Known` (the binding's value -- a settled value, a :class:`~.domains.Shape`,
      NOT_NONE, MATCH -- and its token) or NOT_KNOWN; anything else is read as not known.  A key an Env does not
      supply -- an AttributeKey asked of an Env built for bindings -- is NOT_KNOWN, never an error (spec v0.43.3).
    - :meth:`reaching`: the bindings that reach *this* read on the reader's run, narrowed by what it knows (v0.35;
      Handed: ``values_along(arms taken, the read's statement)`` with ``name.bindings``), or None to leave
      ``name.bindings``.  Empty: the read does not run on this run -- unknown, never a value.
    - :meth:`call`: a function the reader reads as pure, by the call's spelling, or None.
    """

    def value(self, key: EnvKey) -> object:
        return NOT_KNOWN

    def reaching(self, name: E.Name) -> Optional[Sequence[Binding]]:
        return None

    def call(self, name: str) -> Optional[Callable[..., Any]]:
        return None


# --- one leaf's reading ------------------------------------------------------------------------------------------


class _Leaf:
    """What reading one leaf met, for its Reason."""

    __slots__ = ("used", "missing", "others", "unread", "raised", "called", "operated")

    def __init__(self) -> None:
        self.used: list[Used] = []
        self.missing: list[object] = []
        self.others: list[str] = []
        self.unread: list[str] = []
        self.raised: Optional[str] = None
        self.called = False
        self.operated = False

    def merge(self, other: _Leaf) -> None:
        """Take what *other* (a part read apart) met."""
        self.used.extend(other.used)
        self.missing.extend(other.missing)
        self.others.extend(other.others)
        self.unread.extend(other.unread)
        self.raised = self.raised or other.raised
        self.called = self.called or other.called
        self.operated = self.operated or other.operated

    def reason(self, key: E.Expr, value: object) -> Reason:
        missing = tuple(self.missing)
        if value is UNKNOWN or isinstance(value, D._Unknown):
            if self.raised is not None:
                return Reason(key, UNKNOWN, "raised", tuple(self.used), missing, None, self.raised)
            if self.others:
                return Reason(key, UNKNOWN, "other-shape", tuple(self.used), missing, self.others[0])
            shape = self.unread[0] if self.unread else None
            return Reason(key, UNKNOWN, "not-known", tuple(self.used), missing, shape)
        if self.used:
            rule = "env-value"
        elif self.called:
            rule = "env-call"
        elif self.operated:
            rule = "python-op"
        else:
            rule = "constant"
        return Reason(key, value, rule, tuple(self.used), missing)


_NUMBER_OPS: dict[str, Callable[[Any, Any], Any]] = {
    "Add": lambda a, b: a + b,
    "Sub": lambda a, b: a - b,
    "Mult": lambda a, b: a * b,
    "Div": lambda a, b: a / b,
    "FloorDiv": lambda a, b: a // b,
    "Mod": lambda a, b: a % b,
}
_SIGNS: dict[str, Callable[[Any], Any]] = {"USub": lambda a: -a, "UAdd": lambda a: +a}
_MATCHES: dict[str, Callable[[str, str], Any]] = {"re.search": re.search, "re.match": re.match,
                                                   "re.fullmatch": re.fullmatch}  # fmt: skip
_AFFIXES = ("startswith", "endswith")
#: A known str's methods read as Python gives them on known arguments (M1 step 2, R464): split(sep=None, maxsplit=-1)
#: and strip / lstrip / rstrip(chars=None).  Where Python raises (``split("")``), no value.
_STR_METHODS = {"split": 2, "strip": 1, "lstrip": 1, "rstrip": 1}
_KINDS = {"list": list, "tuple": tuple, "set": frozenset}


def _number(value: object) -> bool:
    """An int or a float, not a bool: arithmetic on a flag is more likely a misread than the run's."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _value(x: E.Expr, env: Env, leaf: _Leaf) -> object:
    if isinstance(x, E.Constant):
        return x.value
    if isinstance(x, E.Name):
        return _name(x, env, leaf)
    if isinstance(x, E.Attribute) and x.key is not None:
        return _keyed(x.key, env, leaf)  # spec v0.43.3: the Env's value for the attribute, by what declares it
    if isinstance(x, E.Compare):
        leaf.operated = True
        left = _value(x.left, env, leaf)
        pending = False
        result: object = True
        for op, comparator in zip(x.ops, x.comparators, strict=True):
            right = _value(comparator, env, leaf)
            result = D.compare(op, left, right)
            if result is UNKNOWN:
                pending = True
            elif not result:
                return result
            left = right
        return UNKNOWN if pending else result
    if isinstance(x, E.BoolOp):
        # (viii): Python's operand, read left to right; an unknown before the deciding one leaves it unknown.
        found: object = UNKNOWN
        for one in x.values:
            found = _value(one, env, leaf)
            held = D.truthy(found)
            if held is UNKNOWN:
                return UNKNOWN
            if held is (x.op == "Or"):
                return found
        return found
    if isinstance(x, E.UnaryOp):
        operand = _value(x.operand, env, leaf)
        if x.op == "Not":
            held = D.truthy(operand)
            return UNKNOWN if held is UNKNOWN else not held
        sign = _SIGNS.get(x.op)
        if sign is None or not _number(operand):
            return UNKNOWN
        leaf.operated = True
        return sign(operand)
    if isinstance(x, E.BinOp):
        compute = _NUMBER_OPS.get(x.op)
        left, right = _value(x.left, env, leaf), _value(x.right, env, leaf)
        if compute is None or not (_number(left) and _number(right)):
            return UNKNOWN
        leaf.operated = True
        try:
            return compute(left, right)
        except ArithmeticError:
            return UNKNOWN
    if isinstance(x, E.Call):
        return _call(x, env, leaf)
    if isinstance(x, E.Subscript) and not isinstance(x.index, E.Slice):
        return _subscript(x, env, leaf)
    if isinstance(x, E.Container):
        if x.kind == "dict":
            leaf.unread.append("dict display")
            return UNKNOWN
        items = [_value(one, env, leaf) for one in x.elts]
        if not all(D.settled(one) for one in items):
            return UNKNOWN
        return _KINDS[x.kind](items)  # (vii): the display's own kind
    if isinstance(x, E.Other):
        leaf.others.append(x.ast_type)
        return UNKNOWN
    leaf.unread.append(type(x).__name__)
    return UNKNOWN


def _name(x: E.Name, env: Env, leaf: _Leaf) -> object:
    """(ii): every binding left reaching the read known and alike, else unknown."""
    try:
        narrowed = env.reaching(x)
    except Exception as error:  # noqa: BLE001 -- the reader's Env, counted apart
        raise _EnvError("env.reaching", error) from error
    bindings = tuple(x.bindings) if narrowed is None else tuple(narrowed)
    if not bindings:
        if not x.bindings and isinstance(x.ref, AttributeKey):
            return _keyed(x.ref, env, leaf)  # a free name its module declares (spec v0.43.3)
        leaf.missing.append(E.atom_key(x))
        return UNKNOWN
    found: list[tuple[Binding, Known]] = []
    for binding in bindings:
        try:
            held = env.value(binding)
        except Exception as error:  # noqa: BLE001 -- the reader's Env, counted apart
            raise _EnvError("env.value", error) from error
        if held is NOT_KNOWN or not isinstance(held, Known):
            leaf.missing.append(binding)
        else:
            found.append((binding, held))
    if len(found) != len(bindings):
        return UNKNOWN
    first = D.point_value(found[0][1].value)
    if first is UNKNOWN or any(not D.same(first, D.point_value(one.value)) for _, one in found[1:]):
        return UNKNOWN
    leaf.used.extend(Used(binding, one.token) for binding, one in found)
    return first


def _keyed(key: AttributeKey, env: Env, leaf: _Leaf) -> object:
    """An attribute's value by its key: the Env's Known (its token returned in Reason.used), else unknown."""
    try:
        held = env.value(key)
    except Exception as error:  # noqa: BLE001 -- the reader's Env, counted apart
        raise _EnvError("env.value", error) from error
    if held is NOT_KNOWN or not isinstance(held, Known):
        leaf.missing.append(key)
        return UNKNOWN
    value = D.point_value(held.value)
    if value is UNKNOWN:
        leaf.missing.append(key)
        return UNKNOWN
    leaf.used.append(Used(key, held.token))
    return value


def _subscript(x: E.Subscript, env: Env, leaf: _Leaf) -> object:
    """``m[k]`` where *m* is a Mapping an Env handed (spec v0.43.4): the value its decided key *k* holds; a key not
    decided or not held is unknown.  ``s[i]`` where *s* is a known list or tuple and *i* a known int (negative too):
    the item Python gives, no value where it raises IndexError (M1 step 2, R464).  Any other subscript is unread, as
    before: what reading its value met is dropped, so its Reason is the one it had."""
    apart = _Leaf()
    container = _value(x.value, env, apart)
    if isinstance(container, (list, tuple)):
        index = _value(x.index, env, apart)
        if isinstance(index, int) and not isinstance(index, bool):
            leaf.merge(apart)
            leaf.operated = True
            try:
                return D.point_value(container[index])
            except IndexError:
                return UNKNOWN
    if not isinstance(container, D.Mapping):
        leaf.unread.append("Subscript")
        return UNKNOWN
    leaf.merge(apart)
    return D.point_value(container.get(_value(x.index, env, leaf)))


def _call(x: E.Call, env: Env, leaf: _Leaf) -> object:
    name = E.render(x.func)
    try:
        run = env.call(name)
    except Exception as error:  # noqa: BLE001 -- the reader's Env, counted apart
        raise _EnvError("env.call", error) from error
    if run is None:
        found = _library(x, name, env, leaf)
        if found is UNKNOWN:
            leaf.others.extend(_others_in(x))  # what keeps a call from being read, for its Reason
        return found
    if any(one.arg is None for one in x.keywords):
        return UNKNOWN  # a ** spread: what it hands is not read
    args = [_value(one, env, leaf) for one in x.args]
    kwargs = {one.arg: _value(one.value, env, leaf) for one in x.keywords if one.arg is not None}
    if not all(D.settled(one) for one in [*args, *kwargs.values()]):
        return UNKNOWN
    leaf.called = True
    return D.point_value(run(*args, **kwargs))


def _others_in(x: object) -> list[str]:
    """The ast types of the Other nodes inside *x* (a call's callee and arguments), outermost first."""
    if isinstance(x, E.Other):
        return [x.ast_type]
    if isinstance(x, E.Keyword):
        return _others_in(x.value)
    found: list[str] = []
    for name in getattr(x, "__slots__", ()):
        value = getattr(x, name)
        for one in value if isinstance(value, tuple) else (value,):
            found.extend(_others_in(one))
    return found


def _library(x: E.Call, name: str, env: Env, leaf: _Leaf) -> object:
    """Today's library tests on known strings: re.search / match / fullmatch (True where it matches, None where not),
    startswith / endswith, and re.sub's string where its pattern does not match; and a known str's split / strip /
    lstrip / rstrip on known arguments, as Python gives them (M1 step 2, R464: Python's own result, no value where it
    raises; a keyword or an argument not known is unknown)."""
    if x.keywords:
        return UNKNOWN
    func = x.func
    if isinstance(func, E.Attribute) and func.attr in _STR_METHODS and len(x.args) <= _STR_METHODS[func.attr]:
        receiver = _value(func.value, env, leaf)
        args = [_value(one, env, leaf) for one in x.args]
        if not isinstance(receiver, str) or not all(_str_argument(func.attr, i, one) for i, one in enumerate(args)):
            return UNKNOWN
        leaf.operated = True
        try:
            return getattr(receiver, func.attr)(*args)
        except (ValueError, TypeError):
            return UNKNOWN
    matcher = _MATCHES.get(name)
    if matcher is not None or name == "re.sub":
        count = 3 if name == "re.sub" else 2
        if len(x.args) != count:
            return UNKNOWN
        pattern, string = _value(x.args[0], env, leaf), _value(x.args[-1], env, leaf)
        if not (isinstance(pattern, str) and isinstance(string, str)):
            return UNKNOWN
        try:
            found = re.search(pattern, string) if matcher is None else matcher(pattern, string)
        except re.error:
            return UNKNOWN
        leaf.operated = True
        if matcher is None:
            return string if found is None else UNKNOWN
        return D.MATCH if found is not None else None  # (ix): a Match, not True
    if isinstance(func, E.Attribute) and func.attr in _AFFIXES and len(x.args) == 1:
        receiver, affix = _value(func.value, env, leaf), _value(x.args[0], env, leaf)
        if not isinstance(receiver, str):
            return UNKNOWN
        # A tuple display is a tuple under (vii); a list affix is Python's TypeError, so unknown (Q430 4).
        if isinstance(affix, str) or (isinstance(affix, tuple) and all(isinstance(one, str) for one in affix)):
            leaf.operated = True
            return receiver.startswith(affix) if func.attr == "startswith" else receiver.endswith(affix)
    return UNKNOWN


def _str_argument(method: str, position: int, value: object) -> bool:
    """Whether *value* is a known argument of a str method at *position*: a str or None, or for split's maxsplit an
    int (not a bool)."""
    if method == "split" and position == 1:
        return isinstance(value, int) and not isinstance(value, bool)
    return value is None or isinstance(value, str)


# --- the mouths ----------------------------------------------------------------------------------------------------


def evaluate(x: E.Expr, env: Env) -> Verdict:
    """The value of *x* (a Point value, or UNKNOWN) by what *env* knows, with one Reason for it."""
    leaf = _Leaf()
    try:
        value = _value(x, env, leaf)
    except Exception as error:  # noqa: BLE001 -- 7.6's promise: unknown, rule raised
        leaf.raised, value = _raised(error), UNKNOWN
    return Verdict(value, (leaf.reason(E.atom_key(x), value),))


def truth(x: E.Expr, fixed: Optional[Mapping[E.Expr, bool]], env: Env) -> Verdict:
    """Whether *x* holds: True / False / UNKNOWN, three-valued over ``and`` / ``or`` / ``not``; each atom read from
    *fixed* (by its AtomKey, 7.2.2) before *env*, with a Reason per atom read."""
    reasons: list[Reason] = []

    def held(node: E.Expr) -> object:
        if fixed:
            key = E.atom_key(node)
            if key in fixed:
                reasons.append(Reason(key, fixed[key], "env-value"))
                return fixed[key]
        if isinstance(node, E.BoolOp):
            values = [held(one) for one in node.values]
            stop = node.op == "Or"
            if any(one is stop for one in values):
                return stop
            return UNKNOWN if any(one is UNKNOWN for one in values) else not stop
        if isinstance(node, E.UnaryOp) and node.op == "Not":
            value = held(node.operand)
            return UNKNOWN if value is UNKNOWN else not value
        leaf = _Leaf()
        try:
            answer = D.truthy(_value(node, env, leaf))
        except Exception as error:  # noqa: BLE001 -- unknown, rule raised
            leaf.raised, answer = _raised(error), UNKNOWN
        reasons.append(leaf.reason(E.atom_key(node), answer))
        return answer

    return Verdict(held(x), tuple(reasons))
