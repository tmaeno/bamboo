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
Subscript (but a Mapping's, by a decided key: spec v0.43.4; and a known list's or tuple's, by a known int: M1 step
2), an Attribute (no key in 7.6a), a dict display.  An atom holding Other is unknown (rule other-shape; 7.1 read at
the atom).  Nothing raises: an inner error is unknown with rule ``raised`` and its type (decision 9).  So is an error
of the code read on the known values, wherever Point meets it (R469-R471): a division by zero, a bad pattern,
``split("")``, an index out of range, an argument or operand of a kind Python refuses, a pure call's own error.  Only
a certain one: past a pending pair of a comparison, or in an ``and`` / ``or`` operand Python may not reach (truth),
the error is named "raises if reached" and the rule stays not-known (R470 2).  A form Point does not compute on known
values keeps not-known and names itself in the shape ("declined: BinOp Mult (str, int)"; R471 B); Python is run on it
only to learn whether it raises, and never where its result could be unbounded (a sequence repeated by an int, a str
formatted by ``%``, a power, a left shift).  No value moves by these: only the Reason says more.  One form left the
declined ones: ``+`` on two known strs is computed (step 5b-2a, the auditor's R640 / R642 with the querier: its result
is bounded, the lengths add; a logger's ``__name__`` joined to a constant reads by it).

Decision 9 has two halves, and the readers keep the second: a raised Reason's *detail* names an Env's own error
by its source ("env.value: TypeError", "env.reaching: ...", "env.call: ...") -- the reader's bug -- apart from an
error of the expression read (its type alone); a reader counts both (PointStandIns.raised; the auditor's R191).

Monotone by construction: unknown propagates, a decided operand gives Python's answer, a short circuit decides only
on a decided operand, and a Name decides only when every binding left is known -- so a value added to the Env never
turns a decided answer over.
"""

from __future__ import annotations

import operator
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


class _CallRaised(Exception):
    """An error a pure call the Env runs raised: the expression's own (its type names the Reason), kept apart from
    Point's own errors so that a part Python may not reach can drop it (R470 2)."""

    def __init__(self, cause: BaseException) -> None:
        super().__init__(type(cause).__name__)
        self.detail = type(cause).__name__


def _raised(error: BaseException) -> str:
    """A raised Reason's detail: an Env's error by its source ("env.value: TypeError"), else the error's type."""
    return error.detail if isinstance(error, (_EnvError, _CallRaised)) else type(error).__name__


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

    def met(self, detail: str) -> object:
        """An error of the expression read, caught where Point meets it: its type names the Reason (decision 9, R469;
        the first one met kept).  The value is unknown."""
        self.raised = self.raised or detail
        return UNKNOWN

    def unreached(self, kept: Optional[str], detail: str) -> None:
        """An error met where Python may not reach (past a part left undecided): not the expression's certain error,
        so raised goes back to *kept*, and the error is named in the shape (R470 2)."""
        self.raised = kept
        self.unread.append(f"raises if reached: {detail}")

    def declined(self, form: str) -> object:
        """A form Point does not compute, on values it knows: named in the Reason's shape, the rule staying not-known
        (R471 B).  The value is unknown."""
        self.unread.append(f"declined: {form}")
        return UNKNOWN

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
#: Operators Point runs only to learn whether they raise (R471 A), beside the numbers' own; Pow and LShift are never
#: run (a large int makes their result unbounded): declined.
_CLASSIFIED_OPS: dict[str, Callable[[Any, Any], Any]] = {
    **_NUMBER_OPS,
    "BitOr": operator.or_,
    "BitAnd": operator.and_,
    "BitXor": operator.xor,
    "RShift": operator.rshift,
    "MatMult": operator.matmul,
}
_SIGNS: dict[str, Callable[[Any], Any]] = {"USub": lambda a: -a, "UAdd": lambda a: +a}
_CLASSIFIED_SIGNS: dict[str, Callable[[Any], Any]] = {**_SIGNS, "Invert": operator.invert}
_MATCHES: dict[str, Callable[[str, str], Any]] = {"re.search": re.search, "re.match": re.match,
                                                   "re.fullmatch": re.fullmatch}  # fmt: skip
_AFFIXES = ("startswith", "endswith")
#: A known str's methods read as Python gives them on known arguments (M1 step 2, R464): split(sep=None, maxsplit=-1)
#: and strip / lstrip / rstrip(chars=None).  Where Python raises (``split("")``, an argument of another kind), unknown
#: with rule raised (R469, R470 4).
_STR_METHODS = ("split", "strip", "lstrip", "rstrip")
_KINDS = {"list": list, "tuple": tuple, "set": frozenset}
_SEQUENCES = (str, bytes, tuple, list)


def _number(value: object) -> bool:
    """An int or a float, not a bool: arithmetic on a flag is more likely a misread than the run's."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _unknown(value: object) -> bool:
    return value is UNKNOWN or isinstance(value, D._Unknown)


def _whole(value: object) -> bool:
    """Whether Point holds *value* whole, a Python value Python may be run on: known, and no stand-in (a Shape, a
    Mapping, NOT_NONE, MATCH) for a value known in part."""
    return not (_unknown(value) or value is D.NOT_NONE or value is D.MATCH or isinstance(value, (D.Shape, D.Mapping)))


def _kinds(*values: object) -> str:
    """Known values' kinds, for a declined form's name: a type's name, or the stand-in's."""
    names = []
    for value in values:
        if value is D.NOT_NONE:
            names.append("NotNone")
        elif value is D.MATCH:
            names.append("Match")
        elif isinstance(value, D.Shape):
            names.append(f"{value.kind} Shape")
        else:
            names.append(type(value).__name__)
    return ", ".join(names)


def _called(func: E.Expr) -> str:
    """A call's callee, for a declined form's name: an attribute's name or a name's, else its rendering."""
    if isinstance(func, E.Attribute):
        return func.attr
    if isinstance(func, E.Name):
        return func.id
    return E.render(func)


def _unbounded(op: str, left: object, right: object) -> bool:
    """Whether running *op* on these values could build a result of no bound before Point drops it (R471 A): a
    sequence repeated by an int, either way round, or a str / bytes formatted by ``%`` (a field's width is the
    format's to set)."""
    if op == "Mult":
        return (isinstance(left, _SEQUENCES) and isinstance(right, int)) or (
            isinstance(right, _SEQUENCES) and isinstance(left, int)
        )
    return op == "Mod" and isinstance(left, (str, bytes))


def _classified(leaf: _Leaf, form: str, run: Callable[[], object]) -> object:
    """A form Point does not compute, on values it holds whole: Python is run only to learn whether it raises.  An
    error is the expression's own, certain on these values (raised, R471 A); a result is dropped (the form declined,
    R471 B).  Callers never hand a run whose result could be unbounded."""
    try:
        run()
    except Exception as error:  # noqa: BLE001 -- Python's own error on these values
        return leaf.met(_raised(error))
    return leaf.declined(form)


def _truth(value: object, leaf: _Leaf) -> object:
    """Python's truth of *value* (:func:`~.domains.truthy`), named as declined where *value* is known (R471 B)."""
    held = D.truthy(value)
    if held is UNKNOWN and not _unknown(value):
        leaf.declined(f"truth of {_kinds(value)}")
    return held


def _value(x: E.Expr, env: Env, leaf: _Leaf) -> object:
    if isinstance(x, E.Constant):
        return x.value
    if isinstance(x, E.Name):
        return _name(x, env, leaf)
    if isinstance(x, E.Attribute) and x.key is not None:
        return _keyed(x.key, env, leaf)  # spec v0.43.3: the Env's value for the attribute, by what declares it
    if isinstance(x, E.Compare):
        return _compare(x, env, leaf)
    if isinstance(x, E.BoolOp):
        # (viii): Python's operand, read left to right; an unknown before the deciding one leaves it unknown.
        found: object = UNKNOWN
        for one in x.values:
            found = _value(one, env, leaf)
            held = _truth(found, leaf)
            if held is UNKNOWN:
                return UNKNOWN
            if held is (x.op == "Or"):
                return found
        return found
    if isinstance(x, E.UnaryOp):
        return _unary(x, env, leaf)
    if isinstance(x, E.BinOp):
        return _binary(x, env, leaf)
    if isinstance(x, E.Call):
        return _call(x, env, leaf)
    if isinstance(x, E.Subscript) and not isinstance(x.index, E.Slice):
        return _subscript(x, env, leaf)
    if isinstance(x, E.Container):
        if x.kind == "dict":
            leaf.unread.append("dict display")
            return UNKNOWN
        items = [_value(one, env, leaf) for one in x.elts]
        if any(_unknown(one) for one in items):
            return UNKNOWN
        if all(D.settled(one) for one in items):
            return _KINDS[x.kind](items)  # (vii): the display's own kind
        form = f"{x.kind} display ({_kinds(next(one for one in items if not D.settled(one)))})"
        if x.kind == "set" and all(_whole(one) for one in items):
            return _classified(leaf, form, lambda: frozenset(items))  # an unhashable item: TypeError
        return leaf.declined(form)
    if isinstance(x, E.Other):
        leaf.others.append(x.ast_type)
        return UNKNOWN
    leaf.unread.append(type(x).__name__)
    return UNKNOWN


def _compare(x: E.Compare, env: Env, leaf: _Leaf) -> object:
    """A comparison chain, pair by pair: a pair left undecided makes it pending, a False pair decides it.  Python
    reaches a pair only while the ones before it hold, so an error met past a pending pair -- a pair Python refuses, a
    comparator's own error -- is not the expression's certain error: raised stays as it was and the error is named
    "raises if reached" beside the missing keys (R470 2)."""
    leaf.operated = True
    left = _value(x.left, env, leaf)
    pending, kept = False, leaf.raised
    result: object = True
    for op, comparator in zip(x.ops, x.comparators, strict=True):
        try:
            right = _value(comparator, env, leaf)
        except _CallRaised as error:
            if not pending:
                raise
            leaf.unreached(kept, error.detail)
            return UNKNOWN
        try:
            result = D.compare(op, left, right)
        except D.Refused as error:  # Python refuses the pair ("a" < 1): unknown, its type named (R469)
            result = leaf.met(error.detail)
        else:
            if result is UNKNOWN and not (_unknown(left) or _unknown(right)):
                leaf.declined(f"Compare {op} ({_kinds(left, right)})")
        if pending:
            if leaf.raised != kept:
                leaf.unreached(kept, str(leaf.raised))
        elif result is UNKNOWN:
            pending, kept = True, leaf.raised
        if result is not UNKNOWN and not result:
            return result
        left = right
    return UNKNOWN if pending else result


def _unary(x: E.UnaryOp, env: Env, leaf: _Leaf) -> object:
    """``not`` by Python's truth; a sign on a number computed; on another known value Python is run only to learn
    whether it raises (R471 A), else the form is declined (R471 B)."""
    operand = _value(x.operand, env, leaf)
    if x.op == "Not":
        held = _truth(operand, leaf)
        return UNKNOWN if held is UNKNOWN else not held
    if _unknown(operand):
        return UNKNOWN
    sign = _SIGNS.get(x.op)
    if sign is not None and _number(operand):
        leaf.operated = True
        return sign(operand)
    form = f"UnaryOp {x.op} ({_kinds(operand)})"
    classify = _CLASSIFIED_SIGNS.get(x.op)
    if classify is None or not _whole(operand) or isinstance(operand, bool):
        return leaf.declined(form)  # a flag's sign or inversion never raises
    return _classified(leaf, form, lambda: classify(operand))


def _binary(x: E.BinOp, env: Env, leaf: _Leaf) -> object:
    """Arithmetic on two numbers computed (a division by zero raised), and ``+`` on two strs (step 5b-2a); on other
    known values Python is run only to learn whether it raises (``"a" - 1``: raised, R471 A) and a result is dropped
    (``b"a" + b"b"``: declined, R471 B).
    A sequence repeated by an int, a str formatted by ``%``, a power or a left shift is never run (its result has no
    bound): declined."""
    left, right = _value(x.left, env, leaf), _value(x.right, env, leaf)
    if _unknown(left) or _unknown(right):
        return UNKNOWN
    compute = _NUMBER_OPS.get(x.op)
    if compute is not None and _number(left) and _number(right):
        leaf.operated = True
        try:
            return compute(left, right)
        except ArithmeticError as error:
            return leaf.met(_raised(error))
    if x.op == "Add" and type(left) is str and type(right) is str:  # step 5b-2a: bounded, the lengths add
        leaf.operated = True
        return left + right
    form = f"BinOp {x.op} ({_kinds(left, right)})"
    classify = _CLASSIFIED_OPS.get(x.op)
    if classify is None or not (_whole(left) and _whole(right)) or _unbounded(x.op, left, right):
        return leaf.declined(form)
    return _classified(leaf, form, lambda: classify(left, right))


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
    values = [D.point_value(one.value) for _, one in found]
    for (_, one), value in zip(found, values, strict=True):
        if _unknown(value):  # e.g. a list an Env handed (it arrives as a Shape)
            return leaf.declined(f"a value of no Point kind ({type(one.value).__name__})")
    if any(not D.same(values[0], one) for one in values[1:]):
        leaf.unread.append("bindings differ")  # each binding known, not alike: the value is the run's (R471 B)
        return UNKNOWN
    leaf.used.extend(Used(binding, one.token) for binding, one in found)
    return values[0]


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
    the item Python gives as Point reads it (an item of no Point kind, a list in a list, is unknown), unknown with
    rule raised where Python raises IndexError (M1 step 2, R464 / R469).  A known container and index Point does not
    read (a str by an int, an int by anything) run Python only to learn whether it raises (R471 A): raised, else
    declined (R471 B); a Shape, NotNone or Match is never read by index: declined.  Where the container is not known,
    or is a list or tuple with an index not known, asking for them can decide it: unread ("Subscript"), what reading
    them met kept -- their missing keys, an error (R472 7, R473).  Anything else has nothing to ask -- a known
    container Point does not read by index, an index known only in part: declined with its kinds ("Subscript (str,
    index not known)", R474); what reading met is dropped but an error, which Python raises before the subscript runs
    (``s.split("")[0]``, R469)."""
    apart = _Leaf()
    container = _value(x.value, env, apart)
    if isinstance(container, D.Mapping):
        leaf.merge(apart)
        return D.point_value(container.get(_value(x.index, env, leaf)))
    if not (_unknown(container) or _whole(container)):
        return leaf.declined(f"Subscript ({_kinds(container)})")
    index = _value(x.index, env, apart)
    if isinstance(container, (list, tuple)) and isinstance(index, int) and not isinstance(index, bool):
        leaf.merge(apart)
        leaf.operated = True
        try:
            return D.point_value(container[index])
        except IndexError as error:
            return leaf.met(_raised(error))
    if _whole(container) and _whole(index):
        held: Any = container
        return _classified(leaf, f"Subscript ({_kinds(container, index)})", lambda: held[index])
    if _unknown(container) or (isinstance(container, (list, tuple)) and _unknown(index)):
        leaf.merge(apart)
        leaf.unread.append("Subscript")
        return UNKNOWN
    if apart.raised is not None:
        leaf.met(apart.raised)
    return leaf.declined(f"Subscript ({_kinds(container)}, {'index not known' if _unknown(index) else _kinds(index)})")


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
        return leaf.declined(f"call {_called(x.func)} (a ** spread)")  # what it hands is not read
    args = [_value(one, env, leaf) for one in x.args]
    kwargs = {one.arg: _value(one.value, env, leaf) for one in x.keywords if one.arg is not None}
    handed = [*args, *kwargs.values()]
    if any(_unknown(one) for one in handed):
        return UNKNOWN
    if not all(D.settled(one) for one in handed):
        odd = next(one for one in handed if not D.settled(one))
        return leaf.declined(f"call {_called(x.func)} (an argument not settled: {_kinds(odd)})")
    leaf.called = True
    try:
        got = run(*args, **kwargs)
    except Exception as error:  # noqa: BLE001 -- the pure call's own error, kept apart from Point's (R470 2)
        raise _CallRaised(error) from error
    value = D.point_value(got)
    if _unknown(value) and not _unknown(got):
        return leaf.declined(f"call {_called(x.func)} (a result of no Point kind: {type(got).__name__})")
    return value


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
    lstrip / rstrip on known arguments, as Python gives them (M1 step 2, R464: Python's own result; a keyword or an
    argument not known is unknown).  Where Python raises on known values (a bad pattern, ``split("")``, an argument of
    another kind, a list affix), unknown with rule raised and the error's type (decision 9, R469, R470 4).  A form it
    does not read is declined, by name (R471 B): another call, a keyword call, a receiver not a str (Python run only
    to learn whether it raises), re.sub where its pattern matches."""
    func = x.func
    if x.keywords:
        return leaf.declined(f"keyword call {_called(func)}")
    if isinstance(func, E.Attribute) and (func.attr in _STR_METHODS or (func.attr in _AFFIXES and len(x.args) == 1)):
        return _method(x, func, env, leaf)
    matcher = _MATCHES.get(name)
    if matcher is not None or name == "re.sub":
        count = 3 if name == "re.sub" else 2
        if len(x.args) != count:
            return leaf.declined(f"call {name} ({len(x.args)} arguments)")
        pattern, string = _value(x.args[0], env, leaf), _value(x.args[-1], env, leaf)
        if _unknown(pattern) or _unknown(string):
            return UNKNOWN
        test: Callable[[Any, Any], Any] = re.search if matcher is None else matcher
        if not (isinstance(pattern, str) and isinstance(string, str)):
            form = f"call {name} ({_kinds(pattern, string)})"
            if not (_whole(pattern) and _whole(string)):
                return leaf.declined(form)
            return _classified(leaf, form, lambda: test(pattern, string))
        try:
            found = test(pattern, string)
        except re.error as error:
            return leaf.met(_raised(error))
        leaf.operated = True
        if matcher is None:
            return string if found is None else leaf.declined("call re.sub (its pattern matches)")
        return D.MATCH if found is not None else None  # (ix): a Match, not True
    return leaf.declined(f"call {_called(func)}")


def _method(x: E.Call, func: E.Attribute, env: Env, leaf: _Leaf) -> object:
    """A str method Point reads (split / strip / lstrip / rstrip, startswith / endswith with one affix): on a known
    str, Python's own result on any known arguments, or its error raised (an argument of another kind, a list affix:
    TypeError; R470 4).  A flag as split's maxsplit is declined (a flag as a count is more likely a misread, as for
    arithmetic).  On a known receiver of another kind Python is run only to learn whether it raises (R471 A)."""
    receiver = _value(func.value, env, leaf)
    args = [_value(one, env, leaf) for one in x.args]
    if _unknown(receiver) or any(_unknown(one) for one in args):
        return UNKNOWN
    form = f"call {func.attr} ({_kinds(receiver, *args)})"
    if not (_whole(receiver) and all(_whole(one) for one in args)):
        return leaf.declined(form)
    method = getattr(receiver, func.attr, None)
    if not isinstance(receiver, str) or method is None:
        return _classified(leaf, form, lambda: getattr(receiver, func.attr)(*args))
    if func.attr == "split" and len(args) == 2 and isinstance(args[1], bool):
        return leaf.declined(form)
    leaf.operated = True
    try:
        return method(*args)
    except Exception as error:  # noqa: BLE001 -- Python's own error on these known values (R469, R470 4)
        return leaf.met(_raised(error))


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
    *fixed* (by its AtomKey, 7.2.2) before *env*, with a Reason per atom read.  Every operand of an ``and`` / ``or``
    is read, but Python reaches one only where each before it is known and does not decide: an error of the code read
    in an operand past one unknown or deciding is not certain, so it is named "raises if reached", not raised (R470 2;
    an Env's error and Point's own stay raised)."""
    reasons: list[Reason] = []

    def held(node: E.Expr, certain: bool = True) -> object:
        if fixed:
            key = E.atom_key(node)
            if key in fixed:
                reasons.append(Reason(key, fixed[key], "env-value"))
                return fixed[key]
        if isinstance(node, E.BoolOp):
            stop = node.op == "Or"
            values: list[object] = []
            for one in node.values:
                values.append(held(one, certain))
                if values[-1] is not (not stop):
                    certain = False  # unknown or deciding: Python may not reach the next operand
            if any(one is stop for one in values):
                return stop
            return UNKNOWN if any(one is UNKNOWN for one in values) else not stop
        if isinstance(node, E.UnaryOp) and node.op == "Not":
            value = held(node.operand, certain)
            return UNKNOWN if value is UNKNOWN else not value
        leaf = _Leaf()
        try:
            answer = _truth(_value(node, env, leaf), leaf)
        except _CallRaised as error:
            answer = UNKNOWN
            if certain:
                leaf.raised = error.detail
            else:
                leaf.unreached(None, error.detail)
        except Exception as error:  # noqa: BLE001 -- unknown, rule raised
            leaf.raised, answer = _raised(error), UNKNOWN
        else:
            if not certain and leaf.raised is not None:
                leaf.unreached(None, leaf.raised)
        reasons.append(leaf.reason(E.atom_key(node), answer))
        return answer

    return Verdict(held(x), tuple(reasons))
