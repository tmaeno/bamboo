"""The log call's message as a Template (spec 7.4; M1 step 3a, design 2.11 section 1.1 N3): what a PrintSite's
``template`` holds before its logger's prefix is put in front.

The Expr builder reads only an f-string as a Template (7.6a): ``%``, ``.format`` and a concatenation stay BinOp and
Call there, so every record that holds an Expr keeps its form.  :func:`message_template` reads those three off the
Expr for a log call's message alone:

- an f-string: its parts, style ``fstring``;
- a str constant: one literal, style ``concat`` (a concatenation of one part);
- ``"text" % args``: style ``percent``, each conversion one hole whose ``written`` is the conversion as written
  (``%5.2f``, ``%(name)s``; the integer rule reads it, R461), its value the argument it takes -- a tuple display's
  item, none for any other operand (it may be a tuple) or a mapping key; ``%%`` a literal ``%``; a log call's
  arguments after a str message (logging's ``msg % args``) are read as that tuple;
- ``"text".format(...)``: style ``format``, each field one hole whose ``written`` is the field as written
  (``{0:>5}``, ``{name!r}``), its value the argument it names (automatic numbering as Python's);
- ``a + b + ...`` where some operand is a str constant or an f-string: style ``concat``, each str constant a literal,
  each f-string its parts, any other operand one hole;
- anything else, or a text Python's own parser refuses: one hole whose value is the Expr (style ``concat``).

A hole whose argument is not read (a ``*`` spread, a field with an attribute or an index, a mapping not a display, a
width ``*``) has no value: it reads any text, as 7.4's valueless hole.
"""

from __future__ import annotations

import json
import re
import string
from dataclasses import dataclass
from typing import Any, Callable, Optional, Protocol, Sequence, Union

from bamboo.codemap.core import census, store
from bamboo.codemap.core import expr as E
from bamboo.codemap.core import keys as K
from bamboo.codemap.core.keys import Scope, SiteKey, Span

Part = Union[E.Literal, E.Hole]

#: A ``%`` conversion's types (CPython's PyUnicode_Format); ``%`` alone right after a ``%`` is the literal percent.
_PERCENT_TYPES = frozenset("diouxXeEfFgGcrsa")


@dataclass(frozen=True)
class _Conversion:
    """One ``%`` conversion of a text as CPython's parser reads it: where it starts and ends, its mapping key (None
    where it has none), whether its width and its precision are ``*``, and its type (``%`` for ``%%``)."""

    start: int
    end: int
    key: Optional[str]
    star_width: bool
    star_precision: bool
    type: str


def _conversions(text: str) -> Optional[list[_Conversion]]:
    """*text*'s conversions as CPython's ``%`` parses them (Objects/unicodeobject.c, 3.11 -- the services' runtime
    minor version is this rule's premise: a parser-level raise such as ``%5%`` may differ in another; R507): ``%%`` is
    a literal; else a key in parentheses, counted as CPython counts them (``%(a(b))s`` has the key ``a(b)``), flags
    ``-+ #0``, a width (``*`` or digits), a precision (``.`` then ``*`` or digits, or none), one length letter
    ``hlL``, a type.  None
    where the parser raises whatever the operand: an incomplete format or key, a type it does not know -- ``%``
    after a key, a flag, a width or a precision included (R506 2)."""
    found: list[_Conversion] = []
    at, n = 0, len(text)
    while True:
        start = text.find("%", at)
        if start < 0:
            return found
        k = start + 1
        if k < n and text[k] == "%":
            found.append(_Conversion(start, k + 1, None, False, False, "%"))
            at = k + 1
            continue
        key = None
        if k < n and text[k] == "(":
            depth, k = 1, k + 1
            while depth and k < n:
                depth += {"(": 1, ")": -1}.get(text[k], 0)
                k += 1
            if depth:
                return None  # incomplete format key
            key = text[start + 2 : k - 1]
        while k < n and text[k] in "-+ #0":
            k += 1
        star_width = k < n and text[k] == "*"
        if star_width:
            k += 1
        while not star_width and k < n and text[k] in "0123456789":
            k += 1
        star_precision = False
        if k < n and text[k] == ".":
            k += 1
            star_precision = k < n and text[k] == "*"
            if star_precision:
                k += 1
            while not star_precision and k < n and text[k] in "0123456789":
                k += 1
        if k < n and text[k] in "hlL":
            k += 1
        if k >= n or text[k] not in _PERCENT_TYPES:
            return None  # incomplete format / unsupported format character
        found.append(_Conversion(start, k + 1, key, star_width, star_precision, text[k]))
        at = k + 1


def message_template(x: E.Expr, args: Sequence[E.Expr] = (), is_text: Callable[[E.Expr], bool] = lambda one: False
                     ) -> Optional[E.Template]:  # fmt: skip
    """The message *x* of a log call as a Template, read as the module says; None where Python raises on the text and
    what it is handed -- the call prints no line, so no record (the auditor's R502 4).  *args*: what the call passes
    after the message -- stdlib logging prints ``msg % args`` where there are any (LogRecord.getMessage: one non-empty
    mapping is the operand itself), so a str message with them is read as style ``percent`` on them; another message
    with them is one hole (the querier's 1c6ff4ed 1), and so is any message where every one of them is a spread: they
    may hand nothing, and logging then prints the message as written (R506 1).  *is_text*: which other expression is
    surely a string, by the reader that sees its names (``str(..)``, where nothing hides the builtin)."""
    if args:
        if all(_spread(one) for one in args):
            return E.Template("concat", (E.Hole(x),), x.span)  # they may hand nothing: the message unformatted, or not
        if isinstance(x, E.Constant) and isinstance(x.value, str):
            if any(_spread(one) for one in args):
                return _percent_template(x.value, _Operand(None, None), x.span)
            if len(args) == 1:
                return _percent_template(x.value, _lazy_one(args[0]), x.span)
            return _percent_template(x.value, _Operand(list(args), False), x.span)
        return E.Template("concat", (E.Hole(x),), x.span)
    if isinstance(x, E.Template) and x.style == "fstring":
        return E.Template("fstring", x.parts, x.span)
    if isinstance(x, E.Constant) and isinstance(x.value, str):
        return E.Template("concat", _joined((E.Literal(x.value),)), x.span)
    if isinstance(x, E.BinOp) and x.op == "Mod" and isinstance(x.left, E.Constant) and isinstance(x.left.value, str):
        return _percent_template(x.left.value, _operand(x.right), x.span)
    if isinstance(x, E.Call) and _is_format(x):
        parts = _format(x)
        return None if parts is None else E.Template("format", parts, x.span)
    if isinstance(x, E.BinOp) and x.op == "Add":
        operands = _added(x)
        if any(_texty(one) or is_text(one) for one in operands):
            return E.Template("concat", _joined(part for one in operands for part in _concat_part(one)), x.span)
    return E.Template("concat", (E.Hole(x),), x.span)


def _spread(x: E.Expr) -> bool:
    return isinstance(x, E.Other) and x.ast_type == "Starred"


# --- %: printf-style ---


@dataclass(frozen=True)
class _Operand:
    """A ``%``'s right operand as the text reads it: *items*, the values it hands by position where their number is
    known (a tuple display's items; any other single value as one), else None; *mapping*: whether Python's ``%``
    takes it as a mapping -- any object it can index that is neither a tuple nor a str (CPython's PyUnicode_Format:
    a dict, but a list too, so ``'x' % [1]`` prints ``x``) -- True, False, or None where not known."""

    items: Optional[list[E.Expr]]
    mapping: Optional[bool]


def _operand(right: E.Expr) -> _Operand:
    """``text % right``'s operand: a tuple display by its items (not known where one is a spread); a dict or list
    display a mapping taken whole by an unkeyed conversion; a set display or a str / number constant one value;
    anything else not known (``'%s' % t`` prints ``t[0]`` where t is a one-item tuple and t otherwise, so its hole
    has no value rather than one that may be wrong: the querier's 1c6ff4ed 2)."""
    if isinstance(right, E.Container):
        if right.kind == "tuple":
            if any(_spread(one) for one in right.elts):
                return _Operand(None, None)
            return _Operand(list(right.elts), False)
        return _Operand([right], right.kind in ("dict", "list"))
    if isinstance(right, E.Constant):
        return _Operand([right], False)
    return _Operand(None, None)


def _lazy_one(one: E.Expr) -> _Operand:
    """logging's operand for one argument: the argument itself where it is a non-empty mapping, else a one-item
    tuple of it.  A non-empty dict display is a mapping; another display or a constant is not; anything else may be
    either -- one item that may be a mapping."""
    if isinstance(one, E.Container) and one.kind == "dict" and one.elts:
        return _Operand([one], True)
    if isinstance(one, (E.Container, E.Constant)):
        return _Operand([one], False)
    return _Operand([one], None)


def formatter_template(fmt: str) -> Optional[E.Template]:
    """A logging Formatter's format string as a percent Template (spec 7.4 / v0.44 N6, built at v0.45.13): Formatter
    writes ``fmt % record.__dict__``, so every hole is keyed (``%(name)-12s``, its conversion as written) and holds no
    value -- a LogRecord's attribute.  None where Python's parser refuses the text."""
    return _percent_template(fmt, _Operand(None, True), None)


def _percent_template(text: str, operand: _Operand, span: Optional[Span]) -> Optional[E.Template]:
    parts = _percent(text, operand)
    return None if parts is None else E.Template("percent", parts, span)


def _percent(text: str, operand: _Operand) -> Optional[tuple[Part, ...]]:
    """*text* % *operand*: literals and one hole per conversion; None where Python raises whatever the values are --
    a text its parser refuses; a key with an operand that is not a mapping; with a mapping, unkeyed conversions that
    take more than one argument or come after a keyed one; a number of arguments other than the conversions take
    where both are known (R502 4).  A raise that hangs on a value (a key missing, ``%d`` of a str) keeps the record,
    as does an operand that may or may not be a mapping."""
    conversions = _conversions(text)
    if conversions is None:
        return None  # the parser refuses the text: Python raises
    takers = [one for one in conversions if one.type != "%"]
    keyed = [one for one in takers if one.key is not None]
    unkeyed = [one for one in takers if one.key is None]
    wanted = sum(_takes(one) for one in takers)
    if any(one.star_width or one.star_precision for one in keyed):
        return None  # a * takes a positional argument a mapping does not hand: not enough arguments
    items: Optional[list[E.Expr]] = None
    if operand.mapping is False:
        if keyed or operand.items is None or wanted != len(operand.items):
            return None  # format requires a mapping / not enough arguments / not all arguments converted
        items = operand.items
    elif operand.mapping is True:
        first_key = min((one.start for one in keyed), default=len(text))
        if sum(_takes(one) for one in unkeyed) > 1 or any(one.start > first_key for one in unkeyed):
            return None  # not enough arguments
        if unkeyed and not keyed:
            items = operand.items  # the operand itself, taken whole
    elif operand.items is not None and not keyed:
        if wanted > len(operand.items):
            return None  # one item, or one mapping: either way too few
        if wanted == len(operand.items):
            items = operand.items
    parts: list[Part] = []
    at, taken = 0, 0
    for one in conversions:
        parts.append(E.Literal(text[at : one.start]))
        at = one.end
        if one.type == "%":
            parts.append(E.Literal("%"))
            continue
        taken += _takes(one) - 1  # a * width or precision takes an argument of its own first
        value = items[taken] if items is not None and taken < len(items) else None
        taken += 1
        parts.append(E.Hole(value, written=text[one.start : one.end]))
    parts.append(E.Literal(text[at:]))
    return _joined(parts)


def _takes(one: _Conversion) -> int:
    """How many arguments a conversion takes: one, and one more for each ``*``."""
    return 1 + int(one.star_width) + int(one.star_precision)


# --- str.format ---


def _is_format(x: E.Call) -> bool:
    func = x.func
    return (isinstance(func, E.Attribute) and func.attr == "format" and isinstance(func.value, E.Constant)
            and isinstance(func.value.value, str))  # fmt: skip


def _format(x: E.Call) -> Optional[tuple[Part, ...]]:
    """``"text".format(...)``: literals and one hole per field; None where Python raises -- a text the parser refuses,
    automatic and manual numbering mixed, a position past the arguments or a name no keyword gives where no spread
    may supply it (R502 4).  A field's argument is its name up to the first ``.`` or ``[`` (``{.attr}`` and ``{}``
    are numbered automatically); a field in a format spec takes its argument too, after the field it sits in."""
    assert isinstance(x.func, E.Attribute) and isinstance(x.func.value, E.Constant)
    text = x.func.value.value
    assert isinstance(text, str)
    formatter = string.Formatter()
    try:
        fields = list(formatter.parse(text))
    except ValueError:
        return None
    spread = any(_spread(one) for one in x.args)
    spread_named = any(one.arg is None for one in x.keywords)
    named = {one.arg: one.value for one in x.keywords if one.arg is not None}
    numbering: list[str] = []  # "auto" / "manual", as met
    auto = [0]

    def argument(field: str) -> Optional[tuple[Optional[E.Expr], bool]]:
        """(the value, whether the field is the argument itself) for *field*; None where Python raises."""
        head = re.split(r"[.\[]", field, maxsplit=1)[0]
        whole = head == field
        if head == "":
            numbering.append("auto")
            index = auto[0]
            auto[0] += 1
        elif head.isdigit():
            numbering.append("manual")
            index = int(head)
        else:
            if head not in named:
                return None if not spread_named else (None, whole)
            return named[head], whole
        if "auto" in numbering and "manual" in numbering:
            return None
        if spread:
            return None, whole
        if index >= len(x.args):
            return None
        return x.args[index], whole

    parts: list[Part] = []
    for literal, field, spec, conversion in fields:
        parts.append(E.Literal(literal))
        if field is None:
            continue
        found = argument(field)
        if found is None:
            return None
        value, whole = found
        try:
            nested = [inner for _text, inner, _spec, _conversion in formatter.parse(spec or "") if inner is not None]
        except ValueError:
            return None
        if any(argument(inner) is None for inner in nested):
            return None
        written = "{" + field + (f"!{conversion}" if conversion else "") + (f":{spec}" if spec else "") + "}"
        parts.append(E.Hole(value if whole else None, written=written))
    return _joined(parts)


# --- concatenation ---


def _added(x: E.Expr) -> list[E.Expr]:
    """The operands of a ``+`` chain, left to right."""
    if isinstance(x, E.BinOp) and x.op == "Add":
        return [*_added(x.left), *_added(x.right)]
    return [x]


def _texty(x: E.Expr) -> bool:
    """Whether *x* is a string by its own form, so a ``+`` chain it stands in joins strings."""
    return (isinstance(x, E.Constant) and isinstance(x.value, str)) or (
        isinstance(x, E.Template) and x.style == "fstring"
    )


def _concat_part(x: E.Expr) -> tuple[Part, ...]:
    if isinstance(x, E.Constant) and isinstance(x.value, str):
        return (E.Literal(x.value),)
    if isinstance(x, E.Template) and x.style == "fstring":
        return x.parts
    return (E.Hole(x),)


def _joined(parts) -> tuple[Part, ...]:  # type: ignore[no-untyped-def]
    """*parts* with adjacent literals joined and empty ones dropped."""
    out: list[Part] = []
    for one in parts:
        if isinstance(one, E.Literal):
            if not one.text:
                continue
            if out and isinstance(out[-1], E.Literal):
                out[-1] = E.Literal(out[-1].text + one.text)
                continue
        out.append(one)
    return tuple(out)


# --- the PrintSite record (spec 11.1 v0.44; M1 step 3d) -------------------------------------------------------------

#: A PrintSite's level: the stdlib level the method writes at, ``print`` for the builtin print(), ``unknown`` where
#: ``log(level, ...)``'s level is no constant (N2).
LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL", "print", "unknown")
#: A PrintKey's logger when no Logger is known: the logger is ``unknown`` (N4).
UNKNOWN_LOGGER = "unknown"


@dataclass(frozen=True)
class PrintKey:
    """One PrintSite record's key (spec 11.1 v0.44, D1): the call's *site*, the *logger* it prints through -- a
    Logger's key (its maker call's SiteKey), the print function's own parameter by its place (``{parameter: i}``:
    its index in FlowView.params_of, ``self`` counted; a reader fills it per caller, reading arguments_at by that
    parameter's name), or None (``unknown``) -- and *template*, the message's place among the site's templates for
    that logger, in :func:`template_order`."""

    site: SiteKey
    logger: Union[SiteKey, int, None]
    template: int


@dataclass(frozen=True)
class PrintSite:
    """A line a log call may print (spec 11.1 v0.44; design 2.11 section 1.1): one record per (site, logger,
    template) (D1).  *template* is the message's Template with the logger's prefix in its ``prefix`` -- the Logger's
    prefix parts, in their order, so a prefix hole's place is the Logger's mark hole's place at every print of that
    Logger (readers compare a mark's captures across prints by it); ``()`` where the logger marks nothing; one
    valueless hole where the prefix is not known (D2: a Logger whose prefix is null, a logger handed in, or one not
    known).  Readers tie a line to a row, or group lines into runs, only on the captures :func:`texts.sole_holes`
    signs (spec 7.4 v0.44.5)."""

    key: PrintKey
    scope: Scope
    level: str
    template: E.Template
    #: The record premises its reading rests on (core.census keys; M1 step 5a): module-stores-seen where its logger was
    #: read through a module global.  Written only where some.
    premises: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.level not in LEVELS:
            raise ValueError(f"not a print level: {self.level!r}")
        if not all(isinstance(one, str) for one in self.premises) or not set(self.premises) <= set(
                census.PREMISE_KEYS) or len(set(self.premises)) != len(self.premises):  # fmt: skip
            raise ValueError(f"a PrintSite's premises are census premise keys, each once: {self.premises!r}")
        if self.key.template < 0:
            raise ValueError("a template's place is from 0")


class LoggerTexts(Protocol):
    """What :func:`filled` reads of a logger (panda.loggers.Logger has both): its prefix, None where not known, and
    the suffixes a print through it may end with, None where no one form is known."""

    @property
    def prefix(self) -> Optional[E.Template]: ...

    def suffixes(self) -> Optional[tuple[tuple[Part, ...], ...]]: ...


def filled(template: E.Template, logger: Optional[LoggerTexts],
           carried: Optional[Sequence[Sequence[Part]]]) -> list[E.Template]:  # fmt: skip
    """A record's message parts with a logger's prefix and suffix around them (spec 7.4 / 11.3 v0.44.7; the auditor's
    R508 / R509): one Template per suffix the logger may write, the one without first -- the logger's prefix parts
    (one valueless hole where not known, D2) and each of its suffixes.  *logger* None: a logger not known -- a
    PrintSite's ``unknown``, or a ``{parameter: i}`` a reader does not fill, or fills with a logger not known or
    itself a parameter -- whose suffix may be none or any a chain carries (*carried*, the dump's
    ``carried_suffixes``).  A suffix not known as one set of choices -- the logger's, or *carried* None -- is one
    valueless hole: nothing or anything (R506 (a)).  The holes are keyed by their places (texts.hole_keys); the
    readers match each Template the list holds."""
    choices: Optional[tuple[tuple[Part, ...], ...]]
    if logger is None:
        prefix: tuple[Part, ...] = (E.Hole(None),)
        choices = None if carried is None else ((), *(tuple(one) for one in carried))
    else:
        prefix = logger.prefix.parts if logger.prefix is not None else (E.Hole(None),)
        choices = logger.suffixes()
    if choices is None:
        choices = ((E.Hole(None),),)
    return [E.Template(template.style, template.parts, template.span, prefix, suffix)
            for suffix in dict.fromkeys(choices)]  # fmt: skip


def carried_json(carried: Optional[Sequence[Sequence[Part]]]) -> Optional[list[dict[str, Any]]]:
    """*carried* as the dump's ``carried_suffixes`` holds it: each suffix a concat Template's JSON; None stays null."""
    return None if carried is None else [E.to_json(E.Template("concat", tuple(one))) for one in carried]


def carried_from_json(value: Any) -> Optional[tuple[tuple[Part, ...], ...]]:
    """The *carried* :func:`carried_json` writes (``[]`` where the dump leaves the field out); raises ValueError on
    another form."""
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError("carried_suffixes is a list or null")
    read = []
    for one in value:
        template = E.from_json(one)
        if not isinstance(template, E.Template) or template.style != "concat" or template.prefix or not template.parts:
            raise ValueError("a carried suffix is a concat Template of parts")
        read.append(template.parts)
    return tuple(read)


# --- the corpus writers no PrintSite reads (spec 11.1 v0.44.7; M1 step 3 part 3) --------------------------------------

#: The forms of an UnreadWriter (the auditor's R503 / R505 / R506 / R511): a closed list.
UNREAD_FORMS = ("method-outside-list", "stream-write", "handed-out", "level-reference", "traceback-appended",
                "message-by-keyword", "file-write")  # fmt: skip
#: The forms that write through a Logger, so the record names it (``unknown`` where the walk ties none).
LOGGER_FORMS = ("method-outside-list", "handed-out", "level-reference", "traceback-appended", "message-by-keyword")
#: The forms that write into a target the record names: a stream's Expr, a file's path or file object's Expr.
TARGET_FORMS = ("stream-write", "file-write")
#: What a file-write's target is (M1 step 5b-1; R631 1): ``file-path``, the written file's own path (open's, os.open's,
#: shutil.copyfile's, os.rename's destination ...), whose known last component names the file; ``other``, a target
#: that may be a directory (shutil.copy / move / copytree, make_archive, unpack_archive, extractall / extract) or is a
#: file object, a descriptor or a Path object -- no file by its last component.
TARGET_KINDS = ("file-path", "other")


@dataclass(frozen=True)
class UnreadWriter:
    """A corpus writer no PrintSite reads (spec 11.1 v0.44.7): where it is -- a call's *site*, or the Span of a
    reference or a store that is no call (level-reference, handed-out by a store) --, its *form* (:data:`UNREAD_FORMS`),
    the *logger* it writes through for :data:`LOGGER_FORMS` (a Logger's key, the function's own parameter's place
    ``{parameter: i}``, or None: ``unknown``), and the *target* it writes into for :data:`TARGET_FORMS` (an Expr,
    None where not read).  Step 5's unread_writers_of counts it for the files its logger or target gives."""

    site: Union[SiteKey, Span]
    form: str
    logger: Union[SiteKey, int, None] = None
    target: Optional[E.Expr] = None
    #: M1 step 5b-1 (the spec's v0.44.10 5b bullet): the record premises the tie's walk rests on (module-stores-seen,
    #: callers-seen), as a PrintSite's; the reason the tie's walk stopped on, where it did -- the writer is then
    #: ``unknown`` (logger None), never a stand-in's makers; for a file-write, what its target is (TARGET_KINDS).
    premises: tuple[str, ...] = ()
    reason: Optional[str] = None
    target_kind: Optional[str] = None

    def __post_init__(self) -> None:
        if self.form not in UNREAD_FORMS:
            raise ValueError(f"not an unread writer's form: {self.form!r}")
        if self.logger is not None and self.form not in LOGGER_FORMS:
            raise ValueError(f"{self.form} writes through no logger")
        if self.target is not None and self.form not in TARGET_FORMS:
            raise ValueError(f"{self.form} names no target")
        if (self.premises or self.reason is not None) and self.form not in LOGGER_FORMS:
            raise ValueError(f"{self.form} ties no logger: no premises, no reason")
        if self.reason is not None and self.logger is not None:
            raise ValueError("a tie that stopped on a reason is unknown")
        if self.reason is not None and self.reason not in WALK_REASONS:
            raise ValueError(f"a tie's reason is one of the walk's {WALK_REASONS}: {self.reason!r}")
        if self.target_kind is not None and (self.form != "file-write" or self.target_kind not in TARGET_KINDS):
            # None on a file-write: not said (a dump before step 5b-1), read as `other` -- no file by its name
            raise ValueError(f"only a file-write says what its target is, one of {TARGET_KINDS}: {self.target_kind!r}")
        if list(self.premises) != [one for one in census.PREMISE_KEYS if one in self.premises]:
            raise ValueError(f"premises are census keys, each once, in order: {self.premises}")


def unread_writer_json(writer: UnreadWriter) -> dict[str, Any]:
    """*writer* as the dump's ``unread_writers`` holds it: ``site`` a SiteKey's or a Span's JSON, ``logger`` where the
    form writes through one, ``target`` where it writes into one."""
    out: dict[str, Any] = {"site": K.to_json(writer.site), "form": writer.form}
    if writer.form in LOGGER_FORMS:
        logger = writer.logger
        out["logger"] = (UNKNOWN_LOGGER if logger is None else
                         {"parameter": logger} if isinstance(logger, int) else K.to_json(logger))  # fmt: skip
    if writer.form in TARGET_FORMS:
        out["target"] = None if writer.target is None else E.to_json(writer.target)
    if writer.target_kind is not None:
        out["target_kind"] = writer.target_kind
    if writer.premises:
        out["premises"] = list(writer.premises)
    if writer.reason is not None:
        out["reason"] = writer.reason
    return out


def unread_writer_from_json(value: Any) -> UnreadWriter:
    """The UnreadWriter *value* writes (the inverse of :func:`unread_writer_json`); raises ValueError on another
    form."""
    if not isinstance(value, dict) or not {"site", "form"} <= set(value) <= {"site", "form", "logger", "target",
                                                                              "target_kind", "premises", "reason"}:
        raise ValueError("not an unread writer's fields")
    form = value["form"]
    if form not in UNREAD_FORMS or ("logger" in value) != (form in LOGGER_FORMS) or (
            "target" in value) != (form in TARGET_FORMS):  # fmt: skip
        raise ValueError(f"an unread writer of form {form!r} has its own fields")
    held = value["site"]
    site = K.from_json(held, "SiteKey" if isinstance(held, dict) and "kind" in held else "Span")
    logger: Union[SiteKey, int, None] = None
    if "logger" in value and value["logger"] != UNKNOWN_LOGGER:
        named = value["logger"]
        if isinstance(named, dict) and set(named) == {"parameter"} and isinstance(named["parameter"], int):
            logger = named["parameter"]
        else:
            read = K.from_json(named, "SiteKey")
            assert isinstance(read, SiteKey)
            logger = read
    target = E.from_json(value["target"]) if value.get("target") is not None else None
    assert isinstance(site, (SiteKey, Span))
    return UnreadWriter(site, form, logger, target, tuple(value.get("premises", ())), value.get("reason"),
                        value.get("target_kind"))  # fmt: skip


def reading(template: E.Template) -> str:
    """A template's reading (7.4 ``reading(t)``): its parts' literals, each hole as ``{}`` (its prefix left out: one
    logger's, alike across the site's records)."""
    return "".join(one.text if isinstance(one, E.Literal) else "{}" for one in template.parts)


def template_order(templates: Sequence[E.Template]) -> list[E.Template]:
    """*templates* in D1's order (spec 11.1): by reading, then the first hole value's Span, then the canonical JSON of
    the parts (to_json, keys sorted) -- stable across builds of one pin; across pins, pair by reading."""

    def first_hole(template: E.Template) -> tuple:
        for one in template.parts:
            span: Optional[Span] = getattr(one.value, "span", None) if isinstance(one, E.Hole) else None
            if span is not None:
                return (span.module.path, span.line, span.col)
        return ()

    def canonical(template: E.Template) -> str:
        return json.dumps(E.to_json(E.Template(template.style, template.parts)), sort_keys=True)

    return sorted(dict.fromkeys(templates), key=lambda one: (reading(one), first_hole(one), canonical(one)))


def print_site_json(site: PrintSite) -> dict[str, Any]:
    """*site* as the dump's ``print_sites`` holds it (spec 11.1): its key, and site / scope / level / template /
    logger beside it."""
    logger: object = UNKNOWN_LOGGER
    if isinstance(site.key.logger, SiteKey):
        logger = K.to_json(site.key.logger)
    elif isinstance(site.key.logger, int):
        logger = {"parameter": site.key.logger}
    return {
        "key": {"site": K.to_json(site.key.site), "logger": logger, "template": site.key.template},
        "site": K.to_json(site.key.site),
        "scope": K.to_json(site.scope),
        "level": site.level,
        "template": E.to_json(site.template),
        "logger": logger,
        **({"premises": list(site.premises)} if site.premises else {}),
    }


def print_site_from_json(value: Any) -> PrintSite:
    """The PrintSite *value* writes (the inverse of :func:`print_site_json`); raises ValueError on another form."""
    fields = {"key", "site", "scope", "level", "template", "logger"}
    if not isinstance(value, dict) or not fields <= set(value) <= fields | {"premises"}:
        raise ValueError("not a PrintSite's fields")
    premises = value.get("premises", [])
    if not isinstance(premises, list) or not premises and "premises" in value:
        raise ValueError("a PrintSite's premises are a list, written only where some")
    key = value["key"]
    if not isinstance(key, dict) or set(key) != {"site", "logger", "template"} or key["site"] != value["site"]:
        raise ValueError("a PrintSite's key names its site")
    if key["logger"] != value["logger"] or not isinstance(key["template"], int) or isinstance(key["template"], bool):
        raise ValueError("a PrintSite's key names its logger and a template's place")
    site = K.from_json(key["site"], "SiteKey")
    held = key["logger"]
    logger: Union[SiteKey, int, None]
    if held == UNKNOWN_LOGGER:
        logger = None
    elif isinstance(held, dict) and set(held) == {"parameter"} and isinstance(held["parameter"], int):
        logger = held["parameter"]
    else:
        read = K.from_json(held, "SiteKey")
        assert isinstance(read, SiteKey)
        logger = read
    template = E.from_json(value["template"])
    if not isinstance(template, E.Template):
        raise ValueError("a PrintSite's template is a Template")
    assert isinstance(site, SiteKey)
    scope = K.from_json(value["scope"], "Scope")
    if not isinstance(value["level"], str):
        raise ValueError("a PrintSite's level is a string")
    return PrintSite(PrintKey(site, logger, key["template"]), scope, value["level"], template,  # type: ignore[arg-type]
                     tuple(premises))  # fmt: skip


# --- what each caller hands a print's parameter (M1 step 5a-2; design_5a2 section 1, R575 (d), R577, R580) --------

#: Why a caller entry's loggers are null (closed): the walk's reasons -- panda.loggers.UNREAD["wraps"], checked equal
#: there (core cannot import panda) -- and ``no argument`` (a spread fills the parameter, or nothing says what does).
HANDED_REASONS = ("depth", "caller unresolved", "walked past", "outside", "no caller", "rebound elsewhere",
                  "scope not read", "stored by a computed name", "run through the class's own attribute code",
                  "stored where the walk does not read", "class order not read", "no argument")  # fmt: skip
#: The walk's own reasons (HANDED_REASONS but a caller's ``no argument``): what an UnreadWriter's stopped tie names.
WALK_REASONS = tuple(one for one in HANDED_REASONS if one != "no argument")


@dataclass(frozen=True)
class HandedCaller:
    """One call into a print's function and what it hands the print's parameter: *loggers*, the Logger keys the walk
    from its argument reached where it followed every path ("any of these"), else None with the *reasons*
    (:data:`HANDED_REASONS`, each once, in that order; written only and always where *loggers* is None); *premises*,
    the record premises the walk's reading rests on (core.census keys)."""

    caller_site: SiteKey
    loggers: Optional[tuple[SiteKey, ...]]
    reasons: tuple[str, ...] = ()
    premises: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (self.loggers is None) != bool(self.reasons):
            raise ValueError("a caller entry's reasons are written only and always where its loggers are null")
        if not all(isinstance(one, str) for one in self.reasons) or list(self.reasons) != [
                one for one in HANDED_REASONS if one in self.reasons]:  # fmt: skip
            raise ValueError(f"a caller entry's reasons are {HANDED_REASONS} keys, each once, in order: {self.reasons}")
        if not all(isinstance(one, str) for one in self.premises) or not set(self.premises) <= set(
                census.PREMISE_KEYS) or len(set(self.premises)) != len(self.premises):  # fmt: skip
            raise ValueError(f"a caller entry's premises are census premise keys, each once: {self.premises!r}")
        if self.loggers is not None and len(set(self.loggers)) != len(self.loggers):
            raise ValueError("a caller entry names each Logger once")


@dataclass(frozen=True)
class HandedLoggers:
    """What the calls into *def_* hand its parameter *param* (its place in FlowView.params_of, ``self`` counted: a
    PrintSite's ``{parameter: i}``): one entry per caller Sites.callers_of lists, *complete* where that list is every
    call, else *stops* naming what may be missing -- callers_of's, and ``reference:<form>`` for each form the
    unheld-references census found the definition's name loaded in (core.unheld).  A reader filling per caller adds
    one fill of its own where the list is not complete (R575 (d)).  *premises*: the keys a list rests on where a held
    premise's rule dropped its last stops -- named only by the reader's core.view.handed_loggers_of on a dump, never in
    a record (design hand-ins d2 section 4): :func:`handed_json` refuses a record that names one."""

    def_: K.DefKey
    param: int
    callers: tuple[HandedCaller, ...]
    complete: bool
    stops: tuple[str, ...]
    premises: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.complete != (not self.stops):
            raise ValueError("a handed list is complete exactly where it has no stop")
        if self.premises and not self.complete:
            raise ValueError("a handed list names premises only where it is complete")
        if isinstance(self.param, bool) or not isinstance(self.param, int) or self.param < 0:
            raise ValueError("a parameter's place is an int from 0")
        if len({one.caller_site for one in self.callers}) != len(self.callers):
            raise ValueError("a handed list names each caller once")


def handed_json(record: HandedLoggers) -> dict[str, Any]:
    """*record* as the dump's ``handed_loggers`` holds it: reasons and premises written only where some.  A record
    never rests on a premise (design hand-ins d2 section 4): one whose list names premises is refused."""
    if record.premises:
        raise ValueError("a handed_loggers record never rests on a premise: a reader names them at read time")
    return {
        "def": K.to_json(record.def_),
        "param": record.param,
        "callers": [{"caller_site": K.to_json(one.caller_site),
                     "loggers": None if one.loggers is None else [K.to_json(key) for key in one.loggers],
                     **({"reasons": list(one.reasons)} if one.reasons else {}),
                     **({"premises": list(one.premises)} if one.premises else {})}
                    for one in record.callers],
        "complete": record.complete,
        "stops": list(record.stops),
    }  # fmt: skip


def handed_from_json(value: Any) -> HandedLoggers:
    """The :class:`HandedLoggers` :func:`handed_json` writes; raises ValueError on another form."""
    if not isinstance(value, dict) or set(value) != {"def", "param", "callers", "complete", "stops"}:
        raise ValueError("not a handed_loggers record's fields")
    if not isinstance(value["callers"], list) or not isinstance(value["stops"], list) or not isinstance(
            value["complete"], bool):  # fmt: skip
        raise ValueError("a handed_loggers record's callers and stops are lists, complete a bool")
    callers = []
    for one in value["callers"]:
        if not isinstance(one, dict) or not {"caller_site", "loggers"} <= set(one) <= {
                "caller_site", "loggers", "reasons", "premises"}:  # fmt: skip
            raise ValueError("not a caller entry's fields")
        for name in ("reasons", "premises"):
            if name in one and (not isinstance(one[name], list) or not one[name]):
                raise ValueError(f"a caller entry's {name} are a list, written only where some")
        loggers = one["loggers"]
        if loggers is not None and not isinstance(loggers, list):
            raise ValueError("a caller entry's loggers are a list or null")
        site = K.from_json(one["caller_site"], "SiteKey")
        read = None if loggers is None else tuple(K.from_json(key, "SiteKey") for key in loggers)
        if not isinstance(site, SiteKey) or read is not None and not all(isinstance(key, SiteKey) for key in read):
            raise ValueError("a caller entry's site and loggers are SiteKeys")
        callers.append(HandedCaller(site, read, tuple(one.get("reasons", ())),  # type: ignore[arg-type]
                                    tuple(one.get("premises", ()))))  # fmt: skip
    if not all(isinstance(one, str) for one in value["stops"]):
        raise ValueError("a handed_loggers record's stops are strs")
    def_ = K.from_json(value["def"], "DefKey")
    if not isinstance(def_, K.DefKey):
        raise ValueError("a handed_loggers record's def is a DefKey")
    return HandedLoggers(def_, value["param"], tuple(callers), value["complete"], tuple(value["stops"]))


def handed_loggers_of(fragment: Any, def_: K.DefKey, param: int) -> Optional[HandedLoggers]:
    """What the calls into *def_* hand its parameter *param* (R575 (d), R577): None where the dump has no
    ``handed_loggers``; ValueError where it has the field but no record of that pair -- no PrintSite holds that
    parameter, so the asker misreads the records."""
    return HandedLoggersReader(fragment).of(def_, param)


class HandedLoggersReader:
    """:func:`handed_loggers_of` over one fragment, its records parsed once (the querier's profile: a scan per call
    parsed 444,960 records for 10,545 asks; R1241 / R1242).  The records are read in order as far as an ask needs and
    kept by (def_, param), the first record of a pair winning, so every answer -- a record, None, a ValueError,
    a malformed record's ValueError once an ask reaches it -- is the scan's."""

    def __init__(self, fragment: Any) -> None:
        store.require_fragment(fragment, "handed_loggers_of")
        self.held: Optional[list[Any]] = getattr(fragment, "handed_loggers", None)
        self.index: dict[tuple[K.DefKey, int], HandedLoggers] = {}
        self.read = 0  # the records parsed so far, in order

    def of(self, def_: K.DefKey, param: int) -> Optional[HandedLoggers]:
        if self.held is None:
            return None
        found = self.index.get((def_, param))
        while found is None and self.read < len(self.held):
            record = handed_from_json(self.held[self.read])  # a malformed record raises here, as the scan's did
            self.read += 1
            self.index.setdefault((record.def_, record.param), record)
            if record.def_ == def_ and record.param == param:
                found = self.index[(def_, param)]
        if found is None:
            raise ValueError(f"no handed_loggers record of {K.display(def_)} parameter {param}: no PrintSite holds it")
        return found
