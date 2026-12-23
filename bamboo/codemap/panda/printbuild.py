"""The PrintSite builder (M1 step 3; design x13_cx/p228/M1/design_m1.md 2.11 section 1.1, spec 11.1 v0.44): one
record per (log call, logger, message template) (D1).

- A log call: a call of a logger's method by its name (today's rule): :data:`LEVEL_OF`'s, ``log(level, msg, ...)``
  (a constant level by its name, else ``unknown``), or the builtin ``print`` (level ``print``: its arguments joined
  by its ``sep``; ``file`` and ``flush`` say where, not what; another keyword or a spread gives one valueless hole).
  ``sendMsg`` writes to ``panda.log`` through panda.mon's handlers, not to the logger's file: not read (the auditor's
  R503, named as an unread writer); ``keepMsg`` writes no line.
- Its loggers: the receiver walked as a wrapper's logger is (:class:`~.loggerbuild.WrapsWalk`), the print's own
  function stopping the walk at its parameters -- a maker reached is a Logger's key, a parameter ``{parameter: i}``
  (a reader fills it per caller), and ``unknown`` where the walk was not complete or reached none.  A wrapper's
  method takes the message alone (:data:`WRAPPER_METHODS`): a call of a method its class lacks, or with more than the
  message, raises and prints nothing -- no record for that Logger (R502 3).  logging's lazy arguments are read for a
  stdlib logger, a parameter and ``unknown``.
- Its messages: the message Expr read by :func:`core.prints.message_template` (none where Python raises: no record);
  a name along its reaching bindings (D6): each binding's value as a message, the name's own earlier value in it (a
  ``+=``'s, or a plain hole of the same name: ``msg = msg + x``, ``f"{msg} x"``) read along its bindings in turn; a
  binding that reaches its own read -- a message grown in a loop, by data flow -- one hole (the name's Expr), as
  any binding with no value read.  Several give several records.
- Its prefix and suffix by :func:`core.prints.filled` (v0.44.7): the Logger's prefix parts, in order (a hole's place
  is the Logger's at every print of it), one valueless hole where not known (D2); one record per suffix the Logger
  may write, the one without first -- for ``unknown`` none or any a chain carries (R508).  A ``{parameter: i}``
  record holds one valueless prefix hole and no suffix: a reader fills both per caller with filled.
- The builtin print goes through no logger: its record's prefix and suffix are () (R510 4); its PrintKey's logger
  stays ``unknown``.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Iterator, Mapping, Optional, Sequence, Union

from bamboo.codemap.core import census
from bamboo.codemap.core import expr as E
from bamboo.codemap.core import prints as P
from bamboo.codemap.core.callerswatch import watch_of
from bamboo.codemap.core.calls import imports_of
from bamboo.codemap.core.flowview import SCOPE_NOT_READ, FlowView, ViewError
from bamboo.codemap.core.keys import Binding, DefKey, Module, OutsideType, SiteKey, Span
from bamboo.codemap.core.types_mypy import ClassObject
from bamboo.codemap.core.view import Sites
from bamboo.codemap.panda import loggers as L
from bamboo.codemap.panda.loggerbuild import WrapsWalk

#: A logger's methods writing a line at a level, by their names -> the level's name (N2; core/callfacts.LOG_LEVELS's
#: names, ``fatal`` beside them).
LEVEL_OF = {"debug": "DEBUG", "info": "INFO", "warning": "WARNING", "warn": "WARNING", "error": "ERROR",
            "exception": "ERROR", "critical": "CRITICAL", "fatal": "CRITICAL"}  # fmt: skip
_NUMBERED = {10: "DEBUG", 20: "INFO", 30: "WARNING", 40: "ERROR", 50: "CRITICAL"}
#: The methods a wrapper class writes a line with, by a Logger's kind: panda-common's LogWrapper (41295a0, which
#: make_logger and create_tagged_logger make) and the corpus's MsgWrapper.  Each takes the message alone (R502 3).
_LOG_WRAPPER = frozenset({"debug", "info", "error", "warning", "critical"})
WRAPPER_METHODS = {"LogWrapper": _LOG_WRAPPER, "make_logger": _LOG_WRAPPER, "create_tagged_logger": _LOG_WRAPPER,
                   "MsgWrapper": frozenset({"debug", "info", "error", "warning"})}  # fmt: skip
#: print's keywords that say where the line goes, not what it holds.
_PRINT_WHERE = frozenset({"file", "flush"})
#: How many bindings deep a message name is read (D6).
MESSAGE_DEPTH = 3
#: How many names deep a text of literals is read (``whole = sql + comment``).
TEXT_DEPTH = 4
Logger = Union[SiteKey, int, None]


@dataclasses.dataclass(frozen=True)
class LogCall:
    """A log call as the builder reads it: the *method*'s name (``print`` for the builtin), its *level*, the
    *message*, the arguments after it (*args*), the *receiver* (None for print), and *plain*: passed no keyword and
    no spread -- the call a wrapper's method takes."""

    method: str
    level: str
    message: E.Expr
    args: tuple[E.Expr, ...]
    receiver: Optional[E.Expr]
    plain: bool


class PrintBuilder:
    """Every PrintSite of one build, on its views, the 2c walk and the build's Loggers by key.  *noted* counts the
    (site, logger) pairs and messages given no record, and the messages read as grown, by why."""

    def __init__(self, flow: FlowView, sites: Sites, walk: WrapsWalk, loggers: Mapping[SiteKey, L.Logger],
                 carried: Optional[Sequence[Sequence[P.Part]]] = (), typed: Optional[Any] = None) -> None:  # fmt: skip
        """*typed*: mypy's answers (types_mypy.Types), by which a call spelled as a print whose receiver is no logger is
        none (:meth:`_no_logger`); without them each is one."""
        self.flow, self.sites, self.walk, self.loggers, self.carried = flow, sites, walk, loggers, carried
        self.typed = typed
        self._own = {"logging", *(module.path.split("/", 1)[0].removesuffix(".py") for module in flow.index.trees)}
        self._imported: dict[Module, dict[str, tuple[str, str]]] = {}
        self._texts: dict[Binding, tuple[Optional[str], bool]] = {}
        self.noted: dict[str, int] = {}

    def _note(self, why: str) -> None:
        self.noted[why] = self.noted.get(why, 0) + 1

    def build(self) -> list[P.PrintSite]:
        found: list[P.PrintSite] = []
        for scope in self.sites.scopes():
            for site in self.sites.calls_from(scope):
                if site.site.kind != "call":
                    continue
                try:
                    x = self.flow.expr_of(site.site.span)
                except ViewError:
                    continue
                read = self._log_call(x) if isinstance(x, E.Call) else None
                if read is None:
                    continue
                if self._no_logger(read.receiver):
                    self._note("site: its receiver's class is no logger's")
                    continue
                templates = P.template_order(self._messages(read.message, read.args))
                if not templates:
                    self._note("site: every message raises in Python")
                    continue
                loggers, premises = self._loggers(read.receiver, scope)
                for logger in loggers:
                    if not self._prints(read, logger):
                        continue
                    records = [held for template in templates for held in self._held(template, logger, read.method)]
                    for place, held in enumerate(records):
                        key = P.PrintKey(site.site, logger, place)
                        found.append(P.PrintSite(key, scope, read.level, held, premises))  # type: ignore[arg-type]
        return found

    def _imports(self, module: Module) -> dict[str, tuple[str, str]]:
        if module not in self._imported:
            self._imported[module] = imports_of(module.path, self.flow.index.trees.get(module))
        return self._imported[module]

    def _no_logger(self, receiver: Optional[E.Expr]) -> bool:
        """Whether *receiver* is no logger: mypy types it as classes outside the corpus alone, none of them a logger's
        (argparse's ``parser.error(..)``), or it is another module than logging, from outside the corpus (the exception
        ``socket.error(..)``) (R1774)."""
        span = getattr(receiver, "span", None)
        if self.typed is None or span is None:
            return False
        if isinstance(receiver, E.Name) and not receiver.bindings:
            dotted, name = self._imports(span.module).get(receiver.id, ("", ""))
            if dotted and not name and dotted.split(".", 1)[0] not in self._own:
                return True
        got = self.typed.receiver_classes(span)
        if not isinstance(got, tuple) or not got or any(self.typed.any_class(one) for one in got):
            return False
        held = [one.cls if isinstance(one, ClassObject) else one for one in got]
        return all(isinstance(one, OutsideType) and not one.fqname.startswith(("logging.", "pandacommon."))
                   for one in held)  # fmt: skip

    def _held(self, template: E.Template, logger: Logger, method: str) -> list[E.Template]:
        """The records' Templates for one message through *logger*: filled with its prefix and each suffix; a
        parameter's one, with a valueless prefix hole and no suffix, a reader fills per caller; the builtin print's
        one with neither -- it goes through no logger, so its line is the message alone (the auditor's R510 4)."""
        if method == "print":
            return [E.Template(template.style, template.parts, template.span)]
        if isinstance(logger, int):
            return [E.Template(template.style, template.parts, template.span, (E.Hole(None),))]
        made = self.loggers.get(logger) if isinstance(logger, SiteKey) else None
        return P.filled(template, made, self.carried)

    # --- the call ---

    def _log_call(self, call: E.Call) -> Optional[LogCall]:
        """A log call as :class:`LogCall`; None for any other call."""
        func = call.func
        spread = any(isinstance(one, E.Other) and one.ast_type == "Starred" for one in call.args)
        plain = not call.keywords and not spread
        if (isinstance(func, E.Name) and func.id == "print" and not func.bindings
                and (func.span is None or self.flow.name_stop(func.span) is None)):  # () may be unplaced (5a-3)
            return LogCall("print", "print", self._printed(call, spread), (), None, plain)
        if not isinstance(func, E.Attribute) or not call.args:
            return None
        if func.attr in LEVEL_OF:
            return LogCall(func.attr, LEVEL_OF[func.attr], call.args[0], call.args[1:], func.value, plain)
        if func.attr == "log" and len(call.args) >= 2:
            return LogCall("log", _level(call.args[0]), call.args[1], call.args[2:], func.value, plain)
        return None

    def _printed(self, call: E.Call, spread: bool) -> E.Expr:
        """print()'s line as one message: its arguments joined by ``sep`` (a str constant; " " where not given), each
        argument a hole unless a str; one hole of the call where it passes a spread, a ``sep`` not a constant str, an
        ``end`` other than the newline (the line goes on), or a keyword print does not take."""
        keywords = {one.arg: one.value for one in call.keywords}
        sep = keywords.get("sep")
        end = keywords.get("end")
        sep_text = " " if sep is None or _is_none(sep) else _str_constant(sep)
        plain_end = end is None or _is_none(end) or _str_constant(end) == "\n"
        unread = set(keywords) - _PRINT_WHERE - {"sep", "end"}
        if spread or sep_text is None or not plain_end or unread or None in keywords:
            return call
        if not call.args:
            return E.Constant("", "str", call.span)
        joined: E.Expr = call.args[0]
        for one in call.args[1:]:
            joined = E.BinOp("Add", E.BinOp("Add", joined, E.Constant(sep_text, "str")), one) if sep_text else \
                E.BinOp("Add", joined, one)
        return joined

    def _prints(self, read: LogCall, logger: Logger) -> bool:
        """Whether the call can print through *logger*: a wrapper's method takes the message alone, so a method its
        class lacks or more than the message raises (R502 3).  Counted where not."""
        if read.method == "print" or not isinstance(logger, SiteKey):
            return True
        made = self.loggers.get(logger)
        methods = WRAPPER_METHODS.get(made.kind) if made is not None else None
        if methods is None:
            return True
        if read.method not in methods:
            self._note(f"pair: {made.kind} has no {read.method}")  # type: ignore[union-attr]
            return False
        if read.args or not read.plain:
            self._note(f"pair: {made.kind} handed more than the message")  # type: ignore[union-attr]
            return False
        return True

    def _loggers(self, receiver: Optional[E.Expr], scope: object) -> tuple[list[Logger], tuple[str, ...]]:
        """The loggers a call prints through: each maker reached, each own parameter, and ``unknown`` (None) where
        the walk was not complete or reached none; and the record premises the walk's reading rests on (a module
        global read: module-stores-seen; a definition's callers read -- an enclosing def's parameter: callers-seen)."""
        if receiver is None or receiver.span is None:  # type: ignore[union-attr]
            return [None], ()
        own = scope if isinstance(scope, DefKey) else None
        watch = watch_of(self.walk.sites)
        with watch.record() as read:
            reached = self.walk.of(receiver.span, stop=own)  # type: ignore[union-attr]
        found: list[Logger] = [*reached.makers, *reached.handed]
        if reached.reasons or not found:
            found.append(None)
        premises = census.record_premises(reached.through_global, reached.through_callers, reached.through_attribute)
        span = receiver.span  # type: ignore[union-attr]
        watch.check_record(read, premises, f"the PrintSite's logger at {span.module.path}:{span.line}")
        return found, premises

    # --- the message (D6) ---

    def _messages(self, message: E.Expr, args: Sequence[E.Expr], depth: int = 0) -> list[E.Template]:
        if isinstance(message, E.Name) and not args:
            return self._named(message, depth)
        read = P.message_template(message if args else self._with_texts(message), args, self._is_text)
        if read is None:
            self._note("message: Python raises")
            return []
        return [read]

    def _is_text(self, x: E.Expr) -> bool:
        """Whether *x* is what the builtin ``str`` or ``repr`` gives: a string, whatever it is handed."""
        return isinstance(x, E.Call) and isinstance(x.func, E.Name) and x.func.id in ("str", "repr") \
            and self.flow.is_python_s(x.func)  # fmt: skip

    def _with_texts(self, message: E.Expr, depth: int = 0) -> E.Expr:
        """*message*, a ``+`` of parts, with each operand that is a name surely one string (:meth:`_one_text`) put in as
        that string, so the message is read as a text of parts (``sql + comment + str(varMap)``); any other message as
        it is."""
        if not (isinstance(message, E.BinOp) and message.op == "Add"):
            return message
        left, right = (self._with_texts(one, depth) if isinstance(one, E.BinOp) else self._one_text(one, depth)
                       for one in (message.left, message.right))  # fmt: skip
        if left is message.left and right is message.right:
            return message
        self._note("message: a + part read as its one string")
        return dataclasses.replace(message, left=left, right=right)

    def _one_text(self, x: E.Expr, depth: int) -> E.Expr:
        """The string the name *x* surely holds at its read, as a constant: a name of the function's own that one
        binding gives, whichever way the run came, with a text of literals alone (:meth:`_sole_text`).  Any other *x* as
        it is: a name bound twice or in one arm only, a module's, an attribute, a call."""
        if not isinstance(x, E.Name) or not x.bindings or x.span is None or depth >= TEXT_DEPTH:
            return x
        try:
            at = self.flow.statement_of(x.span)
        except ViewError:
            return x
        text = self._sole_text(at, x.id, depth)
        return E.Constant(text, "str", x.span) if text else x

    def _sole_text(self, at: Span, name: str, depth: int) -> Optional[str]:
        """The text the local *name* holds before *at*, its ``+=`` steps read back one by one; None where at any step
        more than one write may be the last, or one is no text of literals.  It stops at the first such step: a text
        put together in many arms is not read out for this."""
        steps: list[str] = []
        seen: set[Binding] = set()
        while True:
            write = self._last_write(at, name)
            if write is None or write in seen:
                return None
            seen.add(write)
            if write not in self._texts:
                self._texts[write] = self._text_of(write, depth)
            text, more = self._texts[write]
            if text is None:
                return None
            steps.insert(0, text)
            if not more:
                return "".join(steps)
            at = write.stmt

    def _last_write(self, at: Span, name: str) -> Optional[Binding]:
        """The one write of the local *name* every way to *at* leaves last; None where there are more, or one in an arm
        that *at* is not in."""
        reached = self.flow.values_along((), at, local=name).get(name, [])
        writes = [one.write for one in reached if isinstance(one.write, Binding) and not one.needs
                  and one.stop in ("", "augmented")]  # fmt: skip
        if len(writes) != len(reached):
            return None
        last: list[Binding] = []
        for one in sorted(writes, key=lambda write: (write.stmt.line, write.stmt.col), reverse=True):
            # reaching keeps what a ``+=`` read again: a write every way from which passes another one is not the last
            others = [two.stmt for two in writes if two != one]
            if not others or not self.flow.must_pass(others, at, start=one.stmt):
                last.append(one)
            if len(last) > 1:
                return None
        return last[0] if last else None

    def _text_of(self, write: Binding, depth: int) -> tuple[Optional[str], bool]:
        """The text of literals *write* gives its name, None where it is not one, and whether it adds it to what the
        name held (``+=``)."""
        value = self.flow.value_of(write)
        span = value if isinstance(value, Span) else value.value if value.kind == "augmented" else None
        if span is None:
            return None, False
        x = self.flow.expr_of(span)
        read = P.message_template(self._one_text(x, depth + 1) if isinstance(x, E.Name) else
                                  self._with_texts(x, depth + 1))  # fmt: skip
        parts = read.parts if read is not None else ()
        whole = bool(parts) and all(isinstance(one, E.Literal) for one in parts)
        return ("".join(one.text for one in parts if isinstance(one, E.Literal)) if whole else None,
                not isinstance(value, Span))  # fmt: skip

    def _named(self, name: E.Name, depth: int) -> list[E.Template]:
        hole = E.Template("concat", (E.Hole(name),), name.span)
        if not name.bindings or depth >= MESSAGE_DEPTH:
            return [hole]
        found: list[E.Template] = []
        for binding in self._last_writes(list(name.bindings), name):
            found.extend(self._bound(binding, name, depth))
        return found

    def _last_writes(self, bindings: list[Binding], name: E.Name) -> list[Binding]:
        """Of the bindings reaching the read, those some way leaves last (renderings' rule): reaching keeps a value a
        ``+=`` re-reads, so a binding every way from which to the read passes a ``+=`` of the name is that ``+=``'s
        earlier value, not a message of its own (``msg = "head"; msg += ...`` is one)."""
        added = [one for one in bindings if self._augmented(one)]
        if not added or name.span is None:
            return bindings
        try:
            at = self.flow.statement_of(name.span)
        except ViewError:
            return bindings
        kept = []
        for one in bindings:
            through = [other.stmt for other in added if other != one]
            value = self.flow.value_of(one)
            start = None if not isinstance(value, Span) and value.kind == "parameter" else one.stmt
            if not through or not self.flow.must_pass(through, at, start=start):
                kept.append(one)
        return kept

    def _augmented(self, binding: Binding) -> bool:
        value = self.flow.value_of(binding)
        return not isinstance(value, Span) and value.kind == "augmented"

    def _bound(self, binding: Binding, name: E.Name, depth: int) -> list[E.Template]:
        """The messages *binding* gives the read *name*: its value's, the name's own earlier value in it read along
        that read's bindings; one hole where the binding reaches its own read (grown, as in a loop: D6 by data flow)
        or has no value read."""
        hole = E.Template("concat", (E.Hole(name),), name.span)
        value = self.flow.value_of(binding)
        if isinstance(value, Span):
            x = self.flow.expr_of(value)
            if any(binding in one.bindings for one in _names(x, binding.name)):
                self._note("message: grown (a binding reaching its own read)")
                return [hole]
            return [spliced for one in self._messages(x, (), depth + 1)
                    for spliced in self._spliced(one, binding.name, depth + 1)]  # fmt: skip
        if value.kind != "augmented" or value.value is None:
            return [hole]  # a parameter, a loop's target, another binding with no value read: one hole
        earlier = self.flow.values_along((), binding.stmt, local=binding.name).get(binding.name, [])
        if any(one.stop == SCOPE_NOT_READ for one in earlier):
            self._note("message: scope not read (step 5a-3)")
            return [hole]  # the view cannot place the earlier writes: a lambda / comprehension, a nonlocal rebind
        if any(one.write == binding for one in earlier):
            self._note("message: grown (a binding reaching its own read)")
            return [hole]
        operand = P.message_template(self.flow.expr_of(value.value), is_text=self._is_text)
        if operand is None:
            self._note("message: Python raises")
            return []
        writes = list(dict.fromkeys(one.write for one in earlier if isinstance(one.write, Binding)))
        if not writes:
            return [hole]
        found: list[E.Template] = []
        for write in writes:
            for before in self._bound(write, name, depth + 1):
                found.append(E.Template("concat", P._joined((*before.parts, *operand.parts)), name.span))
        return found

    def _spliced(self, template: E.Template, name: str, depth: int) -> list[E.Template]:
        """*template* with each plain hole reading *name* (a binding's own earlier value: ``msg = msg + x``,
        ``f"{msg} x"``) replaced by that read's messages along its bindings, one template per choice."""
        done: list[tuple[Union[E.Literal, E.Hole], ...]] = [()]
        spliced = False
        for part in template.parts:
            value = part.value if isinstance(part, E.Hole) else None
            if (isinstance(part, E.Hole) and isinstance(value, E.Name) and value.id == name and value.bindings
                    and part.written is None and part.conversion is None and part.spec is None
                    and part.after is None):  # fmt: skip
                choices = [one.parts for one in self._named(value, depth)]
                done = [(*before, *choice) for before in done for choice in choices]
                spliced = True
            else:
                done = [(*before, part) for before in done]
        if not spliced:
            return [template]
        return [E.Template("concat", P._joined(parts), template.span) for parts in done]

def _level(x: E.Expr) -> str:
    """``log(level, ...)``'s level by its name where constant: ``logging.INFO`` or 20; else ``unknown``."""
    if isinstance(x, E.Attribute) and x.attr in P.LEVELS[:5]:
        return x.attr
    if isinstance(x, E.Constant) and isinstance(x.value, int) and not isinstance(x.value, bool):
        return _NUMBERED.get(x.value, "unknown")
    return "unknown"


def _is_none(x: E.Expr) -> bool:
    return isinstance(x, E.Constant) and x.value is None


def _str_constant(x: E.Expr) -> Optional[str]:
    return x.value if isinstance(x, E.Constant) and isinstance(x.value, str) else None


def _names(x: object, name: str) -> Iterator[E.Name]:
    """Every read of *name* in the Expr *x* (its parts and holes too)."""
    if isinstance(x, E.Name):
        if x.id == name:
            yield x
        return
    if isinstance(x, tuple):
        for one in x:
            yield from _names(one, name)
        return
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        for field in dataclasses.fields(x):
            if field.name not in ("span", "ref", "bindings"):
                yield from _names(getattr(x, field.name), name)


def build(flow: FlowView, sites: Sites, walk: WrapsWalk, loggers: Sequence[L.Logger],
          noted: Optional[dict[str, int]] = None,
          carried: Optional[Sequence[Sequence[P.Part]]] = (),
          typed: Optional[Any] = None) -> list[P.PrintSite]:  # fmt: skip
    """Every PrintSite of one build (M1 step 3); *noted*, where given, gets the builder's counts of what it gave no
    record and read as grown (:attr:`PrintBuilder.noted`); *carried*: the suffixes a chain may carry
    (LoggerBuilder.carried; None where not one set); *typed*: mypy's answers, by which a call on no logger is none."""
    builder = PrintBuilder(flow, sites, walk, L.by_key(loggers), carried, typed)
    found = builder.build()
    if noted is not None:
        noted.update(builder.noted)
    return found


def counts(found: Sequence[P.PrintSite], noted: Optional[Mapping[str, int]] = None) -> dict[str, int]:
    """What the build log says of the PrintSites: records and sites, sites with several records, by level, by the
    logger's kind, by the message's style, and the shapes where a capture may not be the line's only split (R484):
    adjacent holes, an any-text hole a later literal may occur in, an optional mark before a hole; and the builder's
    *noted* counts, each under ``noted``."""
    said: dict[str, int] = {f"noted {why}": n for why, n in (noted or {}).items()}

    def add(key: str, n: int = 1) -> None:
        said[key] = said.get(key, 0) + n

    per_site: dict[SiteKey, int] = {}
    for one in found:
        per_site[one.key.site] = per_site.get(one.key.site, 0) + 1
        add(f"level {one.level}")
        logger = one.key.logger
        kind = "Logger" if isinstance(logger, SiteKey) else "parameter" if isinstance(logger, int) else "unknown"
        add(f"logger {kind}")
        add(f"style {one.template.style}")
        if len(one.template.parts) == 1 and isinstance(one.template.parts[0], E.Hole):
            add("message one hole")
        if one.template.suffix:
            add("suffix not known" if one.template.suffix == (E.Hole(None),) else "suffix written")
        sequence = [*one.template.prefix, *one.template.parts, *one.template.suffix]
        pairs = list(zip(sequence, sequence[1:], strict=False))
        if any(isinstance(a, E.Hole) and isinstance(b, E.Hole) for a, b in pairs):
            add("R484 adjacent holes")
        holes = [i for i, part in enumerate(sequence) if isinstance(part, E.Hole) and not _digits(part)]
        if any(isinstance(part, E.Literal) for i in holes for part in sequence[i + 1 :]):
            add("R484 an any-text hole before a literal")
        if any(isinstance(a, E.Hole) and a.after is not None and isinstance(b, E.Hole) for a, b in pairs):
            add("R484 optional mark before a hole")
    add("records", len(found))
    add("sites", len(per_site))
    add("sites with several records", sum(1 for n in per_site.values() if n > 1))
    return dict(sorted(said.items()))


def _digits(hole: E.Hole) -> bool:
    from bamboo.codemap.core import texts as T

    return T._integer(hole)
