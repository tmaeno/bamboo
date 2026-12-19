"""Traceback frames placed in the corpus (spec 1.3 v0.45.16; the querier's P-c ask; design_frames d2, the auditor's
R1190 / R1191 B / R1204 / R1205): a frame as CPython printed it -- its path, line, printed name and printed source
line -- to the statement and the scope that ran it, on two named premises, or the reason it is not placed.

- **The path** (:meth:`FrameIndex.place`, in order): a segment equal to a stamp package starts a candidate suffix, and
  a candidate that is a module of the reader's index places the module; a path with such a segment is never library.
  Without one: ``<frozen ...>`` and a ``/lib(64)/pythonX.Y/`` path are the standard library, a site-packages or
  dist-packages segment a library, a compiled extension's source (``.pyx``) a library; anything else is ``other``
  (may be corpus code by a path not known), never library.
- **The version**: the printed source line, stripped as traceback strips it, must equal the pin's line read as
  linecache reads it (tokenize.open: the coding cookie, universal newlines), and the printed name must be the name of
  a code object owning a node that starts at that line -- a def's bare name, a class's, ``<module>``, ``<lambda>``,
  a comprehension's ``<listcomp>`` / ``<setcomp>`` / ``<dictcomp>`` / ``<genexpr>`` (CPython 3.11); a def's
  decorators, defaults and annotations, a class's decorators, bases and keywords, a lambda's defaults and a
  comprehension's first iterable run in the enclosing code object.
- **The statement and the scope** are the matched code object's -- not the innermost scope at the line: a decorator
  line runs in the enclosing code, as the decorated statement (spec 1.3's def_at / stmt_at answer by the line).  A
  comprehension is no Scope: its enclosing one is, with the comprehension's span in :attr:`FramePlaced.code`.  Where
  the matched code objects hold different scopes (``ambiguous`` ``name``) or one scope's nodes sit in more than one
  statement at the line (``ambiguous`` ``line``), none is picked.

No dump record, no build step: the reader builds a :class:`FrameIndex` on its read_pin index and the pin tree.
"""

from __future__ import annotations

import ast
import io
import os
import posixpath
import re
import tokenize
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Union

from bamboo.codemap.core.calls import is_test_module, left_out
from bamboo.codemap.core.corpus import DefIndex, NotFound, span_of
from bamboo.codemap.core.keys import (
    ClassBody,
    DefKey,
    Module,
    ModuleBody,
    Scope,
    Span,
    StmtKey,
)

#: The premises a placed frame rests on, by key (view-only PremiseKey values, spec v0.45.16; KEYS_SCHEMA does not
#: move, rule (B)), each with its one text -- rendered at read time.
FRAME_CODE_ON_DISK = "frame-code-on-disk"
CPYTHON311_FRAME_FORM = "cpython311-frame-form"
PREMISE_TEXTS: dict[str, str] = {
    FRAME_CODE_ON_DISK: "a printing process's code is the pin's files on disk when it prints: CPython takes a frame's "
                        "line number from the running code and its text from the file on disk (linecache), so a file "
                        "changed after the process started prints its new text at the old numbers; assumed unless a "
                        "deployment fact read for the case shows the process started after the last change of its "
                        "files",
    CPYTHON311_FRAME_FORM: "a frame is printed as CPython 3.11 prints it: 'File \"<path>\", line <n>, in <co_name>', "
                           "one physical source line stripped, then the caret lines it may add; co_name a def's bare "
                           "name, a class's name, <module>, <lambda>, or a comprehension's own frame (<listcomp>, "
                           "<setcomp>, <dictcomp>, <genexpr>; CPython 3.12 inlines list / set / dict comprehensions and "
                           "prints no such frame); assumed unless the production interpreter is read",
}  # fmt: skip
PREMISE_KEYS = tuple(PREMISE_TEXTS)

#: Why a frame is not placed (closed), each with its closed details.
AMBIGUOUS, UNREAD_IN_PACKAGE, LIBRARY, OTHER = "ambiguous", "unread-in-package", "library", "other"
OTHER_VERSION, NO_SOURCE = "other-version", "no-source"
DETAILS: dict[str, tuple[str, ...]] = {
    AMBIGUOUS: ("path", "name", "line"),
    UNREAD_IN_PACKAGE: ("test", "not-python", "left-out", "not-in-pin"),
    LIBRARY: ("stdlib", "site-packages", "compiled"),
    OTHER: ("",),
    OTHER_VERSION: ("no-such-line", "text", "name"),
    NO_SOURCE: ("",),
}

#: A compiled extension's source, as a frame of its code names it.
COMPILED_SUFFIXES = (".pyx", ".pxd", ".pxi", ".c", ".cc", ".cpp")
_STDLIB = re.compile(r"/lib(?:64)?/python\d+\.\d+/")
_PACKAGE_DIRS = ("site-packages", "dist-packages")
#: The code objects of CPython 3.11, by the node that makes one, and the names their frames print.
_COMPREHENSIONS = {ast.ListComp: "<listcomp>", ast.SetComp: "<setcomp>", ast.DictComp: "<dictcomp>",
                   ast.GeneratorExp: "<genexpr>"}  # fmt: skip


@dataclass(frozen=True)
class FramePlaced:
    """A frame placed: the statement and the scope of the code object whose printed name matched; *code* the matched
    comprehensions' spans where the code object is one (empty otherwise); the premises it rests on (both assumed)."""

    stmt: StmtKey
    scope: Scope
    code: tuple[Span, ...]
    premises: tuple[str, ...] = PREMISE_KEYS


@dataclass(frozen=True)
class FrameNotPlaced:
    """Why a frame is not placed: one of :data:`DETAILS`' reasons, with one of its details."""

    reason: str
    detail: str = ""

    def __post_init__(self) -> None:
        if self.detail not in DETAILS.get(self.reason, ()):
            raise ValueError(f"frame not placed: {self.reason!r} / {self.detail!r} is none of {DETAILS}")


FrameAnswer = Union[FramePlaced, FrameNotPlaced]


@dataclass(frozen=True, eq=False)
class _Code:
    """A code object of the module: the node making it (None for the module), its printed name, the one enclosing it."""

    node: Optional[ast.AST]
    name: str
    parent: Optional["_Code"] = field(default=None, repr=False)


@dataclass(frozen=True)
class _At:
    """A node starting at a line: the code object running it and the innermost statement of that code holding it."""

    code: _Code
    stmt: ast.stmt
    node: ast.AST


class FrameIndex:
    """Frames placed against a pin: *index* the reader's read_pin index of the pin at *root*, *packages* every
    distribution's stamp packages.  A module's lines and its code objects by line are read once, when first asked."""

    def __init__(self, index: DefIndex, root: Path, packages: Iterable[str]) -> None:
        self.index = index
        self.root = Path(root)
        self.packages = frozenset(packages)
        self._lines: dict[Module, list[str]] = {}
        self._starts: dict[Module, dict[int, list[_At]]] = {}

    @classmethod
    def of(cls, index: DefIndex, root: Path,
           distributions: Iterable[Union[Mapping[str, Any], Any]]) -> "FrameIndex":  # fmt: skip
        """A FrameIndex on a dump's distributions, as read_pin takes them (JSON or loaded)."""
        packages = [one for dist in distributions
                    for one in ((dist.get("packages") if isinstance(dist, Mapping) else dist.packages) or [])]
        return cls(index, root, packages)

    def place(self, path: str, line: int, name: str, source: str) -> FrameAnswer:
        """The frame CPython printed as ``File "<path>", line <line>, in <name>`` with *source* below it ("" where
        none was printed): placed, or why not (module docstring)."""
        module = self._module(path)
        if isinstance(module, FrameNotPlaced):
            return module
        if not source.strip():
            return FrameNotPlaced(NO_SOURCE)
        lines = self._lines_of(module)
        if not 1 <= line <= len(lines):
            return FrameNotPlaced(OTHER_VERSION, "no-such-line")
        if lines[line - 1].strip() != source.strip():
            return FrameNotPlaced(OTHER_VERSION, "text")
        matched = [one for one in self._starts_of(module).get(line, []) if one.code.name == name]
        if not matched:
            return FrameNotPlaced(OTHER_VERSION, "name")
        scopes = {self._scope(module, one.code) for one in matched}
        if len(scopes) > 1:
            return FrameNotPlaced(AMBIGUOUS, "name")
        stmts = {span_of(module, one.stmt) for one in matched}
        if len(stmts) > 1:
            return FrameNotPlaced(AMBIGUOUS, "line")
        comprehensions = [one.code.node for one in matched if type(one.code.node) in _COMPREHENSIONS]
        code = sorted({span_of(module, node) for node in comprehensions if node is not None},
                      key=lambda span: (span.line, span.col))  # fmt: skip
        return FramePlaced(stmts.pop(), scopes.pop(), tuple(code))

    # --- the path ---------------------------------------------------------------------------------------------------

    def _module(self, path: str) -> Union[Module, FrameNotPlaced]:
        parts = path.split("/")
        candidates = list(dict.fromkeys(one for i, package in enumerate(parts) if package in self.packages
                                        if (one := _under(package, "/".join(parts[i:]))) is not None))  # fmt: skip
        if candidates:
            found = {one for one in (self.index.module_at(c) for c in candidates) if not isinstance(one, NotFound)}
            if len(found) > 1:
                return FrameNotPlaced(AMBIGUOUS, "path")
            if found:
                return found.pop()
            return FrameNotPlaced(UNREAD_IN_PACKAGE, self._unread(candidates[0]))
        if path.startswith("<") and path.endswith(">"):
            return FrameNotPlaced(LIBRARY, "stdlib") if path.startswith("<frozen ") else FrameNotPlaced(OTHER)
        plain = posixpath.normpath(path)  # the file the path names, "//", "/./" and "x/.." folded
        if any(one in _PACKAGE_DIRS for one in plain.split("/")):
            return FrameNotPlaced(LIBRARY, "site-packages")
        if plain.endswith(COMPILED_SUFFIXES):
            return FrameNotPlaced(LIBRARY, "compiled")
        if _STDLIB.search(plain):
            return FrameNotPlaced(LIBRARY, "stdlib")
        return FrameNotPlaced(OTHER)

    def _unread(self, file: str) -> str:
        """Why the index holds no module for *file*, a path under a stamp package (read_pin's own skips)."""
        if is_test_module(file):
            return "test"
        if not file.endswith(".py"):
            return "not-python"
        if left_out(file):
            return "left-out"
        if not _exists_exactly(self.root, file):
            return "not-in-pin"
        raise ValueError(f"{file}: the pin holds it and read_pin reads it, but the index lacks it: not this pin's index")

    # --- the module's text and code objects ------------------------------------------------------------------------

    def _lines_of(self, module: Module) -> list[str]:
        """The module's lines as linecache reads them: the coding cookie, universal newlines."""
        if module not in self._lines:
            data = (self.root / module.path).read_bytes()
            encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
            self._lines[module] = io.TextIOWrapper(io.BytesIO(data), encoding=encoding, newline=None).readlines()
        return self._lines[module]

    def _starts_of(self, module: Module) -> dict[int, list[_At]]:
        if module not in self._starts:
            starts: dict[int, list[_At]] = {}
            top = _Code(None, "<module>")
            for statement in self.index.trees[module].body:
                _walk(statement, top, statement, starts)
            self._starts[module] = starts
        return self._starts[module]

    def _scope(self, module: Module, code: _Code) -> Scope:
        """The Scope a code object runs as: the module body, a class's body, a def or a lambda; a comprehension's is
        its nearest enclosing one's."""
        while type(code.node) in _COMPREHENSIONS:
            assert code.parent is not None
            code = code.parent
        if code.node is None:
            return ModuleBody(module)
        record = self.index.record_of(code.node)
        if record is None:
            raise ValueError(f"{module.path}:{getattr(code.node, 'lineno', '?')}: a definition the index has no key for")
        key: DefKey = record.key
        return ClassBody(key) if isinstance(code.node, ast.ClassDef) else key


def _under(package: str, suffix: str) -> Optional[str]:
    """*suffix* (a path's part from a *package* segment) normalized as the file system reads it -- "//", "/./" and
    "x/.." folded (R1206) -- where it still names a file under *package*; None where it leaves it."""
    normal = posixpath.normpath(suffix)
    return normal if normal.split("/", 1)[0] == package and normal != package else None


def _exists_exactly(root: Path, file: str) -> bool:
    """Whether *file* (a normalized relative path) is a file under *root* by its exact spelling, each part's case
    included: a case-insensitive file system finds ``Probe.py`` for ``probe.py``, a production path never would."""
    here = root
    for part in file.split("/"):
        try:
            if part not in os.listdir(here):
                return False
        except OSError:
            return False
        here = here / part
    return here.is_file()


def _walk(node: ast.AST, code: _Code, stmt: ast.stmt, starts: dict[int, list[_At]]) -> None:
    """Record *node* and what it holds under the code object running each and the innermost statement of that code
    holding it."""
    if isinstance(node, ast.stmt):
        stmt = node
    if isinstance(node, (ast.stmt, ast.expr)):
        starts.setdefault(node.lineno, []).append(_At(code, stmt, node))
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for part in (*node.decorator_list, *_argument_parts(node.args), *([node.returns] if node.returns else [])):
            _walk(part, code, stmt, starts)
        inner = _Code(node, node.name, code)
        for one in node.body:
            _walk(one, inner, one, starts)
        return
    if isinstance(node, ast.ClassDef):
        for part in (*node.decorator_list, *node.bases, *(one.value for one in node.keywords)):
            _walk(part, code, stmt, starts)
        inner = _Code(node, node.name, code)
        for one in node.body:
            _walk(one, inner, one, starts)
        return
    if isinstance(node, ast.Lambda):
        for part in _argument_parts(node.args):
            _walk(part, code, stmt, starts)
        _walk(node.body, _Code(node, "<lambda>", code), stmt, starts)
        return
    if type(node) in _COMPREHENSIONS:
        comp: Any = node
        first, *rest = comp.generators
        _walk(first.iter, code, stmt, starts)  # the first iterable runs in the enclosing code
        inner = _Code(node, _COMPREHENSIONS[type(node)], code)
        parts = [comp.key, comp.value] if isinstance(node, ast.DictComp) else [comp.elt]
        for part in (*parts, first.target, *first.ifs):
            _walk(part, inner, stmt, starts)
        for generator in rest:
            for part in (generator.target, generator.iter, *generator.ifs):
                _walk(part, inner, stmt, starts)
        return
    for child in ast.iter_child_nodes(node):
        _walk(child, code, stmt, starts)


def _argument_parts(args: ast.arguments) -> list[ast.expr]:
    """What a def's or a lambda's arguments run in the enclosing code: defaults and annotations."""
    every = [*args.posonlyargs, *args.args, *args.kwonlyargs, *([args.vararg] if args.vararg else []),
             *([args.kwarg] if args.kwarg else [])]  # fmt: skip
    return [*args.defaults, *(one for one in args.kw_defaults if one is not None),
            *(one.annotation for one in every if one.annotation is not None)]
