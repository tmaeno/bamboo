"""The ifs between a SELECT picking a row and its def handing that row on.

From the lines where the map says a row is put into the answer, back over the boxes the loops walk, to the loop over
the SELECT's own rows.  Where it cannot get back to that loop, not all the ifs are listed, and it says so.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Iterable, Iterator
from typing import Any

from .walk import Code, ifs

_SAME_ROWS = ("items", "keys", "values", "copy")
_SAME_ROWS_IN = ("list", "sorted", "set", "reversed", "enumerate", "tuple")
_PUTS = ("append", "add", "extend", "update", "insert", "setdefault")

Lines = list[tuple[int, list[str]]]


def _base(node: ast.expr) -> ast.expr:
    """The box an expression goes over the rows of."""
    while isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and node.func.attr in _SAME_ROWS:
            node = node.func.value
        elif (
            isinstance(node.func, ast.Name)
            and node.func.id in _SAME_ROWS_IN
            and node.args
        ):
            node = node.args[0]
        else:
            break
    return node


def _leaves(body: list[ast.stmt]) -> list[ast.stmt]:
    """The statements that leave the row: a return, or a continue or break of the loop outside."""
    out: list[ast.stmt] = []

    def go(node: ast.AST, inner: bool) -> None:
        if isinstance(node, (ast.FunctionDef, ast.Lambda)):
            return
        if isinstance(node, ast.Return) or (
            isinstance(node, (ast.Continue, ast.Break)) and not inner
        ):
            out.append(node)
        for child in ast.iter_child_nodes(node):
            go(child, inner or isinstance(node, (ast.For, ast.While)))

    for statement in body:
        go(statement, False)
    return out


class Between:
    """The way of a SELECT's rows inside its def."""

    def __init__(self, code: Code, at: str, puts: Iterable[str]):
        self.file, _, line = at.rpartition(":")
        self.line = int(line)
        _, self.function = code.node(at)
        self.lines: dict[int, list[str]] = {}
        self.leaving: dict[int, list[str]] = {}
        self.whole = False
        if self.function is None:
            return
        self.up = {
            child: node
            for node in ast.walk(self.function)
            for child in ast.iter_child_nodes(node)
        }
        self.rows_of = self._fetched()
        self._said: dict[ast.AST, str] = {}
        self._lost = False
        said = []
        for put in puts:
            file, _, number = put.rpartition(":")
            within = (
                self.function.lineno <= int(number) <= self.function.end_lineno
                and int(number) != self.line
            )
            node = code.node(put)[0] if file == self.file and within else None
            if node is not None:
                said.append(self._whose(node))
        self.whole = bool(self.lines) and "?" not in said and not self._lost
        self._flags()

    def to_json(self) -> dict[str, Any]:
        """``whole`` only where every line that puts something in was traced to a loop over some SELECT's rows."""
        return {
            "lines": [list(one) for one in sorted(self.lines.items())],
            "flags": [list(one) for one in sorted(self.leaving.items())],
            "whole": self.whole,
        }

    def _tests(self, node: ast.AST) -> list[str]:
        return list(dict.fromkeys(ifs(node, self.function)))

    def _loops(self, node: ast.AST) -> Iterator[ast.For]:
        while node is not self.function:
            node = self.up[node]
            if isinstance(node, ast.For):
                yield node

    def _fetched(self) -> dict[str, list[tuple[int, int]]]:
        """name -> (line it is given rows at, line of the statement they are of)"""
        out: dict[str, list[tuple[int, int]]] = defaultdict(list)
        runs = [
            node.lineno
            for node in ast.walk(self.function)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr.startswith("execute")
        ]
        for node in ast.walk(self.function):
            if isinstance(node, ast.Assign) and "fetch" in ast.unparse(node.value):
                before = [line for line in runs if line < node.lineno]
                for target in node.targets:
                    if isinstance(target, ast.Name) and before:
                        out[target.id].append((node.lineno, max(before)))
        return out

    def _fills(self, name: str) -> list[ast.stmt]:
        """The statements that put something new into the box."""
        out: list[ast.stmt] = []
        for node in ast.walk(self.function):
            if isinstance(node, ast.Assign):
                into = any(
                    isinstance(t, ast.Subscript)
                    and isinstance(t.value, ast.Name)
                    and t.value.id == name
                    for t in node.targets
                )
                named = any(
                    isinstance(t, ast.Name) and t.id == name for t in node.targets
                )
                if into or named and isinstance(_base(node.value), ast.Name):
                    out.append(node)
            elif (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and isinstance(node.value.func.value, ast.Name)
                and node.value.func.value.id == name
                and node.value.func.attr in _PUTS
            ):
                out.append(node)
        return out

    def _whose(self, node: ast.expr | ast.stmt) -> str:
        """Whether the line puts in a row of this SELECT: "mine", "other", or "?" where that was not traced."""
        if node in self._said:
            return self._said[node]
        self._said[node] = "other"  # a box that fills itself adds nothing
        got = set()
        for loop in self._loops(node):
            box = _base(loop.iter)
            if not isinstance(box, ast.Name):
                continue
            own = [r for r in self.rows_of.get(box.id, ()) if r[0] < loop.lineno]
            if own:
                got.add("mine" if max(own)[1] == self.line else "other")
            else:
                got |= {self._whose(f) for f in self._fills(box.id) if f is not node}
        said = "other"
        if "mine" in got:
            said = "mine"
            self.lines[node.lineno] = self._tests(node)
            self.leaving.update(self._ways_out(node))
        elif "?" in got or not got:
            said = "?"
        self._lost |= "?" in got
        self._said[node] = said
        return said

    def _ways_out(self, node: ast.AST) -> Lines:
        """What leaves the row before the line without being an if round it: a failed statement, a break."""
        out: Lines = []
        while node is not self.function:
            parent = self.up[node]
            for part in ("body", "orelse", "finalbody"):
                block = getattr(parent, part, None)
                if not isinstance(block, list) or node not in block:
                    continue
                for before in block[: block.index(node)]:
                    if before.lineno > self.line:
                        out += self._leaving_in(before)
            node = parent
        return out

    def _leaving_in(self, statement: ast.stmt) -> Lines:
        out: Lines = []
        for handler in ast.walk(statement):
            if isinstance(handler, ast.ExceptHandler):
                for leave in _leaves(handler.body):
                    why = (
                        f"an error at {statement.lineno} to {statement.end_lineno}, "
                        f"then {type(leave).__name__.lower()}"
                    )
                    out.append((leave.lineno, [why, *self._tests(leave)]))
        if isinstance(statement, ast.If):
            for leave in _leaves([statement]):
                if isinstance(leave, ast.Break):
                    out.append((leave.lineno, ["break", *self._tests(leave)]))
        return out

    def _flags(self) -> None:
        """The lines that set a flag which the ifs found so far ask for."""
        tests = {test for found in self.lines.values() for test in found}
        names = {
            node.id
            for test in tests
            for node in ast.walk(ast.parse(test, mode="eval"))
            if isinstance(node, ast.Name)
        }
        for node in ast.walk(self.function):
            if not isinstance(node, ast.Assign) or not isinstance(
                node.value, ast.Constant
            ):
                continue
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id in names
                    and self._same_loop(node)
                ):
                    said = f"{target.id} = {node.value.value!s}"
                    round_it = [t for t in self._tests(node) if t not in tests]
                    self.leaving[node.lineno] = [said, *round_it]

    def _same_loop(self, node: ast.AST) -> bool:
        """Set inside a loop that also holds one of the lines, or outside every loop."""
        loops = list(self._loops(node))
        return not loops or any(
            loop.lineno <= line <= (loop.end_lineno or loop.lineno)
            for loop in loops
            for line in self.lines
        )
