"""The one way a file of the corpus becomes a tree.

Every reading of a whole file parses it here (:func:`parse`), or takes a copy of a tree so made (:func:`copied`); a test
holds the map to it.  Two readers of one file that parsed it each for itself would be handed two trees, and a rule laid
on the first -- the arguments of a call that runs a statement, put in the order of its def's parameters
(panda.runnerargs) -- would be missing in the second: one reader reads the call, the other drops it unsaid.

What a corpus's layer lays on its trees needs all of them (which names run a statement is read over the corpus), so it
is a rule on the whole: :func:`register_corpus_rule`, run by :func:`laid` on the trees of a pin a reader reads
(``read_pin``).  The build runs it on its own trees.  A reader of a PanDA dump imports
:mod:`bamboo.codemap.panda.view`, which registers PanDA's, as it does the closing and premise rules.
"""

from __future__ import annotations

import ast
from typing import Callable, Mapping, TypeVar, Union

_Node = TypeVar("_Node", bound=ast.AST)
#: Lays a corpus's rule on its trees, by their files, in place; raises where it cannot.
CorpusRule = Callable[[Mapping[str, ast.Module]], object]

_RULES: list[CorpusRule] = []


def parse(source: Union[str, bytes], filename: str = "<unknown>") -> ast.Module:
    """The tree of a whole file's *source*, as Python parses it."""
    return ast.parse(source, filename=filename)


def copied(node: _Node) -> _Node:
    """*node* and the nodes under it, new, with their fields and positions only: a tree a reader may change.

    Not ``copy.deepcopy``, which follows every attribute: the context objects (``Load``, ``Store``, ``Del``)
    are one of each in the interpreter, shared by every tree parsed, and a tree given parents leaves one of
    its nodes on them.  A deep copy of a function from a parse of its own walked from them into the build's
    tree, and stopped at a value there that cannot be copied.  They are shared here too."""
    if isinstance(node, ast.expr_context):
        return node
    fields = {}
    for name, value in ast.iter_fields(node):
        if isinstance(value, list):
            value = [copied(one) if isinstance(one, ast.AST) else one for one in value]
        elif isinstance(value, ast.AST):
            value = copied(value)
        fields[name] = value
    for name in node._attributes:
        if hasattr(node, name):
            fields[name] = getattr(node, name)
    return type(node)(**fields)


def register_corpus_rule(rule: CorpusRule) -> None:
    """Have :func:`laid` run *rule*, once however often it is registered."""
    if rule not in _RULES:
        _RULES.append(rule)


def laid(trees: Mapping[str, ast.Module]) -> None:
    """Run each registered rule on *trees*, one corpus's by their files."""
    for rule in _RULES:
        rule(trees)
