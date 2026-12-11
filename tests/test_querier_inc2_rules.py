"""Increment (ii)'s composition rules, read off the modules' own text (querier-inc2-design.md draft 3 section 0;
B.15 rule 6, B.18.1): entry.py and origin.py call the map's published views, shared parts (core.handed, since
the shared-parts switch) and core's PointStandIns (core.decisions, public since 7.6a2's commit 4) only -- no source
parse,
no AST (FlowView.node_of hands one: forbidden, the auditor's Q243), no pathcond, and the route cap read from the
map's route_hops(), never written."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import bamboo.querier.entry as entry_mod
import bamboo.querier.origin as origin_mod

ALLOWED_IMPORTS = {
    "__future__",
    "dataclasses",
    "typing",
    "bamboo.codemap.core.decisions",
    "bamboo.codemap.core.handed",
    "bamboo.codemap.core.keys",
    "bamboo.codemap.core.view",
    "bamboo.codemap.panda.view",
    "bamboo.querier.entry",
}
FORBIDDEN_ATTRIBUTES = {"node_of", "read_text", "parse", "unparse", "literal_eval"}
FORBIDDEN_NAMES = {"open", "eval", "exec", "compile"}


def _tree(module) -> ast.Module:
    return ast.parse(Path(module.__file__).read_text())


@pytest.mark.parametrize("module", [entry_mod, origin_mod], ids=["entry", "origin"])
def test_imports_are_the_published_views_only(module) -> None:
    found = set()
    for node in ast.walk(_tree(module)):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            found.add(node.module or "")
    assert found <= ALLOWED_IMPORTS, sorted(found - ALLOWED_IMPORTS)


@pytest.mark.parametrize("module", [entry_mod, origin_mod], ids=["entry", "origin"])
def test_no_source_or_ast_is_reached(module) -> None:
    tree = _tree(module)
    attributes = {
        node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    }
    names = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert not attributes & FORBIDDEN_ATTRIBUTES, sorted(
        attributes & FORBIDDEN_ATTRIBUTES
    )
    assert not names & FORBIDDEN_NAMES, sorted(names & FORBIDDEN_NAMES)


@pytest.mark.parametrize("module", [entry_mod, origin_mod], ids=["entry", "origin"])
def test_no_tuning_constant_is_written(module) -> None:
    # Q-A: route_hops() is read from the map; no integer beyond 0 and 1 is written here.
    numbers = {
        node.value
        for node in ast.walk(_tree(module))
        if isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
    }
    assert numbers <= {0, 1}, sorted(numbers)
