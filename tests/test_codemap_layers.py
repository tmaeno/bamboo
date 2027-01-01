"""The map's layers and its readers' imports, held by a standing test.

- **Layers** ``core <- sql <- panda``: a module of ``bamboo.codemap.core`` imports nothing of ``sql``, ``panda`` or
  ``orm``; one of ``bamboo.codemap.sql`` nothing of ``panda`` or ``orm``.  Imports inside functions and under
  ``TYPE_CHECKING`` count: they tie the layers as much as a module-level one.
- **mypy** is imported by one module only, ``bamboo.codemap.core.types_mypy``: what touches mypy sits in one adapter.
- **Readers** -- the querier and the scripts but the map's own tools -- import only the modules the map publishes.

Today's breaches are listed by name.  A listed breach that is gone fails the test too, so each list shrinks with the
code and is empty before the rebuild lands.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODEMAP = ROOT / "bamboo" / "codemap"

#: What a layer may not import, by layer.
FORBIDDEN = {"core": ("sql", "panda", "orm"), "sql": ("panda", "orm")}

#: ``(module, layer)``: a module that imports a layer it may not, as the move into layers found them.  Each goes when
#: its module is split or moves to the readers.
BREACHES = {
    ("bamboo.codemap.core.factory", "panda"),  # registers the PanDA plugin: the CLI is to register it
    ("bamboo.codemap.core.gates", "panda"),  # PanDA's gates: to panda's own gates
    ("bamboo.codemap.core.strategy", "panda"),  # a reader of the map: with the readers
    ("bamboo.codemap.core.trace", "panda"),  # a reader of the map: with the readers
}

#: The modules a reader may import.  ``core.handed`` holds the shared parts both readers call (R94's 2.2 / 2.5, the
#: shared parts' design draft 3); it cannot come through ``core.view``, which it imports.  ``core.decisions``,
#: ``core.evaluator`` and ``core.expr`` are 7.6's decisions, Point and Expr, which ORIGIN / ENTRY read in place of
#: panda's stand-ins from 7.6a2's commit 4 (the design's A13; the auditor's R220).
PUBLIC = frozenset(
    {
        "bamboo.codemap.core.keys",
        "bamboo.codemap.core.dump",
        "bamboo.codemap.core.view",
        "bamboo.codemap.core.handed",
        "bamboo.codemap.core.decisions",
        "bamboo.codemap.core.evaluator",
        "bamboo.codemap.core.expr",
        "bamboo.codemap.sql.keys",
        "bamboo.codemap.sql.view",
        "bamboo.codemap.panda.view",
    }
)

#: The map's own tools, which build, check and compare dumps: not readers.
TOOLS = frozenset({"bamboo/scripts/build_map.py", "bamboo/scripts/check_map.py", "bamboo/scripts/diff_map.py"})

#: Readers that still import the map's analysis modules.  The querier's go with its rebuild; the scripts' when they
#: read the public modules or leave.
READERS_NOT_SWITCHED = frozenset(
    {
        "bamboo/querier/agents.py",
        "bamboo/querier/asked.py",
        "bamboo/querier/callers.py",
        "bamboo/querier/changed.py",
        "bamboo/querier/evaluate.py",
        "bamboo/querier/false_guard.py",
        "bamboo/querier/field_order.py",
        "bamboo/querier/handlers.py",
        "bamboo/querier/heldcol.py",
        "bamboo/querier/key_holes.py",
        "bamboo/querier/laidrun.py",
        "bamboo/querier/map_reach.py",
        "bamboo/querier/mapdump.py",
        "bamboo/querier/outbound.py",
        "bamboo/querier/printed.py",
        "bamboo/querier/recorded.py",
        "bamboo/querier/render.py",
        "bamboo/querier/rerun.py",
        "bamboo/querier/row_names.py",
        "bamboo/querier/rows.py",
        "bamboo/querier/sources.py",
        "bamboo/querier/stay_value.py",
        "bamboo/querier/which_ran.py",
        # What makes the book of "why not on to B", once a pin: off the list when it moves to the map's tools.  No
        # fourth is added; the move comes first.
        "bamboo/querier/whynot/make.py",
        "bamboo/querier/whynot/texts.py",
        "bamboo/querier/whynot/walk.py",
        "bamboo/scripts/derive_strategy.py",
        "bamboo/scripts/panda/census_code_map.py",
        "bamboo/scripts/panda/fieldtest/census.py",
        "bamboo/scripts/panda/fieldtest/fetch.py",
        "bamboo/scripts/panda/fieldtest/rows.py",
        "bamboo/scripts/panda/fieldtest/rowsask.py",
        "bamboo/scripts/panda/measure_arm_lines.py",
        "bamboo/scripts/panda/review_symptoms.py",
        "bamboo/scripts/panda/score_reading.py",
        "bamboo/scripts/panda/score_trace.py",
        "bamboo/scripts/panda/silent_exits.py",
    }
)


def _imported(path: Path) -> set[str]:
    """Every module *path* imports, at any depth of its tree; a ``from m import n`` both as ``m`` and ``m.n``."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module)
            found |= {f"{node.module}.{alias.name}" for alias in node.names}
    return found


def _module(path: Path) -> str:
    return ".".join(path.relative_to(ROOT).with_suffix("").parts)


def _layer(module: str) -> str | None:
    parts = module.split(".")
    if len(parts) >= 3 and parts[:2] == ["bamboo", "codemap"] and parts[2] in ("core", "sql", "panda", "orm"):
        return parts[2]
    return None


def _breaches() -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for path in sorted(CODEMAP.rglob("*.py")):
        module = _module(path)
        own = _layer(module)
        for imported in _imported(path):
            layer = _layer(imported)
            if own in FORBIDDEN and layer in FORBIDDEN[own]:
                found.add((module, layer))
    return found


def test_a_layer_imports_only_the_layers_below_it():
    found = _breaches()
    assert found - BREACHES == set(), "a new import against the layers"
    assert BREACHES - found == set(), "a listed breach is gone: take it off BREACHES"


def test_only_the_adapter_imports_mypy():
    importers = {
        _module(path)
        for top in ("bamboo", "tests")
        for path in sorted((ROOT / top).rglob("*.py"))
        if any(name == "mypy" or name.startswith("mypy.") for name in _imported(path))
    }
    assert importers <= {"bamboo.codemap.core.types_mypy"}


#: The packages themselves: importing one names no module of it.
_PACKAGES = frozenset(
    {"bamboo.codemap", "bamboo.codemap.core", "bamboo.codemap.sql", "bamboo.codemap.panda", "bamboo.codemap.orm"}
)


def _private(names: set[str]) -> set[str]:
    """The map's modules among *names* that the map does not publish."""
    return {
        name
        for name in names
        if name.startswith("bamboo.codemap.")
        and name not in _PACKAGES
        and not any(name == public or name.startswith(public + ".") for public in PUBLIC)
    }


def test_readers_import_only_the_public_modules():
    not_switched = set()
    for top in ("bamboo/querier", "bamboo/scripts"):
        for path in sorted((ROOT / top).rglob("*.py")):
            rel = path.relative_to(ROOT).as_posix()
            if rel not in TOOLS and _private(_imported(path)):
                not_switched.add(rel)
    assert not_switched - READERS_NOT_SWITCHED == set(), "a reader imports a module the map does not publish"
    assert READERS_NOT_SWITCHED - not_switched == set(), "a listed reader is switched or gone: take it off the list"
