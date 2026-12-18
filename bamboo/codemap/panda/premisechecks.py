"""The checks a premise's unresolved configured name binds on (M2a premise work, design d2 section 4; R996 3).

A JEDI modConfig pair whose class no corpus module holds (taskgen's on a pin without its module) yields no class only
while nothing reads that section: ``no-section-reader`` holds when no corpus module reads the section from the JEDI
config module -- by attribute (``jedi_config.taskgen``), by ``getattr`` with the section's name or with a name not a
constant, or through the module's namespace (``vars(jedi_config)``, ``jedi_config.__dict__``)."""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping

from bamboo.codemap.core import bounds as B
from bamboo.codemap.core import lookups as L

#: The JEDI config module whose attributes are the config's sections.
JEDI_CONFIG = "pandajedi.jediconfig.jedi_config"
NO_SECTION_READER = "no-section-reader"


def section_readers(trees: Mapping[str, ast.Module], section: str, module: str = JEDI_CONFIG) -> list[str]:
    """Where a corpus module may read *section* of *module*, as ``path:line``; the module's own file is left out."""
    found: list[str] = []
    own = module.replace(".", "/") + ".py"
    for path, tree in trees.items():
        if path == own:
            continue
        dotted = path[:-3].replace("/", ".")
        package = path.endswith("__init__.py")
        scope = L._Scope(L._imports(tree, dotted[: -len(".__init__")] if package else dotted, package))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and L._dotted(node.value, scope) == module and \
                    node.attr in (section, "__dict__"):  # fmt: skip
                found.append(f"{path}:{node.lineno}")
            elif isinstance(node, ast.Call) and node.args and L._dotted(node.args[0], scope) == module:
                callee = L._dotted(node.func, scope) or ""
                name = node.args[1] if len(node.args) > 1 else None
                if callee in ("vars", "builtins.vars") or callee in L._GETATTRS and not (
                        isinstance(name, ast.Constant) and name.value != section):  # fmt: skip
                    found.append(f"{path}:{node.lineno}")
    return found


def checks(trees: Mapping[str, ast.Module]) -> dict[str, Callable[[B.Unresolved], bool]]:
    """The checks by name, over the corpus's *trees* by path."""
    return {NO_SECTION_READER: lambda one: bool(one.section) and not section_readers(trees, one.section)}
