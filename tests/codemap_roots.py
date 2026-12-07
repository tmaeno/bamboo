"""Roots for the map's test fixtures (the corpus item before step 6b): each package's directory with the corpus its
keys are named by, given explicitly -- a root names its corpus, and nothing names a module by default."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Union

from bamboo.codemap.core.calls import Root
from bamboo.codemap.core.keys import Corpus

#: The corpus of a fixture's own packages (``pkg``, ``fx``, ...), which no distribution of PanDA's holds.
FIXTURE = Corpus("test", "fixture")


def roots_for(paths: Mapping[str, Path], *, corpus: Corpus) -> dict[str, Root]:
    """Each of *paths*' packages as a root of *corpus*."""
    return {package: Root(Path(path), corpus) for package, path in paths.items()}


def fixture_roots(paths: Mapping[str, Union[Path, Root]]) -> dict[str, Root]:
    """A fixture's roots, each naming its corpus: PanDA's packages as the distribution table names them
    (:data:`~bamboo.codemap.panda.corpora.PANDA_CORPORA`), any other package of the fixture's own corpus
    (:data:`FIXTURE`); a :class:`Root` given keeps its own."""
    from bamboo.codemap.panda.corpora import (
        PANDA_CORPORA,  # noqa: PLC0415 -- panda after core, as the map's layers
    )

    named: dict[str, Root] = {}
    for package, root in paths.items():
        if isinstance(root, Root):
            named[package] = root
        else:
            named[package] = Root(Path(root), PANDA_CORPORA.get(package, FIXTURE))
    return named


#: What a pin's ``pyproject.toml`` says of itself, as the build reads it (``panda.corpora.pin_disagreements``).
PIN_PYPROJECT = """\
[project]
name = "panda-server"
dependencies = ['panda-common>=0.1.11']

[tool.hatch.build.targets.wheel]
packages = ["pandaserver", "pandajedi"]
"""


def write_pin_pyproject(source_root: Path) -> None:
    """A fixture's source root made a pin the build accepts: its ``pyproject.toml`` as pin s's says it."""
    (Path(source_root) / "pyproject.toml").write_text(PIN_PYPROJECT)
