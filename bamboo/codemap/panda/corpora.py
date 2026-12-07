"""Which distribution each package of the PanDA corpus is, and the roots a reading of the corpus takes from that.

A root names its corpus (:class:`~bamboo.codemap.core.calls.Root`), and nothing names a module by default (the
corpus item before step 6b, form (b); tmaeno 2026-12-07).  PanDA's packages are named by one table,
:data:`PANDA_CORPORA`, checked against the pin at build (:func:`pin_disagreements`); the build writes the
distributions it read into its dump (spec 1.5's stamp, :func:`distribution_stamp`); a reader of the dump takes its
roots from that stamp (:func:`roots_from_stamp`) and refuses a checkout that does not fit it.  This is configuration
of the corpus -- which distribution a package is -- not a rule deciding an answer.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Mapping, Optional, Union

import tomllib

from bamboo.codemap.core.calls import CorpusUnnamed, Root
from bamboo.codemap.core.keys import Corpus
from bamboo.codemap.core.models import DistributionStamp

PANDA_SERVER = Corpus("panda", "panda-server")
PANDA_COMMON = Corpus("panda", "panda-common")

#: Each package's distribution.  ``pandaserver`` and ``pandajedi`` are panda-server's wheel packages, as the pin's
#: ``pyproject.toml`` says (:func:`pin_disagreements` checks it).  ``pandacommon`` is panda-common's: the pin says
#: only that panda-server depends on panda-common, not which package is panda-common's (it holds no dist-info), so
#: for that package this table is the only source.
PANDA_CORPORA: dict[str, Corpus] = {
    "pandaserver": PANDA_SERVER,
    "pandajedi": PANDA_SERVER,
    "pandacommon": PANDA_COMMON,
}

#: How a dump whose stamp says no distributions -- one built before the stamp held them -- named its modules:
#: pandacommon panda-common, pandaserver and pandajedi panda-server, as every key of rb6a4s says.  Its own constant, not
#: the table: the table may change when a package moves distribution, and an old dump does not.  Read only by
#: :func:`roots_from_stamp` for such a dump.
OLD_DUMP_NAMING: dict[str, Corpus] = {
    "pandaserver": Corpus("panda", "panda-server"),
    "pandajedi": Corpus("panda", "panda-server"),
    "pandacommon": Corpus("panda", "panda-common"),
}


class RootsMismatch(ValueError):
    """A source root that does not fit the dump read against it: a package one holds and the other does not."""


def panda_roots(roots: Mapping[str, Union[Path, Root]]) -> dict[str, Root]:
    """*roots* named: a package's directory as :data:`PANDA_CORPORA` names it; a :class:`Root` given keeps the corpus
    it names (a test fixture's own).  A directory whose package the table does not name raises
    :class:`~bamboo.codemap.core.calls.CorpusUnnamed`."""
    named: dict[str, Root] = {}
    for package, root in roots.items():
        if isinstance(root, Root):
            named[package] = root
        elif package in PANDA_CORPORA:
            named[package] = Root(Path(root), PANDA_CORPORA[package])
        else:
            raise CorpusUnnamed(f"{package}: no distribution of the PanDA corpus holds this package")
    return named


def distribution_stamp(roots: Mapping[str, Root]) -> list[DistributionStamp]:
    """The stamp's entries for the distributions *roots* read: one per (system, distribution), with its packages;
    the version absent -- the pin's tree holds no git history and no package metadata to read one from."""
    by: dict[tuple[str, str], list[str]] = {}
    for package, root in roots.items():
        by.setdefault((root.corpus.system, root.corpus.distribution), []).append(package)
    return [
        DistributionStamp(system=system, distribution=distribution, packages=sorted(packages))
        for (system, distribution), packages in sorted(by.items())
    ]


def _requirement_name(requirement: str) -> str:
    return re.split(r"[\s<>=!~;\[(]", requirement.strip(), maxsplit=1)[0].lower().replace("_", "-")


def pin_disagreements(source_root: Path, table: Mapping[str, Corpus] = PANDA_CORPORA) -> list[str]:
    """Where *table* disagrees with what the pin at *source_root* says of itself (``pyproject.toml``): the project's
    wheel packages must be exactly the table's packages of that distribution, and each other distribution of the table
    must be among the project's dependencies.  Which package another distribution holds the pin does not say (see
    :data:`PANDA_CORPORA`); for those, only that the project does not claim it.  Empty where they agree."""
    pyproject = Path(source_root) / "pyproject.toml"
    try:
        data = tomllib.loads(pyproject.read_text())
    except (OSError, tomllib.TOMLDecodeError) as error:
        return [f"{pyproject}: not read ({type(error).__name__}: {error})"]
    project = data.get("project", {})
    name = str(project.get("name", "")).lower().replace("_", "-")
    wheel = data.get("tool", {}).get("hatch", {}).get("build", {}).get("targets", {}).get("wheel", {})
    packages = sorted(wheel.get("packages", []))
    found: list[str] = []
    if not name or not packages:
        return [f"{pyproject}: names no project or no wheel packages"]
    mine = sorted(package for package, corpus in table.items() if corpus.distribution == name)
    if packages != mine:
        found.append(f"{name}'s wheel packages are {packages}; the table gives it {mine}")
    depends = {_requirement_name(one) for one in project.get("dependencies", [])}
    for distribution in sorted({corpus.distribution for corpus in table.values()} - {name}):
        if distribution not in depends:
            found.append(f"{distribution} is in the table but not among {name}'s dependencies")
    return found


def roots_from_stamp(stamp: Optional[list[DistributionStamp]], source_root: Path) -> dict[str, Root]:
    """The roots a reader of a dump takes at *source_root*: each package the stamp names, under the stamp's corpus --
    or, for a dump whose stamp says none, :data:`OLD_DUMP_NAMING`'s.  A package the source root holds (a directory
    with an ``__init__.py``) that the stamp does not name, or one the stamp names that the source root lacks, raises
    :class:`RootsMismatch`: a dump read against a checkout that does not fit it would name keys by a table that is not
    its own."""
    named = (
        {package: Corpus(one.system, one.distribution) for one in stamp for package in one.packages}
        if stamp is not None
        else dict(OLD_DUMP_NAMING)
    )
    base = Path(source_root).expanduser().resolve()
    held = sorted(child.name for child in base.iterdir() if child.is_dir() and (child / "__init__.py").is_file())
    extra = sorted(set(held) - set(named))
    missing = sorted(set(named) - set(held))
    if extra or missing:
        raise RootsMismatch(
            f"{base} does not fit the dump: held but not in its stamp {extra}, in its stamp but not held {missing}"
        )
    return {package: Root(base / package, corpus) for package, corpus in sorted(named.items())}
