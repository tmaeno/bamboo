"""The archive copy of a family table, read by hand from the stamped DDL (M2b step 10, design_life d2 item D; the
auditor's R1546 3 / Q3, R1549 - R1551).

The panda-database DDL moves old rows of four tables into the archive schema by two scheduler jobs, not by any corpus
Write: BULKCOPY_PANDAPART_JOB copies a table's daily partitions (``INSERT ... SELECT ... FROM <table> PARTITION
(p)``), and VERIF_AND_DROP_PANDAPART_JOB drops a copied partition some days later after checking its identities in
the archive.  ddl.py reads tables, keys and partitions, not procedures; so the facts life_of needs are a stated input,
``archive_facts.json`` beside this module (the auditor's line-by-line read, R1550), each fact with its DDL file and
line.  :func:`check` holds them to the schema the build reads by the files' sha256; a difference refuses the build,
since the facts were read off those bytes only.  The delays are lower bounds -- a backlog of the copy or the drop
stretches them -- so a reader may say both copies exist at least until the copy plus the drop delay, never that the
live copy is gone by then.

What the DDL does not say: that production copies and drops these rows only as the DDL's procedures and jobs
define them -- the delays, the identity check -- and that no other path copies or removes them
(:data:`ARCHIVE_AS_STAMPED_DDL`; a stopped job only keeps rows longer, which the lower bounds allow).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

from bamboo.codemap.core.view import HELD

#: The premise the archive part rests on beyond the DDL text (the tmaeno text of R1557, item 2): production copies
#: and drops these rows only as the DDL's procedures and jobs define, and no other path copies or removes them.
ARCHIVE_AS_STAMPED_DDL = "archive-as-stamped-ddl"
#: The premise a value read across the copy rests on besides (output contract v0.10.9; the copy's own INSERT ... SELECT
#: gives the values, and nothing changes the source row after it but the corpus): apart from the one above, since a word
#: on one need not touch the other.
ARCHIVE_COPIES_KEEP_VALUES = "archive-copies-keep-values"
PREMISE_TEXTS = {
    ARCHIVE_AS_STAMPED_DDL:
        "production copies the rows of jobsArchived4, filesTable4, metaTable and jobParamsTable into ATLAS_PANDAARCH "
        "and drops them only as the stamped DDL's procedures and scheduler jobs define: a daily partition is copied "
        "one day or more after its end, and dropped two days or more after the copy (30 for filesTable4), once each "
        "identity in it is found in the archive.  Nothing else copies or removes these rows (assumed)",
    ARCHIVE_COPIES_KEEP_VALUES:
        "nothing outside the corpus updates a row of jobsArchived4, filesTable4, metaTable or jobParamsTable after its "
        "copy into ATLAS_PANDAARCH.  So a copy holds its source row's values, except in the columns a corpus UPDATE or "
        "MERGE on the table may set, read from the writes: life_of's updated_after_copy for jobsArchived4 and "
        "filesTable4, every column where its updates_unread is not 0; today modificationTime on metaTable, "
        "jobParameters and modificationTime on jobParamsTable (assumed)",
}  # fmt: skip
#: The stated input: archive_input.d3 (x13_cx/p228/M2/step10, sha256 c595cf93): d2 as the auditor checked it
#: (R1550, 07d20ad0) with its not_read line naming the premise as R1555 renamed it.
FACTS_PATH = Path(__file__).with_name("archive_facts.json")


class ArchiveFactsError(Exception):
    """The schema the build reads is not the one the archive facts were read off."""


def facts(path: Path = FACTS_PATH) -> dict[str, Any]:
    """The stated input as a dict."""
    held: dict[str, Any] = json.loads(Path(path).read_text())
    return held


def check_files(schema_root: Optional[Path], held: dict[str, Any], what: str) -> bool:
    """Whether *schema_root* holds the DDL files *held* cites, each by its sha256; False with no schema root, or one
    holding none of them (another experiment's schema: no such facts).  Raises where it holds some of them only, or one
    with a different hash: the build refuses rather than stamp facts its DDL does not hold.  *what*: the facts' name."""
    if schema_root is None or not any((Path(schema_root) / name).is_file() for name in held["files"]):
        return False
    for name, digest in held["files"].items():
        where = Path(schema_root) / name
        if not where.is_file():
            raise ArchiveFactsError(f"{where}: the {what} facts cite it, and the schema root has no such file")
        got = hashlib.sha256(where.read_bytes()).hexdigest()
        if got != digest:
            raise ArchiveFactsError(f"{where}: sha256 {got}, not {digest} -- the {what} facts were read off another "
                                    f"DDL; read them again")  # fmt: skip
    return True


def check(schema_root: Optional[Path], path: Path = FACTS_PATH) -> Optional[dict[str, Any]]:
    """The archive facts as the dump's stamp holds them, held to *schema_root*'s DDL (:func:`check_files`); None where
    it holds none of the files they cite: no archive part."""
    held = facts(path)
    return {**held, "premise": ARCHIVE_AS_STAMPED_DDL} if check_files(schema_root, held, "archive") else None


def premise_status(facts: Any, key: str, held: Optional[dict[str, Any]]) -> str:
    """The build's status for the archive premise *key* (:data:`PREMISE_TEXTS`), in panda.dispatch.mcp_status's words:
    ``held`` where the premise-facts input (*facts*, core.bounds.PremiseFacts) names it, pinned to the very DDL files
    *held*, the archive facts :func:`check` held to the schema, cites; else ``not given``, ``pin changed: no pin read``
    (no pins, or no archive facts read) or ``pin changed: <path>``.  The pins' paths are under the schema root."""
    premise = facts.premises.get(key) if facts is not None else None
    if premise is None:
        return "not given"
    if not premise.pins or not held:
        return "pin changed: no pin read"
    pins, files = dict(premise.pins), held["files"]
    changed = sorted(path for path in {*pins, *files} if pins.get(path) != files.get(path))
    return f"pin changed: {changed[0]}" if changed else HELD


def _bare(table: str) -> str:
    """*table* lowered, its schema dropped: ``ATLAS_PANDA.jobsArchived4`` -> ``jobsarchived4``."""
    return table.rsplit(".", 1)[-1].lower()


def table_of(stamp: Optional[dict[str, Any]], table: str) -> Optional[dict[str, Any]]:
    """The archive copy of *table* the stamp records (matched on the bare name), or None: not archived, or no
    archive part stamped."""
    if not stamp:
        return None
    return next((one for one in stamp.get("tables", ()) if _bare(one["source"]) == _bare(table)), None)
