"""Reading PanDA's schema: the Oracle DDL under panda-database's ``schema/oracle``.

The tables and their columns, keys, dated columns, defaults, partitions, declaring owners and foreign keys, read from
the ``CREATE TABLE`` and ``ALTER TABLE`` statements one DDL file per schema owner holds; and the functions a statement
can call, by whether they may write.  What is read here is handed to
the sql layer by :func:`bamboo.codemap.sql.text.with_schema`, which reads statements against it; the sql layer names
no dialect and no PanDA name, so the DDL's own spelling (``"ATLAS_PANDA"."JEDI_TASKS"``) is read here.

Moved out of the text reading when it went to :mod:`bamboo.codemap.sql.text` (the map rebuild's 7.5 increment, step
0): the functions are unchanged.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

_CREATE_TABLE =re.compile(r'CREATE\s+(?:GLOBAL\s+TEMPORARY\s+)?TABLE\s+"(\w+)"\."(\w+)"\s*\(', re.IGNORECASE)
_COLUMN_DEFINITION = re.compile(r'^\s*"(\w+)"\s+[A-Za-z]')
_COLUMN_TYPE = re.compile(r'^\s*"(\w+)"\s+([A-Za-z]\w*)')


def read_schema(directory: Path) -> dict[str, frozenset[str]]:
    """``{table: columns}``, both lowered, from the ``CREATE TABLE`` statements under *directory*.

    panda-database's ``schema/oracle`` is one DDL file per schema owner.  The
    body of each table is read by paren depth rather than up to a closing
    pattern: a column's type has parentheses of its own -- ``NUMBER(11,0)`` --
    and a pattern looking for the ``)`` that ends the body ran one table into
    the next, which lost ``JOBSARCHIVED4`` and four others.
    """
    found: dict[str, set[str]] = {}
    for path in sorted(Path(directory).glob("*.sql")):
        text = path.read_text()
        for match in _CREATE_TABLE.finditer(text):
            columns = found.setdefault(match.group(2).lower(), set())
            for part in _top_level_parts(text, match.end()):
                column = _COLUMN_DEFINITION.match(part)
                if column is not None:
                    columns.add(column.group(1).lower())
    return {table: frozenset(columns) for table, columns in found.items()}


_PRIMARY_KEY = re.compile(
    r'ALTER\s+TABLE\s+"(\w+)"\."(\w+)"\s+ADD\s+(?:CONSTRAINT\s+"?\w+"?\s+)?PRIMARY\s+KEY\s*\(([^)]*)\)', re.IGNORECASE
)
_INLINE_PRIMARY_KEY = re.compile(r'^\s*(?:CONSTRAINT\s+"?\w+"?\s+)?PRIMARY\s+KEY\s*\(([^)]*)\)', re.IGNORECASE)
_COLUMN_PRIMARY_KEY = re.compile(r"\bPRIMARY\s+KEY\b(?!\s*\()", re.IGNORECASE)
_FOREIGN_KEY = re.compile(
    r'ALTER\s+TABLE\s+"(\w+)"\."(\w+)"\s+ADD\s+(?:CONSTRAINT\s+"?\w+"?\s+)?FOREIGN\s+KEY\s*\(([^)]*)\)\s*'
    r'REFERENCES\s+"(\w+)"\."(\w+)"\s*\(([^)]*)\)([^;]*)',
    re.IGNORECASE,
)
_INLINE_FOREIGN_KEY = re.compile(
    r'^\s*(?:CONSTRAINT\s+"?\w+"?\s+)?FOREIGN\s+KEY\s*\(([^)]*)\)\s*REFERENCES\s+"(\w+)"\."(\w+)"\s*\(([^)]*)\)(.*)',
    re.IGNORECASE | re.DOTALL,
)
#: What a foreign key says after the columns it refers to: what a delete of the row referred to does, and that it holds.
_REFERENCE_SAYS = re.compile(
    r"\s*(?:ON\s+DELETE\s+(CASCADE|SET\s+NULL)\s*)?(?:ENABLE(?:\s+(?:NO)?VALIDATE)?\s*)?", re.IGNORECASE)  # fmt: skip
_ON_DELETE = re.compile(r"\bON\s+DELETE\b", re.IGNORECASE)
#: What a delete of the row referred to does to the row that refers (:attr:`TableReference.on_delete`): nothing said, so
#: the database refuses it; deletes it as well; empties the columns.
REFUSED, CASCADE, SET_NULL = ON_DELETE = ("", "cascade", "set null")


class UnreadReference(ValueError):
    """A foreign key the schema declares in a way that is not read."""


def read_dated(directory: Path) -> dict[str, frozenset[str]]:
    """``{table: its DATE / TIMESTAMP columns}``, both lowered, from the DDL :func:`read_schema` reads."""
    found: dict[str, set[str]] = {}
    for path in sorted(Path(directory).glob("*.sql")):
        text = path.read_text()
        for match in _CREATE_TABLE.finditer(text):
            dated = found.setdefault(match.group(2).lower(), set())
            for part in _top_level_parts(text, match.end()):
                typed = _COLUMN_TYPE.match(part)
                if typed is not None and typed.group(2).upper().startswith(("DATE", "TIMESTAMP")):
                    dated.add(typed.group(1).lower())
    return {table: frozenset(columns) for table, columns in found.items()}


_COLUMN_FULL_TYPE = re.compile(r'^\s*"(\w+)"\s+([A-Za-z]\w*(?:\s*\(\s*[^)]*\))?)')
_MODIFY_NOT_NULL = re.compile(
    r'ALTER\s+TABLE\s+"\w+"\."(\w+)"\s+MODIFY\s*\(\s*"(\w+)"\s+(?:CONSTRAINT\s+"?\w+"?\s+)?NOT\s+NULL\s+ENABLE',
    re.IGNORECASE,
)


def read_types(directory: Path) -> dict[str, dict[str, str]]:
    """``{table: {column: its type as the DDL writes it}}``, names lowered, types with single spaces and upper case
    (``DATE``, ``TIMESTAMP (6)``, ``VARCHAR2(64 BYTE)``), from the DDL :func:`read_schema` reads."""
    found: dict[str, dict[str, str]] = {}
    for path in sorted(Path(directory).glob("*.sql")):
        text = path.read_text()
        for match in _CREATE_TABLE.finditer(text):
            types = found.setdefault(match.group(2).lower(), {})
            for part in _top_level_parts(text, match.end()):
                typed = _COLUMN_FULL_TYPE.match(part)
                if typed is not None:
                    types[typed.group(1).lower()] = " ".join(typed.group(2).upper().split())
    return found


def read_not_null(directory: Path) -> dict[str, frozenset[str]]:
    """``{table: its columns that cannot be NULL}``, lowered, from the DDL :func:`read_schema` reads: a column whose
    definition says ``NOT NULL``, one an ``ALTER TABLE ... MODIFY ("X" ... NOT NULL ENABLE)`` far below the ``CREATE
    TABLE`` makes so (``jobs_StatusLog.modificationTime``), and a primary key's."""
    found: dict[str, set[str]] = {table: set(columns) for table, columns in read_keys(directory).items()}
    for path in sorted(Path(directory).glob("*.sql")):
        text = path.read_text()
        for match in _CREATE_TABLE.finditer(text):
            solid = found.setdefault(match.group(2).lower(), set())
            for part in _top_level_parts(text, match.end()):
                column = _COLUMN_DEFINITION.match(part)
                if column is not None and re.search(r"\bNOT\s+NULL\b", part, re.IGNORECASE):
                    solid.add(column.group(1).lower())
        for match in _MODIFY_NOT_NULL.finditer(text):
            found.setdefault(match.group(1).lower(), set()).add(match.group(2).lower())
    return {table: frozenset(columns) for table, columns in found.items()}


_DEFAULT = re.compile(r"\bDEFAULT\s+(.+?)\s*(?:\bNOT\s+NULL\b|\bNULL\b\s*$|\bCONSTRAINT\b|\bENABLE\b|$)", re.IGNORECASE)
_BEFORE_INSERT = re.compile(
    # The trigger's head only -- up to FOR EACH ROW, a DECLARE or BEGIN --: a body's own INSERT is not the event.
    r'CREATE\s+(?:OR\s+REPLACE\s+)?TRIGGER\s+\S+\s+BEFORE\s+(?:(?!\b(?:FOR|DECLARE|BEGIN)\b)[^;])*?\bINSERT\b'
    r'(?:(?!\b(?:FOR|DECLARE|BEGIN)\b)[^;])*?\bON\s+"?(?:\w+"?\.)?"?(\w+)"?'
    r"(.*?)\bEND\s*;",
    re.IGNORECASE | re.DOTALL,
)
_NEW_COLUMN = re.compile(r':new\."?(\w+)"?\s*:=', re.IGNORECASE)


def read_defaults(directory: Path) -> dict[str, dict[str, Optional[str]]]:
    """``{table: {column: its DEFAULT as the DDL writes it}}``, names lowered, from the DDL :func:`read_schema` reads:
    what a column an ``INSERT`` does not name holds in the new row -- ``NULL`` where the DDL gives none, and such a
    column is absent.  ``None`` for a column a ``BEFORE INSERT`` trigger's body assigns (``:NEW.col := ...``), whose
    value in the new row the DDL does not say: JEDI_Tasks' ``realModificationTime``, ATLAS_PANDAMETA's
    ``users.id``."""
    found: dict[str, dict[str, Optional[str]]] = {}
    for path in sorted(Path(directory).glob("*.sql")):
        text = path.read_text()
        for match in _CREATE_TABLE.finditer(text):
            defaults = found.setdefault(match.group(2).lower(), {})
            for part in _top_level_parts(text, match.end()):
                column = _COLUMN_DEFINITION.match(part)
                given = _DEFAULT.search(part) if column is not None else None
                if column is not None and given is not None:
                    defaults[column.group(1).lower()] = given.group(1).strip().rstrip(",").strip()
        for match in _BEFORE_INSERT.finditer(text):
            filled = found.setdefault(match.group(1).lower(), {})
            for assigned in _NEW_COLUMN.finditer(match.group(2)):
                filled[assigned.group(1).lower()] = None
    return found


_PARTITION_BY = re.compile(r'PARTITION\s+BY\s+(RANGE|LIST|HASH)\s*\(([^)]*)\)', re.IGNORECASE)


def read_partitions(directory: Path) -> dict[str, tuple[str, tuple[str, ...]]]:
    """``{table: (kind, its partitioning columns)}``, lowered, from the DDL :func:`read_schema` reads: the
    ``PARTITION BY RANGE ("MODIFICATIONTIME")`` after a table's body, before the next table -- ``jobsArchived4``
    and ATLAS_PANDAARCH's ``jobsArchived`` by ``modificationtime``, the JEDI tables by ``jeditaskid``.  A table
    partitioned by nothing is absent."""
    found: dict[str, tuple[str, tuple[str, ...]]] = {}
    for path in sorted(Path(directory).glob("*.sql")):
        text = path.read_text()
        tables = list(_CREATE_TABLE.finditer(text))
        for number, match in enumerate(tables):
            span = text[match.end() : tables[number + 1].start() if number + 1 < len(tables) else len(text)]
            partitioned = _PARTITION_BY.search(span)
            if partitioned is not None:
                columns = tuple(one.strip().strip('"').lower() for one in partitioned.group(2).split(","))
                found[match.group(2).lower()] = (partitioned.group(1).lower(), columns)
    return found


def read_declaring(directory: Path) -> dict[str, tuple[str, ...]]:
    """``{table: the schemas whose DDL creates it}``, the table lowered: ``jobsarchived`` is ATLAS_PANDAARCH's,
    ``jobsarchived4`` ATLAS_PANDA's."""
    found: dict[str, set[str]] = {}
    for path in sorted(Path(directory).glob("*.sql")):
        for match in _CREATE_TABLE.finditer(path.read_text()):
            found.setdefault(match.group(2).lower(), set()).add(match.group(1))
    return {table: tuple(sorted(schemas)) for table, schemas in found.items()}


def read_keys(directory: Path) -> dict[str, frozenset[str]]:
    """``{table: its primary key's columns}``, both lowered, from the DDL :func:`read_schema` reads.

    panda-database states a key three ways: ``ALTER TABLE "ATLAS_PANDA"."JEDI_TASKS" ADD CONSTRAINT
    "JEDI_TASKS_PK" PRIMARY KEY ("JEDITASKID")`` after the table, a ``PRIMARY KEY (...)`` part of its body,
    or a column's own ``PRIMARY KEY`` (``ERROR_DESCRIPTIONS``' ``"ID" NUMBER GENERATED ... PRIMARY KEY``);
    the constraint named, quoted or not, or unnamed (``GLOBAL_SHARES``, ``SECRETS``, ``TASK_EVALUATION``).
    A unique index that is no constraint is not read.
    """
    found: dict[str, frozenset[str]] = {}

    def columns(listed: str) -> frozenset[str]:
        return frozenset(one.strip().strip('"').lower() for one in listed.split(","))

    for path in sorted(Path(directory).glob("*.sql")):
        text = path.read_text()
        for match in _CREATE_TABLE.finditer(text):
            for part in _top_level_parts(text, match.end()):
                inline = _INLINE_PRIMARY_KEY.match(part)
                column = _COLUMN_DEFINITION.match(part)
                if inline is not None:
                    found[match.group(2).lower()] = columns(inline.group(1))
                elif column is not None and _COLUMN_PRIMARY_KEY.search(part):
                    found[match.group(2).lower()] = frozenset({column.group(1).lower()})
        for match in _PRIMARY_KEY.finditer(text):
            found[match.group(2).lower()] = columns(match.group(3))
    return found


#: A foreign key: its table's columns, the table it references and that table's columns, each lowered, the columns in
#: the order declared -- the first of one with the first of the other --, and one of :data:`ON_DELETE`.
Reference = tuple[tuple[str, ...], str, tuple[str, ...], str]


def read_references(directory: Path) -> dict[str, list[Reference]]:
    """``{table: its foreign keys}``, sorted, from the DDL :func:`read_schema` reads.

    The schema declares one two ways, as it does a key (:func:`read_keys`): ``ALTER TABLE "ATLAS_PANDA"."JEDI_DATASETS"
    ADD CONSTRAINT "JEDI_DATASETS_JEDITASKID_FK" FOREIGN KEY ("JEDITASKID") REFERENCES "ATLAS_PANDA"."JEDI_TASKS"
    ("JEDITASKID")`` after the table, or a ``CONSTRAINT ... FOREIGN KEY (...) REFERENCES ...`` part of its body
    (``ASYNC_RESULTS``).  A composite one is one reference, its columns together.  A join the corpus writes is a use,
    not a declaration, and is not read here.  Raises :class:`UnreadReference` where one says anything else after its
    columns (``DISABLE``, ``DEFERRABLE``), or an ``ON DELETE`` of the files is of none that is read.
    """
    found: dict[str, set[Reference]] = {}
    acting = stated = 0

    def says(rest: str, table: str) -> str:
        nonlocal acting
        said = _REFERENCE_SAYS.fullmatch(rest)
        if said is None:
            raise UnreadReference(f"a foreign key of {table}: {' '.join(rest.split())!r} is not read")
        acting += said.group(1) is not None
        return " ".join(said.group(1).lower().split()) if said.group(1) is not None else REFUSED

    def columns(listed: str) -> tuple[str, ...]:
        return tuple(one.strip().strip('"').lower() for one in listed.split(","))

    for path in sorted(Path(directory).glob("*.sql")):
        text = path.read_text()
        stated += len(_ON_DELETE.findall(text))
        for match in _CREATE_TABLE.finditer(text):
            for part in _top_level_parts(text, match.end()):
                inline = _INLINE_FOREIGN_KEY.match(part)
                if inline is not None:
                    mine, _schema, other, theirs, rest = inline.groups()
                    found.setdefault(match.group(2).lower(), set()).add(
                        (columns(mine), other.lower(), columns(theirs), says(rest, match.group(2)))
                    )
        for match in _FOREIGN_KEY.finditer(text):
            _schema, table, mine, _schema, other, theirs, rest = match.groups()
            found.setdefault(table.lower(), set()).add(
                (columns(mine), other.lower(), columns(theirs), says(rest, table))
            )
    if acting != stated:
        raise UnreadReference(f"{stated} ON DELETE in the files, {acting} of them of a foreign key that is read")
    return {table: sorted(references) for table, references in found.items()}


#: What a statement can call: a function, one of a package; a type's methods are such too.
_CREATE_FUNCTION = re.compile(
    r'^\s*CREATE\s+(?:OR\s+REPLACE\s+)?(?:(?:NON)?EDITIONABLE\s+)?(FUNCTION|PACKAGE(?:\s+BODY)?|TYPE\s+BODY)\s+'
    r'(?:"?\w+"?\s*\.\s*)?"?(\w+)"?', re.IGNORECASE | re.MULTILINE)  # fmt: skip
_ENDS = re.compile(r"^\s*/\s*$", re.MULTILINE)
#: A body's tokens: a comment, a text, a number, a name with the ones it is read off, or one character.  Together, as a
#: text may hold what starts a comment and the other way round.
_TOKEN = re.compile(r"--[^\n]*|/\*.*?\*/|'(?:[^']|'')*'|\d+(?:\.\d+)?|\"?\w+\"?(?:\s*\.\s*\"?\w+\"?)*|\S", re.DOTALL)
_TYPES = frozenset({"number", "natural", "integer", "pls_integer", "binary_integer", "positive", "varchar2", "char",
                    "date", "timestamp", "boolean", "raw"})  # fmt: skip
#: The words a body that only computes is made of: blocks, tests, an assignment, what it gives back.
_COMPUTES = frozenset({"as", "is", "begin", "end", "return", "if", "then", "elsif", "else", "loop", "while", "case",
                       "when", "exit", "null", "and", "or", "not", "between", "true", "false", "in", "constant",
                       "default", "deterministic"})  # fmt: skip
#: Oracle's packages whose functions only compute.
_COMPUTING = frozenset({"utl_raw"})


def read_functions(directory: Path) -> dict[str, tuple[str, ...]]:
    """``{function, package or type: what its body holds that may write}``, lowered and sorted, from the DDL
    :func:`read_schema` reads; empty where the body only computes, so a statement that calls it writes nothing by it.

    A body only computes where every word of it is of a closed list: the words of :data:`_COMPUTES` and
    :data:`_TYPES`, a text, a number, a name it declares, a call of a package of :data:`_COMPUTING`, or a call of a
    function here that only computes.  **Any other word may write** and is given: a statement on a table, a SELECT
    among them, ``EXECUTE``, ``PRAGMA``, a cursor, a procedure, another schema's or package's name.  A comment is not
    read; a text (``'DELETE ..'``) does nothing but in a statement made at run time, which is not of the list.  A
    package that declares a function may write: what it gives out is read nowhere else.
    """
    held: dict[str, set[str]] = {}
    bodies: dict[str, list[str]] = {}
    for path in sorted(Path(directory).glob("*.sql")):
        text = path.read_text()
        for match in _CREATE_FUNCTION.finditer(text):
            end = _ENDS.search(text, match.end())
            body = text[match.end() : end.start() if end is not None else len(text)]
            bodies.setdefault(match.group(2).lower(), []).append(body)
    for name, texts in bodies.items():
        held[name] = set().union(*(_not_computing(text, name, _COMPUTING - set(bodies)) for text in texts))
    while True:  # a call of a function here is that function's: from every one may write, to those that cannot
        computing = {name for name, words in held.items() if not words}
        now = {name: {one for one in words if one not in computing} for name, words in held.items()}
        if now == held:
            return {name: tuple(sorted(words)) for name, words in held.items()}
        held = now


def _not_computing(body: str, name: str, packages: frozenset[str]) -> set[str]:
    """The names in *body*, the code of *name*, that are not of the closed list; *packages*: those that only compute.
    A name is declared before the first ``BEGIN`` alone; one in quotes is a name, never a word of the language."""
    tokens = [re.sub(r"\s", "", one).lower() for one in _TOKEN.findall(body) if one[:2] not in ("--", "/*")]
    after = [(*tokens[i + 1 : i + 3], "", "")[:2] for i in range(len(tokens))]
    head = tokens.index("begin") if "begin" in tokens else len(tokens)
    declared = {name} | {one for one, (first, second) in zip(tokens[:head], after, strict=False) if first in _TYPES or (
        first in ("in", "constant") and second in _TYPES)}  # fmt: skip
    found = set()
    for one, (first, _second) in zip(tokens, after, strict=True):
        if not (one[0].isalpha() or one[0] in '_"') or one in _COMPUTES or one in _TYPES:
            continue
        if first == "(" and one.rpartition(".")[0] in packages:
            continue
        if first == "(" or one not in declared:
            found.add(one)
    return found


def _top_level_parts(text: str, start: int) -> list[str]:
    """The comma-separated parts of the parenthesised body opening before *start*."""
    parts: list[str] = []
    depth, index, begun = 1, start, start
    while index < len(text) and depth:
        char = text[index]
        if char == "'":
            closing = text.find("'", index + 1)
            index = len(text) if closing < 0 else closing
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 1:
            parts.append(text[begun:index])
            begun = index + 1
        index += 1
    parts.append(text[begun : index - 1])
    return parts
