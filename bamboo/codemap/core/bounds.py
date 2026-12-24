"""The bound of each dynamic-lookup census site (M2a premise work, design d2 sections 1-4): which classes a site may
reach, read from a table of readings and from rules, so the dynamic-lookup stop can lift where every site is bound.

- By form, no row: ``copy.copy`` / ``copy.deepcopy`` are the pickle / copy ground (the pickle stop covers what they
  construct).  A pickle load is not bound by form: the data-origin premise covers only the channels it names, so
  each of those sites has its row, and any other load is unbound (R1003 2).
- By row: the bound table (:func:`read_table`) keys a site by its module, its scope (the enclosing def's or class's
  PEP 3155 qualname, ``<module>`` at the top), its form and note, and its ordinal among the scope's sites of that form
  and note -- not by its line, so a row survives code moving around it.  A row binds only where its scope's text
  hash, and the hash of everything it reads, match this tree's (:func:`text_sha256`: the node's ``ast.dump`` without
  positions, so any edit of the code, and none of a comment, unbinds it).
- By premise: a premise row's classes come from the premise facts (:func:`read_premise_facts`), a build input that
  names each key's source, ``as_of`` and the answers it rests on.
- By rule: a group C site (a getattr whose name is not a constant on a receiver read by its type) is bound by
  :class:`StoreRule`.

A site with no bound is unbound, with its cause; the lift (core.view) lifts nothing while any site is unbound."""

from __future__ import annotations

import ast
import hashlib
import json
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from bamboo.codemap.core import lookups as L

#: A row's kinds: no class constructed; a literal's classes; a premise's classes; the pickle / copy ground; a rule's.
NONE_CONSTRUCTED = "none-constructed"
LITERAL = "literal"
PREMISE = "premise"
PICKLE_GROUND = "pickle-ground"
RULE_GROUP_C = "rule:group-c"
KINDS = frozenset({NONE_CONSTRUCTED, LITERAL, PREMISE, PICKLE_GROUND, RULE_GROUP_C})
#: The sources that bind (design d1: a W3 answer, the owner's word, a code reading); "per the template" binds nothing.
SOURCES = frozenset({"A", "T", "C"})
#: The premise key the pickle loads rest on (design d1 7.1).
DATA_ORIGIN = "data-origin"
#: The assumed key an outside receiver's bound rests on (design d2 problem 2).
OUTSIDE_HOLDS = "outside-holds"
MODULE_SCOPE = "<module>"

TABLE_FIELDS = frozenset({"format", "generator", "readings", "rows"})
FILE_FIELDS = frozenset({"name", "sha256"})
ROW_FIELDS = frozenset({"key", "scope_sha256", "reads", "kind", "classes", "premise", "source", "evidence"})
KEY_FIELDS = frozenset({"path", "scope", "form", "note", "nth"})
READ_FIELDS = frozenset({"path", "qualname", "sha256"})
FACTS_FIELDS = frozenset({"format", "written_by", "premises"})
WRITTEN_FIELDS = frozenset({"script", "sha256", "checked"})
PREMISE_FIELDS = frozenset({"key", "source", "as_of", "since", "agrees_with", "answers", "classes", "unresolved",
                            "pins"})  # fmt: skip
#: A premise's start: a time of UTC, to the second.
_SINCE = "%Y-%m-%dT%H:%M:%SZ"
PIN_FIELDS = frozenset({"path", "sha256"})
AGREES_FIELDS = frozenset({"record", "as_of"})
UNRESOLVED_FIELDS = frozenset({"name", "check", "section"})
#: A sha256 as the dump's schema holds it: 64 lowercase hex digits.
_HEX_DIGITS = frozenset("0123456789abcdef")

_PICKLE_LOADS = frozenset(f"{module}.{name}" for module in ("pickle", "_pickle", "cPickle")
                          for name in ("load", "loads", "Unpickler"))  # fmt: skip
_COPIES = frozenset({"copy.copy", "copy.deepcopy"})


class BoundsError(ValueError):
    """A table or a premise-facts file refused: a form the build does not read."""


@dataclass(frozen=True, slots=True)
class SiteKey:
    """A census site by where it sits in the code, not by its line."""

    path: str
    scope: str
    form: str
    note: str
    nth: int


@dataclass(frozen=True, slots=True)
class Read:
    """A def, a class or a module-level statement a reading rests on, by its text hash."""

    path: str
    qualname: str
    sha256: str


@dataclass(frozen=True, slots=True)
class Row:
    """One reading of one site."""

    key: SiteKey
    scope_sha256: str
    reads: tuple[Read, ...]
    kind: str
    classes: tuple[str, ...]
    premise: Optional[str]
    source: str
    evidence: str


@dataclass(frozen=True, slots=True)
class Table:
    """The bound table as read: its file's name and sha256, the generator's and the readings' names and sha256."""

    name: str
    sha256: str
    generator: tuple[str, str]
    readings: tuple[str, str]
    rows: tuple[Row, ...]


@dataclass(frozen=True, slots=True)
class Unresolved:
    """A configured class name that may answer no corpus class on a pin, and the check that says why no class comes
    of it there (taskgen's on a pin without its module: no reader of its section)."""

    name: str
    check: str
    section: str = ""


@dataclass(frozen=True, slots=True)
class Premise:
    """One premise key as given: its source, when it was read (``as_of``), earlier records that agree, the answers
    it rests on, the classes it names (``module:Class``), the names that resolve to none, and the files it is pinned
    to (``pins``: pin-relative path and sha256).  The premise's reader reads its pins: today only mcp-dated's
    (panda.dispatch), which holds the premise only where every pinned file has that hash; the lift's bind reads
    none.

    *since*: from when on the answer holds for the pin the facts are read with, ``""`` where the answers name no start;
    None as a dump older than KEYS_SCHEMA 0.45.45 holds it, which says nothing of a start."""

    key: str
    source: str
    as_of: str
    agrees_with: tuple[tuple[str, str], ...]
    answers: tuple[tuple[str, str], ...]
    classes: tuple[str, ...]
    unresolved: tuple[Unresolved, ...]
    pins: tuple[tuple[str, str], ...] = ()
    since: Optional[str] = None


@dataclass(frozen=True, slots=True)
class WrittenBy:
    """What wrote a premise-facts file: the script's name and sha256, and the list it held the pins to, (name, sha256):
    which file each fact was answered for, in the words of the ask that names it."""

    script: str
    sha256: str
    checked: tuple[str, str]


@dataclass(frozen=True, slots=True)
class PremiseFacts:
    """The premise-facts input as read: its file's name and sha256, what wrote it, and its keys."""

    name: str
    sha256: str
    written_by: WrittenBy
    premises: Mapping[str, Premise]


@dataclass(frozen=True, slots=True)
class Bound:
    """A site's bound: the classes it may reach (``module:Class``; empty where none is constructed or the pickle
    stop covers it), its kind, its premise key (if any), its source and evidence."""

    site: L.LookupSite
    kind: str
    classes: tuple[str, ...]
    premise: Optional[str]
    source: str
    evidence: str


@dataclass(frozen=True, slots=True)
class Unbound:
    """A site with no bound, and why."""

    site: Optional[L.LookupSite]
    cause: str


def _known(held: Any, fields: frozenset[str], where: str) -> dict[str, Any]:
    if not isinstance(held, dict):
        raise BoundsError(f"{where}: not an object")
    unknown = set(held) - fields
    if unknown:
        raise BoundsError(f"{where}: fields not known {sorted(unknown)}")
    return held


def _sha256(value: Any, where: str) -> str:
    """*value* if it is a sha256 as the dump's schema holds it (64 lowercase hex digits), else refused: a mistyped
    hash in an input must not reach the stamp (R1019 3)."""
    if not isinstance(value, str) or len(value) != 64 or not set(value) <= _HEX_DIGITS:
        raise BoundsError(f"{where}: sha256 {value!r} is not 64 lowercase hex digits")
    return value


def _file(held: Any, where: str) -> tuple[str, str]:
    one = _known(held, FILE_FIELDS, where)
    return str(one["name"]), _sha256(one["sha256"], where)


def read_table(path: Path) -> Table:
    """The bound table at *path*, checked: format 1, every field known, every kind and source known, no key twice
    with the same scope and read hashes (a key holds one row per text seen: two pins may differ in what a reading
    reads), the generator's and the readings' sha256 64 lowercase hex digits.  Its file name (not its path) and
    sha256 are kept for the stamp."""
    raw = Path(path).read_bytes()
    try:
        table = _known(json.loads(raw), TABLE_FIELDS, "the table")
    except json.JSONDecodeError as error:
        raise BoundsError(f"{path}: not JSON ({error})") from error
    if table.get("format") != 1:
        raise BoundsError(f"{path}: format {table.get('format')!r}, not 1")
    rows: list[Row] = []
    seen: set[tuple[SiteKey, str, tuple[Read, ...]]] = set()
    try:
        for i, held in enumerate(table.get("rows", ())):
            row = _known(held, ROW_FIELDS, f"row {i}")
            key = _known(row["key"], KEY_FIELDS, f"row {i} key")
            reads = tuple(Read(**_known(one, READ_FIELDS, f"row {i} read")) for one in row.get("reads", ()))
            made = Row(SiteKey(key["path"], key["scope"], key["form"], key.get("note", ""), int(key["nth"])),
                       row["scope_sha256"], reads, row["kind"], tuple(row.get("classes", ())), row.get("premise"),
                       row["source"], row.get("evidence", ""))  # fmt: skip
            if made.kind not in KINDS or made.source not in SOURCES:
                raise BoundsError(f"row {i}: kind {made.kind!r} / source {made.source!r} not known")
            if (made.key, made.scope_sha256, made.reads) in seen:
                raise BoundsError(f"row {i}: {made.key} twice for one scope and read text")
            seen.add((made.key, made.scope_sha256, made.reads))
            rows.append(made)
        return Table(Path(path).name, hashlib.sha256(raw).hexdigest(), _file(table["generator"], "the generator"),
                     _file(table["readings"], "the readings"), tuple(rows))  # fmt: skip
    except (KeyError, TypeError, ValueError) as error:
        if isinstance(error, BoundsError):
            raise
        raise BoundsError(f"{path}: {error!r}") from error


def read_premise_facts(path: Path) -> PremiseFacts:
    """The premise-facts input at *path*, checked as :func:`read_table` checks the table: each key once, its source
    one of A / T, its ``as_of`` given, at least one answer (contract v0.10.6: a result's stated-fact item copies the
    stamp's answers, at least one), each answer's and pin's sha256 64 lowercase hex digits, its ``since`` given, a time
    or ``""``; and what wrote the file, so that a fact that is held can be traced to the check of its pins.  Its file
    name and sha256 are kept for the stamp."""
    raw = Path(path).read_bytes()
    try:
        facts = _known(json.loads(raw), FACTS_FIELDS, "the premise facts")
    except json.JSONDecodeError as error:
        raise BoundsError(f"{path}: not JSON ({error})") from error
    if facts.get("format") != 2:
        raise BoundsError(f"{path}: format {facts.get('format')!r}, not 2")
    premises: dict[str, Premise] = {}
    try:
        written = written_by(facts["written_by"])
        for i, held in enumerate(facts.get("premises", ())):
            made = premise_entry(held, f"premise {i}")
            if made.since is None:
                raise BoundsError(f"premise {i}: no since -- a time, or \"\" where the answers name no start")
            if made.key in premises:
                raise BoundsError(f"premise {i}: key {made.key!r} twice")
            premises[made.key] = made
    except (KeyError, TypeError, ValueError) as error:
        if isinstance(error, BoundsError):
            raise
        raise BoundsError(f"{path}: {error!r}") from error
    return PremiseFacts(Path(path).name, hashlib.sha256(raw).hexdigest(), written, premises)


def _is_time(text: str) -> bool:
    try:
        return datetime.strptime(text, _SINCE).strftime(_SINCE) == text
    except ValueError:
        return False


def written_by(held: Any) -> WrittenBy:
    """What wrote a premise-facts file, checked: the script and the list named, their sha256 64 lowercase hex digits."""
    one = _known(held, WRITTEN_FIELDS, "written_by")
    checked = _file(one["checked"], "written_by checked")
    made = WrittenBy(str(one["script"]), _sha256(one["sha256"], "written_by"), checked)
    if not made.script or not made.checked[0]:
        raise BoundsError("written_by: no script, or no list, named")
    return made


def premise_entry(held: Any, where: str) -> Premise:
    """One premise entry, as the premise-facts input writes it and the dump's stamp copies it
    (:func:`premise_facts_json`), checked: its fields known, a key, its source one of A / T, its ``as_of`` given, every
    unresolved name among its classes, at least one answer (contract v0.10.6: a result's stated-fact item copies the
    stamp's answers, at least one), each answer's and pin's sha256 64 lowercase hex digits, its ``since``, where it is
    there, a time of UTC to the second or ``""``.  The build's input
    (:func:`read_premise_facts`) and a dump's reader (core.view.premise_facts_of) check alike.  Raises BoundsError, or
    KeyError / TypeError on a field of the wrong shape."""
    one = _known(held, PREMISE_FIELDS, where)
    agrees = tuple((str(a["record"]), str(a["as_of"]))
                   for a in (_known(x, AGREES_FIELDS, f"{where} agrees_with") for x in one.get("agrees_with", ())))
    made = Premise(str(one["key"]), str(one["source"]), str(one["as_of"]), agrees,
                   tuple(_file(a, f"{where} answer") for a in one.get("answers", ())),
                   tuple(str(c) for c in one.get("classes", ())),
                   tuple(Unresolved(**_known(u, UNRESOLVED_FIELDS, f"{where} unresolved"))
                         for u in one.get("unresolved", ())),
                   tuple((str(x["path"]), _sha256(x["sha256"], f"{where} pin"))
                         for x in (_known(y, PIN_FIELDS, f"{where} pin") for y in one.get("pins", ()))),
                   str(one["since"]) if "since" in one else None)  # fmt: skip
    if not made.key:
        raise BoundsError(f"{where}: no key")
    if made.source not in ("A", "T") or not made.as_of:
        raise BoundsError(f"{where}: source {made.source!r} not A / T, or no as_of")
    if any(name.name not in made.classes for name in made.unresolved):
        raise BoundsError(f"{where}: an unresolved name is not among its classes")
    if not made.answers:
        raise BoundsError(f"{where}: no answers -- a stated fact names the words it rests on")
    if made.since and not _is_time(made.since):
        raise BoundsError(f"{where}: since {made.since!r} is no time as 2026-12-14T00:00:00Z")
    return made


def premise_facts_json(facts: PremiseFacts) -> dict[str, Any]:
    """*facts* as the dump's ``premise_facts`` holds them: the input's file name (not its path) and sha256, and each
    key with its source, as_of, since, agrees_with, answers, classes, unresolved names, pins -- no names of persons --
    and what wrote it."""
    by = facts.written_by
    return {"file": facts.name, "sha256": facts.sha256,
            "written_by": {"script": by.script, "sha256": by.sha256,
                           "checked": {"name": by.checked[0], "sha256": by.checked[1]}},
            "premises": [{"key": one.key, "source": one.source, "as_of": one.as_of, "since": one.since,
                          "agrees_with": [{"record": r, "as_of": a} for r, a in one.agrees_with],
                          "answers": [{"name": n, "sha256": s} for n, s in one.answers],
                          "classes": list(one.classes),
                          "unresolved": [{"name": u.name, "check": u.check, "section": u.section}
                                         for u in one.unresolved],
                          "pins": [{"path": p, "sha256": s} for p, s in one.pins]}
                         for one in facts.premises.values()]}  # fmt: skip


def text_sha256(node: ast.AST) -> str:
    """The hash a row keeps of a scope or a read: the node's ``ast.dump`` without positions, so an edit of its code
    changes it and a comment, a blank line or a move does not."""
    return hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()


def _scopes(tree: ast.Module) -> list[tuple[str, ast.AST]]:
    """Every def and class of *tree* with its PEP 3155 qualname, outer first."""
    found: list[tuple[str, ast.AST]] = []

    def walk(body: Iterable[ast.AST], prefix: str, in_def: bool) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = f"{prefix}{'<locals>.' if in_def else ''}{node.name}"
                found.append((name, node))
                walk(node.body, f"{name}.", not isinstance(node, ast.ClassDef))
                continue
            for field in ("body", "orelse", "finalbody", "handlers", "cases"):  # a def nested in a block
                walk(getattr(node, field, ()) or (), prefix, in_def)

    walk(tree.body, "", False)
    return found


def scope_of(tree: ast.Module, line: int) -> tuple[str, ast.AST]:
    """The innermost def or class holding *line*, by qualname, else ``<module>`` with the top-level statement
    holding it."""
    best: Optional[tuple[int, str, ast.AST]] = None
    for name, node in _scopes(tree):
        start = node.lineno  # type: ignore[attr-defined]
        if start <= line <= (getattr(node, "end_lineno", None) or start) and (best is None or start >= best[0]):
            best = (start, name, node)
    if best is not None:
        return best[1], best[2]
    for statement in tree.body:
        if statement.lineno <= line <= (statement.end_lineno or statement.lineno):
            return MODULE_SCOPE, statement
    return MODULE_SCOPE, tree


def read_target(tree: ast.Module, qualname: str) -> Optional[ast.AST]:
    """A read's node: a def or class by qualname, a module-level statement by the name it binds, or the whole module
    (``<module>``: a reading over everything a module holds, such as its top-level classes)."""
    if qualname == MODULE_SCOPE:
        return tree
    for name, node in _scopes(tree):
        if name == qualname:
            return node
    for statement in tree.body:
        targets = statement.targets if isinstance(statement, ast.Assign) else \
            [statement.target] if isinstance(statement, ast.AnnAssign) else []  # fmt: skip
        if any(isinstance(one, ast.Name) and one.id == qualname for one in targets):
            return statement
    return None


def site_keys(sites: Sequence[L.LookupSite],
              trees: Mapping[str, ast.Module]) -> dict[L.LookupSite, tuple[SiteKey, str]]:  # fmt: skip
    """Each site's key and its scope's text hash, the ordinal counted among the scope's sites of the same form and
    note in the census's order (by line)."""
    counted: dict[tuple[str, str, str, str], int] = {}
    keyed: dict[L.LookupSite, tuple[SiteKey, str]] = {}
    for site in sites:
        tree = trees.get(site.module.path)
        if tree is None:
            continue
        scope, node = scope_of(tree, site.line)
        slot = (site.module.path, scope, site.form, site.note)
        nth = counted.get(slot, 0)
        counted[slot] = nth + 1
        keyed[site] = (SiteKey(site.module.path, scope, site.form, site.note, nth), text_sha256(node))
    return keyed


#: A rule binding one group C site: a Bound, or the cause it is unbound.
GroupRule = Callable[[L.LookupSite], "Bound | Unbound"]
#: A check of an unresolved configured name (by check name): whether it holds on this tree.
Check = Callable[[Unresolved], bool]


def bind(census: L.Census, trees: Mapping[str, ast.Module], table: Table, facts: Optional[PremiseFacts], *,
         resolves: Callable[[str], bool], checks: Mapping[str, Check],
         group_c: Optional[GroupRule] = None) -> tuple[list[Bound], list[Unbound]]:  # fmt: skip
    """Each census site bound or unbound (design d2 sections 1-4).  *trees* by module path; *resolves* says whether a
    ``module:Class`` names a corpus class; *checks* by name; *group_c* binds a group C site (None: unbound).  Every
    unread file is an unbound entry of its own: a site there is not seen."""
    keyed = site_keys(census.sites, trees)
    rows: dict[SiteKey, list[Row]] = {}
    for row in table.rows:
        rows.setdefault(row.key, []).append(row)
    bound: list[Bound] = []
    unbound: list[Unbound] = [Unbound(None, f"unread: {path}") for path in census.unread]
    for site in census.sites:
        if site.form == L.STDLIB_COPY and site.note in _COPIES:
            bound.append(Bound(site, PICKLE_GROUND, (), None, "C", "by form: the pickle / copy ground"))
            continue
        if site not in keyed:
            unbound.append(Unbound(site, "no tree"))
            continue
        key, scope_sha = keyed[site]
        held = rows.get(key, [])
        same_scope = [one for one in held if one.scope_sha256 == scope_sha]
        if not same_scope:
            unbound.append(Unbound(site, "scope changed" if held else "no row"))
            continue
        match = next((one for one in same_scope if all(_read_sha(trees, read) == read.sha256 for read in one.reads)),
                     None)  # fmt: skip
        if match is None:
            stale = next(read for read in same_scope[0].reads if _read_sha(trees, read) != read.sha256)
            unbound.append(Unbound(site, f"read changed: {stale.path} {stale.qualname}"))
            continue
        made: Bound | Unbound
        if match.premise is not None and match.kind != PREMISE and \
                (facts is None or match.premise not in facts.premises):  # fmt: skip
            made = Unbound(site, f"premise not given: {match.premise}")  # a reading resting on a premise (R998)
        elif match.kind == RULE_GROUP_C:
            made = group_c(site) if group_c is not None else Unbound(site, "no group C rule")
        elif match.kind == PREMISE:
            made = _premise_bound(site, match, facts, resolves, checks)
        elif any(not resolves(name) for name in match.classes):
            missing = next(name for name in match.classes if not resolves(name))
            made = Unbound(site, f"{missing} names no corpus class")  # a stop put back nowhere would be a silent drop
        else:
            made = Bound(site, match.kind, match.classes, match.premise, match.source, match.evidence)
        if isinstance(made, Bound):
            bound.append(made)
        else:
            unbound.append(made)
    return bound, unbound


def _read_sha(trees: Mapping[str, ast.Module], read: Read) -> Optional[str]:
    tree = trees.get(read.path)
    node = read_target(tree, read.qualname) if tree is not None else None
    return text_sha256(node) if node is not None else None


def _premise_bound(site: L.LookupSite, row: Row, facts: Optional[PremiseFacts], resolves: Callable[[str], bool],
                   checks: Mapping[str, Check]) -> Bound | Unbound:  # fmt: skip
    premise = facts.premises.get(row.premise or "") if facts is not None else None
    if premise is None:
        return Unbound(site, f"premise not given: {row.premise}")
    allowed = {one.name: one for one in premise.unresolved}
    held: list[str] = []
    for name in premise.classes:
        if resolves(name):
            held.append(name)
            continue
        # a name no corpus class answers binds only by its check, which runs only where the name does not resolve
        one = allowed.get(name)
        check = checks.get(one.check) if one is not None else None
        if one is None:
            return Unbound(site, f"premise {premise.key}: {name} names no corpus class")
        if check is None or not check(one):
            return Unbound(site, f"premise {premise.key}: {name} unresolved, check {one.check} not passed")
    # the row's own classes join the premise's (a caller's literal beside a configured name: Interaction's launcher)
    return Bound(site, PREMISE, tuple(held) + tuple(one for one in row.classes if one not in held),
                 premise.key, premise.source, row.evidence)  # fmt: skip


#: A receiver's types as the build reads them: a set of hashable class references, or None for unknown.
Types = Optional[frozenset[Hashable]]


@dataclass(frozen=True, slots=True)
class Store:
    """An attribute store whose value may be a class (design d2 section 2): where, on what, and why class-ish."""

    module: str
    line: int
    receiver: Types
    why: str


class StoreRule:
    """Group C's rule (design d2 section 2, R996 2 / R998 / R999): a getattr by a computed name on a receiver yields a
    class only if a class-ish value was stored on an object of the receiver's classes.  The site is unbound when its
    receiver is unknown, when its classes (up and down) hold an outside class or a class with an outside or unread
    base (unless the assumed ``outside-holds`` key is given), or when any class-ish store lands on them -- a store on
    an unknown receiver lands everywhere.

    *receiver_of(site)*: the getattr's receiver's types; *related(types)*: those types with every class above and
    below them, and whether any is outside or has an outside base (None: not bounded -- a base unread, or a receiver
    typed bare object); *stores*: every
    class-ish store of the corpus (:func:`classish_stores`)."""

    def __init__(self, receiver_of: Callable[[L.LookupSite], Types],
                 related: Callable[[frozenset[Hashable]], Optional[tuple[frozenset[Hashable], bool]]],
                 stores: Sequence[Store], outside_holds: bool) -> None:  # fmt: skip
        self.receiver_of = receiver_of
        self.related = related
        self.stores = stores
        self.outside_holds = outside_holds
        self.unknown = [one for one in stores if one.receiver is None]

    def __call__(self, site: L.LookupSite) -> Bound | Unbound:
        types = self.receiver_of(site)
        if types is None:
            return Unbound(site, "group C: receiver unknown")
        closure = self.related(types)
        if closure is None:
            return Unbound(site, "group C: the receiver's classes not bounded (a base unread, or a bare object)")
        classes, outside = closure
        if outside and not self.outside_holds:
            return Unbound(site, f"group C: an outside receiver ({OUTSIDE_HOLDS} not given)")
        if self.unknown:
            first = self.unknown[0]
            return Unbound(site, f"group C: a class-ish store on an unknown receiver at {first.module}:{first.line}")
        for one in self.stores:
            if one.receiver is not None and one.receiver & classes:
                return Unbound(site, f"group C: a class-ish store at {one.module}:{one.line}")
        return Bound(site, RULE_GROUP_C, (), OUTSIDE_HOLDS if outside else None, "C", "group C store rule")


def classish_stores(trees: Mapping[str, ast.Module], corpus_classes: set[str], census_lines: set[tuple[str, int]],
                    type_of: Callable[[str, ast.AST], Types],
                    classish_of: Callable[[str, ast.AST], Optional[bool]],
                    self_types: Callable[[str, ast.AST], Types]) -> list[Store]:  # fmt: skip
    """Every attribute store of the corpus whose value may be a class (design d2 section 2): ``o.x = v``, an
    annotated or augmented one, ``setattr(o, n, v)``, a class-body assignment, and a class nested in a class body or
    a corpus class imported there (R1004 1; the receiver of these: the class).

    Class-ish by the value's type where the build has one (*classish_of*: True / False; None where mypy gave none),
    else by name: a corpus class named, or a class of an object, in a use the census counts (not only compared, read,
    formatted or tested), not called; or a census site in the value (*census_lines*).  *type_of* gives a receiver's
    types; *self_types* a class body's own class."""
    found: list[Store] = []
    for path, tree in trees.items():
        scope = L._Scope(L._imports(tree))
        parents = {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        for node in ast.walk(tree):
            pairs: list[tuple[Optional[ast.AST], ast.AST, ast.AST]] = []
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    for one in ast.walk(target):
                        if isinstance(one, ast.Attribute) and isinstance(one.ctx, ast.Store):
                            pairs.append((one.value, node.value, node))
            elif isinstance(node, ast.Call) and L._dotted(node.func, scope) in ("setattr", "builtins.setattr") and \
                    len(node.args) > 2:  # fmt: skip
                pairs.append((node.args[0], node.args[2], node))
            elif isinstance(node, ast.ClassDef):
                pairs.extend((node, statement.value, statement) for statement in node.body
                             if isinstance(statement, (ast.Assign, ast.AnnAssign)) and statement.value is not None)
                # a nested class, or a class imported in the body, is a class-valued attribute too (R1004 1)
                for statement in node.body:
                    if isinstance(statement, ast.ClassDef):
                        found.append(Store(path, statement.lineno, self_types(path, node), "nested class"))
                    elif isinstance(statement, (ast.Import, ast.ImportFrom)):
                        names = [(one.asname or one.name).split(".")[0] if isinstance(statement, ast.Import) else
                                 one.name for one in statement.names]  # fmt: skip
                        if any(name in corpus_classes for name in names):
                            found.append(Store(path, statement.lineno, self_types(path, node), "class imported"))
            for receiver, value, at in pairs:
                # a display or a comprehension is read by its elements, whatever its type (R1003 3)
                typed = None if isinstance(value, _DISPLAYS) else classish_of(path, value)
                reason = ("type" if typed else None) if typed is not None else \
                    _classish_by_name(path, value, parents, scope, corpus_classes, census_lines)  # fmt: skip
                if reason is None:
                    continue
                types = self_types(path, receiver) if isinstance(receiver, ast.ClassDef) else \
                    type_of(path, receiver) if receiver is not None else None  # fmt: skip
                found.append(Store(path, getattr(at, "lineno", 0), types, reason))
    return found


def _classish_by_name(path: str, value: ast.AST, parents: Mapping[int, ast.AST], scope: L._Scope,
                      corpus_classes: set[str], census_lines: set[tuple[str, int]]) -> Optional[str]:  # fmt: skip
    """Why *value* may be a class, read by name where mypy gave it no type: a corpus class named, or a class of an
    object, in a use the census counts and not called; or a census site in it.  None where neither."""
    for node in ast.walk(value):
        name = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None
        named = name in corpus_classes and isinstance(getattr(node, "ctx", None), ast.Load)
        if named or L._class_of(node, scope):
            use = L._class_of_use(node, parents, scope)
            if use is not None and use != "called":
                return f"names {name}" if named else "class of an object"
        if isinstance(node, ast.Call) and (path, node.lineno) in census_lines:
            return "census site"
    return None


#: Outside classes whose instance may be a class or a callable that makes one (R999): ``object``, ``type``, and a
#: callable's fallback (``builtins.function``: a Callable value).
_CLASSISH_OUTSIDE = frozenset({"builtins.object", "builtins.type", "builtins.function"})
#: Containers: their type says nothing of their elements (the receivers keep no type arguments), so a value of one is
#: read by name, element by element (R1003 3).
_CONTAINERS = frozenset({"builtins.tuple", "builtins.list", "builtins.dict", "builtins.set", "builtins.frozenset",
                         "collections.OrderedDict", "collections.defaultdict", "collections.deque"})  # fmt: skip
_DISPLAYS = (ast.Tuple, ast.List, ast.Dict, ast.Set, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def classish_type(receivers: Any, metaclasses: frozenset[str],
                  corpus_metaclass: Callable[[Any], bool]) -> Optional[bool]:  # fmt: skip
    """Whether a value of the types mypy gave (*receivers*: core.types_mypy's Receivers) may be a class (R999): Any
    and every other unknown, ``type[...]`` (a class object), ``object``, a Callable, an instance of a metaclass (an
    outside one in *metaclasses*, a corpus one by *corpus_metaclass*), a union holding any of them (a TypeVar is read
    as its bound or values) -- True; only instances of other classes, None or a literal -- False; None where mypy
    gave the expression no type (``not-checked``) or the value is a container (its elements' types are not kept):
    the reader falls back to names.  It trusts declared annotations,
    as the byname rule trusts the resolver's declared type (spec v0.45.8): the same residual."""
    from bamboo.codemap.core.keys import DefKey, OutsideType
    from bamboo.codemap.core.types_mypy import ClassObject, Unknown

    if isinstance(receivers, Unknown):
        return None if receivers.reason == "not-checked" else True
    if any(isinstance(one, OutsideType) and one.fqname in _CONTAINERS for one in receivers):
        return None  # a container: its elements are read by name (R1003 3)
    for one in receivers:
        if isinstance(one, ClassObject):
            return True
        if isinstance(one, OutsideType) and (one.fqname in _CLASSISH_OUTSIDE or one.fqname in metaclasses):
            return True
        if isinstance(one, DefKey) and corpus_metaclass(one):
            return True
    return False
