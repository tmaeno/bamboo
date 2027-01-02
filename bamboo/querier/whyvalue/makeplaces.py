"""Once per pin: every line that puts a column of a task or a job, from the map's records and the source."""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Iterator, Mapping
from typing import Any, NamedTuple, Optional

from .calls import Calls, DefKey, Put
from .panda import ENTITIES, Panda
from .place import ATTRIBUTE, BIND, DICT, METHOD, SQL, Place
from .source import Source, above_of, called_name, def_of, nodes, parent

Records = Mapping[str, Any]
OF_SPEC = {e.spec: e.name for e in ENTITIES.values()}
OF_TABLE = {t: e.name for e in ENTITIES.values() for t in e.tables}
#: The length a formula is kept to in the list: the whole of it is read anew from the source.
SHORT = 80


def _not_of_the_service(path: str) -> bool:
    return "test" in path


def _own_ways(path: str) -> bool:
    """A test, or a Spec's own file: what it puts is put by whoever calls it."""
    return "/test" in path or "tests/" in path or path.endswith("Spec.py")


def calls_of(records: Records, source: Source, panda: Panda) -> Calls:
    """The calls the map knows, and for each def the columns it has a line for."""
    spans = {}
    for d in records["defs"]:
        if d["kind"] != "class":
            spans[_key(d["key"])] = (d["span"]["line"], d["span"]["end_line"])
    plain = Calls(source, spans, {}, {})
    calls: dict[DefKey, set[tuple[int, DefKey]]] = defaultdict(set)
    for one in records["call_sites"]:
        span = one["site"]["span"]
        path = span["module"]["path"]
        by = plain.at(path, span["line"])
        if by is None or _not_of_the_service(path):
            continue
        for outcome in one.get("outcomes") or ():
            for to in outcome.get("targets") or ():
                if to.get("def"):
                    calls[by].add((span["line"], _key(to["def"])))
    puts = typed_puts(records, plain)
    for k, more in _untyped_puts(records, source, panda, plain).items():
        puts[k] |= more
    return Calls(source, spans, calls, puts)


def _key(d: Mapping[str, Any]) -> DefKey:
    return DefKey(d["module"]["path"], d["qualname"])


#: A Spec's ways of taking a whole row in: no line of theirs puts one column.
_WHOLE_ROW = ("__init__", "__setattr__", "pack", "__setstate__")


def typed_puts(records: Records, spans: Calls) -> dict[DefKey, set[Put]]:
    """def -> the columns it puts into a thing that the map knows the class of"""
    puts: dict[DefKey, set[Put]] = defaultdict(set)
    for w, path, line, column in _writes(records):
        entity = OF_SPEC.get(w["attribute"]["owner"].get("qualname"))
        k = spans.at(path, line)
        if (
            entity
            and not w.get("role")
            and k
            and not _not_of_the_service(path)
            and k.last not in _WHOLE_ROW
        ):
            puts[k].add(Put(entity, column, line))
    return puts


def _writes(records: Records) -> Iterator[tuple[Mapping[str, Any], str, int, str]]:
    """(the write of an attribute, its file, line and column)"""
    for w in records["writes"]:
        if w.get("attribute") and "module" in w["site"]:
            yield w, w["site"]["module"]["path"], w["site"]["line"], w["attribute"][
                "name"
            ].lower()


def _untyped_puts(
    records: Records, source: Source, panda: Panda, spans: Calls
) -> dict[DefKey, set[Put]]:
    """A line whose thing the map could not type may put into any Spec that has a column of that name."""
    puts: dict[DefKey, set[Put]] = defaultdict(set)
    typed = {(path, line, column) for _, path, line, column in _writes(records)}
    columns = {
        e.name: {c.lower() for c in panda.columns(panda.specs[e.spec])}
        for e in ENTITIES.values()
    }
    for path in {k.path for k in spans.spans}:
        if _not_of_the_service(path):
            continue
        try:
            tree = source.tree(path)
        except (OSError, SyntaxError):
            continue
        for n in nodes(tree):
            at = (
                spans.at(path, n.lineno)
                if isinstance(n, (ast.Call, ast.Attribute))
                else None
            )
            if at is None:
                continue
            if isinstance(n, ast.Call):
                named = _set_by_name(n)
                if named is not None:
                    puts[at] |= {
                        Put(e, c, n.lineno)
                        for e, cs in columns.items()
                        for c in cs
                        if named in ("", c)
                    }
            elif (
                isinstance(n, ast.Attribute)
                and isinstance(n.ctx, ast.Store)
                and ast.unparse(n.value) != "self"
            ):
                column = n.attr.lower()
                if (path, n.lineno, column) not in typed:
                    puts[at] |= {
                        Put(e, column, n.lineno)
                        for e, cs in columns.items()
                        if column in cs
                    }
    return puts


def _set_by_name(call: ast.Call) -> Optional[str]:
    """The column that a ``setattr`` on another thing than self names, "" where it is not spelled; None for any other."""
    if not (
        isinstance(call.func, ast.Name)
        and call.func.id == "setattr"
        and len(call.args) == 3
    ):
        return None
    if ast.unparse(call.args[0]) == "self":
        return None
    name = call.args[1]
    return str(name.value).lower() if isinstance(name, ast.Constant) else ""


class _Found(NamedTuple):
    """A line that puts a column, before the def round it is looked at."""

    entity: str
    column: str
    path: str
    line: int
    how: str
    bind: str = (
        ""  #: of the statement's own text, what stands there: a literal, an expression, a column
    )


class MakePlaces:
    def __init__(
        self, records: Records, source: Source, panda: Panda, calls: Calls
    ) -> None:
        self.records, self.source, self.panda, self.calls = (
            records,
            source,
            panda,
            calls,
        )
        #: a bind's line -> the statements it goes to
        self._goes_to: dict[tuple[Any, ...], set[int]] = defaultdict(set)
        self._writers = self._out_of_a_thing()

    def all(self) -> dict[str, dict[str, list[Place]]]:
        """entity -> column -> its places"""
        found: dict[str, dict[str, list[Place]]] = {
            name: defaultdict(list) for name in ENTITIES
        }
        born = {*self._into_attributes()}
        born |= {*self._into_statements()}
        for one in sorted(born):
            found[one.entity][one.column].append(self._place(one))
        for column, place in self._by_methods():
            found[place.entity][column].append(place)
        return found

    def _out_of_a_thing(self) -> dict[tuple[str, str], set[DefKey]]:
        """(entity, column) -> the defs with a statement that takes the column out of a thing."""
        by_name: dict[tuple[str, str], list[DefKey]] = defaultdict(list)
        for k in self.calls.spans:
            by_name[(k.path, k.last)].append(k)
        found: dict[tuple[str, str], set[DefKey]] = defaultdict(set)
        for r in self.records["set_froms"]:
            table, column = r["column"].split(".")
            if table in OF_TABLE and r["value"] == "object":
                path, name = r["owner"].split("::")
                found[(OF_TABLE[table], column)].update(by_name[(path, name)])
        return found

    def written_by(
        self, entity: str, column: str, k: Optional[DefKey]
    ) -> tuple[str, ...]:
        """The defs that write the column out of a thing and may be come to after this def's line."""
        reached = {one for u in self.calls.above(k) for one in self.calls.reach(u)}
        return tuple(
            sorted(
                {
                    f"{w.path}::{w.last}"
                    for w in self._writers[(entity, column)]
                    if w in reached
                }
            )
        )

    def _into_attributes(self) -> Iterator[_Found]:
        known = set()
        for w in self.records["writes"]:
            attribute = w.get("attribute")
            if not attribute or w.get("role") or w["kind"] != "assign":
                continue
            entity = OF_SPEC.get(attribute["owner"].get("qualname"))
            if entity and not _own_ways(w["site"]["module"]["path"]):
                one = _Found(
                    entity,
                    attribute["name"].lower(),
                    w["site"]["module"]["path"],
                    w["site"]["line"],
                    ATTRIBUTE,
                )
                known.add((one.path, one.line, one.column))
                yield one
        # where the map could not type the thing at the write, the sources of the value name its class
        for r in self.records["write_froms"]:
            spec, _, name = r["subject"].partition(".")
            path, line = r["owner"].split("::")[0], r["line"]
            if spec not in OF_SPEC or _not_of_the_service(path) or _own_ways(path):
                continue
            if (path, line, name.lower()) in known:
                continue
            if any(
                isinstance(n, ast.Attribute)
                and isinstance(n.ctx, ast.Store)
                and n.lineno == line
                and n.attr == name
                for n in nodes(self.source.tree(path))
            ):
                known.add((path, line, name.lower()))
                yield _Found(OF_SPEC[spec], name.lower(), path, line, ATTRIBUTE)

    def _into_statements(self) -> Iterator[_Found]:
        for r in self.records["set_froms"]:
            table, column = r["column"].split(".")
            path, name = r["owner"].split("::")
            if table not in OF_TABLE or _own_ways(path):
                continue
            entity, statement = OF_TABLE[table], r["statement"]
            if r["value"] in ("literal", "expression", "column"):
                yield _Found(entity, column, path, statement, SQL, r["value"])
            elif r["value"] == "bind":
                d = self._def_named(path, name.split(".")[-1], statement)
                for line, how in _binds(d, statement, r["text"]) if d else ():
                    one = _Found(entity, column, path, line, how, r["text"])
                    self._goes_to[one[2:]].add(statement)
                    yield one

    def _def_named(self, path: str, name: str, line: int) -> Any:
        found = None
        for n in nodes(self.source.tree(path)):
            if (
                isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                and n.name == name
            ):
                if n.lineno <= line <= (n.end_lineno or 0):
                    found = n
        return found

    def _place(self, one: _Found) -> Place:
        k = self.calls.at(one.path, one.line)
        place: dict[str, Any] = {
            "entity": one.entity,
            "path": one.path,
            "line": one.line,
            "of": k.name if k else None,
            "how": one.how,
        }
        if one.how == SQL:
            return Place(**place, formula="", statements=(one.line,))
        statement = self.source.statement(one.path, one.line)
        d = def_of(statement)
        value: Any = (
            bound_value(statement, one.line, one.bind)
            if one.how == DICT
            else getattr(statement, "value", None)
        )
        text = ast.unparse(value)[:SHORT] if value is not None else ""
        if one.how == ATTRIBUTE:
            plain = isinstance(statement, ast.Assign)
            constant = (
                self.panda.constant(statement.value, d, statement) if plain else None
            )
            written_by = self.written_by(one.entity, one.column, k)
            return Place(
                **place, formula=text, constant=_pair(constant), written_by=written_by
            )
        return Place(
            **place,
            formula=text,
            constant=_pair(self.panda.constant(value, d, statement)),
            statements=tuple(sorted(self._goes_to[one[2:]])),
            bind=one.bind.lower(),
        )

    def _by_methods(self) -> Iterator[tuple[str, Place]]:
        """A Spec's method that puts the column: its callers are the places."""
        for k, puts in self.calls.puts.items():
            entity = OF_SPEC.get(k.name.partition(".")[0])
            if entity is None or "." not in k.name:
                continue
            for column in sorted({p.column for p in puts if p.entity == entity}):
                lines = [
                    p.line for p in puts if p.entity == entity and p.column == column
                ]
                constant = None
                if len(lines) == 1:
                    statement = self.source.statement(k.path, lines[0])
                    if isinstance(statement, ast.Assign):
                        constant = self.panda.constant(statement.value, None)
                for by, line in self.calls.callers.get(k, ()):
                    yield column, Place(
                        entity,
                        by.path,
                        line,
                        by.name,
                        METHOD,
                        k.name,
                        _pair(constant),
                        written_by=self.written_by(
                            entity, column, self.calls.at(by.path, line)
                        ),
                    )


def _pair(constant: Optional[list[Any]]) -> Optional[tuple[str, Any]]:
    return (constant[0], constant[1]) if constant else None


def bound_value(statement: ast.AST, line: int, bind: str) -> Any:
    """What the dict in this statement holds under the bind."""
    for n in ast.walk(statement):
        if isinstance(n, ast.Dict):
            for key, value in zip(n.keys, n.values, strict=False):
                if (
                    isinstance(key, ast.Constant)
                    and key.lineno == line
                    and str(key.value).lower() == bind.lower()
                ):
                    return value
    return None


def _binds(d: Any, statement: int, bind: str) -> Iterator[tuple[int, str]]:
    """The lines of the def that give the bind of this statement its value: (line, how)"""
    within = nodes(d)
    call = next(
        (
            n
            for n in within
            if isinstance(n, ast.Call)
            and n.lineno <= statement <= (n.end_lineno or 0)
            and isinstance(n.func, ast.Attribute)
            and called_name(n) in ("execute", "executemany")
        ),
        None,
    )
    given = (
        call.args[1].id
        if call and len(call.args) > 1 and isinstance(call.args[1], ast.Name)
        else None
    )
    since = _made_anew(d, call, given, statement)
    for n in within:
        if not since <= getattr(n, "lineno", 0) <= statement:
            continue
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if (
                    isinstance(t, ast.Subscript)
                    and isinstance(t.slice, ast.Constant)
                    and t.slice.value == bind
                    and (given is None or ast.unparse(t.value) == given)
                ):
                    yield n.lineno, BIND
        elif isinstance(n, ast.Dict):
            over = parent(n)
            handed = call is not None and n in call.args
            named = (
                isinstance(over, (ast.Assign, ast.AnnAssign))
                and _first_target(over) == given
            )
            if handed or named:
                for key in n.keys:
                    if isinstance(key, ast.Constant) and key.value == bind:
                        yield key.lineno, DICT


def _first_target(n: Any) -> str:
    return ast.unparse(n.targets[0] if isinstance(n, ast.Assign) else n.target)


def _made_anew(
    d: Any, call: Optional[ast.Call], given: Optional[str], statement: int
) -> int:
    """The line where the dict of binds was surely last made before the statement."""
    blocks = set()
    below: Optional[ast.AST] = call
    while below is not None and below is not d:
        over, held, _ = above_of(below)
        blocks.add((id(over), held))
        below = over
    found = [0]
    for n in nodes(d):
        if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.lineno < statement:
            into = n.targets if isinstance(n, ast.Assign) else [n.target]
            over, held, _ = above_of(n)
            if (
                any(isinstance(t, ast.Name) and t.id == given for t in into)
                and (id(over), held) in blocks
            ):
                found.append(n.lineno)
    return max(found)
