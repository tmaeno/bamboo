"""From a write of a status back over the map's records, to where the id it is done for comes from.

A way goes on over parameters, fields and SELECTs until it comes to a SELECT that does not take the id, a call from
outside, a new row, or a place the records do not carry it over.  Such a place is a stop with its reason, on that way;
what may hide a way without ending one is a mark; what is left out on purpose is counted in ``dropped``.  Nothing is
guessed.
"""

from __future__ import annotations

import ast
import itertools
import re
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple, Optional

from bamboo.codemap.core import pathcond
from bamboo.codemap.core.evaluate import UNKNOWN

from .entity import ENTITIES
from .messages import Send, sends

Record = Mapping[str, Any]

#: A walk that has come to more places than this is given up, and says so.
MOST_PLACES = 6000
#: Calls passed whose own tests are kept to be decided by their callers.
LONGEST_CHAIN = 6
#: Parts of parts of a value that are followed.
DEEPEST_PART = 6
#: Ways the parameters of one call may be held together before only the settled ones are used.
MOST_HELD = 16

_FROMS = ("write_froms", "key_froms", "parameter_froms", "field_froms")
_EMPTY_BOXES = ("[]", "{}", "set()")
_FILLS = {
    "append",
    "extend",
    "add",
    "insert",
    "put",
    "setdefault",
    "update",
    "pack",
}


class Place(NamedTuple):
    """A place on a way.  A write or a SELECT has its line as *name*, a parameter its def as *owner*, a field its
    class.

    part: which part of the value is wanted (``[0]``, ``.jobs``, ``[*]``)
    chain: the calls passed whose own tests are not decided yet, innermost first
    via: the calls the value is known to have come through (of a field: where its object was made)
    """

    kind: str
    file: str
    owner: str
    name: str
    part: tuple[str, ...] = ()
    chain: tuple[tuple[Optional[tuple[str, str]], str], ...] = ()
    via: Optional[frozenset[str]] = None

    @property
    def at(self) -> str:
        return f"{self.file}:{self.name}"

    def __str__(self) -> str:
        return "|".join(q for q in (self.kind, self.file, self.owner, self.name) if q)


Said = tuple[str, str]  #: what is said, and of which place


@dataclass
class Reached:
    """Where a walk came to.  Each end and stop has the place it was come to from."""

    came_from: dict[Place, Optional[Place]]
    ends: dict[Said, Place]
    stops: dict[Said, Optional[Place]]

    def way(self, place: Optional[Place]) -> list[str]:
        way = []
        while place is not None:
            way.append(str(place))
            place = self.came_from[place]
        return way[::-1]


@dataclass
class _Step:
    places: set[Place] = field(default_factory=set)
    ends: set[Said] = field(default_factory=set)
    stops: set[Said] = field(default_factory=set)

    def add(self, other: "_Step") -> None:
        self.places |= other.places
        self.ends |= other.ends
        self.stops |= other.stops


def span(site: Record) -> Record:
    return site.get("span") or site


def place_of(site: Record) -> str:
    return f"{span(site)['module']['path']}:{span(site)['line']}"


def short_def(owner: str) -> str:
    """The def as a call names it; a constructor with its class."""
    parts = owner.split("::")[1].split(".")
    return parts[-1] if parts[-1] != "__init__" else ".".join(parts[-2:])


def _file(owner: str) -> str:
    return owner.split("::")[0]


def _last(owner: str) -> str:
    return owner.split("::")[-1].split(".")[-1]


def _steps(path: str) -> tuple[str, ...]:
    return tuple(
        re.findall(
            r"\.\*|\.\w+(?:\(\))?|\[(?:'[^']*'|\"[^\"]*\"|[^\[\]]*)\]",
            path.replace("...", ""),
        )
    )


def _fixed(step: str) -> bool:
    return step[0] == "." or step[1:2] in ("'", '"') or step[1:-1].lstrip("-").isdigit()


def _may_meet(one: str, other: str) -> bool:
    """Whether two steps may name the same part.  A key worked out as the code runs may be any."""
    if one == other or "*" in one or "*" in other:
        return True
    if not (_fixed(one) and _fixed(other)):
        return True
    same = one.strip(".[]'\"") == other.strip(".[]'\"")
    return same and (one[0] == "[") == (other[0] == "[")


def _step_of(key: str) -> str:
    return key if key[:1] in (".", "[") else f"[{key}]"


def _where(source: Record) -> str:
    return str((source.get("at") or source.get("route") or ["?:0"])[0])


def _change_key(change: Record) -> tuple:
    return tuple(change.get(k) for k in ("at", "kind", "what", "key", "value_text"))


def called_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return getattr(call.func, "id", "")


def _records_in(tree: Any) -> Iterable[Record]:
    """Every record held in *tree*, each once."""
    todo, seen = [tree], set()
    while todo:
        one = todo.pop()
        if isinstance(one, list):
            todo += one
        elif isinstance(one, dict) and id(one) not in seen:
            seen.add(id(one))
            yield one
            todo += [v for v in one.values() if isinstance(v, (list, dict))]


class Code:
    """The pin's code, for what stands on the way to a line."""

    def __init__(self, records: Record, root: Path):
        self.root = root
        self._lines: dict[str, dict[int, list[ast.AST]]] = {}
        self._defs: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
        for one in records["defs"]:
            if one["kind"] != "lambda":
                at = one["span"]
                self._defs[at["module"]["path"]].append(
                    (at["line"], at["end_line"], one["key"]["qualname"])
                )
        self._trees: dict[str, ast.Module] = {}

    def files(self) -> Collection[str]:
        return self._defs.keys()

    def tree(self, file: str) -> ast.Module:
        if file not in self._trees:
            tree = ast.parse((self.root / file).read_text())
            pathcond.attach_parents(tree)
            self._trees[file] = tree
        return self._trees[file]

    def lines(self, file: str) -> Mapping[int, list[ast.AST]]:
        if file not in self._lines:
            by: dict[int, list[ast.AST]] = defaultdict(list)
            for node in ast.walk(self.tree(file)):
                if isinstance(node, (ast.Call, ast.stmt)):
                    by[node.lineno].append(node)
            self._lines[file] = by
        return self._lines[file]

    def node(self, at: str) -> tuple[Any, Any]:
        """The statement or call at a place, and the def it stands in."""
        file, line = at.rsplit(":", 1)
        if not line.isdigit():
            return None, None
        nodes = self.lines(file).get(int(line), [])
        blocks = (ast.If, ast.For, ast.With, ast.Try, ast.While, ast.FunctionDef)
        nodes = [n for n in nodes if not isinstance(n, blocks)] or nodes
        if not nodes:
            return None, None
        return nodes[0], pathcond.enclosing_function(nodes[0])

    def tests(self, at: str) -> list[str]:
        """The ifs on the way to a place, within its def."""
        node, function = self.node(at)
        return ifs(node, function) if function is not None else []

    def calls(self, at: str) -> list[ast.Call]:
        """The calls that begin at a line."""
        file, line = at.rsplit(":", 1)
        if not line.isdigit():
            return []
        return [
            n for n in self.lines(file).get(int(line), []) if isinstance(n, ast.Call)
        ]

    def calls_over(self, at: str) -> list[ast.Call]:
        """The calls that a line stands in."""
        file, line = at.rsplit(":", 1)
        return [
            n
            for n in ast.walk(self.tree(file))
            if isinstance(n, ast.Call)
            and n.lineno <= int(line) <= (n.end_lineno or n.lineno)
        ]

    def def_at(self, at: str) -> str:
        """The innermost def a place stands in, by its qualified name; ``-`` for none."""
        file, line = at.rsplit(":", 1)
        found = [d for d in self._defs.get(file, ()) if d[0] <= int(line) <= d[1]]
        return max(found)[2] if found else "-"


def ifs(node: Any, function: Any) -> list[str]:
    said: list[str] = []
    for test, holds in pathcond._tests_on(node, function):
        text = ast.unparse(test)
        text = text if holds else f"not ({text})"
        if text not in said:
            said.append(text)
    return said


class Walk:
    def __init__(self, records: Record, root: Path):
        self.records = records
        self.code = Code(records, root)
        self._writes: dict[str, list[Record]] = defaultdict(list)
        self._keys: dict[str, list[Record]] = defaultdict(list)
        self._parameters: dict[tuple[str, str, str], list[Record]] = defaultdict(list)
        self._fields: dict[tuple[str, str, str], Record] = {}
        for one in records["write_froms"]:
            self._writes[f"{_file(one['owner'])}:{one['line']}"].append(one)
        for one in records["key_froms"]:
            for line in {one["statement"], *itertools.chain(*one["writes"].values())}:
                self._keys[f"{one['file']}:{line}"].append(one)
        for one in records["parameter_froms"]:
            name = one["parameter"].split(".")[-1]
            self._parameters[_file(one["owner"]), short_def(one["owner"]), name].append(
                one
            )
        self._of_def: dict[tuple[str, str], dict[str, list[Record]]] = defaultdict(dict)
        for (file, function, name), found in self._parameters.items():
            self._of_def[file, function][name] = found
        for one in records["field_froms"]:
            name = one["field"].replace("self.", "")
            self._fields[_file(one["owner"]), _last(one["owner"]), name] = one
        self._filled_by = {
            place_of(one["site"]): place_of(one["read"])
            for one in records["fills"]
            if one["read"] and "line" in span(one["site"])
        }
        self.selects = {
            place_of(one["key"]["site"])
            for one in records["statements"]
            if one["op"] == "select"
        }
        self._endpoints = {
            (_file(one["function"]), one["function"].split("::")[-1]): one["route"]
            for one in records["endpoints"]
        }
        self.sends = sends(records, self.code)
        self._received: dict[tuple[str, str], list[Send]] = defaultdict(list)
        for send in self.sends:
            self._received[_file(send.receiver), _last(send.receiver)].append(send)
        self._values = self._values_said()
        self._stored: Optional[dict[str, list[tuple[Record, str]]]] = None
        self._tested: dict[str, bool] = {}
        self._passed: dict[tuple, Optional[tuple]] = {}
        self._begin("task")

    def _begin(self, entity: str) -> None:
        self.entity = ENTITIES[entity]
        self.marks: set[Said] = set()
        self.dropped: dict[str, set[str]] = defaultdict(set)
        #: SELECT -> the columns of it that become the id
        self.columns: dict[str, set[str]] = {}
        #: SELECT -> the lines its rows are put into something at, on the way
        self.put_at: dict[str, set[str]] = defaultdict(set)
        self._new_rows: set[Place] = set()
        self._behind_new_row = False
        self._putting: list[Optional[str]] = []
        self._column = ""
        self._open_boxes: set[tuple] = set()

    def walk(self, starts: Sequence[Place], entity: str) -> tuple[Reached, Reached]:
        """The ways back from *starts*, and those behind the new rows among them."""
        self._begin(entity)
        found = self._run(starts)
        self._behind_new_row = True
        born = sorted(self._new_rows, key=_order)
        return found, self._run(born)

    def _run(self, starts: Sequence[Place]) -> Reached:
        came_from: dict[Place, Optional[Place]] = dict.fromkeys(starts)
        got = Reached(came_from, {}, {})
        todo = list(came_from)
        while todo and len(came_from) < MOST_PLACES:
            place = todo.pop(0)
            step = self._step(place)
            for end in step.ends:
                got.ends.setdefault(end, place)
            for stop in step.stops:
                got.stops.setdefault(stop, place)
            for new in sorted(step.places, key=_order):
                if new not in came_from:
                    came_from[new] = place
                    todo.append(new)
        if todo:
            got.stops["cap reached", "?:0"] = None
        return got

    def _drop(self, why: str, at: str) -> None:
        self.dropped[why].add(str(at))

    def _values_said(self) -> dict[tuple, dict[tuple, Record]]:
        """The map keeps one change in several copies, some with its value and some without: what any of them says."""
        said: dict[tuple, dict[tuple, Record]] = {}
        for one in _records_in([self.records[k] for k in _FROMS]):
            if "what" in one and "key" in one and "at" in one and one.get("value"):
                values = said.setdefault(_change_key(one), {})
                for v in one["value"]:
                    key = (v["kind"], v["name"], v["line"], v.get("site_line"))
                    values.setdefault(
                        (*key, str(v.get("paths")), str(v.get("steps"))), v
                    )
        return said

    # Conditions, decided by the map's own reading of them

    def _has_tests(self, at: str) -> bool:
        """Whether a test of the def's own parameters stands on the way to a line."""
        if at not in self._tested:
            node, function = self.code.node(at)
            hit = False
            if function is not None:
                args = function.args
                names = {
                    a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)
                }
                names.discard("self")
                hit = any(
                    isinstance(n, ast.Name) and n.id in names
                    for test, _ in pathcond._tests_on(node, function)
                    for n in ast.walk(test)
                )
            self._tested[at] = hit
        return self._tested[at]

    def _never_runs(self, at: str, held: dict[str, object]) -> bool:
        node, function = self.code.node(at)
        return function is not None and pathcond.ruled_out_by(node, function, held)

    def _held(self, source: Record, held: dict[str, object]) -> object:
        """The value of a source where the def's parameters hold *held*."""
        through = source.get("through") or []
        if source.get("steps") or any(
            t["gives"] not in ("copy", "decoded") for t in through
        ):
            return UNKNOWN
        if source["kind"] == "constant":
            try:
                return ast.literal_eval(source["name"])
            except (ValueError, SyntaxError):
                return UNKNOWN
        if source["kind"] == "parameter":
            return held.get(source["name"], UNKNOWN)
        made = source["kind"] == "unknown" and source.get("made_empty")
        if not made or source["name"] not in _EMPTY_BOXES:
            return UNKNOWN
        box = []
        for change in source.get("changes") or []:
            if self._never_runs(change["at"], held):
                continue
            node, function = self.code.node(change["at"])
            if (
                change["what"].split(".")[-1] != "append"
                or function is None
                or not pathcond.runs_by(node, function, held)
            ):
                return UNKNOWN
            put = [self._held(v, held) for v in change["value"]]
            if len(put) != 1 or put[0] is UNKNOWN:
                return UNKNOWN
            box.append(put[0])
        return box

    def _handed(
        self, callee: tuple[str, str], call: str, held: dict[str, object]
    ) -> list[dict[str, object]]:
        """Every way the parameters of *callee* may be held at this call."""
        ways: dict[str, list[object]] = {}
        for name, found in self._of_def.get(callee, {}).items():
            for one in found:
                values = [
                    self._held(s, held)
                    for s in one["sources"]
                    if (s.get("route") or [None])[-1] == call
                ]
                if values and not any(v is UNKNOWN for v in values):
                    ways[name] = [
                        v for i, v in enumerate(values) if v not in values[:i]
                    ]
        many = 1
        for values in ways.values():
            many *= len(values)
        if many > MOST_HELD:
            ways = {p: v for p, v in ways.items() if len(v) == 1}
        return [
            dict(zip(ways, one, strict=True))
            for one in itertools.product(*ways.values())
        ]

    def _may_run(self, chain: tuple) -> bool:
        def go(i: int, held: dict[str, object]) -> bool:
            at = chain[i][1]
            if self._never_runs(at, held):
                return False
            if i == 0:
                return True
            return any(go(i - 1, more) for more in self._handed(chain[i][0], at, held))

        return go(len(chain) - 1, {})

    def _hop(self, chain: tuple, callee: tuple[str, str], call: str) -> Optional[tuple]:
        """The chain after going back through a call of *callee*; None where no run goes that way."""
        whole = (*chain, (callee, call))
        if whole not in self._passed:
            left: Optional[tuple] = None
            if self._may_run(whole):
                left = whole
                while left and not self._has_tests(left[0][1]):
                    left = left[1:]
                left = left[:LONGEST_CHAIN]
            self._passed[whole] = left
        return self._passed[whole]

    def _chain_at(self, at: str) -> tuple:
        return ((None, at),) if self._has_tests(at) else ()

    # The sources of a value

    def _wanted(self, source: Record, part: tuple) -> list[tuple]:
        """The source sits at its paths in the value: the part of it that is still wanted, once for each place that
        may be the wanted one."""
        out: list[tuple] = []
        for path in source.get("paths") or [""]:
            steps = _steps(path) if path != "()" else ()
            rest = part[len(steps) :]
            if (
                all(_may_meet(a, b) for a, b in zip(steps, part, strict=False))
                and rest not in out
            ):
                out.append(rest)
        return out

    def _from_select(
        self, source: Record, at: str, part: tuple, chain: tuple, came: frozenset
    ) -> Place:
        self._note_column(source, at, self._column_of(source, part))
        file, line = at.rsplit(":", 1)
        return Place("select", file, "", line, (), chain, came)

    def _column_of(self, source: Record, part: tuple) -> str:
        return (
            source.get("column") or self._column or "".join(part[:2]) or "(whole row)"
        )

    def _note_column(self, source: Record, at: str, column: str) -> None:
        put = self.put_at[at]
        put.update(q for q in self._putting if q)
        put.update(source.get("at") or [])
        if source.get("site_owner"):
            put.add(f"{_file(source['site_owner'])}:{source['line']}")
        self.columns.setdefault(at, set()).add(column)

    def _follow(
        self,
        sources: Sequence[Record],
        owner: str,
        part: tuple = (),
        chain: tuple = (),
    ) -> _Step:
        """The next places of a value that comes from *sources*."""
        step = _Step()
        wanted = [(s, rest) for s in sources for rest in self._wanted(s, part)]
        if part and sources and all(s["kind"] == "container" for s, _ in wanted):
            step.stops.add(("the part wanted is not said", self._first(sources[0])))
        for source, rest in wanted:
            step.add(self._source(source, rest, owner, chain, sources, part))
        return step

    @staticmethod
    def _first(source: Record) -> str:
        return _where(source)

    def _source(
        self,
        source: Record,
        part: tuple,
        owner: str,
        chain: tuple,
        beside: Sequence[Record],
        asked: tuple,
    ) -> _Step:
        step = _Step()
        here = _where(source)
        for name in (
            "keyed",
            "never_at",
            "row_keys",
            "column_unread",
            "transforms_unknown",
            "reaches_open",
        ):
            if source.get(name):
                self.marks.add((f"{name} not read", here))
        kind, site = source["kind"], source["site_owner"] or owner
        file = _file(site)
        route = source.get("route") or []
        came = frozenset(route + (source.get("via") or []))
        steps = source.get("steps") or []
        attribute = source.get("attr") if kind in ("parameter", "self_field") else ""
        if not steps and attribute:
            steps = ["." + attribute.split(".")[-1]]
        rest = (*steps, *part)
        stop = ""
        if len(rest) > DEEPEST_PART:
            stop = "part too deep"
        elif any(t["gives"] == "computed" for t in source.get("through") or []):
            stop = "the value is computed"
        elif source.get("aggregate"):
            stop = "a value over a group of rows"
        elif kind == "sequence":
            stop = "the id is a new number, made here"
        if stop:
            step.stops.add((stop, here))
            return step
        if kind == "constant":
            self._drop("a constant of the code", here)
            return step
        if kind in ("parameter", "self_field", "rows", "database"):
            self._mark_new_id(source, part)
        if kind == "parameter":
            name = source["name"].split(".")[0].split("[")[0].lstrip("*")
            via = frozenset(source.get("via") or []) or None
            step.places.add(
                Place("param", file, short_def(site), name, rest, chain, via)
            )
            return step
        if kind == "self_field":
            name = source["name"].replace("self.", "").split(".")[0].split("[")[0]
            if name == "self":
                step.stops.add(("the object itself", here))
                return step
            cls = _last(site)
            if (file, cls, name) not in self._fields:
                around = self.code.def_at(f"{file}:{source['line']}").split(".")
                cls = next(
                    (c for c in reversed(around) if (file, c, name) in self._fields),
                    cls,
                )
            step.places.add(Place("field", file, cls, name, rest))
            return step
        if kind == "rows":
            at = f"{file}:{source['site_line'] or source['line']}"
            step.places.add(self._from_select(source, at, rest, chain, came))
            return step
        if kind == "database":
            passed = [c for c in route + (source.get("via") or []) if c in self.selects]
            if passed:
                step.places.add(self._from_select(source, passed[0], rest, chain, came))
                return step
        got = self._held_inside(source, rest, owner, chain, came, step)
        if not got and kind == "call" and rest and rest[0][0] == ".":
            got = self._plugin_field(route, rest, step)
        if not got and kind == "object" and rest and rest[0][0] == ".":
            key = (file, source["name"], rest[0][1:])
            if key in self._fields:
                made = frozenset(source.get("at") or [])
                step.places.add(Place("field", *key, rest[1:], (), made))
                got = True
        if got:
            return step
        if kind == "container" and any(
            s["kind"] != "container" and self._wanted(s, asked) for s in beside
        ):
            self._drop("a box whose content is said beside it", here)
        elif kind == "unknown" and source["name"] in (*_EMPTY_BOXES, "None"):
            if (
                source.get("made_empty")
                and not source.get("changes")
                or source.get("iterated")
            ):
                self._drop("an empty box, nothing put in", here)
            else:
                step.stops.add(("empty box, later filling not followed", here))
        else:
            step.stops.add(
                ("object made here" if kind == "object" else f"kind {kind}", here)
            )
        return step

    def _mark_new_id(self, source: Record, part: tuple) -> None:
        """The id is put in anew on its way here.  Following that spreads over the whole job builder, so it is only
        said."""
        steps = source.get("steps") or ["["]
        for change in source.get("changes") or []:
            key = _step_of(change["key"])
            if (
                change["kind"] == "store"
                and key in _ID_STEPS
                and part in ((), (key,))
                and not steps[-1].startswith(".")
            ):
                self.marks.add(("the id is put in anew on the way", change["at"]))

    def _held_inside(
        self,
        source: Record,
        rest: tuple,
        owner: str,
        chain: tuple,
        came: frozenset,
        step: _Step,
    ) -> bool:
        """What the thing the source is holds, or had put in.  Says whether it was followed or stopped."""
        got = False
        calls = (source.get("route") or []) + (source.get("via") or [])

        def inside(values: Iterable[Record], part: tuple, at: Optional[str]) -> None:
            """Its own calls, and the calls the thing itself came back through."""
            self._putting.append(at)
            more = [{**v, "via": (v.get("via") or []) + calls} for v in values]
            step.add(self._follow(more, owner, part, chain))
            self._putting.pop()

        if source.get("elements"):
            got = True
            part = rest[1:] if rest and rest[0][0] == "." else rest
            inside(source["elements"], part, None)
        for change in source.get("changes") or []:
            if change["kind"] == "row":
                got = True
                self._row_put(source, change, rest, chain, came, step, inside)
                continue
            got |= self._change(source, change, rest, step, inside)
        return got

    def _row_put(
        self,
        source: Record,
        change: Record,
        rest: tuple,
        chain: tuple,
        came: frozenset,
        step: _Step,
        inside: Any,
    ) -> None:
        """A row's columns put into an object."""
        named = next(
            (f"{source['name']}{q}" for q in reversed(rest) if q[0] == "."), ""
        )
        if change["value"]:
            before = self._column
            self._column = named or before
            inside(change["value"], (), change["at"])
            self._column = before
        elif change["at"] in self._filled_by:
            at = self._filled_by[change["at"]]
            column = named or self._column or "".join(rest[:2]) or "(whole row)"
            self._note_column(source, at, column)
            file, line = at.rsplit(":", 1)
            step.places.add(Place("select", file, "", line, (), chain, came))
        else:
            step.stops.add(("row fill, SELECT not named", change["at"]))

    def _change(
        self, source: Record, change: Record, rest: tuple, step: _Step, inside: Any
    ) -> bool:
        at, kind, key = change["at"], change["kind"], change["key"]
        what = change["what"].split(".")[-1]
        said = _change_key(change)
        values = change["value"] or list(self._values.get(said, {}).values())
        if source["kind"] == "object" and not rest:
            if kind == "store" and "." + key.lstrip(".") not in _ID_STEPS:
                self._drop("another field than the id, the whole row wanted", at)
                return False
            if kind == "inner":
                self._drop("put inside a field, the whole row wanted", at)
                return False
        name = _step_of(key)
        if rest and not _may_meet(name, rest[0]):
            self._drop("another key than the wanted", at)
            return False
        if rest and rest[0][0] == "." and name[0] == "[" and what != "pack":
            step.stops.add(("a field set by a computed name", at))
            return True
        if kind == "delete":
            self._drop("takes out", at)
            return False
        text, stops = change.get("value_text"), change.get("value_stops")
        if not values and not text and not stops:
            if kind == "method" and what in _FILLS:
                step.stops.add(("changed here, no value said in any copy", at))
            elif kind == "method" and what in ("sort", "reverse"):
                self._drop(f"a change by {what}: the order only", at)
            elif kind == "method":
                self.marks.add((f"changed by {what}, no value said", at))
            elif kind == "escaped":
                self.marks.add(("handed out, may be changed there", at))
            else:
                self.marks.add(("changed inside, no value said", at))
            return False
        if values:
            if said in self._open_boxes:
                self._drop("the box holds itself", at)
                return True
            self._open_boxes.add(said)
            whole = what in ("extend", "update")
            inside(values, rest if whole else rest[1:], at)
            self._open_boxes.discard(said)
        elif stops:
            step.stops.add(("put in, value not followed", at))
        elif text not in (*_EMPTY_BOXES, "None"):
            step.stops.add(("put in, value not said", at))
        else:
            self._drop("an empty box put in", at)
        return True

    def _plugin_field(self, route: Sequence[str], rest: tuple, step: _Step) -> bool:
        """An object whose class the site's table chooses: the field of each class, as the def that holds the object
        sets it."""
        if not route:
            return False
        file, line = route[-1].rsplit(":", 1)
        files = {c.rsplit(":", 1)[0] for c in route}
        configs = {
            one["config"]
            for one in self.records["plugin_factories"]
            if _file(one["factory"]) in files
        }
        around = self.code.def_at(route[-1])
        hit = False
        plugins = {
            one["plugin"]
            for one in self.records["plugin_choices"]
            if one["config"] in configs
        }
        for plugin in sorted(plugins):
            record = self._fields.get((*plugin.split("::"), rest[0][1:]))
            for binding in record["bindings"] if record else ():
                setter = _last(binding["owner"])
                calls = frozenset(
                    f"{file}:{i}"
                    for i, nodes in self.code.lines(file).items()
                    if any(
                        isinstance(n, ast.Call)
                        and isinstance(n.func, ast.Attribute)
                        and n.func.attr == setter
                        for n in nodes
                    )
                    and self.code.def_at(f"{file}:{i}") == around
                )
                if not calls and setter != "__init__":
                    self.marks.add(
                        (
                            "set by a method the holder of the object does not call "
                            "itself",
                            binding["at"],
                        )
                    )
                    continue
                hit = True
                more = self._follow(binding["sources"], binding["owner"], rest[1:])
                step.stops |= more.stops
                step.places |= {
                    p._replace(via=calls) if p.kind == "param" and calls else p
                    for p in more.places
                }
        return hit

    # One step back

    def _step(self, place: Place) -> _Step:
        step: _Step = getattr(self, f"_from_{place.kind}_place")(place)
        return step

    def _names_id(self, term: str) -> bool:
        return bool(_ID_EQUALS[self.entity.name].search(term))

    def _from_write_place(self, place: Place) -> _Step:
        step = _Step()
        here, chain = place.at, self._chain_at(place.at)
        keys = self._keys.get(here, [])
        objects = [w for w in self._writes.get(here, []) if w["role"] == "object"]
        new = sorted({k["statement"] for k in keys if k["new_row"]})
        if new and not any(
            self._names_id(k["term"]) and not k["new_row"] for k in keys
        ):
            step.ends.add(("new row", f"{place.file.split('/')[-1]}:{new[0]}"))
            self._new_rows.add(place)
            if not self._behind_new_row:
                return step
        by_id = [
            k
            for k in keys
            if self._names_id(k["term"]) and (self._behind_new_row or not k["new_row"])
        ]
        own = any(s["name"] == "self" for w in objects for s in w["sources"])
        for one in objects:
            self._note(one["stops"], step)
            sources = [s for s in one["sources"] if s["name"] != "self"]
            step.add(self._follow(sources, one["owner"], (), chain))
        if (
            not objects
            or own
            or any(why == "object made here" for why, _ in step.stops)
        ):
            before = set(step.places)
            for source, owner in self._stores(here) if own or not objects else ():
                step.add(self._follow([source], owner))
            for one in by_id:
                step.add(self._follow(one["sources"], one["owner"], (), chain))
            if step.places - before:
                step.stops = {s for s in step.stops if s[0] != "object made here"}
        if not objects and not by_id and not step.places:
            step.stops.add(("no record of this write", here))
        return step

    def _from_param_place(self, place: Place) -> _Step:
        step = _Step()
        file, function, name, part = place.file, place.owner, place.name, place.part
        found = self._parameters.get((file, function, name), [])
        endpoint = self._endpoints.get((file, function))
        if endpoint:
            step.ends.add(("API", endpoint))
        some = self._from_message(place, step)

        def call_of(source: Record) -> Optional[str]:
            route: list[str] = source.get("route") or []
            return route[-1] if route else None

        via = place.via or frozenset()
        known = any(call_of(s) in via for one in found for s in one["sources"])
        for one in found:
            by_call: dict[Optional[str], list[Record]] = defaultdict(list)
            for source in one["sources"]:
                by_call[call_of(source)].append(source)
            for call, sources in by_call.items():
                if known and call not in via:
                    continue
                if part and not any(self._wanted(s, part) for s in sources):
                    step.stops.add(
                        (
                            "the part wanted is not said",
                            call or f"{file}:{one['line']}",
                        )
                    )
            for source in one["sources"]:
                some = True
                call = call_of(source)
                if known and call not in via:
                    self._drop(
                        "another caller than the one come back through",
                        call or f"{file}:{one['line']}",
                    )
                    continue
                chain: Optional[tuple] = place.chain
                if call:
                    chain = self._hop(place.chain, (file, function), call)
                if chain is None:
                    self._drop("no run comes this way", f"{function}({name}) {call}")
                    continue
                step.add(self._from_caller(source, one["owner"], call, chain, place))
            if not known:
                self._note(one["stops"], step)
        if not some and not endpoint:
            why = "no caller found" if found else "no parameter record"
            step.stops.add((why, f"{file}::{function}({name})"))
        return step

    def _from_caller(
        self,
        source: Record,
        owner: str,
        call: Optional[str],
        chain: tuple,
        place: Place,
    ) -> _Step:
        got = self._follow([source], owner, place.part, chain)
        if call and any(why == "object made here" for why, _ in got.stops):
            caller = (call.rsplit(":", 1)[0], self.code.def_at(call).split(".")[-1])
            if caller in self._endpoints:  # made of what the request brought
                got.ends.add(("API", self._endpoints[caller]))
                got.stops = {s for s in got.stops if s[0] != "object made here"}
        if place.via:
            got.places = {
                (
                    p._replace(via=(p.via or frozenset()) | place.via)
                    if p.kind == "param"
                    else p
                )
                for p in got.places
            }
        return got

    def _from_message(self, place: Place, step: _Step) -> bool:
        """A receiver of panda's own messages: who sends it, and the id that is sent."""
        some = False
        for send in self._received.get((place.file, place.owner), ()):
            if any(
                k[:1] == "["
                and k.strip("[").startswith(("'", '"'))
                and k.strip("[]'\"") not in send.keys_read
                for k in place.part
            ):
                self._drop("another key of the message than the id", send.at)
                continue
            some = True
            sender = f"{send.sender}:{send.line}"
            step.ends.add(("message", f"{send.type} from {sender}"))
            taker = self._id_taker(send)
            if taker:
                step.places.add(
                    Place(
                        "param",
                        *taker,
                        (),
                        self._chain_at(send.at),
                        frozenset({send.at}),
                    )
                )
            else:
                step.stops.add(("the id sent by a message is not followed", send.at))
        return some

    def _id_taker(self, send: Send) -> Optional[tuple[str, str, str]]:
        """The def and parameter that takes the id at the sender's call, by the place of the argument in it."""
        wanted = set(send.sent.values())
        for call in self.code.calls_over(send.at):
            at = [i for i, a in enumerate(call.args) if ast.unparse(a) in wanted]
            if not at:
                continue
            name = called_name(call)
            for (file, function, parameter), found in sorted(self._parameters.items()):
                if function != name or not any(
                    (s.get("route") or [""])[-1] == send.at
                    for one in found
                    for s in one["sources"]
                ):
                    continue
                for node in ast.walk(self.code.tree(file)):
                    if isinstance(node, ast.FunctionDef) and node.name == function:
                        names = [a.arg for a in node.args.args]
                        names = names[1:] if names[:1] == ["self"] else names
                        if names[at[0] : at[0] + 1] == [parameter]:
                            return file, function, parameter
        return None

    def _from_field_place(self, place: Place) -> _Step:
        step = _Step()
        record = self._fields.get((place.file, place.owner, place.name))
        part, made = place.part, place.via
        if record is None:
            step.stops.add(
                ("no field record", f"{place.file}::{place.owner}.{place.name}")
            )
            return step
        for one in record["bindings"]:
            sources = one["sources"]
            if (
                made
                and not one["owner"].endswith("__init__")
                and any(s["kind"] == "parameter" for s in sources)
            ):
                step.stops.add(
                    (
                        "a field set by another method, for which object not said",
                        one["at"],
                    )
                )
                sources = [s for s in sources if s["kind"] != "parameter"]
            step.add(self._follow(sources, one["owner"], part))
        if made:
            step.places = {self._made_at(p, place) for p in step.places}
        for change in record["changes"]:
            at, name = change["at"], _step_of(change["key"])
            if part and not _may_meet(name, part[0]):
                self._drop("another key than the wanted", at)
            elif part and part[0][0] == "." and name[0] == "[":
                step.stops.add(("a field set by a computed name", at))
            elif change["value"]:
                step.add(self._follow(change["value"], record["owner"], part[1:]))
            elif change["value_stops"]:
                step.stops.add(("put in a field's box, value not followed", at))
            elif change["kind"] != "delete" and change.get("value_text") not in (
                *_EMPTY_BOXES,
                "",
                "None",
                None,
            ):
                step.stops.add(("put in a field's box, value not said", at))
            else:
                self._drop("takes out, or an empty box put in", at)
        self._note(record["stops"], step, place.name)
        return step

    @staticmethod
    def _made_at(place: Place, of: Place) -> Place:
        """The way knows which object it is by where that was made: so do the places it goes on to."""
        if place.kind == "param":
            return place._replace(via=(place.via or frozenset()) | (of.via or set()))
        if place.kind == "field" and place.owner == of.owner:
            return place._replace(via=of.via)
        return place

    def _from_select_place(self, place: Place) -> _Step:
        step = _Step()
        here = place.at
        keys = self._keys.get(here, [])
        for one in keys:
            if one["some_rows"] and self._names_id(one["term"]):
                self.marks.add(("only some rows need meet the id", here))
        by_id = id_terms(keys, self.entity.name)
        if not by_id:
            step.ends.add(("select", here))
            return step
        step.ends.add(("by id", here))
        chain = self._chain_at(here)
        for one in by_id:
            sources = [s for s in one["sources"] if not self._not_this_way(place, s)]
            got = self._follow(sources, one["owner"], (), chain)
            step.stops |= got.stops
            step.places |= {
                p._replace(via=place.via or None) if p.kind == "param" else p
                for p in got.places
            }
            for name in ("routes_open", "unread", "deferred", "keyed", "only_where"):
                if one[name]:
                    self.marks.add((f"{name} not read", here))
        return step

    def _called(self, at: str) -> set[str]:
        return {called_name(c) for c in self.code.calls(at)}

    def _not_this_way(self, place: Place, source: Record) -> bool:
        """The id came through another call of a def this way passed, or through a call that this way's conditions
        rule out."""
        via = source.get("via")
        if source["kind"] == "parameter" or not via:
            return False
        came = place.via or frozenset()
        for mine in came - set(via):
            if any(self._called(mine) & self._called(v) for v in set(via) - came):
                self._drop("the id came through another call of a def passed", via[0])
                return True
        chains = (place.chain, ((None, place.at),))
        return any(self._no_run(c, list(via)) for c in chains if c)

    def _no_run(self, chain: tuple, left: list[str]) -> bool:
        while chain and left:
            file = chain[-1][1].rsplit(":", 1)[0]
            name = short_def("::" + self.code.def_at(chain[-1][1]))
            call = next(
                (v for v in left if name.split(".")[0] in self._called(v)), None
            )
            if call is None:
                return False
            left.remove(call)
            more = self._hop(chain, (file, name), call)
            if more is None:
                self._drop("no run comes this way", f"{name}(id) {call}")
                return True
            chain = more
        return False

    def _stores(self, at: str) -> list[tuple[Record, str]]:
        """The things something is stored into at a line, from every record that tells of the store."""
        if self._stored is None:
            self._stored = defaultdict(list)
            tops = [
                (one["sources"], one["owner"])
                for k in ("write_froms", "parameter_froms", "key_froms")
                for one in self.records[k]
            ]
            tops += [
                (b["sources"], b["owner"])
                for one in self.records["field_froms"]
                for b in one["bindings"]
            ]
            seen: set[int] = set()
            for sources, owner in tops:
                for one in _records_in(sources):
                    if id(one) in seen or "site_owner" not in one or "kind" not in one:
                        continue
                    seen.add(id(one))
                    for change in one.get("changes") or []:
                        if change["kind"] == "store":
                            whole = {**one, "steps": []}
                            self._stored[change["at"]].append((whole, owner))
        return self._stored.get(at, [])

    def _note(self, stops: Iterable[Record], step: _Step, name: str = "") -> None:
        """The map's own stops: a way that ends there is a stop, a list that may lack one is a mark."""
        for one in stops:
            at, kind = (one["at"] or [one["name"] or name])[0], one["kind"]
            if kind in ("cycle", "unread_binding", "handed_spread"):
                step.stops.add((f"stop {kind}", at))
            elif kind in ("raises", "ruled_out"):
                self._drop("the map says the way ends in a raise, or never runs", at)
            elif kind != "no_caller":
                self.marks.add((f"may lack a way, the map says: {kind}", at))


_ID_EQUALS = {
    name: re.compile(rf"(?i)(?:^|[.\s(])({one.id_terms})\s*=\s*(:|criteria|\w)")
    for name, one in ENTITIES.items()
}
_ID_STEPS = tuple("." + one.id for one in ENTITIES.values())


def id_terms(keys: Iterable[Record], entity: str) -> list[Record]:
    """The conditions that fix the row by the entity's id."""
    return [
        k
        for k in keys
        if _ID_EQUALS[entity].search(k["term"])
        and "IN" not in k["term"]
        and not k["some_rows"]
    ]


def _order(place: Place) -> tuple:
    return (*place[:4], str(place.part), str(place.chain), sorted(place.via or ()))
