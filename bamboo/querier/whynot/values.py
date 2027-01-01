"""What each caller of a SELECT hands over, by the map's own records of the SELECT's conditions (``read_sites``).

One reading of the map's value records; no SELECT, table, status or bind is named here.  A bind is given values only
where every value recorded for it, in this caller's conditions, is said.
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Optional

from .statement import Clock

Record = Mapping[str, Any]

CLOCKS = frozenset(
    {"naive_utcnow", "CURRENT_DATE", "SYSDATE", "SYS_EXTRACT_UTC(SYSTIMESTAMP)"}
)
#: How the map ends the name of a placeholder that stands for a list.
LIST = "__in"


class Values(NamedTuple):
    """The values a bind may hold; a list is one value.  *why* says what is not known, and then there are none."""

    held: tuple[Any, ...]
    why: str = ""


@dataclass
class Caller:
    binds: dict[str, Values] = field(default_factory=dict)
    #: parameter of the SELECT's def -> the constant handed over
    parameters: dict[str, Any] = field(default_factory=dict)
    tables: list[str] = field(default_factory=list)


@dataclass
class Read:
    """What the map says of one SELECT: by caller (its chain as the map spells it), and over all."""

    callers: dict[str, Caller]
    tables: list[str]


def place_of(read_site: Record) -> Optional[str]:
    """``path.py:line`` of a SELECT; None for a read the map gives no line."""
    name, _, line = read_site["name"].rpartition("@")
    return f"{read_site['owner'].split('::')[0]}:{line}" if name else None


def spelled(chain: Iterable[str]) -> str:
    return " < ".join(chain)


def _leaves(tree: Any) -> Iterable[Record]:
    if isinstance(tree, list):
        for one in tree:
            yield from _leaves(one)
    elif isinstance(tree, dict):
        if tree.get("values"):
            yield tree
        for one in tree.values():
            if isinstance(one, (list, dict)):
                yield from _leaves(one)


def _bind_values(leaf: Record) -> Iterable[tuple[str, Record]]:
    for one in leaf["values"]:
        if (
            isinstance(one, dict)
            and one.get("kind") == "bind"
            and one["text"].startswith(":")
        ):
            yield one["text"][1:].lower(), one


def _constant(text: Any) -> Any:
    if isinstance(text, str) and re.fullmatch(r"-?(0|[1-9]\d*)", text):
        return int(text)
    return text


def literal(text: Any) -> Any:
    """The constant a record holds as the code writes it; the text itself where it is no literal."""
    if not isinstance(text, str):
        return text
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def _value(said: Record, parameters: Mapping[str, Any]) -> tuple[bool, Any]:
    """Whether the map says the value, and the value or the reason."""
    if said["constant"] not in ("", None):
        return True, _constant(said["constant"])
    needs = said["needs"]
    if said["base"] in CLOCKS:
        if said["offset_seconds"] is not None and not needs:
            return True, Clock(said["offset_seconds"])
        if said["scale_seconds"] is not None and len(needs) == 1:
            handed = parameters.get(needs[0].split(".")[-1])
            try:
                if handed is None:
                    raise TypeError
                return True, Clock(said["scale_seconds"] * float(handed))
            except (TypeError, ValueError):
                pass
    why = said["said"] or ("needs " + ", ".join(needs) if needs else "")
    return False, why or "the map holds no value"


def _spread(trees: Any) -> dict[str, set[str]]:
    """list placeholder -> what the map records in it"""
    out: dict[str, set[str]] = defaultdict(set)
    for leaf in _leaves(trees):
        for bind, one in _bind_values(leaf):
            if bind.endswith(LIST):
                out[bind].add(str(one["constant"]) or "?")
    return out


def _may_hold(kind: str, name: str, items: Collection[str]) -> bool:
    """Whether a list handed over may be the one of *items*.  One written out whole with none of them is not."""
    if kind != "container" or any(repr(i) in name or f'"{i}"' in name for i in items):
        return True
    return bool(
        re.search(r"[A-Za-z_]", re.sub(r"'[^']*'|\"[^\"]*\"|\bNone\b", "", name))
    )


def _own_lists(
    site: Record, handed: Sequence[tuple[str, str, str]], one_list: Collection[str]
) -> set[str]:
    """The placeholders whose list the def makes itself, the same for every caller.  The map writes one list of four
    and four calls with a list of one alike: any other list is read as "one of these".
    """
    calls = [q for q in site["call_readings"] if not q["not_run"]]
    out = set()
    for bind, items in _spread(site["condition_trees"]).items():
        if len(items) > 1 and bind not in one_list:
            continue
        everywhere = all(
            _spread(q["condition_trees"]).get(bind, items) == items for q in calls
        )
        if everywhere and any(
            q["chain"]
            and not any(
                at == q["chain"][0] and _may_hold(kind, name, items)
                for at, kind, name in handed
            )
            for q in calls
        ):
            out.add(bind)
    return out


def _binds(
    trees: Any,
    parameters: Mapping[str, Any],
    refused: Sequence[str],
    own: Collection[str],
) -> dict[str, Values]:
    held: dict[str, list[Any]] = defaultdict(list)
    not_said: dict[str, set[str]] = defaultdict(set)
    for leaf in _leaves(trees):
        by: dict[str, list[tuple[bool, Any]]] = defaultdict(list)
        for bind, one in _bind_values(leaf):
            by[bind].append(_value(one, parameters))
        subject = (leaf.get("subject") or "").split(".")[-1]
        for bind, values in by.items():
            not_said[bind] |= {why for said, why in values if not said}
            for text in refused:  # the map itself did not wholly read the condition
                if re.search(rf":{re.escape(bind)}\b", text, re.I) or (
                    subject and re.search(rf"\b{re.escape(subject)}\b", text, re.I)
                ):
                    not_said[bind].add(f"not wholly read: {text}")
            items = [v for said, v in values if said]
            if bind.endswith(LIST):
                whole = len(items) == 1 or bind in own
                items = [items] if whole else [[i] for i in items]
            held[bind] += [i for i in items if i not in held[bind]]
    return {
        bind: (
            Values((), "; ".join(sorted(not_said[bind])))
            if not_said[bind]
            else Values(tuple(held[bind]))
        )
        for bind in held
    }


def read(records: Record, one_list: Mapping[str, Collection[str]]) -> dict[str, Read]:
    """SELECT -> what the map says of it.

    one_list: SELECT -> the list placeholders that the code is seen to fill with one list
    """
    handed: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for one in records["parameter_froms"]:
        for source in one["sources"]:
            if source["kind"] in ("container", "global", "sequence", "attribute"):
                call = source["route"][-1] if source["route"] else ""
                handed[one["owner"]].append((call, source["kind"], source["name"]))
    out: dict[str, Read] = {}
    for site in records["read_sites"]:
        end = place_of(site)
        if end is None:
            continue
        got = out.setdefault(end, Read({}, []))
        got.tables = got.tables or list(site["tables"])
        own = _own_lists(site, handed.get(site["owner"], ()), one_list.get(end, ()))
        for call in site["call_readings"]:
            if call["not_run"]:
                continue
            trees = call["condition_trees"] or (
                site["condition_trees"] if call["as_statement"] else []
            )
            parameters = {k: literal(v) for k, v in call["constants"].items()}
            got.callers[spelled(call["chain"])] = Caller(
                _binds(trees, parameters, site["unresolved"], own),
                parameters,
                list(call["tables"] or site["tables"]),
            )
    return out
