"""The querier's output contract: ``result.json`` version 5's canonical form, its ids and its display.

The rules are the sibling spec's (handoff/auditor/spec-output-contract.md, revision 0.10; the querier's design B.13).
This is the one querier module a harness script may import (the contract's section 5): it imports the standard
library and the map's key modules (core's and sql's) and core's expr only, never another querier module, so a
harness script that imports it loads no part.  The ids live here, not in ANSWER, because the harness makes the same
ids from the same forms (the contract's section 4); the id rule does not change within a revision of the contract.

``out.txt`` is made from ``result.json`` alone, by :func:`out_lines`; the words live only here.  A key is shown by the
map's ``display(key, "short")``, core's or sql's; its kind is told by its fields, which are distinct for every kind of
key (no field -> kind table: the schema checks which kinds a field may hold).  The limit: any object with a key's exact
field set shows as that key -- a value that is ``{"name": ...}`` shows as a TableKey.  An Expr shows as its source, the
map's ``render``: a node with its span is the full form (WriteValue's value), read by core's ``from_json``; a node with
none is an AtomKey, read by ``atom_key_from_json`` (R417, R461).  A form the reader refuses shows as JSON.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Optional, Sequence

from bamboo.codemap.core import expr as core_expr
from bamboo.codemap.core import keys as core_keys
from bamboo.codemap.sql import keys as sql_keys

#: The contract revision this module writes and reads (``result.json``'s ``contract``).
CONTRACT = "0.9"
#: ``result.json``'s ``version``.
VERSION = 5
#: The case's own question's id (the contract's section 1); a hop's is :func:`question_id`.
CASE_QUESTION = "q0"


class ContractMismatch(ValueError):
    """A ``result.json`` written under another contract revision: it is not displayed (the contract's section 5)."""


# --- the canonical form and the ids (the contract's sections 1, 2 and 4) --------------------------------------------


def canonical(value: Any) -> str:
    """*value* as the contract writes it to hash: sorted keys, ``,`` and ``:`` separators, ASCII (section 4)."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _digest(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()


def question_id(question: Mapping[str, Any]) -> str:
    """A hop's question id: blake2b-128 hex of its Question's canonical form (section 1, C8)."""
    return _digest(canonical(question))


def ask_id(ask: Mapping[str, Any]) -> str:
    """An ask line's id: blake2b-128 hex of the ``ask`` or ``rows`` object's canonical form (section 4)."""
    return _digest(canonical(ask))


def step_ids(steps: Sequence[Mapping[str, Any]]) -> list[str]:
    """The ids of *steps*, in their order: the first 16 hex chars of blake2b-128 over the canonical form of
    ``{question, claim, about}``; among steps with the same id, ordered by their canonical ``evidence``, the second
    gets ``-2``, the third ``-3`` (section 2, C5), so the ids do not hang on the order the steps were made in.  Steps
    equal in their evidence too keep the order they were made in: the one corner where the ids hang on it.  DRIVER
    does not emit such duplicates (it merges them, R419), so the corner is not met in a run."""
    base = [_digest(canonical({k: step[k] for k in ("question", "claim", "about")}))[:16] for step in steps]
    ids = list(base)
    groups: dict[str, list[int]] = {}
    for at, one in enumerate(base):
        groups.setdefault(one, []).append(at)
    for one, ats in groups.items():
        ordered = sorted(ats, key=lambda at: (canonical(steps[at].get("evidence")), at))
        for n, at in enumerate(ordered[1:], 2):
            ids[at] = f"{one}-{n}"
    return ids


def check_contract(result: Mapping[str, Any]) -> None:
    """Raise :class:`ContractMismatch` unless *result* is version 5 under this module's contract revision."""
    if result.get("version") != VERSION or result.get("contract") != CONTRACT:
        raise ContractMismatch(
            f"result.json version {result.get('version')!r}, contract {result.get('contract')!r}; "
            f"this module reads version {VERSION}, contract {CONTRACT}"
        )


# --- display (the contract's section 5) -----------------------------------------------------------------------------

#: A key's fields, by kind: the map's JSON forms (core ``to_json``, sql ``to_json``).  No two kinds share a field set.
_CORE_KINDS: dict[frozenset[str], core_keys.KindName] = {
    frozenset({"system", "distribution"}): "Corpus",
    frozenset({"corpus", "path"}): "Module",
    frozenset({"module", "line", "col", "end_line", "end_col"}): "Span",
    frozenset({"module", "qualname", "ordinal"}): "DefKey",
    frozenset({"module_body"}): "ModuleBody",
    frozenset({"class_body"}): "ClassBody",
    frozenset({"span", "kind"}): "SiteKey",
    frozenset({"stmt", "part", "index"}): "ArmKey",
    frozenset({"stmt", "name"}): "Binding",
    frozenset({"stmt", "kind"}): "Exit",
    frozenset({"def", "kind"}): "Exit",
    frozenset({"fqname"}): "OutsideType",
    frozenset({"owner", "name"}): "AttributeKey",
    frozenset({"corpus", "path", "line"}): "FileLine",
}
_SQL_KINDS: dict[frozenset[str], sql_keys.SqlKindName] = {
    frozenset({"name"}): "TableKey",
    frozenset({"table", "column"}): "ColumnKey",
    frozenset({"site", "text"}): "StatementKey",
    frozenset({"statement", "index"}): "TableUse",
    frozenset({"statement", "path"}): "CondKey",
}


def key_text(value: Any) -> Optional[str]:
    """*value*'s ``display(key, "short")`` where it is a key of the map (core or sql), told by its fields; None for
    anything else."""
    if not isinstance(value, dict):
        return None
    fields = frozenset(value)
    try:
        if fields in _CORE_KINDS:
            return core_keys.display(core_keys.from_json(value, _CORE_KINDS[fields]), "short")
        if fields in _SQL_KINDS:
            return sql_keys.display(sql_keys.from_json(value, _SQL_KINDS[fields]), "short")
    except core_keys.KeyFormError:
        return None
    return None


def expr_text(value: Any) -> Optional[str]:
    """*value*'s source where it is an Expr node: the full form (with its span) or an AtomKey (no span); None for
    anything else, and for a form the map's reader refuses."""
    if not isinstance(value, dict) or "node" not in value:
        return None
    try:
        read = core_expr.from_json(value) if "span" in value else core_expr.atom_key_from_json(value)
    except core_expr.ExprFormError:
        return None
    return core_expr.render(read)


def value_text(value: Any) -> str:
    """*value* for a person: a key by its display, an Expr by its source, a Bound as ``lo..hi`` (one time when equal),
    a Window as ``from->to`` (``open`` while not closed), a list and an object by their parts, anything else as
    JSON."""
    key = key_text(value)
    if key is not None:
        return key
    source = expr_text(value)
    if source is not None:
        return source
    if isinstance(value, dict):
        if set(value) == {"lo", "hi"}:
            return str(value["lo"]) if value["lo"] == value["hi"] else f"{value['lo']}..{value['hi']}"
        if set(value) == {"from", "to"}:
            return f"{value_text(value['from'])}->{'open' if value['to'] is None else value_text(value['to'])}"
        return "{" + ", ".join(f"{k}={value_text(v)}" for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(value_text(v) for v in value) + "]"
    return json.dumps(value)


def code_text(code: Mapping[str, Any]) -> str:
    """A Code: ``PART/form``, with its reason in brackets where it has one (section 2; appendix A)."""
    return f"{code['part']}/{code['form']}" + (f" ({code['reason']})" if code.get("reason") else "")


def step_text(step: Mapping[str, Any]) -> str:
    """One step: its id, question, claim and mark, its ``about`` field by field, and the stop it waits on."""
    about = " ".join(f"{k}={value_text(v)}" for k, v in step["about"].items())
    line = f"{step['id']} [{step['question']}] {step['claim']} ({step['mark']}) {about}".rstrip()
    if step.get("unknown"):
        line += f" -- waits: {code_text(step['unknown']['stop'])}"
    return line


def chain(result: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The outcome's step and every step it rests on, at any depth, in ``steps``' order."""
    by_id = {step["id"]: step for step in result["steps"]}
    seen: set[str] = set()
    todo = [result["outcome"]["step"]]
    while todo:
        one = todo.pop()
        if one in seen or one not in by_id:
            continue
        seen.add(one)
        todo.extend(by_id[one].get("rests_on", []))
    return [step for step in result["steps"] if step["id"] in seen]


def out_lines(result: Mapping[str, Any]) -> list[str]:
    """``out.txt``: made from *result* alone (section 0.2).  Refuses a result of another revision (section 5)."""
    check_contract(result)
    q = result["question"]
    outcome = result["outcome"]
    lines = [f"question {q['kind']} {q['subject']} {q['key']} observed {q['observed']}"]
    lines += [f"hop {hop['id']} {value_text(hop['question'])}" for hop in result.get("hops", [])]
    lines += [step_text(step) for step in result["steps"]]
    lines.append(f"{outcome['kind'].upper()} {code_text(outcome['code'])} at {outcome['step']}")
    lines += [f"  {step_text(step)}" for step in chain(result)]
    for one in result.get("possibilities", []):
        lines.append(f"one of: {', '.join(one['steps'])} decided by {', '.join(one['decided_by']) or '-'}")
    lines += [f"next {value_text(one['question'])} from {one['from']['step']}" for one in result.get("next", [])]
    return lines
