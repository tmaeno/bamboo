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
from typing import Any, Collection, Mapping, Optional, Sequence

from bamboo.codemap.core import expr as core_expr
from bamboo.codemap.core import keys as core_keys
from bamboo.codemap.sql import keys as sql_keys

#: The contract revision this module writes and reads (``result.json``'s ``contract``): the revision that last moved
#: result.json's form or a reading rule (R1417) -- v0.10.22, by which a SELECT of ``why_not`` says which other
#: statuses its rows may go on to (``leads_to``, ``may_set``).  By v0.10.21 a stuck question may say where the row should
#: have gone (``to``), and is answered in ``why_not``; v0.10.20 is kept free.  v0.10.19 listed job-status-recording-on.
#: v0.10.18 listed failed-statement-changes-nothing; v0.10.17 listed log-lines-in-order, and reads a stated fact from
#: the later of the listed start and the one its answers name for the pin; v0.10.16 listed the first four assumptions of
#: assumed.TEXTS, the two on the log files from a start on; v0.10.15 listed three closing rules as assumed:
#: outside-returns-outside, runner-runs-only-sql and driver-talks-only-to-db.  By v0.10.14 a claim read off a followed
#: history stands only where the map names no write whose history row may be missing or false
#: (status-log-records-commits, its text narrowed); v0.10.13 listed history-rows-written-by-corpus; v0.10.12 listed
#: filled-part-stays-in-place; v0.10.11 listed status-log-records-commits and gave the archive facts a start; v0.10.10
#: added the stops of a claim withheld (writers-open, premise-not-held, premise-not-listed) with their causes, and
#: listed three more assumed keys and four stated facts; v0.10.9 named a row by its family's tables and its attributes'
#: values (RowRef and a reading's row), and added INTAKE's value-not-held, one assumed key and two facts; v0.10.8 listed
#: five assumed keys; v0.10.6 added Step.premises' stated-fact item (T3 (a)).  A text-only revision does not move it.  A
#: result of an earlier value ("0.9", "0.10.6", "0.10.8" .. "0.10.19") is that revision's form and reading, read by that
#: revision's reader and its frozen schema, not this one; v0.10.1 .. v0.10.5 take no value, since no rebuilt result was
#: written under them (R1412; v0.10.8's contract line: the reader picks the schema and rules by this value).
CONTRACT = "0.10.22"
#: ``result.json``'s ``version``.
VERSION = 5
#: The case's own question's id (the contract's section 1); a hop's is :func:`question_id`.
CASE_QUESTION = "q0"


class ContractMismatch(ValueError):
    """A ``result.json`` written under another contract revision: it is not displayed (the contract's section 5)."""


class UnknownCause(ValueError):
    """A cause of writers-open outside the closed list (v0.10.10 (6)): a contract error.  Its question's run writes no
    ``result.json``, and nothing is folded into another name."""


class CausesMismatch(ValueError):
    """A stop's causes that break v0.10.10 (3)'s order or are not the stop's own: a contract error, not a reading."""


class StatedFactMismatch(ValueError):
    """A stated-fact item that breaks v0.10.6's consistency rule (T3 (a); the querier's and the harness's form
    7d908200, rule 3): a contract error, not a reading."""


#: the stops of a claim withheld (v0.10.10 (1) and (2)), in the order the first that applies is taken
WRITERS_OPEN, PREMISE_NOT_HELD, PREMISE_NOT_LISTED = "writers-open", "premise-not-held", "premise-not-listed"
CAUSED_FORMS = (WRITERS_OPEN, PREMISE_NOT_HELD, PREMISE_NOT_LISTED)
#: the parts whose claims a premise may withhold; writers-open is WRITES' alone, and PLACE has reasons of its own
PREMISE_PARTS = ("ROWS", "RECORDS", "TIMELINE", "WRITES", "PATH", "ENTRY", "ORIGIN", "TRIGGER", "RAN")
#: writers-open's closed list, in its order: the first five for which statement wrote or moved the row, all eight for
#: where a value came from.  The names are the map's from keys v0.45.32 on
OPEN_REASONS = ("written-outside", "outside-not-read", "open-sql-write", "unresolved-class", "no-walked-past-sql",
                "open-store", "no-walked-past-stores", "plugin-interface")
#: the write premises among them: never a premise form's names
WRITE_PREMISES = ("no-walked-past-sql", "no-walked-past-stores", "plugin-interface")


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


def check_causes(result: Mapping[str, Any]) -> None:
    """Raise :class:`CausesMismatch` unless every step's causes are its stop's, in the contract's order (v0.10.10 (3)):
    present for the three caused forms alone, each form and each name once, the forms in :data:`CAUSED_FORMS`' order,
    writers-open's names in the closed list's and the keys by name, the first form and name the stop's own.  The schema
    cannot say the orders, nor that the first name is the reason."""
    for step in result.get("steps", ()):
        unknown = step.get("unknown")
        if not unknown:
            continue
        code, causes = unknown["stop"], unknown.get("causes")
        if causes is None:
            if code["form"] in CAUSED_FORMS:
                raise CausesMismatch(f"{code_text(code)}: no causes")
            continue
        forms = [one["form"] for one in causes]
        if forms != [one for one in CAUSED_FORMS if one in forms] or not forms:
            raise CausesMismatch(f"{code_text(code)}: the causes' forms {forms} are not in order, each once")
        for one in causes:
            names = list(one["names"])
            order = [n for n in OPEN_REASONS if n in names] if one["form"] == WRITERS_OPEN else (
                sorted(set(names) - set(WRITE_PREMISES)))  # fmt: skip
            if names != order or not names:
                raise CausesMismatch(f"{code_text(code)}: {one['form']}'s names {names} are not in order, each once")
        if (code["form"], code.get("reason")) != (forms[0], causes[0]["names"][0]):
            raise CausesMismatch(f"{code_text(code)}: not the first of its causes")


def check_stated_facts(result: Mapping[str, Any], facts: Optional[Mapping[str, Any]], listed: Collection[str],
                       held: Collection[str]) -> None:
    """Raise :class:`StatedFactMismatch` unless every stated-fact item in *result*'s steps names a key the declared
    version lists (*listed*) and whose status is held (*held*), and carries exactly the stamp's entry for it --
    source, as_of and answers (*facts*: key -> an entry with those three, answers as (name, sha256) pairs; None where
    the dump holds no premise_facts).  So every item for a key is the same item (T3 (a), rule 3).  Its form is
    checked too, where the schema allows more: source and covers paired (T: null; A: {from, to}) and asks empty
    (R1429 1)."""
    for step in result.get("steps", ()):
        for item in step.get("premises", ()):
            if item.get("kind") != "stated-fact":
                continue
            key = item["key"]["fact"]
            entry = None if facts is None else facts.get(key)
            if entry is None:
                raise StatedFactMismatch(f"stated fact {key!r}: the stamp holds no premise_facts entry for it")
            if key not in listed:
                raise StatedFactMismatch(f"stated fact {key!r}: not listed by the declared contract version")
            if key not in held:
                raise StatedFactMismatch(f"stated fact {key!r}: its status is not held")
            covers = item.get("covers")
            if (item.get("source") == "T") != (covers is None) or (
                    covers is not None and (not isinstance(covers, Mapping) or set(covers) != {"from", "to"})):
                raise StatedFactMismatch(f"stated fact {key!r}: source and covers do not pair (T: null; A: a window)")
            if item.get("asks"):
                raise StatedFactMismatch(f"stated fact {key!r}: asks not empty")
            want = (entry.source, entry.as_of, [{"name": name, "sha256": sha} for name, sha in entry.answers])
            if (item.get("source"), item.get("as_of"), item.get("answers")) != want:
                raise StatedFactMismatch(f"stated fact {key!r}: source, as_of or answers differ from the stamp's entry")


# --- why the row does not go on to a status (v0.10.21) ---------------------------------------------------------------


class WhyNotMismatch(ValueError):
    """A ``why_not`` that says more than it shows, or is not of the form of v0.10.21: a contract error."""


#: the END's form of a question with a ``to``: the rows were laid on every way, not that the reason is known
WHY_NOT_LAID = "why-not-laid"
#: what is said of a SELECT, what of the SELECTs its id comes from, and what became of a table
WHY_NOT_SAYS = ("picked", "fits-others-decide", "depends", "not-picked", "no-row", "cannot-say")
WHY_NOT_TIES = ("earlier-picks", "earlier-picks-none", "waits", "comes-with-other-rows", "earlier-unsettled", "not-found")
WHY_NOT_TABLES = ("whole", "cut", "not-allowed", "not-read")
WHY_NOT_KINDS = ("select", "by id", "call", "new-row", "mark")
#: what every such answer is limited by, in words for a machine
WHY_NOT_LIMITS = ("pin_checked", "config_values_seen", "clock", "outside_processes_seen", "earlier_writes")


def check_why_not(result: Mapping[str, Any]) -> None:
    """Raise :class:`WhyNotMismatch` unless *result*'s ``why_not``, where it has one, keeps v0.10.21's rules."""
    said = result.get("why_not")
    asked = result["question"].get("to") is not None
    if said is None:
        return

    def must(holds: Any, why: str) -> None:
        if not holds:
            raise WhyNotMismatch(why)

    must(asked and result["question"]["kind"] == "stuck", "why_not on a question that names no status to go to")
    must(set(result.get("limits") or ()) == set(WHY_NOT_LIMITS), "limits: not each of them said")
    must(all(t["state"] in WHY_NOT_TABLES for t in said["tables"]), "tables: a state that is none")
    must(all(t["state"] == "whole" or t["why"] for t in said["tables"]), "tables: one not read whole, with no why")
    must(not (said["rows_changed"] and said["ways"]), "ways said of rows that changed while they were read")
    unread = {t["name"] for t in said["tables"] if t["state"] != "whole"}
    for way in said["ways"]:
        at = f"{way['kind']} {way['at']}"
        must(way["kind"] in WHY_NOT_KINDS, f"{at}: a kind that is none")
        if way["kind"] not in ("select", "by id"):
            continue
        must(way["says"] in WHY_NOT_SAYS, f"{at}: says {way['says']!r}")
        must(way["says"] != "not-picked" or way.get("fails") or way.get("map_says"), f"{at}: not-picked, with no reason")
        must(way["says"] != "depends" or way.get("open"), f"{at}: depends, with nothing open")
        must(way["says"] != "no-row" or not unread & set(way["no_row"]), f"{at}: no row in a table that was not read")
        leads = way.get("leads_to")
        must(leads is not None and said["to"] not in leads["also"], f"{at}: which other statuses it leads to is not said")
        after = way.get("may_set")
        must(after is None or after["at"] and (after["also"] or after["any"]), f"{at}: may set another status, and names none")
        must(after is None or set(after["also"]) <= set(leads["also"]), f"{at}: may set a status it does not lead to")
        must("tie" not in way or way["tie"]["kind"] in WHY_NOT_TIES, f"{at}: a tie that is none")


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
    """One step: its id, question, claim and mark, its ``about`` field by field, and the stop it waits on with
    every cause where it has more than one."""
    about = " ".join(f"{k}={value_text(v)}" for k, v in step["about"].items())
    line = f"{step['id']} [{step['question']}] {step['claim']} ({step['mark']}) {about}".rstrip()
    if step.get("unknown"):
        line += f" -- waits: {code_text(step['unknown']['stop'])}"
        causes = step["unknown"].get("causes") or []
        if sum(len(one["names"]) for one in causes) > 1:
            line += "; all: " + "; ".join(f"{one['form']} {', '.join(one['names'])}" for one in causes)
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


def why_not_lines(result: Mapping[str, Any]) -> list[str]:
    """What a reader needs first: the statuses, when the rows were read, the counts; then each way in one line."""
    said, held = result["why_not"], result["question"]["observed"]
    whole = said["whole"]
    lines = [f"to {said['to']}" + ("" if said["to_known"] else " (no place in the code spells it)")]
    lines.append(f"rows as of {', '.join(said['as_of'])}")
    if said["rows_changed"]:
        return [*lines, f"the row changed while it was read, so nothing is said of why it is {held}"]
    counts = ", ".join(f"{name} {n}" for name, n in {**whole["kinds"], **whole["says"]}.items())
    lines += [f"ways {counts}", f"places not traced {whole['not_traced']}, SELECTs not said {whole['not_read']}"]
    lines += [f"table {t['name']} {t['state']}: {t['why']}" for t in said["tables"] if t["state"] != "whole"]
    for way in said["ways"]:
        line = f"way {way['kind']} {way['at']}"
        if "says" in way:
            why = way.get("fails") if way["says"] == "not-picked" else way.get("open") if way["says"] == "depends" else ()
            line += f" {way['says']}" + "".join(f"; {one['text'] or one['why']}" for one in why or ())
            line += f"; id: {way['tie']['kind']}" if "tie" in way else ""
            if way["says"] not in ("not-picked", "no-row"):
                also, handed = way["leads_to"]["also"], way["leads_to"]["handed"]
                others = also[:10] + ([f"{len(also) - 10} more"] if also[10:] else []) + (["one handed over"] if handed else [])
                line += f"; may go on to another: {', '.join(others)}" if others else ""
        lines.append(line)
    return lines


def out_lines(result: Mapping[str, Any]) -> list[str]:
    """``out.txt``: made from *result* alone (section 0.2).  Refuses a result of another revision (section 5)."""
    check_contract(result)
    q = result["question"]
    outcome = result["outcome"]
    lines = [f"question {q['kind']} {q['subject']} {q['key']} observed {q['observed']}"]
    if result.get("why_not") is not None:
        lines += why_not_lines(result)
    lines += [f"hop {hop['id']} {value_text(hop['question'])}" for hop in result.get("hops", [])]
    lines += [step_text(step) for step in result["steps"]]
    lines.append(f"{outcome['kind'].upper()} {code_text(outcome['code'])} at {outcome['step']}")
    lines += [f"  {step_text(step)}" for step in chain(result)]
    for one in result.get("possibilities", []):
        lines.append(f"one of: {', '.join(one['steps'])} decided by {', '.join(one['decided_by']) or '-'}")
    lines += [f"next {value_text(one['question'])} from {one['from']['step']}" for one in result.get("next", [])]
    return lines
