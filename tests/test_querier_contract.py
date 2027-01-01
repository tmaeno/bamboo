"""The output contract's module (bamboo.querier.contract): ids, the import limit, display.

The contract is handoff/auditor/spec-output-contract.md (revision 0.10, sections 4 and 5); the querier's design B.13.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, NamedTuple

import pytest

from bamboo.codemap.core import expr as E
from bamboo.codemap.core import keys as K
from bamboo.codemap.sql import keys as SK
from bamboo.querier import contract as C
from bamboo.scripts.panda.fieldtest import record as R

ROOT = Path(__file__).resolve().parents[1]
FIELDTEST = ROOT / "bamboo" / "scripts" / "panda" / "fieldtest"

CORPUS = K.Corpus("python", "pkg")
MODULE = K.Module(CORPUS, "pkg/things/mod.py")
SPAN = K.Span(MODULE, 12, 4, 12, 30)
DEF = K.DefKey(MODULE, "Thing.run", 0)
SITE = K.SiteKey(SPAN, "call")
ATTR = K.AttributeKey(DEF, "state")
TABLE = SK.TableKey("things")
COLUMN = SK.ColumnKey(TABLE, "state")
STATEMENT = SK.StatementKey(SITE, SK.digest("update things set state = :s"))
COND = SK.CondKey(STATEMENT, (0, 1))


def _j(key) -> dict:
    if isinstance(key, (SK.TableKey, SK.ColumnKey, SK.StatementKey, SK.CondKey)):
        return SK.to_json(key)
    return K.to_json(key)


# --- the canonical form and the ids --------------------------------------------------------------------------------

ASKS = [
    {"kind": "log", "strings": ["a", "b"], "machines": ["m1"], "from": "2026-12-01T00:00:00Z"},
    {"rows": {"table": "things", "key": [{"column": "id", "value": 7}]}, "at": None, "flag": True, "x": 1.5},
    {"text": "caf\u00e9 \u2192 done", "nested": {"b": [3, 2, 1], "a": {"z": None}}},
    {},
]


@pytest.mark.parametrize("ask", ASKS)
def test_the_canonical_form_is_the_harness_key_of(ask):
    """The one check independent of the shared code: record.py's key_of, as the harness writes it (section 4)."""
    assert C.canonical(ask) == R.key_of(ask)
    assert C.ask_id(ask) == hashlib.blake2b(R.key_of(ask).encode("utf-8"), digest_size=16).hexdigest()


def test_the_ids_are_hex_of_their_lengths():
    question = {"kind": "late", "subject": "thing", "observed": "ready", "key": "42"}
    assert len(C.question_id(question)) == 32 and int(C.question_id(question), 16) >= 0
    assert len(C.ask_id(ASKS[0])) == 32
    step = {"question": "q0", "claim": "HELD", "about": {}, "evidence": {}}
    assert len(C.step_ids([step])[0]) == 16


def test_a_question_id_does_not_hang_on_field_order():
    one = {"kind": "late", "subject": "thing", "observed": "ready", "key": "42"}
    other = dict(reversed(list(one.items())))
    assert C.question_id(one) == C.question_id(other)
    assert C.question_id(one) != C.question_id({**one, "key": "43"})


def _step(about: dict, evidence: dict) -> dict:
    return {"question": "q0", "claim": "WROTE", "about": about, "evidence": evidence}


def test_equal_steps_are_numbered_by_their_evidence_not_their_order():
    first = _step({"a": 1}, {"records": [{"at": "1"}]})
    second = _step({"a": 1}, {"records": [{"at": "2"}]})
    third = _step({"a": 1}, {"records": [{"at": "3"}]})
    other = _step({"a": 2}, {"records": []})
    made = [first, second, third, other]
    turned_order = [third, other, second, first]
    ids = dict(zip(map(json.dumps, made), C.step_ids(made), strict=True))
    turned = dict(zip(map(json.dumps, turned_order), C.step_ids(turned_order), strict=True))
    assert ids == turned
    base = ids[json.dumps(first)]
    assert (ids[json.dumps(second)], ids[json.dumps(third)]) == (f"{base}-2", f"{base}-3")
    assert "-" not in ids[json.dumps(other)]


def test_steps_equal_in_all_four_keep_their_make_order():
    """The one corner where ids hang on the make order: steps equal in question, claim, about and evidence.  DRIVER
    merges such duplicates (R419), so a run does not meet it; the fallback is the make order."""
    one = {**_step({"a": 1}, {"records": []}), "mark": "read"}
    two = {**_step({"a": 1}, {"records": []}), "mark": "inferred"}
    first, second = C.step_ids([one, two])
    assert second == f"{first}-2"
    assert C.step_ids([two, one]) == [first, f"{first}-2"]  # the -2 goes to whichever came second


def test_a_step_id_moves_with_its_about_and_not_with_other_fields():
    one = _step({"a": 1}, {"records": []})
    assert C.step_ids([one]) == C.step_ids([{**one, "mark": "read", "evidence": {"records": [{"at": "9"}]}}])
    assert C.step_ids([one]) != C.step_ids([_step({"a": 2}, {"records": []})])


def test_another_revision_is_refused():
    """v0.10.22: this module writes and reads "0.10.22"; a "0.10.21" says not what else a write may set; "0.10.20" was never written, a "0.10.19" has no ``to``; a "0.10.18", a "0.10.17", a "0.10.16", a "0.10.15", a
    "0.10.14", a "0.10.12", a "0.10.11" and a "0.10.10" result list other keys, and a "0.10.13" one rests on the log's
    premise where this one withholds; a "0.10.9" one has no stop of a claim withheld, a "0.10.8" one names a row in the
    old form, a "0.10.6" one lists other keys (3.15.91) and a "0.9" one (the form of v0.9 .. v0.10.5) is read by that
    form's reader, so all are refused."""
    assert C.CONTRACT == "0.10.22"
    C.check_contract({"version": 5, "contract": "0.10.22"})
    for bad in ({"version": 4, "contract": "0.10.22"}, {"version": 5, "contract": "0.10.21"},
                {"version": 5, "contract": "0.10.20"},
                {"version": 5, "contract": "0.10.19"}, {"version": 5, "contract": "0.10.18"},
                {"version": 5, "contract": "0.10.17"},
                {"version": 5, "contract": "0.10.16"},
                {"version": 5, "contract": "0.10.15"},
                {"version": 5, "contract": "0.10.14"},
                {"version": 5, "contract": "0.10.13"},
                {"version": 5, "contract": "0.10.12"},
                {"version": 5, "contract": "0.10.11"},
                {"version": 5, "contract": "0.10.10"},
                {"version": 5, "contract": "0.10.9"}, {"version": 5, "contract": "0.10.8"},
                {"version": 5, "contract": "0.10.6"}, {"version": 5, "contract": "0.9"},
                {"version": 5, "contract": "0.8"}, {"version": 5}):
        with pytest.raises(C.ContractMismatch):
            C.check_contract(bad)
    with pytest.raises(C.ContractMismatch):
        C.out_lines({**_result(), "contract": "0.10"})


# --- the import limit (section 5) ----------------------------------------------------------------------------------

ALLOWED = {"bamboo.querier", "bamboo.querier.contract"}


#: Calls that import a module named by a string: ``importlib.import_module``, ``import_module``, ``__import__``.
_IMPORT_CALLS = {"import_module", "__import__"}


def _querier_imports(path: Path) -> set[str]:
    """The querier modules *path* imports, at any depth of its tree, beyond the contract module: by an import
    statement, or by an import call (:data:`_IMPORT_CALLS`) whose first argument is a string literal.  The limit: a
    module named by a value built at run time is not seen."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found |= {node.module} | {f"{node.module}.{alias.name}" for alias in node.names}
        elif isinstance(node, ast.Call) and node.args:
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
            first = node.args[0]
            if name in _IMPORT_CALLS and isinstance(first, ast.Constant) and isinstance(first.value, str):
                found.add(first.value)
    return {
        name
        for name in found
        if (name == "bamboo.querier" or name.startswith("bamboo.querier."))
        and name not in ALLOWED
        and not name.startswith("bamboo.querier.contract.")  # a name from the module: `from ...contract import x`
    }


def test_the_harness_scripts_import_only_the_contract_module():
    """Every .py under the harness's scripts in the repo (7 today; a later one is in without a contract change)."""
    scripts = sorted(FIELDTEST.rglob("*.py"))
    assert {p.name for p in scripts} >= {"__init__.py", "census.py", "fetch.py", "record.py", "rows.py",
                                         "rowsask.py", "run.py"}  # fmt: skip
    assert {p.relative_to(ROOT).as_posix(): _querier_imports(p) for p in scripts if _querier_imports(p)} == {}


def test_the_import_check_finds_a_planted_import(tmp_path):
    cases = {
        "import bamboo.querier.contract\n": set(),
        "from bamboo.querier import contract\n": set(),
        "from bamboo.querier.contract import ask_id\n": set(),
        "import bamboo.querier.parts\n": {"bamboo.querier.parts"},
        "from bamboo.querier import parts\n": {"bamboo.querier.parts"},
        "def f():\n    from bamboo.querier.hop import x\n": {"bamboo.querier.hop", "bamboo.querier.hop.x"},
        "import importlib\nm = importlib.import_module('bamboo.querier.parts')\n": {"bamboo.querier.parts"},
        "from importlib import import_module\nimport_module('bamboo.querier.hop')\n": {"bamboo.querier.hop"},
        "m = __import__('bamboo.querier.parts')\n": {"bamboo.querier.parts"},
        "import importlib\nimportlib.import_module('bamboo.querier.contract')\n": set(),
    }
    for n, (text, flagged) in enumerate(cases.items()):
        path = tmp_path / f"s{n}.py"
        path.write_text(text)
        assert _querier_imports(path) == flagged, text


def _loaded(code: str) -> set[str]:
    """The ``bamboo.querier`` modules a fresh interpreter holds after *code*."""
    env = {k: v for k, v in os.environ.items() if k != "BAMBOO_TREE"}
    env["PYTHONPATH"] = str(ROOT)
    probe = code + "\nimport sys; print(sorted(m for m in sys.modules if m.split('.')[:2] == ['bamboo', 'querier']))"
    out = subprocess.run([sys.executable, "-B", "-c", probe], cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return set(json.loads(out.stdout.strip().replace("'", '"')))


def test_the_module_loads_no_other_querier_module():
    assert _loaded("import bamboo.querier.contract") == ALLOWED
    # the planted control: a second querier module is seen
    assert _loaded("import bamboo.querier.contract, bamboo.querier.parts") == ALLOWED | {"bamboo.querier.parts"}


# --- display -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("key", [SPAN, DEF, SITE, ATTR, K.ArmKey(SPAN, "handler", 1), K.Binding(SPAN, "x"),
                                 K.OutsideType("lib.Thing"), K.Exit("raise", stmt=SPAN)])  # fmt: skip
def test_a_core_key_shows_as_the_map_shows_it(key):
    assert C.key_text(_j(key)) == K.display(key, "short")


@pytest.mark.parametrize("key", [TABLE, COLUMN, STATEMENT, COND])
def test_a_sql_key_shows_as_the_map_shows_it(key):
    assert C.key_text(_j(key)) == SK.display(key, "short")


def test_what_is_not_a_key_is_not_shown_as_one():
    assert C.key_text({"lo": "t1", "hi": "t2"}) is None
    assert C.key_text({"name": "Not.A.Table"}) is None  # a TableKey's fields, refused by the map's reader
    assert C.key_text("things") is None


def test_times_and_windows():
    assert C.value_text({"lo": "t1", "hi": "t1"}) == "t1"
    assert C.value_text({"from": {"lo": "t1", "hi": "t2"}, "to": None}) == "t1..t2->open"
    assert C.value_text({"from": {"lo": "t1", "hi": "t1"}, "to": {"lo": "t3", "hi": "t3"}}) == "t1->t3"


def _result() -> dict:
    stop = {"part": "PLACE", "form": "line-unplaced"}
    steps = [
        {"id": "a" * 16, "question": "q0", "claim": "HELD", "mark": "read", "rests_on": [], "unknown": None,
         "about": {"attribute": _j(ATTR), "value": "ready", "span": {"from": {"lo": "t1", "hi": "t1"}, "to": None},
                   "open": []}},
        {"id": "b" * 16, "question": "q0", "claim": "WROTE", "mark": "inferred", "rests_on": ["a" * 16],
         "unknown": None, "about": {"attribute": _j(ATTR), "value": "ready", "writer": _j(SITE),
                                    "at": {"lo": "t0", "hi": "t1"}, "run": None}},
        {"id": "c" * 16, "question": "q0", "claim": "CALLED", "mark": "unknown", "rests_on": [],
         "unknown": {"asks": [], "stop": stop},
         "about": {"call": _j(SITE), "callee": _j(DEF), "mode": "inline", "run": None}},
    ]  # fmt: skip
    return {
        "version": 5, "contract": C.CONTRACT,
        "question": {"kind": "late", "subject": "thing", "observed": "ready", "key": "42"},
        "hops": [], "steps": steps, "possibilities": [], "next": [],
        "outcome": {"kind": "end", "step": "b" * 16, "code": {"part": "DRIVER", "form": "final-value"},
                    "hand_used": False},
    }  # fmt: skip


def test_out_txt_is_made_from_the_result_alone():
    lines = C.out_lines(_result())
    assert lines[0] == "question late thing 42 observed ready"
    held = f"{'a' * 16} [q0] HELD (read) attribute=run.state value=\"ready\" span=t1->open open=[]"
    assert lines[1] == held
    assert lines[3].endswith("-- waits: PLACE/line-unplaced")
    assert "mod.py:12 call" in lines[2] and "callee=Thing.run" in lines[3]
    assert lines[4] == f"END DRIVER/final-value at {'b' * 16}"
    # the chain: the outcome's step and what it rests on, not the stop on its side
    assert [line.split()[0] for line in lines[5:]] == ["a" * 16, "b" * 16]


def test_a_code_with_a_reason():
    assert C.code_text({"part": "DRIVER", "form": "terminal", "reason": "outside"}) == "DRIVER/terminal (outside)"


def _built(source: str) -> E.Expr:
    """*source* as the map's Builder makes it: spans in MODULE, a Name bound once at SPAN."""

    def span_of(node: Any) -> K.Span:
        return K.Span(MODULE, node.lineno, node.col_offset, node.end_lineno, node.end_col_offset)

    builder = E.Builder(span_of, lambda name: (K.Binding(SPAN, name.id),), lambda walrus: K.Binding(SPAN, "w"))
    return builder.build(ast.parse(source, mode="eval").body)


@pytest.mark.parametrize("source", ["x > 1", "f(x, k=2) in {'a', 'b'}"])
def test_an_expr_field_shows_as_its_source(source):
    """R417, R461: the three AtomKey fields (TOOK derived[].key, CAN-MOVE by.leaf, BLOCKED leaf) read by
    atom_key_from_json, WriteValue's value (CAN-MOVE writes.value) by from_json; each shows as the map's render."""
    built = _built(source)
    atom, full, shown = E.atom_key_json(built), E.to_json(built), E.render(built)
    assert "span" not in atom and "span" in full
    assert C.value_text([{"key": atom, "value": 1}]) == f"[{{key={shown}, value=1}}]"
    assert C.value_text({"leaf": atom, "verdict": False}) == f"{{leaf={shown}, verdict=false}}"
    assert C.value_text(atom) == shown
    writes = {"kind": "runtime", "value": full, "attr": None}
    assert C.value_text(writes) == f'{{kind="runtime", value={shown}, attr=null}}'


def test_a_form_the_reader_refuses_shows_as_json():
    """The old bare form (no span, no bindings) and a full node missing a field are refused, so not shown as source."""
    bare = {"node": "Name", "id": "x"}
    assert C.expr_text(bare) is None
    assert C.value_text(bare) == '{node="Name", id="x"}'
    full = E.to_json(_built("x"))
    del full["bindings"]
    assert C.expr_text(full) is None


# v0.10.6 T3 (a), rule 3 (the querier's and the harness's form 7d908200): every stated-fact item carries the stamp's
# entry for a listed, held key; anything else is a contract error, not a reading.


class _Fact(NamedTuple):
    source: str
    as_of: str
    answers: tuple[tuple[str, str], ...]


_MCP = _Fact("T", "2026-12-18T12:17:00Z", (("r1.json", "1" * 64), ("r2.json", "2" * 64)))


def _with_facts(*items: dict) -> dict:
    out = _result()
    out["steps"][0]["premises"] = [dict(one) for one in items]
    return out


def _item(**change: object) -> dict:
    base = {"kind": "stated-fact", "key": {"fact": "mcp-dated"}, "source": "T", "as_of": "2026-12-18T12:17:00Z",
            "answers": [{"name": "r1.json", "sha256": "1" * 64}, {"name": "r2.json", "sha256": "2" * 64}],
            "covers": None, "asks": []}  # fmt: skip
    return {**base, **change}


def test_a_stated_fact_item_must_carry_the_stamps_entry_for_a_listed_held_key():
    facts, listed, held = {"mcp-dated": _MCP}, {"mcp-dated"}, {"mcp-dated"}
    C.check_stated_facts(_with_facts(_item(), _item()), facts, listed, held)  # the same item twice: fine
    C.check_stated_facts(_with_facts({"kind": "closed-by-assumption", "key": {"premise": "handlers-read"},
                                      "asks": []}), None, set(), set())  # no stated fact: nothing to check
    bad = {
        "no entry": (_with_facts(_item()), {}, listed, held),
        "no premise_facts": (_with_facts(_item()), None, listed, held),
        "not listed": (_with_facts(_item()), facts, set(), held),
        "not held": (_with_facts(_item()), facts, listed, set()),
        "another as_of": (_with_facts(_item(as_of="2026-12-19T00:00:00Z")), facts, listed, held),
        "another source": (_with_facts(_item(source="A")), facts, listed, held),
        "fewer answers": (_with_facts(_item(answers=[{"name": "r1.json", "sha256": "1" * 64}])), facts, listed, held),
        "two items differ": (_with_facts(_item(), _item(as_of="2026-12-19T00:00:00Z")), facts, listed, held),
        "T with a window": (_with_facts(_item(covers={"from": "2026-12-18T00:00:00Z", "to": "2026-12-19T00:00:00Z"})),
                            facts, listed, held),
        "asks not empty": (_with_facts(_item(asks=["a1"])), facts, listed, held),
    }
    a_fact = {"a-read": _Fact("A", "2026-12-20T10:00:00Z", (("w3.json", "3" * 64),))}
    a_item = _item(key={"fact": "a-read"}, source="A", as_of="2026-12-20T10:00:00Z",
                   answers=[{"name": "w3.json", "sha256": "3" * 64}],
                   covers={"from": "2026-12-19T08:00:00Z", "to": "2026-12-20T10:00:00Z"})  # fmt: skip
    C.check_stated_facts(_with_facts(a_item), a_fact, {"a-read"}, {"a-read"})  # A with its window: fine
    bad["A with no window"] = (_with_facts({**a_item, "covers": None}), a_fact, {"a-read"}, {"a-read"})
    for name, (result, f, ls, hd) in bad.items():
        try:
            C.check_stated_facts(result, f, ls, hd)
        except C.StatedFactMismatch:
            continue
        pytest.fail(f"not refused: {name}")


# v0.10.10 (3): the causes of a claim withheld


def _stopped(form: str, reason: str, *causes: tuple[str, list[str]]) -> dict:
    unknown: dict = {"asks": [], "stop": {"part": "WRITES", "form": form, "reason": reason}}
    if causes:
        unknown["causes"] = [{"form": one, "names": names} for one, names in causes]
    return {"steps": [{"unknown": None}, {"unknown": unknown}]}


def test_the_causes_are_the_stops_own_in_the_contracts_order():
    opened, held, listed = C.CAUSED_FORMS
    C.check_causes(_stopped(opened, "open-sql-write", (opened, ["open-sql-write", "open-store"]), (held, ["a", "b"]),
                            (listed, ["c"])))  # fmt: skip
    C.check_causes(_stopped("no-writer-fits", ""))
    bad = {
        "no causes": _stopped(opened, "open-store"),
        "causes on another form": _stopped("no-writer-fits", "", (held, ["a"])),
        "forms out of order": _stopped(listed, "c", (listed, ["c"]), (held, ["a"])),
        "a form twice": _stopped(held, "a", (held, ["a"]), (held, ["b"])),
        "the closed list out of order": _stopped(opened, "open-store", (opened, ["open-store", "open-sql-write"])),
        "a name outside it": _stopped(opened, "sql-not-read", (opened, ["sql-not-read"])),
        "keys out of order": _stopped(held, "b", (held, ["b", "a"])),
        "a key twice": _stopped(held, "a", (held, ["a", "a"])),
        "no names": _stopped(held, "a", (held, [])),
        "a write premise under a premise form": _stopped(held, "plugin-interface", (held, ["plugin-interface"])),
        "another reason": _stopped(held, "b", (held, ["a", "b"])),
        "another form": _stopped(held, "a", (listed, ["a"])),
    }
    for name, result in bad.items():
        with pytest.raises(C.CausesMismatch):
            C.check_causes(result)
            raise AssertionError(name)


def test_a_step_shows_every_cause_where_it_has_more_than_one():
    step = {"id": "s1", "question": "q0", "claim": "WROTE", "mark": "read", "about": {}}
    opened, held, _ = C.CAUSED_FORMS
    one = _stopped(opened, "open-store", (opened, ["open-store"]))["steps"][1]
    assert C.step_text({**step, **one}) == "s1 [q0] WROTE (read) -- waits: WRITES/writers-open (open-store)"
    names = _stopped(held, "a", (held, ["a", "b"]))["steps"][1]
    assert C.step_text({**step, **names}).endswith("premise-not-held (a); all: premise-not-held a, b")
    two = _stopped(opened, "open-store", (opened, ["open-store"]), (held, ["a", "b"]))["steps"][1]
    assert C.step_text({**step, **two}).endswith("(open-store); all: writers-open open-store; premise-not-held a, b")
