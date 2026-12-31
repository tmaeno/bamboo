"""ANSWER (the querier's design B.13): a run's steps -> ``result.json`` version 5, ``out.txt`` and the two asks files.

A step id is final only when every step is known (the contract's section 2: equal steps get ``-2``, ``-3`` by their
evidence), so ids are made here, in one place, at the end: the parts hold steps as objects, and every field that
names a step -- ``rests_on``, the outcome, the possibilities, ``next``'s from, a hop's from, an ask's step -- holds
the object.  An ask's id hangs on the ask alone, so a step names its asks by id (:func:`contract.ask_id`).  ANSWER
reads no code and no record (B.0): it only lays out what DRIVER's run holds, by the contract module's rules.

ASK returns its asks with their steps and ANSWER writes the asks files, in place of ASK writing them: fine design
under tmaeno's 12-10 rule (the auditor's R419 / R420), noted in the next report.  The files' form is the contract's
section 4, unchanged.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from bamboo.querier import contract as C

ASKS_FILE = "asks.jsonl"
ROWS_ASKS_FILE = "rows-asks.jsonl"


class AnswerError(ValueError):
    """A run ANSWER cannot lay out: a step named that is not the run's, or an outcome that is not one of its forms."""


@dataclass(eq=False)
class Step:
    """A step as a part makes it (the contract's Step without its id).  ``rests_on`` holds steps; ``premises``,
    ``unknown`` and ``context`` name asks by their ids."""

    question: str
    claim: str
    about: dict[str, Any]
    part: str
    mark: str = "read"
    evidence: dict[str, list[Any]] = field(default_factory=lambda: {"code": [], "rows": [], "records": []})
    premises: list[dict[str, Any]] = field(default_factory=list)
    unknown: Optional[dict[str, Any]] = None
    context: list[str] = field(default_factory=list)
    rests_on: list["Step"] = field(default_factory=list)
    rules: list[str] = field(default_factory=list)

    def body(self) -> dict[str, Any]:
        """The contract's Step without ``id`` and ``rests_on``: what the id rule reads, and the rest."""
        return {
            "question": self.question, "claim": self.claim, "about": self.about, "evidence": self.evidence,
            "mark": self.mark, "premises": self.premises, "unknown": self.unknown, "context": self.context,
        }  # fmt: skip


@dataclass(eq=False)
class Ask:
    """An ask as ASK makes it: a log ask (``kind`` "ask") or a rows ask (``kind`` "rows"), with the step it serves and,
    on a hop, the hop's question id."""

    kind: str
    body: dict[str, Any]
    step: Step
    hop: Optional[str] = None

    @property
    def id(self) -> str:
        return C.ask_id(self.body)


@dataclass
class Hop:
    """A hop placed in the run: its Question, and the question and step it was placed from."""

    question: dict[str, Any]
    from_question: str
    from_step: Step


@dataclass
class Next:
    """A question the run leaves for a later round: its Question, the Question and step it comes from, and the
    contract's optional bounds (``read_at``, ``site``, ``stay_from``, ``until``)."""

    question: dict[str, Any]
    from_question: dict[str, Any]
    from_step: Step
    bounds: dict[str, Any] = field(default_factory=dict)


@dataclass
class Run:
    """What DRIVER hands ANSWER (B.13's In).  ``end`` is the END's Code (a DRIVER form); None for a STOP, whose Code
    is the last step's ``unknown.stop``.  ``possibilities`` pairs steps with the ask ids that decide them."""

    question: dict[str, Any]
    steps: list[Step]
    end: Optional[dict[str, Any]] = None
    hops: list[Hop] = field(default_factory=list)
    readings: list[dict[str, Any]] = field(default_factory=list)
    inputs: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    possibilities: list[tuple[list[Step], list[str]]] = field(default_factory=list)
    next: list[Next] = field(default_factory=list)
    asks: list[Ask] = field(default_factory=list)
    why_not: Optional[dict[str, Any]] = None  #: only of a stuck question with a ``to`` (v0.10.21), with its *limits*
    limits: Optional[dict[str, Any]] = None


def _outcome(run: Run, ids: dict[int, str]) -> dict[str, Any]:
    """The run's last step, as an END with DRIVER's Code or a STOP with the Code its step's ``unknown`` holds."""
    if not run.steps:
        raise AnswerError("a run with no step has no outcome")
    last = run.steps[-1]
    if run.end is not None:
        if run.end.get("part") != "DRIVER":
            raise AnswerError(f"an END's Code is DRIVER's: {C.code_text(run.end)}")
        return {"kind": "end", "step": ids[id(last)], "code": run.end, "hand_used": False}
    if not last.unknown:
        raise AnswerError("a STOP's last step holds no unknown")
    return {"kind": "stop", "step": ids[id(last)], "code": last.unknown["stop"], "hand_used": False}


def lay_out(run: Run) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """``result.json`` and the two asks files' lines for *run*.  Every step id is made here, from all the steps."""
    made = C.step_ids([step.body() for step in run.steps])
    ids = {id(step): sid for step, sid in zip(run.steps, made, strict=True)}

    def of(step: Step) -> str:
        if id(step) not in ids:
            raise AnswerError(f"a {step.claim} step named that is not the run's")
        return ids[id(step)]

    steps = [
        {"id": of(step), **step.body(), "rests_on": [of(s) for s in step.rests_on], "part": step.part,
         "rules": step.rules}
        for step in run.steps
    ]  # fmt: skip
    lines: dict[str, list[dict[str, Any]]] = {"ask": [], "rows": []}
    for ask in run.asks:
        if ask.kind not in lines:
            raise AnswerError(f"not an ask kind: {ask.kind!r}")
        line = {"id": ask.id, ask.kind: ask.body, "step": of(ask.step)}
        lines[ask.kind].append(line | ({"hop": ask.hop} if ask.hop else {}))
    result = {
        "version": C.VERSION,
        "contract": C.CONTRACT,
        "question": run.question,
        "hops": [
            {"id": C.question_id(hop.question), "question": hop.question,
             "from": {"question": hop.from_question, "step": of(hop.from_step)}}
            for hop in run.hops
        ],
        "readings": run.readings,
        "inputs": run.inputs,
        "params": run.params,
        "asks": {"count": len(lines["ask"]), "path": ASKS_FILE},
        "rows_asks": {"count": len(lines["rows"]), "path": ROWS_ASKS_FILE},
        "steps": steps,
        "outcome": _outcome(run, ids),
        "possibilities": [{"steps": [of(s) for s in group], "decided_by": by} for group, by in run.possibilities],
        "next": [
            {"question": one.question, "from": {"question": one.from_question, "step": of(one.from_step)},
             **one.bounds}
            for one in run.next
        ],
    }  # fmt: skip
    if run.why_not is not None:
        result |= {"why_not": run.why_not, "limits": run.limits}
        C.check_why_not(result)
    return result, lines["ask"], lines["rows"]


def write(run: Run, out: Path) -> dict[str, Any]:
    """Write ``result.json``, ``out.txt`` (from ``result.json`` alone) and the two asks files into *out*."""
    result, asks, rows_asks = lay_out(run)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    (out / "out.txt").write_text("\n".join(C.out_lines(json.loads((out / "result.json").read_text()))) + "\n")
    for name, lines in ((ASKS_FILE, asks), (ROWS_ASKS_FILE, rows_asks)):
        (out / name).write_text("".join(json.dumps(line) + "\n" for line in lines))
    return result
