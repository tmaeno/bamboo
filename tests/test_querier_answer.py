"""ANSWER (bamboo.querier.answer): a run's steps as objects -> result.json version 5, out.txt and the asks files, with
every id made at the end (the querier's design B.13; the auditor's R419 / R420)."""

from __future__ import annotations

import json

import pytest

from bamboo.codemap.core import keys as K
from bamboo.querier import answer as A
from bamboo.querier import contract as C

MODULE = K.Module(K.Corpus("python", "pkg"), "pkg/things/mod.py")
SPAN = K.Span(MODULE, 12, 4, 12, 30)
DEF = K.DefKey(MODULE, "Thing.run", 0)
SITE = K.to_json(K.SiteKey(SPAN, "call"))
ATTR = K.to_json(K.AttributeKey(DEF, "state"))
B = {"lo": "2026-12-01T10:00:00Z", "hi": "2026-12-01T10:00:01Z"}
Q = {"kind": "late", "subject": "thing", "observed": "ready", "key": "42"}
HOP_Q = {"kind": "stuck", "subject": "other", "observed": "waiting", "key": "43"}
LOG_ASK = {"kind": "log", "strings": ["a", "b"]}
ROWS_ASK = {"table": "things", "key": [{"column": "id", "value": 7}]}
STOP = {"part": "ASK", "form": "no-print-site"}


def _wrote(at: str) -> A.Step:
    about = {"attribute": ATTR, "value": "ready", "writer": SITE, "at": B, "run": None}
    return A.Step("q0", "WROTE", about, "WRITES", evidence={"code": [], "rows": [], "records": [{"at": at}]})


def _run(end=None) -> tuple[A.Run, list[A.Step]]:
    """Two WROTE steps equal but for their evidence, made in the order that puts the later-sorting one first, a HELD
    resting on both, a HOP and a step that waits on an ask."""
    late, early = _wrote("9"), _wrote("1")
    held = A.Step("q0", "HELD", {"attribute": ATTR, "value": "ready", "span": {"from": B, "to": None}, "open": []},
                  "TIMELINE", rests_on=[late, early])  # fmt: skip
    hop = A.Step("q0", "HOP", {"question": HOP_Q, "via": ATTR, "reason": "waits"}, "DRIVER", rests_on=[held])
    waits = A.Step("q0", "CALLED", {"call": SITE, "callee": K.to_json(DEF), "mode": "inline", "run": None}, "PATH",
                   mark="unknown", unknown={"asks": [C.ask_id(LOG_ASK)], "stop": STOP},
                   rests_on=[held])  # fmt: skip
    steps = [late, early, held, hop, waits]
    asks = [A.Ask("ask", LOG_ASK, waits), A.Ask("rows", ROWS_ASK, late), A.Ask("ask", {"kind": "log"}, early, hop="h")]
    run = A.Run(
        question=Q, steps=steps if end is None else steps[:4], end=end, hops=[A.Hop(HOP_Q, C.CASE_QUESTION, hop)],
        asks=asks if end is None else asks[1:], next=[A.Next(HOP_Q, Q, hop, {"until": "2026-12-01T11:00:00Z"})],
    )  # fmt: skip
    return run, steps


def test_ids_are_made_from_all_the_steps_and_every_reference_follows_them():
    run, (late, early, held, hop, waits) = _run()
    result, asks, rows_asks = A.lay_out(run)
    ids = [s["id"] for s in result["steps"]]
    base = ids[1]
    # `early` sorts first by its evidence, so it keeps the bare id although it was made second
    assert ids[0] == f"{base}-2" and "-" not in base
    assert result["steps"][2]["rests_on"] == [ids[0], ids[1]]
    assert rows_asks == [{"id": C.ask_id(ROWS_ASK), "rows": ROWS_ASK, "step": ids[0]}]
    assert asks == [{"id": C.ask_id(LOG_ASK), "ask": LOG_ASK, "step": ids[4]},
                    {"id": C.ask_id({"kind": "log"}), "ask": {"kind": "log"}, "step": ids[1], "hop": "h"}]  # fmt: skip
    hop_from = {"question": "q0", "step": ids[3]}
    assert result["hops"] == [{"id": C.question_id(HOP_Q), "question": HOP_Q, "from": hop_from}]
    assert result["next"] == [{"question": HOP_Q, "from": {"question": Q, "step": ids[3]},
                               "until": "2026-12-01T11:00:00Z"}]  # fmt: skip
    assert (result["asks"], result["rows_asks"]) == ({"count": 2, "path": "asks.jsonl"},
                                                     {"count": 1, "path": "rows-asks.jsonl"})  # fmt: skip


def test_the_ids_do_not_hang_on_the_make_order():
    run, steps = _run()
    by_claim = {s["claim"] + json.dumps(s["evidence"]): s["id"] for s in A.lay_out(run)[0]["steps"]}
    late, early, *rest = steps
    run.steps = [early, late, *rest]
    assert {s["claim"] + json.dumps(s["evidence"]): s["id"] for s in A.lay_out(run)[0]["steps"]} == by_claim


def test_a_stop_takes_its_code_from_the_last_steps_unknown():
    run, steps = _run()
    outcome = A.lay_out(run)[0]["outcome"]
    assert outcome == {"kind": "stop", "step": A.lay_out(run)[0]["steps"][4]["id"],
                       "code": STOP, "hand_used": False}  # fmt: skip


def test_an_end_takes_drivers_code_and_refuses_another_parts():
    run, _ = _run(end={"part": "DRIVER", "form": "hop"})
    result = A.lay_out(run)[0]
    assert result["outcome"]["kind"] == "end" and result["outcome"]["step"] == result["steps"][3]["id"]
    run.end = {"part": "PLACE", "form": "line-unplaced"}
    with pytest.raises(A.AnswerError, match="DRIVER"):
        A.lay_out(run)


def test_a_stop_needs_an_unknown_and_a_run_needs_a_step():
    run, steps = _run()
    run.steps = steps[:4]
    run.asks = [ask for ask in run.asks if ask.step in run.steps]
    with pytest.raises(A.AnswerError, match="no unknown"):
        A.lay_out(run)  # the HOP step holds no unknown, and no END was given
    with pytest.raises(A.AnswerError, match="no step"):
        A.lay_out(A.Run(question=Q, steps=[]))


def test_a_step_not_in_the_run_is_refused():
    run, _ = _run()
    run.asks.append(A.Ask("ask", {"kind": "log", "strings": ["z"]}, _wrote("5")))
    with pytest.raises(A.AnswerError, match="not the run's"):
        A.lay_out(run)


def test_the_files_and_out_txt_from_the_result_alone(tmp_path):
    run, _ = _run()
    result = A.write(run, tmp_path)
    assert json.loads((tmp_path / "result.json").read_text()) == result
    assert (tmp_path / "out.txt").read_text().splitlines() == C.out_lines(result)
    lines = [json.loads(x) for x in (tmp_path / "asks.jsonl").read_text().splitlines()]
    assert [x["id"] for x in lines] == [C.ask_id(x["ask"]) for x in lines]
    assert len((tmp_path / "rows-asks.jsonl").read_text().splitlines()) == result["rows_asks"]["count"] == 1
    C.check_contract(result)
