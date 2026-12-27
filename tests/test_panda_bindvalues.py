"""The values a bind may have when its statement runs (bamboo.codemap.panda.bindvalues; M9 stage 1a)."""

from __future__ import annotations

import ast
import json
from dataclasses import replace
from typing import Any

import pytest

import bamboo.codemap.panda  # noqa: F401  -- sets the SQL dialect, as the build does
from bamboo.codemap.core import expr as E
from bamboo.codemap.core.callsites import Outcome, Target
from bamboo.codemap.core.keys import DefKey, KeyFormError
from bamboo.codemap.panda import movers
from bamboo.codemap.panda import writes as W
from bamboo.codemap.panda.bindvalues import BindConstants, Unsaid, with_fill_values
from tests.test_panda_bindfills import _OWN as OWN
from tests.test_panda_bindfills import NEW, RUN, TEXT, M, _build

REFUSED = (movers.MISSING_BIND_REFUSED,)
OTHER = "self.cur.execute(T, {':x': b})\n"


def _said(body: str, bind: str = ":x", **texts: Any) -> tuple[list[Any], bool, tuple[str, ...]]:
    fills, asked, _lines = _build(body, **texts)
    said = BindConstants(fills).of(asked[-1], bind)
    return [one.value for one in said.values], said.closed, said.premises


@pytest.mark.parametrize(("value", "values", "closed"), [
    ("'done'", ["done"], True), ("-1", [-1], True), ("None", [None], True), ("1.5", [1.5], True), ("b'x'", [], False),
    ("'done' if given else 'failed'", ["done", "failed"], True), ("'done' if given else a", ["done"], False),
    ("a", [], False), ("a.status", [], False), ("str(a)", [], False), ("'x' + 'y'", [], False),
    ("elsewhere", [], False),
])  # fmt: skip
def test_what_an_expression_may_be(value, values, closed) -> None:  # type: ignore[no-untyped-def]
    """A constant is one, a conditional one of its two; a parameter, an attribute, a call or a global is not read, and
    leaves what was found open."""
    assert _said(NEW + f"varMap[':x'] = {value}\n" + RUN) == (values, closed, ())


def test_a_number_and_its_text_are_two_values() -> None:
    fills, asked, _ = _build(NEW + "varMap[':x'] = 1 if given else True if a else '1'\n" + RUN)
    said = BindConstants(fills).of(asked[-1], ":x")
    assert said.values == (E.Constant(1, "int"), E.Constant(True, "bool"), E.Constant("1", "str"))


@pytest.mark.parametrize(("body", "values", "closed"), [
    ("s = 'done'\n", ["done"], True),
    ("s = 'done'\nif given:\n    s = 'failed'\n", ["done", "failed"], True),
    ("s = 'done'\ns = 'failed'\n", ["failed"], True),
    ("s = 'done'\nif given:\n    s = a\n", ["done"], False),
    ("s = 'done'\nr = s\ns = r\n", ["done"], True),
    ("s = 'done'\nfor k in keys:\n    s = s\n", ["done"], False),  # one that comes back to itself
    ("s = 1\ns += 1\n", [], False), ("s, r = 'done', 'failed'\n", [], False),
    ("s = 'done'\ndef g():\n    nonlocal s\n    s = a\nstr(g)\n", [], False),
])  # fmt: skip
def test_a_local_is_every_binding_that_reaches_the_read(body, values, closed) -> None:  # type: ignore[no-untyped-def]
    assert _said(body + NEW + "varMap[':x'] = s\n" + RUN) == (values, closed, ())


LOOP = NEW + "for s in seq:\n    if given < s:\n        break\nvarMap[':x'] = s\n" + RUN


@pytest.mark.parametrize(("body", "values", "closed"), [
    ("seq = [1, 2]\n" + LOOP, [1, 2], True), ("seq = (1, 2)\n" + LOOP, [1, 2], True),
    (LOOP.replace("in seq", "in [1, 2]"), [1, 2], True),
    ("seq = [1, 2]\nif given >= seq[-1] or len(seq) > a:\n    return\n" + LOOP, [1, 2], True),
    ("seq = [1]\nif given:\n    seq = [2]\n" + LOOP, [1, 2], True),
    ("seq = [1, a]\n" + LOOP, [], False), ("seq = a\n" + LOOP, [], False),
    ("seq = [1]\nif given:\n    seq = a\n" + LOOP, [], False),
    # a list that may be changed, or let out
    ("seq = [1, 2]\nseq.append(a)\n" + LOOP, [], False), ("seq = [1, 2]\nseq[0] = a\n" + LOOP, [], False),
    ("seq = [1, 2]\nheld.all = seq\n" + LOOP, [], False), ("seq = [1, 2]\nheld(seq)\n" + LOOP, [], False),
    ("seq = [1, 2]\nr = seq\nr.append(a)\n" + LOOP, [], False), ("seq = [1, 2]\nseq += [a]\n" + LOOP, [], False),
    ("seq = [1, 2]\ndef len(v):\n    v.append(a)\nlen(seq)\n" + LOOP, [], False),
    # another target
    ("seq = [1, 2]\n" + LOOP.replace("for s in seq", "for s, r in seq"), [], False),
    # a value before the loop, or after it
    ("s = 0\nseq = [1, 2]\n" + LOOP, [0, 1, 2], True),
])  # fmt: skip
def test_a_loop_over_constants_gives_each_of_them(body, values, closed) -> None:  # type: ignore[no-untyped-def]
    assert _said(body) == (values, closed, ())


def test_a_key_with_no_colon_is_the_binds() -> None:
    """``varMap["status"] = "lost"`` fills ``:status`` (task_complex_module.py:1130 on pin s)."""
    assert _said(NEW + "varMap['x'] = 'lost'\n" + RUN) == (["lost"], True, ())
    assert _said("self.cur.execute(S, {'x': 'lost'})\n") == (["lost"], True, ())
    assert _said(NEW + "varMap['x'] = 'lost'\nvarMap[':x'] = 'done'\n" + RUN) == (["lost", "done"], True, ())
    assert _said(NEW + "varMap['ax'] = 'lost'\n" + RUN) == ([], False, ())


BEGUN = "S = 'UPDATE t SET a=:a '\n"
ADDED = "if given:\n    S += 'WHERE x=:x'\n    varMap[':x'] = 'done'\n"


@pytest.mark.parametrize(("body", "closed"), [
    # the text and the store in one arm, in either order (job_complex_module.py:701, task_complex_module.py:4487)
    (NEW + BEGUN + ADDED + RUN, True),
    (NEW + BEGUN + "if given:\n    varMap[':x'] = 'done'\n    S += 'WHERE x=:x'\n" + RUN, True),
    (NEW + BEGUN + ADDED + "S += ' AND b=1'\n" + RUN, True),
    (NEW + "S = f'UPDATE {config.schemaJEDI}.t SET a=:a '\n" + ADDED + RUN, True),
    ("for k in keys:\n    varMap = {}\n    " + BEGUN
     + "    if k:\n        S += 'WHERE x=:x'\n        varMap[':x'] = 'done'\n    " + RUN, True),
    # under a flag asked twice (job_complex_module.py:3337)
    ("flag = False\nif given:\n    flag = True\n" + NEW + "if flag:\n    varMap[':x'] = 'done'\n" + BEGUN
     + "if flag:\n    S += 'WHERE x=:x'\n" + RUN, True),
    # the same test of a name that is no such flag
    (NEW + "if given:\n    varMap[':x'] = 'done'\n" + BEGUN + "if given:\n    S += 'WHERE x=:x'\n" + RUN, False),
    # the store in another arm, or not on every way of the text's
    (NEW + BEGUN + "S += 'WHERE x=:x'\nif given:\n    varMap[':x'] = 'done'\n" + RUN, False),
    (NEW + BEGUN + "if given:\n    S += 'WHERE x=:x'\n    if a:\n        varMap[':x'] = 'done'\n" + RUN, False),
    # the text begun before the dict: the turn before may have written the bind into it
    (BEGUN + "for k in keys:\n    varMap = {}\n    if k:\n        S += 'WHERE x=:x'\n        varMap[':x'] = 'done'\n    "
     + RUN, False),
    (BEGUN + NEW + ADDED + RUN, False),
    # another statement writes the bind too, or a text not read may
    (NEW + BEGUN + ADDED + "if a:\n    S += ' OR x=:x'\n" + RUN, False),
    (NEW + BEGUN + ADDED + "S += b\n" + RUN, False), (NEW + "S = b\n" + ADDED + RUN, False),
    (NEW + BEGUN + ADDED + "S = S + b\n" + RUN, False),
    (NEW + BEGUN + ADDED + "self.cur.execute(S + ' OR x=:x', varMap)\n", False),
    (NEW + BEGUN + ADDED + "self.cur.execute(S + ' /* f */', varMap)\n", True),
    # what the call adds: a local that is one text, or not
    ("c = ' /* f */'\n" + NEW + BEGUN + ADDED + "self.cur.execute(S + c, varMap)\n", True),
    ("c = ' /* f */'\nif a:\n    c = ' OR x=:x'\n" + NEW + BEGUN + ADDED + "self.cur.execute(S + c, varMap)\n", False),
    (NEW + BEGUN + ADDED + "self.cur.execute(S + b, varMap)\n", False),
    (NEW + BEGUN + ADDED + "self.cur.execute(S + ' OR x=:' + 'x', varMap)\n", False),
    # a text that a call in between may add to
    ("global S\n" + NEW + BEGUN + ADDED + RUN, False),
    # the bind's name written in two parts
    (NEW + BEGUN + "S += 'WHERE x=:'\nS += 'x'\n" + ADDED + RUN, False),
    (NEW + BEGUN + "S += f'WHERE x=:{\"x\"}'\n" + ADDED + RUN, False),
    (NEW + BEGUN + "S += f'{\"b=1\"} '\n" + ADDED + RUN, False),
    # one dict over the turns of a loop
    (NEW + "for k in keys:\n    " + BEGUN + "    if k:\n        S += 'WHERE x=:x'\n        varMap[':x'] = 'done'\n    "
     + RUN, False),
    # the bind's name inside a longer one is not it
    (NEW + BEGUN + "S += 'b=:xy '\n" + ADDED + RUN, True),
])  # fmt: skip
def test_a_text_that_names_the_bind_only_where_it_is_stored(body, closed) -> None:  # type: ignore[no-untyped-def]
    assert _said(body) == (["done"], closed, ())


HOLED = NEW + "if given:\n    varMap[':x'] = 'done'\n"


def _in(body: str, head: str = "for k in keys:\n") -> str:
    return head + "".join(f"    {line}\n" for line in body.splitlines())


@pytest.mark.parametrize(("body", "closed"), [
    # another text ran on the cursor on every way since this one last did (task_complex_module.py:5255)
    (OTHER + HOLED + RUN, True), (_in(OTHER + HOLED + RUN), True), (_in(HOLED + OTHER + RUN), True),
    (_in(RUN.replace("varMap", "{':x': 'lost', ':a': b}") + OTHER + HOLED + RUN), True),
    # a loop that runs this text alone keeps the bind of the turn before, though another ran before the loop
    (OTHER + _in(HOLED + RUN), False), (_in(HOLED + RUN), False),
    # nothing is known of the run before the def's first
    (HOLED + RUN, False), (_in(HOLED + RUN + OTHER), False),
    # on some ways only
    ("if a:\n    " + OTHER + HOLED + RUN, False), (_in("if a:\n    " + OTHER + HOLED + RUN), False),
    # the same text again after the other
    (OTHER + RUN.replace("varMap", "{':x': 'lost', ':a': b}") + HOLED + RUN, False),
    # a run that may not have happened, on another cursor, or a call that may run this text
    ("a and " + OTHER + HOLED + RUN, False), (OTHER.replace("self.cur", "held.cur") + HOLED + RUN, False),
    ("try:\n    " + OTHER + "except Exception:\n    pass\n" + HOLED + RUN, False),
    (OTHER + "given(a)\n" + HOLED + RUN, False), ("given(a)\n" + OTHER + HOLED + RUN, True),
    (OTHER + "print(a)\nb = self.cur.fetchone()\n" + HOLED + RUN, True),
    # what a with enters and leaves by is no written call
    (OTHER + "with given:\n    pass\n" + HOLED + RUN, False), ("with given:\n    pass\n" + OTHER + HOLED + RUN, True),
    ("with given:\n    " + OTHER + HOLED + RUN, False), (_in(OTHER + HOLED + RUN, "with given:\n"), True),
    (OTHER + _in(HOLED + RUN, "with given:\n"), False), (OTHER + HOLED + RUN + "with given:\n    pass\n", True),
    (OTHER + "self.cur = a\n" + HOLED + RUN, False), (OTHER + "self.cur.prepare(S)\n" + HOLED + RUN, False),
])  # fmt: skip
def test_a_way_with_no_store_is_refused_where_another_statement_ran_between(body, closed) -> None:  # type: ignore[no-untyped-def]
    """The driver keeps a bind's value where a cursor runs one text twice in a row, so a run with none of its own may
    write the last one's; past another text it refuses, on an assumed key."""
    assert _said(body) == (["done"], closed, REFUSED if closed else ())


def test_the_parts_of_a_name_that_is_longer_than_a_letter() -> None:
    from bamboo.codemap.panda.bindvalues import _part_of

    assert [_part_of(text, ":status") for text in ("a=:", "a=:sta", "a=:Sta", "a=:status", "a=:x", "a=:sta ", "a")] == [
        True, True, True, False, False, False, False]  # fmt: skip


MAP = "def make(self):\n    'what a command does'\n    return {'kill': {'doing': 'aborting', 'n': a}, 'stop': 1}\n"


@pytest.mark.parametrize(("read", "maker", "values", "closed"), [
    ("['kill']['doing']", MAP, ["aborting"], True), ("['stop']", MAP, [1], True),
    ("['kill']['doing']", MAP.replace("'stop': 1", "'kill': {'doing': 'late'}"), ["late"], True),  # the last one is it
    ("['kill']['n']", MAP, [], False), ("['kill']", MAP, [], False), ("['none']", MAP, [], False),
    # a key of the run's: any of its depth, and never a whole list
    ("[given]['doing']", MAP, ["aborting"], False), ("[given]['stop']", MAP, [], False),
    ("['kill'][given]", MAP, ["aborting"], False), ("[given]", MAP, [1], False), ("[given][a]", MAP, ["aborting"], False),
    ("[given]['doing']", MAP.replace("'stop': 1", "'stop': {'doing': 'late'}"), ["aborting", "late"], False),
    ("[given]['doing']", MAP.replace("'stop': 1", "'kill': {'doing': 'late'}"), ["late"], False),
    ("[given]['doing']", MAP.replace("'stop': 1", "given: {'doing': 'late'}"), [], False),
    ("[given]['doing']", MAP.replace("return", "m =") + "    return m\n", [], False),
    ("['kill']['doing']", MAP.replace("'stop': 1", "given: {}"), [], False),
    ("['kill']['doing']", MAP.replace("'stop': 1", "**a"), [], False),
    ("['kill']['doing']", MAP.replace("return", "m =") + "    return m\n", [], False),
    ("['kill']['doing']", MAP.replace("    return", "    if a:\n        return a\n    return"), [], False),
    ("['kill']['doing']", "@classmethod\n" + MAP, ["aborting"], True),
    ("['kill']['doing']", "@cached\n" + MAP, [], False), ("['kill']['doing']", "async " + MAP, [], False),
])  # fmt: skip
def test_an_entry_of_a_dict_a_call_gives(read, maker, values, closed) -> None:  # type: ignore[no-untyped-def]
    """``JediTaskSpec.commandStatusMap()["kill"]["doing"]`` (task_utils_module.py:1616 on pin b)."""
    assert _said(NEW + f"varMap[':x'] = self.make(){read}\n" + RUN, maker=maker) == (values, closed, ())


def test_an_entry_of_what_a_call_may_give_otherwise_is_not_read() -> None:
    into = Outcome(targets=(Target(DefKey(M, "P.make")),))
    body = NEW + "varMap[':x'] = self.make()['stop']\n" + RUN
    assert _said(body, maker=MAP, ways=(into,)) == ([1], True, ())
    assert _said(body, maker=MAP, ways=(into, Outcome(open="local-called"))) == ([], False, ())
    assert _said(body, maker=MAP, ways=(into, OWN)) == ([], False, ())
    assert _said(body, maker=MAP, ways=(into, Outcome(targets=(Target(DefKey(M, "P.f")),)))) == ([1], False, ())
    assert _said(NEW + "varMap[':x'] = given['stop']\n" + RUN) == ([], False, ())


@pytest.mark.parametrize(("body", "values"), [
    ("m = self.make()\n", ["aborting"]), ("m = self.make()\nm['kill']['doing'] = b\n", ["aborting"]),
    ("m = self.make()\nif a:\n    m = b\n", []), ("m = b\n", []), ("m, r = self.make(), 1\n", []),
    ("for m in self.make():\n    pass\n", []), ("m = self.make\n", []),
])  # fmt: skip
@pytest.mark.parametrize("key", ["given", "'kill'"])
def test_an_entry_of_a_dict_held_in_a_local_is_one_it_may_be(body, values, key) -> None:  # type: ignore[no-untyped-def]
    """``commandStatusMap[commandStr]["doing"]`` (task_complex_module.py:4511 on pin b): the dict may have been changed
    since, so the list is open by a constant key as well."""
    assert _said(body + NEW + f"varMap[':x'] = m[{key}]['doing']\n" + RUN, maker=MAP) == (values, False, ())


PICK = "s = 'done'\nif a:\n    s = 'dummy'\n" + NEW + "varMap[':x'] = 'none'\n"
ASKED = PICK + "if s != 'dummy':\n    varMap[':x'] = s\n" + RUN


@pytest.mark.parametrize(("body", "values"), [
    # task_complex_module.py:4523 on pin b
    (ASKED, ["none", "done"]), (ASKED.replace("s != 'dummy'", "s != 'done'"), ["none", "dummy"]),
    (ASKED.replace("    varMap[':x'] = s", "    if b:\n        varMap[':x'] = s"), ["none", "done"]),
    (ASKED.replace("    varMap[':x'] = s", "    r = s\n    varMap[':x'] = r"), ["none", "done"]),
    (ASKED.replace("    varMap[':x'] = s", "    if s != 'done':\n        varMap[':x'] = s"), ["none"]),
    # a test that is not that one
    *((ASKED.replace("s != 'dummy'", test), ["none", "done", "dummy"]) for test in (
        "s == 'dummy'", "b != 'dummy'", "s != b", "s != 'dummy' or b", "not s != 'dummy'", "s", "s != 'dummy' != b",
        "'dummy' != s.x", "s is not 'dummy'")),
    # the other arm, and past the if
    (ASKED.replace("    varMap[':x'] = s", "    pass\nelse:\n    varMap[':x'] = s"), ["none", "done", "dummy"]),
    (ASKED.replace("    varMap[':x'] = s", "    pass\nvarMap[':x'] = s"), ["done", "dummy"]),
    # bound again in the body, before the read or after it on an earlier turn
    (ASKED.replace("    varMap", "    s = 'dummy'\n    varMap"), ["none", "dummy"]),
    (ASKED.replace("    varMap[':x'] = s", "    for k in keys:\n        varMap[':x'] = s\n        s = 'dummy'"),
     ["none", "done", "dummy"]),
])  # fmt: skip
def test_a_name_asked_to_differ_from_a_constant_is_not_it(body, values) -> None:  # type: ignore[no-untyped-def]
    assert _said(body) == (values, True, ())


def test_an_if_around_a_nested_def_says_nothing_of_the_defs_own_name() -> None:
    body = "s = a\nif s != 'dummy':\n    def g():\n        s = 'dummy'\n        return s\n" + NEW + RUN
    fills, _, _ = _build(body)
    read = BindConstants(fills)
    returns = [one for one in ast.walk(read.flow.node_of(DefKey(M, "P.f"))) if isinstance(one, ast.Return)]
    (name,) = [one.value for one in returns if isinstance(one.value, ast.Name)]
    assert read._ruled_out(name) == []


def test_what_is_ruled_out_is_what_python_says_is_equal() -> None:
    pick = "s = 1\nif a:\n    s = '1'\nif b:\n    s = True\n" + NEW + "varMap[':x'] = None\n"
    assert _said(pick + "if s != 1:\n    varMap[':x'] = s\n" + RUN) == ([None, "1"], True, ())


def test_a_key_of_another_case_leaves_the_list_open() -> None:
    """The driver takes ``:X`` and ``:x`` for one bind; which was given last is not read."""
    assert _said(NEW + "varMap[':X'] = a\nvarMap[':x'] = 'done'\n" + RUN) == (["done"], False, ())
    assert _said(NEW + "varMap['X'] = a\nvarMap[':x'] = 'done'\n" + RUN) == (["done"], False, ())
    assert _said("self.cur.execute(S, {':x': 'done', ':X': a})\n") == (["done"], False, ())
    assert _said("self.cur.execute(S, {':X': a, ':x': 'done'})\n") == (["done"], False, ())
    assert _said(NEW + "varMap[':Xy'] = a\nvarMap[':x'] = 'done'\n" + RUN) == (["done"], True, ())


def test_another_run_whose_texts_are_not_all_read_is_no_other_text() -> None:
    assert _said(OTHER + HOLED + RUN, complete=False) == (["done"], False, ())
    assert _said(OTHER + HOLED + RUN, first=TEXT) == (["done"], False, ())


def test_a_callee_that_may_run_a_statement_counts_as_one_unseen() -> None:
    quiet, runs = "def make(self):\n    print(1)\n", "def make(self):\n    self.cur.execute(S, {})\n"
    assert _said(OTHER + "self.make()\n" + HOLED + RUN, maker=quiet) == (["done"], True, REFUSED)
    fills, asked, _ = _build(OTHER + "self.make()\n" + HOLED + RUN, maker=runs)
    said = [BindConstants(fills).of(one, ":x") for one in asked]
    assert not any(one.closed for one in said)


def test_what_else_leaves_a_list_open_is_not_undone() -> None:
    assert _said(OTHER + HOLED + "held.append(varMap)\n" + RUN) == (["done"], False, ())
    assert _said(OTHER + HOLED + "b = varMap\n" + RUN) == (["done"], False, ())
    assert _said(NEW + BEGUN + ADDED + "b = varMap\n" + RUN) == (["done"], False, ())


def _write(statement: Any, bind: str, before: Any) -> W.Write:
    span = statement.key.site
    return W.Write(span, None, None, None, "update", W.WriteValue("runtime", bind=bind, bind_values=before),
                   statement=statement.key)  # type: ignore[arg-type]  # fmt: skip


def _c(*values: str) -> tuple[E.Constant, ...]:
    return tuple(E.Constant(one, "str") for one in values)


def test_a_value_only_the_set_froms_say_is_told_and_not_written() -> None:
    """The Write is no longer known to write it, and it is not ruled out either."""
    fills, asked, _ = _build(NEW + "varMap[':x'] = 'done' if given else a\n" + RUN)
    read = BindConstants(fills)
    span = asked[-1].key.site.span
    for closed in (False, True):  # whether or not the SetFroms closed it
        writes = [_write(asked[-1], ":x", W.BindValues(_c("done", "failed"), closed))] * 2
        found, counts, unsaid = with_fill_values(writes, read)
        assert [one.value.bind_values for one in found] == [W.BindValues(_c("done"), False, "fills")] * 2
        assert counts == {"open": 2, "open with a value of the SetFroms not said": 2,
                          "values of the SetFroms not said": 2}  # fmt: skip
        assert unsaid == [Unsaid(span.module.path, span.line, ":x", _c("failed"), False)]
    said = movers.values_of(found[0])
    assert said.may_write("done") is True and said.may_write("failed") is None and not said.closed


def test_a_whole_list_that_lacks_a_value_of_the_set_froms_is_told_as_such() -> None:
    fills, asked, _ = _build(NEW + "varMap[':x'] = 'done'\n" + RUN)
    (out,), counts, unsaid = with_fill_values(
        [_write(asked[-1], ":x", W.BindValues(_c("failed"), False))], BindConstants(fills))  # fmt: skip
    assert out.value.bind_values == W.BindValues(_c("done"), True, "fills")
    assert counts == {"closed": 1, "open with a value of the SetFroms not said": 0, "values of the SetFroms not said": 1}
    assert [(one.bind, one.values, one.closed) for one in unsaid] == [(":x", _c("failed"), True)]


def test_a_write_the_set_froms_say_nothing_of_has_what_the_stores_say() -> None:
    fills, asked, _ = _build(NEW + "varMap[':x'] = 'done'\n" + RUN)
    read = BindConstants(fills)
    writes = [_write(asked[-1], ":x", None), _write(asked[-1], ":a", None),
              replace(_write(asked[-1], ":x", None), statement=None)]  # fmt: skip
    found, _, unsaid = with_fill_values(writes, read)
    assert found[0].value.bind_values == W.BindValues(_c("done"), True, "fills")
    assert found[1].value.bind_values == W.BindValues((), False, "fills")
    assert found[2] is writes[2] and unsaid == []


def test_a_closed_list_says_the_keys_it_rests_on() -> None:
    fills, asked, _ = _build(OTHER + HOLED + RUN)
    (out,), _, _ = with_fill_values([_write(asked[-1], ":x", W.BindValues(_c("done"), True))], BindConstants(fills))
    assert out.value.bind_values.premises == REFUSED
    said = movers.values_of(out)
    assert said.closed and [key for key, _ in said.premises] == [movers.RUNNER_READS_ONLY, *REFUSED]
    assert set(REFUSED) <= set(movers.PREMISE_TEXTS)


def test_the_marks_are_an_open_lists_and_the_keys_a_closed_ones() -> None:
    for wrong in ({"closed": True, "kept": _c("a")}, {"closed": False, "kept": _c("b")},
                  {"closed": False, "premises": REFUSED}):  # fmt: skip
        with pytest.raises(ValueError):
            W.BindValues(_c("a"), **wrong)  # type: ignore[arg-type]


def test_a_bind_in_a_where_carries_what_its_closed_list_rests_on() -> None:
    from tests.test_panda_movers import _TABLE, _verdict

    listed = W.BindValues(_c("sent"), True, "fills", (), REFUSED)
    got = _verdict(_TABLE + "jobStatus=:s", "running", {":s": listed})
    assert got.value is False and [key for key, _ in got.premises] == [movers.RUNNER_READS_ONLY, *REFUSED]


@pytest.mark.parametrize("listed", [
    W.BindValues(_c("done", "failed"), False, "fills", _c("failed")), W.BindValues(_c("done"), True, "fills", (), REFUSED),
    W.BindValues((), False, "fills"), W.BindValues(_c("done"), True),
])  # fmt: skip
def test_the_marks_are_written_read_back_and_fit_the_schema(listed) -> None:  # type: ignore[no-untyped-def]
    from tests.test_codemap_expr_json import _validator

    fills, asked, _ = _build(NEW + RUN)
    write = replace(_write(asked[-1], ":x", listed), scope=DefKey(M, "P.f"))
    said = json.loads(json.dumps(W.write_json(write)))
    assert W.write_from_json(said).value == write.value
    assert not list(_validator("WriteValue").iter_errors(said["value"]))
    held = said["value"]["bind_values"]
    assert ("kept" in held, "premises" in held) == (bool(listed.kept), bool(listed.premises))
    held["more"] = 1
    with pytest.raises(KeyFormError):
        W.write_from_json(said)
