"""The places a line names of the frames above its print (callerline): over the map's own reading of a small module, the
same place written several ways, and the forms that say nothing."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import Module
from bamboo.codemap.core.texts import HoleKey
from bamboo.codemap.core.view import Sites
from bamboo.querier.callerline import CallerLines, Place
from tests.codemap_roots import FIXTURE, fixture_roots

M = Module(FIXTURE, "pkg/m.py")
IMPORTS = "import inspect\nimport os\nimport sys\nlog = None\n"
HELPER = """\
def place():
    frame = sys._getframe(2)
    return f"{frame.f_code.co_name}:{os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno}"
"""
HELD = "def tell(key):\n    by = place()\n    log.debug(f'by={by} {key}')\n"
IN_PLACE = """\
def tell(key):
    one = sys._getframe(1)
    two = sys._getframe(2)
    said = f"{one.f_code.co_name}:{os.path.basename(one.f_code.co_filename)}:{one.f_lineno}"
    log.debug(f"by={said} via={two.f_code.co_name}:{os.path.basename(two.f_code.co_filename)}:{two.f_lineno} {key}")
"""


def _said(at: Path, source: str, *shown: str) -> dict[int, Place]:
    """What a line of the module's one log call says, where its holes show *shown*."""
    package = at / "pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "m.py").write_text(source)
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": package}), {}))
    flow = FlowView(calls.index)
    pin: Any = SimpleNamespace(flow=flow, sites=Sites(Builder(calls, calls.index).build(), calls.index, unheld={}))
    (call,) = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call) and ast.unparse(node.func) == "log.debug"]
    captures = {HoleKey("m", False, number): text for number, text in enumerate(shown)}
    placed: Any = SimpleNamespace(template=flow.expr_of(span_of(M, call.args[0])), captures=captures, sole=frozenset(captures))
    return CallerLines(pin).places_said(placed)


HELPERS = {
    "one-more-def": HELPER.replace("def place():", "def place():\n    return _place()\n\ndef _place():").replace("(2)", "(3)"),
    "as-it-is": HELPER,
    "f_back": HELPER.replace("sys._getframe(2)", "sys._getframe(1).f_back"),
    "currentframe": HELPER.replace("sys._getframe(2)", "inspect.currentframe().f_back.f_back"),
    "names-between": 'def place():\n    frame = sys._getframe()\n    up = frame.f_back.f_back\n    code = up.f_code\n'
                     '    file = os.path.basename(code.co_filename)\n    return code.co_name + ":" + file + f":{up.f_lineno}"\n',
    "handed-frame": 'def place():\n    return _said(sys._getframe(2))\n\ndef _said(frame):\n' + HELPER.split("\n")[-2] + "\n",
}  # fmt: skip


@pytest.mark.parametrize("helper", HELPERS.values(), ids=HELPERS)
def test_a_place_written_another_way_is_the_same(tmp_path: Path, helper: str) -> None:
    assert _said(tmp_path, IMPORTS + helper + HELD, "run:a_module.py:41", "7") == {1: Place("a_module.py", 41, "run")}


def test_the_whole_path_says_the_files_last_name(tmp_path: Path) -> None:
    helper = HELPER.replace("os.path.basename(frame.f_code.co_filename)", "frame.f_code.co_filename")
    assert _said(tmp_path, IMPORTS + helper + HELD, "run:/a/b/a_module.py:41", "7") == {1: Place("a_module.py", 41, "run")}


def test_two_frames_are_told_apart(tmp_path: Path) -> None:
    source = IMPORTS + IN_PLACE
    said = _said(tmp_path, source, "run:a.py:41", "outer", "b.py", "7", "9")
    assert said == {1: Place("a.py", 41, "run"), 2: Place("b.py", 7, "outer")}


def test_a_frame_shown_in_two_ways_is_not_said(tmp_path: Path) -> None:
    source = IMPORTS + IN_PLACE.replace("sys._getframe(2)", "sys._getframe(1)")
    assert _said(tmp_path / "1", source, "run:a.py:41", "run", "a.py", "41", "9") == {1: Place("a.py", 41, "run")}
    assert _said(tmp_path / "2", source, "run:a.py:41", "run", "b.py", "41", "9") == {}


@pytest.mark.parametrize("source, shown", [
    (IMPORTS + HELPER.replace("(2)", "(N)") + "N = 2\n" + HELD, "run:a.py:41"),
    (IMPORTS.replace("import sys", "from pkg import other as sys") + HELPER + HELD, "run:a.py:41"),
    (IMPORTS + HELPER.replace("    frame =", "    if log:\n        return 'x'\n    frame =") + HELD, "run:a.py:41"),
    (IMPORTS + HELPER + "    return 'x'\n" + HELD, "run:a.py:41"),
    (IMPORTS + HELPER + HELD, "a text"),
    (IMPORTS + HELPER.replace(":{frame.f_lineno}", "") + HELD, "run:a.py"),  # it shows no line
    (IMPORTS + HELPER + HELD.replace("    by = place()\n", "    by = place()\n    if key:\n        by = key\n"), "run:a.py:41"),
], ids=["a-name", "another-sys", "two-returns", "one-more-return", "not-a-place", "no-line", "two-values"])
def test_a_form_that_is_not_read_says_nothing(tmp_path: Path, source: str, shown: str) -> None:
    assert _said(tmp_path, source, shown, "7") == {}


def _shown(at: Path, source: str, *places: tuple[int, Place]) -> list[Any]:
    """What each hole of the module's one log call would show, for each of *places*, a frame's."""
    package = at / "pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "m.py").write_text(source)
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": package}), {}))
    flow = FlowView(calls.index)
    pin: Any = SimpleNamespace(flow=flow, sites=Sites(Builder(calls, calls.index).build(), calls.index, unheld={}))
    (call,) = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call) and ast.unparse(node.func) == "log.debug"]
    template: Any = flow.expr_of(span_of(M, call.args[0]))
    lines = CallerLines(pin)
    return [[lines.as_shown(part.value, up, place) for part in template.parts if hasattr(part, "value")] for up, place in places]


def test_a_place_is_written_as_the_print_would_show_it(tmp_path: Path) -> None:
    run = Place("a.py", 41, "run")
    for n, helper in enumerate(HELPERS.values()):
        assert _shown(tmp_path / f"h{n}", IMPORTS + helper + HELD, (1, run), (2, run)) == [["run:a.py:41", None], [None, None]]
    # shown in three holes, none says the place alone
    assert _shown(tmp_path / "x", IMPORTS + IN_PLACE, (1, run), (2, run)) == [["run:a.py:41", None, None, None, None], [None] * 5]
    assert _shown(tmp_path / "y", IMPORTS + HELPER + HELD, (1, Place("a.py", 41, None))) == [[None, None]]
