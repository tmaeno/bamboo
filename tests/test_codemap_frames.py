"""core.frames: a traceback frame placed in the corpus (spec 1.3 v0.45.16; design_frames d2, the auditor's R1204 /
R1205): the path classes in order, the version check (text and printed name), the statement and the scope of the
code object whose name matched, and the ambiguous answers that pick none."""

import sys
import traceback
from pathlib import Path

import pytest

from bamboo.codemap.core import frames as F
from bamboo.codemap.core.flowview import read_pin
from bamboo.codemap.core.keys import ClassBody, DefKey, ModuleBody

#: probe_frames.py (design_frames d2 1): each case raises in boom() from another kind of code object.
PROBE = '''import sys, traceback

def boom(*a, **k):
    raise ValueError("x")

def deco(f):
    return f

def case_decorator():
    @deco(boom())
    def inner():
        pass

def case_default():
    def inner(x=boom()):
        pass

def case_first_iterable():
    return [y for y in boom()]

def case_element():
    return [boom(y) for y in range(1)]

def case_genexpr():
    return list(boom(y) for y in range(1))

def case_class_body():
    class Inner:
        z = boom()

def case_lambda():
    f = lambda: boom()
    f()

class C:
    def meth(self):
        boom()

def case_method():
    C().meth()

def case_multiline():
    return boom(
        1,
        boom(2))
'''

#: One-line forms (R1204 2, R1205): two statements of one code object at a line, two lambdas, two comprehensions.
FORMS = '''def f(c, g, h):
    if c(): g()
    a = g(); b = h()
    x = (lambda: g(), lambda: h())
    y = [g(i) for i in c()] + [h(j) for j in c()]
    return y

def k():
    return
'''

#: (line, printed name) -> (the statement's line, the scope, the comprehensions' lines).
EXPECTED = {
    (10, "case_decorator"): (11, "case_decorator", ()),  # the decorated `def inner`, run by the enclosing code
    (15, "case_default"): (15, "case_default", ()),  # a default runs in the enclosing code
    (19, "case_first_iterable"): (19, "case_first_iterable", ()),  # the first iterable too
    (22, "<listcomp>"): (22, "case_element", (22,)),
    (22, "case_element"): (22, "case_element", ()),
    (25, "<genexpr>"): (25, "case_genexpr", (25,)),
    (25, "case_genexpr"): (25, "case_genexpr", ()),
    (28, "case_class_body"): (28, "case_class_body", ()),  # the `class` line runs in the enclosing code
    (29, "Inner"): (29, ("class", "case_class_body.<locals>.Inner"), ()),
    (32, "<lambda>"): (32, "case_lambda.<locals>.<lambda>", ()),
    (33, "case_lambda"): (33, "case_lambda", ()),
    (37, "meth"): (37, "C.meth", ()),
    (40, "case_method"): (40, "case_method", ()),
    (45, "case_multiline"): (43, "case_multiline", ()),  # a multi-line call: the `return` at 43
}

DISTRIBUTIONS = [
    {"system": "panda", "distribution": "panda-server", "packages": ["pkg"]},
    {"system": "panda", "distribution": "panda-common", "packages": ["pandacommon"]},
]


@pytest.fixture()
def pin(tmp_path: Path) -> Path:
    root = tmp_path / "pin"
    files = {
        "pkg/__init__.py": "",
        "pkg/probe.py": PROBE,
        "pkg/forms.py": FORMS,
        "pkg/tests/test_x.py": "x = 1\n",
        "pkg/native.pyx": "def f():\n    pass\n",
        "pkg/b.py": "b = 1\n",
        "pkg/a/__init__.py": "",
        "pkg/a/pkg/b.py": "b = 2\n",
        "pandacommon/__init__.py": "",
        "pandacommon/pandautils/__init__.py": "",
        "pandacommon/extra.py": "e = 1\n",
    }
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return root


@pytest.fixture()
def frames(pin: Path) -> F.FrameIndex:
    return F.FrameIndex.of(read_pin(pin, DISTRIBUTIONS), pin, DISTRIBUTIONS)


def _line(pin: Path, file: str, line: int) -> str:
    return (pin / file).read_text().splitlines()[line - 1]


def _scope_name(scope: object) -> object:
    if isinstance(scope, ClassBody):
        return ("class", scope.cls.qualname)
    if isinstance(scope, ModuleBody):
        return "<module>"
    assert isinstance(scope, DefKey)
    return scope.qualname


@pytest.mark.parametrize(("line", "name"), sorted(EXPECTED))
def test_probe_statement_and_scope(frames: F.FrameIndex, pin: Path, line: int, name: str) -> None:
    got = frames.place("/srv/x/site-packages/pkg/probe.py", line, name, _line(pin, "pkg/probe.py", line))
    assert isinstance(got, F.FramePlaced), got
    stmt_line, scope, code = EXPECTED[(line, name)]
    assert (got.stmt.line, _scope_name(got.scope), tuple(one.line for one in got.code)) == (stmt_line, scope, code)
    assert got.premises == (F.FRAME_CODE_ON_DISK, F.CPYTHON311_FRAME_FORM)


@pytest.mark.skipif(sys.version_info[:2] != (3, 11), reason="CPython 3.11's frames (3.12 inlines comprehensions)")
def test_probe_frames_as_cpython_prints_them(frames: F.FrameIndex, pin: Path) -> None:
    """The frames this interpreter itself prints for each case are the ones EXPECTED places (probe_frames.out)."""
    path = pin / "pkg" / "probe.py"
    namespace: dict = {}
    exec(compile(PROBE, str(path), "exec"), namespace)
    seen = set()
    for case in sorted(name for name in namespace if name.startswith("case_")):
        with pytest.raises(ValueError) as raised:
            namespace[case]()
        for frame in traceback.extract_tb(raised.value.__traceback__):
            if frame.filename != str(path) or frame.name == "boom":
                continue
            key = (frame.lineno or 0, frame.name)
            seen.add(key)
            got = frames.place(frame.filename, key[0], frame.name, frame.line or "")
            assert isinstance(got, F.FramePlaced), (key, got)
            stmt_line, scope, code = EXPECTED[key]
            assert (got.stmt.line, _scope_name(got.scope), tuple(one.line for one in got.code)) == (stmt_line, scope,
                                                                                                    code)  # fmt: skip
    assert seen == set(EXPECTED)  # every frame CPython printed is a case, and every case was printed


def test_one_line_forms(frames: F.FrameIndex, pin: Path) -> None:
    def at(line: int, name: str) -> F.FrameAnswer:
        return frames.place("/srv/x/pkg/forms.py", line, name, _line(pin, "pkg/forms.py", line))

    assert at(2, "f") == F.FrameNotPlaced(F.AMBIGUOUS, "line")  # `if c(): g()`: the If and the body's Expr
    assert at(3, "f") == F.FrameNotPlaced(F.AMBIGUOUS, "line")  # `a = g(); b = h()`
    assert at(4, "<lambda>") == F.FrameNotPlaced(F.AMBIGUOUS, "name")  # two lambdas: two scopes
    placed = at(5, "<listcomp>")  # two comprehensions in one statement: placed, both listed
    text = _line(pin, "pkg/forms.py", 5)
    assert isinstance(placed, F.FramePlaced)
    assert (placed.stmt.line, _scope_name(placed.scope), [one.col for one in placed.code]) == (
        5, "f", [text.index("["), text.rindex("[")])  # fmt: skip
    assert at(9, "f") == F.FrameNotPlaced(F.OTHER_VERSION, "name")  # `return` equal by chance, in k


@pytest.mark.parametrize(
    ("path", "answer"),
    [
        ("/srv/x/lib/python3.11/site-packages/pkg/native.pyx", ("unread-in-package", "not-python")),
        ("/srv/x/pkg/tests/test_x.py", ("unread-in-package", "test")),
        ("/srv/x/pandacommon/extra.py", ("unread-in-package", "left-out")),
        ("/srv/x/pkg/missing.py", ("unread-in-package", "not-in-pin")),
        ("/srv/x/pkg/a/pkg/b.py", ("ambiguous", "path")),
        ("/srv/x/lib/python3.11/site-packages/rucio/client/didclient.py", ("library", "site-packages")),
        ("/usr/lib/python3/dist-packages/yaml/loader.py", ("library", "site-packages")),
        ("/build/src/oracledb/impl/thick/cursor.pyx", ("library", "compiled")),
        ("/usr/lib/python3.11/json/decoder.py", ("library", "stdlib")),
        ("/usr/lib64/python3.11/json/decoder.py", ("library", "stdlib")),
        ("<frozen importlib._bootstrap>", ("library", "stdlib")),
        ("<string>", ("other", "")),
        ("/opt/panda/bin/panda_server-makeSlsXml.exe", ("other", "")),
        ("/srv/x/pkg/../../etc/x.py", ("other", "")),  # leaves the package: no candidate
        ("/srv/x/lib/python3.11/site-packages/../../x.py", ("other", "")),  # the file it names is no library's
        ("/srv/x/pkg/Probe.py", ("unread-in-package", "not-in-pin")),  # the case differs: the pin has no such file
    ],
)
def test_path_classes(frames: F.FrameIndex, path: str, answer: tuple) -> None:
    assert frames.place(path, 1, "f", "x") == F.FrameNotPlaced(*answer)


@pytest.mark.parametrize("path", ["/srv/x/pkg//probe.py", "/srv/x/pkg/./probe.py", "/srv/x/pkg/sub/../probe.py",
                                  "/srv/x/pkg/../pkg/probe.py"])  # fmt: skip
def test_a_path_spelled_oddly_names_its_file(frames: F.FrameIndex, pin: Path, path: str) -> None:
    """R1206: "//", "/./" and "x/.." are folded as the file system folds them, so a real file is placed, not refused."""
    got = frames.place(path, 37, "meth", _line(pin, "pkg/probe.py", 37))
    assert isinstance(got, F.FramePlaced) and got.stmt.line == 37


def test_an_index_of_another_pin_is_refused(pin: Path) -> None:
    """A file the pin holds and read_pin reads, missing from the index: the index is not this pin's -- raised, not
    answered."""
    other = F.FrameIndex(read_pin(pin / "nowhere", DISTRIBUTIONS), pin, ["pkg"])
    with pytest.raises(ValueError, match="not this pin's index"):
        other.place("/srv/x/pkg/probe.py", 37, "meth", "boom()")


def test_version_checks(frames: F.FrameIndex, pin: Path) -> None:
    path = "/srv/x/pkg/probe.py"
    assert frames.place(path, 37, "meth", "") == F.FrameNotPlaced(F.NO_SOURCE)
    assert frames.place(path, 999, "meth", "boom()") == F.FrameNotPlaced(F.OTHER_VERSION, "no-such-line")
    assert frames.place(path, 37, "meth", "boom(1)") == F.FrameNotPlaced(F.OTHER_VERSION, "text")
    assert frames.place(path, 37, "C.meth", "boom()") == F.FrameNotPlaced(F.OTHER_VERSION, "name")
    placed = frames.place(path, 37, "meth", "   boom()  ")  # stripped both sides, as traceback prints it
    assert isinstance(placed, F.FramePlaced) and placed.stmt.line == 37


def test_a_library_path_is_decided_before_the_source() -> None:
    """The querier's Cython frame: a qualified name and no source line is library compiled, not no-source."""
    empty = F.FrameIndex(read_pin(Path("/nonexistent"), []), Path("/nonexistent"), ["pkg"])
    got = empty.place("<ROOT>/impl/thick/cursor.pyx", 263, "oracledb.thick_impl.ThickCursorImpl.execute", "")
    assert got == F.FrameNotPlaced(F.LIBRARY, "compiled")


def test_closed_reasons() -> None:
    with pytest.raises(ValueError):
        F.FrameNotPlaced("outside-corpus")
    with pytest.raises(ValueError):
        F.FrameNotPlaced(F.LIBRARY, "vendored")
    assert set(F.DETAILS) == {"ambiguous", "unread-in-package", "library", "other", "other-version", "no-source"}
    assert set(F.PREMISE_TEXTS) == {"frame-code-on-disk", "cpython311-frame-form"}


def test_readers_import_it_from_the_views() -> None:
    from bamboo.codemap.core import view as core_view
    from bamboo.codemap.panda import view as panda_view

    for name in ("FrameIndex", "FramePlaced", "FrameNotPlaced"):
        assert getattr(panda_view, name) is getattr(core_view, name) is getattr(F, name)
