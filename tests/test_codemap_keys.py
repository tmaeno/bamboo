"""The map's keys and its definition index -- ``codemap.core.keys`` and ``codemap.core.corpus`` (spec v0.6 section 1)."""

from __future__ import annotations

import ast
import textwrap

import pytest

from bamboo.codemap.core import keys as K
from bamboo.codemap.core.corpus import DefIndex, NotFound, read_modules

SERVER = K.Corpus("panda", "panda-server")
MOD = K.Module(SERVER, "pandaserver/taskbuffer/JobSpec.py")
OTHER = K.Module(K.Corpus("panda", "panda-common"), "pandacommon/pandalogger/PandaLogger.py")


def _index(text: str, module: K.Module = MOD) -> DefIndex:
    return read_modules([(module, textwrap.dedent(text).encode())])


def _by_qualname(index: DefIndex) -> dict[tuple[str, int], K.DefKey]:
    return {(key.qualname, key.ordinal): key for key in index.records}


# --- keys ---------------------------------------------------------------------------------------------------------

SPAN = K.Span(MOD, 3, 4, 3, 19)
CLS = K.DefKey(MOD, "JobSpec")
EVERY_KEY: list[tuple[K.Key, str]] = [
    (SERVER, "Corpus"),
    (MOD, "Module"),
    (SPAN, "Span"),
    (K.DefKey(MOD, "JobSpec.__getattribute__"), "DefKey"),
    (K.ModuleBody(MOD), "ModuleBody"),
    (K.ClassBody(CLS), "ClassBody"),
    (K.SiteKey(SPAN, "operator:__mul__"), "SiteKey"),
    (K.ArmKey(SPAN, "handler", 2), "ArmKey"),
    (K.Binding(SPAN, "tmpLog"), "Binding"),
    (K.Exit("return", stmt=SPAN), "Exit"),
    (K.Exit("fall_off", def_=CLS), "Exit"),
    (K.OutsideType("logging.Logger"), "OutsideType"),
    (K.AttributeKey(CLS, "jobStatus"), "AttributeKey"),
    (K.AttributeKey(OTHER, "logger"), "AttributeKey"),
    (K.AttributeKey(K.OutsideType("builtins.dict"), "get"), "AttributeKey"),
    (K.FileLine(SERVER, "templates/systemd/panda_httpd.service", 11), "FileLine"),
]


@pytest.mark.parametrize("key, kind", EVERY_KEY)
def test_every_key_reads_back_from_its_json_with_and_without_the_modules_table(key, kind):
    assert K.from_json(K.to_json(key), kind) == key
    table = K.ModuleTable()
    written = K.to_json(key, table)
    assert K.from_json(written, kind, K.ModuleTable.from_json(table.to_json())) == key


def test_a_module_is_written_once_in_the_table_and_by_its_number_in_a_key():
    table = K.ModuleTable()
    first = K.to_json(K.SiteKey(SPAN, "call"), table)
    second = K.to_json(K.DefKey(MOD, "JobSpec.pack"), table)
    assert first["span"]["module"] == second["module"] == 0
    assert table.to_json() == [{"corpus": {"system": "panda", "distribution": "panda-server"}, "path": MOD.path}]
    with pytest.raises(K.KeyFormError):
        K.from_json(first, "SiteKey")  # a number with no table


def test_a_scope_and_an_owner_are_told_apart_by_their_fields():
    for scope in (K.ModuleBody(MOD), K.ClassBody(CLS), CLS):
        assert K.from_json(K.to_json(scope), "Scope") == scope
    for owner in (CLS, MOD, K.OutsideType("logging.Logger")):
        assert K.from_json(K.to_json(owner), "Owner") == owner


@pytest.mark.parametrize(
    "value, kind",
    [
        ({"module": {"corpus": {"system": "panda", "distribution": "x"}, "path": "a.py"}, "qualname": "f"}, "DefKey"),
        ({"system": "panda", "distribution": "x", "version": "88de65c7"}, "Corpus"),  # no version in a key (spec 1.5)
        ({"span": K.to_json(SPAN), "kind": "called"}, "SiteKey"),
        ({"stmt": K.to_json(SPAN), "part": "else", "index": 0}, "ArmKey"),
        ({"stmt": K.to_json(SPAN), "kind": "fall_off"}, "Exit"),
        ({"fqname": "builtins.dict", "name": "x"}, "OutsideType"),
    ],
)
def test_json_that_is_no_key_form_is_refused(value, kind):
    with pytest.raises(K.KeyFormError):
        K.from_json(value, kind)


def test_a_span_counts_lines_from_1_and_byte_columns_from_0():
    with pytest.raises(K.KeyFormError):
        K.Span(MOD, 0, 0, 1, 1)
    with pytest.raises(K.KeyFormError):
        K.Span(MOD, 3, 9, 3, 4)
    assert K.Span(MOD, 3, 9, 4, 0).end_line == 4


@pytest.mark.parametrize(
    "key, full, short",
    [
        (MOD, "pandaserver/taskbuffer/JobSpec.py", "JobSpec.py"),
        (SPAN, "pandaserver/taskbuffer/JobSpec.py:3:4-3:19", "JobSpec.py:3"),
        (K.DefKey(MOD, "JobSpec.__getattribute__"), f"{MOD.path}::JobSpec.__getattribute__", "JobSpec.__getattribute__"),
        (K.DefKey(MOD, "main.<locals>.FinisherThr.run", 2), f"{MOD.path}::main.<locals>.FinisherThr.run#2", "FinisherThr.run#2"),
        (K.DefKey(MOD, "f.<locals>.g"), f"{MOD.path}::f.<locals>.g", "g"),
        (K.DefKey(MOD, "f"), f"{MOD.path}::f", "f"),
        (K.ModuleBody(MOD), f"{MOD.path}::<module>", "JobSpec.py::<module>"),
        (K.SiteKey(SPAN, "call"), f"{MOD.path}:3:4-3:19/call", "JobSpec.py:3 call"),
        (K.ArmKey(SPAN, "case", 1), f"{MOD.path}:3:4-3:19/case[1]", "JobSpec.py:3/case[1]"),
        (K.AttributeKey(CLS, "jobStatus"), f"{MOD.path}::JobSpec.jobStatus", "JobSpec.jobStatus"),
        (K.OutsideType("logging.Logger"), "logging.Logger", "Logger"),
    ],
)
def test_display_names_a_key_uniquely_in_full_and_briefly_in_short(key, full, short):
    assert K.display(key, "full") == full
    assert K.display(key, "short") == short


def test_display_takes_only_the_listed_forms():
    with pytest.raises(K.KeyFormError):
        K.display(MOD, "long")


def test_node_id_is_opaque_the_same_for_equal_keys_and_takes_the_stamps_version():
    one, same = K.DefKey(MOD, "JobSpec.pack"), K.DefKey(K.Module(SERVER, MOD.path), "JobSpec.pack")
    assert K.node_id(one) == K.node_id(same)
    assert K.node_id(one).startswith("cm:DefKey:") and len(K.node_id(one)) == len("cm:DefKey:") + 32
    assert K.node_id(one) != K.node_id(K.DefKey(MOD, "JobSpec.pack", 1))
    s, a = K.node_id(one, {SERVER: "88de65c7"}), K.node_id(one, {SERVER: "8ba70531"})
    assert len({K.node_id(one), s, a}) == 3
    assert K.node_id(one, {OTHER.corpus: "0.1.11"}) == K.node_id(one)  # a version of a corpus the key does not name


# --- the definition index ----------------------------------------------------------------------------------------

NESTED = """
    import typing

    def main():
        class FinisherThr:
            def run(self):
                return lambda: 1

        def helper():
            pass

    class JobSpec:
        cut = staticmethod(lambda x: x[:10])

        def __getattribute__(self, name):
            return name

        class Inner:
            pass
"""


def test_qualnames_are_pep_3155s_with_locals_inside_a_function():
    index = _index(NESTED)
    names = {key.qualname for key in index.records}
    assert names == {
        "main", "main.<locals>.FinisherThr", "main.<locals>.FinisherThr.run",
        "main.<locals>.FinisherThr.run.<locals>.<lambda>", "main.<locals>.helper",
        "JobSpec", "JobSpec.<lambda>", "JobSpec.__getattribute__", "JobSpec.Inner",
    }  # fmt: skip


def test_parent_and_cls_say_the_enclosing_scope_and_the_class_a_body_belongs_to():
    index = _index(NESTED)
    by = _by_qualname(index)
    spec, run, inner = by[("JobSpec", 0)], by[("main.<locals>.FinisherThr.run", 0)], by[("JobSpec.Inner", 0)]
    assert index.records[spec].parent == K.ModuleBody(MOD) and index.records[spec].cls is None
    thr = by[("main.<locals>.FinisherThr", 0)]
    assert index.records[run].parent == K.ClassBody(thr) and index.records[run].cls == thr
    assert index.records[inner].cls == spec  # a class in a class body: cls is the outer class (spec v0.6 1.1)
    assert index.records[by[("main.<locals>.helper", 0)]].parent == by[("main", 0)]
    lam = index.records[by[("main.<locals>.FinisherThr.run.<locals>.<lambda>", 0)]]
    assert lam.kind == "lambda" and lam.name == "<lambda>" and lam.parent == run and lam.binding == "bound"


def test_a_lambda_in_a_decorator_a_default_or_a_comprehension_is_the_enclosing_scopes():
    index = _index(
        """
        def deco(f):
            return f

        @deco(lambda: 0)
        def f(x=lambda: 1):
            return [lambda: y for y in x]
        """
    )
    names = sorted((key.qualname, key.ordinal) for key in index.records)
    assert names == [("<lambda>", 0), ("<lambda>", 1), ("deco", 0), ("f", 0), ("f.<locals>.<lambda>", 0)]


def test_ordinals_follow_source_order_and_bindings_say_which_definition_the_name_holds():
    index = _index(
        """
        from typing import overload

        @overload
        def clean(x: int) -> int: ...
        @overload
        def clean(x: str) -> str: ...
        def clean(x):
            return x

        if FLAG:
            def pick():
                return 1
        else:
            def pick():
                return 2

        class Cursor:
            @property
            def arraysize(self):
                return 1

            @arraysize.setter
            def arraysize(self, value):
                pass

        def late():
            pass

        if FLAG:
            def late():
                pass
        """
    )
    by = _by_qualname(index)
    clean = [index.records[by[("clean", n)]] for n in range(3)]
    assert [one.binding for one in clean] == ["replaced", "replaced", "bound"]  # the stubs come before the body
    assert [index.records[by[("pick", n)]].binding for n in range(2)] == ["alternative", "alternative"]
    getter, setter = (index.records[by[("Cursor.arraysize", n)]] for n in range(2))
    assert (getter.accessor, setter.accessor) == ("getter", "setter")
    assert getter.binding == setter.binding == "bound"  # the setter extends the property, not replaces it
    assert [index.records[by[("late", n)]].binding for n in range(2)] == ["alternative", "alternative"]


def test_each_definitions_key_is_set_on_its_node():
    index = _index(NESTED)
    tree = index.trees[MOD]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            record = index.record_of(node)
            assert record is not None and record.span.line == node.lineno and record.span.col == node.col_offset


def test_def_at_gives_the_innermost_definition_and_a_decorators_line_is_the_enclosing_scopes():
    index = _index(
        """
        import functools

        @functools.lru_cache(maxsize=None)
        def get(x):
            y = x
            return y

        class JobSpec:
            mode = 1

            def pack(self):
                return 2
        """
    )
    by = _by_qualname(index)
    assert index.def_at(MOD.path, 5) == by[("get", 0)]
    assert index.def_at(MOD.path, 4) == K.ModuleBody(MOD)  # the decorator: the def statement runs in the module
    assert index.def_at(MOD.path, 10) == by[("JobSpec", 0)]
    assert index.def_at(MOD.path, 13) == by[("JobSpec.pack", 0)]
    assert index.def_at(MOD.path, 2) == K.ModuleBody(MOD)
    installed = "/opt/panda/lib/python3.11/site-packages/" + MOD.path
    assert index.def_at(installed, 13, prefixes=["/opt/panda/lib/python3.11/site-packages/"]) == by[("JobSpec.pack", 0)]
    assert index.def_at("/usr/lib/python3.11/json/decoder.py", 3) == NotFound("outside-corpus")
    assert index.def_at(MOD.path, 99) == NotFound("no-such-line")


def test_stmt_at_gives_the_innermost_statement_holding_the_line():
    index = _index(
        """
        def get(x):
            if x:
                y = (x +
                     1)
            return y
        """
    )
    assert index.stmt_at(MOD.path, 5) == K.Span(MOD, 4, 8, 5, 15)
    assert index.stmt_at(MOD.path, 3) == K.Span(MOD, 3, 4, 5, 15)
    assert index.stmt_at(MOD.path, 6) == K.Span(MOD, 6, 4, 6, 12)
