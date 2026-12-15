"""panda.loggers (M1 step 2, design 2.11 D4): the makers' facts table, and its agreement with core/callfacts'
LOGGER_MAKERS, the copy today's readers keep until M9; the Logger record (spec 11.1 v0.44) and its JSON."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from bamboo.codemap.core import callfacts
from bamboo.codemap.core import expr as E
from bamboo.codemap.core.keys import Binding, Module, SiteKey, Span
from bamboo.codemap.panda import loggers as L
from tests.codemap_roots import FIXTURE


def test_the_two_copies_name_the_same_makers_and_agree_on_what_both_say():
    """D4: the same maker names; for each, the wrapped logger's position, the first mark's position, keyword and
    kinds (absent / None), and whether it opens a file."""
    assert set(L.MAKERS) == set(callfacts.LOGGER_MAKERS)
    for name, facts in L.MAKERS.items():
        today = callfacts.LOGGER_MAKERS[name]
        assert facts.logger == today.logger, name
        assert facts.opens == today.opens, name
        if today.mark is None:
            assert facts.marks == (), name
            continue
        first = facts.marks[0]
        assert (first.position, first.keyword) == (today.mark.position, today.mark.keyword), name
        assert (facts.absent, facts.none) == (today.mark.absent, today.mark.none), name
    assert (L.STAMP, L.NO_MARK) == (callfacts.STAMP, callfacts.NO_MARK)


def test_a_table_maker_names_its_premises_and_an_in_corpus_maker_none():
    """Outside the corpus, the prefix form, the stamp's clock and the wrapped logger's name are premises of panda-common
    at the stamp's range; an in-corpus maker's are read from its body."""
    said = L.premises("LogWrapper")
    assert len(said) == 4 and all("panda-common's LogWrapper" in one for one in said)
    assert any("datetime.datetime.now" in one for one in said)
    assert L.premises("make_logger") and not any("time" in one for one in L.premises("make_logger"))
    for wrapper in ("LogWrapper", "make_logger"):  # R487: handed None, it prints nothing -- a premise of the range
        assert any("handed None as its logger, it prints nothing" in one for one in L.premises(wrapper)), wrapper
    assert [L.MAKERS[one].falls_back for one in ("MsgWrapper", "create_tagged_logger")] == [None, None]
    assert L.premises("MsgWrapper") == [] and L.premises("create_tagged_logger") == []
    for name, facts in L.MAKERS.items():
        assert facts.where in (L.CORPUS, L.TABLE), name
        assert (facts.where == L.TABLE) == facts.path.startswith("pandacommon/"), name
        if L.STAMP in (facts.absent, facts.none) and facts.where == L.TABLE:
            assert facts.clock, name


# --- the Logger record (spec 11.1 v0.44.4; M1 step 2b, R482) ---

_MODULE = Module(FIXTURE, "pkg/m.py")
_SITE = SiteKey(Span(_MODULE, 3, 4, 3, 40), "call")
_WRAPPED = SiteKey(Span(_MODULE, 1, 10, 1, 45), "call")
_OTHER = SiteKey(Span(_MODULE, 2, 10, 2, 45), "call")
_FIELDS = ("key", "kind", "name", "prefix", "wraps", "unread")


def _loggers() -> list[L.Logger]:
    """One of each shape the builder writes: a wrapper's mark with a hole and the separator, wrapping two loggers; a
    stamp's reader-built Call (span null, the maker call's site: spec 7.2 v0.44); makers that name a logger and mark
    nothing; a prefix not read, its wraps a stand-in."""
    pandaid = E.Name("pandaID", (Binding(Span(_MODULE, 2, 4, 2, 11), "pandaID"),), span=Span(_MODULE, 3, 30, 3, 37))
    clock = E.Call(E.Attribute(E.Attribute(E.Name("datetime"), "datetime"), "now"), (), (), site=_SITE)
    through = (("name", "through wraps"),)
    marked = E.Template("concat", (E.Literal("PandaID="), E.Hole(pandaid), E.Literal(" ")))
    stamped = E.Template("concat", (E.Hole(clock), E.Literal(" ")))
    return [
        L.Logger(_SITE, "LogWrapper", None, marked, (_WRAPPED, _OTHER), through),
        L.Logger(_SITE, "LogWrapper", None, stamped, (_WRAPPED,), through),
        L.Logger(_WRAPPED, "getLogger", E.Constant("DBProxy", "str"), E.Template("concat", ())),
        L.Logger(_OTHER, L.KIND_STDLIB, E.Name("__name__"), E.Template("concat", ())),
        L.Logger(_SITE, "create_tagged_logger", None, None, (),
                 (("prefix", "maker body not read"), ("wraps", "no caller"), ("name", "through wraps"))),
    ]  # fmt: skip


def test_a_logger_reads_back_as_it_was_written():
    for one in _loggers():
        written = L.logger_json(one)
        assert L.logger_from_json(json.loads(json.dumps(written))) == one, one.kind
        assert tuple(written) == _FIELDS and isinstance(written["unread"], dict)
    last = _loggers()[-1]
    said = (last.why("prefix"), last.why("wraps"), last.why("name"))
    assert said == ("maker body not read", "no caller", "through wraps")
    assert _loggers()[2].why("name") is None and _loggers()[2].wraps == ()


@pytest.mark.parametrize(
    "fields",
    [
        {"kind": "Logger"},  # no such kind
        {"name": E.Constant("x", "str")},  # a known name beside its "through wraps"
        {"unread": ()},  # a null name with no reason
        {"prefix": None},  # a null prefix with no reason
        {"unread": (("name", "through wraps"), ("prefix", "keyword mark"))},  # a reason with a prefix known
        {"unread": (("name", "no idea"),)},  # a reason that is no record key
        {"unread": (("name", "through wraps"), ("files", "depth"))},  # a field the record has not
        {"unread": (("name", "through wraps"), ("name", "no name argument"))},  # two reasons for one field
        {"prefix": E.Template("fstring", (E.Literal("x"),))},  # not a concat Template
        {"prefix": E.Template("concat", (E.Literal("x"),), prefix=(E.Literal("y"),))},  # a prefix of its own
        {"wraps": (_WRAPPED, _WRAPPED)},  # one logger twice
    ],
)
def test_a_logger_refuses_what_the_record_does_not_say(fields):
    first = _loggers()[0]
    given = {name: getattr(first, name) for name in _FIELDS}
    with pytest.raises(ValueError):
        L.Logger(**{**given, **fields})


def test_a_logger_from_json_refuses_other_forms():
    written = L.logger_json(_loggers()[0])
    for bad in ({**written, "files": []}, {k: v for k, v in written.items() if k != "unread"},
                {**written, "prefix": E.to_json(E.Name("x"))}, {**written, "kind": 3}, {**written, "wraps": None},
                {**written, "unread": [["name", "through wraps"]]}, [written]):  # fmt: skip
        with pytest.raises(ValueError):
            L.logger_from_json(bad)


# --- logger_names (R485) ---


def _site(line: int) -> SiteKey:
    return SiteKey(Span(_MODULE, line, 0, line, 30), "call")


def _maker(line: int, name: E.Expr) -> L.Logger:
    return L.Logger(_site(line), "getLogger", name, E.Template("concat", ()))


def _wrapper(line: int, wraps: tuple, why_wraps: str | None = None) -> L.Logger:
    unread = (("name", "through wraps"),) + ((("wraps", why_wraps),) if why_wraps else ())
    return L.Logger(_site(line), "LogWrapper", None, E.Template("concat", (E.Literal("x "),)), wraps, unread)


def test_a_wrapper_of_wrappers_carries_the_union_of_the_names_it_wraps():
    records = [_maker(1, E.Constant("DBProxy", "str")), _maker(2, E.Constant("JediDBProxy", "str")),
               _wrapper(3, (_site(1), _site(2))), _wrapper(4, (_site(3),))]  # fmt: skip
    found = L.by_key(records)
    union = L.logger_names(_site(4), found)
    facts = ("LogWrapper:none-prints-nothing", "LogWrapper:wrapped-name")
    assert union == L.Names(frozenset({"DBProxy", "JediDBProxy"}), facts)
    assert L.logger_names(_site(1), found) == L.Names(frozenset({"DBProxy"}), ())  # a constant rests on nothing


def test_a_name_not_constant_a_stand_in_a_missing_key_a_cycle_or_depth_make_the_names_unknown():
    constant = E.Constant("DBProxy", "str")
    cases = {
        "not read": [_maker(1, E.Name("other")), _wrapper(3, (_site(1),))],
        "a form Point declines": [_maker(1, E.BinOp("Mult", E.Name("__name__"), E.Constant(2, "int"))),
                                  _wrapper(3, (_site(1),))],
        "loaded under another name": [L.Logger(_site(1), "getLogger", None, E.Template("concat", ()), (),
                                               (("name", "loaded under another name"),)), _wrapper(3, (_site(1),))],
        "stand-in": [_maker(1, constant), _wrapper(3, (_site(1),), "depth")],
        "stand-in below": [_maker(1, constant), _wrapper(2, (_site(1),), "outside"), _wrapper(3, (_site(2),))],
        "no record": [_wrapper(3, (_site(9),))],
        "no name argument": [L.Logger(_site(1), "setup_logger", None, E.Template("concat", ()), (),
                                      (("name", "no name argument"),)), _wrapper(3, (_site(1),))],
        "cycle": [_wrapper(3, (_site(2),)), _wrapper(2, (_site(3),))],
        "depth": [_maker(1, constant), _wrapper(2, (_site(1),)), _wrapper(5, (_site(2),)), _wrapper(6, (_site(5),)),
                  _wrapper(3, (_site(6),))],
    }  # fmt: skip
    for what, records in cases.items():
        assert L.logger_names(_site(3), L.by_key(records)) is None, what
    deep = L.logger_names(_site(6), L.by_key(cases["depth"]))
    assert deep is not None and deep.names == frozenset({"DBProxy"})  # three wrappers deep: read


def test_a_wrappers_names_rest_on_its_maker_printing_nothing_when_handed_none(monkeypatch: pytest.MonkeyPatch):
    """R487 / R488: a wrapper's names are its wraps' only where its maker prints nothing when handed None (a path of
    the walk may end at None) -- a table maker's fact, an in-corpus maker's body read; a maker that falls back to a
    default logger, or whose fact is not read (its body not read, no table entry), makes them unknown."""
    empty = L.by_key([_wrapper(3, ())])
    nothing = L.logger_names(_site(3), empty)
    assert nothing is not None and nothing.names == frozenset()  # every path ended at None: nothing printed
    monkeypatch.setitem(L.MAKERS, "LogWrapper", replace(L.MAKERS["LogWrapper"], falls_back=True))  # `log or default`
    assert L.logger_names(_site(3), empty) is None
    monkeypatch.delitem(L.MAKERS, "LogWrapper")  # a maker the table has not, its body not read
    assert L.logger_names(_site(3), empty) is None
    through = (("name", "through wraps"),)
    read = L.Logger(_site(4), "MsgWrapper", None, E.Template("concat", (E.Literal("t "),)), (), through)
    unread = L.Logger(_site(5), "MsgWrapper", None, None, (), (*through, ("prefix", "maker body not read")))
    body_read = L.logger_names(_site(4), L.by_key([read]))
    assert body_read == L.Names(frozenset(), ())  # its body read: the shape has no default, no premise
    assert L.logger_names(_site(5), L.by_key([unread])) is None  # not read: fails closed


def test_a_module_name_joined_to_a_constant_names_each_name_joined():
    """Step 5b-2a: JediDBProxy.py:21's ``__name__.split(".")[-1] + "Filtered"`` reads per module name, as Point now
    computes Add on two strs: {mFiltered, __main__Filtered, __mp_main__Filtered} on module-name."""
    split = E.Subscript(E.Call(E.Attribute(E.Name("__name__"), "split"), (E.Constant(".", "str"),), ()),
                        E.UnaryOp("USub", E.Constant(1, "int")))  # fmt: skip
    filtered = _maker(1, E.BinOp("Add", split, E.Constant("Filtered", "str")))
    assert L.logger_names(_site(1), L.by_key([filtered])) == L.Names(
        frozenset({"mFiltered", "__main__Filtered", "__mp_main__Filtered"}), ("module-name",))


def test_a_module_name_maker_names_its_import_name_main_and_mp_main_on_the_loading_premise():
    """R496 / R497: a maker that reads ``__name__`` names {import name, __main__, __mp_main__}, read per name by Point
    (R464's split and subscript), on the premise no module is loaded under a chosen name."""
    plain = _maker(1, E.Name("__name__"))
    split = E.Subscript(E.Call(E.Attribute(E.Name("__name__"), "split"), (E.Constant(".", "str"),), ()),
                        E.UnaryOp("USub", E.Constant(1, "int")))  # fmt: skip
    last = _maker(2, split)
    records = L.by_key([plain, last, _wrapper(3, (_site(1), _site(2)))])
    assert L.logger_names(_site(1), records) == L.Names(frozenset({"pkg.m", "__main__", "__mp_main__"}),
                                                        ("module-name",))  # fmt: skip
    assert L.logger_names(_site(2), records) == L.Names(frozenset({"m", "__main__", "__mp_main__"}), ("module-name",))
    wrapped = L.logger_names(_site(3), records)
    assert wrapped is not None and wrapped.names == frozenset({"pkg.m", "m", "__main__", "__mp_main__"})
    assert wrapped.premises == ("LogWrapper:none-prints-nothing", "LogWrapper:wrapped-name", "module-name")
    assert set(L.PREMISE_KEYS) == set(L.PREMISE_TEXTS) and all(L.PREMISE_TEXTS.values())
    assert L.import_name(Module(FIXTURE, "pkg/sub/__init__.py")) == "pkg.sub"

