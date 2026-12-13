"""core.texts: spec 7.4's SQL text Template (v0.43) and its reading, as today's sql.reading_text writes a rendering."""

from bamboo.codemap.core import texts
from bamboo.codemap.core.keys import Corpus, Module, Span, StmtKey
from bamboo.codemap.sql import text as sqltext

MODULE = Module(Corpus("panda", "panda-server"), "pandaserver/x.py")


def _span(line: int, col: int = 0, end_col: int = 10) -> Span:
    return Span(MODULE, line, col, line, end_col)


def _stmt(line: int) -> StmtKey:
    return _span(line, 4, 40)


def test_the_marks_are_sqltexts() -> None:
    assert texts.REPEAT_OPEN == sqltext.REPEAT_OPEN
    assert texts.REPEAT_CLOSE == sqltext.REPEAT_CLOSE


def test_literals_and_holes_read_with_their_places() -> None:
    template = texts.SqlTemplate(
        (texts.Literal("SELECT a FROM ", _span(1)), texts.Hole(None, "an attribute"), texts.Literal(".t", _span(2)))
    )
    read = texts.reading(template)
    assert read.text == "SELECT a FROM {}.t"
    assert read.pieces == (
        texts.Piece(0, 14, "literal", _span(1)),
        texts.Piece(14, 16, "hole", None),
        texts.Piece(16, 18, "literal", _span(2)),
    )
    assert template.style == "sql"


def test_carriers_are_kept_once_in_first_seen_order() -> None:
    first = texts.carried(texts.SqlTemplate((texts.Literal("SELECT ", _span(1)),)), _stmt(1))
    both = texts.carried(texts.joined(first, texts.SqlTemplate((texts.Literal("a", _span(2)),))), _stmt(2))
    both = texts.carried(both, _stmt(2))
    assert texts.reading(both).via == (_stmt(1), _stmt(2))
    assert both.parts[0].via == (_stmt(1), _stmt(2))


def test_a_repeat_part_writes_each_alternative_once_less_its_end() -> None:
    # bindValuesExpression's: alternatives "{}," / ":{},", end "," (values_s.out reads VALUES(<o>{},:{}<c>))
    repeat = texts.Repeat(
        ((texts.Hole(None, "attr"), texts.Literal(",", _span(5))), (texts.Literal(":", _span(6)), texts.Hole(None, "attr"),
                                                                    texts.Literal(",", _span(6)))),  # fmt: skip
        end=",",
    )
    read = texts.reading(texts.SqlTemplate((texts.Literal("VALUES(", _span(4)), repeat, texts.Literal(")", _span(7)))))
    assert read.text == "VALUES(" + texts.REPEAT_OPEN + "{},:{}" + texts.REPEAT_CLOSE + ")"
    # no piece reaches past the cut end
    assert all(piece.end <= len(read.text) for piece in read.pieces)
    assert read.text[read.pieces[-1].start : read.pieces[-1].end] == ")"


def test_a_listed_repeat_joins_its_alternatives() -> None:
    repeat = texts.Repeat(((texts.Literal("a=1", _span(3)),), (texts.Literal("b=2", _span(4)),)), listed=True, joiner=" AND ")
    read = texts.reading(texts.SqlTemplate((repeat,)))
    assert read.text == texts.REPEAT_OPEN + "a=1 AND b=2" + texts.REPEAT_CLOSE


def test_a_repeat_without_alternatives_reads_as_an_empty_part() -> None:
    read = texts.reading(texts.SqlTemplate((texts.Literal("x", _span(1)), texts.Repeat(()))))
    assert read.text == "x" + texts.REPEAT_OPEN + texts.REPEAT_CLOSE


def test_adjacent_literals_of_one_place_and_carriers_are_one_stretch() -> None:
    same = texts.SqlTemplate((texts.Literal("SELECT ", _span(1), (_stmt(1),)), texts.Literal("a", _span(1), (_stmt(1),))))
    assert texts.reading(same).pieces == (texts.Piece(0, 8, "literal", _span(1)),)
    carried_apart = texts.SqlTemplate(
        (texts.Literal("SELECT ", _span(1), (_stmt(1),)), texts.Literal("a", _span(1), (_stmt(1), _stmt(2))))
    )
    assert len(texts.reading(carried_apart).pieces) == 2  # another way: today's runs of one way only
    split_by_hole = texts.SqlTemplate(
        (texts.Literal("a", _span(1)), texts.Hole(None, "an attribute"), texts.Literal("b", _span(1)))
    )
    assert [one.kind for one in texts.reading(split_by_hole).pieces] == ["literal", "hole", "literal"]


def test_a_repeat_part_with_first_writes_first_s_first_once_then_each_later_one() -> None:
    hole = texts.Hole(None, "attr")
    later = ((texts.Literal(",:", _span(4)), hole),)
    repeat = texts.Repeat(later, first=((texts.Literal(":", _span(5)), hole), *later))
    read = texts.reading(texts.SqlTemplate((texts.Literal("IN (", _span(3)), repeat, texts.Literal(")", _span(6)))))
    # spec 7.4 v0.43.2: one pass sequence's form -- first[0], then each of alternatives once
    assert read.text == "IN (" + texts.REPEAT_OPEN + ":{},:{}" + texts.REPEAT_CLOSE + ")"
    assert [read.text[one.start : one.end] for one in read.pieces] == ["IN (", ":", "{}", ",:", "{}", ")"]


def test_a_repeat_part_with_no_first_reads_as_v0_43_s() -> None:
    parts = ((texts.Literal("a", _span(1)),), (texts.Literal("b", _span(2)),))
    assert texts.reading(texts.SqlTemplate((texts.Repeat(parts, first=()),))) == texts.reading(
        texts.SqlTemplate((texts.Repeat(parts),))
    )
