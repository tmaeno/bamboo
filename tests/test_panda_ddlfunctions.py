"""Whether a function the database defines may write (panda.ddl.read_functions, ddlwriters.refuse_writing_functions; the
auditor's R1841, R1846): only a body all of whose words are of a closed list does not."""

from __future__ import annotations

from pathlib import Path

import pytest

from bamboo.codemap.panda import ddl
from bamboo.codemap.panda import ddlwriters as D

_COMPUTES = """\
  CREATE OR REPLACE FUNCTION "OWNER"."BITOR" ( P_BITS1 IN NATURAL, P_BITS2 IN NATURAL )
RETURN NATURAL
IS
  kept CONSTANT NUMBER(3,0) := 1.5; -- no INSERT INTO here
  twice NUMBER;
BEGIN
  twice := kept * 2; /* nor
  a DELETE */
  IF P_BITS1 IS NULL OR P_BITS2 > 3 THEN RETURN NULL; ELSE NULL; END IF;
  WHILE twice BETWEEN 1 AND 2 LOOP twice := twice + LENGTHS('it''s -- DELETE'); EXIT WHEN twice > 5; END LOOP;
  RETURN UTL_RAW.CAST_TO_BINARY_INTEGER(UTL_RAW.BIT_OR(P_BITS1, P_BITS2));
END;
/
  CREATE OR REPLACE EDITIONABLE FUNCTION OWNER.LENGTHS (P IN VARCHAR2) RETURN NUMBER AS BEGIN RETURN 1; END LENGTHS;
/
CREATE OR REPLACE PACKAGE "OWNER"."VALUES_ONLY" AS
identity NUMBER(10);
END values_only;

/
CREATE OR REPLACE PROCEDURE CLEAN_UP (N IN NUMBER) IS BEGIN DELETE FROM log; END;
/
"""


def _read(root: Path, body: str = "", more: str = "") -> dict[str, tuple[str, ...]]:
    made = f"CREATE FUNCTION O.F (P IN NUMBER) RETURN NUMBER IS\nv NUMBER;\n{body}\n/\n" if body else ""
    (root / "OWNER.sql").write_text(_COMPUTES + made + more)
    return ddl.read_functions(root)


def test_a_body_that_only_computes_writes_nothing(tmp_path: Path) -> None:
    """The two of the stamped DDL are of these forms; a procedure is no function: no SELECT can call one."""
    found = _read(tmp_path)
    assert found == {"bitor": (), "lengths": (), "values_only": ()}
    D.refuse_writing_functions(found)


@pytest.mark.parametrize(("body", "words"), [
    ("BEGIN INSERT INTO log VALUES (P); RETURN 1; END;", {"insert", "into", "log", "values"}),
    ("BEGIN SELECT x INTO v FROM t; RETURN v; END;", {"select", "into", "from", "t", "x"}),
    ("BEGIN CLEAN_UP(3); RETURN 1; END;", {"clean_up"}), ("BEGIN CLEAN_UP; RETURN 1; END;", {"clean_up"}),
    ("BEGIN DBMS_OUTPUT.PUT_LINE('x'); RETURN 1; END;", {"dbms_output.put_line"}),
    ("BEGIN EXECUTE IMMEDIATE 'DELETE FROM log'; RETURN 1; END;", {"execute", "immediate"}),
    ("PRAGMA AUTONOMOUS_TRANSACTION; BEGIN RETURN 1; END;", {"pragma", "autonomous_transaction"}),
    ("BEGIN FOR r IN (SELECT 1 FROM t) LOOP NULL; END LOOP; RETURN 1; END;", {"for", "r", "select", "from", "t"}),
    ("BEGIN OTHER.V := 1; RETURN 1; END;", {"other.v"}),
    # another schema's function of a name that only computes here; a package of a name of Oracle's
    ("BEGIN RETURN ELSEWHERE.LENGTHS(1); END;", {"elsewhere.lengths"}), ("BEGIN RETURN X.UTL_RAW.BIT_OR(1, 2); END;",
                                                                        {"x.utl_raw.bit_or"}),
    # a text that holds what starts a comment, a comment that holds a quote, a test that looks like a parameter
    ("BEGIN v := '--' || CLEAN_UP(3); RETURN 1; END;", {"clean_up"}),
    ("BEGIN /* it's */ CLEAN_UP(3); -- it's\n RETURN 1; END;", {"clean_up"}),
    ("BEGIN IF do_it IN (1, 2) THEN RETURN 1; END IF; END;", {"do_it"}),
    ("w BOOLEAN := do_it IN (1, 2);\nBEGIN RETURN 1; END;", {"do_it"}),
    # a name in quotes is no word of the language, and none is declared once the body begins
    ('BEGIN DELETE "DATE"; RETURN 1; END;', {"delete", '"date"'}), ("BEGIN WIPE DATE; RETURN 1; END;", {"wipe"}),
    ('BEGIN "NULL"; RETURN 1; END;', {'"null"'}), ("BEGIN v := v(1); RETURN 1; END;", {"v"}),
    ("AS LANGUAGE JAVA NAME 'X.y()';", {"language", "java", "name"}),
])  # fmt: skip
def test_a_body_with_a_word_of_no_list_may_write(tmp_path: Path, body: str, words: set[str]) -> None:
    found = _read(tmp_path, body)
    assert set(found["f"]) == words
    with pytest.raises(D.WritingFunction, match="'f'"):
        D.refuse_writing_functions(found)


def test_a_function_that_calls_one_that_may_write_may(tmp_path: Path) -> None:
    more = ("CREATE FUNCTION O.G (P IN NUMBER) RETURN NUMBER IS BEGIN RETURN F(P); END;\n/\n"
            "CREATE FUNCTION O.H (P IN NUMBER) RETURN NUMBER IS BEGIN RETURN LENGTHS('x'); END;\n/\n"
            "CREATE FUNCTION O.ITSELF (P IN NUMBER) RETURN NUMBER IS BEGIN RETURN ITSELF(P); END;\n/\n")  # fmt: skip
    found = _read(tmp_path, "BEGIN COMMIT; RETURN 1; END;", more)
    assert (found["f"], found["g"], found["h"], found["itself"]) == (("commit",), ("f",), (), ("itself",))


def test_a_package_is_read_with_its_body_and_a_type_by_its_own(tmp_path: Path) -> None:
    more = ("CREATE OR REPLACE PACKAGE BODY O.P AS\nx NUMBER;\nBEGIN\nUPDATE t SET x=1;\nEND;\n/\n"
            "CREATE OR REPLACE PACKAGE O.P AS\nx NUMBER;\nEND P;\n/\n"
            "CREATE OR REPLACE PACKAGE O.GIVES AS\nFUNCTION g RETURN NUMBER;\nEND GIVES;\n/\n"
            "CREATE OR REPLACE TYPE BODY O.T AS\nMEMBER FUNCTION g RETURN NUMBER IS BEGIN RETURN 1; END;\nEND;\n/\n"
            "CREATE OR REPLACE PACKAGE O.UTL_RAW AS\nx NUMBER;\nEND UTL_RAW;\n/\n")  # fmt: skip
    found = _read(tmp_path, more=more)
    assert found["p"] == ("set", "t", "update") and found["gives"] == ("function", "g")
    assert found["t"] == ("function", "g", "member")
    assert found["utl_raw"] == () and "utl_raw.bit_or" in found["bitor"]  # a package of the schema's own hides Oracle's
