"""The sql layer's keys (spec 1.1; design p216 section 6): their JSON, the two strings, and the digest gate."""

from __future__ import annotations

import pytest

from bamboo.codemap.core.keys import (
    Corpus,
    KeyFormError,
    Module,
    ModuleTable,
    SiteKey,
    Span,
)
from bamboo.codemap.sql import keys as K

_M = Module(Corpus("panda", "panda-server"), "pandaserver/taskbuffer/OraDBProxy.py")
_SITE = SiteKey(Span(_M, 381, 8, 381, 60), "call")


def test_a_statement_is_named_by_its_normalized_text_not_its_spelling():
    one = K.digest("SELECT PandaID FROM jobsActive4\n   WHERE jobStatus=:status ")
    two = K.digest("SELECT PandaID FROM jobsActive4 WHERE jobStatus=:status")
    assert one == two
    assert K.digest("SELECT PandaID FROM jobsActive4 WHERE jobStatus='a'") != K.digest(
        "SELECT PandaID FROM jobsActive4 WHERE jobStatus='A'"
    )


def test_the_build_fails_on_two_texts_under_one_digest(monkeypatch):
    digests = K.Digests()
    first = digests.key(_SITE, "SELECT 1 FROM dual")
    assert first == K.StatementKey(_SITE, K.digest("SELECT 1 FROM dual"))
    assert digests.key(_SITE, "SELECT  1  FROM dual") == first
    monkeypatch.setattr(K, "_digest_of", lambda norm: first.text)
    with pytest.raises(KeyFormError, match="share the digest"):
        digests.key(_SITE, "SELECT 2 FROM dual")


@pytest.mark.parametrize(
    "key",
    [
        K.TableKey("jobsactive4"),
        K.ColumnKey(K.TableKey("jobsactive4"), "jobstatus"),
        K.StatementKey(_SITE, K.digest("SELECT 1 FROM dual")),
        K.TableUse(K.StatementKey(_SITE, K.digest("SELECT 1 FROM dual")), 1),
        K.CondKey(K.StatementKey(_SITE, K.digest("SELECT 1 FROM dual")), (0, 2)),
    ],
)
def test_each_key_reads_back_from_its_json_with_and_without_the_modules_table(key):
    kind = type(key).__name__
    assert K.from_json(K.to_json(key), kind) == key
    table = ModuleTable()
    assert K.from_json(K.to_json(key, table), kind, table) == key


def test_a_key_out_of_its_form_is_refused():
    with pytest.raises(KeyFormError):
        K.TableKey("ATLAS_PANDA.jobsActive4")
    with pytest.raises(KeyFormError):
        K.ColumnKey(K.TableKey("jobsactive4"), "jobStatus")
    with pytest.raises(KeyFormError):
        K.StatementKey(_SITE, "381")
    with pytest.raises(KeyFormError):
        K.from_json({"name": "t", "schema": "x"}, "TableKey")


def test_the_two_strings():
    statement = K.StatementKey(_SITE, K.digest("SELECT 1 FROM dual"))
    assert K.display(K.ColumnKey(K.TableKey("jobsactive4"), "jobstatus")) == "jobsactive4.jobstatus"
    assert K.display(statement) == f"pandaserver/taskbuffer/OraDBProxy.py:381:8-381:60/call#{statement.text}"
    assert K.display(statement, "short") == f"OraDBProxy.py:381#{statement.text[:8]}"
    assert K.display(K.CondKey(statement, (0, 2)), "short") == f"OraDBProxy.py:381#{statement.text[:8]}#0.2"
    assert K.node_id(statement).startswith("cm:StatementKey:")
    assert K.node_id(statement, {_M.corpus: "88de65c7"}) != K.node_id(statement)
    assert K.node_id(K.TableKey("jobsactive4"), {_M.corpus: "88de65c7"}) == K.node_id(K.TableKey("jobsactive4"))
