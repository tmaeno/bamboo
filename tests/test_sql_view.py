"""The sql layer's views (spec 11.3 sql): runs_fed_by's counter-cases (beside the carried lock's two fixtures,
tests/test_codemap_carried.py), the per-call fold, and the conditions fold after today's _folded."""

from __future__ import annotations

import ast
import textwrap

import pytest

import bamboo.codemap.panda  # noqa: F401  -- sets the SQL dialect, as the build does
from bamboo.codemap.core.corpus import read_modules, span_of
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import ArmKey, Corpus, Module, SiteKey, Span
from bamboo.codemap.sql import keys as sql_keys
from bamboo.codemap.sql import view as sql_view
from bamboo.codemap.sql.statement import read_statement
from tests.codemap_roots import FIXTURE

M = Module(FIXTURE, "pkg/m.py")


def _view(source: str) -> tuple[FlowView, str]:
    text = textwrap.dedent(source)
    return FlowView(read_modules([(M, text.encode())])), text


def _stmt(view: FlowView, text: str, needle: str) -> Span:
    (line,) = [number for number, one in enumerate(text.splitlines(), 1) if one.strip() == needle]
    for node in ast.walk(view.index.trees[M]):
        if isinstance(node, ast.stmt) and node.lineno == line:
            return span_of(M, node)
    raise AssertionError(needle)


def _run(view: FlowView, text: str, needle: str) -> SiteKey:
    at = _stmt(view, text, needle)
    (call,) = [
        one
        for one in ast.walk(view.index.trees[M])
        if isinstance(one, ast.Call) and one.lineno == at.line and (one.args or one.keywords)
    ]
    return SiteKey(span_of(M, call), "call")


_TWO_RUNS = """\
class Proxy:
    def two(self, task_id, keep_old, flag):
        var_map = {":jediTaskID": task_id}
        sql = "SELECT status FROM JEDI_Tasks WHERE jediTaskID=:jediTaskID"
        self.cur.execute(sql, var_map)
        if keep_old:
            sql += " AND oldStatus IS NULL"
        if flag:
            other = "x"
        self.cur.execute(sql, var_map)
        sql = "SELECT 1 FROM dual"
        self.cur.execute(sql, {})
"""


def test_an_arm_feeds_only_the_runs_its_write_reaches():
    view, text = _view(_TWO_RUNS)
    keep_old = _stmt(view, text, "if keep_old:")
    runs = [
        SiteKey(span_of(M, one), "call")
        for one in sorted(
            (one for one in ast.walk(view.index.trees[M]) if isinstance(one, ast.Call) and one.args),
            key=lambda one: one.lineno,
        )
    ]
    # The first run is above the arm; the third runs a text written anew after it.
    assert sql_view.runs_fed_by(view, ArmKey(keep_old, "body")) == [runs[1]]
    # A write of a name no run reads feeds none.
    assert sql_view.runs_fed_by(view, ArmKey(_stmt(view, text, "if flag:"), "body")) == []
    # The empty else of ``if keep_old`` writes nothing.
    assert sql_view.runs_fed_by(view, ArmKey(keep_old, "orelse")) == []


_RUNNER = """\
def query(proxy, status):
    var_map = {":status": "running"}
    if status:
        var_map[":status"] = status
    proxy.querySQLS("SELECT PandaID FROM jobsActive4 WHERE jobStatus=:status", var_map)
"""


def test_a_runner_by_the_databases_name_is_read_only_where_named():
    view, text = _view(_RUNNER)
    arm = ArmKey(_stmt(view, text, "if status:"), "body")
    assert sql_view.runs_fed_by(view, arm) == []
    assert sql_view.runs_fed_by(view, arm, sql_view.DB_API_RUNNERS | {"querySQLS"}) == [
        _run(view, text, 'proxy.querySQLS("SELECT PandaID FROM jobsActive4 WHERE jobStatus=:status", var_map)')
    ]


_FIVE_HOPS = """\
def run(cur, task_id, broken, items):
    new_status = "dummy"
    if broken:
        new_status = "broken"
    a = new_status
    b = a
    c = b
    d = c
    var_map = {":jediTaskID": task_id}
    var_map[":status"] = d
    for item in items:
        counter = 0
        counter = counter + 1
    cur.execute("UPDATE JEDI_Tasks SET status=:status WHERE jediTaskID=:jediTaskID", var_map)
"""


def test_a_value_is_followed_through_locals_with_no_cap():
    """Five locals between the arm's write and the bind map (the auditor's Q304 4: a cap would miss the run)."""
    view, text = _view(_FIVE_HOPS)
    arm = ArmKey(_stmt(view, text, "if broken:"), "body")
    assert sql_view.runs_fed_by(view, arm) == [
        _run(view, text, 'cur.execute("UPDATE JEDI_Tasks SET status=:status WHERE jediTaskID=:jediTaskID", var_map)')
    ]
    # The loop's self-feeding write reads itself round the back edge: visited once, it ends, and feeds no run.
    loop = ArmKey(_stmt(view, text, "for item in items:"), "body")
    assert sql_view.runs_fed_by(view, loop) == []


# --- the conditions fold: today's _folded over the rebuilt builds (design draft 6, the auditor's Q306) ------------

_SITE = SiteKey(Span(Module(Corpus("panda", "panda-server"), "x.py"), 1, 0, 1, 10), "call")


def _statements(*texts: str):
    return [
        read_statement(sql_keys.StatementKey(_SITE, sql_keys.digest(one)), one, (), lambda column: None)
        for one in texts
    ]


def _entries(*texts: str, complete: bool = True) -> list[str]:
    return [one.text for one in sql_view.fold_conditions(_statements(*texts), lambda statement, key: [], complete)]


_HEAD = "SELECT PandaID FROM jobsActive4 WHERE jobStatus=:st AND modificationTime<:t"


def test_one_remainder_shape_adds_its_entries():
    assert _entries(f"{_HEAD} AND lockedby IS NULL", f"{_HEAD} AND lockedby IS NULL") == [
        "lockedby IS NULL",
        "modificationTime<:t",
    ]


def test_two_remainder_shapes_are_one_disjunction():
    assert _entries(f"{_HEAD} AND lockedby IS NULL", f"{_HEAD} AND attemptNr>1") == [
        "modificationTime<:t",
        "lockedby IS NULL OR attemptNr>1",
    ]


def test_a_remainder_holding_another_is_dropped():
    """A or (A and B) is A: the two-term remainder adds nothing to the disjunction."""
    assert _entries(f"{_HEAD} AND lockedby IS NULL", f"{_HEAD} AND lockedby IS NULL AND attemptNr>1") == [
        "lockedby IS NULL",
        "modificationTime<:t",
    ]


def test_an_empty_remainder_makes_the_disjunction_free():
    assert _entries(_HEAD, f"{_HEAD} AND lockedby IS NULL", f"{_HEAD} AND attemptNr>1") == ["modificationTime<:t"]


def test_past_the_cap_no_disjunction_is_said():
    assert _entries(f"{_HEAD} AND lockedby IS NULL", f"{_HEAD} AND attemptNr>1", complete=False) == [
        "modificationTime<:t"
    ]


def test_an_entry_held_by_two_builds_keeps_both_trees():
    """The trees of one entry in two builds are both handed to the reader, which merges their values."""
    (common,) = [
        one
        for one in sql_view.fold_conditions(
            _statements(f"{_HEAD} AND lockedby IS NULL", f"{_HEAD} AND attemptNr>1"), lambda statement, key: [375], True
        )
        if one.text.startswith("modificationTime")
    ]
    assert common.text == "modificationTime<:t@375"
    assert len(common.trees) == 2 and common.trees[0][0] is not common.trees[1][0]


# --- the per-call fold: today's read_side over the rebuilt builds -----------------------------------------------


def _shown(pairs) -> list[str]:
    return sorted(f"{sql_keys.display(subject)}={value}" for subject, value in pairs)


def test_the_fold_unions_what_any_build_asks_and_keeps_what_every_way_holds():
    statements = _statements(
        "SELECT PandaID FROM jobsActive4 WHERE jobStatus=:st AND computingSite<>'X' AND rownum<=:n",
        "SELECT PandaID FROM jobsActive4 WHERE jobStatus=:st AND computingSite<>'X' AND vo=:vo AND rownum<=:n",
    )
    filled = {":st": ["running", "activated"], ":n": ["100"], ":vo": ["atlas"]}
    folded = sql_view.fold(
        statements, lambda statement, key: sql_view.Bound(tuple(filled[key])) if key in filled else None
    )
    assert _shown(folded.selects) == [
        "jobsactive4.jobstatus=activated",
        "jobsactive4.jobstatus=running",
        "jobsactive4.vo=atlas",
    ]
    assert _shown(folded.excludes) == ["jobsactive4.computingsite=X"]
    # Both builds pass over X and ask for the two statuses; only one asks vo.
    assert _shown(folded.refuses) == ["jobsactive4.computingsite=X"]
    assert _shown(folded.restricts) == ["jobsactive4.jobstatus=activated", "jobsactive4.jobstatus=running"]
    assert sorted(folded.limits) == ["<= 100"]
    assert sorted(folded.tables) == ["jobsactive4"]
    assert folded.keys == frozenset()


def test_a_bind_nothing_fills_is_a_key_and_an_unnamed_exclusion():
    (statement,) = _statements("SELECT PandaID FROM jobsActive4 WHERE jobStatus=:st AND computingSite<>:site")
    folded = sql_view.fold([statement], lambda statement, key: None)
    assert [sql_keys.display(one) for one in folded.keys] == ["jobsactive4.jobstatus"]
    assert _shown(folded.excludes) == ["jobsactive4.computingsite={}"]
    # A subject one of whose asking binds is unfilled restricts nothing; an unfilled exclusion refuses nothing.
    assert folded.restricts == frozenset() and folded.refuses == frozenset()


def test_an_exclusion_one_build_lacks_refuses_nothing():
    statements = _statements(
        "SELECT PandaID FROM jobsActive4 WHERE jobStatus=:st",
        "SELECT PandaID FROM jobsActive4 WHERE jobStatus=:st AND computingSite<>'X'",
    )
    folded = sql_view.fold(statements, lambda statement, key: sql_view.Bound(("running",)))
    assert _shown(folded.excludes) == ["jobsactive4.computingsite=X"]
    assert folded.refuses == frozenset()


def test_statements_on_a_table_are_the_ones_naming_it():
    statements = _statements(
        "SELECT PandaID FROM jobsActive4 WHERE jobStatus=:st",
        "UPDATE ATLAS_PANDA.JEDI_Tasks SET status=:st WHERE jediTaskID=:id",
        "SELECT t.jediTaskID FROM JEDI_Tasks t WHERE EXISTS "
        "(SELECT 1 FROM jobsActive4 j WHERE j.jediTaskID=t.jediTaskID)",
    )
    on = sql_view.statements_on(statements, sql_keys.TableKey("jobsactive4"))
    assert on == [statements[0], statements[2]]
    assert sql_view.statements_on(statements, sql_keys.TableKey("jedi_tasks")) == statements[1:]


def test_an_excluded_list_the_function_states_is_refused_member_by_member():
    """Today's stated_list (the auditor's Q312 2): a NOT IN of one list the function states passes over every member
    on every run; the same values from several ways in pass over none of them alone."""
    (statement,) = _statements("SELECT jediTaskID FROM JEDI_Tasks WHERE status NOT IN (:stat__in) AND vo=:vo")
    lists = {":stat__in": sql_view.Bound(("done", "failed"), stated=True), ":vo": sql_view.Bound(("atlas",))}
    folded = sql_view.fold([statement], lambda statement, key: lists[key])
    assert _shown(folded.refuses) == ["jedi_tasks.status=done", "jedi_tasks.status=failed"]
    either = {":stat__in": sql_view.Bound(("done", "failed")), ":vo": sql_view.Bound(("atlas",))}
    assert sql_view.fold([statement], lambda statement, key: either[key]).refuses == frozenset()


_KEYWORDS = """\
def run(cur, task_id, broken):
    var_map = {":jediTaskID": task_id}
    if broken:
        var_map[":status"] = "broken"
    text = "UPDATE JEDI_Tasks SET status=:status WHERE jediTaskID=:jediTaskID"
    cur.execute(sql=text, parameters=var_map)
    kw = {"parameters": var_map}
    cur.execute(text, **kw)
"""


def test_a_runner_called_by_keyword_is_read():
    """The auditor's Q312 1: the text and the bind map passed by keyword, or through ``**``, are read too."""
    view, text = _view(_KEYWORDS)
    arm = ArmKey(_stmt(view, text, "if broken:"), "body")
    assert sql_view.runs_fed_by(view, arm) == [
        _run(view, text, "cur.execute(sql=text, parameters=var_map)"),
        _run(view, text, "cur.execute(text, **kw)"),
    ]


def test_keys_changed_says_a_dunder_only_builtin_none_and_a_runner_its_returning_into_binds():
    """Spec v0.29's hand-in (the auditor's Q324): a builtin of RUNS_A_DUNDER whose every way the records close as
    running no corpus dunder changes no key; a DB-API runner that runs no corpus code changes the binds its
    statement's RETURNING ... INTO names; a builtin reaching a corpus dunder, a corpus class's own ``execute``, any
    other call, and a runner whose statements are not known: any key."""
    from bamboo.codemap.core.callsites import CallSite, Closed, Outcome, Target
    from bamboo.codemap.core.keys import DefKey

    def site(line: int, callee: dict, *outcomes: Outcome) -> CallSite:
        return CallSite(SiteKey(Span(M, line, 0, line, 9), "call"), DefKey(M, "f"), tuple(outcomes), callee)

    own = Outcome(closed=Closed("premise", "builtin_runs_no_corpus_code", "python:no-corpus-dunder"))
    dunder = Outcome(targets=(Target(DefKey(M, "C.__str__")),))
    driver = Outcome(closed=Closed("premise", "builtin_runs_no_corpus_code", "python:no-corpus-dunder"))
    corpus = Outcome(targets=(Target(DefKey(M, "Runner.execute")),))
    sites = [
        site(1, {"node": "Name", "id": "str"}, own),
        site(2, {"node": "Name", "id": "str"}, dunder),
        site(3, {"node": "Attribute", "attr": "execute"}, driver),
        site(4, {"node": "Attribute", "attr": "execute"}, corpus),
        site(5, {"node": "Attribute", "attr": "querySQLS"}, driver),
        site(6, {"node": "Name", "id": "fill"}, own),
        site(7, {"node": "Attribute", "attr": "executemany"}, driver),
    ]
    insert = "INSERT INTO t (PandaID, x) VALUES (1, :x) RETURNING PandaID INTO :newPandaID"
    held = {sites[2].site: _statements(insert), sites[3].site: _statements(insert)}
    changed = sql_view.keys_changed(sites, held.get)
    assert [changed(one.site.span) for one in sites] == [
        frozenset(),
        None,
        frozenset({":newPandaID"}),
        None,
        None,
        None,
        None,
    ]
    assert changed(Span(M, 9, 0, 9, 9)) is None


def test_keys_changed_reads_each_span_once():
    """The hand-in keeps each span's answer (perf, 2026-12-11): a second ask of a runner's span answers the same and
    does not ask *statements_at* again; another span is read on its own."""
    from bamboo.codemap.core.callsites import CallSite, Closed, Outcome
    from bamboo.codemap.core.keys import DefKey

    driver = Outcome(closed=Closed("premise", "builtin_runs_no_corpus_code", "python:no-corpus-dunder"))
    runner = {"node": "Attribute", "attr": "execute"}
    sites = [
        CallSite(SiteKey(Span(M, line, 0, line, 9), "call"), DefKey(M, "f"), (driver,), runner)
        for line in (1, 2)
    ]
    insert = "INSERT INTO t (PandaID, x) VALUES (1, :x) RETURNING PandaID INTO :newPandaID"
    held = {one.site: _statements(insert) for one in sites}
    asked: list = []

    def statements_at(site):
        asked.append(site)
        return held.get(site)

    changed = sql_view.keys_changed(sites, statements_at)
    first = changed(sites[0].site.span)
    assert first == frozenset({":newPandaID"}) and changed(sites[0].site.span) == first
    assert asked == [sites[0].site]
    assert changed(sites[1].site.span) == first and asked == [sites[0].site, sites[1].site]


def test_returning_into_names_the_binds_the_runner_writes():
    from bamboo.codemap.sql import text as sqltext

    insert = "INSERT INTO t (a) VALUES (:a) RETURNING PandaID, row_ID INTO :newPandaID, :newRowID"
    assert sqltext.returning_into(insert) == frozenset({":newPandaID", ":newRowID"})
    assert sqltext.returning_into("SELECT a FROM t WHERE b=:b") == frozenset()


def test_a_hole_after_the_last_clause_may_hold_a_returning_into():
    """R288's fix (1): a ``{}`` at parenthesis depth 0 after the start of the last clause keyword is where a
    ``RETURNING ... INTO`` can sit -- a trailing whole condition, a column-name or bind-name hole in the last clause;
    a hole before the last clause, or inside parentheses, is not."""
    from bamboo.codemap.sql import text as sqltext

    assert sqltext.into_under_a_hole("UPDATE {}.JEDI_Datasets SET {}=:{} WHERE vuid=:vuid AND {}")
    assert sqltext.into_under_a_hole("UPDATE {}.JEDI_Tasks SET {}=:{} WHERE {}=:cr_{} AND status IN (:old___in)")
    assert not sqltext.into_under_a_hole("INSERT INTO {}.t (a) VALUES (:a) RETURNING a INTO :a")
    assert not sqltext.into_under_a_hole("UPDATE t SET {}=:x WHERE b=:b")
    assert not sqltext.into_under_a_hole("INSERT INTO t (a, b) VALUES (:a, {})")
    assert not sqltext.into_under_a_hole("DELETE FROM t WHERE a IN ({})")


@pytest.mark.parametrize(
    "text",
    [
        "UPDATE t SET a=':(' WHERE b=:b AND {}",  # a parenthesis inside a quoted literal leaves the depth alone
        "UPDATE t SET a=:a WHERE {} AND note='FROM x'",  # a keyword inside a quoted literal is no clause
        "UPDATE t SET a=:a WHERE {}=:set",  # a bind named like a keyword is no clause
        "UPDATE t SET a=:a WHERE b='{}'",  # a hole inside a quoted literal still counts: its value may close it
        "UPDATE t SET a=:a WHERE note='x AND {}",  # a hole after a quote left open counts
    ],
    ids=["paren in a literal", "keyword in a literal", "bind named like a keyword", "hole in a literal",
         "hole after an open quote"],
)
def test_a_hole_after_the_last_clause_is_read_past_quoted_text_and_binds(text):
    """R314 1 / R316 1: quoted literals (and quoted identifiers) are skipped for depth and keywords, but a hole in one
    (or after one left open) still counts; a word right after ``:`` or ``.`` is no keyword -- else a hole after the
    last clause goes unread."""
    from bamboo.codemap.sql import text as sqltext

    assert sqltext.into_under_a_hole(text)
    assert not sqltext.into_under_a_hole(text.replace("{}", "x=:x"))


def test_keys_changed_says_any_key_where_a_hole_may_hold_a_returning_into():
    """R288's fix (1), agreed at R291 (its three shapes, R313 5): a runner whose statement holds a hole where a
    ``RETURNING ... INTO`` can sit answers None (any key) -- a trailing whole condition, a column / bind-name hole in
    the last clause; a control with no hole there keeps its INTO binds, and so does a hole inside parentheses (a
    precision control: ``VALUES ({})``)."""
    from bamboo.codemap.core.callsites import CallSite, Closed, Outcome
    from bamboo.codemap.core.keys import DefKey

    driver = Outcome(closed=Closed("premise", "builtin_runs_no_corpus_code", "python:no-corpus-dunder"))
    runner = {"node": "Attribute", "attr": "execute"}
    sites = [
        CallSite(SiteKey(Span(M, line, 0, line, 9), "call"), DefKey(M, "f"), (driver,), runner)
        for line in (1, 2, 3, 4)
    ]
    held = {
        sites[0].site: _statements("UPDATE {}.JEDI_Datasets SET {}=:{} WHERE vuid=:vuid AND {}"),
        sites[1].site: _statements("UPDATE {}.JEDI_Tasks SET {}=:{} WHERE {}=:cr_{}"),
        sites[2].site: _statements("UPDATE {}.t SET a=:a WHERE b=:b RETURNING c INTO :newC"),
        sites[3].site: _statements("INSERT INTO t (a, b) VALUES (:a, {}) RETURNING a INTO :newA"),
    }
    changed = sql_view.keys_changed(sites, held.get)
    assert [changed(one.site.span) for one in sites] == [None, None, frozenset({":newC"}), frozenset({":newA"})]


def test_the_folds_tables_are_the_tables_read_not_a_writes_target():
    """Today's read side names the tables a statement reads: an INSERT ... SELECT reads its source, not its target;
    an interpolated name is ``{}``."""
    statements = _statements(
        "INSERT INTO tasks_statuslog (jediTaskID, status) SELECT jediTaskID, status FROM jedi_tasks "
        "WHERE jediTaskID=:jediTaskID",
        "UPDATE t_task SET status=:status WHERE taskid=:taskid",
        "SELECT a FROM {} WHERE b=:b",
    )
    folded = sql_view.fold(statements, lambda statement, bind: None)
    assert sorted(folded.tables) == ["jedi_tasks", "{}"]


def test_the_fold_reads_inside_the_schema_as_the_records_were_read():
    """A statement on two tables naming a column without its table: inside the schema the column is the first
    table's, and the record's terms place it; outside, the term is not listed and the fold raises rather than fold
    misplaced terms (the auditor's Q329)."""
    import pytest

    from bamboo.codemap.core.flowview import ViewError
    from bamboo.codemap.sql import text as sqltext

    schema = {"jedi_tasks": frozenset({"vo", "prodsourcelabel", "status"}), "jedi_datasets": frozenset({"type"})}
    text = (
        "SELECT t.vo FROM jedi_tasks t, jedi_datasets d WHERE t.vo=:vo AND prodSourceLabel=:psl "
        "AND t.status IN (:s1, :s2) AND d.type=:type"
    )

    def bound(_statement, bind):
        return sql_view.Bound({":s1": ("ready",), ":s2": ("running",), ":type": ("input",)}.get(bind, ()))

    with sqltext.with_schema(schema):
        (statement,) = _statements(text)
        folded = sql_view.fold([statement], bound)
    assert {value for _subject, value in folded.restricts} == {"ready", "running", "input"}
    with pytest.raises(ViewError, match="with_schema"):
        sql_view.fold([statement], bound)
