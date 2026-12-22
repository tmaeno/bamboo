"""unread_writers_of (spec 11.3; M1 step 5b-1, design_5b.md and the auditor's R631): for a deployment table's file,
the corpus writers no PrintSite reads that may write it -- one entry per (form, why), why in R604's closed order --
and None where the map cannot answer (the harness's C1)."""

import textwrap
from types import SimpleNamespace

import pytest

from bamboo.codemap.core import calls as calls_mod
from bamboo.codemap.core import census as C
from bamboo.codemap.core import deployment as D
from bamboo.codemap.core import prints as P
from bamboo.codemap.core import unheld as U
from bamboo.codemap.core import view
from bamboo.codemap.core.callsites import Builder
from bamboo.codemap.core.instancestores import NONE as NO_INSTANCES
from bamboo.codemap.core.models import StreamRedirect
from bamboo.codemap.panda import censusbuild as CB
from bamboo.codemap.panda import logfiles as LF
from bamboo.codemap.panda import loggerbuild as LB
from bamboo.codemap.panda import loggers as L
from bamboo.codemap.panda import printbuild as PB
from bamboo.codemap.panda import unreadbuild as UB
from tests.codemap_roots import fixture_roots

PACKAGE = "pkg"
_SOURCE = '''\
import json
import os
import shelve
import shutil
import sqlite3
import sys
from pandacommon.pandalogger.PandaLogger import PandaLogger

_plog = PandaLogger().getLogger("pfile")


def handed():
    json.dumps(_plog)  # @followed


def mixed(flag):
    lg = _plog if flag else json.loads("{}")
    json.dumps(lg)  # @stopped


def through(lg):
    json.dumps(lg)  # @parameter


def streamed():
    sys.stdout.write("x")  # @stream


def files(d, name, src, path, fd):
    open("/x/logs/panda-a.log", "w")  # @constant-a
    open("/x/logs/other.txt", "w")  # @constant-none
    open(f"{d}/panda-b.log", "w")  # @template-b
    open(f"{d}/{name}.log", "w")  # @template-hole
    shutil.move(src, "/x/logs/")  # @directory
    shutil.copy(src, "/x/logs/panda-c.log")  # @copy-named
    os.rename("/x/panda-b.log", "/x/logs/panda-a.log")  # @rename-a
    os.rename(f"{d}/panda-b.log", path)  # @rename-unknown
    open("/dev/stdout", "w")  # @dev-stdout
    open("/proc/self/fd/2", "w")  # @proc-fd
    open(f"/dev/{name}", "w")  # @dev-other
    open("/dev/null", "w")  # @dev-null
    open(os.devnull, "w")  # @devnull
    os.symlink("/x/logs/panda-a.log", "/tmp/a")  # @symlink
    os.link("/x/logs/panda-b.log", "/tmp/b")  # @link
    sqlite3.connect("/x/logs/panda-a.log")  # @sqlite
    shelve.open("/x/logs/panda-b.log")  # @shelve
    os.fdopen(fd, "w")  # @fdopen
    open(1, "w")  # @open-fd1
    os.fdopen(2, "w")  # @fdopen-2
'''
_ROWS = tuple(D.DeployRow(name, "server", D.NOT_LISTED, 0, 0, None, "2026-12-04T20:18:12Z")
              for name in ("panda-a.log", "panda-b.log", "panda-c.log"))  # fmt: skip
_STREAMS = [StreamRedirect(template="templates/a.template", line=1, entry="pkg/m.py", stream=stream,
                           file=f"panda_{stream}.log", path=f"/var/log/panda/panda_{stream}.log", at=[])
            for stream in ("stdout", "stderr")]  # fmt: skip


def _line(mark: str) -> int:
    return next(i for i, one in enumerate(_SOURCE.splitlines(), start=1) if one.rstrip().endswith(mark))


@pytest.fixture(scope="module")
def fragment(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    root = tmp_path_factory.mktemp("unread") / PACKAGE
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "m.py").write_text(textwrap.dedent(_SOURCE))
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({PACKAGE: root}), {}))
    builder = Builder(calls, calls.index)
    found = builder.build()
    hits, _figures = U.unheld_references(calls.index.trees.items(), [], calls.index, calls.typed.mro, found,
                                         builder.handed_nothing)  # fmt: skip
    forms = U.by_def(hits)
    flow = view.FlowView(calls.index)
    sites = view.Sites(found, calls.index, unheld=forms)
    walk = LB.WrapsWalk(flow, sites, lambda cls: (cls,), unheld=forms)
    loggers = LB.LoggerBuilder(flow, sites, walk).build()
    prints = PB.build(flow, sites, walk, loggers)
    writers = UB.build(flow, sites, walk, loggers)
    stamps = CB.stamps((), (), True, (), (), (), (), writers, [], [], nonlocal_stores=(), level_names=(),
                       instances=NO_INSTANCES, write_premises=(), handlers=None, sources=None)
    return SimpleNamespace(
        loggers=[L.logger_json(one) for one in loggers], print_sites=[P.print_site_json(one) for one in prints],
        handed_loggers=[], unread_writers=[P.unread_writer_json(one) for one in writers],
        censuses=[C.census_json(one) for one in stamps], stream_redirects=_STREAMS,
        deployment=D.deployment_json(D.DeploymentStamp(
            "/t/n6.json", "d9", "harness", {"from": "2026-10-14", "to": "2026-12-04", "count": 1}, D.SOURCE_KIND,
            _ROWS)))  # fmt: skip


def _at(site: object) -> int:
    span = getattr(site, "span", site)
    return int(span.line)  # type: ignore[attr-defined]


def _entries(answer: LF.UnreadWriters) -> dict[int, tuple[str, tuple[str, ...], tuple[str, ...]]]:
    """Each counted writer by its site's line: (form, why, files)."""
    found = {}
    for entry in answer.writers:
        for site in entry.sites:
            span = site.span if hasattr(site, "span") else site
            found[span.line] = (entry.form, entry.why, entry.files)
    return found


def test_each_writer_counts_by_its_why(fragment: SimpleNamespace) -> None:
    answer = LF.unread_writers_of(fragment, "panda-c.log")
    assert answer is not None
    found = _entries(answer)
    assert found[_line("@followed")] == ("handed-out", ("assumed:handlers-read",), ("panda-pfile.log",))
    assert found[_line("@stopped")] == ("handed-out", ("files-not-known",), ())
    assert found[_line("@stream")] == ("stream-write", ("assumed:stream-process",),
                                       ("panda_stderr.log", "panda_stdout.log"))  # fmt: skip
    for mark in ("@template-hole", "@directory", "@copy-named", "@rename-unknown"):  # R631 1 / 3
        assert found[_line(mark)] == ("file-write", ("path-unknown",), ()), mark
    for mark in ("@constant-a", "@constant-none", "@template-b", "@rename-a", "@dev-null", "@devnull"):
        assert _line(mark) not in found, mark  # a known last component names another file, or none; /dev/null nothing
    std = ("file-write", ("assumed:stream-process",), ("panda_stderr.log", "panda_stdout.log"))
    assert found[_line("@dev-stdout")] == std and found[_line("@proc-fd")] == std  # R632: a stream, not a file
    assert found[_line("@dev-other")] == ("file-write", ("files-not-known", "assumed:stream-process"), ())


def test_a_parameter_tie_counts_for_every_file(fragment: SimpleNamespace) -> None:
    """A Logger form tied to its function's parameter: no handed record holds an unread writer's parameter, so it
    counts for every file, files-not-known (R631 Q3; built only where mypy names a logger class, so planted as a record:
    0 on the pins)."""
    from bamboo.codemap.core.keys import Module, SiteKey, Span
    from tests.codemap_roots import FIXTURE

    site = SiteKey(Span(Module(FIXTURE, "pkg/m.py"), 99, 4, 99, 20), "call")
    planted = P.unread_writer_json(P.UnreadWriter(site, "handed-out", 0))
    answer = LF.unread_writers_of(SimpleNamespace(**{**vars(fragment), "unread_writers": [
        *fragment.unread_writers, planted]}), "panda-c.log")  # fmt: skip
    assert answer is not None and _entries(answer)[99] == ("handed-out", ("files-not-known",), ())


def test_a_known_last_component_names_its_table_file(fragment: SimpleNamespace) -> None:
    """R631: a constant path or a Template whose last component lies wholly in its trailing literal names the table
    file of that name; rename's destination, not its source."""
    a, b = LF.unread_writers_of(fragment, "panda-a.log"), LF.unread_writers_of(fragment, "panda-b.log")
    assert a is not None and b is not None
    # a destination that may be a directory names no file by its last component: counted everywhere (R631 1)
    assert _entries(a)[_line("@copy-named")] == ("file-write", ("path-unknown",), ())
    named_a = {line for line, (_form, why, _files) in _entries(a).items() if why == ()}
    named_b = {line for line, (_form, why, _files) in _entries(b).items() if why == ()}
    assert named_a == {_line("@constant-a"), _line("@rename-a")}
    assert named_b == {_line("@template-b")}


def test_the_answer_names_its_premises_assumed_keys_once(fragment: SimpleNamespace) -> None:
    answer = LF.unread_writers_of(fragment, "panda-c.log")
    assert answer is not None
    premises = dict(answer.premises)
    assert premises[LF.HANDLERS_READ] == LF.ASSUMED and premises[LF.STREAM_PROCESS] == LF.ASSUMED
    assert premises[C.MEMORY_PROFILING_OFF] == C.HOLDS and premises[C.MODULE_NAME] == C.HOLDS


def test_the_map_cannot_answer_says_none(fragment: SimpleNamespace) -> None:
    """The harness's C1: a file none of the table's rows holds, no table, a census the answer rests on absent."""
    assert LF.unread_writers_of(fragment, "panda-zzz.log") is None
    no_table = SimpleNamespace(**{**vars(fragment), "deployment": None})
    assert LF.unread_writers_of(no_table, "panda-a.log") is None
    for name in (C.MODULE_STORES, C.UNREAD_WRITERS):  # unread-writers has no premise key: only C1's own check sees it
        no_census = SimpleNamespace(**{**vars(fragment), "censuses": [one for one in fragment.censuses
                                                                     if one["name"] != name]})  # fmt: skip
        assert LF.unread_writers_of(no_census, "panda-a.log") is None, name


def test_a_mapping_is_refused(fragment: SimpleNamespace) -> None:
    with pytest.raises(TypeError, match="not a dict"):
        LF.unread_writers_of(dict(vars(fragment)), "panda-a.log")


def test_a_tie_that_stopped_is_unknown_with_its_reason_and_round_trips(fragment: SimpleNamespace) -> None:
    """The spec's v0.44.10 5b bullet: a tie whose walk reached a maker and stopped on a reason is unknown, the reason
    kept; a file-write says what its target is."""
    read = [P.unread_writer_from_json(one) for one in fragment.unread_writers]
    stopped = next(one for one in read if _at(one.site) == _line("@stopped"))
    assert stopped.logger is None and stopped.reason is not None
    assert P.unread_writer_from_json(P.unread_writer_json(stopped)) == stopped
    kinds = {_at(one.site): one.target_kind for one in read if one.form == "file-write"}
    assert kinds[_line("@directory")] == "other" and kinds[_line("@rename-a")] == "file-path"


# --- R633: four changes, planted before the fix (strict xfail on tree_5b1; the markers came off with it) ----------


@pytest.mark.parametrize("mark", ["@symlink", "@link", "@sqlite", "@shelve"])
def test_a_writer_whose_name_is_not_the_file_s_counts_everywhere(fragment: SimpleNamespace, mark: str) -> None:
    """R633 1 / 2: a link or symlink's new name writes into the old file; shelve / dbm / sqlite3 / fileinput write
    suffixed or backup names -- none names a table file by its last component: every file, path-unknown."""
    answer = LF.unread_writers_of(fragment, "panda-c.log")
    assert answer is not None and _entries(answer)[_line(mark)] == ("file-write", ("path-unknown",), ())


def test_a_descriptor_and_a_file_write_naming_no_kind_are_other(fragment: SimpleNamespace) -> None:
    """R633 3: the default is `other`; os.fdopen's target is a descriptor, like os.write's."""
    from bamboo.codemap.core import expr as E
    from bamboo.codemap.core.keys import Module, SiteKey, Span
    from tests.codemap_roots import FIXTURE

    read = [P.unread_writer_from_json(one) for one in fragment.unread_writers]
    kinds = {_at(one.site): one.target_kind for one in read if one.form == "file-write"}
    assert kinds[_line("@fdopen")] == "other"
    builder = UB.UnreadBuilder.__new__(UB.UnreadBuilder)
    builder.found = []
    site = SiteKey(Span(Module(FIXTURE, "pkg/m.py"), 99, 4, 99, 20), "call")
    builder._add(site, "file-write", target=E.Constant("/x/logs/panda-a.log", "str"))
    assert builder.found[0].target_kind == "other"


def test_an_answer_naming_a_premise_with_no_census_is_none(fragment: SimpleNamespace) -> None:
    """R633 4: a writer resting on callers-seen, on a fragment without the unheld-references census: no answer (C1),
    never a ("callers-seen", "None") verdict."""
    from bamboo.codemap.core.keys import Module, SiteKey, Span
    from tests.codemap_roots import FIXTURE

    site = SiteKey(Span(Module(FIXTURE, "pkg/m.py"), 98, 4, 98, 20), "call")
    planted = P.unread_writer_json(P.UnreadWriter(site, "handed-out", None, premises=(C.CALLERS_SEEN,)))
    held = SimpleNamespace(**{**vars(fragment), "unread_writers": [*fragment.unread_writers, planted],
                              "censuses": [one for one in fragment.censuses if one["name"] != C.UNHELD_REFERENCES]})
    assert LF.unread_writers_of(held, "panda-c.log") is None


@pytest.mark.parametrize("mark", ["@open-fd1", "@fdopen-2"])
def test_a_file_write_to_descriptor_1_or_2_is_a_std_stream(fragment: SimpleNamespace, mark: str) -> None:
    """R633's option, taken: a constant descriptor 1 / 2 is the process's stdout / stderr -- the stream-write row."""
    answer = LF.unread_writers_of(fragment, "panda-c.log")
    assert answer is not None
    assert _entries(answer)[_line(mark)] == ("file-write", ("assumed:stream-process",),
                                             ("panda_stderr.log", "panda_stdout.log"))  # fmt: skip


def test_an_older_record_still_reads_and_the_new_fields_round_trip(fragment: SimpleNamespace) -> None:
    """The querier's 088b22e7: a record written before 5b-1 (no target_kind, premises, reason) reads -- its
    file-write as `other`, counted everywhere --, and a record with every new field round-trips."""
    from bamboo.codemap.core import expr as E
    from bamboo.codemap.core.keys import Module, SiteKey, Span
    from tests.codemap_roots import FIXTURE

    site = SiteKey(Span(Module(FIXTURE, "pkg/m.py"), 97, 4, 97, 20), "call")
    older = {"site": P.K.to_json(site), "form": "file-write", "target": E.to_json(E.Constant("/x/logs/panda-a.log", "str"))}
    read = P.unread_writer_from_json(older)
    assert read.target_kind is None and read.premises == () and read.reason is None
    answer = LF.unread_writers_of(SimpleNamespace(**{**vars(fragment), "unread_writers": [
        *fragment.unread_writers, older]}), "panda-c.log")  # fmt: skip
    assert answer is not None and _entries(answer)[97] == ("file-write", ("path-unknown",), ())
    older_logger = {"site": P.K.to_json(site), "form": "handed-out", "logger": "unknown"}  # R634: a Logger form too
    read_logger = P.unread_writer_from_json(older_logger)
    assert read_logger.logger is None and read_logger.premises == () and read_logger.reason is None
    full = P.UnreadWriter(site, "handed-out", None, premises=(C.MODULE_STORES_SEEN, C.CALLERS_SEEN), reason="outside")
    assert P.unread_writer_from_json(P.unread_writer_json(full)) == full
    with pytest.raises(ValueError, match="walk's"):  # R634's option: the reason is one of the walk's closed reasons
        P.UnreadWriter(site, "handed-out", None, reason="no argument")
