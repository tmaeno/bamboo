"""The fill record (E6; M2b step 9, design_e6 d2, the auditor's R1500 / R1508 / R1509): panda.fillrecords.build over
a fixture package, read through the build's own door (core.calls on the package, sql.across_calls, fills' origin
reader)."""

from __future__ import annotations

import ast
import dataclasses
from types import SimpleNamespace
from typing import Any

import bamboo.codemap.panda  # noqa: F401  -- sets the SQL dialect, as the build does
from bamboo.codemap.core.keys import AttributeKey, Module, SiteKey, Span
from bamboo.codemap.panda import fillrecords as FR
from bamboo.codemap.panda import sql as panda_sql
from bamboo.codemap.panda.sqlruns import StatementRun
from bamboo.codemap.sql import keys as K
from bamboo.codemap.sql.statement import read_statement
from tests.codemap_roots import FIXTURE

_SPEC = '''\
from collections import UserDict


class Spec(object):
    _attributes = ("id", "status")
    __slots__ = _attributes + ("_changed",)

    def __init__(self):
        for attr in self._attributes:
            object.__setattr__(self, attr, None)

    def __getattribute__(self, name):
        ret = object.__getattribute__(self, name)
        if ret is None:
            return "NULL"
        return ret

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)
        object.__setattr__(self, "_changed", True)

    def __setstate__(self, state):
        for i in range(len(self._attributes)):
            object.__setattr__(self, self._attributes[i], state[i])

    def pack(self, values):
        for i in range(len(self._attributes)):
            attr = self._attributes[i]
            val = values[i]
            object.__setattr__(self, attr, val)

    @classmethod
    def columnNames(cls):
        return ",".join(cls._attributes)


class Prop(object):
    _attributes = ("id", "status")

    def pack(self, values):
        for attr, value in zip(self._attributes, values):
            object.__setattr__(self, attr, value)

    @property
    def status(self):
        return "x"


class Loose(object):
    _attributes = tuple(name for name in ("id", "status"))

    def pack(self, values):
        for attr, value in zip(self._attributes, values):
            object.__setattr__(self, attr, value)


class Named(object):
    attributes = ("id", "status")
    status = None
    _limits = {"status": 8}

    def pack(self, values):
        for i in range(len(self.attributes)):
            object.__setattr__(self, self.attributes[i], values[i])


_field = property(lambda self: 1)


class Described(object):
    _attributes = ("id", "status")
    status = _field

    def pack(self, values):
        for attr, value in zip(self._attributes, values):
            object.__setattr__(self, attr, value)


class Outside(UserDict):
    _attributes = ("id", "status")

    def pack(self, values):
        for attr, value in zip(self._attributes, values):
            object.__setattr__(self, attr, value)


class Converted(object):
    _attributes = ("id", "status")

    def pack(self, values):
        for i in range(len(self._attributes)):
            attr = self._attributes[i]
            val = str(values[i])
            object.__setattr__(self, attr, val)


class Plain(object):
    _attributes = ("id", "status")

    def pack(self, values):
        """DatasetSpec's form."""
        for i, attr in enumerate(self._attributes):
            val = values[i]
            setattr(self, attr, val)


class Rebound(object):
    _attributes = ("id", "status")
    _attributes = ("status", "id")

    def pack(self, values):
        for attr, value in zip(self._attributes, values):
            object.__setattr__(self, attr, value)


class Base(object):
    _attributes = ("id", "status")

    def pack(self, values):
        for attr, value in zip(self._attributes, values):
            object.__setattr__(self, attr, value)


class Sub(Base):
    def pack(self, values):
        for attr, value in zip(self._attributes, values):
            object.__setattr__(self, attr, value or 0)


class Worker(object):
    _attributes = ("id", "status")

    def pack(self, values):
        for attr, value in zip(self._attributes, values):
            object.__setattr__(self, attr, value)


class Shadowed(object):
    _attributes = ("id", "status")

    def pack(self, values):
        for attr, value in zip(self._attributes, values):
            object.__setattr__(self, attr, value)


class Masked(object):
    _attributes = ("id", "status")

    def __getattribute__(self, name):
        return object.__getattribute__(self, name.lower())

    def pack(self, values):
        for attr, value in zip(self._attributes, values):
            object.__setattr__(self, attr, value)


class Installed(object):
    _attributes = ("id", "status")

    def pack(self, values):
        for attr, value in zip(self._attributes, values):
            object.__setattr__(self, attr, value)


class Classy(object):
    _attributes = ("id", "status")

    @classmethod
    def setup(cls):
        cls.status = property(lambda self: 1)

    def pack(self, values):
        for attr, value in zip(self._attributes, values):
            object.__setattr__(self, attr, value)


Installed.status = property(lambda self: 1)
Spec.reserved = True


def update_worker(worker: Worker, data):
    for key in data:
        if hasattr(worker, key):
            setattr(worker, key, data[key])


def reset(one: Shadowed):
    one._attributes = ("status", "id")
'''

_PROXY = '''\
from pkg.spec import Base, Classy, Converted, Described, Installed, Loose, Masked, Named, Outside, Plain, Prop, \\
    Rebound, Shadowed, Spec, Worker


class Proxy:
    def peek(self, pid):
        sql = "SELECT id,status FROM t WHERE id=:id"
        self.cur.execute(sql, {":id": pid})
        res = self.cur.fetchall()
        job = Spec()
        job.pack(res[0])
        return job

    def one(self, pid):
        sql = "SELECT id,status FROM t WHERE id=:id"
        self.cur.execute(sql, {":id": pid})
        row = self.cur.fetchone()
        job = Spec()
        job.pack(row)
        return job

    def each(self):
        sql = "SELECT id,status FROM t"
        self.cur.execute(sql, {})
        found = []
        for row in self.cur.fetchall():
            job = Spec()
            job.pack(row)
            found.append(job)
        return found

    def handed(self, row):
        job = Spec()
        job.pack(row)
        return job

    def status_only(self, pid):
        sql = "SELECT status FROM t WHERE id=:id"
        self.cur.execute(sql, {":id": pid})
        job = Spec()
        (job.status,) = self.cur.fetchone()
        return job

    def through_property(self, pid):
        sql = "SELECT id,status FROM t WHERE id=:id"
        self.cur.execute(sql, {":id": pid})
        res = self.cur.fetchall()
        job = Prop()
        job.pack(res[0])
        return job

    def loose(self, pid):
        sql = "SELECT id,status FROM t WHERE id=:id"
        self.cur.execute(sql, {":id": pid})
        res = self.cur.fetchall()
        job = Loose()
        job.pack(res[0])
        return job

    def other_order(self, pid):
        sql = "SELECT status,id FROM t WHERE id=:id"
        self.cur.execute(sql, {":id": pid})
        res = self.cur.fetchall()
        job = Spec()
        job.pack(res[0])
        return job
    def named(self, pid):
        sql = "SELECT id,status FROM t WHERE id=:id"
        self.cur.execute(sql, {":id": pid})
        res = self.cur.fetchall()
        job = Named()
        job.pack(res[0])
        return job

    def described(self, pid):
        sql = "SELECT id,status FROM t WHERE id=:id"
        self.cur.execute(sql, {":id": pid})
        res = self.cur.fetchall()
        job = Described()
        job.pack(res[0])
        return job

    def outside(self, pid):
        sql = "SELECT id,status FROM t WHERE id=:id"
        self.cur.execute(sql, {":id": pid})
        res = self.cur.fetchall()
        job = Outside()
        job.pack(res[0])
        return job

    def converted(self, pid):
        sql = "SELECT id,status FROM t WHERE id=:id"
        self.cur.execute(sql, {":id": pid})
        res = self.cur.fetchall()
        job = Converted()
        job.pack(res[0])
        return job

    def plain(self, pid):
        sql = "SELECT id,status FROM t WHERE id=:id"
        self.cur.execute(sql, {":id": pid})
        res = self.cur.fetchall()
        job = Plain()
        job.pack(res[0])
        return job

    def rebound(self, pid):
        sql = "SELECT id,status FROM t WHERE id=:id"
        self.cur.execute(sql, {":id": pid})
        res = self.cur.fetchall()
        job = Rebound()
        job.pack(res[0])
        return job

    def declared(self, job: Base, pid):
        sql = "SELECT id,status FROM t WHERE id=:id"
        self.cur.execute(sql, {":id": pid})
        res = self.cur.fetchall()
        job.pack(res[0])
        return job

    def declared_alone(self, job: Spec, pid):
        sql = "SELECT id,status FROM t WHERE id=:id"
        self.cur.execute(sql, {":id": pid})
        res = self.cur.fetchall()
        job.pack(res[0])
        return job

    def worker(self, pid):
        sql = "SELECT id,status FROM t WHERE id=:id"
        self.cur.execute(sql, {":id": pid})
        res = self.cur.fetchall()
        job = Worker()
        job.pack(res[0])
        return job

    def shadowed(self, pid):
        sql = "SELECT id,status FROM t WHERE id=:id"
        self.cur.execute(sql, {":id": pid})
        res = self.cur.fetchall()
        job = Shadowed()
        job.pack(res[0])
        return job

    def masked(self, pid):
        sql = "SELECT id,status FROM t WHERE id=:id"
        self.cur.execute(sql, {":id": pid})
        res = self.cur.fetchall()
        job = Masked()
        job.pack(res[0])
        return job

    def installed(self, pid):
        sql = "SELECT id,status FROM t WHERE id=:id"
        self.cur.execute(sql, {":id": pid})
        res = self.cur.fetchall()
        job = Installed()
        job.pack(res[0])
        return job

    def classy(self, pid):
        sql = "SELECT id,status FROM t WHERE id=:id"
        self.cur.execute(sql, {":id": pid})
        res = self.cur.fetchall()
        job = Classy()
        job.pack(res[0])
        return job
'''


def _line(source: str, needle: str, after: str = "") -> int:
    lines = source.splitlines()
    start = next(number for number, line in enumerate(lines, 1) if after in line) if after else 1
    return next(number for number, line in enumerate(lines, 1) if number >= start and needle in line)


def _stamped(instances: Any) -> Any:
    """A fragment whose stamp records *instances* as the build stamps it (censusbuild), for verdict_in."""
    from bamboo.codemap.core.census import census_json
    from bamboo.codemap.core.models import MapFragment
    from bamboo.codemap.panda import censusbuild

    stamp = census_json(censusbuild.instance_stores_stamp(instances))
    return MapFragment(map_id="m", derived_from="v", censuses=[stamp])


def _build(tmp_path: Any, unread: tuple[int, ...] = (), extra: str = "") -> tuple[dict[int, FR.Fill], FR.Counts, Any]:
    """The fixture package's fills, with a SELECT run at every execute (but the lines in *unread*), each statement's
    text as its rendering and the package's instance-stores census (*extra*: one more module's source)."""
    from bamboo.codemap.core import calls as calls_mod
    from bamboo.codemap.core import instancestores
    from bamboo.codemap.core.corpus import span_of
    from bamboo.codemap.core.declared import Declared
    from tests.codemap_roots import fixture_roots

    root = tmp_path / "pkg"
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "spec.py").write_text(_SPEC)
    (root / "proxy.py").write_text(_PROXY)
    if extra:
        (root / "extra.py").write_text(extra)
    calls = calls_mod.Calls(calls_mod.Types(fixture_roots({"pkg": root}), {}))
    index = calls.index
    instances = instancestores.census(
        index.trees.items(), lambda node: held.key if (held := index.record_of(node)) is not None else None,
        [key for key, one in index.records.items() if one.kind == "class"], calls.typed.mro,
        instancestores.receivers_of(calls.typed), instancestores.constant_of(Declared(calls)))
    modules = [SimpleNamespace(rel_path=module.path, tree=tree) for module, tree in calls.index.trees.items()]
    proxy = next(module for module in modules if module.rel_path.endswith("proxy.py"))
    proxy_module = calls.index.module_at(proxy.rel_path)
    texts: dict[tuple[str, int], list[str]] = {}
    statements = []
    for node in ast.walk(proxy.tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "execute":
            func = next(one for one in ast.walk(proxy.tree) if isinstance(one, ast.FunctionDef)
                        and one.lineno <= node.lineno <= (one.end_lineno or one.lineno))  # fmt: skip
            text = next(one.value.value for one in ast.walk(func) if isinstance(one, ast.Assign)
                        and isinstance(one.value, ast.Constant) and isinstance(one.value.value, str))  # fmt: skip
            texts[(proxy.rel_path, node.lineno)] = [text]
            site = SiteKey(span_of(proxy_module, node), "call")
            what = text if node.lineno not in unread else "UPDATE t SET a=1"
            statements.append(read_statement(K.StatementKey(site, K.digest(what)), what, (), lambda column: None))
            if node.lineno in unread:  # and a SELECT another call of the line runs
                beside = SiteKey(dataclasses.replace(site.span, col=site.span.end_col + 2, end_col=site.span.end_col + 9), "call")
                statements.append(read_statement(K.StatementKey(beside, K.digest(text)), text, (), lambda column: None))
    with panda_sql.across_calls(calls):
        found, counts = FR.build(modules, calls, calls.index, span_of, FR.selects([StatementRun(one.key.site, [one.key], {}, True, "rendered") for one in statements],
                                                                         statements), texts, instances,
                                 FR.verdict_in(_stamped(instances)))  # fmt: skip
    by_line = {(one.site.span.line if isinstance(one.site, SiteKey) else one.site.line): one for one in found}
    return by_line, counts, calls


def test_f44_s_shape_a_whole_object_packed_from_the_first_fetched_row(tmp_path):
    """peekJob's form: fetchall, res[0], a class whose own __setattr__ and __slots__ do not touch pack's
    object.__setattr__ stores: pick at 0, the read site's key, attributes all, store raw."""
    fills, _counts, _calls = _build(tmp_path)
    fill = fills[_line(_PROXY, "job.pack(res[0])", "def peek")]
    assert (fill.object, fill.cls, fill.pick, fill.index, fill.attributes, fill.store) == (
        "job", "Spec", "at", 0, "all", "raw")
    assert isinstance(fill.read, SiteKey) and fill.read.span.line == _line(_PROXY, "self.cur.execute", "def peek")


def test_fetchone_and_a_loop_over_the_rows_are_one_and_each(tmp_path):
    fills, _counts, _calls = _build(tmp_path)
    assert fills[_line(_PROXY, "job.pack(row)", "def one")].pick == "one"
    looped = fills[_line(_PROXY, "job.pack(row)", "def each")]
    assert (looped.pick, looped.index, looped.attributes, looped.store) == ("each", None, "all", "raw")


def test_a_row_handed_in_reads_nothing_and_fails_closed(tmp_path):
    fills, counts, _calls = _build(tmp_path)
    fill = fills[_line(_PROXY, "job.pack(row)", "def handed")]
    assert (fill.pick, fill.read, fill.attributes) == ("open", None, "open")
    assert any(one.endswith(f":{_line(_PROXY, 'job.pack(row)', 'def handed')}") for one in counts.read_null)


def test_a_tuple_fill_names_its_attribute_and_its_store_is_open_through_a_defined_setattr(tmp_path):
    fills, _counts, calls = _build(tmp_path)
    fill = fills[_line(_PROXY, "(job.status,) = self.cur.fetchone()")]
    (key,) = fill.attributes
    assert isinstance(key, AttributeKey) and key.name == "status" and key.owner.qualname == "Spec"
    assert (fill.pick, fill.store, fill.cls) == ("one", "open", None)


def test_a_property_named_as_an_attribute_opens_the_store(tmp_path):
    fills, _counts, _calls = _build(tmp_path)
    fill = fills[_line(_PROXY, "job.pack(res[0])", "def through_property")]
    assert (fill.cls, fill.attributes, fill.store) == ("Prop", "all", "open")


def test_an_attribute_list_not_read_or_a_select_in_another_order_opens_the_pairing(tmp_path):
    fills, _counts, _calls = _build(tmp_path)
    assert fills[_line(_PROXY, "job.pack(res[0])", "def loose")].attributes == "open"
    assert fills[_line(_PROXY, "job.pack(res[0])", "def other_order")].attributes == "open"


def test_a_run_that_is_no_select_gives_read_null(tmp_path):
    peek_execute = _line(_PROXY, "self.cur.execute", "def peek")
    fills, _counts, _calls = _build(tmp_path, unread=(peek_execute,))
    fill = fills[_line(_PROXY, "job.pack(res[0])", "def peek")]
    assert (fill.read, fill.attributes) == (None, "open")


def test_a_call_runs_a_select_where_every_text_of_it_is_read_and_is_one():
    span = Span(Module(FIXTURE, "pkg/m.py"), 3, 0, 3, 9)
    one, other = SiteKey(span, "call"), SiteKey(Span(span.module, 3, 12, 3, 20), "call")  # on one line
    pick, drop = "SELECT a FROM t", "DELETE FROM t WHERE a IN (SELECT a FROM u)"

    def said(*texts, complete=True, site=one, held=None):
        statements = [read_statement(K.StatementKey(site, K.digest(text)), text, (), lambda column: None) for text in texts]
        run = StatementRun(site, [statement.key for statement in statements], {}, complete, "rendered")
        return [run], statements[:held]

    assert FR.selects(*said(pick, "SELECT b FROM t")) == {one}
    (runs, statements), (beside, dropped) = said(pick), said(drop, site=other)
    assert FR.selects(runs + beside, statements + dropped) == {one}
    assert FR.selects(*said(pick, drop)) == frozenset() == FR.selects(*said(drop, pick))
    assert FR.selects(*said(pick, complete=False)) == frozenset()  # another text of it is not read
    assert FR.selects(*said()) == frozenset() == FR.selects(*said(pick, "SELECT c FROM t", held=1))


def test_the_fill_reads_back_from_its_json(tmp_path):
    fills, counts, _calls = _build(tmp_path)
    for fill in fills.values():
        assert FR.fill_from_json(FR.fill_json(fill)) == fill
    assert counts.fills == len(fills) and counts.classes["constructor"] >= 1


def test_the_attribute_list_is_the_one_the_pack_iterates_and_literal_class_attributes_keep_the_store_raw(tmp_path):
    """JediTaskSpec's form (R1509): its pack iterates `self.attributes`, not `_attributes`; a class attribute of a
    filled name holding a literal (`status = None`) and a non-literal of another name keep the store raw."""
    fills, _counts, _calls = _build(tmp_path)
    fill = fills[_line(_PROXY, "job.pack(res[0])", "def named")]
    assert (fill.cls, fill.attributes, fill.store) == ("Named", "all", "raw")


def test_a_non_literal_class_attribute_of_a_filled_name_or_an_outside_base_opens_the_store(tmp_path):
    """R1509 (a): `status = _field` may be a descriptor (it is: a property); R1509 (b): a base outside the corpus has
    descriptors no one read."""
    fills, _counts, _calls = _build(tmp_path)
    assert fills[_line(_PROXY, "job.pack(res[0])", "def described")].store == "open"
    assert fills[_line(_PROXY, "job.pack(res[0])", "def outside")].store == "open"


def test_a_pack_not_in_its_shape_opens_both_the_pairing_and_the_store(tmp_path):
    """The pack is read by its shape, a positive list: a value converted on its way (`str(values[i])`) is no
    element handed on unchanged, so neither "all" nor "raw" holds."""
    fills, _counts, _calls = _build(tmp_path)
    fill = fills[_line(_PROXY, "job.pack(res[0])", "def converted")]
    assert (fill.cls, fill.attributes, fill.store) == ("Converted", "open", "open")


def test_a_pack_by_setattr_pairs_the_attributes_but_its_store_runs_the_class_s_code(tmp_path):
    """DatasetSpec's and WorkQueue's form: enumerate over the list, `setattr(self, attr, val)`."""
    fills, _counts, _calls = _build(tmp_path)
    fill = fills[_line(_PROXY, "job.pack(res[0])", "def plain")]
    assert (fill.cls, fill.attributes, fill.store) == ("Plain", "all", "open")


def test_an_attribute_list_bound_twice_is_not_read(tmp_path):
    """The class body's last binding is the class's; one bound twice is not read (heldfrom._class_binds): the first
    binding matches the select, the second does not."""
    fills, _counts, _calls = _build(tmp_path)
    assert fills[_line(_PROXY, "job.pack(res[0])", "def rebound")].attributes == "open"


def test_a_declared_class_reads_every_corpus_subclass_s_pack(tmp_path):
    """R1508 1: by a declared type, the runtime class may be any corpus subclass; Sub's pack converts the value, so
    the fill's pairing and store are open.  Spec, with no subclass, keeps both."""
    fills, counts, _calls = _build(tmp_path)
    fill = fills[_line(_PROXY, "job.pack(res[0])", "def declared(")]
    assert (fill.cls, fill.attributes, fill.store) == ("Base", "open", "open")
    alone = fills[_line(_PROXY, "job.pack(res[0])", "def declared_alone")]
    assert (alone.cls, alone.attributes, alone.store) == ("Spec", "all", "raw")
    assert counts.classes["declared"] == 2


def test_the_census_keeps_the_list_through_its_own_loops_its_setattr_funnel_and_a_getattribute_in_shape(tmp_path):
    """R1513: Spec's __init__ and __setstate__ store by computed names drawn from its own list (A), its __setattr__
    forwards its name (B), and its __getattribute__ is JobSpec's; F44's fill stays "all", on instance-stores-seen."""
    fills, _counts, _calls = _build(tmp_path)
    fill = fills[_line(_PROXY, "job.pack(res[0])", "def peek")]
    assert (fill.attributes, fill.store, fill.premises) == ("all", "raw", (("instance-stores-seen", "holds"),))


def test_a_store_of_any_name_on_the_class_or_of_the_list_s_name_opens_the_pairing(tmp_path):
    """R1513 3 (C): `setattr(worker, key, ...)` with a key from data (worker_module.py's); a plain store of the
    list's name on a typed receiver; a __getattribute__ not in the shape."""
    fills, _counts, _calls = _build(tmp_path)
    for function in ("def worker", "def shadowed", "def masked"):
        fill = fills[_line(_PROXY, "job.pack(res[0])", function)]
        assert (fill.attributes, fill.store, fill.premises) == ("open", "raw", ()), function


def test_an_every_name_mark_opens_every_pairing(tmp_path):
    """A store by a computed name on a receiver of no type read, its name no constant display's: every name."""
    fills, _counts, _calls = _build(tmp_path, extra="def put(obj, key, value):\n    setattr(obj, key, value)\n")
    assert fills[_line(_PROXY, "job.pack(res[0])", "def peek")].attributes == "open"


def test_a_raw_store_by_a_declared_class_rests_on_subclasses_in_corpus(tmp_path):
    """R1512: a declared class's store is read on every corpus subclass's MRO, so "raw" adds subclasses-in-corpus."""
    fills, _counts, _calls = _build(tmp_path)
    alone = fills[_line(_PROXY, "job.pack(res[0])", "def declared_alone")]
    assert alone.premises == (("instance-stores-seen", "holds"), ("subclasses-in-corpus", "assumed"))


def test_a_store_on_the_class_object_outside_its_body_is_read_by_the_literal_rule(tmp_path):
    """R1518: `Installed.status = property(...)` at module level and a classmethod's `cls.status = property(...)` put a
    descriptor at a filled name the class body does not show; `Spec.reserved = True` is a literal and keeps F44's
    store raw."""
    fills, _counts, _calls = _build(tmp_path)
    for function in ("def installed", "def classy"):
        fill = fills[_line(_PROXY, "job.pack(res[0])", function)]
        assert (fill.attributes, fill.store) == ("all", "open"), function
    assert fills[_line(_PROXY, "job.pack(res[0])", "def peek")].store == "raw"


def test_a_premise_s_verdict_is_its_census_s_and_a_view_only_key_is_assumed():
    """R1524: Fill.premises are (key, verdict) pairs -- a census key's verdict off the fragment's stamp, a view-only
    key (subclasses-in-corpus) assumed; a census key the stamp does not record is a build error, not a guess."""
    from bamboo.codemap.core.instancestores import InstanceStores
    from bamboo.codemap.core.models import MapFragment

    verdict = FR.verdict_in(_stamped(InstanceStores()))
    assert (verdict("instance-stores-seen"), verdict("subclasses-in-corpus")) == ("holds", "assumed")
    bare = FR.verdict_in(MapFragment(map_id="m", derived_from="v"))
    assert bare("subclasses-in-corpus") == "assumed"
    try:
        bare("instance-stores-seen")
    except ValueError:
        pass
    else:
        raise AssertionError("an unstamped census key must not be guessed")
