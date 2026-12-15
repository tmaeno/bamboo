"""core.deployment (M1 step 4b; the auditor's R553 / R556, the querier's c4eefbd1): the deployment stamp's form and its
refusals, and the readers -- deployment_of, rows_of, state_of, dialect_of, distribution_of -- on a fragment with the
stamp and on one without it."""

from __future__ import annotations

import pytest

from bamboo.codemap.core import deployment as D
from bamboo.codemap.core import store
from bamboo.codemap.core.models import DistributionStamp, MapFragment

_ROWS = (
    D.DeployRow("panda-a.log", "server", D.LISTED_NONEMPTY, 3, 2, -40.0, "2026-12-04T20:18:12Z"),
    D.DeployRow("panda-a.log", "jedi", D.NOT_LISTED, 0, 0, None, "2026-12-04T20:18:12Z"),
    D.DeployRow("panda-b.log", "server", D.LISTED_EMPTY, 2, 0, 3600.0, "2026-12-04T20:18:12Z"),
)


def _stamp(**given) -> D.DeploymentStamp:  # type: ignore[no-untyped-def]
    fields = {"path": "/t/n6.json", "sha256": "d9", "taken_by": "harness", "source_kind": D.SOURCE_KIND,
              "answers": {"from": "2026-10-14", "to": "2026-12-04", "count": 540}, "rows": _ROWS,
              "dialect": D.Dialect("Oracle", "2026-12-04", D.SQLPLUS_DB_IS_SERVICE_DB)}  # fmt: skip
    return D.DeploymentStamp(**{**fields, **given})


def _fragment(stamp) -> MapFragment:  # type: ignore[no-untyped-def]
    held = None if stamp is None else D.deployment_json(stamp)
    return MapFragment(map_id="panda", derived_from="source-root:/pin", deployment=held,
                       distributions=[DistributionStamp(system="panda", distribution="panda-database", packages=[],
                                                        version="cbc79221f7", basis="given")])  # fmt: skip


@pytest.mark.parametrize("row", [
    ("f", "server", D.LISTED_NONEMPTY, 2, 0, 1.0, "d"),  # nonempty 0
    ("f", "server", D.LISTED_EMPTY, 0, 0, 1.0, "d"),  # listing 0
    ("f", "server", D.LISTED_EMPTY, 2, 1, 1.0, "d"),  # nonempty > 0
    ("f", "server", D.NOT_LISTED, 1, 0, None, "d"),  # listed
    ("f", "server", D.LISTED_NONEMPTY, 2, 1, None, "d"),  # a listed row's lag null
    ("f", "server", D.NOT_LISTED, 0, 0, 5.0, "d"),  # a lag where nothing is listed
    ("f", "server", "listed", 1, 1, 1.0, "d"),  # no such state
    ("f", "server", D.LISTED_NONEMPTY, 0, 3, 1.0, "d"),  # more non-empty than listing (the querier's 32f0d5a9)
    ("f", "server", D.LISTED_NONEMPTY, 2, 5, 1.0, "d"),
    ("f", "server", D.NOT_LISTED, -1, -1, None, "d"),  # a negative count
    ("f", "server", D.LISTED_NONEMPTY, True, True, 1.0, "d"),  # a bool for a count (R565)
])
def test_a_row_the_counts_do_not_bear_is_refused(row):
    with pytest.raises(ValueError):
        D.DeployRow(*row)


def test_a_negative_lag_is_by_design():
    assert D.DeployRow("f", "server", D.LISTED_NONEMPTY, 1, 1, -12.5, "d").newest_lag_s == -12.5


@pytest.mark.parametrize("given", [
    {"rows": (_ROWS[0], _ROWS[0])},  # a (file, group) repeated
    {"answers": {"from": "x", "count": 1}},
])
def test_a_stamp_not_of_its_form_is_refused(given):
    with pytest.raises(ValueError):
        _stamp(**given)


def test_a_dialect_premise_not_known_is_refused():
    with pytest.raises(ValueError):
        D.Dialect("Oracle", "d", "the harness's own words")


def test_the_stamp_round_trips_and_a_dump_holds_it_after_derived_from():
    stamp = _stamp()
    assert D.deployment_from_json(D.deployment_json(stamp)) == stamp
    text = store.factored_json(_fragment(stamp))
    assert text.index('"derived_from"') < text.index('"deployment"')
    assert D.deployment_of(MapFragment.model_validate_json(text)) == stamp


def test_without_the_input_every_reader_says_unknown():
    """A fragment with no deployment: None from each reader, and the field left out of the dump."""
    bare = _fragment(None)
    assert '"deployment"' not in store.factored_json(bare)
    assert D.deployment_of(bare) is None and D.rows_of(bare, "panda-a.log") is None
    assert D.state_of(bare, "panda-a.log", "server") is None and D.dialect_of(bare) is None


def test_a_file_with_no_row_is_unknown_never_not_listed():
    held = _fragment(_stamp())
    assert [one.group for one in D.rows_of(held, "panda-a.log") or ()] == ["server", "jedi"]
    assert D.state_of(held, "panda-a.log", "jedi") == D.NOT_LISTED  # a row that says it
    assert D.rows_of(held, "panda-z.log") == [] and D.state_of(held, "panda-z.log", "server") is None
    assert D.state_of(held, "panda-b.log", "jedi") is None  # no row for that group: unknown


def test_the_dialect_and_the_distributions_read_back():
    held = _fragment(_stamp())
    dialect = D.dialect_of(held)
    assert dialect is not None and dialect.premise == D.SQLPLUS_DB_IS_SERVICE_DB
    assert D.SQLPLUS_DB_IS_SERVICE_DB in D.PREMISE_TEXTS
    database = D.distribution_of(held, "panda-database")
    assert database is not None and database.version == "cbc79221f7" and database.basis == "given"
    assert D.distribution_of(held, "panda-common") is None
