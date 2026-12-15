"""R608: every core reader that takes a dump fragment and reads its fields with a default refuses a Mapping with a
TypeError naming the expected type, instead of reading a dict as "no field" (the querier's R587 trap: a dict passed to
forms_of read as "no census" and stopped every def with reference:no-census, silently).

Written as strict-xfail locks before the door was built (each read ``store.require_fragment`` first); the markers
came off in the change that built it.
"""

from types import SimpleNamespace

import pytest

from bamboo.codemap.core import census as C
from bamboo.codemap.core import deployment as D
from bamboo.codemap.core import prints as P
from bamboo.codemap.core import saves as S
from bamboo.codemap.core import store
from bamboo.codemap.core import unheld as U
from bamboo.codemap.core.keys import DefKey, Module
from bamboo.codemap.panda import logfiles as LF
from tests.codemap_roots import FIXTURE

READERS = {
    "deployment_of": lambda fragment: D.deployment_of(fragment),
    "distribution_of": lambda fragment: D.distribution_of(fragment, "panda-server"),
    "censuses_of": lambda fragment: C.censuses_of(fragment),
    "census_of": lambda fragment: C.census_of(fragment, C.UNHELD_REFERENCES),
    "premise_of": lambda fragment: C.premise_of(fragment, C.CALLERS_SEEN),
    "forms_of": lambda fragment: U.forms_of(fragment),
    "_run_by": lambda fragment: S._run_by(fragment, "pkg/m.py::f"),
    "handed_loggers_of": lambda fragment: P.handed_loggers_of(fragment, DefKey(Module(FIXTURE, "pkg/m.py"), "f"), 0),
    "LogFilesReader": lambda fragment: LF.LogFilesReader(fragment),
}


@pytest.mark.parametrize("reader", sorted(READERS))
def test_a_fragment_reader_refuses_a_mapping(reader: str) -> None:
    assert callable(store.require_fragment)
    with pytest.raises(TypeError, match="not a dict"):
        READERS[reader]({"censuses": [], "loggers": [], "deployment": None})


@pytest.mark.parametrize("reader", sorted(READERS))
def test_a_fragment_reader_still_reads_an_object(reader: str) -> None:
    """The door refuses a Mapping only: an attribute namespace with no such field reads as today."""
    assert callable(store.require_fragment)
    READERS[reader](SimpleNamespace(censuses=None, loggers=[], print_sites=[], stream_redirects=[],
                                    handed_loggers=None, deployment=None, distributions=[], reach_graph=[]))  # fmt: skip
