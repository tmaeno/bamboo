"""The map's public dump loader (spec 0.5; design p216 r1's ``core.dump``): a reader held to the published modules
loads a dump here, and makes its views with :func:`bamboo.codemap.core.view.sites_of_dump` -- the read path
``load_dump -> sites_of_dump -> callers_of`` (R1043, R1044).  :func:`load_dump` is
:func:`bamboo.codemap.core.store.load_dump`: the dump parsed and read through MapFragment, whose own validator puts a
format-2 dump's values back, and a dump built on another tree than *source_root* refused.  The model itself is not
published here: one loader, one home for it."""

from bamboo.codemap.core.store import load_dump as load_dump

__all__ = ["load_dump"]
