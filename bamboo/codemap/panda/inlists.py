"""PanDA's ``IN`` lists: the placeholders a statement's ``IN ({names})`` is given and the list whose elements fill them.

A list is built by pandacommon's ``get_sql_IN_bind_variables`` (:data:`IN_LIST_HELPER`) or numbered by hand
(:func:`numbered_lists`), by the function that runs the statement or at the top level of a module it imports.

- :func:`in_lists` and :func:`all_in_lists` read a function's tree; *types* gives the modules it imports, and without it
  only the function's own lists are read.  The build's statement readers ask through :mod:`bamboo.codemap.panda.sql`,
  which hands in the types of the calls it reads.
- :class:`InLists` answers by place: the hand-in of the bind reader (:class:`bamboo.codemap.panda.sqlruns.BindReader`)
  and of FlowView's ``mapping_keys``.
"""

from __future__ import annotations

import ast
import collections
import weakref
from typing import TYPE_CHECKING, Any, NamedTuple, Optional, Union, cast

from bamboo.codemap.core import callfacts
from bamboo.codemap.core.astwalk import walk
from bamboo.codemap.core.corpus import DefIndex, span_of
from bamboo.codemap.core.keys import Module, Span
from bamboo.codemap.sql import text as sqltext

if TYPE_CHECKING:
    from bamboo.codemap.core.calls import Types

_Func = Union[ast.FunctionDef, ast.AsyncFunctionDef]


#: The helper every ``IN`` list in the corpus is built with: it returns the
#: placeholders as one string and their values as a map, and both are spliced
#: in -- ``f"jobStatus IN ({names})"`` and ``varMap.update(values)``.  It is
#: pandacommon's, read as outside the corpus
#: (:data:`bamboo.codemap.core.callfacts.READ_OUTSIDE`), and what it does is
#: stated here once.
IN_LIST_HELPER = "get_sql_IN_bind_variables"


class InList(NamedTuple):
    """One ``IN`` list: the placeholder it stands for, and what fills it."""

    names: str
    values_map: str
    values: ast.expr
    bind: str
    site: ast.stmt
    #: The ``",".join(...)`` a list written out by hand spells its placeholders with (:func:`numbered_lists`); the
    #: helper's has none.
    join: Optional[ast.Call] = None


def in_lists(func: ast.AST, types: Optional["Types"] = None) -> dict[str, InList]:
    """``{name holding the placeholders: InList}`` for each list *func* builds.

    ``stat_var_names_str, stat_var_map = get_sql_IN_bind_variables(statList,
    prefix=":stat")``: the statement spells the list as one placeholder,
    ``:stat__in``, whose values are ``statList`` -- so ``jobStatus IN
    ({stat_var_names_str})`` reads as a predicate on a bind like any other,
    where it was a hole.  A list *func* tells apart from another its prefix
    spells alike is spelled by its own name (:func:`told_apart`).
    """
    found = dict(_own_lists(func))
    if types is not None:
        for name, held in _imported_lists(func, types).items():
            found.setdefault(name, held)
    spelled = told_apart(func, types)
    return {name: _respelled(held, spelled) for name, held in found.items()} if spelled else found


def told_apart(func: ast.AST, types: Optional["Types"] = None) -> dict[int, str]:
    """``{id(list's site): placeholder}`` for each list *func* spells by its own name rather than by its prefix: where
    *func* reads the names or the values map of two or more different lists one prefix spells alike, each of them the
    helper builds with ``value_as_suffix=True``, as ``{prefix}{names}__in``.

    Such a list's placeholders are the prefix and each value (``:type_trn_log``), so at run time two of them share a
    placeholder only where they share a value, which it binds to that value: neither displaces the other, and a
    statement holding both compares each term with its own list.  ``_get_tasks_datasets_with_unprocessed_inputs``'
    ``type IN ({tmp_var_names_str})`` (1819, MERGE_TYPES_var_str under ``merge_un_throttled is True``) and its jumbo
    term's ``type IN ({INPUT_TYPES_var_str})`` (1821) read ``:type_MERGE_TYPES_var_str__in`` and
    ``:type_INPUT_TYPES_var_str__in``, where both were ``:type___in`` and one run settled both with 1822's update.  A
    list of numbered placeholders keeps its prefix's spelling: two of them do share ``:p_0`` in one map."""
    apart: Optional[dict[int, str]] = _kept(func, "_in_lists_apart", types)
    if apart is not None:
        return apart
    lists = {id(one): one for one in _own_lists(func).values()}
    lists.update({id(one): one for one in getattr(func, "_in_lists_all", [])})
    if types is not None:
        lists.update({id(one): one for one in _imported_lists(func, types).values()})
    read = {node.id for node in walk(func) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    by_bind: dict[str, list[InList]] = collections.defaultdict(list)
    for one in lists.values():
        if one.names in read or one.values_map in read:
            by_bind[one.bind].append(one)
    found: dict[int, str] = {}
    for bind, held in by_bind.items():
        if len({one.names for one in held}) < 2:
            continue
        prefix = bind[: -len(sqltext.IN_LIST_SUFFIX)]
        for one in held:
            if _value_suffixed(one.site):
                found[id(one.site)] = f"{prefix}{one.names}{sqltext.IN_LIST_SUFFIX}"
    _keep(func, "_in_lists_apart", types, found)
    return found


def _kept(func: ast.AST, name: str, types: Optional["Types"]) -> Any:
    """What :func:`_keep` kept on *func* under *name* for this *types* and no other; else None.

    Both objects are held weakly and compared as objects.  An address (``id``) names another ``Types`` once the first
    is gone, which would then be handed the first's lists; and a deep copy of a tree carries its functions'
    attributes, where a :func:`told_apart` answer names the first tree's statements."""
    held = getattr(func, name, None)
    if held is None or held[0]() is not func:
        return None
    asked = held[1]() if held[1] is not None else None
    return held[2] if asked is types and (held[1] is None) == (types is None) else None


def _keep(func: ast.AST, name: str, types: Optional["Types"], found: object) -> None:
    """Keep *found*, read for *types*, on *func* (:func:`_kept`)."""
    setattr(func, name, (weakref.ref(func), weakref.ref(types) if types is not None else None, found))


def _value_suffixed(site: ast.stmt) -> bool:
    """Whether *site* is a call of the helper with ``value_as_suffix=True``: its placeholders are its values."""
    call = getattr(site, "value", None)
    return isinstance(call, ast.Call) and any(
        keyword.arg == "value_as_suffix" and isinstance(keyword.value, ast.Constant) and keyword.value.value is True
        for keyword in call.keywords
    )


def _respelled(held: InList, spelled: dict[int, str]) -> InList:
    """*held* under the placeholder :func:`told_apart` spells it with, if any."""
    bind = spelled.get(id(held.site))
    return held._replace(bind=bind) if bind is not None else held


def _own_lists(scope: ast.AST) -> dict[str, InList]:
    """The lists *scope* builds itself; a module's, at its top level."""
    held = getattr(scope, "_in_lists", None)
    if held is not None:
        kept: dict[str, InList] = held
        return kept
    found: dict[str, InList] = {}
    nodes = scope.body if isinstance(scope, ast.Module) else walk(scope)
    for node in nodes:
        if not (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Tuple)
            and len(node.targets[0].elts) == 2
            and all(isinstance(one, ast.Name) for one in node.targets[0].elts)
            and isinstance(node.value, ast.Call)
            and node.value.args
        ):
            continue
        called = node.value.func
        if (called.attr if isinstance(called, ast.Attribute) else getattr(called, "id", "")) != IN_LIST_HELPER:
            continue
        prefix = next(
            (
                keyword.value.value
                for keyword in node.value.keywords
                if keyword.arg == "prefix" and isinstance(keyword.value, ast.Constant)
            ),
            None,
        )
        if prefix is None and len(node.value.args) > 1 and isinstance(node.value.args[1], ast.Constant):
            prefix = node.value.args[1].value
        prefix = prefix if isinstance(prefix, str) and prefix else ":in"
        names, values_map = (one.id for one in node.targets[0].elts)  # type: ignore[attr-defined]
        found[names] = InList(names, values_map, node.value.args[0], f"{prefix}{sqltext.IN_LIST_SUFFIX}", node)
    every = list(found.values())
    if not isinstance(scope, ast.Module):
        for held in numbered_lists(scope):
            found.setdefault(held.names, held)
            every.append(held)
    scope._in_lists = found  # type: ignore[attr-defined]
    scope._in_lists_all = every  # type: ignore[attr-defined]
    return found


def all_in_lists(func: ast.AST, types: Optional["Types"] = None) -> list[InList]:
    """Every ``IN`` list *func* builds itself, each by its own site: a name joined twice is two lists --
    reassignShare's ``jtid_bindings``, over the parameter's shard and again over the rows its SELECT returned, each
    filled into a ``var_map`` of its own.  :func:`in_lists` keeps one list a name (the first), for the readers that
    know a list only by its name.  Spelled as :func:`in_lists` spells them."""
    _own_lists(func)
    every: list[InList] = getattr(func, "_in_lists_all", [])
    spelled = told_apart(func, types)
    return [_respelled(one, spelled) for one in every] if spelled else every


def numbered_lists(func: ast.AST) -> list[InList]:
    """The ``IN`` lists *func* writes out by hand, read as the helper's, in line order: a loop binding each element of
    a list under a numbered placeholder and a text joining those placeholders --

        for i, command_id in enumerate(command_ids):
            var_map[f":command_id{i}"] = command_id
        command_id_bindings = ",".join(f":command_id{i}" for i in range(len(command_ids)))

    (worker_module's getCommands), or with a counter ``i += 1`` over ``for _task_id in shard`` and the element bound
    converted (reassignShare's ``jedi_task_id = int(_task_id)``).  The values are the loop's list.  A loop unpacking
    each row of a list of rows, ``for (_task_id,) in res:`` (reassignShare's second list, over its SELECT's rows), binds
    one of the names it unpacks: the values are then the fill's own value, read where the loop binds it -- each
    element is that value, a row's column.  The join's range is ``len`` of the loop's list, or of a container the same
    loop fills once per pass with the value it binds -- shorter where it drops duplicates (reassignShare's
    ``shard_taskid_set``): the IN holds some of the list's elements then, never a placeholder the loop did not bind:
    the container made empty before the loop and filled nowhere else, the counter started at 0 before it and added to
    after the bind.  The loop read is the last one before the join, by line, among *func*'s own (not a nested
    function's).  A name joined twice is two lists, one a join.  Any other loop or join is not read: a value that is
    not an element (a subscript of a row), a placeholder used alone (a ``CASE WHEN gshare=:leave{i}``)."""
    from bamboo.codemap.core.calls import own_nodes

    found: list[InList] = []
    nodes = list(own_nodes(func))
    loops = [node for node in nodes if isinstance(node, ast.For)]
    for node in nodes:
        joined = _numbered_join(node)
        if joined is None:
            continue
        names, call, prefix, length = joined
        # The last loop before the join that binds these placeholders is the one it joins; read it, or nothing.
        before = [loop for loop in loops if loop.end_lineno is not None and loop.end_lineno < node.lineno]  # type: ignore[attr-defined]
        binding = [loop for loop in before if _binds_numbered(loop, prefix)]
        if not binding:
            continue
        loop = max(binding, key=lambda one: one.end_lineno or 0)
        filled = _numbered_fill(loop, prefix, nodes)
        if filled is None or not _within(loop, length, filled[2], nodes):
            continue
        values_map, site, bound = filled
        values = (
            bound
            if isinstance(loop.target, ast.Tuple) and not _enumerated(loop)
            else loop.iter.args[0]  # type: ignore[attr-defined]
            if _enumerated(loop)
            else loop.iter
        )
        found.append(InList(names, values_map, values, f"{prefix}{sqltext.IN_LIST_SUFFIX}", site, call))
    return sorted(found, key=lambda one: (one.site.lineno, one.site.col_offset))


def _binds_numbered(loop: ast.For, prefix: str) -> bool:
    """Whether *loop*'s body binds a placeholder ``f"{prefix}{...}"`` of a map."""
    return any(
        isinstance(one, ast.Assign)
        and len(one.targets) == 1
        and isinstance(one.targets[0], ast.Subscript)
        and isinstance(one.targets[0].slice, ast.JoinedStr)
        and isinstance(one.targets[0].slice.values[0], ast.Constant)
        and one.targets[0].slice.values[0].value == prefix
        for one in loop.body
    )


def _numbered_join(node: ast.AST) -> Optional[tuple[str, ast.Call, str, ast.expr]]:
    """``(names, join, prefix, n)`` of ``names = sep.join(f"{prefix}{i}" for i in range(len(n)))``; else ``None``."""
    if not (
        isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "join"
        and len(node.value.args) == 1
        and not node.value.keywords
        and isinstance(node.value.args[0], (ast.GeneratorExp, ast.ListComp))
    ):
        return None
    made = node.value.args[0]
    if len(made.generators) != 1 or made.generators[0].ifs or not isinstance(made.generators[0].target, ast.Name):
        return None
    counter, over = made.generators[0].target.id, made.generators[0].iter
    prefix = _numbered_placeholder(made.elt, counter)
    if not (
        prefix is not None
        and isinstance(over, ast.Call)
        and isinstance(over.func, ast.Name)
        and over.func.id == "range"
        and len(over.args) == 1
        and isinstance(over.args[0], ast.Call)
        and isinstance(over.args[0].func, ast.Name)
        and over.args[0].func.id == "len"
        and len(over.args[0].args) == 1
    ):
        return None
    return node.targets[0].id, node.value, prefix, over.args[0].args[0]


def _numbered_placeholder(text: ast.AST, counter: str) -> Optional[str]:
    """``:p`` of the f-string ``f":p{counter}"``; else ``None``."""
    if not (isinstance(text, ast.JoinedStr) and len(text.values) == 2):
        return None
    head, tail = text.values
    if not (
        isinstance(head, ast.Constant)
        and isinstance(head.value, str)
        and head.value.startswith(":")
        and isinstance(tail, ast.FormattedValue)
        and tail.conversion == -1
        and tail.format_spec is None
        and isinstance(tail.value, ast.Name)
        and tail.value.id == counter
    ):
        return None
    return head.value


def _enumerated(loop: ast.For) -> bool:
    """Whether *loop* is ``for i, v in enumerate(xs)`` over a name or an attribute."""
    return (
        isinstance(loop.target, ast.Tuple)
        and len(loop.target.elts) == 2
        and all(isinstance(one, ast.Name) for one in loop.target.elts)
        and isinstance(loop.iter, ast.Call)
        and isinstance(loop.iter.func, ast.Name)
        and loop.iter.func.id == "enumerate"
        and len(loop.iter.args) == 1
        and not loop.iter.keywords
        and isinstance(loop.iter.args[0], (ast.Name, ast.Attribute))
    )


def _numbered_fill(loop: ast.For, prefix: str, nodes: list[ast.AST]) -> Optional[tuple[str, ast.stmt, ast.expr]]:
    """``(map, site, value)`` where *loop* binds each element of its list -- the element (a name it binds, or one of
    the names it unpacks a row into), or it converted, or a name the loop binds to that -- as ``map[f"{prefix}{i}"] =
    value`` once per pass, ``i`` its enumerate's position or a counter set to 0 before the loop (by line, among
    *nodes*) and added 1 to once per pass after the bind; else ``None``."""
    counted: Optional[ast.stmt] = None
    elements: frozenset[str]
    if _enumerated(loop):
        counter, element = (cast(ast.Name, one).id for one in cast(ast.Tuple, loop.target).elts)
        elements = frozenset({element})
    elif isinstance(loop.iter, (ast.Name, ast.Attribute)) and (
        isinstance(loop.target, ast.Name)
        or (
            isinstance(loop.target, ast.Tuple)
            and loop.target.elts
            and all(isinstance(one, ast.Name) for one in loop.target.elts)
        )
    ):
        # A row unpacked (``for (_task_id,) in res``): each name it binds is an element of that row.
        elements = frozenset(
            [loop.target.id]
            if isinstance(loop.target, ast.Name)
            else [cast(ast.Name, one).id for one in cast(ast.Tuple, loop.target).elts]
        )
        added = [
            one
            for one in loop.body
            if isinstance(one, ast.AugAssign)
            and isinstance(one.op, ast.Add)
            and isinstance(one.target, ast.Name)
            and isinstance(one.value, ast.Constant)
            and one.value.value == 1
        ]
        if len(added) != 1:
            return None
        counted = added[0]
        counter = cast(ast.Name, cast(ast.AugAssign, counted).target).id
        set_before = [
            one
            for one in nodes
            if isinstance(one, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == counter for target in one.targets)
            and one.lineno < loop.lineno
        ]
        if not set_before or not (
            isinstance(set_before[-1].value, ast.Constant) and set_before[-1].value.value == 0
        ):
            return None
    else:
        return None
    named = {
        one.targets[0].id: one.value
        for one in loop.body
        if isinstance(one, ast.Assign) and len(one.targets) == 1 and isinstance(one.targets[0], ast.Name)
    }
    for one in loop.body:
        if not (
            isinstance(one, ast.Assign)
            and len(one.targets) == 1
            and isinstance(one.targets[0], ast.Subscript)
            and isinstance(one.targets[0].value, ast.Name)
            and _numbered_placeholder(one.targets[0].slice, counter) == prefix
        ):
            continue
        if counted is not None and loop.body.index(counted) < loop.body.index(one):
            return None
        value = one.value
        given = named.get(value.id) if isinstance(value, ast.Name) and value.id not in elements else value
        if given is not None and any(_is_element(given, element) for element in elements):
            return one.targets[0].value.id, one, value
    return None


def _is_element(value: ast.expr, element: str) -> bool:
    """Whether *value* is the loop's element, or a builtin conversion of it (``int(_task_id)``)."""
    while (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id in ("int", "str", "float")
        and len(value.args) == 1
        and not value.keywords
    ):
        value = value.args[0]
    return isinstance(value, ast.Name) and value.id == element


def _within(loop: ast.For, length: ast.expr, bound: ast.expr, nodes: list[ast.AST]) -> bool:
    """Whether the join's ``len(length)`` is no more than *loop*'s passes: the loop's list, or a container made empty
    before the loop (by line, among *nodes*) that *loop* fills once per pass with the value it binds
    (``shard_taskid_set = set()``, ``shard_taskid_set.add(jedi_task_id)``) and nothing else fills."""
    listed = loop.iter.args[0] if _enumerated(loop) else loop.iter  # type: ignore[attr-defined]
    if ast.unparse(length) == ast.unparse(listed):
        return True
    if not isinstance(length, ast.Name):
        return False
    held = length.id
    fills = [
        one
        for one in nodes
        if isinstance(one, ast.Call)
        and isinstance(one.func, ast.Attribute)
        and isinstance(one.func.value, ast.Name)
        and one.func.value.id == held
        and one.func.attr in callfacts.CHANGING
    ]
    stored = [
        one
        for one in nodes
        if isinstance(one, (ast.Assign, ast.AnnAssign, ast.AugAssign))
        and any(
            (isinstance(target, ast.Name) and target.id == held)
            or (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id == held)
            for target in (one.targets if isinstance(one, ast.Assign) else [one.target])
        )
    ]
    made = [one for one in stored if one.lineno < loop.lineno]
    return (
        len(fills) == 1
        and any(
            isinstance(one, ast.Expr)
            and one.value is fills[0]
            and len(fills[0].args) == 1
            and fills[0].func.attr in ("add", "append")  # type: ignore[attr-defined]
            and ast.unparse(fills[0].args[0]) == ast.unparse(bound)
            for one in loop.body
        )
        and len(stored) == len(made) >= 1
        and isinstance(made[-1], (ast.Assign, ast.AnnAssign))
        and _made_empty(made[-1].value)
    )


def _made_empty(value: Optional[ast.expr]) -> bool:
    """Whether *value* makes an empty container: ``set()``, ``list()``, ``dict()``, ``[]``, ``{}``."""
    if isinstance(value, (ast.List, ast.Dict)):
        return not (value.elts if isinstance(value, ast.List) else value.keys)
    return (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id in ("set", "list", "dict")
        and not value.args
        and not value.keywords
    )


def _imported_lists(func: ast.AST, types: "Types") -> dict[str, InList]:
    """The lists another module builds at its top level and *func*'s module imports.

    ``INPUT_TYPES_var_str, INPUT_TYPES_var_map = get_sql_IN_bind_variables(
    JediDatasetSpec.getInputTypes(), ...)`` is written once in
    ``JediDatasetSpec.py`` and spliced into statements across the proxy
    modules, under the names they import it as.
    """
    imported: Optional[dict[str, InList]] = _kept(func, "_imported_lists", types)
    if imported is not None:
        return imported
    file = types.file_of(func)
    imports = types.imports(file) if file is not None else {}
    local = {held: name for name, held in imports.items()}
    found: dict[str, InList] = {}
    for name, (module, attribute) in imports.items():
        where = types.module_file(module)
        tree = types.tree(where) if where else None
        held = _own_lists(tree).get(attribute) if tree is not None else None
        if held is None:
            continue
        values_map = local.get((module, held.values_map))
        if values_map is None:
            continue
        found[name] = held._replace(names=name, values_map=values_map)
    _keep(func, "_imported_lists", types, found)
    return found


class Listed(NamedTuple):
    """One IN list the hand-in names: the list filling its placeholder, and the statement making the placeholder (the
    helper's call, or the store of a list numbered by hand) -- the line a seed names where no write of the bind
    map fills it (``sql.bound_values``)."""

    values: Span
    site: Span


class InLists:
    """panda's IN-list hand-in, beside the runner names: :func:`in_lists` over the build's own trees, read once a
    function.  :meth:`spans` gives the placeholders of the function holding a statement; :meth:`maps` the keys an
    update of one list's values map writes (FlowView's ``mapping_keys`` hook, spec v0.28)."""

    def __init__(self, types: "Types", index: DefIndex) -> None:
        self.types = types
        self.index = index
        self._funcs: dict[str, list[_Func]] = {}
        self._names: dict[str, dict[tuple[int, int], str]] = {}
        self._lists: dict[tuple[str, int, int], list[InList]] = {}
        self._spans: dict[tuple[str, int, int], dict[str, Listed]] = {}
        self._maps: dict[tuple[Span, Span], Optional[dict[object, Optional[Span]]]] = {}

    def _holder(self, path: str, line: int) -> Optional[tuple[tuple[str, int, int], _Func]]:
        """The innermost function holding *line* of the module at *path*, with its place."""
        funcs = self._funcs.get(path)
        if funcs is None:
            tree = self.types.tree(path)
            funcs = self._funcs[path] = (
                []
                if tree is None
                else [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
            )
        holders = [node for node in funcs if node.lineno <= line <= (node.end_lineno or node.lineno)]
        if not holders:
            return None
        func = max(holders, key=lambda node: node.lineno)
        return (path, func.lineno, func.col_offset), func

    def _listed(self, place: tuple[str, int, int], func: ast.AST) -> list[InList]:
        """The lists *func* reads -- its names or its values map: :func:`in_lists` gives every list the module imports
        as well, and two of them one prefix spells alike share one placeholder where *func* reads only one
        (:func:`told_apart` respells them only where both are read)."""
        listed = self._lists.get(place)
        if listed is None:
            read = {node.id for node in ast.walk(func) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
            listed = self._lists[place] = [
                one for one in in_lists(func, self.types).values() if one.names in read or one.values_map in read
            ]
        return listed

    def spans(self, at: Span) -> dict[str, Listed]:
        """The IN-list placeholders of the function holding *at*: each placeholder bind, the Span of the list filling
        it and of the statement making it, in whichever module declares them."""
        held = self._holder(at.module.path, at.line)
        if held is None:
            return {}
        place, func = held
        found = self._spans.get(place)
        if found is None:
            found = {}
            for listed in self._listed(place, func):
                module = self.index.module_at(self.types.file_of(listed.values) or at.module.path)
                made = self.index.module_at(self.types.file_of(listed.site) or at.module.path)
                if isinstance(module, Module) and isinstance(made, Module):
                    found[listed.bind] = Listed(span_of(module, listed.values), span_of(made, listed.site))
            self._spans[place] = found
        return found

    def maps(self, statement: Span, mapping: Span) -> Optional[dict[object, Optional[Span]]]:
        """The keys of the mapping an update hands (``var_map.update(names_map)``), where it is the values map of an
        IN list the function holding the update builds: the placeholder, and the list filling it.  None for any other
        mapping."""
        key = (statement, mapping)
        if key in self._maps:
            return self._maps[key]
        found = self._maps[key] = self._read_map(statement, mapping)
        return found

    def _read_map(self, statement: Span, mapping: Span) -> Optional[dict[object, Optional[Span]]]:
        held = self._holder(statement.module.path, statement.line)
        if held is None:
            return None
        place, func = held
        names = self._names.get(statement.module.path)
        if names is None:
            names = {}
            tree = self.types.tree(statement.module.path)
            for node in ast.walk(tree) if tree is not None else ():
                if isinstance(node, ast.Name):
                    names.setdefault((node.lineno, node.col_offset), node.id)
            self._names[statement.module.path] = names
        name = names.get((mapping.line, mapping.col))
        if name is None:
            return None
        found: dict[object, Optional[Span]] = {}
        for listed in self._listed(place, func):
            if listed.values_map == name:
                file = self.types.file_of(listed.values) or statement.module.path
                module = self.index.module_at(file)
                found[listed.bind] = span_of(module, listed.values) if isinstance(module, Module) else None
        return found or None
