"""The statements run by a runner that was handed to a function (:class:`runnerargs.Handed`).

``get_table_info(self.round_trip, ...)`` hands a method that runs a statement to a function, which runs one by the
name of its parameter: ``run("SELECT ...", {...})``.  No reader finds that call by a runner's name.  So the parameter
is followed from the call it is handed in to where the def it reaches uses it, over the placed calls: it may only be
called, or handed on in the same way.  Each statement so run has to start with SELECT (:mod:`panda.leads`, as for the
runs whose statements are not read), so it writes nothing.  Anything else -- a call that is not placed at one def, a
parameter stored, returned, compared, given another name or read in a function inside, a statement that may start
otherwise -- stops the build (:class:`runnerargs.UnreadRunnerCalls`).
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Collection, Iterable
from typing import TYPE_CHECKING, Any, NamedTuple, Optional

from bamboo.codemap.core import astwalk
from bamboo.codemap.core.calls import own_nodes
from bamboo.codemap.core.callsites import Target
from bamboo.codemap.core.declared import bound_in
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import DefKey, Module, SiteKey, Span
from bamboo.codemap.core.view import Sites
from bamboo.codemap.panda import sql
from bamboo.codemap.panda.leads import Leads
from bamboo.codemap.panda.runnerargs import Handed, UnreadRunnerCalls

if TYPE_CHECKING:
    from bamboo.codemap.panda.renderedtexts import Added

_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef)


class Followed(NamedTuple):
    """The calls handing a runner over, and the calls running a statement by a parameter it came in, each by place."""

    handing: tuple[str, ...]
    running: tuple[str, ...]


def follow(handed: Iterable[Handed], flow: FlowView, sites: Sites, leads: Callable[[SiteKey], Leads],
           span_of: Callable[[str, ast.AST], Span]) -> Followed:  # fmt: skip
    """Follow each runner of *handed* to the statements it runs; raise for what is not read, or may write."""
    reader = _Follower(flow, sites, leads)
    for one in handed:
        reader.hand(span_of(one.path, one.call), one.call, one.runner)
    if reader.refused:
        raise UnreadRunnerCalls(sorted(set(reader.refused)))
    return Followed(tuple(sorted(reader.handing)), tuple(sorted(reader.running)))


class _Follower:
    def __init__(self, flow: FlowView, sites: Sites, leads: Callable[[SiteKey], Leads]) -> None:
        self.flow, self.leads = flow, leads
        self.at = {one.site: one for one in sites.found}
        self.handing: set[str] = set()
        self.running: set[str] = set()
        self.refused: list[str] = []
        self._seen: set[tuple[DefKey, str]] = set()

    def hand(self, span: Span, call: ast.Call, runner: ast.expr) -> None:
        """*runner*, an argument of the *call* at *span*, followed into the def the call reaches."""
        place = f"{span.module.path}:{span.line}"
        self.handing.add(place)
        found = self._target(span)
        key = found.def_ if found is not None else None
        node = self.flow.node_of(key) if key is not None else None
        if found is None or key is None or not isinstance(node, _DEFS):
            self.refused.append(f"{place} (a runner handed to a call that is not placed at one function)")
            return
        name = _parameter(node, call, runner, bound=self.flow.index.records[key].cls is not None and found.via == "instance")
        if name is None:
            self.refused.append(f"{place} (a runner handed to {key.qualname} at no one parameter)")
        elif (key, name) not in self._seen:
            self._seen.add((key, name))
            self._uses(key, node, name)

    def _target(self, span: Span) -> Optional[Target]:
        site = self.at.get(SiteKey(span, "call"))
        if site is None or any(one.open is not None or one.placing is not None or one.closed is not None
                               for one in site.outcomes):  # fmt: skip
            return None
        found = {(one.def_, one.mode, one.rule, one.via): one for made in site.outcomes for one in made.targets}
        if len(found) != 1:
            return None
        (target,) = found.values()
        return target if target.mode == "inline" and target.rule is None else None

    def _uses(self, key: DefKey, node: ast.AST, name: str) -> None:
        own = {id(one) for one in own_nodes(node)}
        calls = [one for one in own_nodes(node) if isinstance(one, ast.Call)]
        run = {id(one.func): one for one in calls}
        given = {id(value): one for one in calls for value in (*one.args, *(key.value for key in one.keywords))}
        for one in astwalk.walk(node):
            if not isinstance(one, ast.Name) or one.id != name:
                continue
            place = f"{key.module.path}:{one.lineno}"
            if id(one) not in own or not isinstance(one.ctx, ast.Load):
                self.refused.append(f"{place} ({name}, a runner handed in, bound again or read in a function inside)")
            elif id(one) in run:
                self._run(self.flow._span(run[id(one)]), run[id(one)], place, name)
            elif id(one) in given:
                self.hand(self.flow._span(given[id(one)]), given[id(one)], one)
            else:
                self.refused.append(f"{place} ({name}, a runner handed in, neither called nor handed on)")

    def _run(self, span: Span, call: ast.Call, place: str, name: str) -> None:
        self.running.add(place)
        if not call.args or isinstance(call.args[0], ast.Starred):
            self.refused.append(f"{place} ({name}, a runner handed in, run with no statement at its place)")
            return
        found = self.leads(SiteKey(span, "call"))
        if not found.only_select:
            why = "; ".join([f"its texts start with {', '.join(found.words) or 'no word read'}", *found.unread])
            self.refused.append(f"{place} (a statement run by {name}, a runner handed in: {why})")


def _parameter(func: ast.AST, call: ast.Call, given: ast.expr, bound: bool) -> Optional[str]:
    """The parameter of *func* that *call* binds *given* to; None where that is not one."""
    assert isinstance(func, _DEFS)
    if any(isinstance(one, ast.Starred) for one in call.args):
        return None
    marks = {one.id for one in func.decorator_list if isinstance(one, ast.Name)}
    if len(marks) != len(func.decorator_list) or marks - {"staticmethod", "classmethod"}:
        return None  # a decorator may hand it on otherwise
    past = 1 if "classmethod" in marks or bound and "staticmethod" not in marks else 0
    names = [one.arg for one in (*func.args.posonlyargs, *func.args.args)][past:]
    for place, one in enumerate(call.args):
        if one is given:
            return names[place] if place < len(names) else None
    word = next((key.arg for key in call.keywords if key.value is given), None)
    return word if word in names or word in {one.arg for one in func.args.kwonlyargs} else None


class AddsMore(Exception):
    """Defs that add to the statement they are handed what is no comment, by their *names*: the corpus is read again with
    an open end to each statement handed to them (:func:`runnerargs.lay`)."""

    def __init__(self, names: frozenset[str]) -> None:
        self.names = names
        super().__init__(sorted(names))


def added_by_name(
    modules: Iterable[Any], index: Any, added: Callable[[ast.AST, ast.expr, Module], Optional["Added"]],
    told: Collection[str] = (),
) -> dict[str, tuple[str, ...]]:  # fmt: skip
    """What the statements run by each def's name rest on besides their own text: a def of the corpus that runs a statement
    it is handed may add comments to it, and the statement is read at the callers (``sql.runners``), where nothing says so.
    *added*: what a call's argument adds to the statement the def was handed, or None where that is not shown
    (``renderedtexts.TextsReader.added``).

    Where a def adds anything else behind it, every statement handed to a def of its name goes on with what is not known:
    :class:`AddsMore`, unless the trees were laid out *told* of the name.  Where it adds before it, or changes it, the build
    stops: no hole says where."""
    names = sql.runners()
    rests: dict[str, set[str]] = {}
    through: dict[str, set[str]] = {}
    refused = []
    more: set[str] = set()
    for source in modules:
        module = index.module_at(source.rel_path)
        for func in astwalk.walk(source.tree) if isinstance(module, Module) else ():
            if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)) or func.name not in names:
                continue
            if func.name in sql.CURSOR_RUNNERS:  # a call by a cursor's name lands in the driver
                continue
            for call in own_nodes(func):
                if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr in names
                        and (handed := sql.parameter_run(func, call))):  # fmt: skip
                    continue
                found = added(func, call.args[0], module) if _as_handed(func, call.args[0], handed) else None
                if found is None:
                    refused.append(f"{source.rel_path}:{call.lineno} {func.name} changes the statement it is handed")
                    continue
                if found.more:
                    more.add(func.name)
                rests.setdefault(func.name, set()).update(found.rests)
                through.setdefault(func.name, set()).add(call.func.attr)
    if refused:
        raise UnreadRunnerCalls(refused)
    grown = True
    while grown:  # a def that hands it on to another's name rests on what that one adds, and adds what it does
        grown = False
        for name, called in through.items():
            further = set().union(*(rests.get(one, set()) for one in called)) - rests[name]
            grown = grown or bool(further) or name not in more and not called.isdisjoint(more)
            rests[name] |= further
            more |= {name} if not called.isdisjoint(more) else set()
    if not more <= set(told):
        raise AddsMore(frozenset(more))
    return {name: tuple(sorted(held)) for name, held in rests.items() if held}


def _as_handed(func: ast.FunctionDef | ast.AsyncFunctionDef, text: ast.expr, handed: str) -> bool:
    """Whether the parameter *handed* goes into *text* as it came, its ends' blanks aside: added to, put into an f-string,
    given another name or chosen, and through nothing else that may change it; and whether no name that holds it on one way
    holds something else on another, or is bound in a form not read here."""
    given = dict(sql.given_to(func))
    for name, bindings in bound_in(func).items():
        handed_in = [] if name == handed else [(ast.Constant(None), False)]  # a parameter: what a caller gives it
        given[name] = [one for node, held in zip(bindings, given[name], strict=True)
                       for one in (handed_in if isinstance(node, ast.arg) else [held])]  # fmt: skip

    def reached(node: ast.AST) -> set[str]:
        """Every name whose value *node* may hold, through the names it is given."""
        found: set[str] = set()
        ahead = [node]
        while ahead:
            for one in ast.walk(ahead.pop()):
                if isinstance(one, ast.Name) and one.id not in found:
                    found.add(one.id)
                    ahead += [value[0] for value in given.get(one.id, ()) if value is not None]
        return found

    seen: set[str] = set()

    def kept(node: ast.expr) -> bool:
        if isinstance(node, ast.Name):
            if node.id in seen:
                return True
            seen.add(node.id)
            holds = handed in reached(node)
            return all(one is not None and kept(one[0]) and (one[1] or not holds or handed in reached(one[0]))
                       for one in given.get(node.id, ()))  # fmt: skip
        if handed not in reached(node):
            return True
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return kept(node.left) and kept(node.right)
        if isinstance(node, ast.JoinedStr):
            return all(map(kept, node.values))
        if isinstance(node, ast.FormattedValue):
            return node.conversion == -1 and node.format_spec is None and kept(node.value)
        if isinstance(node, ast.IfExp):
            return all(handed in reached(one) and kept(one) for one in (node.body, node.orelse))
        if isinstance(node, ast.NamedExpr):
            return kept(node.value)
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in sql.STRIPS
                and not node.args and not node.keywords and kept(node.func.value))  # fmt: skip

    return kept(text)
