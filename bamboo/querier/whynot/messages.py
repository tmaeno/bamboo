"""PanDA's own messages: who sends one to a receiver, and what the sender puts in it.

The map gives the edges whose message type it could read.  A send whose type a configuration sets is a way to every
receiver that may take it; what it sends as the id is the argument at the place where the same sending function takes
the id at the edges that were read.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from .walk import Code

#: The type of a message whose type only the configuration says.
BY_CONFIGURATION = "a type that the configuration sets"


class Send(NamedTuple):
    sender: str
    line: int
    receiver: str
    type: str
    sent: dict[str, str]  #: key of the message -> the expression sent
    keys_read: frozenset[str]  #: the keys the receiver reads

    @property
    def at(self) -> str:
        return f"{self.sender.split('::')[0]}:{self.line}"

    @property
    def by_configuration(self) -> bool:
        return self.type == BY_CONFIGURATION


def sends(records: Mapping[str, Any], code: "Code") -> list[Send]:
    from .walk import called_name

    out: list[Send] = []
    reads: dict[str, set[str]] = defaultdict(set)
    places: dict[str, set[tuple[str, int]]] = defaultdict(set)
    for one in records["message_edges"]:
        keys = {r["key"] for r in one["reads"]}
        send = Send(
            one["sender"],
            int(one["line"]),
            one["receiver"],
            one["msg_type"],
            dict(one["sent"]),
            frozenset(keys),
        )
        out.append(send)
        reads[send.receiver] |= keys
        for call in code.calls_over(send.at):
            for i, argument in enumerate(call.args):
                for key, expression in send.sent.items():
                    if ast.unparse(argument) == expression:
                        places[called_name(call)].add((key, i))
    seen = set()
    for one in records["message_receivers"]:
        for open_send in one["senders_open"]:
            if (one["receiver"], open_send) in seen:
                continue
            seen.add((one["receiver"], open_send))
            sender, line = open_send.rsplit(":", 1)
            sent = {
                key: ast.unparse(call.args[i])
                for call in code.calls_over(f"{sender.split('::')[0]}:{line}")
                for key, i in places.get(called_name(call), ())
                if i < len(call.args)
            }
            keys = reads.get(one["receiver"]) or set(sent)
            out.append(
                Send(
                    sender,
                    int(line),
                    one["receiver"],
                    BY_CONFIGURATION,
                    sent,
                    frozenset(keys),
                )
            )
    return out
