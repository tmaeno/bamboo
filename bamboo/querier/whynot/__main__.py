"""Why a task or a job does not go on to a status, asked of PanDA's tables.

    python -m bamboo.querier.whynot make <map dump> --pin <checkout> --commit <sha> --out <book.json>
    python -m bamboo.querier.whynot ask <question.json> --book <book.json> --out <dir> [--reads <file>]

``make`` works out, once per pin, all that does not hang on a row, from a map made with ``--older-records`` (minutes,
and about 5 GB).  ``ask`` takes a stuck question with a ``to`` (``{"kind": "stuck", "subject": "JediTaskSpec.status",
"key": "1", "observed": "ready", "to": "running"}``), reads its rows by ``submit_db_read_request`` (run it where PanDA's
credentials load, as the fetch) and writes ``result.json``, ``out.txt`` and the answers read, ``reads.jsonl``.  With
``--reads`` it asks PanDA nothing and takes the answers from such a file.  A question that ends at a stop writes
``stop.json`` alone.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

from bamboo.querier import answer
from bamboo.querier.intake import Stop
from bamboo.querier.whynot.answer import Answerer
from bamboo.querier.whynot.asked import answered, take
from bamboo.querier.whynot.book import Book

#: queries -> the answer of the request
Read = Callable[[list[dict[str, Any]]], Awaitable[dict[str, Any]]]


class ReadsMismatch(ValueError):
    """The answers held are not those of the requests this question makes."""


def held(path: Path) -> Read:
    """The answers of a file ``reads.jsonl``, each only for the very queries it was asked by."""
    lines: Iterator[dict[str, Any]] = iter(
        [json.loads(line) for line in path.read_text().splitlines()]
    )

    async def read(queries: list[dict[str, Any]]) -> dict[str, Any]:
        one = next(lines, None)
        if one is None or one["queries"] != queries:
            raise ReadsMismatch(f"{path} holds no answer to {json.dumps(queries)}")
        response: dict[str, Any] = one["response"]
        return response

    return read


async def ask(question: dict[str, Any], book: Book, read: Read, out: Path) -> str:
    """How the question ended; what it gives is written into *out*."""
    out.mkdir(parents=True, exist_ok=True)
    reading = take(question, book)
    if isinstance(reading, Stop):
        return _stopped(reading, out)
    with (out / "reads.jsonl").open("w") as reads:
        for queries in reading.requests():
            response = await read(queries)
            reads.write(json.dumps({"queries": queries, "response": response}) + "\n")
            reads.flush()
            data = response.get("data") if response.get("success") else None
            whole = isinstance(data, dict) and "answers" in data
            reading.took(data if whole else None)
    run = answered(question, reading, Answerer(book))
    if isinstance(run, Stop):
        return _stopped(run, out)
    answer.write(run, out)
    return "answered"


def _stopped(stop: Stop, out: Path) -> str:
    said = {k: asdict(stop)[k] for k in ("form", "why", "need", "found", "found_at")}
    (out / "stop.json").write_text(json.dumps(said, indent=1) + "\n")
    return f"stopped: {stop.form}"


def make(dump: Path, pin: Path, commit: str, out: Path) -> None:
    from bamboo.querier import pinviews
    from bamboo.querier.whynot.make import made, records_of

    records = records_of(json.loads(dump.read_text()))
    book = made(
        records,
        pinviews.opened([dump], pin),
        hashlib.sha256(dump.read_bytes()).hexdigest(),
        commit,
    )
    out.write_text(json.dumps(book.to_json()) + "\n")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    does = parser.add_subparsers(dest="does", required=True)
    one = does.add_parser("make")
    one.add_argument("dump", type=Path)
    one.add_argument("--pin", type=Path, required=True)
    one.add_argument("--commit", required=True)
    one.add_argument("--out", type=Path, required=True)
    one = does.add_parser("ask")
    one.add_argument("question", type=Path)
    one.add_argument("--book", type=Path, required=True)
    one.add_argument("--out", type=Path, required=True)
    one.add_argument("--reads", type=Path)
    args = parser.parse_args(argv)
    if args.does == "make":
        make(args.dump, args.pin, args.commit, args.out)
        return 0
    if args.reads:
        read = held(args.reads)
    else:
        from bamboo.utils import panda_client

        read = panda_client.db_read
    question = json.loads(args.question.read_text())
    book = Book.from_json(json.loads(args.book.read_text()))
    print(asyncio.run(ask(question, book, read, args.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
