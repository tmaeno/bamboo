"""Why a column of a task or a job holds the value its row was written with.

    python -m bamboo.querier.whyvalue make <map dump> --pin <checkout> --commit <sha> --out <book.json>
    python -m bamboo.querier.whyvalue answer <questions.json> --pin <checkout> --book <book.json> --out <answers.json>

``make`` lists, once per pin, every line that puts a column (about a minute).  ``answer`` takes a list of questions, each
with the fields of :class:`~.answer.Question`, and gives an answer for each.  Both load PanDA's own classes from the
checkout, so each is a process of its own; ``pandacommon`` has to be importable.  Nothing is asked of PanDA: the rows are
handed in the question.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Optional

from .answer import Answerer, Question
from .book import Book, BookMismatch, NoSuchColumn
from .make import made, records_of, sha256_of
from .panda import Panda
from .pin import Pin
from .source import Source


def make(dump: Path, pin: Path, commit: str, out: Path) -> None:
    held = dump.read_bytes()
    records = records_of(
        json.loads(gzip.decompress(held) if dump.suffix == ".gz" else held)
    )
    source = Source(pin)
    made(
        records, source, Panda(source), hashlib.sha256(held).hexdigest(), commit
    ).write(out)


def opened(pin: Path, book: Path) -> Answerer:
    """What answers on this checkout, refused where the book was made of another."""
    source, held = Source(pin), Book.read(book)
    if sha256_of(source) != held.source:
        raise BookMismatch(
            f"the book was made of {held.commit}, and {pin} holds other files"
        )
    return Answerer(
        Pin(source, Panda(source), held.calls_in(source), held.sent_by()), held
    )


def answered(answerer: Answerer, asked: dict[str, Any]) -> dict[str, Any]:
    try:
        return answerer.answer(Question(**asked))
    except NoSuchColumn as e:
        return {
            "column": asked["column"],
            "stopped": f"no line puts a column of this name: {e}",
        }
    except Exception as e:  # the other questions are answered all the same
        return {
            "column": asked.get("column"),
            "failed": f"{type(e).__name__}: {e}",
        }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    does = parser.add_subparsers(dest="does", required=True)
    one = does.add_parser("make")
    one.add_argument("dump", type=Path)
    one.add_argument("--pin", type=Path, required=True)
    one.add_argument("--commit", required=True)
    one.add_argument("--out", type=Path, required=True)
    one = does.add_parser("answer")
    one.add_argument("questions", type=Path)
    one.add_argument("--pin", type=Path, required=True)
    one.add_argument("--book", type=Path, required=True)
    one.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.does == "make":
        make(args.dump, args.pin, args.commit, args.out)
        return 0
    answerer = opened(args.pin, args.book)
    answers = [
        answered(answerer, asked) for asked in json.loads(args.questions.read_text())
    ]
    args.out.write_text(json.dumps(answers, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
