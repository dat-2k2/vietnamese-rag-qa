"""Command line: `vnrag ingest data/raw` and `vnrag ask "..."`."""

import argparse
import json
import logging
import sys
from pathlib import Path

from vnrag.config import get_settings
from vnrag.ingest.loaders import LOADERS, DocumentError
from vnrag.models import RetrievalMode
from vnrag.pipeline import build_pipeline


def _titles(manifest: Path | None) -> dict[str, str]:
    if manifest is None:
        return {}
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    return {entry["file"]: entry["title"] for entry in entries}


def main() -> int:
    parser = argparse.ArgumentParser(prog="vnrag", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="index a file or a folder")
    ingest.add_argument("path", type=Path)
    ingest.add_argument("--manifest", type=Path, help="JSON list with `file` and `title`")
    ask = commands.add_parser("ask", help="ask one question")
    ask.add_argument("question")
    ask.add_argument("--mode", type=RetrievalMode, choices=list(RetrievalMode))
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    if args.command == "ask":
        result = build_pipeline(get_settings()).ask(args.question, args.mode)
        print(result.answer)
        return 0

    root: Path = args.path
    files = (
        [root]
        if root.is_file()
        else sorted(p for p in root.glob("*") if p.suffix.lower() in LOADERS)
    )
    if not files:
        print(f"no supported files in {root}", file=sys.stderr)
        return 1
    titles = _titles(args.manifest)
    pipeline = build_pipeline(get_settings())
    failures = 0
    for path in files:
        try:
            done = pipeline.ingest(path, title=titles.get(path.name))
            print(f"{done.file}: {done.chunks} chunks in {done.seconds:.1f}s")
        except DocumentError as exc:
            print(f"skipped: {exc}", file=sys.stderr)
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
