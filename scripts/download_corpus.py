"""Download the demo corpus listed in corpus_manifest.json into data/raw.

With --api, also send every file to a running server's /ingest endpoint.

PDF and DOCX files are verified against a pinned SHA-256. Wikipedia pages are pinned by revision
id instead: the article text is fixed, but the surrounding page HTML changes on every request.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import TypedDict

import httpx

MANIFEST = Path(__file__).with_name("corpus_manifest.json")
USER_AGENT = "vietnamese-rag-qa/0.1 (demo corpus downloader)"


class Source(TypedDict):
    file: str
    title: str
    url: str
    sha256: str | None
    license: str


def matches(content: bytes, sha256: str | None) -> bool:
    return sha256 is None or hashlib.sha256(content).hexdigest() == sha256


def fetch(client: httpx.Client, url: str, attempts: int = 4) -> bytes:
    for attempt in range(1, attempts + 1):
        try:
            response = client.get(url)
            response.raise_for_status()
            return response.content
        except httpx.HTTPError as exc:
            if attempt == attempts:
                raise
            print(f"  retry {attempt}: {exc}", file=sys.stderr)
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def ingest(api: str, path: Path, title: str) -> None:
    with path.open("rb") as handle:
        response = httpx.post(
            f"{api.rstrip('/')}/ingest",
            files={"file": (path.name, handle)},
            data={"title": title},
            timeout=1800,
        )
    response.raise_for_status()
    result = response.json()
    print(f"ingested     {path.name}: {result['chunks']} chunks in {result['seconds']:.0f}s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument("--api", help="server to ingest into, e.g. http://localhost:8000")
    args = parser.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    sources: list[Source] = json.loads(MANIFEST.read_text(encoding="utf-8"))
    failures = 0
    headers = {"User-Agent": USER_AGENT}
    with httpx.Client(headers=headers, timeout=60, follow_redirects=True) as client:
        for source in sources:
            target = out / source["file"]
            if target.exists() and matches(target.read_bytes(), source["sha256"]):
                print(f"ok (cached)  {target}")
                continue
            try:
                content = fetch(client, source["url"])
            except httpx.HTTPError as exc:
                print(f"FAILED       {target}: {exc}", file=sys.stderr)
                failures += 1
                continue
            if not matches(content, source["sha256"]):
                print(f"FAILED       {target}: SHA-256 mismatch", file=sys.stderr)
                failures += 1
                continue
            target.write_bytes(content)
            print(f"downloaded   {target} ({len(content) / 1024:.0f} KB)")
            time.sleep(1)  # stay polite with Wikipedia
    if args.api:
        for source in sources:
            if (out / source["file"]).exists():
                ingest(args.api, out / source["file"], source["title"])
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
