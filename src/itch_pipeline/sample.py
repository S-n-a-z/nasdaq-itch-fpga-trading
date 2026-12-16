"""Extract one symbol from the beginning of a Nasdaq ITCH sample archive."""

from __future__ import annotations

import gzip
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen

MAX_DOWNLOAD_BYTES = 768 * 1024**2
BLOCK_BYTES = 8 * 1024**2
PREFETCH = 4


def _download_block(url: str, start: int) -> tuple[bytes, int]:
    end = min(start + BLOCK_BYTES, MAX_DOWNLOAD_BYTES) - 1
    request = Request(url, headers={"Range": f"bytes={start}-{end}"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=20) as response:
                content_range = response.headers.get("Content-Range", "")
                info = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                if response.status != 206 or info is None:
                    raise ValueError("the archive server did not return the requested byte range")
                first, last, total = map(int, info.groups())
                if first != start or last != min(end, total - 1):
                    raise ValueError(f"unexpected archive byte range: {content_range}")
                expected = last - first + 1
                data = response.read(expected)
                if len(data) != expected:
                    raise EOFError(f"incomplete archive block at byte {start:,}")
                return data, total
        except (OSError, HTTPException, EOFError) as exc:
            if attempt == 2:
                raise OSError(f"archive block at byte {start:,} failed after three requests") from exc
    raise AssertionError("unreachable download retry state")


class _ArchivePrefix:
    """A gzip-readable stream of ordered, independently retriable HTTP ranges."""

    def __init__(self, url: str, workers: ThreadPoolExecutor) -> None:
        self.url = url
        self.workers = workers
        self.offset = 0
        self.limit = MAX_DOWNLOAD_BYTES
        self.pending = {}
        self.current = memoryview(b"")
        self._prefetch()

    def _prefetch(self) -> None:
        while len(self.pending) < PREFETCH and self.offset < self.limit:
            self.pending[self.offset] = self.workers.submit(_download_block, self.url, self.offset)
            self.offset += BLOCK_BYTES

    def read(self, size: int) -> bytes:
        if size < 0:
            raise ValueError("archive reads must specify a nonnegative size")
        parts = []
        while size:
            if not self.current:
                if not self.pending:
                    break
                start = next(iter(self.pending))
                if start >= self.limit:
                    break
                block, total = self.pending.pop(start).result()
                self.limit = min(self.limit, total)
                self.current = memoryview(block)
                self._prefetch()
            count = min(size, len(self.current))
            parts.append(self.current[:count])
            self.current = self.current[count:]
            size -= count
        return b"".join(parts)


def capture_symbol(url: str, path: Path, *, symbol: str, end_ns: int) -> None:
    """Keep system events and one stock locate through the requested feed time."""
    encoded_symbol = symbol.strip().upper().encode("ascii")
    if not 1 <= len(encoded_symbol) <= 8:
        raise ValueError("the ITCH symbol must have one to eight ASCII characters")
    stock_field = encoded_symbol.ljust(8)
    locate = None
    retained = 0
    path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        print(f"Capturing {symbol} from the Nasdaq archive", flush=True)
        with ThreadPoolExecutor(max_workers=PREFETCH) as workers:
            archive = _ArchivePrefix(url, workers)
            with gzip.GzipFile(fileobj=archive) as feed, staged.open("wb") as output:
                try:
                    frame = 0
                    while prefix := feed.read(2):
                        frame += 1
                        length = int.from_bytes(prefix, "big")
                        payload = feed.read(length)
                        if len(prefix) != 2 or len(payload) != length or length < 11:
                            raise ValueError(f"malformed sample frame {frame:,}")
                        timestamp = int.from_bytes(payload[5:11], "big")
                        if timestamp >= end_ns:
                            break
                        message_type = payload[:1]
                        stock_locate = payload[1:3]
                        if message_type == b"R" and payload[11:19] == stock_field:
                            locate = stock_locate
                        if message_type == b"S" or stock_locate == locate:
                            output.write(prefix + payload)
                            retained += 1
                        if frame % 2_000_000 == 0:
                            print(f"Read {frame:,} frames from the exchange archive", flush=True)
                    else:
                        raise ValueError("the archive ended before the requested feed time")
                except EOFError as exc:
                    raise ValueError("the bounded archive prefix ended before the requested feed time") from exc
        if locate is None or not retained:
            raise ValueError(f"no ITCH data found for {symbol} before the requested feed time")
        staged.replace(path)
    print(f"Saved {retained:,} frames to {path}", flush=True)
