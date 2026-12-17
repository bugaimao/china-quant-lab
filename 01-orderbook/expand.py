"""Download verified members in a fixed extension order without unpacking the full tar."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from download import ARCHIVE, verify

UNIVERSE = json.loads(
    Path(__file__).with_name("universe.json").read_text(encoding="utf8")
)
PART = 8 * 1024**2


def fetch_member(item):
    entry, folder, url = item
    file = folder / entry["path"]
    if file.exists():
        verify(file, entry["sha256"])
        return
    start = time.time()
    chunks = []
    for offset in range(0, entry["bytes"], PART):
        first = entry["offset"] + offset
        length = min(PART, entry["bytes"] - offset)
        last = first + length - 1
        cache = folder / "ranges" / f"{first}-{last}.part"
        chunks.append(cache)
        if cache.exists() and cache.stat().st_size == length:
            continue
        for attempt in range(6):
            try:
                with requests.get(
                    url,
                    headers={"Range": f"bytes={first}-{last}"},
                    stream=True,
                    timeout=(15, 45),
                ) as response:
                    response.raise_for_status()
                    if response.status_code != 206 or not response.headers.get(
                        "Content-Range", ""
                    ).startswith(f"bytes {first}-{last}/"):
                        raise ValueError("HTTP Range unavailable")
                    data = response.content
                    if len(data) != length:
                        raise OSError("Truncated Range")
                    cache.write_bytes(data)
                    break
            except OSError as err:
                delay = 2**attempt
                if getattr(err, "response", None) is not None:
                    code = err.response.status_code
                    if code == 429:
                        delay = max(
                            60, int(err.response.headers.get("Retry-After", "60"))
                        )
                    elif 400 <= code < 500 and code != 408:
                        raise
                print(
                    "retry",
                    entry["symbol"],
                    offset,
                    type(err).__name__,
                    delay,
                    flush=True,
                )
                if attempt == 5:
                    raise
                time.sleep(delay)
    tmp = file.with_suffix(".tmp")
    tmp.write_bytes(b"".join(chunk.read_bytes() for chunk in chunks))
    verify(tmp, entry["sha256"])
    tmp.replace(file)
    for chunk in chunks:
        chunk.unlink()
    print(
        "verified",
        entry["symbol"],
        entry["bytes"],
        round(time.time() - start, 1),
        time.strftime("%H:%M:%S"),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--endpoint", default="https://huggingface.co")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument(
        "--count", type=int, choices=range(1, 290), default=53, metavar="1..289"
    )
    p.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    a = p.parse_args()
    (a.data / "ranges").mkdir(parents=True, exist_ok=True)
    url = f"{a.endpoint.rstrip('/')}/{ARCHIVE}"
    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(fetch_member, [(e, a.data, url) for e in UNIVERSE[: a.count]]))
