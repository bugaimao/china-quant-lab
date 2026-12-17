"""Fetch six contiguous Parquet members and verify publisher SHA-256 digests."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

REV = "fa85d7b95e56e81317ac349f52e916ca482f0f68"
ARCHIVE = f"datasets/Ashitemaru/Quant-Arena-Public-L1/resolve/{REV}/quant-arena-public-l1-v1.tar"
CHUNK = 4 * 1024**2
FILES = json.loads(Path(__file__).with_name("subset.json").read_text(encoding="utf8"))


def verify(file, sha):
    if hashlib.sha256(file.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Checksum mismatch for {file.name}. Remove file and retry.")


def fetch(url, folder, offset):
    file = folder / f"{offset}.bin"
    if file.exists() and file.stat().st_size == CHUNK:
        return
    last = offset + CHUNK - 1
    for attempt in range(5):
        try:
            with requests.get(
                url,
                headers={"Range": f"bytes={offset}-{last}"},
                timeout=(20, 90),
                stream=True,
            ) as r:
                r.raise_for_status()
                if r.status_code != 206 or not r.headers.get(
                    "Content-Range", ""
                ).startswith(f"bytes {offset}-{last}/"):
                    raise ValueError(
                        "Server must support HTTP Range. See manual fallback."
                    )
                data = r.content
                if len(data) != CHUNK:
                    raise OSError("Truncated chunk")
                file.write_bytes(data)
                return
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def download(folder, endpoint):
    folder.mkdir(parents=True, exist_ok=True)
    parts = folder / "parts"
    parts.mkdir(exist_ok=True)
    for entry in FILES:
        path = folder / entry["path"]
        if not path.exists():
            begin = entry["offset"]
            end = begin + entry["bytes"]
            offsets = range(begin // CHUNK * CHUNK, end, CHUNK)
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(
                    pool.map(
                        lambda o: fetch(f"{endpoint.rstrip('/')}/{ARCHIVE}", parts, o),
                        offsets,
                    )
                )
            blob = b"".join((parts / f"{o}.bin").read_bytes() for o in offsets)
            payload = blob[begin % CHUNK : begin % CHUNK + entry["bytes"]]
            if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
                raise ValueError("Corrupt download. Clear parts cache and retry.")
            path.write_bytes(payload)
        verify(path, entry["sha256"])
        print("verified", path.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--endpoint", default="https://huggingface.co")
    args = parser.parse_args()
    download(args.data, args.endpoint)
