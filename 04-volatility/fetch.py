"""Fetch an immutable public snapshot. Use --host hf-mirror.com if needed."""

import argparse
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

VERSION = "ba589a11534825044fe5a6b84838f50ba8d8d188"
CODES = [
    "600519",
    "600036",
    "601318",
    "600030",
    "600276",
    "600900",
    "600887",
    "601166",
    "600031",
    "600585",
    "000001",
    "000333",
    "000651",
    "000858",
    "002415",
    "002594",
    "002475",
    "000063",
    "000725",
    "002230",
]
LOCK = Path(__file__).with_name("sha256.txt")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(code, folder, host, hashes):
    exchange = "SH" if code.startswith("6") else "SZ"
    url = (
        f"https://{host}/datasets/neigezhu/china-a-share-1min-ohlcv/"
        f"resolve/{VERSION}/data/stock_1m/{exchange}/{code}.parquet"
    )
    path = folder / (code + ".parquet")
    if path.exists() and (not hashes or checksum(path) == hashes[code]):
        return
    for i in range(7):
        try:
            response = requests.get(url, timeout=(20, 100))
            response.raise_for_status()
            content = response.content
            if not content.startswith(b"PAR1") or not content.endswith(b"PAR1"):
                raise ValueError("Not a parquet file")
            if hashes and hashlib.sha256(content).hexdigest() != hashes[code]:
                raise ValueError("Digest mismatch")
            tmp = path.with_suffix(".part")
            tmp.write_bytes(content)
            tmp.replace(path)
            print(code, len(content), flush=True)
            return
        except (requests.RequestException, ValueError) as error:
            print(
                code,
                type(error).__name__,
                getattr(getattr(error, "response", None), "status_code", None),
                flush=True,
            )
            if i == 6:
                raise
            time.sleep(2**i)


def verify(folder):
    hashes = dict(s.split() for s in LOCK.read_text().splitlines())
    for code in CODES:
        if checksum(folder / (code + ".parquet")) != hashes[code]:
            raise ValueError(f"Checksum mismatch for {code}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument(
        "--host", choices=["huggingface.co", "hf-mirror.com"], default="huggingface.co"
    )
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    hashes = dict(s.split() for s in LOCK.read_text().splitlines())
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda s: download(s, args.data, args.host, hashes), CODES))
    verify(args.data)
