"""Load the pinned EFSA snapshot and build a forward-only evaluation panel."""

import hashlib
import io
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from zipfile import ZipFile

import requests

REV = "1386a3b049990f44fc7df435d92f96b76af86a18"
SHA256 = "b4f5f46378bf56ca63f6341e634a395bd98f7d29c4e28d0d4fb3652f4edef16d"
URL = f"https://codeload.github.com/cty1934/EFSA/zip/{REV}"
BLOB = "https://api.github.com/repos/cty1934/EFSA/git/blobs/833af3c1e6c15291c66c24bcbc2e1a7989028d13"
SH = r"(?:60[0135]|688)\d{3}"
SZ = r"(?:00[0123]|30[01])\d{3}"
TICKER = re.compile(
    rf"(?<![A-Z0-9])(?:{SH}\.SH|{SZ}\.SZ|SH{SH}|SZ{SZ})(?![A-Z0-9])", re.IGNORECASE
)
NUM = re.compile(r"\d+(?:[.,]\d+)*")


def checked(data):
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(
            "EFSA checksum mismatch. Verify the upstream revision and cache."
        )
    return json.loads(data)


def load(cache):
    path = Path(cache) / "efsa.json"
    if path.exists():
        return checked(path.read_bytes())
    try:
        resp = requests.get(URL, timeout=(10, 45))
        resp.raise_for_status()
        with ZipFile(io.BytesIO(resp.content)) as zf:
            data = zf.read(f"EFSA-{REV}/data/data.json")
    except requests.RequestException:
        resp = requests.get(
            BLOB,
            timeout=(10, 60),
            headers={"Accept": "application/vnd.github.raw+json"},
        )
        resp.raise_for_status()
        data = resp.content
    docs = checked(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return docs


def clean(s):
    return unicodedata.normalize("NFKC", s).upper().strip()


def tickers(s):
    return {re.search(r"\d{6}", t).group() for t in TICKER.findall(clean(s))}


def mask(s):
    return NUM.sub("0", TICKER.sub("证券", clean(s)))


def signature(s):
    s = re.sub(r"[\W_]+", "", s)
    return {s[i : i + 3] for i in range(max(1, len(s) - 2))}


class History:
    """Exact Jaccard >=4/5 check via a dynamically chosen rare-token prefix."""

    def __init__(self):
        self.rows = []
        self.index = defaultdict(list)

    def add(self, keys):
        for key in sorted(keys):
            self.index[key].append(len(self.rows))
        self.rows.append(keys)

    def match(self, keys):
        # A match can miss at most floor(m/5) of m keys. Probe one more.
        rare = sorted(keys, key=lambda k: (len(self.index.get(k, ())), k))[
            : len(keys) // 5 + 1
        ]
        for i in {i for k in rare for i in self.index.get(k, ())}:
            other = self.rows[i]
            if 4 * len(keys) > 5 * len(other) or 4 * len(other) > 5 * len(keys):
                continue
            if 9 * len(keys & other) >= 4 * (len(keys) + len(other)):
                return True
        return False


@dataclass(frozen=True)
class Story:
    day: str
    code: str
    title: str
    body: str
    event: str
    tone: str
    seen: bool = False


def prepare(docs, *, mask_reference_company=True):
    counts = Counter(raw=len(docs))
    stories = []
    for d in docs:
        if d["publish_time"] == "NaT":
            counts["missing_date"] += 1
            continue
        day = date.fromisoformat(d["publish_time"][:10]).isoformat()
        title, body = clean(d["title"]), clean(d["content"])
        codes = tickers(title + " " + body)
        if len(codes) != 1:
            counts["not_one_code"] += 1
            continue
        if len(d["company"]) != 1:
            counts["not_one_tuple"] += 1
            continue
        label = d["company"][0]
        stories.append((day, str(d["data_id"]), codes.pop(), title, body, label))
    keep = []
    history = History()
    seen_codes = set()
    for day, _, code, title, body, label in sorted(stories):
        split = period(day)
        name = clean(str(label["company_name"]))
        # Reference company is used solely in the duplicate check, never as a feature.
        text = title + "。" + body
        keys = signature(
            mask(text.replace(name, "主体") if mask_reference_company else text)
        )
        if history.match(keys):
            counts[split + "_near"] += 1
            continue
        keep.append(
            Story(
                day,
                code,
                title,
                body,
                label["label_1"],
                label["sentiment"],
                code in seen_codes,
            )
        )
        counts[split] += 1
        history.add(keys)
        if split != "test":
            seen_codes.add(code)
    return keep, dict(counts)


def period(day):
    if day < "2022-01-01":
        return "train"
    if day < "2023-01-01":
        return "dev"
    return "test"
