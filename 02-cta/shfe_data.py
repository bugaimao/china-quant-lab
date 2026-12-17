"""Retrieve and validate official SHFE annual futures archives without extracting files."""
from pathlib import Path
from hashlib import sha256
from io import BytesIO
import argparse
import json
import zipfile

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

HOST = "https://www.shfe.com.cn"
INDEX = HOST + "/reports/tradedata/datadownload/download.json"
YEARS = range(2015, 2026)
MULT = dict(ag=15, au=1000, cu=5, al=5, zn=5, pb=5, rb=10, hc=10, ru=10, bu=10)
FIELDS = ["code", "date", "prev", "open", "close", "settle", "volume", "amount", "oi"]


def download(folder, years=YEARS):
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(
        total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
    response = session.get(INDEX, timeout=30)
    response.raise_for_status()
    rows = json.loads(response.content.decode("gb18030", errors="replace"))["data"]
    links = {int(r["year"]): r["url"] for r in rows["historicalData"] + rows.get("latestData", []) if r["type"] == "1"}
    for year in years:
        dest = folder / f"{year}.zip"
        if dest.exists():
            continue
        if not links[year].startswith("/reports/"):
            raise ValueError("Check the archive location at SHFE")
        response = session.get(HOST + links[year], timeout=90)
        response.raise_for_status()
        if not zipfile.is_zipfile(BytesIO(response.content)):
            raise ValueError(f"Archive not available for {year}")
        dest.write_bytes(response.content)


def read_year(path, multipliers=MULT, last_month=12):
    parts = []
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.lower().endswith((".xls", ".xlsx")) or "ine" in name.lower():
                continue
            x = pd.read_excel(BytesIO(archive.read(name)), header=2, engine="calamine")
            x = x.rename(columns={"交易日期": "日期", "成交金额(万元)": "成交金额"})
            x = x[["合约", "日期", "前结算", "开盘价", "收盘价", "结算价", "成交量", "成交金额", "持仓量"]].copy()
            x.columns = FIELDS
            x["code"] = x.code.ffill().astype(str).str.strip().str.lower()
            x = x.loc[x.code.str.fullmatch(r"[a-z]{2}\d{4}")].copy()
            x["root"] = x.code.str[:2]
            x = x.loc[x.root.isin(multipliers)].copy()
            for c in FIELDS[1:]:
                x[c] = pd.to_numeric(x[c], errors="coerce")
            x = x.dropna(subset=["date"])
            x["date"] = pd.to_datetime(x.date.astype(int).astype(str), format="%Y%m%d")
            parts.append(x)
    panel = pd.concat(parts, ignore_index=True).sort_values(["date", "code"])
    panel = panel.loc[panel.date.dt.month <= last_month]
    if not panel.date.dt.year.eq(int(path.stem)).all() or panel.date.dt.month.nunique() != last_month:
        raise ValueError(f"Calendar mismatch in {path}")
    return panel


def check(panel, multipliers=MULT):
    ordered = panel.sort_values(["date", "code"])
    daily = ordered.groupby("code")
    prior = daily.settle.shift()
    prior_day = daily.date.shift()
    calendar = ordered.date.drop_duplicates().sort_values()
    previous = ordered.date.map(dict(zip(calendar.iloc[1:], calendar.iloc[:-1])))
    matched = prior_day.eq(previous) & prior.notna()
    mismatch = ~np.isclose(ordered.prev, prior, rtol=0, atol=1e-6)
    if (matched & mismatch).any():
        bad = ordered.loc[matched & mismatch, ["date","code","prev"]]
        raise ValueError(f"Settlement chain broken in {len(bad)} rows. First rows: {bad.head()}")
    print("Checked previous settlements:", matched.sum())
    if panel.duplicated(["date", "code"]).any():
        raise ValueError("Duplicate contract-day")
    active = panel.loc[panel.volume.gt(0)]
    # Missing open is intentionally not filled. The matching engine rejects these orders.
    print("Active rows with missing opens:", active.open.isna().sum())
    if active.open.le(0).any():
        raise ValueError("Nonpositive open")
    if not active[["settle", "close", "amount"]].gt(0).all().all():
        raise ValueError("Invalid active quotes")
    # Inferred trading unit from turnover in 10,000 yuan, rounded settlement and volume.
    observed = 10000 * active.amount / (active.settle * active.volume)
    ratio = observed / active.root.map(multipliers)
    if not np.allclose(ratio.groupby([active.date.dt.year, active.root]).median(), 1, atol=.002):
        raise ValueError("Contract multiplier or turnover unit changed")
    if panel.groupby("date").root.nunique().min() != len(multipliers):
        raise ValueError("Incomplete universe")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--offline", action="store_true", help="use existing YYYY.zip archives")
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    if not args.offline:
        download(args.cache)
    years, audit = [], []
    for year in YEARS:
        path = args.cache / f"{year}.zip"
        panel = read_year(path)
        print(year, len(panel), panel.date.nunique(), flush=True)
        audit.append([year, panel.date.nunique(), len(panel), panel.code.nunique(),
                      sha256(path.read_bytes()).hexdigest()])
        years.append(panel)
    data = pd.concat(years, ignore_index=True)
    check(data)
    data.to_csv(args.cache / "panel.csv.gz", index=False)
    args.results.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(audit, columns=["year", "days", "rows", "contracts", "sha256"]).to_csv(
        args.results / "archives.csv", index=False)


if __name__ == "__main__":
    main()
