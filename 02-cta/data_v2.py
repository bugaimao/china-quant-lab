"""Build the 12-root SHFE sample with a fixed 2026-11 cut-off."""
import argparse
from pathlib import Path
from hashlib import sha256

import pandas as pd

from shfe_data import MULT, check, download, read_year

ALL = dict(MULT, ni=1, sn=1)
YEARS = range(2015, 2027)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--results", type=Path, default=Path("results_v2"))
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    if not args.offline:
        download(args.cache, YEARS)
    panels, audit = [], []
    for year in YEARS:
        archive = args.cache / f"{year}.zip"
        panel = read_year(archive, ALL, 11 if year == 2026 else 12)
        panel = panel.loc[panel.date.ge("2015-05-01")]
        print(year, panel.date.min(), panel.date.max(), panel.shape, flush=True)
        panels.append(panel)
        audit.append(dict(year=year, days=panel.date.nunique(), contracts=panel.code.nunique(),
                          rows=len(panel), sha256=sha256(archive.read_bytes()).hexdigest()))
    panel = pd.concat(panels, ignore_index=True)
    check(panel, ALL)
    args.results.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(audit).to_csv(args.results / "archives.csv", index=False)
    panel.to_csv(args.cache / "expanded.csv.gz", index=False)


if __name__ == "__main__":
    main()
