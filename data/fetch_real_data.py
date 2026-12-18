"""Download and cache public real-world datasets into data/ for offline reproducible benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
import urllib.request
import pandas as pd
from sklearn.datasets import fetch_openml

DATA_DIR = Path(__file__).resolve().parent
DATA_DIR.mkdir(parents=True, exist_ok=True)


def fetch_penguins() -> None:
    url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv"
    out = DATA_DIR / "penguins.csv"
    if not out.exists():
        urllib.request.urlretrieve(url, out)
    df = pd.read_csv(out)
    print(f"[penguins] saved {out.name}: {df.shape}")


def fetch_adult_income() -> None:
    out = DATA_DIR / "adult_income.csv"
    if not out.exists():
        bunch = fetch_openml(name="adult", version=2, as_frame=True, parser="auto")
        df = bunch.frame.copy()
        df.to_csv(out, index=False)
    else:
        df = pd.read_csv(out)
    print(f"[adult_income] saved {out.name}: {df.shape}, cols={list(df.columns)}")


def fetch_pima_and_heart() -> None:
    for name, openml_name, version in [
        ("pima_diabetes", "diabetes", 1),
        ("statlog_heart", "heart-statlog", 1),
    ]:
        out = DATA_DIR / f"{name}.csv"
        if not out.exists():
            bunch = fetch_openml(name=openml_name, version=version, as_frame=True, parser="auto")
            df = bunch.frame.copy()
            df.to_csv(out, index=False)
        else:
            df = pd.read_csv(out)
        print(f"[{name}] saved {out.name}: {df.shape}, cols={list(df.columns)}")


def fetch_sleepstudy() -> None:
    url = "https://vincentarelbundock.github.io/Rdatasets/csv/lme4/sleepstudy.csv"
    out = DATA_DIR / "sleepstudy.csv"
    if not out.exists():
        urllib.request.urlretrieve(url, out)
    df = pd.read_csv(out)
    print(f"[sleepstudy] saved {out.name}: {df.shape}")


def inspect_soft_bias_sd_repo() -> None:
    url = "https://api.github.com/repos/samwalrus/soft-bias-sd/git/trees/main?recursive=1"
    req = urllib.request.Request(url, headers={"User-Agent": "mixed-effects-soft-emm"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            tree = json.loads(resp.read().decode("utf-8"))
        paths = [
            item["path"]
            for item in tree.get("tree", [])
            if any(item["path"].endswith(ext) for ext in (".csv", ".tsv", ".parquet", ".json", ".gz"))
        ]
        print(f"[soft-bias-sd] found {len(paths)} data/artifact files (showing up to 30):")
        for p in paths[:30]:
            print("  ", p)
    except Exception as exc:
        print(f"[soft-bias-sd] skipped ({exc})")


if __name__ == "__main__":
    fetch_penguins()
    fetch_adult_income()
    fetch_pima_and_heart()
    fetch_sleepstudy()
    inspect_soft_bias_sd_repo()
