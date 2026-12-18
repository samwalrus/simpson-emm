"""Download and cache public real-world datasets into data/ for offline reproducible benchmarks."""

from __future__ import annotations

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
    print(f"[penguins] ready {out.name}: {df.shape}")


def fetch_adult_income() -> None:
    out = DATA_DIR / "adult_income.csv"
    if not out.exists():
        bunch = fetch_openml(name="adult", version=2, as_frame=True, parser="auto")
        bunch.frame.to_csv(out, index=False)
    df = pd.read_csv(out)
    print(f"[adult_income] ready {out.name}: {df.shape}")


def fetch_pima_and_heart() -> None:
    for name, openml_name, version in [
        ("pima_diabetes", "diabetes", 1),
        ("statlog_heart", "heart-statlog", 1),
    ]:
        out = DATA_DIR / f"{name}.csv"
        if not out.exists():
            bunch = fetch_openml(name=openml_name, version=version, as_frame=True, parser="auto")
            bunch.frame.to_csv(out, index=False)
        df = pd.read_csv(out)
        print(f"[{name}] ready {out.name}: {df.shape}")


if __name__ == "__main__":
    fetch_penguins()
    fetch_adult_income()
    fetch_pima_and_heart()
