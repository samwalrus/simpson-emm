"""Download and cache the UCI Diabetes 130-US Hospitals EHR dataset into data/."""

from __future__ import annotations

import io
from pathlib import Path
import urllib.request
import zipfile
import pandas as pd
from sklearn.datasets import fetch_openml

DATA_DIR = Path(__file__).resolve().parent
DATA_DIR.mkdir(parents=True, exist_ok=True)


def fetch_diabetes_130_ehr() -> None:
    out = DATA_DIR / "diabetes_130_us_hospitals.csv"
    if out.exists():
        df = pd.read_csv(out, low_memory=False)
        print(f"[ehr] cached {out.name}: {df.shape}")
        return

    # Try UCI ML Repository official zip first (cleanest column names)
    uci_url = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
    try:
        req = urllib.request.Request(uci_url, headers={"User-Agent": "mixed-effects-soft-emm"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            csv_names = [n for n in zf.namelist() if n.endswith("diabetic_data.csv")]
            if not csv_names:
                csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
            with zf.open(csv_names[0]) as f:
                df = pd.read_csv(f, low_memory=False)
        df.to_csv(out, index=False)
        print(f"[ehr] downloaded UCI Diabetes 130-US Hospitals -> {out.name}: {df.shape}")
        print("  cols:", list(df.columns))
        return
    except Exception as exc:
        print(f"[ehr] UCI direct zip failed ({exc}), trying OpenML...")

    bunch = fetch_openml(data_id=4541, as_frame=True, parser="auto")
    df = bunch.frame.copy()
    df.to_csv(out, index=False)
    print(f"[ehr] downloaded OpenML 4541 -> {out.name}: {df.shape}")
    print("  cols:", list(df.columns))


if __name__ == "__main__":
    fetch_diabetes_130_ehr()
