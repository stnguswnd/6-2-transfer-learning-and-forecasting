from pathlib import Path

import numpy as np
import pandas as pd

from src.common import digest, read_json, timestamp, write_json


def clean(frame, enforce_span=True):
    if not {"Date", "Close"} <= set(frame.columns):
        raise ValueError("CSV requires Date,Close columns")
    frame = frame[["Date", "Close"]].copy()
    frame["Date"] = pd.to_datetime(frame.Date, errors="coerce", utc=True).dt.tz_localize(None)
    frame["Close"] = pd.to_numeric(frame.Close, errors="coerce")
    bad = frame.Date.isna() | ~np.isfinite(frame.Close) | (frame.Close <= 0)
    missing = int(bad.sum())
    frame = frame.loc[~bad].sort_values("Date", kind="stable")
    duplicates = int(frame.Date.duplicated().sum())
    frame = frame.drop_duplicates("Date", keep="first").reset_index(drop=True)
    if len(frame) < 50 or (enforce_span and (frame.Date.max() - frame.Date.min()).days < 365 * 3):
        raise ValueError("one ticker requires at least 3 years and 50 observations")
    return frame, {"invalid_rows_removed": missing, "duplicate_dates_removed": duplicates,
                   "fill_method": "none"}


def features(frame):
    """Construct all lagged features before splitting, never backfill."""
    close = frame.Close
    result = pd.DataFrame({f"lag_{i}": close.shift(i) for i in range(1, 31)})
    for k in (5, 10, 20):
        result[f"sma_{k}"] = close.shift(1).rolling(k).mean()
    return result


def arrays(frame):
    n = len(frame)
    b1, b2 = int(.7 * n), int(.8 * n)
    f = features(frame)
    target = np.arange(30, n)
    # Sequence is oldest to newest; statistical features are retained for audit.
    x = f[[f"lag_{i}" for i in range(30, 0, -1)]].iloc[target].to_numpy()
    mean, std = float(frame.Close.iloc[:b1].mean()), float(frame.Close.iloc[:b1].std(ddof=0))
    if std <= 0:
        raise ValueError("Train standard deviation must be positive")
    split = np.where(target < b1, "Train", np.where(target < b2, "Validation", "Test"))
    return dict(x=((x - mean) / std).astype(np.float32)[..., None],
                y=((frame.Close.iloc[target].to_numpy() - mean) / std).astype(np.float32),
                actual=frame.Close.iloc[target].to_numpy(), previous=frame.Close.iloc[target - 1].to_numpy(),
                target=target, dates=frame.Date.iloc[target].dt.strftime("%Y-%m-%d").to_numpy(),
                last_dates=frame.Date.iloc[target - 1].dt.strftime("%Y-%m-%d").to_numpy(),
                split=split, mean=mean, std=std, boundaries=[b1, b2])


def prepare(root, csv=None, source=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / "prices.csv"
    if csv:
        frame = pd.read_csv(csv)
        origin = source or f"user CSV: {Path(csv).name}"
    elif destination.exists():
        return read_json(root / "series_manifest.json")
    else:
        import yfinance as yf
        downloaded = yf.download("AAPL", start="2020-01-01", end="2025-01-01",
                                 auto_adjust=False, actions=False, progress=False, threads=False)
        if downloaded.empty:
            raise RuntimeError("Yahoo returned no AAPL data; supply --csv Date,Close and --source")
        close = downloaded["Close"]
        if isinstance(close, pd.DataFrame):
            close = close["AAPL"]
        frame = pd.DataFrame({"Date": close.index, "Close": close.to_numpy()})
        origin = "Yahoo Finance via yfinance: AAPL, auto_adjust=False; 2020-01-01 <= Date < 2025-01-01"
    frame, cleaning = clean(frame)
    frame.to_csv(destination, index=False)
    a = arrays(frame)
    split_table = pd.DataFrame({"Date": a["dates"], "last_input_date": a["last_dates"], "split": a["split"]})
    split_table.to_csv(root / "series_split.csv", index=False)
    manifest = dict(source=origin, collected_utc=timestamp(), sha256=digest(destination),
                    split_hash=digest(root / "series_split.csv"), n=len(frame),
                    first=str(frame.Date.iloc[0].date()), last=str(frame.Date.iloc[-1].date()),
                    counts=split_table.split.value_counts().to_dict(), cleaning=cleaning,
                    boundaries=a["boundaries"], scaler={"mean": a["mean"], "std": a["std"],
                    "fit_first": str(frame.Date.iloc[0].date()),
                    "fit_last": str(frame.Date.iloc[a["boundaries"][0]-1].date())})
    write_json(root / "series_manifest.json", manifest)
    return manifest


def load(root):
    root = Path(root)
    manifest = read_json(root / "series_manifest.json")
    if digest(root / "prices.csv") != manifest["sha256"]:
        raise ValueError("raw series data hash mismatch")
    frame, _ = clean(pd.read_csv(root / "prices.csv"))
    a = arrays(frame)
    expected = pd.DataFrame({"Date": a["dates"], "last_input_date": a["last_dates"], "split": a["split"]})
    if not expected.equals(pd.read_csv(root / "series_split.csv")):
        raise ValueError("series split does not match prepared data")
    if digest(root / "series_split.csv") != manifest["split_hash"]:
        raise ValueError("series split hash mismatch")
    return frame, a, manifest
