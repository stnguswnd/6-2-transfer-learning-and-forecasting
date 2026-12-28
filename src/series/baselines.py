from pathlib import Path

import numpy as np
import pandas as pd

from src.common import metrics, read_json, timestamp, write_json
from .data import load


def predict(close):
    close = pd.Series(np.asarray(close, dtype=float))
    result = {"Naive": close.shift(1).to_numpy()}
    for k in (5, 10, 20):
        result[f"SMA{k}"] = close.shift(1).rolling(k).mean().to_numpy()
    for alpha in (.1, .3, .5):
        # adjust=False initializes at the first observation, then updates causally.
        result[f"EMA{alpha}"] = close.ewm(alpha=alpha, adjust=False).mean().shift(1).to_numpy()
    return result


def run(data_root, work_root, reports):
    frame, a, manifest = load(data_root)
    work_root, reports = Path(work_root), Path(reports)
    if (work_root / "baseline.json").exists():
        guard(data_root, work_root)
        saved = read_json(work_root / "baseline.json")
        return saved["metrics"]["Validation"]
    predictions = predict(frame.Close)
    values = {"Date": a["dates"], "split": a["split"], "actual": a["actual"]}
    values.update({name: p[a["target"]] for name, p in predictions.items()})
    table = pd.DataFrame(values)
    all_metrics = {}
    for split in ("Validation", "Test"):
        part = table[table.split == split]
        all_metrics[split] = {name: metrics(part.actual, part[name]) for name in predictions}
    work_root.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    table.to_csv(work_root / "baseline_predictions.csv", index=False)
    record = dict(created_utc=timestamp(), split_hash=manifest["split_hash"],
                  data_hash=manifest["sha256"], metrics=all_metrics)
    vision_path = Path(data_root) / "vision_manifest.json"
    if vision_path.exists():
        vision = read_json(vision_path)
        record["vision_split_hash"] = vision["split_hash"]
        write_json(reports / "vision_baseline.json", {"majority_accuracy": vision["majority_accuracy"],
                                                       "split_hash": vision["split_hash"]})
    write_json(work_root / "baseline.json", record)
    # Test numbers remain in the sealed local record until final candidate locking.
    write_json(reports / "baseline_validation.json", dict(created_utc=record["created_utc"],
               split_hash=record["split_hash"], metrics=all_metrics["Validation"]))
    return all_metrics["Validation"]


def guard(data_root, work_root, *, require_vision=False):
    _, _, manifest = load(data_root)
    record = read_json(Path(work_root) / "baseline.json")
    if record["split_hash"] != manifest["split_hash"] or record["data_hash"] != manifest["sha256"]:
        raise ValueError("baseline is missing or stale; run baseline before training")
    if require_vision and "vision_split_hash" not in record:
        raise ValueError("image baseline missing; prepare both tracks and run baseline in a new work directory")
    if "vision_split_hash" in record:
        if read_json(Path(data_root) / "vision_manifest.json")["split_hash"] != record["vision_split_hash"]:
            raise ValueError("image split differs from baseline")
    return record["created_utc"]
