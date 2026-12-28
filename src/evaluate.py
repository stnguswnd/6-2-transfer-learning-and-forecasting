from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.common import digest, metrics, read_json, setup, timestamp, write_json
from src.series.data import load
from src.series.baselines import guard, predict as baseline_predict
from src.series.train import Forecast, predict as series_predict
from src.vision.data import Images, load_split
from src.vision.train import build, predict as image_predict


def run(data_root, work_root, reports):
    data_root, work_root, reports = Path(data_root), Path(work_root), Path(reports)
    if (work_root / "evaluation.json").exists():
        load(data_root)
        cached = read_json(work_root / "evaluation.json")
        for name, expected_hash in cached["lock"]["candidates"].items():
            if digest(work_root / name) != expected_hash:
                raise ValueError("a locked candidate changed; cached Test result is not valid for it")
        guard(data_root, work_root)
        load_split(data_root)
        if cached["lock"] != read_json(work_root / "final_lock.json"):
            raise ValueError("cached Test result and lock differ")
        image_hash = read_json(data_root / "vision_manifest.json")["split_hash"]
        for name in cached["vision"]:
            if read_json(work_root / f"vision_{name}.json")["split_hash"] != image_hash:
                raise ValueError("candidate split differs from prepared split")
        return cached
    # No Test numbers are read until this candidate decision is persisted.
    vision = [read_json(p) for p in work_root.glob("vision_*.json")]
    series = [read_json(p) for p in work_root.glob("series_*.json")]
    if (not {"random", "probe", "finetune"} <= {r["run_id"] for r in vision}
            or "level" not in {r["run_id"] for r in series} or any(r["quick"] for r in vision + series)):
        raise ValueError("complete real vision and series runs required for final evaluation")
    baseline_time = guard(data_root, work_root, require_vision=True)
    if any(r.get("baseline_created_utc") != baseline_time for r in series + vision):
        raise ValueError("model does not match the original baseline")
    load_split(data_root)
    for records, manifest_name in ((vision, "vision_manifest.json"), (series, "series_manifest.json")):
        current_hash = read_json(data_root / manifest_name)["split_hash"]
        if any(record["split_hash"] != current_hash for record in records):
            raise ValueError("candidate split differs from prepared split")
    lock = dict(locked_utc=timestamp(),
                vision=min(vision, key=lambda r: r["best_validation_loss"])["run_id"],
                series=min(series, key=lambda r: r["validation_metrics"]["MAE"])["run_id"],
                selection_rule="vision minimum Validation CE; series minimum Validation MAE",
                candidates={p.name: digest(p) for p in list(work_root.glob("vision_*.json")) + list(work_root.glob("series_*.json"))
                            + [work_root / f'vision_{r["run_id"]}.pt' for r in vision]
                            + [work_root / f'series_{r["run_id"]}.pt' for r in series]})
    if (work_root / "final_lock.json").exists():
        previous = read_json(work_root / "final_lock.json")
        if any(previous[key] != lock[key] for key in lock if key != "locked_utc"):
            raise ValueError("locked evaluation candidates changed")
        lock = previous
    else:
        write_json(work_root / "final_lock.json", lock)
    write_json(reports / "final_lock.json", lock)
    device = setup()
    results = {"vision": {}, "series": {}, "lock": lock, "evaluated_utc": timestamp()}
    test_loader = DataLoader(Images(data_root, "Test"), batch_size=64, shuffle=False)
    for record in vision:
        model = build(record["mode"], pretrained=False).to(device)
        model.load_state_dict(torch.load(work_root / f'vision_{record["run_id"]}.pt', weights_only=True, map_location=device))
        pred = image_predict(model, test_loader, device)
        pred.to_csv(work_root / f'vision_{record["run_id"]}_test.csv', index=False)
        results["vision"][record["run_id"]] = dict(accuracy=float((pred.true_label == pred.predicted_label).mean()),
                      loss=float(pred.loss.mean()), n=len(pred), ids_hash=digest(pred.image_id.tolist()))
    frame, a, _ = load(data_root)
    ids = np.flatnonzero(a["split"] == "Test")
    baseline = pd.read_csv(work_root / "baseline_predictions.csv")
    baseline = baseline[baseline.split == "Test"]
    if not np.array_equal(baseline.Date.to_numpy(), a["dates"][ids]):
        raise ValueError("baseline and neural Test dates differ")
    expected = baseline_predict(frame.Close)
    if set(baseline.columns) != {"Date", "split", "actual", *expected} or not all(
            np.allclose(baseline[name], values[a["target"][ids]], rtol=1e-10, atol=1e-10)
            for name, values in expected.items()):
        raise ValueError("saved baseline predictions differ from prepared data")
    dates_hash = digest(a["dates"][ids].tolist())
    table = pd.DataFrame(dict(Date=a["dates"][ids], actual=a["actual"][ids]))
    for name in baseline.columns.difference(["Date", "split", "actual"]):
        table[name] = baseline[name].to_numpy()
        results["series"][name] = dict(**metrics(table.actual, table[name]), dates_hash=dates_hash)
    for record in series:
        model = Forecast(record["hidden"]).to(device)
        model.load_state_dict(torch.load(work_root / f'series_{record["run_id"]}.pt', weights_only=True, map_location=device))
        p = series_predict(model, a["x"][ids], device)
        name = record["run_id"]
        table[name] = p * a["std"] + (a["previous"][ids] if record["delta"] else a["mean"])
        results["series"][name] = dict(**metrics(table.actual, table[name]), dates_hash=dates_hash)
    table.to_csv(reports / "test_series_predictions.csv", index=False)
    write_json(work_root / "evaluation.json", results)
    write_json(reports / "metrics.json", results)
    return results
