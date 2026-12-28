from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.common import metrics, read_json, setup, timestamp, write_json
from .baselines import guard
from .data import load


class Forecast(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.gru = nn.GRU(1, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        sequence, _ = self.gru(x)
        return self.head(sequence[:, -1]).squeeze(-1)


@torch.no_grad()
def predict(model, x, device):
    model.eval()
    output = []
    for start in range(0, len(x), 128):
        output.extend(model(torch.from_numpy(x[start:start+128]).to(device)).cpu().tolist())
    return np.asarray(output)


def run(data_root, work_root, reports, epochs=80, delta=False, quick=False):
    baseline_time = guard(data_root, work_root)
    _, a, manifest = load(data_root)
    work_root, reports = Path(work_root), Path(reports)
    if (work_root / "final_lock.json").exists():
        raise ValueError("Test already opened; train in a new work directory")
    run_id = "delta" if delta else "level"
    summary_path = work_root / f"series_{run_id}.json"
    if summary_path.exists():
        record = read_json(summary_path)
        if (record["split_hash"] != manifest["split_hash"] or record["max_epochs"] != epochs
                or record["quick"] != quick or record.get("baseline_created_utc") != baseline_time):
            raise ValueError("series run has a different split or configuration; use a new work directory")
        return record
    device = setup()
    model = Forecast().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    target = ((a["actual"] - a["previous"]) / a["std"]).astype(np.float32) if delta else a["y"]
    ti, vi = np.flatnonzero(a["split"] == "Train"), np.flatnonzero(a["split"] == "Validation")
    if quick:
        ti, vi = ti[:64], vi[:32]
    loader = DataLoader(TensorDataset(torch.from_numpy(a["x"][ti]), torch.from_numpy(target[ti])),
                        batch_size=32, shuffle=False)
    best, patience, history, best_epoch = float("inf"), 0, [], 0
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in loader:
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
        p, v = predict(model, a["x"][ti], device), predict(model, a["x"][vi], device)
        train_loss, val_loss = float(np.mean((p-target[ti])**2)), float(np.mean((v-target[vi])**2))
        history.append(dict(epoch=epoch, train_loss=train_loss, validation_loss=val_loss, gap=val_loss-train_loss))
        pd.DataFrame(history).to_csv(reports / f"series_{run_id}_loss.csv", index=False)
        if val_loss < best - 1e-7:
            best, best_epoch, patience = val_loss, epoch, 0
            torch.save(model.state_dict(), work_root / f"series_{run_id}.pt")
        else:
            patience += 1
        if epoch % 5 == 0 or epoch == 1:
            print(f"series {run_id} {epoch}: Train {train_loss:.6g} Validation {val_loss:.6g}", flush=True)
        if patience >= 10:
            break
    model.load_state_dict(torch.load(work_root / f"series_{run_id}.pt", weights_only=True, map_location=device))
    normalized = predict(model, a["x"][vi], device)
    price = normalized * a["std"] + (a["previous"][vi] if delta else a["mean"])
    record = dict(run_id=run_id, best_epoch=best_epoch, epochs=len(history), max_epochs=epochs,
                  baseline_created_utc=baseline_time, completed_utc=timestamp(), split_hash=manifest["split_hash"],
                  validation_metrics=metrics(a["actual"][vi], price), hidden=32, window=30, lr=.001,
                  delta=delta, device=str(device), seconds=time.perf_counter()-start, quick=quick,
                  train_count=len(ti), validation_count=len(vi), seed=42,
                  improvement_reason="Predict day-to-day delta to remove price-level extrapolation; same GRU and split" if delta else None)
    write_json(summary_path, record)
    write_json(reports / f"series_{run_id}_config.json", record)
    pd.DataFrame(dict(Date=a["dates"][vi], actual=a["actual"][vi], predicted=price)).to_csv(
        work_root / f"series_{run_id}_validation.csv", index=False)
    return record
