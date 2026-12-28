import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    if isinstance(value, Path):
        return hashlib.sha256(value.read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def setup(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.hub.set_dir(str(Path("local/torch-cache")))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return torch.device("cuda" if torch.cuda.is_available() else
                        "mps" if torch.backends.mps.is_available() else "cpu")


def metrics(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if actual.shape != predicted.shape or actual.size == 0:
        raise ValueError("metrics require nonempty equal-shaped vectors")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("metrics require finite inputs")
    error = actual - predicted
    valid = actual != 0
    return {"MAE": float(np.mean(abs(error))), "RMSE": float(np.sqrt(np.mean(error**2))),
            "MAPE": float(100 * np.mean(abs(error[valid] / actual[valid]))) if valid.any() else None,
            "MAPE_excluded_zero": int((~valid).sum()), "n": len(actual)}


def improvement(baseline, model):
    return None if baseline == 0 else 100 * (baseline - model) / baseline
