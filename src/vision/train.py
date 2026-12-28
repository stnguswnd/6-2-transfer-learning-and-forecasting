from pathlib import Path
import time
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18

from src.common import read_json, setup, timestamp, write_json
from src.series.baselines import guard
from .data import Images

MODES = ("random", "probe", "finetune")


def build(mode, pretrained=True):
    if mode not in MODES:
        raise ValueError("unknown vision mode")
    weights = ResNet18_Weights.IMAGENET1K_V1 if mode != "random" and pretrained else None
    # Download failure is intentionally propagated, never silently random initialized.
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 5)
    if mode == "probe":
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith("fc.")
    return model


def training_mode(model, mode):
    model.train()
    if mode == "probe":
        model.eval()  # includes frozen BatchNorm running means and variances
        model.fc.train()


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    losses, ys, probabilities, ids = [], [], [], []
    for x, y, names in loader:
        logits = model(x.to(device))
        losses.extend(nn.functional.cross_entropy(logits, y.to(device), reduction="none").cpu().tolist())
        probabilities.extend(logits.softmax(1).cpu().numpy())
        ys.extend(y.tolist())
        ids.extend(names)
    p = np.asarray(probabilities)
    return pd.DataFrame(dict(image_id=ids, true_label=ys, predicted_label=p.argmax(1),
                             confidence=p.max(1), loss=losses))


def run(data_root, work_root, reports, epochs=15, extra=None, only_mode=None, quick=False):
    data_root, work_root, reports = Path(data_root), Path(work_root), Path(reports)
    if (work_root / "final_lock.json").exists():
        raise ValueError("Test already opened; train in a new work directory")
    baseline_time = guard(data_root, work_root, require_vision=True)
    device = setup()
    work_root.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    split_hash = read_json(data_root / "vision_manifest.json")["split_hash"]
    result = {}
    for mode in ([only_mode] if only_mode else MODES):
        run_id = mode + ("_improved" if extra else "")
        summary_path = work_root / f"vision_{run_id}.json"
        if summary_path.exists():
            record = read_json(summary_path)
            if (record["split_hash"] == split_hash and record["epochs"] == epochs
                    and record["extra"] == extra and record["quick"] == quick
                    and record.get("baseline_created_utc") == baseline_time):
                result[run_id] = record
                continue
            raise ValueError("existing run differs; use another --work-dir to preserve it")
        setup()
        model = build(mode).to(device)
        train = DataLoader(Images(data_root, "Train", True, extra), batch_size=16, shuffle=True,
                           generator=torch.Generator().manual_seed(42), num_workers=0)
        tr_eval = DataLoader(Images(data_root, "Train"), batch_size=64, shuffle=False)
        validation = DataLoader(Images(data_root, "Validation"), batch_size=64, shuffle=False)
        if quick:
            from torch.utils.data import Subset
            train = DataLoader(Subset(train.dataset, range(16)), batch_size=16, shuffle=False)
            tr_eval = DataLoader(Subset(tr_eval.dataset, range(16)), batch_size=16)
            validation = DataLoader(Subset(validation.dataset, range(20)), batch_size=20)
        backbone = [p for name, p in model.named_parameters() if not name.startswith("fc.") and p.requires_grad]
        groups = [{"params": model.fc.parameters(), "lr": 1e-3}]
        if backbone:
            groups.append({"params": backbone, "lr": 1e-4 if mode == "finetune" else 1e-3})
        optimizer = torch.optim.AdamW(groups, weight_decay=.01)
        frozen_before = {name: value.detach().cpu().clone() for name, value in model.named_buffers()
                         if any(key in name for key in ("running_mean", "running_var", "num_batches_tracked"))}
        history, best, best_epoch = [], float("inf"), None
        resume_path = work_root / f"vision_{run_id}_resume.pt"
        start_epoch = 1
        if resume_path.exists():
            resumed = torch.load(resume_path, weights_only=True, map_location=device)
            if (resumed["split_hash"] != split_hash or resumed.get("extra") != extra or
                    resumed.get("quick", False) != quick or len(resumed["history"]) > epochs):
                raise ValueError("resume checkpoint split or configuration mismatch")
            model.load_state_dict(resumed["model"])
            optimizer.load_state_dict(resumed["optimizer"])
            history, best, best_epoch = resumed["history"], resumed["best"], resumed["best_epoch"]
            frozen_before = {k:v.cpu() for k,v in resumed["frozen_before"].items()}
            torch.set_rng_state(resumed["rng"].cpu())
            if device.type == "cuda":
                torch.cuda.set_rng_state_all([r.cpu() for r in resumed["cuda_rng"]])
            random.setstate(resumed["python_rng"])
            if train.generator is not None:
                train.generator.set_state(resumed["loader_rng"].cpu())
            start_epoch = len(history) + 1
        start = time.perf_counter()
        for epoch in range(start_epoch, epochs + 1):
            training_mode(model, mode)
            for x, y, _ in train:
                optimizer.zero_grad()
                loss = nn.functional.cross_entropy(model(x.to(device)), y.to(device))
                loss.backward()
                optimizer.step()
            train_p, val_p = predict(model, tr_eval, device), predict(model, validation, device)
            row = dict(epoch=epoch, train_loss=float(train_p.loss.mean()), validation_loss=float(val_p.loss.mean()),
                       train_accuracy=float((train_p.true_label == train_p.predicted_label).mean()),
                       validation_accuracy=float((val_p.true_label == val_p.predicted_label).mean()))
            row["gap"] = row["validation_loss"] - row["train_loss"]
            history.append(row)
            print(f"vision {run_id} {epoch}/{epochs}: {row}", flush=True)
            pd.DataFrame(history).to_csv(reports / f"vision_{run_id}_loss.csv", index=False)
            if row["validation_loss"] < best:
                best, best_epoch = row["validation_loss"], epoch
                torch.save(model.state_dict(), work_root / f"vision_{run_id}.pt")
                val_p.to_csv(work_root / f"vision_{run_id}_validation.csv", index=False)
            temporary_resume = resume_path.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), history=history,
                       best=best, best_epoch=best_epoch, frozen_before=frozen_before, split_hash=split_hash,
                       extra=extra, quick=quick,
                       rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if device.type=="cuda" else [],
                       python_rng=random.getstate(), loader_rng=train.generator.get_state() if train.generator is not None else None), temporary_resume)
            temporary_resume.replace(resume_path)
        frozen_delta = max(float((value.detach().cpu() - frozen_before[name]).abs().max())
                           for name, value in model.named_buffers() if name in frozen_before)
        if mode == "probe" and frozen_delta != 0:
            raise AssertionError("frozen BatchNorm changed")
        record = dict(run_id=run_id, mode=mode, epochs=epochs, best_epoch=best_epoch,
                      best_validation_loss=best, split_hash=split_hash, extra=extra,
                      device=str(device), seconds=time.perf_counter()-start, completed_utc=timestamp(),
                      baseline_created_utc=baseline_time,
                      seed=42, batch=16, head_lr=.001, backbone_lr=groups[1]["lr"] if backbone else None,
                      frozen_bn_max_change=frozen_delta, quick=quick, train_count=len(train.dataset),
                      validation_count=len(validation.dataset), image_size=96)
        write_json(summary_path, record)
        write_json(reports / f"vision_{run_id}_config.json", record)
        result[run_id] = record
    return result
