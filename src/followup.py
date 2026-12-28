"""Run one Validation-only augmentation study after the original Test was opened."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.common import digest, read_json, setup, write_json
from src.review import validated
from src.series.baselines import guard, run as baseline
from src.vision.data import Images
from src.vision.train import MODES, build, predict, run as train


def verify_predictions(reference, replay):
    keys = ["image_id", "true_label", "predicted_label"]
    if not replay[keys].equals(reference[keys]) or not np.allclose(
            replay.confidence, reference.confidence, rtol=1e-5, atol=1e-7):
        raise ValueError("Validation predictions changed. Do not transfer existing reviews.")


def main():
    data, original = Path("local/data"), Path("local/run")
    work, reports = Path("local/review_run"), Path("reports/review_run")
    reviews = Path("local/reviews.csv")
    if (work / "final_lock.json").exists() or (work / "result.json").exists():
        raise FileExistsError("Follow-up already completed or locked")
    lock = read_json(original / "final_lock.json")
    review_hash = digest(reviews)
    split_hash = read_json(data / "vision_manifest.json")["split_hash"]
    reference = read_json(original / "vision_finetune.json")
    if reference["quick"] or reference["epochs"] != 15 or reference["extra"] is not None:
        raise ValueError("Expected full original finetune run")
    guard(data, original)
    baseline(data, work, reports)
    device = setup()
    if str(device) != reference["device"]:
        raise ValueError("Use the original training device for this comparison")
    loader = DataLoader(Images(data, "Validation"), batch_size=64, shuffle=False)
    for mode in MODES:
        name = f"vision_{mode}"
        for file in (name+".pt", name+".json"):
            if digest(original / file) != lock["candidates"][file]:
                raise ValueError("Original candidate has changed")
        if read_json(original / (name+".json"))["split_hash"] != split_hash:
            raise ValueError("Validation split changed")
        model = build(mode, pretrained=False).to(device)
        model.load_state_dict(torch.load(original / (name+".pt"), weights_only=True, map_location=device))
        replay = predict(model, loader, device)
        path = name+"_validation.csv"
        verify_predictions(pd.read_csv(original / path), replay)
        replay.to_csv(work / path, index=False)
        print(mode, len(replay), "Validation predictions verified", flush=True)
    reviewed = validated(reviews, work)
    counts = reviewed.tag.value_counts()
    extra = counts.index[0]
    print("Verified reviews:", len(reviewed), counts.to_dict(), flush=True)
    if digest(reviews) != review_hash:
        raise ValueError("Review sheet changed during validation")
    guard(data, work)
    train(data, work, reports, epochs=15, extra=extra, only_mode="finetune")
    before, after = [pd.read_csv(work / f"vision_{name}_validation.csv")
                     for name in ("finetune", "finetune_improved")]
    keys = ["image_id", "true_label"]
    if not before[keys].equals(after[keys]):
        raise ValueError("Validation samples do not match")
    original_correct = before.true_label == before.predicted_label
    new_correct = after.true_label == after.predicted_label
    result = dict(scope="Validation only after original Test disclosure", n=len(before),
                  review_sha256=review_hash, tag_counts=counts.to_dict(), extra=extra,
                  split_hash=split_hash, original_lock_sha256=digest(original / "final_lock.json"),
                  original_accuracy=float(original_correct.mean()), new_accuracy=float(new_correct.mean()),
                  change_pp=100 * float(new_correct.mean() - original_correct.mean()),
                  corrected=int((~original_correct & new_correct).sum()),
                  regressed=int((original_correct & ~new_correct).sum()),
                  original_ce=float(before.loss.mean()), new_ce=float(after.loss.mean()))
    write_json(reports / "result.json", result)
    write_json(work / "result.json", result)
    print(result)


if __name__ == "__main__":
    main()
