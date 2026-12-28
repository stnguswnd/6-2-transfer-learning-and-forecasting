from pathlib import Path
import html

import pandas as pd
from PIL import Image
from torchvision.datasets import CIFAR10

from src.vision.data import CLASSES

TAGS = {"quality", "background_occlusion", "class_similarity", "label_suspicion", "model_limit"}
COLUMNS = "image_id,file,true_label,predicted_label,confidence,run_id,tag,observation,reviewed".split(",")


def export(data_root, work_root, destination="local/reviews.csv"):
    work_root, destination = Path(work_root), Path(destination)
    rows = []
    for path in sorted(work_root.glob("vision_*_validation.csv")):
        frame = pd.read_csv(path)
        frame = frame[frame.true_label != frame.predicted_label].copy()
        frame["run_id"] = path.stem.removeprefix("vision_").removesuffix("_validation")
        rows.append(frame)
    if not rows:
        raise ValueError("run vision training before export-errors")
    errors = pd.concat(rows).drop_duplicates("image_id").head(80).copy()
    raw = CIFAR10(str(Path(data_root) / "cifar"), train=True, download=False)
    gallery = destination.parent / "gallery"
    gallery.mkdir(parents=True, exist_ok=True)
    cards = []
    for _, row in errors.iterrows():
        _, index = row.image_id.split(":")
        filename = row.image_id.replace(":", "_") + ".png"
        Image.fromarray(raw.data[int(index)]).resize((192, 192)).save(gallery / filename)
        cards.append(f'<figure><img src="gallery/{filename}"><figcaption>{html.escape(row.image_id)} '
                     f'{CLASSES[int(row.true_label)]} → {CLASSES[int(row.predicted_label)]}; '
                     f'{row.confidence:.3f}; {row.run_id}</figcaption></figure>')
    errors["file"] = [str((gallery / (i.replace(":", "_") + ".png")).as_posix()) for i in errors.image_id]
    errors["tag"], errors["observation"], errors["reviewed"] = "", "", False
    if destination.exists():
        raise FileExistsError("review sheet already exists; use a separate destination to preserve human input")
    errors[COLUMNS].to_csv(destination, index=False)
    destination.with_suffix(".html").write_text('<!doctype html><meta charset="utf-8"><title>Validation review</title>'
        '<h1>Validation errors — unreviewed</h1><p>태그: '+', '.join(sorted(TAGS))+'</p>'
        '<style>body{font:16px sans-serif}figure{display:inline-block;width:220px;vertical-align:top}</style>'
        + ''.join(cards), encoding="utf-8")
    return len(errors)


def validated(path, work_root, minimum=30):
    frame = pd.read_csv(path, keep_default_na=False)
    if not set(COLUMNS) <= set(frame.columns):
        raise ValueError("review columns missing")
    reviewed = frame[frame.reviewed.astype(str).str.lower().isin(["true", "1", "yes"])].copy()
    if reviewed.image_id.duplicated().any():
        raise ValueError("review IDs must be unique")
    if len(reviewed) < minimum:
        raise ValueError(f"MANUAL: {len(reviewed)}/{minimum} distinct human-reviewed errors")
    if not reviewed.tag.isin(TAGS).all() or (reviewed.observation.str.strip().str.len() == 0).any():
        raise ValueError("reviewed rows require allowed tags and observations")
    for _, row in reviewed.iterrows():
        path = Path(work_root) / f"vision_{row.run_id}_validation.csv"
        if not path.exists():
            raise ValueError("unknown error run ID")
        actual = pd.read_csv(path)
        match = actual[actual.image_id == row.image_id]
        if len(match) != 1 or int(match.iloc[0].true_label) == int(match.iloc[0].predicted_label):
            raise ValueError("review ID is not a real Validation misclassification")
        for key in ("true_label", "predicted_label"):
            if int(row[key]) != int(match.iloc[0][key]):
                raise ValueError("review labels differ from saved predictions")
    return reviewed
