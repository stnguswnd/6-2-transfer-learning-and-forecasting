from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets, transforms
from torchvision.datasets.utils import check_integrity, download_and_extract_archive

from src.common import digest, read_json, timestamp, write_json

CLASSES = ["cat", "dog", "deer", "horse", "bird"]
CIFAR_LABELS = [3, 5, 4, 7, 2]
SIZE = 96


def batches(root, train=True):
    """Validate official batch hashes before loading; hold only one batch at a time."""
    folder = Path(root) / "cifar" / datasets.CIFAR10.base_folder
    entries = datasets.CIFAR10.train_list if train else datasets.CIFAR10.test_list
    for name, checksum in entries:
        path = folder / name
        if not check_integrity(str(path), checksum):
            raise ValueError(f"missing or corrupt official CIFAR batch: {name}; run prepare")
        with path.open("rb") as file:
            item = pickle.load(file, encoding="latin1")
        yield item["data"], np.asarray(item["labels"])


def read_images(root, indices, train=True):
    indices = np.asarray(indices, dtype=int)
    output = np.empty((len(indices), 32, 32, 3), dtype=np.uint8)
    offset = 0
    for data, labels in batches(root, train):
        mask = (indices >= offset) & (indices < offset + len(labels))
        output[mask] = data[indices[mask] - offset].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        offset += len(labels)
    if (indices < 0).any() or (indices >= offset).any():
        raise ValueError("image index outside official data")
    return output


def make_split(labels, seed=42, train_n=40, validation_n=300):
    rng, rows = np.random.default_rng(seed), []
    labels = np.asarray(labels)
    for new, original in enumerate(CIFAR_LABELS):
        ids = rng.permutation(np.flatnonzero(labels == original))
        if len(ids) < train_n + validation_n:
            raise ValueError("insufficient distinct images per class")
        for split, picked in [("Train", ids[:train_n]), ("Validation", ids[train_n:train_n + validation_n])]:
            rows.extend(dict(image_id=f"train:{i}", index=int(i), split=split, label=new,
                             class_name=CLASSES[new]) for i in picked)
    return pd.DataFrame(rows)


def prepare(root, mirror=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "vision_manifest.json").exists():
        load_split(root)
        return read_json(root / "vision_manifest.json")
    # Download official files; Test labels are not accessed for selection/training.
    original_url = datasets.CIFAR10.url
    folder = root / "cifar" / datasets.CIFAR10.base_folder
    complete = all(check_integrity(str(folder / name), checksum)
                   for name, checksum in datasets.CIFAR10.train_list + datasets.CIFAR10.test_list)
    if not complete:
        download_and_extract_archive(mirror or original_url, str(root / "cifar"),
                                     filename=datasets.CIFAR10.filename, md5=datasets.CIFAR10.tgz_md5)
    labels = np.concatenate([labels.copy() for _, labels in batches(root)])
    table = make_split(labels)
    table.to_csv(root / "vision_split.csv", index=False)
    manifest = dict(source="https://www.cs.toronto.edu/~kriz/cifar.html", seed=42,
                    created_utc=timestamp(), split_hash=digest(root / "vision_split.csv"),
                    archive_url=mirror or original_url, archive_md5=datasets.CIFAR10.tgz_md5,
                    classes=CLASSES, train_per_class=40, validation_per_class=300,
                    majority_accuracy=.2, image_size=SIZE, normalization="ImageNet mean/std")
    write_json(root / "vision_manifest.json", manifest)
    return manifest


def load_split(root):
    root = Path(root)
    m = read_json(root / "vision_manifest.json")
    if digest(root / "vision_split.csv") != m["split_hash"]:
        raise ValueError("image split hash mismatch")
    t = pd.read_csv(root / "vision_split.csv")
    if t.image_id.duplicated().any():
        raise ValueError("image source ID overlaps splits")
    return t


def transform(augment=False, extra=None):
    operations = [transforms.Resize((SIZE, SIZE))]
    if augment:
        operations.append(transforms.RandomHorizontalFlip())
        if extra == "quality":
            operations.append(transforms.ColorJitter(brightness=.3, contrast=.3))
        elif extra == "background_occlusion":
            operations.append(transforms.RandomResizedCrop(SIZE, scale=(.7, 1)))
        elif extra == "class_similarity":
            operations.append(transforms.RandomRotation(10))
        elif extra in ("label_suspicion", "model_limit"):
            operations.append(transforms.RandomAffine(0, translate=(.1, .1)))
    operations.extend([transforms.ToTensor(), transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
    return transforms.Compose(operations)


class Images(Dataset):
    def __init__(self, root, split, augment=False, extra=None):
        if split == "Test":
            rows = []
            targets = np.concatenate([labels.copy() for _, labels in batches(root, False)])
            for i, y in enumerate(targets):
                if y in CIFAR_LABELS:
                    rows.append(dict(image_id=f"test:{i}", index=i, split=split, label=CIFAR_LABELS.index(y)))
            self.table = pd.DataFrame(rows)
        else:
            table = load_split(root)
            self.table = table[table.split == split].reset_index(drop=True)
        self.images = read_images(root, self.table["index"].to_numpy(), split != "Test")
        self.transform = transform(augment, extra)

    def __len__(self):
        return len(self.table)

    def __getitem__(self, i):
        row = self.table.iloc[i]
        return self.transform(Image.fromarray(self.images[i])), int(row.label), row.image_id
