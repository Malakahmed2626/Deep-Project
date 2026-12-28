import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from utils import seed_worker

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_label_mapping(root):
    classes = sorted(p.name for p in (Path(root) / "train").iterdir() if p.is_dir())
    return {c: i for i, c in enumerate(classes)}


class SkinDataset(Dataset):
    def __init__(self, root, split, label_mapping, transform=None):
        self.root, self.split = Path(root), split
        self.label_mapping = label_mapping
        self.transform = transform
        self.samples = []
        for cls, label in label_mapping.items():
            for p in sorted((self.root / split / cls).iterdir()):
                if p.suffix.lower() in EXTS:
                    self.samples.append((str(p), label))
        self.targets = [l for _, l in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def compute_class_weights(targets, num_classes):
    counts = np.bincount(targets, minlength=num_classes)
    return (len(targets) / (num_classes * counts)).round(4).tolist()


def compute_mean_std(root, label_mapping, batch_size=64, num_workers=2):
    ds = SkinDataset(root, "train", label_mapping, transforms.ToTensor())
    loader = DataLoader(ds, batch_size=batch_size, num_workers=num_workers)
    n, s, s2 = 0, torch.zeros(3), torch.zeros(3)
    for x, _ in loader:
        b = x.size(0)
        x = x.view(b, 3, -1)
        n += b * x.size(2)
        s += x.sum(dim=(0, 2))
        s2 += (x ** 2).sum(dim=(0, 2))
    mean = s / n
    std = (s2 / n - mean ** 2).sqrt()
    return mean.tolist(), std.tolist()


def get_transforms(mean, std, img_size=224, aug="basic"):
    norm = [transforms.ToTensor(), transforms.Normalize(mean, std)]
    if aug == "none":
        train_t = [transforms.Resize((img_size, img_size))]
    elif aug == "basic":
        train_t = [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomRotation(15),
        ]
    elif aug == "strong":
        train_t = [
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.5),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02),
        ]
    else:
        raise ValueError(f"unknown aug level: {aug}")
    eval_t = [transforms.Resize((img_size, img_size))]
    return transforms.Compose(train_t + norm), transforms.Compose(eval_t + norm)


def get_loaders(root, label_mapping, mean, std, batch_size=32, num_workers=2,
                aug="basic", img_size=224, seed=42, weighted_sampler=False):
    train_t, eval_t = get_transforms(mean, std, img_size, aug)
    ds = {
        "train": SkinDataset(root, "train", label_mapping, train_t),
        "val": SkinDataset(root, "val", label_mapping, eval_t),
        "test": SkinDataset(root, "test", label_mapping, eval_t),
    }
    g = torch.Generator()
    g.manual_seed(seed)
    pin = torch.cuda.is_available()
    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin,
                  worker_init_fn=seed_worker, persistent_workers=num_workers > 0)

    if weighted_sampler:
        counts = np.bincount(ds["train"].targets, minlength=len(label_mapping))
        w = [1.0 / counts[t] for t in ds["train"].targets]
        sampler = WeightedRandomSampler(w, num_samples=len(w), replacement=True, generator=g)
        train_loader = DataLoader(ds["train"], sampler=sampler, **common)
    else:
        train_loader = DataLoader(ds["train"], shuffle=True, generator=g, **common)

    val_loader = DataLoader(ds["val"], shuffle=False, **common)
    test_loader = DataLoader(ds["test"], shuffle=False, **common)
    return train_loader, val_loader, test_loader, ds
