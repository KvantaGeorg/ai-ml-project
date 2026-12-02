"""PyTorch loading of the prepared IAM data (run model/prepare_data.py first).

Example:
    from model.dataset import Charset, make_loader

    charset = Charset.load("data/processed/iam/charset.txt")
    train_loader = make_loader("data/processed/iam", "train", charset, batch_size=16, shuffle=True, augment=True)
    for batch in train_loader:
        batch["images"]          # float tensor [B, 1, H, W_max], ink = 1, background = 0
        batch["widths"]          # real width of each image before padding  [B]
        batch["targets"]         # all labels concatenated (CTC format)      [sum of lengths]
        batch["target_lengths"]  # length of each label                      [B]
        batch["texts"]           # original strings, for computing CER/WER
"""

import csv
from functools import partial
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from model.augment import augment as augment_image


class Charset:
    """Maps characters to integers. Index 0 is reserved for the CTC 'blank'."""

    BLANK = 0

    def __init__(self, chars: str):
        self.chars = chars
        self.index = {c: i + 1 for i, c in enumerate(chars)}

    @classmethod
    def load(cls, path) -> "Charset":
        return cls(Path(path).read_text(encoding="utf-8"))

    def __len__(self) -> int:
        """Number of model outputs = characters + blank."""
        return len(self.chars) + 1

    def encode(self, text: str) -> list[int]:
        # Characters never seen in training are skipped (stats.json lists them).
        return [self.index[c] for c in text if c in self.index]

    def decode(self, ids) -> str:
        return "".join(self.chars[i - 1] for i in ids if i != self.BLANK)

    def decode_ctc(self, ids) -> str:
        """Greedy CTC decoding: merge repeated outputs, then drop blanks."""
        out, prev = [], None
        for i in ids:
            i = int(i)
            if i != prev and i != self.BLANK:
                out.append(self.chars[i - 1])
            prev = i
        return "".join(out)


class IAMLines(Dataset):
    def __init__(self, root, split: str, charset: Charset, augment: bool = False):
        self.root = Path(root)
        self.charset = charset
        self.augment = augment
        with open(self.root / f"{split}.tsv", encoding="utf-8", newline="") as f:
            self.rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        img = Image.open(self.root / row["path"]).convert("L")
        if self.augment:
            img = augment_image(img)
        img = np.asarray(img, dtype=np.float32)
        # Invert so ink = 1 and paper = 0; padding with zeros then looks like empty paper.
        img = torch.from_numpy(1.0 - img / 255.0).unsqueeze(0)  # [1, H, W]
        return img, row["text"]


def collate(batch, charset: Charset):
    images, texts = zip(*batch)
    height = images[0].shape[1]
    widths = torch.tensor([img.shape[2] for img in images])
    padded = torch.zeros(len(images), 1, height, int(widths.max()))
    for k, img in enumerate(images):
        padded[k, :, :, : img.shape[2]] = img
    encoded = [charset.encode(t) for t in texts]
    return {
        "images": padded,
        "widths": widths,
        "targets": torch.tensor([i for e in encoded for i in e], dtype=torch.long),
        "target_lengths": torch.tensor([len(e) for e in encoded], dtype=torch.long),
        "texts": list(texts),
    }


def make_loader(root, split: str, charset: Charset, batch_size: int = 16,
                shuffle: bool = False, num_workers: int = 0, augment: bool = False) -> DataLoader:
    """Use augment=True for the training set only; val/test must stay unchanged."""
    return DataLoader(
        IAMLines(root, split, charset, augment=augment),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=partial(collate, charset=charset),  # partial (not lambda) so num_workers > 0 works on Windows
    )
