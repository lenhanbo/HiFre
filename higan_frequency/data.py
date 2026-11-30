from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from lib.alphabet import Alphabets, strLabelConverter


FILES = {"train": "train_32.hdf5", "test": "test_32.hdf5"}
KEYS = ("imgs", "lbs", "img_seek_idxs", "lb_seek_idxs", "img_lens", "lb_lens", "wids")
EXPECTED = {"train": {"images": 66603, "writers": 339},
            "test": {"images": 25766, "writers": 161}}


class SpiSGANHDF5Dataset(Dataset):
    """Lazy reader for one released SpiS-GAN HDF5 split."""

    def __init__(self, root: str | Path, split: str, verify_counts: bool = True):
        if split not in FILES:
            raise ValueError(f"unknown split: {split}")
        self.split = split
        self.path = Path(root).expanduser().resolve() / FILES[split]
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.converter = strLabelConverter("spisgan_iam")
        self._handle = None
        with h5py.File(self.path, "r") as handle:
            missing = [key for key in KEYS if key not in handle]
            if missing:
                raise ValueError(f"{self.path.name} is missing keys: {missing}")
            for key in KEYS[2:]:
                setattr(self, key, np.asarray(handle[key]))
            self.lbs = np.asarray(handle["lbs"])
        writers = sorted({int(value) for value in self.wids.tolist()})
        self.writer_to_index = {value: index for index, value in enumerate(writers)}
        if verify_counts:
            actual = {"images": len(self.img_lens), "writers": len(writers)}
            if actual != EXPECTED[split]:
                raise ValueError(f"unexpected {split} split counts: {actual}; expected {EXPECTED[split]}")

    def _file(self):
        if self._handle is None:
            self._handle = h5py.File(self.path, "r")
        return self._handle

    def __len__(self):
        return len(self.img_lens)

    def __getitem__(self, index: int):
        start, width = int(self.img_seek_idxs[index]), int(self.img_lens[index])
        pixels = np.asarray(self._file()["imgs"][:, start:start + width], dtype=np.float32).copy()
        image = torch.from_numpy(pixels / 127.5 - 1.0).unsqueeze(0)
        label_start, label_len = int(self.lb_seek_idxs[index]), int(self.lb_lens[index])
        text = "".join(chr(int(ch)) for ch in self.lbs[label_start:label_start + label_len])
        unknown = sorted(set(text) - set(Alphabets["spisgan_iam"]))
        if unknown:
            raise ValueError(f"characters outside spisgan_iam alphabet: {unknown}")
        label = torch.tensor(self.converter.encode(text), dtype=torch.long)
        writer = self.writer_to_index[int(self.wids[index])]
        return image, label, writer, text

    def close(self):
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_handle"] = None
        return state

    def __del__(self):
        self.close()


def collate_words(batch):
    images, labels, writers, texts = zip(*batch)
    valid_lens = torch.tensor([image.shape[-1] for image in images], dtype=torch.int32)
    canvas_width = int((((valid_lens.max() + 15) // 16) * 16).item())
    padded = torch.full((len(images), 1, 32, canvas_width), -1.0)
    for index, image in enumerate(images):
        padded[index, :, :, :image.shape[-1]] = image
    label_lens = torch.tensor([len(label) for label in labels], dtype=torch.int32)
    padded_labels = torch.zeros((len(labels), int(label_lens.max())), dtype=torch.long)
    for index, label in enumerate(labels):
        padded_labels[index, :len(label)] = label
    return (padded, valid_lens, padded_labels, label_lens,
            torch.tensor(writers, dtype=torch.long), list(texts))


class WriterPairBatchSampler(Sampler[list[int]]):
    """Deterministic batches with two distinct samples for every selected writer."""

    def __init__(self, writer_ids: Sequence[int], writers_per_batch: int = 8,
                 seed: int = 123456):
        self.seed = int(seed)
        self.epoch = 0
        self.writers_per_batch = int(writers_per_batch)
        if self.writers_per_batch < 1:
            raise ValueError("writers_per_batch must be positive")
        self.by_writer: dict[int, list[int]] = defaultdict(list)
        for index, writer in enumerate(writer_ids):
            self.by_writer[int(writer)].append(index)
        self.by_writer = {
            writer: indices for writer, indices in self.by_writer.items()
            if len(indices) >= 2
        }
        if len(self.by_writer) < self.writers_per_batch:
            raise ValueError(
                f"Need {self.writers_per_batch} eligible writers, got {len(self.by_writer)}")
        self._batches_per_epoch = max(
            1, len(writer_ids) // (2 * self.writers_per_batch))

    def __len__(self) -> int:
        return self._batches_per_epoch

    def _batch(self, batch_index: int) -> list[int]:
        rng = random.Random(self.seed + self.epoch * 1_000_003 + batch_index * 9_973)
        writers = rng.sample(sorted(self.by_writer), self.writers_per_batch)
        result = []
        for writer in writers:
            result.extend(rng.sample(self.by_writer[writer], 2))
        return result

    def __iter__(self) -> Iterator[list[int]]:
        for batch_index in range(self._batches_per_epoch):
            yield self._batch(batch_index)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
