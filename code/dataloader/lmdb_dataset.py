from __future__ import annotations

import pickle

import lmdb
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def to_tensor(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(array).float()


class CustomDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        mode: str = "train",
        task_type: str = "multiclass",
        scale: float = 100.0,
        db: lmdb.Environment | None = None,
        override_keys: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.db = db or lmdb.open(data_dir, readonly=True, lock=False, readahead=True, meminit=False)
        self.task_type = task_type
        self.scale = scale
        with self.db.begin(write=False) as txn:
            split_keys = pickle.loads(txn.get(b"__keys__"))[mode]
        self.keys = override_keys if override_keys is not None else split_keys

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, idx: int):
        key = self.keys[idx]
        with self.db.begin(write=False) as txn:
            pair = pickle.loads(txn.get(key.encode()))
        data = pair["sample"]
        label = pair["label"]
        return data / self.scale, label

    def collate(self, batch):
        x_data = np.asarray([x[0] for x in batch], dtype=np.float32)
        y_label = np.asarray([x[1] for x in batch])
        if self.task_type == "multiclass":
            return to_tensor(x_data), torch.from_numpy(y_label).long()
        return to_tensor(x_data), torch.from_numpy(y_label.astype(np.float32)).float()


class LoadDatasetBase(object):
    task_type = "multiclass"

    def __init__(self, params, task_type: str | None = None) -> None:
        self.params = params
        if task_type is not None:
            self.task_type = task_type
        self.datasets_dir = params.datasets_dir
        self.db = lmdb.open(
            self.datasets_dir,
            readonly=True,
            lock=False,
            readahead=True,
            meminit=False,
        )

    def get_data_loader(self, train_keys: list[str] | None = None):
        train_set = CustomDataset(self.datasets_dir, mode="train", task_type=self.task_type,
                                  db=self.db, override_keys=train_keys)
        val_set = CustomDataset(self.datasets_dir, mode="val", task_type=self.task_type, db=self.db)
        test_set = CustomDataset(self.datasets_dir, mode="test", task_type=self.task_type, db=self.db)
        print(len(train_set), len(val_set), len(test_set))
        print(len(train_set) + len(val_set) + len(test_set))

        batch_size = getattr(self.params, "batch_size", 1)
        num_workers = getattr(self.params, "num_workers", 0)
        pin_memory = bool(getattr(self.params, "pin_memory", False))
        data_loader = {
            "train": DataLoader(
                train_set,
                batch_size=batch_size,
                collate_fn=train_set.collate,
                shuffle=len(train_set) > 0,
                num_workers=num_workers,
                pin_memory=pin_memory,
            ),
            "val": DataLoader(
                val_set,
                batch_size=batch_size,
                collate_fn=val_set.collate,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
            ),
            "test": DataLoader(
                test_set,
                batch_size=batch_size,
                collate_fn=test_set.collate,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
            ),
        }
        return data_loader


def make_dataset_loader(task_name: str, params) -> "LoadDatasetBase":
    from tasks import TASK_CONFIGS
    task_type = TASK_CONFIGS[task_name]["task_type"]
    return LoadDatasetBase(params, task_type=task_type)
