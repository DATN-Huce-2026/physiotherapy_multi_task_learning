"""PyTorch Dataset and DataLoader integration for IntelliRehabDS multi-task learning."""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from rehab_mtl.datasets.intelli_rehab import load_intelli_rehab_sample
from rehab_mtl.datasets.keraal_dataset import collate_keraal_mtl
from rehab_mtl.datasets.label_maps import TASK_MAPPINGS, encode_target
from rehab_mtl.features.angles import transform_kinect_sequence_to_angles

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "IntelliRehabDS" / "intelli_rehab_manifest.csv"
)
DEFAULT_TARGETS_PATH = (
    PROJECT_ROOT / "data" / "IntelliRehabDS" / "intelli_rehab_targets_preview.csv"
)
DEFAULT_SPLIT_PATH = (
    PROJECT_ROOT / "data" / "IntelliRehabDS" / "intelli_rehab_subject_split_preview.csv"
)
DEFAULT_INTELLI_REHAB_ROOT = Path(r"D:\DATN\IntelliRehabDS")


def _read_csv_by_sample_id(path: Path) -> dict[str, dict[str, str]]:
    """Read a CSV file into a dictionary indexed by sample_id."""
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or "sample_id" not in reader.fieldnames:
            raise ValueError(f"{path}: missing CSV header or sample_id column")
        rows = list(reader)

    result: dict[str, dict[str, str]] = {}
    for row in rows:
        sample_id = row["sample_id"].strip()
        if sample_id in result:
            raise ValueError(f"{path}: duplicate sample_id {sample_id!r}")
        result[sample_id] = row
    return result


class IntelliRehabMTLDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset for multi-task learning with IntelliRehabDS skeleton sequences.

    Converts each 25-joint Kinect v2 skeleton clip to a fixed ``[90, 12]`` angle
    tensor and returns all 6 classification target IDs (generated via Method 2
    biomechanical pseudo-labeling) plus the continuous ``quality`` target.
    """

    def __init__(
        self,
        intelli_rehab_root: str | Path = DEFAULT_INTELLI_REHAB_ROOT,
        *,
        split: str | None = None,
        manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
        targets_path: str | Path = DEFAULT_TARGETS_PATH,
        split_path: str | Path = DEFAULT_SPLIT_PATH,
        relative_to_initial_spine_base: bool = True,
        task_mappings: Mapping[str, Mapping[str, int]] | None = None,
        preload: bool = False,
        use_angles: bool = True,
        target_length: int = 90,
        num_angles: int | None = None,
        allowed_exercises: Iterable[str] | None = None,
    ) -> None:
        super().__init__()
        self.intelli_rehab_root = Path(intelli_rehab_root)
        self.manifest_path = Path(manifest_path)
        self.targets_path = Path(targets_path)
        self.split_path = Path(split_path)
        self.split = split
        self.relative_to_initial_spine_base = relative_to_initial_spine_base
        self.task_mappings = dict(task_mappings or TASK_MAPPINGS)
        self.preload = preload
        self.use_angles = use_angles
        self.target_length = target_length
        self.num_angles = num_angles
        self.allowed_exercises: set[str] | None = (
            {ex.strip() for ex in allowed_exercises if ex and ex.strip()}
            if allowed_exercises is not None
            else None
        )

        self.manifest_rows = _read_csv_by_sample_id(self.manifest_path)
        self.target_rows = _read_csv_by_sample_id(self.targets_path)
        self.split_rows = _read_csv_by_sample_id(self.split_path)

        if self.split is not None:
            valid_splits = {"train", "validation", "test"}
            if self.split not in valid_splits:
                raise ValueError(
                    f"invalid split: {self.split!r}; expected one of {sorted(valid_splits)}"
                )
            base_sample_ids = [
                sample_id
                for sample_id, split_row in self.split_rows.items()
                if split_row.get("split") == self.split
            ]
        else:
            base_sample_ids = list(self.target_rows.keys())

        for sample_id in base_sample_ids:
            if sample_id not in self.manifest_rows:
                raise ValueError(f"sample_id {sample_id!r} not found in manifest")
            if sample_id not in self.target_rows:
                raise ValueError(f"sample_id {sample_id!r} not found in targets")

        if self.allowed_exercises is not None:
            base_sample_ids = [
                sample_id
                for sample_id in base_sample_ids
                if self.manifest_rows[sample_id].get("exercise_code")
                in self.allowed_exercises
            ]

        self.sample_ids = base_sample_ids
        self._cache: dict[str, dict[str, Any]] = {}
        if self.preload:
            for idx in range(len(self.sample_ids)):
                self[idx]

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample_id = self.sample_ids[index]
        if self.preload and sample_id in self._cache:
            return self._cache[sample_id]

        manifest_row = self.manifest_rows[sample_id]
        target_row = self.target_rows[sample_id]

        sample = load_intelli_rehab_sample(
            manifest_row,
            target_row,
            self.intelli_rehab_root,
            relative_to_initial_spine_base=self.relative_to_initial_spine_base,
        )

        if self.use_angles:
            angles_data = transform_kinect_sequence_to_angles(
                sample["xyz"], target_length=self.target_length
            )
            if self.num_angles is not None:
                if self.num_angles > angles_data.shape[1]:
                    raise ValueError(
                        f"num_angles={self.num_angles} vượt quá số góc trích xuất ({angles_data.shape[1]})"
                    )
                angles_data = angles_data[:, : self.num_angles]
            xyz_tensor = torch.tensor(angles_data, dtype=torch.float32)
            seq_len = self.target_length
        else:
            xyz_tensor = torch.tensor(sample["xyz"], dtype=torch.float32)
            seq_len = len(sample["xyz"])

        target_ids: dict[str, int] = {}
        target_masks: dict[str, bool] = {}

        for task_name, mapping in self.task_mappings.items():
            raw_target = sample["targets"].get(task_name)
            is_valid = bool(sample["target_masks"].get(task_name, False))

            if is_valid and raw_target in mapping:
                encoded = encode_target(raw_target, mapping, mask=True)
                assert encoded is not None
                target_ids[task_name] = encoded
                target_masks[task_name] = True
            else:
                target_ids[task_name] = 0
                target_masks[task_name] = False

        target_masks["quality"] = bool(sample["target_masks"].get("quality", False))
        quality_target_tensor = torch.tensor(
            sample["quality_target"], dtype=torch.float32
        )

        item = {
            "sample_id": sample_id,
            "xyz": xyz_tensor,
            "length": seq_len,
            "target_ids": target_ids,
            "target_masks": target_masks,
            "quality_target": quality_target_tensor,
            "group": sample["group"],
            "subject_id": sample["subject_id"],
            "exercise_code": sample["exercise_code"],
        }

        if self.preload:
            self._cache[sample_id] = item

        return item


collate_intelli_rehab_mtl = collate_keraal_mtl


def build_intelli_rehab_dataloaders(
    intelli_rehab_root: str | Path = DEFAULT_INTELLI_REHAB_ROOT,
    *,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    targets_path: str | Path = DEFAULT_TARGETS_PATH,
    split_path: str | Path = DEFAULT_SPLIT_PATH,
    batch_size: int = 16,
    eval_batch_size: int | None = None,
    relative_to_initial_spine_base: bool = True,
    task_mappings: Mapping[str, Mapping[str, int]] | None = None,
    num_workers: int = 0,
    pin_memory: bool = False,
    preload: bool = False,
    use_angles: bool = True,
    target_length: int = 90,
    allowed_exercises: Iterable[str] | None = None,
) -> dict[str, DataLoader[dict[str, Any]]]:
    """Construct train, validation, and test DataLoaders for IntelliRehabDS MTL."""
    eval_bs = eval_batch_size if eval_batch_size is not None else batch_size

    train_dataset = IntelliRehabMTLDataset(
        intelli_rehab_root,
        split="train",
        manifest_path=manifest_path,
        targets_path=targets_path,
        split_path=split_path,
        relative_to_initial_spine_base=relative_to_initial_spine_base,
        task_mappings=task_mappings,
        preload=preload,
        use_angles=use_angles,
        target_length=target_length,
        allowed_exercises=allowed_exercises,
    )
    val_dataset = IntelliRehabMTLDataset(
        intelli_rehab_root,
        split="validation",
        manifest_path=manifest_path,
        targets_path=targets_path,
        split_path=split_path,
        relative_to_initial_spine_base=relative_to_initial_spine_base,
        task_mappings=task_mappings,
        preload=preload,
        use_angles=use_angles,
        target_length=target_length,
        allowed_exercises=allowed_exercises,
    )
    test_dataset = IntelliRehabMTLDataset(
        intelli_rehab_root,
        split="test",
        manifest_path=manifest_path,
        targets_path=targets_path,
        split_path=split_path,
        relative_to_initial_spine_base=relative_to_initial_spine_base,
        task_mappings=task_mappings,
        preload=preload,
        use_angles=use_angles,
        target_length=target_length,
        allowed_exercises=allowed_exercises,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_intelli_rehab_mtl,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=eval_bs,
        shuffle=False,
        collate_fn=collate_intelli_rehab_mtl,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=eval_bs,
        shuffle=False,
        collate_fn=collate_intelli_rehab_mtl,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return {
        "train": train_loader,
        "validation": val_loader,
        "test": test_loader,
    }
