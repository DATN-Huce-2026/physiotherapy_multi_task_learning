"""PyTorch Dataset and DataLoader integration for KERAAL multi-task learning."""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from rehab_mtl.datasets.keraal import load_keraal_mtl_sample
from rehab_mtl.datasets.label_maps import TASK_MAPPINGS, encode_target
from rehab_mtl.features.angles import transform_kinect_sequence_to_angles  # [BỔ SUNG]: Trích xuất 12 góc & resample 90 frames

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data" / "keraal" / "keraal_manifest.csv"
DEFAULT_TARGETS_PATH = PROJECT_ROOT / "data" / "keraal" / "keraal_targets_preview.csv"
DEFAULT_SPLIT_PATH = PROJECT_ROOT / "data" / "keraal" / "keraal_subject_split_preview.csv"
DEFAULT_KERAAL_ROOT = Path.home() / "Documents" / "KERAAL"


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


def _has_blazepose_landmarks(path: Path) -> bool:
    """Fast check whether a BlazePose JSON file exists and contains landmark data."""
    try:
        if not path.is_file() or path.stat().st_size < 64:
            return False
        with path.open("rb") as handle:
            return b'"Nose"' in handle.read()
    except OSError:
        return False


class KeraalMTLDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset for multi-task learning with KERAAL skeleton sequences.

    Filters samples by the specified train/validation/test split. For each sample,
    it returns the 3D skeleton coordinates [T, 25, 3] and mapped multi-task target IDs
    along with their validity masks.
    """

    def __init__(
        self,
        keraal_root: str | Path = DEFAULT_KERAAL_ROOT,
        *,
        split: str | None = None,
        manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
        targets_path: str | Path = DEFAULT_TARGETS_PATH,
        split_path: str | Path = DEFAULT_SPLIT_PATH,
        relative_to_initial_spine_base: bool = True,
        task_mappings: Mapping[str, Mapping[str, int]] | None = None,
        preload: bool = False,
        use_angles: bool = True,  # [BỔ SUNG MỚI]: Chuyển chuỗi tọa độ thành 12 góc lâm sàng
        target_length: int = 90,  # [BỔ SUNG MỚI]: Cố định độ dài chuỗi T=90 frames bằng interp1d
        num_angles: int | None = None,
        skeleton_source: str = "kinect",
        mediapipe_world_dir: str | Path | None = None,
        allowed_exercises: Iterable[str] | None = None,
    ) -> None:
        super().__init__()
        valid_sources = {"kinect", "blazepose", "both", "mediapipe_world", "kinect_and_mediapipe"}
        if skeleton_source not in valid_sources:
            raise ValueError(
                f"invalid skeleton_source: {skeleton_source!r}; expected one of {sorted(valid_sources)}"
            )
        self.keraal_root = Path(keraal_root)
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
        self.skeleton_source = skeleton_source
        if mediapipe_world_dir is not None:
            self.mediapipe_world_dir = Path(mediapipe_world_dir)
        elif (self.keraal_root / "mediapipe_world").is_dir():
            self.mediapipe_world_dir = self.keraal_root / "mediapipe_world"
        else:
            self.mediapipe_world_dir = PROJECT_ROOT / "data" / "keraal" / "mediapipe_world"
        self.allowed_exercises: set[str] | None = (
            {ex.strip() for ex in allowed_exercises if ex and ex.strip()}
            if allowed_exercises is not None
            else None
        )

        self.manifest_rows = _read_csv_by_sample_id(self.manifest_path)
        self.target_rows = _read_csv_by_sample_id(self.targets_path)
        self.split_rows = _read_csv_by_sample_id(self.split_path)

        # Filter sample IDs by split if requested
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
            base_sample_ids = list(self.manifest_rows.keys())

        # Validate that all required sample_ids exist across files
        for sample_id in base_sample_ids:
            if sample_id not in self.manifest_rows:
                raise ValueError(f"sample_id {sample_id!r} not found in manifest")
            if sample_id not in self.target_rows:
                raise ValueError(f"sample_id {sample_id!r} not found in targets")

        if self.allowed_exercises is not None:
            base_sample_ids = [
                sample_id
                for sample_id in base_sample_ids
                if self.manifest_rows[sample_id].get("exercise_code") in self.allowed_exercises
            ]

        self.entries: list[tuple[str, str]] = []
        skipped_blazepose = 0
        for sample_id in base_sample_ids:
            if self.skeleton_source in {"kinect", "both", "kinect_and_mediapipe"}:
                self.entries.append((sample_id, "kinect"))
            if self.skeleton_source in {"blazepose", "both"}:
                blazepose_rel = (self.manifest_rows[sample_id].get("blazepose_path") or "").strip()
                blazepose_file = self.keraal_root / blazepose_rel if blazepose_rel else None
                if blazepose_file is not None and blazepose_file.is_file():
                    if _has_blazepose_landmarks(blazepose_file):
                        self.entries.append((sample_id, "blazepose"))
                    else:
                        skipped_blazepose += 1
            if self.skeleton_source in {"mediapipe_world", "kinect_and_mediapipe"}:
                mp_file = self.mediapipe_world_dir / f"{sample_id}.npy"
                if mp_file.is_file():
                    self.entries.append((sample_id, "mediapipe_world"))

        self.sample_ids = [sample_id for sample_id, _ in self.entries]
        self._cache: dict[tuple[str, str], dict[str, Any]] = {}
        if self.preload:
            valid_entries: list[tuple[str, str]] = []
            for idx in range(len(self.entries)):
                entry = self.entries[idx]
                try:
                    self[idx]
                    valid_entries.append(entry)
                except ValueError:
                    if entry[1] == "blazepose":
                        skipped_blazepose += 1
                    else:
                        raise
            self.entries = valid_entries
            self.sample_ids = [sample_id for sample_id, _ in self.entries]

        if skipped_blazepose > 0:
            print(
                f"  [KeraalMTLDataset] Skipped {skipped_blazepose} empty/invalid "
                f"BlazePose JSON file(s) in split={self.split!r}."
            )

        if self.skeleton_source == "blazepose" and not self.entries:
            raise FileNotFoundError(
                f"No valid BlazePose JSON files found under {self.keraal_root} "
                f"for split={self.split!r}"
            )
        if self.skeleton_source == "mediapipe_world" and not self.entries:
            raise FileNotFoundError(
                f"No MediaPipe .npy files found under {self.mediapipe_world_dir} "
                f"for split={self.split!r}"
            )

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample_id, source = self.entries[index]
        cache_key = (sample_id, source)
        if self.preload and cache_key in self._cache:
            return self._cache[cache_key]

        manifest_row = self.manifest_rows[sample_id]
        target_row = self.target_rows[sample_id]

        sample = load_keraal_mtl_sample(
            manifest_row,
            target_row,
            self.keraal_root,
            relative_to_initial_spine_base=self.relative_to_initial_spine_base,
            skeleton_source=source,
            mediapipe_world_dir=self.mediapipe_world_dir,
        )

        # [CHỈNH SỬA / BỔ SUNG]: Biến đổi đầu vào trước khi đưa vào mô hình
        if self.use_angles:
            # 1. Trích xuất góc từng frame và 2. Nội suy co/giãn về đúng target_length frames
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
            # Dạng tọa độ cũ: [T, 25, 3]
            xyz_tensor = torch.tensor(sample["xyz"], dtype=torch.float32)
            seq_len = len(sample["xyz"])

        target_ids: dict[str, int] = {}
        target_masks: dict[str, bool] = {}

        for task_name, mapping in self.task_mappings.items():
            raw_target = sample["targets"].get(task_name)
            is_valid = bool(sample["target_masks"].get(task_name, False))
            target_masks[task_name] = is_valid

            if is_valid:
                encoded = encode_target(raw_target, mapping, mask=True)
                assert encoded is not None
                target_ids[task_name] = encoded
            else:
                # Placeholder integer for masked target; masked out during loss calculation
                target_ids[task_name] = 0

        # KERAAL does not contain continuous clinical quality scores
        target_masks["quality"] = False

        item = {
            "sample_id": sample_id,
            "xyz": xyz_tensor,
            "length": seq_len,
            "target_ids": target_ids,
            "target_masks": target_masks,
            "quality_target": torch.tensor(0.0, dtype=torch.float32),
            "group": sample["group"],
            "subject_id": sample["subject_id"],
            "exercise_code": sample["exercise_code"],
            "skeleton_source": source,
        }

        if self.preload:
            self._cache[cache_key] = item

        return item


def collate_keraal_mtl(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate variable-length or fixed-length KERAAL sequence items into a batch.

    [CHỈNH SỬA / BỔ SUNG]: Hỗ trợ cả tensor 2D [T, 12] (12 góc) lẫn 3D [T, 25, 3] (tọa độ cũ).
    """
    if not batch:
        raise ValueError("batch cannot be empty")

    batch_size = len(batch)
    lengths = torch.tensor([item["length"] for item in batch], dtype=torch.long)
    max_len = int(lengths.max().item())

    first_item = batch[0]["xyz"]
    # Kiểm tra xem item là chuỗi góc [T, 12] hay tọa độ [T, 25, 3]
    if first_item.ndim == 2:
        # Chuỗi 12 góc: shape mỗi item là [T, 12]
        feat_dim = first_item.shape[1]
        padded_xyz = torch.zeros(batch_size, max_len, feat_dim, dtype=torch.float32)
        for i, item in enumerate(batch):
            seq_len = item["length"]
            padded_xyz[i, :seq_len] = item["xyz"]
    else:
        # Chuỗi tọa độ cũ: shape mỗi item là [T, 25, 3]
        num_joints = first_item.shape[1]
        coordinates = first_item.shape[2]
        padded_xyz = torch.zeros(
            batch_size, max_len, num_joints, coordinates, dtype=torch.float32
        )
        for i, item in enumerate(batch):
            seq_len = item["length"]
            padded_xyz[i, :seq_len] = item["xyz"]

    task_names = list(batch[0]["target_ids"].keys())
    target_ids = {
        task: torch.tensor(
            [item["target_ids"][task] for item in batch], dtype=torch.long
        )
        for task in task_names
    }
    all_mask_keys = set(batch[0]["target_masks"].keys())
    target_masks = {
        task: torch.tensor(
            [item["target_masks"].get(task, False) for item in batch], dtype=torch.bool
        )
        for task in all_mask_keys
    }
    regression_targets = {
        "quality": torch.tensor(
            [float(item.get("quality_target", 0.0)) for item in batch], dtype=torch.float32
        )
    }

    return {
        "sample_ids": [item["sample_id"] for item in batch],
        "xyz": padded_xyz,
        "lengths": lengths,
        "target_ids": target_ids,
        "target_masks": target_masks,
        "regression_targets": regression_targets,
        "exercise_codes": [item["exercise_code"] for item in batch],
    }


def build_keraal_dataloaders(
    keraal_root: str | Path = DEFAULT_KERAAL_ROOT,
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
    use_angles: bool = True,  # [BỔ SUNG MỚI]: Mặc định chuyển sang 12 góc
    target_length: int = 90,  # [BỔ SUNG MỚI]: Mặc định nội suy về 90 frames
) -> dict[str, DataLoader[dict[str, Any]]]:
    """Construct train, validation, and test DataLoaders for KERAAL MTL.

    Returns a dictionary with keys 'train', 'validation', and 'test'.
    """
    eval_bs = eval_batch_size if eval_batch_size is not None else batch_size

    train_dataset = KeraalMTLDataset(
        keraal_root,
        split="train",
        manifest_path=manifest_path,
        targets_path=targets_path,
        split_path=split_path,
        relative_to_initial_spine_base=relative_to_initial_spine_base,
        task_mappings=task_mappings,
        preload=preload,
        use_angles=use_angles,
        target_length=target_length,
    )
    val_dataset = KeraalMTLDataset(
        keraal_root,
        split="validation",
        manifest_path=manifest_path,
        targets_path=targets_path,
        split_path=split_path,
        relative_to_initial_spine_base=relative_to_initial_spine_base,
        task_mappings=task_mappings,
        preload=preload,
        use_angles=use_angles,
        target_length=target_length,
    )
    test_dataset = KeraalMTLDataset(
        keraal_root,
        split="test",
        manifest_path=manifest_path,
        targets_path=targets_path,
        split_path=split_path,
        relative_to_initial_spine_base=relative_to_initial_spine_base,
        task_mappings=task_mappings,
        preload=preload,
        use_angles=use_angles,
        target_length=target_length,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_keraal_mtl,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=eval_bs,
        shuffle=False,
        collate_fn=collate_keraal_mtl,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=eval_bs,
        shuffle=False,
        collate_fn=collate_keraal_mtl,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return {
        "train": train_loader,
        "validation": val_loader,
        "test": test_loader,
    }
