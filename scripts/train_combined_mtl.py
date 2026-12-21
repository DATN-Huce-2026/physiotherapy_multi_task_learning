#!/usr/bin/env python3
"""Train joint multi-task learning model combining KERAAL and KiMoRe datasets."""

from __future__ import annotations

import argparse
import io
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rehab_mtl.checkpoint import (  # noqa: E402
    FeatureSetMismatchError,
    check_feature_compatibility,
    feature_metadata,
    load_checkpoint,
)
from rehab_mtl.datasets.intelli_rehab_dataset import IntelliRehabMTLDataset  # noqa: E402
from rehab_mtl.datasets.keraal_dataset import KeraalMTLDataset, collate_keraal_mtl  # noqa: E402
from rehab_mtl.datasets.kimore_dataset import KimoreMTLDataset  # noqa: E402
from rehab_mtl.datasets.label_maps import TASK_MAPPINGS  # noqa: E402
from rehab_mtl.features.angles import NUM_ANGLES  # noqa: E402
from rehab_mtl.models.shared_backbone import KeraalSharedBackbone  # noqa: E402
from rehab_mtl.training.engine import evaluate, fit  # noqa: E402

if sys.platform == "win32" and isinstance(sys.stdout, io.TextIOWrapper):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Default weights balancing classification tasks (KERAAL/IRDS) and quality regression (KiMoRe)
DEFAULT_TASK_WEIGHTS: dict[str, float] = {
    "exercise": 1.5,              
    "exercise_error_class": 1.2,  
    "global_evaluation": 1.2,     # Đánh giá tổng quát
    "error_type": 1.2,            
    "severity": 0.8,              # Mức độ nghiêm trọng
    "body_part": 0.5,             # Bộ phận cơ thể (đã đạt 96.8%)
    "quality": 1.0,               # Hồi quy chất lượng vận động KiMoRe
}


def _parse_task_weights(arg_string: str | None) -> dict[str, float]:
    if not arg_string:
        return dict(DEFAULT_TASK_WEIGHTS)
    weights = dict(DEFAULT_TASK_WEIGHTS)
    for pair in arg_string.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if "=" not in pair:
            raise ValueError(f"invalid task weight pair {pair!r}; expected task=weight")
        task, val_str = pair.split("=", 1)
        task = task.strip()
        try:
            val = float(val_str.strip())
        except ValueError as exc:
            raise ValueError(f"invalid weight {val_str!r} for task {task!r}") from exc
        weights[task] = val
    return weights


def compute_keraal_class_weights(
    train_datasets: KeraalMTLDataset | list[Any] | tuple[Any, ...],
    max_weight: float = 2.5,
) -> dict[str, torch.Tensor]:
    """Compute balanced class weights for classification tasks across KERAAL and IntelliRehabDS train splits."""
    datasets = (
        list(train_datasets)
        if isinstance(train_datasets, (list, tuple))
        else [train_datasets]
    )
    task_mappings = getattr(datasets[0], "task_mappings", TASK_MAPPINGS)

    computed: dict[str, torch.Tensor] = {}
    for task_name, mapping in task_mappings.items():
        if task_name == "quality":
            continue
        num_classes = len(mapping)
        counts: Counter[int] = Counter()
        for ds in datasets:
            target_rows = getattr(ds, "target_rows", {})
            sample_ids = getattr(ds, "sample_ids", [])
            for sid in sample_ids:
                row = target_rows.get(sid, {})
                if row.get(f"{task_name}_mask") == "true":
                    raw_val = row.get(f"{task_name}_target")
                    if raw_val in mapping:
                        counts[mapping[raw_val]] += 1
        total_samples = sum(counts.values())
        if total_samples == 0:
            continue
        active_classes = sum(1 for c in range(num_classes) if counts.get(c, 0) > 0)
        weights = []
        for c in range(num_classes):
            cnt = counts.get(c, 0)
            if cnt > 0:
                raw_w = (total_samples / (max(1, active_classes) * cnt)) ** 0.35
                if (
                    c == 0
                    and task_name in ("global_evaluation", "exercise_error_class", "error_type")
                    and counts.get(0, 0) < counts.get(1, 0)
                ):
                    raw_w *= 1.25
                w = min(raw_w, max_weight)
            else:
                w = 0.0
            weights.append(w)
        tensor_w = torch.tensor(weights, dtype=torch.float32)
        nonzero_mask = tensor_w > 0
        if nonzero_mask.any():
            mean_w = tensor_w[nonzero_mask].mean()
            if mean_w > 0:
                tensor_w[nonzero_mask] = tensor_w[nonzero_mask] / mean_w
        computed[task_name] = tensor_w
    return computed


def compute_per_exercise_class_weights(
    train_datasets: KeraalMTLDataset | list[Any] | tuple[Any, ...],
    *,
    tasks: tuple[str, ...] = ("global_evaluation", "exercise_error_class", "error_type"),
    min_weight: float = 0.25,
    max_weight: float = 6.0,
    power: float = 0.75,
) -> dict[str, torch.Tensor]:
    """Tính ma trận trọng số loss [num_exercises, num_classes] cân bằng Đúng/Sai riêng cho từng bài tập.

    Giúp các nhánh lỗi có điều kiện không bị thiên lệch theo tỉ lệ nhãn cục bộ của từng bài
    (ví dụ SFE có 153 mẫu Correct nhưng chỉ 7 mẫu Error1, ELK nhiều mẫu Error2) mà không cần
    thay đổi DataLoader. Trọng số lớp = (tổng / (số lớp * số mẫu lớp)) ** power, kẹp trong
    [min_weight, max_weight]: power=1 cân bằng hoàn toàn, power=0 không cân bằng.
    Mặc định cũ (power=0.45, kẹp [0.60, 2.20]) chỉ tăng Error1 của SFE khoảng 3.7 lần so với Correct
    trong khi số mẫu chênh 22 lần, nên nhánh lỗi SFE gần như luôn đoán Correct.
    """
    datasets = (
        list(train_datasets)
        if isinstance(train_datasets, (list, tuple))
        else [train_datasets]
    )
    task_mappings = getattr(datasets[0], "task_mappings", TASK_MAPPINGS)
    ex_map = task_mappings["exercise"]
    num_exercises = len(ex_map)

    result: dict[str, torch.Tensor] = {}
    for task_name in tasks:
        if task_name not in task_mappings:
            continue
        cls_map = task_mappings[task_name]
        num_classes = len(cls_map)
        matrix = torch.ones((num_exercises, num_classes), dtype=torch.float32)

        per_ex_counts: dict[int, Counter[int]] = {e: Counter() for e in range(num_exercises)}
        for ds in datasets:
            target_rows = getattr(ds, "target_rows", {})
            sample_ids = getattr(ds, "sample_ids", [])
            for sid in sample_ids:
                row = target_rows.get(sid, {})
                if row.get("exercise_mask") == "true" and row.get(f"{task_name}_mask") == "true":
                    ex_raw = row.get("exercise_target")
                    cls_raw = row.get(f"{task_name}_target")
                    if ex_raw in ex_map and cls_raw in cls_map:
                        per_ex_counts[ex_map[ex_raw]][cls_map[cls_raw]] += 1

        for ex_id, counts in per_ex_counts.items():
            total_ex = sum(counts.values())
            if total_ex == 0:
                continue
            active_c = sum(1 for c in range(num_classes) if counts.get(c, 0) > 0)
            row_w = torch.ones(num_classes, dtype=torch.float32)
            active_mask = torch.zeros(num_classes, dtype=torch.bool)
            for c in range(num_classes):
                cnt = counts.get(c, 0)
                if cnt > 0:
                    raw = (total_ex / (max(1, active_c) * cnt)) ** power
                    row_w[c] = float(min(max(raw, min_weight), max_weight))
                    active_mask[c] = True
            if active_mask.any():
                mean_active = row_w[active_mask].mean()
                if mean_active > 0:
                    row_w[active_mask] = row_w[active_mask] / mean_active
            matrix[ex_id] = row_w
        result[task_name] = matrix
    return result


def compute_balanced_sample_weights(train_parts: list[Any]) -> list[float]:
    """Tính trọng số lấy mẫu cân bằng theo từng cặp (bài tập, Correct/Error).

    Giúp ngăn các nhánh lỗi có điều kiện (Exercise-Conditioned) học lệch theo tỉ lệ
    mẫu Đúng/Sai của từng bài tập (ví dụ ELK nhiều mẫu sai, SAR/SAL nhiều mẫu đúng).
    Các mẫu KiMoRe (chỉ học quality) giữ trọng số trung tính 1.0.
    """
    buckets: list[tuple[str, str]] = []
    for ds in train_parts:
        target_rows = getattr(ds, "target_rows", {})
        sample_ids = getattr(ds, "sample_ids", [])
        for sid in sample_ids:
            row = target_rows.get(sid, {})
            if row.get("exercise_mask") == "true" and row.get("global_evaluation_mask") == "true":
                ex = row.get("exercise_target", "UNK")
                status = "Correct" if row.get("global_evaluation_target") == "Correct" else "Error"
                buckets.append((ex, status))
            elif row.get("exercise_mask") == "true":
                buckets.append((row.get("exercise_target", "UNK"), "Unlabeled"))
            else:
                buckets.append(("KIMORE", "Quality"))

    counts = Counter(buckets)
    cls_counts = sorted(
        cnt
        for key, cnt in counts.items()
        if key[0] != "KIMORE" and key[1] in ("Correct", "Error") and cnt > 0
    )
    if not cls_counts:
        return [1.0] * len(buckets)

    median_count = float(cls_counts[len(cls_counts) // 2])
    weights: list[float] = []
    for key in buckets:
        if key[0] == "KIMORE" or key[1] not in ("Correct", "Error"):
            weights.append(1.0)
        else:
            raw_w = (median_count / max(counts[key], 1)) ** 0.5
            weights.append(float(min(max(raw_w, 0.5), 2.5)))
    return weights


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Joint multi-task training on KERAAL, KiMoRe, and IntelliRehabDS."
    )
    # KERAAL paths
    parser.add_argument(
        "--keraal-root",
        type=Path,
        default=Path.home() / "Documents" / "KERAAL",
        help="Root directory of KERAAL dataset",
    )
    parser.add_argument(
        "--keraal-manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "keraal" / "keraal_manifest.csv",
        help="Path to keraal_manifest.csv",
    )
    parser.add_argument(
        "--keraal-targets",
        type=Path,
        default=PROJECT_ROOT / "data" / "keraal" / "keraal_targets_preview.csv",
        help="Path to keraal_targets_preview.csv",
    )
    parser.add_argument(
        "--keraal-splits",
        type=Path,
        default=PROJECT_ROOT / "data" / "keraal" / "keraal_subject_split_preview.csv",
        help="Path to keraal_subject_split_preview.csv",
    )
    parser.add_argument(
        "--keraal-skeleton-source",
        type=str,
        choices=["kinect", "blazepose", "both", "mediapipe_world", "kinect_and_mediapipe"],
        default="kinect",
        help="KERAAL skeleton source: 'kinect' (default), 'mediapipe_world', 'kinect_and_mediapipe', 'blazepose', or 'both'",
    )
    parser.add_argument(
        "--keraal-mediapipe-dir",
        type=Path,
        default=None,
        help="Directory containing extracted KERAAL MediaPipe .npy files (default: <keraal-root>/mediapipe_world)",
    )
    parser.add_argument(
        "--keraal-exercises",
        nargs="+",
        default=["CTK", "ELK", "RTK"],
        choices=["CTK", "ELK", "RTK"],
        help="KERAAL exercise codes to keep (default: CTK ELK RTK)",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Optional checkpoint (.pt) to initialize weights for fine-tuning",
    )

    # KiMoRe paths
    parser.add_argument(
        "--kimore-root",
        type=Path,
        default=Path(r"D:\DATN\KIMORE"),
        help="Root directory of KiMoRe dataset",
    )
    parser.add_argument(
        "--kimore-manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "kimore" / "kimore_manifest.csv",
        help="Path to kimore_manifest.csv",
    )
    parser.add_argument(
        "--kimore-targets",
        type=Path,
        default=PROJECT_ROOT / "data" / "kimore" / "kimore_targets_preview.csv",
        help="Path to kimore_targets_preview.csv",
    )
    parser.add_argument(
        "--kimore-splits",
        type=Path,
        default=PROJECT_ROOT / "data" / "kimore" / "kimore_subject_split_preview.csv",
        help="Path to kimore_subject_split_preview.csv",
    )

    # IntelliRehabDS paths
    parser.add_argument(
        "--irds-root",
        type=Path,
        default=Path(r"D:\DATN\IntelliRehabDS"),
        help="Root directory of IntelliRehabDS dataset",
    )
    parser.add_argument(
        "--irds-manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "IntelliRehabDS" / "intelli_rehab_manifest.csv",
        help="Path to intelli_rehab_manifest.csv",
    )
    parser.add_argument(
        "--irds-targets",
        type=Path,
        default=PROJECT_ROOT / "data" / "IntelliRehabDS" / "intelli_rehab_targets_preview.csv",
        help="Path to intelli_rehab_targets_preview.csv",
    )
    parser.add_argument(
        "--irds-splits",
        type=Path,
        default=PROJECT_ROOT / "data" / "IntelliRehabDS" / "intelli_rehab_subject_split_preview.csv",
        help="Path to intelli_rehab_subject_split_preview.csv",
    )
    parser.add_argument(
        "--irds-exercises",
        nargs="+",
        default=["SFE"],
        choices=["SFE"],
        help="IntelliRehabDS exercise codes to keep (default: SFE)",
    )
    parser.add_argument(
        "--no-irds",
        action="store_true",
        help="Disable IntelliRehabDS dataset and train only on KERAAL + KiMoRe",
    )

    # Training parameters
    parser.add_argument(
        "--epochs",
        type=int,
        default=45,  # [CHỈNH SỬA]: Rút ngắn từ 70 về 45 vì mô hình đạt đỉnh sớm quanh Epoch 20-25
        help="Number of epochs (default: 45)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size (default: 16)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate (default: 0.001)",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=5e-4,  # [CHỈNH SỬA]: Tăng từ 1e-4 lên 5e-4 để tăng Regularization, giảm Overfitting
        help="AdamW weight decay (default: 5e-4)",
    )
    parser.add_argument(
        "--early-stopping",
        type=int,
        default=10,  # [BỔ SUNG MỚI]: Tự động dừng nếu val loss không cải thiện sau 10 epochs
        help="Early stopping patience in epochs (default: 10, set 0 to disable)",
    )
    parser.add_argument(
        "--selection-metric",
        choices=["error_f1", "loss"],
        default="error_f1",
        help=(
            "Chọn checkpoint tốt nhất và early stopping theo: 'error_f1' = trung bình macro-F1 trên val "
            "của exercise_error_class, global_evaluation, error_type (mặc định); 'loss' = val loss"
        ),
    )
    parser.add_argument(
        "--class-weight-power",
        type=float,
        default=0.75,
        help="Mức cân bằng lớp theo từng bài cho các head lỗi: 1 = cân bằng hoàn toàn, 0 = không (mặc định 0.75)",
    )
    parser.add_argument(
        "--class-weight-max",
        type=float,
        default=6.0,
        help="Trọng số lớp tối đa theo từng bài trước khi chuẩn hóa (mặc định 6.0)",
    )
    parser.add_argument(
        "--lr-scheduler",
        choices=["plateau", "cosine", "none"],
        default="plateau",
        help="LR scheduler type (default: plateau)",
    )
    parser.add_argument(
        "--lr-patience",
        type=int,
        default=6,
        help="Patience epochs for plateau scheduler (default: 6)",
    )
    parser.add_argument(
        "--lr-factor",
        type=float,
        default=0.5,
        help="Decay factor for plateau scheduler (default: 0.5)",
    )
    parser.add_argument(
        "--min-lr",
        type=float,
        default=5e-5,
        help="Minimum LR limit (default: 5e-5)",
    )
    parser.add_argument(
        "--task-weights",
        type=str,
        default=None,
        help="Comma-separated task weights (defaults to DEFAULT_TASK_WEIGHTS)",
    )
    parser.add_argument(
        "--use-class-weights",
        action="store_true",
        default=True,
        help="Apply balanced class weights for KERAAL classification tasks (default: True)",
    )
    parser.add_argument(
        "--pooling",
        choices=["mean", "last"],
        default="mean",
        help="Temporal pooling: 'mean' (Masked GAP) or 'last' (default: mean)",
    )
    parser.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply 3D skeleton augmentation on train batches (default: True)",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to train on ('cuda' or 'cpu')",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "Model v20",
        help="Directory to save model checkpoints and logs (default: artifacts/Model v20)",
    )
    parser.add_argument(
        "--preload",
        action="store_true",
        help="Preload datasets into memory for maximum training speed",
    )
    parser.add_argument(
        "--exercise-conditioned",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Condition error & quality heads on expected exercise while keeping exercise head independent (default: True)",
    )
    parser.add_argument(
        "--use-error-branch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Add dedicated temporal error BiGRU branch alongside shared backbone (default: True)",
    )
    parser.add_argument(
        "--error-hidden-dim",
        type=int,
        default=48,
        help="Hidden size of dedicated temporal error BiGRU branch (default: 48)",
    )
    parser.add_argument(
        "--freeze-exercise-backbone",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Freeze frame_encoder, shared BiGRU, and heads.exercise loaded from --init-checkpoint to preserve recognition 100%%",
    )
    parser.add_argument(
        "--exercise-embed-dim",
        type=int,
        default=16,
        help="Embedding dimension for exercise condition vector (default: 16)",
    )
    parser.add_argument(
        "--conditioned-hidden-dim",
        type=int,
        default=64,
        help="Hidden size of conditioned MLP error heads (default: 64)",
    )
    parser.add_argument(
        "--condition-dropout",
        type=float,
        default=0.20,
        help="Probability of dropping exercise condition to <UNK> during training (default: 0.20)",
    )
    parser.add_argument(
        "--balanced-sampling",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Balance sampling across (exercise, Correct/Error) pairs with WeightedRandomSampler (default: False; use --sfe-error-oversample instead)",
    )
    parser.add_argument(
        "--sfe-error-oversample",
        type=int,
        default=2,
        help="Repeat factor for SFE error clips in IntelliRehabDS train split (default: 2, set 1 to disable)",
    )
    # [BỔ SUNG MỚI]: Cấu hình 14 góc lâm sàng và cố định 90 frames cho Joint MTL
    parser.add_argument(
        "--input-dim",
        type=int,
        default=NUM_ANGLES,
        help=f"Input feature dimension per frame (default: {NUM_ANGLES} joint angles)",
    )
    parser.add_argument(
        "--target-length",
        type=int,
        default=90,
        help="Fixed sequence length in frames (default: 90 frames, ~3s at 30 FPS)",
    )
    parser.add_argument(
        "--no-angles",
        action="store_true",
        help="Disable 12-angle conversion and use raw 3D coordinates (25x3=75)",
    )
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    if not args.no_angles and args.input_dim != NUM_ANGLES:
        raise SystemExit(
            f"Lỗi: --input-dim {args.input_dim} nhưng bộ góc hiện tại có {NUM_ANGLES} góc. "
            f"Các giá trị 12/13/14/15 là của bộ góc cũ: dùng chúng sẽ cắt bỏ các góc cuối "
            f"(nâng tay, xoay vai). Bỏ tham số --input-dim hoặc đặt --input-dim {NUM_ANGLES}."
        )
    if args.freeze_exercise_backbone and args.init_checkpoint is None:
        raise SystemExit(
            "Lỗi: Cần truyền --init-checkpoint (ví dụ Model v12/best_model.pt) khi bật --freeze-exercise-backbone."
        )
    device = torch.device(args.device)
    task_weights = _parse_task_weights(args.task_weights)

    print("=" * 70)
    print("  JOINT MULTI-TASK LEARNING: KERAAL + KIMORE + INTELLIREHABDS")
    # Auto-detect nested folder structures (common when unzipping on Colab/Linux)
    keraal_root = args.keraal_root
    if not (keraal_root / "group1A").is_dir() and not (keraal_root / "group3").is_dir():
        for candidate in [keraal_root / keraal_root.name, keraal_root / "KERAAL", keraal_root / "keraal"]:
            if (candidate / "group1A").is_dir() or (candidate / "group3").is_dir():
                print(f"[INFO] Auto-detected nested KERAAL root: {candidate}")
                keraal_root = candidate
                break

    kimore_root = args.kimore_root
    if not (kimore_root / "CG").is_dir() and not (kimore_root / "cg").is_dir():
        for candidate in [kimore_root / kimore_root.name, kimore_root / "KIMORE", kimore_root / "kimore"]:
            if (candidate / "CG").is_dir() or (candidate / "cg").is_dir():
                print(f"[INFO] Auto-detected nested KiMoRe root: {candidate}")
                kimore_root = candidate
                break

    irds_root = args.irds_root
    if not (irds_root / "SkeletonData").is_dir() and not (irds_root / "Simplified").is_dir():
        for candidate in [irds_root / irds_root.name, irds_root / "IntelliRehabDS", irds_root / "intellirehabds"]:
            if (candidate / "SkeletonData").is_dir() or (candidate / "Simplified").is_dir():
                print(f"[INFO] Auto-detected nested IntelliRehabDS root: {candidate}")
                irds_root = candidate
                break

    use_irds = (
        not args.no_irds
        and irds_root.is_dir()
        and args.irds_manifest.is_file()
        and args.irds_targets.is_file()
        and args.irds_splits.is_file()
    )

    print("=" * 70)
    print(f"Device:           {device}")
    print(f"KERAAL Root:      {keraal_root}")
    print(f"KERAAL Exercises: {', '.join(args.keraal_exercises)} (Source: {args.keraal_skeleton_source})")
    print(f"KiMoRe Root:      {kimore_root}")
    if use_irds:
        print(f"IRDS Root:        {irds_root} (Exercises: {', '.join(args.irds_exercises)})")
    else:
        print("IRDS Dataset:     DISABLED or not found")
    print(f"Epochs:           {args.epochs} | Batch size: {args.batch_size} | Initial LR: {args.lr}")
    print(f"Pooling Strategy: {args.pooling.upper()} (Masked Global Average Pooling)")
    print(
        f"Conditioned MTL:  {'ENABLED' if args.exercise_conditioned else 'DISABLED'} "
        f"(error_branch={'ON' if (args.exercise_conditioned and args.use_error_branch) else 'OFF'}, "
        f"freeze_ex={'ON' if args.freeze_exercise_backbone else 'OFF'}, "
        f"cond_dropout={args.condition_dropout:.0%})"
    )
    print(f"Balanced Sample:  {'ENABLED' if args.balanced_sampling else 'DISABLED'}")
    print(f"Augmentation:     {'ENABLED' if args.augment else 'DISABLED'}")
    print(f"Task Weights:     {task_weights}")
    print(f"Output Directory: {args.output_dir}")
    print("=" * 70)

    # 1. Initialize Datasets
    use_angles = not args.no_angles
    target_length = args.target_length
    effective_input_dim = 75 if args.no_angles else args.input_dim
    dataset_num_angles = args.input_dim if use_angles else None

    print("\n--> Loading KERAAL Datasets...")
    keraal_train = KeraalMTLDataset(
        keraal_root,
        split="train",
        manifest_path=args.keraal_manifest,
        targets_path=args.keraal_targets,
        split_path=args.keraal_splits,
        preload=args.preload,
        use_angles=use_angles,
        target_length=target_length,
        num_angles=dataset_num_angles,
        skeleton_source=args.keraal_skeleton_source,
        mediapipe_world_dir=args.keraal_mediapipe_dir,
        allowed_exercises=args.keraal_exercises,
    )
    keraal_val = KeraalMTLDataset(
        keraal_root,
        split="validation",
        manifest_path=args.keraal_manifest,
        targets_path=args.keraal_targets,
        split_path=args.keraal_splits,
        preload=args.preload,
        use_angles=use_angles,
        target_length=target_length,
        num_angles=dataset_num_angles,
        skeleton_source=args.keraal_skeleton_source,
        mediapipe_world_dir=args.keraal_mediapipe_dir,
        allowed_exercises=args.keraal_exercises,
    )
    keraal_test = KeraalMTLDataset(
        keraal_root,
        split="test",
        manifest_path=args.keraal_manifest,
        targets_path=args.keraal_targets,
        split_path=args.keraal_splits,
        preload=args.preload,
        use_angles=use_angles,
        target_length=target_length,
        num_angles=dataset_num_angles,
        skeleton_source=args.keraal_skeleton_source,
        mediapipe_world_dir=args.keraal_mediapipe_dir,
        allowed_exercises=args.keraal_exercises,
    )

    print("--> Loading KiMoRe Datasets...")
    kimore_train = KimoreMTLDataset(
        kimore_root,
        split="train",
        manifest_path=args.kimore_manifest,
        targets_path=args.kimore_targets,
        split_path=args.kimore_splits,
        preload=args.preload,
        use_angles=use_angles,
        target_length=target_length,
        num_angles=dataset_num_angles,
    )
    kimore_val = KimoreMTLDataset(
        kimore_root,
        split="validation",
        manifest_path=args.kimore_manifest,
        targets_path=args.kimore_targets,
        split_path=args.kimore_splits,
        preload=args.preload,
        use_angles=use_angles,
        target_length=target_length,
        num_angles=dataset_num_angles,
    )
    kimore_test = KimoreMTLDataset(
        kimore_root,
        split="test",
        manifest_path=args.kimore_manifest,
        targets_path=args.kimore_targets,
        split_path=args.kimore_splits,
        preload=args.preload,
        use_angles=use_angles,
        target_length=target_length,
        num_angles=dataset_num_angles,
    )

    train_parts: list[Any] = [keraal_train, kimore_train]
    val_parts: list[Any] = [keraal_val, kimore_val]
    test_parts: list[Any] = [keraal_test, kimore_test]
    cls_train_datasets: list[Any] = [keraal_train]

    irds_counts = (0, 0, 0)
    if use_irds:
        print("--> Loading IntelliRehabDS Datasets (Method 2)...")
        irds_train = IntelliRehabMTLDataset(
            irds_root,
            split="train",
            manifest_path=args.irds_manifest,
            targets_path=args.irds_targets,
            split_path=args.irds_splits,
            preload=args.preload,
            use_angles=use_angles,
            target_length=target_length,
            num_angles=dataset_num_angles,
            allowed_exercises=args.irds_exercises,
        )
        irds_val = IntelliRehabMTLDataset(
            irds_root,
            split="validation",
            manifest_path=args.irds_manifest,
            targets_path=args.irds_targets,
            split_path=args.irds_splits,
            preload=args.preload,
            use_angles=use_angles,
            target_length=target_length,
            num_angles=dataset_num_angles,
            allowed_exercises=args.irds_exercises,
        )
        irds_test = IntelliRehabMTLDataset(
            irds_root,
            split="test",
            manifest_path=args.irds_manifest,
            targets_path=args.irds_targets,
            split_path=args.irds_splits,
            preload=args.preload,
            use_angles=use_angles,
            target_length=target_length,
            num_angles=dataset_num_angles,
            allowed_exercises=args.irds_exercises,
        )
        if args.sfe_error_oversample > 1:
            base_ids = list(irds_train.sample_ids)
            extra_err_ids = [
                sid
                for sid in base_ids
                if irds_train.target_rows.get(sid, {}).get("error_type_target", "none") != "none"
            ]
            if extra_err_ids:
                irds_train.sample_ids = base_ids + extra_err_ids * (args.sfe_error_oversample - 1)
                print(
                    f"    * SFE Error Oversampling (x{args.sfe_error_oversample}): "
                    f"+{len(extra_err_ids) * (args.sfe_error_oversample - 1)} error clips "
                    f"-> IRDS train={len(irds_train)} clips"
                )
        train_parts.append(irds_train)
        val_parts.append(irds_val)
        test_parts.append(irds_test)
        cls_train_datasets.append(irds_train)
        irds_counts = (len(irds_train), len(irds_val), len(irds_test))

    # 2. Concatenate Datasets
    combined_train = ConcatDataset(train_parts)
    combined_val = ConcatDataset(val_parts)
    combined_test = ConcatDataset(test_parts)

    print("\n--> Dataset Inventory (Subject-Disjoint):")
    print(
        f"    * TRAIN : KERAAL={len(keraal_train):3} + KiMoRe={len(kimore_train):3} + "
        f"IRDS={irds_counts[0]:4} => Total={len(combined_train):4} clips"
    )
    print(
        f"    * VAL   : KERAAL={len(keraal_val):3} + KiMoRe={len(kimore_val):3} + "
        f"IRDS={irds_counts[1]:4} => Total={len(combined_val):4} clips"
    )
    print(
        f"    * TEST  : KERAAL={len(keraal_test):3} + KiMoRe={len(kimore_test):3} + "
        f"IRDS={irds_counts[2]:4} => Total={len(combined_test):4} clips"
    )
    print(f"    * Features: {effective_input_dim} dims | Length: {target_length} frames")

    train_sampler = None
    if args.balanced_sampling and len(combined_train) > 0:
        sample_weights = compute_balanced_sample_weights(train_parts)
        train_sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )

    train_loader = DataLoader(
        combined_train,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        collate_fn=collate_keraal_mtl,
    )
    val_loader = DataLoader(
        combined_val,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_keraal_mtl,
    )
    test_loader = DataLoader(
        combined_test,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_keraal_mtl,
    )

    # Class weights for KERAAL + IntelliRehabDS classification tasks
    class_weights = None
    per_exercise_class_weights = None
    if args.use_class_weights:
        class_weights = compute_keraal_class_weights(cls_train_datasets)
        if args.exercise_conditioned:
            per_exercise_class_weights = compute_per_exercise_class_weights(
                cls_train_datasets,
                power=args.class_weight_power,
                max_weight=args.class_weight_max,
            )
            ex_names = sorted(TASK_MAPPINGS["exercise"], key=TASK_MAPPINGS["exercise"].__getitem__)
            print("\n--> Per-exercise class weights (exercise_error_class: Correct/Error1/Error2/Error3):")
            for ex_id, row in enumerate(per_exercise_class_weights["exercise_error_class"].tolist()):
                print(f"    * {ex_names[ex_id]:4}: " + " / ".join(f"{w:.2f}" for w in row))

    # 3. Model & Optimizer
    model = KeraalSharedBackbone(
        input_dim=effective_input_dim,
        pooling=args.pooling,
        exercise_conditioned=args.exercise_conditioned,
        exercise_embedding_dim=args.exercise_embed_dim,
        conditioned_hidden_size=args.conditioned_hidden_dim,
        use_error_branch=bool(args.exercise_conditioned and args.use_error_branch),
        error_hidden_size=args.error_hidden_dim,
    ).to(device)
    if args.init_checkpoint is not None:
        state_dict, init_metadata = load_checkpoint(args.init_checkpoint)
        try:
            check_feature_compatibility(init_metadata, effective_input_dim, source=str(args.init_checkpoint))
        except FeatureSetMismatchError as exc:
            if args.freeze_exercise_backbone:
                raise SystemExit(f"Lỗi: không thể đóng băng nhánh nhận diện từ checkpoint khác bộ đặc trưng. {exc}")
            print(f"[WARN] {exc}\n[WARN] Chỉ nạp các tensor cùng shape; lớp đầu vào sẽ học lại từ đầu.")
        current_state = model.state_dict()
        loaded_keys: set[str] = set()
        for k, v in state_dict.items():
            if k in current_state:
                if current_state[k].shape == v.shape:
                    current_state[k] = v
                    loaded_keys.add(k)
                elif k.startswith("heads.") and current_state[k].ndim == v.ndim and v.shape[0] < current_state[k].shape[0] and current_state[k].shape[1:] == v.shape[1:]:
                    # Copy overlapping classes (e.g. CTK, ELK, RTK from a 3-class checkpoint into an 8-class head)
                    current_state[k][: v.shape[0]] = v
                    loaded_keys.add(k)
        if args.freeze_exercise_backbone:
            required_prefixes = ("frame_encoder.", "shared_temporal_backbone.", "heads.exercise.")
            missing_frozen = [
                k for k in current_state if k.startswith(required_prefixes) and k not in loaded_keys
            ]
            if missing_frozen:
                raise RuntimeError(
                    f"Checkpoint {args.init_checkpoint} thiếu trọng số nhận diện cần đóng băng: {missing_frozen}"
                )
        model.load_state_dict(current_state)
        print(f"[INFO] Loaded {len(loaded_keys)}/{len(current_state)} weight tensors from: {args.init_checkpoint}")

    if args.freeze_exercise_backbone:
        model.set_freeze_exercise_backbone(True)
        frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        trainable_params_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"[INFO] Frozen exercise recognition branch ({frozen_params:,} params frozen | "
            f"{trainable_params_count:,} params trainable for multi-task error & quality)"
        )

    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = None
    if args.lr_scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=args.lr_factor,
            patience=args.lr_patience,
            min_lr=args.min_lr,
        )
    elif args.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs,
            eta_min=args.min_lr,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Khi đóng băng nhánh nhận diện bài tập, chỉ tính train/val loss trên 6 task đang học
    # để Early Stopping và LR Scheduler bám sát chất lượng bắt lỗi; lúc Test vẫn đánh giá đủ 7 task.
    fit_task_weights = dict(task_weights)
    if args.freeze_exercise_backbone:
        fit_task_weights.pop("exercise", None)

    checkpoint_metadata = {
        **feature_metadata(effective_input_dim, target_length=target_length),
        "exercise_labels": sorted(TASK_MAPPINGS["exercise"], key=TASK_MAPPINGS["exercise"].__getitem__),
        "selection_metric": args.selection_metric,
        "keraal_skeleton_source": args.keraal_skeleton_source,
        "train_args": {key: str(value) for key, value in vars(args).items()},
    }

    # 4. Fit Model
    print("\n--> Starting Joint Training...\n")
    history = fit(
        model=model,
        train_batches=train_loader,
        validation_batches=val_loader,
        optimizer=optimizer,
        epochs=args.epochs,
        device=device,
        task_weights=fit_task_weights,
        class_weights=class_weights,
        per_exercise_class_weights=per_exercise_class_weights,
        scheduler=scheduler,
        checkpoint_dir=args.output_dir,
        augment=args.augment,
        condition_dropout=args.condition_dropout if args.exercise_conditioned else 0.0,
        early_stopping_patience=args.early_stopping if args.early_stopping > 0 else None,
        verbose=True,
        selection_metric=args.selection_metric,
        checkpoint_metadata=checkpoint_metadata,
    )

    history_path = args.output_dir / "training_history.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"\n[OK] Training history saved to: {history_path}")

    # 5. Evaluate on Unseen Test Sets
    best_model_path = args.output_dir / "best_model.pt"
    if best_model_path.is_file():
        print(f"\n--> Loading best model checkpoint: {best_model_path}")
        best_state, _ = load_checkpoint(best_model_path)
        model.load_state_dict(best_state)

    print("\n--> Evaluating on Combined TEST Set...")
    combined_test_results = evaluate(
        model=model,
        batches=test_loader,
        device=device,
        task_weights=task_weights,
    )

    print("\n" + "=" * 65)
    print("           COMBINED TEST SET EVALUATION RESULTS")
    print("=" * 65)
    print(f"Overall Test Loss: {combined_test_results['loss']:.4f}")
    print("\nClassification Tasks (KERAAL):")
    for t_name, acc in combined_test_results.get("task_accuracies", {}).items():
        f1 = combined_test_results.get("task_macro_f1", {}).get(t_name, 0.0)
        cnt = combined_test_results.get("task_sample_counts", {}).get(t_name, 0)
        print(f"  * {t_name:22}: Accuracy={acc * 100:5.1f}% | Macro F1={f1:.4f} (N={cnt})")

    if "quality" in combined_test_results.get("task_mae", {}):
        mae = combined_test_results["task_mae"]["quality"]
        rmse = combined_test_results["task_rmse"]["quality"]
        cnt = combined_test_results.get("task_sample_counts", {}).get("quality", 0)
        print("\nMovement Quality Scoring Task (KiMoRe):")
        print(f"  * Normalized Quality MAE:  {mae:.4f}  (Scale 0.0 - 1.0)")
        print(f"  * Normalized Quality RMSE: {rmse:.4f}  (Scale 0.0 - 1.0)")
        print(f"  * Raw EAAQ Score MAE:      {mae * 50.0:.2f} / 50 clinical score")
        print(f"  * Raw EAAQ Score RMSE:     {rmse * 50.0:.2f} / 50 clinical score (N={cnt})")
    print("=" * 65)

    test_eval_path = args.output_dir / "test_evaluation.json"
    with test_eval_path.open("w", encoding="utf-8") as f:
        json.dump(combined_test_results, f, indent=2)
    print(f"[OK] Test evaluation report saved to: {test_eval_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
