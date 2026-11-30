#!/usr/bin/env python3
"""Train the standalone IntelliRehabDS multi-task model using subject-disjoint splits."""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
from collections import Counter
from collections.abc import Sized
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rehab_mtl.datasets.intelli_rehab_dataset import build_intelli_rehab_dataloaders  # noqa: E402
from rehab_mtl.datasets.label_maps import TASK_MAPPINGS  # noqa: E402
from rehab_mtl.features.angles import NUM_ANGLES  # noqa: E402
from rehab_mtl.models.shared_backbone import KeraalSharedBackbone  # noqa: E402
from rehab_mtl.training.engine import evaluate, fit  # noqa: E402

if sys.platform == "win32" and isinstance(sys.stdout, io.TextIOWrapper):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

DEFAULT_TASK_WEIGHTS: dict[str, float] = {
    "exercise": 1.2,
    "exercise_error_class": 1.2,
    "global_evaluation": 1.2,
    "error_type": 1.2,
    "severity": 0.8,
    "body_part": 0.6,
    "quality": 1.0,
}


def compute_irds_class_weights(
    train_dataset: Any,
    max_weight: float = 3.0,
) -> dict[str, torch.Tensor]:
    """Compute smoothed inverse-frequency class weights from IntelliRehabDS train split."""
    task_mappings = getattr(train_dataset, "task_mappings", TASK_MAPPINGS)
    target_rows = getattr(train_dataset, "target_rows", {})
    sample_ids = getattr(train_dataset, "sample_ids", [])

    computed: dict[str, torch.Tensor] = {}
    for task_name, mapping in task_mappings.items():
        if task_name == "quality":
            continue
        num_classes = len(mapping)
        counts: Counter[int] = Counter()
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
                raw_w = math.sqrt(total_samples / (max(1, active_classes) * cnt))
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


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the IntelliRehabDS multi-task model with subject-disjoint splits."
    )
    parser.add_argument(
        "--irds-root",
        type=Path,
        default=Path(r"D:\DATN\IntelliRehabDS"),
        help="Root directory of the IntelliRehabDS dataset",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "IntelliRehabDS" / "intelli_rehab_manifest.csv",
        help="Path to intelli_rehab_manifest.csv",
    )
    parser.add_argument(
        "--targets",
        type=Path,
        default=PROJECT_ROOT / "data" / "IntelliRehabDS" / "intelli_rehab_targets_preview.csv",
        help="Path to intelli_rehab_targets_preview.csv",
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=PROJECT_ROOT / "data" / "IntelliRehabDS" / "intelli_rehab_subject_split_preview.csv",
        help="Path to intelli_rehab_subject_split_preview.csv",
    )
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--early-stopping", type=int, default=10)
    parser.add_argument(
        "--lr-scheduler",
        choices=["none", "plateau", "cosine"],
        default="plateau",
    )
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument(
        "--pooling",
        choices=["mean", "last"],
        default="mean",
    )
    parser.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--use-class-weights",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "intelli_rehab_baseline",
    )
    parser.add_argument("--preload", action="store_true")
    parser.add_argument("--input-dim", type=int, default=NUM_ANGLES)
    parser.add_argument("--target-length", type=int, default=90)
    parser.add_argument("--no-angles", action="store_true")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    device = torch.device(args.device)

    print("=" * 65)
    print("  INTELLIREHABDS MULTI-TASK TRAINING (METHOD 2 - SUBJECT-DISJOINT)")
    print("=" * 65)
    print(f"Device:           {device}")
    print(f"IRDS Root:        {args.irds_root}")
    print(f"Manifest:         {args.manifest}")
    print(f"Epochs:           {args.epochs} | Batch size: {args.batch_size} | LR: {args.lr}")
    print(f"Output Dir:       {args.output_dir}")
    print("=" * 65)

    loaders = build_intelli_rehab_dataloaders(
        intelli_rehab_root=args.irds_root,
        manifest_path=args.manifest,
        targets_path=args.targets,
        split_path=args.splits,
        batch_size=args.batch_size,
        preload=args.preload,
        use_angles=not args.no_angles,
        target_length=args.target_length,
    )

    train_loader = loaders["train"]
    val_loader = loaders["validation"]
    test_loader = loaders["test"]

    assert isinstance(train_loader.dataset, Sized)
    assert isinstance(val_loader.dataset, Sized)
    assert isinstance(test_loader.dataset, Sized)

    print(
        f"\n--> Dataset Splits: Train={len(train_loader.dataset)} | "
        f"Val={len(val_loader.dataset)} | Test={len(test_loader.dataset)}"
    )

    class_weights = (
        compute_irds_class_weights(train_loader.dataset)
        if args.use_class_weights
        else None
    )

    effective_input_dim = 75 if args.no_angles else args.input_dim
    model = KeraalSharedBackbone(
        input_dim=effective_input_dim,
        pooling=args.pooling,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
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

    history = fit(
        model=model,
        train_batches=train_loader,
        validation_batches=val_loader,
        optimizer=optimizer,
        epochs=args.epochs,
        device=device,
        task_weights=DEFAULT_TASK_WEIGHTS,
        class_weights=class_weights,
        scheduler=scheduler,
        checkpoint_dir=args.output_dir,
        augment=args.augment,
        early_stopping_patience=args.early_stopping if args.early_stopping > 0 else None,
        verbose=True,
    )

    history_path = args.output_dir / "training_history.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    best_model_path = args.output_dir / "best_model.pt"
    if best_model_path.is_file():
        model.load_state_dict(
            torch.load(best_model_path, map_location=device, weights_only=True)
        )

    test_results = evaluate(
        model=model,
        batches=test_loader,
        device=device,
        task_weights=DEFAULT_TASK_WEIGHTS,
    )

    print("\n" + "=" * 65)
    print("           INTELLIREHABDS TEST SET EVALUATION RESULTS")
    print("=" * 65)
    print(f"Overall Test Loss: {test_results['loss']:.4f}")
    for t_name, acc in test_results.get("task_accuracies", {}).items():
        f1 = test_results.get("task_macro_f1", {}).get(t_name, 0.0)
        cnt = test_results.get("task_sample_counts", {}).get(t_name, 0)
        print(f"  * {t_name:22}: Accuracy={acc * 100:5.1f}% | Macro F1={f1:.4f} (N={cnt})")
    if "quality" in test_results.get("task_mae", {}):
        print(
            f"  * {'quality (MAE/RMSE)':22}: MAE={test_results['task_mae']['quality']:.4f} | "
            f"RMSE={test_results['task_rmse']['quality']:.4f}"
        )
    print("=" * 65)

    test_eval_path = args.output_dir / "test_evaluation.json"
    with test_eval_path.open("w", encoding="utf-8") as f:
        json.dump(test_results, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
