"""Checkpoint format that records which input features a model was trained on.

A checkpoint saved by ``save_checkpoint`` is ``{"model_state_dict": ..., "metadata": ...}``.
``metadata["feature_set"]`` and ``metadata["feature_names"]`` let inference refuse a model
whose angle features differ from the code computing them (for example Model v20, trained on
the 14-angle set, run against code that computes a different set).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

from rehab_mtl.features.angles import ANGLE_NAMES, FEATURE_SET

XYZ_FEATURE_SET = "kinect_xyz_75"
XYZ_INPUT_DIM = 75


class FeatureSetMismatchError(ValueError):
    """The checkpoint was trained on features this code does not compute."""


def feature_metadata(input_dim: int, *, target_length: int = 90) -> dict[str, Any]:
    """Describe the per-frame features of a model with ``input_dim`` inputs."""
    if input_dim == XYZ_INPUT_DIM:
        return {"feature_set": XYZ_FEATURE_SET, "feature_names": [], "target_length": None}
    if not 0 < input_dim <= len(ANGLE_NAMES):
        raise ValueError(f"input_dim={input_dim} không khớp bộ góc {FEATURE_SET} ({len(ANGLE_NAMES)} góc)")
    return {
        "feature_set": FEATURE_SET,
        "feature_names": list(ANGLE_NAMES[:input_dim]),
        "target_length": target_length,
    }


def save_checkpoint(
    model: nn.Module,
    path: str | Path,
    metadata: Mapping[str, Any],
) -> None:
    torch.save({"model_state_dict": model.state_dict(), "metadata": dict(metadata)}, Path(path))


def load_checkpoint(path: str | Path) -> tuple[dict[str, torch.Tensor], dict[str, Any] | None]:
    """Return ``(state_dict, metadata)``; metadata is ``None`` for a bare legacy state dict."""
    raw = torch.load(Path(path), map_location="cpu", weights_only=True)
    if isinstance(raw, dict) and "model_state_dict" in raw:
        metadata = raw.get("metadata")
        return raw["model_state_dict"], (dict(metadata) if isinstance(metadata, dict) else None)
    return raw, None


def check_feature_compatibility(
    metadata: Mapping[str, Any] | None,
    input_dim: int,
    *,
    source: str = "checkpoint",
) -> None:
    """Raise ``FeatureSetMismatchError`` unless this code computes the model's input features."""
    if input_dim == XYZ_INPUT_DIM and (metadata is None or metadata.get("feature_set") == XYZ_FEATURE_SET):
        return
    if metadata is None:
        raise FeatureSetMismatchError(
            f"{source} không ghi bộ đặc trưng đã dùng khi train (checkpoint cũ, input_dim={input_dim}). "
            f"Code hiện tại tính bộ góc {FEATURE_SET} ({len(ANGLE_NAMES)} góc): đưa checkpoint cũ vào "
            "sẽ cho kết quả sai mà không báo lỗi. Hãy chạy checkpoint này bằng đúng commit đã train nó "
            "(Model v20: bộ 14 góc, commit 0517fe7), hoặc train lại bằng code hiện tại."
        )
    feature_set = metadata.get("feature_set")
    expected_names = list(ANGLE_NAMES[:input_dim])
    names = list(metadata.get("feature_names") or [])
    if feature_set != FEATURE_SET or names != expected_names:
        raise FeatureSetMismatchError(
            f"{source} được train trên bộ đặc trưng {feature_set!r} {names}, "
            f"nhưng code hiện tại tính {FEATURE_SET!r} {expected_names}."
        )
