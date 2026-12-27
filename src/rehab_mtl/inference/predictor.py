"""Load model và dự đoán cho một chuỗi khung xương."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from rehab_mtl.checkpoint import XYZ_INPUT_DIM, check_feature_compatibility, load_checkpoint
from rehab_mtl.datasets.label_maps import LEGACY_8_EXERCISE_TO_ID, TASK_MAPPINGS
from rehab_mtl.features.angles import (
    NUM_ANGLES,
    resample_sequence_to_fixed_length,
    transform_kinect_sequence_to_angles,
)
from rehab_mtl.models.shared_backbone import KeraalSharedBackbone


def load_model(
    path: str | Path,
    *,
    pooling: str = "mean",
    allow_feature_mismatch: bool = False,
) -> KeraalSharedBackbone:
    """Load model checkpoint và tự động nhận diện input_dim cũng như số lớp mỗi head.

    Từ chối checkpoint không ghi bộ góc hoặc ghi bộ góc khác code hiện tại
    (``FeatureSetMismatchError``), trừ khi ``allow_feature_mismatch=True``.
    """
    state, metadata = load_checkpoint(path)
    # [BỔ SUNG]: Tự động phát hiện kích thước lớp đầu vào, chế độ Exercise-Conditioned và số lớp mỗi head
    in_features = (
        state.get("frame_encoder.0.weight", torch.empty(0, NUM_ANGLES)).shape[1]
        if "frame_encoder.0.weight" in state
        else NUM_ANGLES
    )
    if not allow_feature_mismatch:
        check_feature_compatibility(metadata, int(in_features), source=str(path))
    is_conditioned = "exercise_embedding.weight" in state
    use_error_branch = "error_frame_encoder.0.weight" in state
    error_hidden_size = (
        int(state["error_frame_encoder.0.weight"].shape[0]) if use_error_branch else 48
    )
    exercise_embedding_dim = (
        int(state["exercise_embedding.weight"].shape[1]) if is_conditioned else 16
    )
    conditioned_hidden_size = 64

    custom_mappings: dict[str, dict[str, int]] = {}
    for task_name, default_map in TASK_MAPPINGS.items():
        mlp_in_key = f"heads.{task_name}.0.weight"
        mlp_out_key = f"heads.{task_name}.4.weight"
        linear_key = f"heads.{task_name}.weight"
        if mlp_in_key in state:
            conditioned_hidden_size = int(state[mlp_in_key].shape[0])
        weight_key = mlp_out_key if mlp_out_key in state else linear_key
        if weight_key in state:
            num_classes = int(state[weight_key].shape[0])
            if task_name == "exercise" and num_classes == len(LEGACY_8_EXERCISE_TO_ID):
                custom_mappings[task_name] = dict(LEGACY_8_EXERCISE_TO_ID)
            else:
                sorted_items = sorted(default_map.items(), key=lambda kv: kv[1])[:num_classes]
                custom_mappings[task_name] = dict(sorted_items)
        else:
            custom_mappings[task_name] = dict(default_map)

    model = KeraalSharedBackbone(
        input_dim=in_features,
        pooling=pooling,
        task_mappings=custom_mappings,
        exercise_conditioned=is_conditioned,
        exercise_embedding_dim=exercise_embedding_dim,
        conditioned_hidden_size=conditioned_hidden_size,
        use_error_branch=use_error_branch,
        error_hidden_size=error_hidden_size,
        temporal_encoder="conv" if "input_mean" in state else "gru",
    )
    model.load_state_dict(state)
    model.eval()
    model.checkpoint_metadata = metadata or {}
    return model


def _prepare_inputs(
    model: KeraalSharedBackbone,
    sequence: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chuẩn bị (tensor_in, lengths) khớp với input_dim của checkpoint."""
    seq = np.asarray(sequence, dtype=np.float32)

    # Mô hình học trên góc khớp (mọi input_dim khác 75 tọa độ XYZ)
    if model.input_dim != XYZ_INPUT_DIM:
        if seq.ndim == 3 and seq.shape[1] == 25 and model.input_dim <= NUM_ANGLES:
            # Chuỗi [T, 25, 3] -> Chuyển thành góc và nội suy về 90 frames
            features = transform_kinect_sequence_to_angles(seq, target_length=90)[:, :model.input_dim]
        elif seq.ndim == 2 and seq.shape[1] == model.input_dim:
            # Chuỗi góc đã tính sẵn: chỉ nội suy thời gian, không tính lại góc
            features = (
                seq
                if len(seq) == 90
                else resample_sequence_to_fixed_length(seq, target_length=90)
            )
        elif seq.ndim == 2 and seq.shape[1] >= model.input_dim:
            features = seq[:, :model.input_dim]
        else:
            raise ValueError(f"Không thể chuyển đổi chuỗi shape {seq.shape} sang {model.input_dim} góc")
        tensor_in = torch.from_numpy(features).unsqueeze(0)  # [1, 90, input_dim]
        lengths = torch.tensor([len(features)], dtype=torch.long)
        return tensor_in, lengths

    # Trường hợp mô hình cũ dùng 75 tọa độ XYZ
    xyz = seq - seq[0, 0]
    return (
        torch.from_numpy(xyz).unsqueeze(0),
        torch.tensor([len(xyz)], dtype=torch.long),
    )


@torch.no_grad()
def _forward(
    model: KeraalSharedBackbone,
    sequence: np.ndarray,
    *,
    expected_exercise: str | None = None,
    auto_condition_threshold: float = 0.60,
) -> dict[str, torch.Tensor]:
    """Forward một chuỗi qua mô hình, truyền mã bài tập vào các nhánh lỗi nếu model có điều kiện."""
    tensor_in, lengths = _prepare_inputs(model, sequence)
    if not getattr(model, "exercise_conditioned", False):
        return model(tensor_in, lengths)

    shared_features = model.encode_features(tensor_in, lengths)
    error_features = (
        model.encode_error_features(tensor_in, lengths)
        if getattr(model, "use_error_branch", False)
        else None
    )
    device = shared_features.device
    if expected_exercise is not None:
        ex_id = model.exercise_to_id.get(expected_exercise, model.unk_exercise_id)
        cond_ids = torch.tensor([ex_id], dtype=torch.long, device=device)
        return model.predict_heads(
            shared_features,
            exercise_ids=cond_ids,
            error_features=error_features,
        )

    # Chế độ tự nhận diện (không truyền expected_exercise):
    # Nhánh exercise dự đoán trước từ shared_features; nếu đủ tin cậy thì dùng mã đó cho nhánh lỗi.
    ex_logits = model.heads["exercise"](shared_features)
    ex_probs = torch.softmax(ex_logits[0], dim=-1)
    top_conf, top_id = torch.max(ex_probs, dim=-1)
    if float(top_conf.item()) >= auto_condition_threshold:
        cond_ids = top_id.view(1)
    else:
        cond_ids = torch.tensor([model.unk_exercise_id], dtype=torch.long, device=device)
    return model.predict_heads(
        shared_features,
        exercise_ids=cond_ids,
        error_features=error_features,
    )


def predict(
    model: KeraalSharedBackbone,
    keraal_sequence: np.ndarray,
    kimore_sequence: np.ndarray | None = None,
    *,
    expected_exercise: str | None = None,
) -> tuple[dict[str, np.ndarray], float | None]:
    """Trả (xác suất các head phân loại, điểm quality 0-1).

    - Nhánh ``exercise`` luôn dự đoán độc lập từ chuyển động.
    - Nếu model bật ``exercise_conditioned`` và có ``expected_exercise``, các nhánh bắt lỗi
      và ``quality`` sẽ đánh giá dựa trên bài tập được giao đó.
    """
    outputs = _forward(model, keraal_sequence, expected_exercise=expected_exercise)
    probabilities = {
        task: torch.softmax(value[0], dim=-1).numpy()
        for task, value in outputs.items()
        if task != "quality"
    }
    quality_outputs = (
        outputs
        if kimore_sequence is None
        else _forward(model, kimore_sequence, expected_exercise=expected_exercise)
    )
    quality = quality_outputs.get("quality")
    return probabilities, (float(quality[0]) if quality is not None else None)
