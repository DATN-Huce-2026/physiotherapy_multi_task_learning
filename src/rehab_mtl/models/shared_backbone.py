"""Clip-level shared-backbone model for KERAAL Kinect XYZ sequences."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from rehab_mtl.datasets.label_maps import (
    BODY_PART_TO_ID,
    ERROR_TYPE_TO_ID,
    EXERCISE_ERROR_CLASS_TO_ID,
    EXERCISE_TO_ID,
    GLOBAL_EVALUATION_TO_ID,
    SEVERITY_TO_ID,
)
from rehab_mtl.features.angles import NUM_ANGLES


TASK_MAPPINGS = {
    "exercise": EXERCISE_TO_ID,
    "exercise_error_class": EXERCISE_ERROR_CLASS_TO_ID,
    "global_evaluation": GLOBAL_EVALUATION_TO_ID,
    "error_type": ERROR_TYPE_TO_ID,
    "severity": SEVERITY_TO_ID,
    "body_part": BODY_PART_TO_ID,
}


class ConvTemporalEncoder(nn.Module):
    """Three Conv1d layers over time: [batch, time, in_size] -> [batch, time / 4, out_size]."""

    def __init__(self, in_size: int, out_size: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(in_size, out_size, kernel_size=5, padding=2),
            nn.BatchNorm1d(out_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_size, out_size, kernel_size=5, padding=2, stride=2),
            nn.BatchNorm1d(out_size),
            nn.GELU(),
            nn.Conv1d(out_size, out_size, kernel_size=5, padding=2, stride=2),
            nn.BatchNorm1d(out_size),
            nn.GELU(),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.layers(frames.transpose(1, 2)).transpose(1, 2)


class KeraalSharedBackbone(nn.Module):
    """Predict clip-level labels from a Kinect XYZ sequence.

    Input ``xyz`` has shape ``[batch, time, 25, 3]``. ``lengths`` gives the
    real frame count for each sequence before batch padding. The frame encoder
    and bidirectional GRU are shared by all task heads.

    Supports Masked Global Average Pooling over all valid frames to capture
    motion deviations throughout the entire exercise clip (rather than only the final frame).
    """

    def __init__(
        self,
        *,
        input_dim: int = NUM_ANGLES,  # [BỔ SUNG MỚI]: Tham số input_dim cho góc lâm sàng (thay thế 75 tọa độ)
        num_joints: int | None = None,  # [TÙY CHỌN]: Giữ tương thích ngược với mô hình cũ
        coordinates_per_joint: int | None = None,
        frame_embedding_size: int = 64,
        recurrent_hidden_size: int = 64,
        dropout: float = 0.5,  # [CHỈNH SỬA]: Tăng dropout từ 0.4 lên 0.5 để giảm thiểu Overfitting
        pooling: str = "mean",  # "mean" (Masked Global Average Pooling) or "last"
        task_mappings: dict[str, dict[str, int]] | None = None,
        exercise_conditioned: bool = False,
        exercise_embedding_dim: int = 16,
        conditioned_hidden_size: int = 64,
        use_error_branch: bool = False,
        error_hidden_size: int = 48,
        freeze_exercise_backbone: bool = False,
        temporal_encoder: str = "gru",
    ) -> None:
        super().__init__()
        if temporal_encoder not in ("gru", "conv"):
            raise ValueError(f"temporal_encoder must be 'gru' or 'conv', got {temporal_encoder!r}")
        self.temporal_encoder = temporal_encoder
        # [CHỈNH SỬA]: Xác định kích thước frame đầu vào: 12 (góc) hoặc 25*3=75 (tọa độ cũ)
        if num_joints is not None and coordinates_per_joint is not None:
            self.input_dim = num_joints * coordinates_per_joint
            self.num_joints = num_joints
            self.coordinates_per_joint = coordinates_per_joint
        else:
            self.input_dim = input_dim
            self.num_joints = None
            self.coordinates_per_joint = None

        self.pooling = pooling
        active_mappings = task_mappings or TASK_MAPPINGS
        self.exercise_to_id: dict[str, int] = dict(active_mappings.get("exercise", EXERCISE_TO_ID))
        self.num_exercises = len(self.exercise_to_id)
        self.unk_exercise_id = self.num_exercises
        self.exercise_conditioned = bool(exercise_conditioned)
        self.use_error_branch = bool(use_error_branch and self.exercise_conditioned)
        self.error_hidden_size = error_hidden_size if self.use_error_branch else 0
        self.exercise_embedding_dim = exercise_embedding_dim if self.exercise_conditioned else 0
        self.conditioned_hidden_size = conditioned_hidden_size
        self.freeze_exercise_backbone = False

        # [CHỈNH SỬA]: Lớp Linear đầu vào nhận self.input_dim (12 hoặc 75)
        self.frame_encoder = nn.Sequential(
            nn.Linear(self.input_dim, frame_embedding_size),
            nn.LayerNorm(frame_embedding_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        is_conv = self.temporal_encoder == "conv"
        if is_conv:
            # Chuẩn hóa đầu vào theo thống kê tập train; lưu trong checkpoint
            self.register_buffer("input_mean", torch.zeros(self.input_dim))
            self.register_buffer("input_std", torch.ones(self.input_dim))
            self.shared_temporal_backbone: nn.Module = ConvTemporalEncoder(
                frame_embedding_size, recurrent_hidden_size * 2, dropout
            )
        else:
            self.shared_temporal_backbone = nn.GRU(
                input_size=frame_embedding_size,
                hidden_size=recurrent_hidden_size,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )

        self.feature_dropout = nn.Dropout(dropout)

        shared_feature_size = recurrent_hidden_size * 2
        if self.use_error_branch:
            # Nhánh trích xuất chuỗi thời gian chuyên biệt cho đánh giá lỗi & biên độ đỉnh (Mean + Max Pooling)
            self.error_frame_encoder = nn.Sequential(
                # Nhánh conv nhận thêm độ lệch của từng góc so với đầu lần tập
                nn.Linear(self.input_dim * (2 if is_conv else 1), error_hidden_size),
                nn.LayerNorm(error_hidden_size),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            if is_conv:
                self.error_temporal_backbone: nn.Module = ConvTemporalEncoder(
                    error_hidden_size, error_hidden_size * 2, dropout
                )
            else:
                self.error_temporal_backbone = nn.GRU(
                    input_size=error_hidden_size,
                    hidden_size=error_hidden_size,
                    num_layers=1,
                    batch_first=True,
                    bidirectional=True,
                )
            self.error_proj = nn.Sequential(
                nn.Linear(error_hidden_size * (6 if is_conv else 4), conditioned_hidden_size),
                nn.LayerNorm(conditioned_hidden_size),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        if self.exercise_conditioned:
            # Index 0..num_exercises-1: mã bài tập đã biết; index num_exercises: token <UNK> khi ẩn/chưa chọn bài
            self.exercise_embedding = nn.Embedding(
                self.num_exercises + 1,
                exercise_embedding_dim,
            )
            extra_error_dim = conditioned_hidden_size if self.use_error_branch else 0
            cond_feature_size = shared_feature_size + extra_error_dim + exercise_embedding_dim
            heads_dict: dict[str, nn.Module] = {}
            for task_name, class_to_id in active_mappings.items():
                if task_name == "exercise":
                    # Nhánh dự đoán tên bài tập KHÔNG nhận exercise_embedding để tránh data leakage
                    heads_dict[task_name] = nn.Linear(shared_feature_size, len(class_to_id))
                else:
                    # Các nhánh đánh giá lỗi nhận [shared_features, (error_features), exercise_embedding] qua MLP phi tuyến
                    heads_dict[task_name] = nn.Sequential(
                        nn.Linear(cond_feature_size, conditioned_hidden_size),
                        nn.LayerNorm(conditioned_hidden_size),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Linear(conditioned_hidden_size, len(class_to_id)),
                    )
            self.heads = nn.ModuleDict(heads_dict)
            self.quality_head = nn.Sequential(
                nn.Linear(cond_feature_size, 32),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(32, 1),
                nn.Sigmoid(),
            )
        else:
            self.heads = nn.ModuleDict(
                {
                    task_name: nn.Linear(shared_feature_size, len(class_to_id))
                    for task_name, class_to_id in active_mappings.items()
                }
            )
            # Quality assessment regression head (predicts normalized score in [0.0, 1.0])
            self.quality_head = nn.Sequential(
                nn.Linear(shared_feature_size, 32),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(32, 1),
                nn.Sigmoid(),
            )

        if freeze_exercise_backbone:
            self.set_freeze_exercise_backbone(True)

    def set_freeze_exercise_backbone(self, freeze: bool = True) -> None:
        """Đóng băng (hoặc mở khóa) luồng nhận diện bài tập (frame_encoder + BiGRU + heads.exercise)."""
        self.freeze_exercise_backbone = bool(freeze)
        req_grad = not self.freeze_exercise_backbone
        for module in (self.frame_encoder, self.shared_temporal_backbone, self.heads["exercise"]):
            for param in module.parameters():
                param.requires_grad = req_grad
        if self.freeze_exercise_backbone:
            self.frame_encoder.eval()
            self.shared_temporal_backbone.eval()
            self.feature_dropout.eval()
            self.heads["exercise"].eval()

    def train(self, mode: bool = True) -> KeraalSharedBackbone:
        super().train(mode)
        if self.freeze_exercise_backbone:
            self.frame_encoder.eval()
            self.shared_temporal_backbone.eval()
            self.feature_dropout.eval()
            self.heads["exercise"].eval()
        return self

    def _validate_sequence(
        self,
        xyz: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        if xyz.ndim == 3:
            batch_size, padded_time, feat_dim = xyz.shape
            if feat_dim != self.input_dim:
                raise ValueError(
                    f"Frame feature dim is {feat_dim}, expected input_dim={self.input_dim}"
                )
            raw_frames = xyz
        elif xyz.ndim == 4:
            batch_size, padded_time, joint_count, coordinate_count = xyz.shape
            if self.num_joints is not None and self.coordinates_per_joint is not None:
                expected_shape = (self.num_joints, self.coordinates_per_joint)
                if (joint_count, coordinate_count) != expected_shape:
                    raise ValueError(
                        f"xyz ends with {(joint_count, coordinate_count)}, expected {expected_shape}"
                    )
            raw_frames = xyz.reshape(batch_size, padded_time, -1)
            if raw_frames.shape[-1] != self.input_dim:
                raise ValueError(
                    f"Flattened frame feature dim is {raw_frames.shape[-1]}, "
                    f"expected input_dim={self.input_dim}"
                )
        else:
            raise ValueError(
                f"xyz must have shape [batch, time, 12] or [batch, time, 25, 3], got {xyz.shape}"
            )

        if lengths.ndim != 1 or lengths.shape[0] != batch_size:
            raise ValueError("lengths must have one value per batch item")
        lengths_cpu = lengths.detach().to(device="cpu", dtype=torch.long)
        if bool((lengths_cpu < 1).any()):
            raise ValueError("every sequence length must be at least 1")
        if bool((lengths_cpu > padded_time).any()):
            raise ValueError("a sequence length cannot exceed the padded time size")
        return raw_frames, lengths_cpu, batch_size, padded_time

    def set_input_statistics(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """Set the input standardization used by the ``conv`` encoder."""
        if self.temporal_encoder != "conv":
            raise RuntimeError("input statistics are only used when temporal_encoder='conv'")
        self.input_mean.copy_(mean)
        self.input_std.copy_(std)

    def _standardized_frames(self, xyz: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        raw_frames, lengths_cpu, _, padded_time = self._validate_sequence(xyz, lengths)
        if bool((lengths_cpu != padded_time).any()):
            raise ValueError("temporal_encoder='conv' needs sequences of one fixed length (no padding)")
        return (raw_frames - self.input_mean) / self.input_std

    def encode_features(
        self,
        xyz: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Encode sequence frames into pooled shared temporal features [batch, 2 * hidden_size]."""
        if self.temporal_encoder == "conv":
            frames = self._standardized_frames(xyz, lengths)
            encoded = self.shared_temporal_backbone(self.frame_encoder(frames))
            return self.feature_dropout(encoded.mean(dim=1))
        raw_frames, lengths_cpu, _, padded_time = self._validate_sequence(xyz, lengths)
        frame_features = self.frame_encoder(raw_frames)

        packed_features = pack_padded_sequence(
            frame_features,
            lengths_cpu,
            batch_first=True,
            enforce_sorted=False,
        )
        packed_outputs, final_hidden = self.shared_temporal_backbone(packed_features)

        if self.pooling == "mean":
            gru_outputs, _ = pad_packed_sequence(
                packed_outputs,
                batch_first=True,
                total_length=padded_time,
            )
            time_indices = torch.arange(padded_time, device=xyz.device).unsqueeze(0)
            time_mask = (time_indices < lengths.unsqueeze(1)).unsqueeze(-1)
            masked_outputs = gru_outputs * time_mask
            summed = masked_outputs.sum(dim=1)
            pooled_features = summed / lengths.unsqueeze(1).clamp(min=1).to(dtype=summed.dtype)
            return self.feature_dropout(pooled_features)

        shared_features = torch.cat(
            (final_hidden[-2], final_hidden[-1]),
            dim=1,
        )
        return self.feature_dropout(shared_features)

    def encode_error_features(
        self,
        xyz: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Encode sequence frames via dedicated error BiGRU with Masked Mean + Max Pooling."""
        if not self.use_error_branch:
            raise RuntimeError("encode_error_features called when use_error_branch=False")
        if self.temporal_encoder == "conv":
            frames = self._standardized_frames(xyz, lengths)
            change = frames - frames[:, :5].mean(dim=1, keepdim=True)
            encoded = self.error_temporal_backbone(
                self.error_frame_encoder(torch.cat((frames, change), dim=-1))
            )
            pooled = (encoded.mean(dim=1), encoded.amax(dim=1), encoded.amin(dim=1))
            return self.error_proj(torch.cat(pooled, dim=-1))
        raw_frames, lengths_cpu, _, padded_time = self._validate_sequence(xyz, lengths)
        err_frames = self.error_frame_encoder(raw_frames)
        packed = pack_padded_sequence(
            err_frames,
            lengths_cpu,
            batch_first=True,
            enforce_sorted=False,
        )
        packed_outputs, _ = self.error_temporal_backbone(packed)
        gru_outputs, _ = pad_packed_sequence(
            packed_outputs,
            batch_first=True,
            total_length=padded_time,
        )
        time_indices = torch.arange(padded_time, device=xyz.device).unsqueeze(0)
        time_mask = (time_indices < lengths.unsqueeze(1)).unsqueeze(-1)

        mean_pool = (gru_outputs * time_mask).sum(dim=1) / lengths.unsqueeze(1).clamp(min=1).to(
            dtype=gru_outputs.dtype
        )
        max_pool = gru_outputs.masked_fill(~time_mask, -1e9).max(dim=1).values
        return self.error_proj(torch.cat((mean_pool, max_pool), dim=-1))

    def predict_heads(
        self,
        shared_features: torch.Tensor,
        exercise_ids: torch.Tensor | None = None,
        error_features: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute task logits and quality score from shared_features (and error_features if enabled).

        When ``exercise_conditioned=True``, ``heads['exercise']`` still uses
        only ``shared_features``, while error and quality heads concatenate
        ``error_features`` (if ``use_error_branch=True``) and the embedding of ``exercise_ids``.
        """
        if not self.exercise_conditioned:
            outputs = {
                task_name: head(shared_features)
                for task_name, head in self.heads.items()
            }
            outputs["quality"] = self.quality_head(shared_features).squeeze(-1)
            return outputs

        batch_size = shared_features.shape[0]
        device = shared_features.device
        if exercise_ids is None:
            cond_ids = torch.full(
                (batch_size,),
                self.unk_exercise_id,
                dtype=torch.long,
                device=device,
            )
        else:
            if exercise_ids.ndim != 1 or exercise_ids.shape[0] != batch_size:
                raise ValueError("exercise_ids must have shape [batch]")
            raw_ids = exercise_ids.to(device=device, dtype=torch.long)
            invalid = (raw_ids < 0) | (raw_ids > self.unk_exercise_id)
            cond_ids = torch.where(
                invalid,
                torch.full_like(raw_ids, self.unk_exercise_id),
                raw_ids,
            )

        ex_emb = self.exercise_embedding(cond_ids)
        base_shared = shared_features.detach() if self.freeze_exercise_backbone else shared_features
        if self.use_error_branch:
            if error_features is None:
                raise ValueError("error_features is required when use_error_branch=True")
            cond_features = torch.cat((base_shared, error_features, ex_emb), dim=-1)
        else:
            cond_features = torch.cat((base_shared, ex_emb), dim=-1)

        outputs: dict[str, torch.Tensor] = {}
        for task_name, head in self.heads.items():
            if task_name == "exercise":
                outputs[task_name] = head(shared_features)
            else:
                outputs[task_name] = head(cond_features)
        outputs["quality"] = self.quality_head(cond_features).squeeze(-1)
        return outputs

    def forward(
        self,
        xyz: torch.Tensor,
        lengths: torch.Tensor,
        exercise_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if self.freeze_exercise_backbone:
            with torch.no_grad():
                shared_features = self.encode_features(xyz, lengths)
        else:
            shared_features = self.encode_features(xyz, lengths)
        error_features = self.encode_error_features(xyz, lengths) if self.use_error_branch else None
        return self.predict_heads(
            shared_features,
            exercise_ids=exercise_ids,
            error_features=error_features,
        )
