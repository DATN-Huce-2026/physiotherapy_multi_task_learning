"""Trích xuất 15 góc khớp sinh cơ học và chuẩn hóa chiều dài chuỗi (T=90 frames).

[BỔ SUNG MỚI THEO YÊU CẦU]:
1. Chuyển đổi chuỗi tọa độ skeleton (25 khớp x 3 = 75 tọa độ) sang 15 góc giải phẫu chính
   (12 góc khớp cơ bản + 3 góc tách hướng thân: torso_twist, trunk_lateral_tilt, trunk_sagittal_lean).
2. Đồng bộ thời gian: Sử dụng scipy.interpolate.interp1d để nội suy co/giãn chuỗi về cố định T=90 frames.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import interp1d

# ==============================================================================
# Chỉ số 25 khớp chuẩn Kinect v2
# ==============================================================================
SPINE_BASE = 0
SPINE_MID = 1
NECK = 2
HEAD = 3
SHOULDER_LEFT = 4
ELBOW_LEFT = 5
WRIST_LEFT = 6
HAND_LEFT = 7
SHOULDER_RIGHT = 8
ELBOW_RIGHT = 9
WRIST_RIGHT = 10
HAND_RIGHT = 11
HIP_LEFT = 12
KNEE_LEFT = 13
ANKLE_LEFT = 14
FOOT_LEFT = 15
HIP_RIGHT = 16
KNEE_RIGHT = 17
ANKLE_RIGHT = 18
FOOT_RIGHT = 19
SPINE_SHOULDER = 20

# Danh sách tên 15 góc giải phẫu (12 góc gốc + 3 góc tách xoay/nghiêng thân)
ANGLE_NAMES = (
    "left_elbow",           # 1. Khuỷu tay trái
    "right_elbow",          # 2. Khuỷu tay phải
    "left_shoulder",        # 3. Khớp vai trái
    "right_shoulder",       # 4. Khớp vai phải
    "left_hip",             # 5. Khớp háng trái
    "right_hip",            # 6. Khớp háng phải
    "left_knee",            # 7. Khớp gối trái
    "right_knee",           # 8. Khớp gối phải
    "left_ankle",           # 9. Cổ chân trái
    "right_ankle",          # 10. Cổ chân phải
    "spine_flexion",        # 11. Gập/duỗi cột sống
    "trunk_tilt",           # 12. Nghiêng thân mình tổng hợp so với phương thẳng đứng Y
    "torso_twist",          # 13. Góc xoay thân giữa trục 2 vai và trục 2 hông trên mặt phẳng ngang XZ (tách ELK vs RTK)
    "trunk_lateral_tilt",   # 14. Góc nghiêng thân sang bên trên mặt phẳng trán (X, Y)
    "trunk_sagittal_lean",  # 15. Góc ngửa/đổ thân trước-sau trên mặt phẳng đứng dọc (Y, Z), trung tính ~pi/2
)
NUM_ANGLES = len(ANGLE_NAMES)

# Tư thế chuẩn hóa gốc cho 6 góc thân dưới (left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle)
# Giúp loại bỏ độ lệch tĩnh giữa tư thế đứng (webcam/KiMoRe) và tư thế ngồi ghế (KERAAL) nhưng vẫn giữ nguyên biến thiên chuyển động.
LOWER_BODY_SLICE = slice(4, 10)
KERAAL_NEUTRAL_LOWER_BODY_RAD = np.radians(
    [122.0, 128.0, 105.0, 112.0, 110.0, 122.0]
).astype(np.float32)


def _vector_angle_3d(u: np.ndarray, v: np.ndarray) -> float:
    """Tính góc 3D giữa hai vector u và v trong khoảng [0, pi] (radian)."""
    norm_u = float(np.linalg.norm(u))
    norm_v = float(np.linalg.norm(v))
    if norm_u < 1e-6 or norm_v < 1e-6:
        return 0.0

    cosine = float(np.dot(u, v) / (norm_u * norm_v))
    cosine = max(-1.0, min(1.0, cosine))
    return float(np.arccos(cosine))


def calculate_angle_3d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """[BỔ SUNG]: Tính góc 3D tại đỉnh b tạo bởi ba khớp (a - b - c).

    Công thức: theta = arccos((ba . bc) / (|ba| * |bc|))
    Giá trị trả về nằm trong khoảng [0, pi] (radian).
    """
    return _vector_angle_3d(a - b, c - b)


def extract_angles_from_kinect_frame(frame: np.ndarray) -> np.ndarray:
    """[BỔ SUNG]: Chuyển 1 frame tọa độ Kinect sang vector 15 góc sinh cơ học.

    Tham số:
        frame: Mảng shape [25, 3] hoặc [75] chứa tọa độ XYZ của 25 khớp Kinect.
    Trả về:
        Mảng numpy shape [15] kiểu float32 chứa 15 góc lâm sàng.
    """
    joints = np.asarray(frame, dtype=np.float32).reshape(25, 3)
    vertical_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    spine_vec = joints[SPINE_SHOULDER] - joints[SPINE_BASE]
    shoulder_lr_vec = joints[SHOULDER_RIGHT] - joints[SHOULDER_LEFT]
    # Pháp tuyến hướng thẳng ra phía trước ngực người tập (bất biến với góc xoay người)
    chest_forward_vec = np.cross(spine_vec, shoulder_lr_vec)

    # Hệ trục cục bộ của thân người trên mặt phẳng ngang (XZ) để đo xoay và tách nghiêng ngang / trước-sau
    hip_axis = joints[HIP_RIGHT] - joints[HIP_LEFT]
    shoulder_axis = joints[SHOULDER_RIGHT] - joints[SHOULDER_LEFT]
    hip_xz = np.array([hip_axis[0], 0.0, hip_axis[2]], dtype=np.float32)
    shoulder_xz = np.array([shoulder_axis[0], 0.0, shoulder_axis[2]], dtype=np.float32)
    torso_twist = _vector_angle_3d(shoulder_xz, hip_xz)

    hip_xz_norm = float(np.linalg.norm(hip_xz))
    if hip_xz_norm >= 1e-6:
        right_xz = hip_xz / hip_xz_norm
    else:
        sh_xz_norm = float(np.linalg.norm(shoulder_xz))
        right_xz = (
            shoulder_xz / sh_xz_norm
            if sh_xz_norm >= 1e-6
            else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        )
    # Vector hướng ra phía trước thân người (vuông góc vertical_up và right_xz)
    forward_xz = np.cross(vertical_up, right_xz)
    lat_comp = float(np.dot(spine_vec, right_xz))
    sag_comp = float(np.dot(spine_vec, forward_xz))
    up_comp = float(np.dot(spine_vec, vertical_up))
    trunk_lateral_tilt = float(np.arctan2(abs(lat_comp), max(abs(up_comp), 1e-6)))
    trunk_sagittal_lean = float(
        np.clip(np.pi / 2.0 + np.arctan2(sag_comp, max(abs(up_comp), 1e-6)), 0.0, np.pi)
    )

    angles = [
        # 1. Khuỷu tay trái: ShoulderLeft(4) - ElbowLeft(5) - WristLeft(6)
        calculate_angle_3d(joints[SHOULDER_LEFT], joints[ELBOW_LEFT], joints[WRIST_LEFT]),
        # 2. Khuỷu tay phải: ShoulderRight(8) - ElbowRight(9) - WristRight(10)
        calculate_angle_3d(joints[SHOULDER_RIGHT], joints[ELBOW_RIGHT], joints[WRIST_RIGHT]),
        # 3. Khớp vai trái: SpineShoulder(20) - ShoulderLeft(4) - ElbowLeft(5)
        calculate_angle_3d(joints[SPINE_SHOULDER], joints[SHOULDER_LEFT], joints[ELBOW_LEFT]),
        # 4. Khớp vai phải: SpineShoulder(20) - ShoulderRight(8) - ElbowRight(9)
        calculate_angle_3d(joints[SPINE_SHOULDER], joints[SHOULDER_RIGHT], joints[ELBOW_RIGHT]),
        # 5. Khớp háng trái: SpineBase(0) - HipLeft(12) - KneeLeft(13)
        calculate_angle_3d(joints[SPINE_BASE], joints[HIP_LEFT], joints[KNEE_LEFT]),
        # 6. Khớp háng phải: SpineBase(0) - HipRight(16) - KneeRight(17)
        calculate_angle_3d(joints[SPINE_BASE], joints[HIP_RIGHT], joints[KNEE_RIGHT]),
        # 7. Khớp gối trái: HipLeft(12) - KneeLeft(13) - AnkleLeft(14)
        calculate_angle_3d(joints[HIP_LEFT], joints[KNEE_LEFT], joints[ANKLE_LEFT]),
        # 8. Khớp gối phải: HipRight(16) - KneeRight(17) - AnkleRight(18)
        calculate_angle_3d(joints[HIP_RIGHT], joints[KNEE_RIGHT], joints[ANKLE_RIGHT]),
        # 9. Cổ chân trái: KneeLeft(13) - AnkleLeft(14) - FootLeft(15)
        calculate_angle_3d(joints[KNEE_LEFT], joints[ANKLE_LEFT], joints[FOOT_LEFT]),
        # 10. Cổ chân phải: KneeRight(17) - AnkleRight(18) - FootRight(19)
        calculate_angle_3d(joints[KNEE_RIGHT], joints[ANKLE_RIGHT], joints[FOOT_RIGHT]),
        # 11. Gập/duỗi cột sống: SpineBase(0) - SpineMid(1) - SpineShoulder(20)
        calculate_angle_3d(joints[SPINE_BASE], joints[SPINE_MID], joints[SPINE_SHOULDER]),
        # 12. Nghiêng thân mình: Góc giữa trục thân (SpineBase -> SpineShoulder) và phương thẳng đứng Y
        _vector_angle_3d(spine_vec, vertical_up),
        # 13. Xoay thân trên mặt phẳng ngang XZ
        torso_twist,
        # 14. Nghiêng thân sang bên trên mặt phẳng trán
        trunk_lateral_tilt,
        # 15. Ngửa/đổ thân trước-sau trên mặt phẳng đứng dọc
        trunk_sagittal_lean,
    ]
    return np.array(angles, dtype=np.float32)


def resample_sequence_to_fixed_length(
    sequence: np.ndarray,
    target_length: int = 90,
) -> np.ndarray:
    """[BỔ SUNG]: Co/giãn chiều dài chuỗi về đúng target_length (mặc định 90 frames).

    Sử dụng nội suy tuyến tính (scipy.interpolate.interp1d).
    Tham số:
        sequence: Mảng shape [T, D] (ví dụ [T, 12] hoặc [T, 75]).
        target_length: Số lượng frames cố định mong muốn (mặc định 90).
    Trả về:
        Mảng numpy shape [target_length, D] kiểu float32.
    """
    seq = np.asarray(sequence, dtype=np.float32)
    original_length = len(seq)

    if original_length == target_length:
        return seq

    if original_length < 2:
        # Nếu chuỗi chỉ có 1 frame, lặp lại cho đủ độ dài
        return np.repeat(seq, target_length, axis=0)[:target_length]

    # Trục thời gian chuẩn hóa [0, 1] cho chuỗi gốc và chuỗi mục tiêu
    x_orig = np.linspace(0.0, 1.0, num=original_length)
    x_target = np.linspace(0.0, 1.0, num=target_length)

    interpolator = interp1d(
        x_orig,
        seq,
        axis=0,
        kind="linear",
        fill_value="extrapolate",
    )
    resampled = interpolator(x_target)
    return resampled.astype(np.float32)


def transform_kinect_sequence_to_angles(
    sequence: np.ndarray,
    target_length: int = 90,
    *,
    normalize_lower_body: bool = True,
) -> np.ndarray:
    """[BỔ SUNG]: Hàm biến đổi toàn diện từ chuỗi tọa độ sang chuỗi 12 góc 90 frames.

    Nhận chuỗi [T, 25, 3] hoặc [T, 75] -> Trích xuất 12 góc từng frame [T, 12]
    -> Chuẩn hóa góc nền thân dưới (bất biến đứng/ngồi) -> Nội suy về [90, 12].
    """
    seq = np.asarray(sequence, dtype=np.float32)
    t_frames = len(seq)

    # 1. Trích xuất 12 góc cho từng frame
    angles_list = [extract_angles_from_kinect_frame(seq[t]) for t in range(t_frames)]
    angles_seq = np.stack(angles_list, axis=0)  # Shape: [T, 12]

    # 2. Neo 6 góc thân dưới (hông, gối, cổ chân) về tư thế tham chiếu KERAAL + độ lệch theo thời gian
    if normalize_lower_body and len(angles_seq) > 0:
        lower_delta = angles_seq[:, LOWER_BODY_SLICE] - angles_seq[0:1, LOWER_BODY_SLICE]
        angles_seq[:, LOWER_BODY_SLICE] = np.clip(
            KERAAL_NEUTRAL_LOWER_BODY_RAD + lower_delta,
            0.0,
            float(np.pi),
        )

    # 3. Đồng bộ thời gian về target_length (90 frames)
    angles_resampled = resample_sequence_to_fixed_length(angles_seq, target_length=target_length)
    return angles_resampled
