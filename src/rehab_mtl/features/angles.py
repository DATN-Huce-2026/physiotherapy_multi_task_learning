"""Trích xuất 17 góc sinh cơ học và chuẩn hóa chiều dài chuỗi (T=90 frames).

1. Chuyển đổi chuỗi tọa độ skeleton (25 khớp x 3 = 75 tọa độ) sang 17 góc.
2. Đồng bộ thời gian: Sử dụng scipy.interpolate.interp1d để nội suy co/giãn chuỗi về cố định T=90 frames.

Bộ góc `angles_v3_17` (khác bộ 14 góc của Model v20):
- Vị trí 10 là `trunk_sagittal_lean` (ngả thân trước/sau so với đầu lần tập) thay cho
  `spine_flexion`: MediaPipe không có SpineMid nên `spine_flexion` luôn bằng 180 độ trên webcam.
- Thêm `left_arm_elevation`, `right_arm_elevation`: góc giữa cánh tay và trục thân hướng xuống.
  Góc vai cũ (SpineShoulder-Shoulder-Elbow) gần như không đổi khi nâng tay ra trước/lên cao.
- Thêm `shoulder_rotation`: trục hai vai xoay quanh phương thẳng đứng so với đầu lần tập.
  `torso_twist` so vai với hông nên gần 0 khi người đứng xoay cả hông.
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

# Tên và thứ tự 17 góc; checkpoint lưu FEATURE_SET và ANGLE_NAMES để phát hiện lệch phiên bản.
FEATURE_SET = "angles_v3_17"
ANGLE_NAMES = (
    "left_elbow",           # 0. Khuỷu tay trái
    "right_elbow",          # 1. Khuỷu tay phải
    "left_shoulder",        # 2. Vai trái (SpineShoulder-Shoulder-Elbow, nhạy với dang ngang)
    "right_shoulder",       # 3. Vai phải
    "left_hip",             # 4. Khớp háng trái
    "right_hip",            # 5. Khớp háng phải
    "left_knee",            # 6. Khớp gối trái
    "right_knee",           # 7. Khớp gối phải
    "left_ankle",           # 8. Cổ chân trái
    "right_ankle",          # 9. Cổ chân phải
    "trunk_sagittal_lean",  # 10. Ngả thân trước/sau so với đầu lần tập (pi/2 = như lúc đầu, > pi/2 = ngả trước)
    "trunk_tilt",           # 11. Nghiêng thân mình tổng hợp so với phương thẳng đứng Y
    "torso_twist",          # 12. Góc giữa trục 2 vai và trục 2 hông trên mặt phẳng ngang XZ
    "trunk_lateral_tilt",   # 13. Góc nghiêng thân sang bên trên mặt phẳng trán
    "left_arm_elevation",   # 14. Nâng tay trái: góc giữa cánh tay và trục thân hướng xuống (0 = buông xuôi, pi = thẳng lên)
    "right_arm_elevation",  # 15. Nâng tay phải
    "shoulder_rotation",    # 16. Trục hai vai xoay quanh phương thẳng đứng so với đầu lần tập (giá trị tuyệt đối)
)
NUM_ANGLES = len(ANGLE_NAMES)
ANGLE_INDEX = {name: index for index, name in enumerate(ANGLE_NAMES)}
SAGITTAL_LEAN_INDEX = ANGLE_INDEX["trunk_sagittal_lean"]
SHOULDER_ROTATION_INDEX = ANGLE_INDEX["shoulder_rotation"]
# Số frame đầu dùng làm mốc cho các góc tính tương đối so với đầu lần tập
REFERENCE_FRAMES = 5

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


def _horizontal_right_axis(joints: np.ndarray) -> np.ndarray:
    """Unit vector from left to right hip projected on the horizontal XZ plane."""
    for axis in (
        joints[HIP_RIGHT] - joints[HIP_LEFT],
        joints[SHOULDER_RIGHT] - joints[SHOULDER_LEFT],
    ):
        horizontal = np.array([axis[0], 0.0, axis[2]], dtype=np.float32)
        norm = float(np.linalg.norm(horizontal))
        if norm >= 1e-6:
            return horizontal / norm
    return np.array([1.0, 0.0, 0.0], dtype=np.float32)


def _signed_sagittal_lean(joints: np.ndarray) -> float:
    """Signed lean of SpineBase->SpineShoulder in the sagittal plane; positive = forward.

    Kinect and the MediaPipe conversion share axes: +X towards the person's right,
    +Y up, and the person facing the camera along -Z. Forward is ``up x right``.
    """
    vertical_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    forward = np.cross(vertical_up, _horizontal_right_axis(joints))
    spine_vec = joints[SPINE_SHOULDER] - joints[SPINE_BASE]
    return float(np.arctan2(float(np.dot(spine_vec, forward)), float(np.dot(spine_vec, vertical_up))))


def _shoulder_axis_xz(joints: np.ndarray) -> np.ndarray | None:
    axis = joints[SHOULDER_RIGHT] - joints[SHOULDER_LEFT]
    horizontal = np.array([axis[0], axis[2]], dtype=np.float64)
    norm = float(np.linalg.norm(horizontal))
    return horizontal / norm if norm >= 1e-6 else None


def extract_angles_from_kinect_frame(frame: np.ndarray) -> np.ndarray:
    """Chuyển 1 frame tọa độ Kinect sang vector 17 góc sinh cơ học.

    Tham số:
        frame: Mảng shape [25, 3] hoặc [75] chứa tọa độ XYZ của 25 khớp Kinect.
    Trả về:
        Mảng numpy shape [17] kiểu float32 (radian).

    Hai góc cần mốc đầu lần tập chỉ đúng khi đi qua ``transform_kinect_sequence_to_angles``:
    ở đây ``trunk_sagittal_lean`` là pi/2 + độ ngả tuyệt đối và ``shoulder_rotation`` là 0.
    """
    joints = np.asarray(frame, dtype=np.float32).reshape(25, 3)
    vertical_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    spine_vec = joints[SPINE_SHOULDER] - joints[SPINE_BASE]
    trunk_down = -spine_vec

    # Hệ trục cục bộ của thân người trên mặt phẳng ngang (XZ) để đo xoay và nghiêng ngang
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
    lat_comp = float(np.dot(spine_vec, right_xz))
    up_comp = float(np.dot(spine_vec, vertical_up))
    trunk_lateral_tilt = float(np.arctan2(abs(lat_comp), max(abs(up_comp), 1e-6)))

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
        # 11. Ngả thân trước/sau (tuyệt đối; transform đổi thành tương đối so với đầu lần tập)
        float(np.clip(np.pi / 2 + _signed_sagittal_lean(joints), 0.0, np.pi)),
        # 12. Nghiêng thân mình: Góc giữa trục thân (SpineBase -> SpineShoulder) và phương thẳng đứng Y
        _vector_angle_3d(spine_vec, vertical_up),
        # 13. Xoay thân trên mặt phẳng ngang XZ
        torso_twist,
        # 14. Nghiêng thân sang bên trên mặt phẳng trán
        trunk_lateral_tilt,
        # 15-16. Nâng tay: góc giữa cánh tay (Shoulder -> Elbow) và trục thân hướng xuống
        _vector_angle_3d(joints[ELBOW_LEFT] - joints[SHOULDER_LEFT], trunk_down),
        _vector_angle_3d(joints[ELBOW_RIGHT] - joints[SHOULDER_RIGHT], trunk_down),
        # 17. Xoay vai: cần mốc đầu lần tập, điền trong transform_kinect_sequence_to_angles
        0.0,
    ]
    return np.array(angles, dtype=np.float32)


def _apply_start_reference(angles_seq: np.ndarray, sequence: np.ndarray) -> None:
    """Make sagittal lean and shoulder rotation relative to the start of the attempt (in place)."""
    if len(angles_seq) == 0:
        return
    ref = slice(0, min(REFERENCE_FRAMES, len(angles_seq)))

    lean = angles_seq[:, SAGITTAL_LEAN_INDEX]
    angles_seq[:, SAGITTAL_LEAN_INDEX] = np.clip(
        np.pi / 2 + (lean - float(np.median(lean[ref]))), 0.0, np.pi
    )

    axes = [_shoulder_axis_xz(frame) for frame in sequence]
    reference_axes = [axis for axis in axes[ref] if axis is not None]
    if not reference_axes:
        angles_seq[:, SHOULDER_ROTATION_INDEX] = 0.0
        return
    base = np.mean(reference_axes, axis=0)
    base_norm = float(np.linalg.norm(base))
    if base_norm < 1e-6:
        angles_seq[:, SHOULDER_ROTATION_INDEX] = 0.0
        return
    base = base / base_norm
    rotation = np.zeros(len(axes), dtype=np.float32)
    for index, axis in enumerate(axes):
        if axis is None:
            rotation[index] = rotation[index - 1] if index else 0.0
            continue
        cross = axis[0] * base[1] - axis[1] * base[0]
        rotation[index] = abs(float(np.arctan2(cross, float(np.dot(axis, base)))))
    angles_seq[:, SHOULDER_ROTATION_INDEX] = rotation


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
    """Biến đổi chuỗi tọa độ thành chuỗi góc cố định ``target_length`` frame.

    Nhận chuỗi [T, 25, 3] hoặc [T, 75] -> Trích xuất góc từng frame [T, NUM_ANGLES]
    -> Đổi ngả thân và xoay vai thành tương đối so với đầu lần tập
    -> Chuẩn hóa góc nền thân dưới (bất biến đứng/ngồi) -> Nội suy về [target_length, NUM_ANGLES].
    """
    seq = np.asarray(sequence, dtype=np.float32).reshape(len(sequence), 25, 3)
    t_frames = len(seq)

    # 1. Trích xuất góc cho từng frame
    angles_list = [extract_angles_from_kinect_frame(seq[t]) for t in range(t_frames)]
    angles_seq = np.stack(angles_list, axis=0)  # Shape: [T, NUM_ANGLES]
    _apply_start_reference(angles_seq, seq)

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
